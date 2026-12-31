// SPDX-License-Identifier: MIT
// Frames of Qwen3-TTS: the talker, a Qwen3 decoder of the size of the one above, makes the first code of a frame, and a
// small decoder of the same kind makes the 15 others one by one. A frame is one captured graph of about 600 launches and
// one wait. All weights belong to the caller, in FP16, with the norms and the tables of projected embeddings in FP32.
// The released weights are BF16, so the steps can read a copy of 12 bits per weight that is exact. The rows of the talker
// in FP16 stay for the prompt.
//
// A call may have up to 32 texts. Each has caches, positions and an end of its own, as if it were alone, and only the reading
// of the weights is shared. This needs the weights of 12 bits.
#pragma once

namespace {

constexpr int tts_groups = 16, tts_draw_rows = 4, tts_draw_width = 3072, tts_most_rows = 32;

struct TtsShape { int vocab, dim, ffn, layers, sub_vocab, sub_dim, sub_ffn, sub_layers, max_pos; float eps; };
// As in tf_qwen3_asr_cuda.cuh.
struct TtsCall { int text_rows, vocab, eos, min_new, top_k, sub_top_k; float inv_t, sub_inv_t, penalty; };

using TtsDraw = int (*)(void* ctx, int frame);

class TtsEngine {
    using Buffer = CudaBackend::Buffer;
    using View = CudaBackend::View;
    static constexpr int heads = 16, kv_heads = 8, head_dim = text_head_dim;
    static constexpr int q_dim = heads * head_dim, kv_dim = kv_heads * head_dim, qkv_dim = q_dim + 2 * kv_dim;

    using Packed = CudaBackend::Packed;
    struct Layer {
        View in, post, q_norm, k_norm, qkv, out, gu, down;
        Packed p_qkv{}, p_out{}, p_gu{}, p_down{};
    };
    struct Stack {
        int dim, ffn, capacity = 0;  // positions of a cache
        std::vector<Layer> layers;
        Buffer x, qkv, q, a, act, part, keys, values;
    };

public:
    CudaBackend gpu;

    TtsEngine(const char* shader, const TtsShape& s, const void* const* weights, int count) : shape(s) {
        require(s.dim == 2048 && s.vocab == tts_draw_width && s.sub_dim == 1024 && s.sub_vocab == 2048 &&
                s.ffn > 0 && s.ffn <= 8192 && s.ffn % 32 == 0 && s.sub_ffn > 0 && s.sub_ffn <= 8192 && s.sub_ffn % 32 == 0 &&
                s.layers > 0 && s.layers <= 64 && s.sub_layers > 0 && s.sub_layers <= 64 && s.max_pos >= decode_tile &&
                s.eps > 0 && count == 11 + 8 * (s.layers + s.sub_layers), "Unsupported Qwen3-TTS geometry");
        for (int i = 0; i < count; ++i) require(weights[i] != nullptr, "Missing Qwen3-TTS weight");
        gpu.start(shader);
        int at = 0;
        auto next = [&] { return View{const_cast<void*>(weights[at++])}; };
        for (View* v : {&rope, &norm, &head, &first, &others, &proj, &proj_bias, &first_table, &tables, &sub_norm, &sub_heads}) *v = next();
        for (auto [stack, dim, ffn, layers] : {std::tuple{&talker, s.dim, s.ffn, s.layers}, std::tuple{&sub, s.sub_dim, s.sub_ffn, s.sub_layers}}) {
            stack->dim = dim;
            stack->ffn = ffn;
            for (int i = 0; i < layers; ++i) stack->layers.push_back({next(), next(), next(), next(), next(), next(), next(), next()});
        }
        k_hidden = gpu.kernel("tts_hidden");
        k_token = gpu.kernel("tts_token");
        k_first = gpu.kernel("tts_first");
        k_code = gpu.kernel("tts_code");
        k_frame = gpu.kernel("tts_frame");
        k_norm = gpu.kernel("tts_rows_norm");
        k_normed = {gpu.kernel("tts_rows_normed8"), gpu.kernel("tts_rows_normed16")};
        k_residual = {gpu.kernel("tts_rows_residual16"), gpu.kernel("tts_rows_residual32")};
        k_attention = gpu.kernel("tts_rows_attention");
        k_pair = gpu.kernel("tts_pair_attention");
        k_prompt_rope = gpu.kernel("tts_prompt_rope");
        k_prompt_flash = gpu.kernel("tts_prompt_flash");
        k_project = {gpu.kernel("tts_rows_project8"), gpu.kernel("tts_rows_project16"), gpu.kernel("tts_rows_project32")};
        k_wide = {gpu.kernel("tts_wide16_2"), gpu.kernel("tts_wide16_4"), gpu.kernel("tts_wide32_2"), gpu.kernel("tts_wide32_4")};
        alloc(sub_states, sizeof(AsrState) * tts_groups, 1);
        alloc(call, sizeof(TtsCall), 1);
        // A code of the small decoder always has the same place, so its state never changes.
        AsrState fixed[tts_groups]{};
        for (int i = 0; i < tts_groups; ++i) { fixed[i].pos = i; fixed[i].rms_eps = s.eps; }
        gpu.upload(at_of(sub_states), fixed, sizeof(fixed));
        gpu.finish();
        seat(1);
        packed = pack_all();
    }

    ~TtsEngine() {
        gpu.abort();
        if (drawn) cudaEventDestroy(drawn);
    }

    bool packed = false;

    // Returns the number of tokens of the talker, the last of which is the end mark or the one that reaches max_steps, for the
    // row that takes the most. embeds: the prompts, one after the other. text: text_rows for every row.
    // Token n has draws in part n % 4: for each code of its frame rows * 3072 places, of which the talker uses all and the 15
    // other codes the first rows * 2048.
    int generate(const float* embeds, const int* lengths, int batch, const float* text, const TtsCall& options, int max_steps,
                 const float* draws, TtsDraw draw, void* draw_ctx, void* draw_stream) {
        require(embeds && lengths && text && draws && batch > 0 && batch <= tts_most_rows && (batch == 1 || packed) && max_steps > 0 &&
                options.text_rows > 0 && options.top_k > 0 && options.sub_top_k > 0, "Invalid Qwen3-TTS call");
        int longest = 0;
        for (int b = 0; b < batch; ++b) {
            require(lengths[b] > 0 && int64_t(lengths[b]) + max_steps <= shape.max_pos, "Invalid Qwen3-TTS call");
            longest = std::max(longest, lengths[b]);
        }
        auto queue = [&](int frame) {
            if (!draw || frame >= max_steps) return;
            require(draw(draw_ctx, frame) == 0, "The random numbers of the caller failed");
            if (!drawn) gpu.check_cuda(cudaEventCreateWithFlags(&drawn, cudaEventDisableTiming), "CUDA event");
            gpu.check_cuda(cudaEventRecord(drawn, static_cast<cudaStream_t>(draw_stream)), "CUDA event");
            gpu.check_cuda(cudaStreamWaitEvent(gpu.ctx.stream, drawn, 0), "CUDA event");
        };
        if (draws != captured_draws) { tfcuda::graph_clear(gpu.ctx); captured_draws = draws; }
        seat(batch);
        grow(longest + 1, 0);
        if (text_room < batch * options.text_rows) {
            text_room = std::max(512, 2 * batch * options.text_rows);
            tfcuda::graph_clear(gpu.ctx);
            alloc(texts, size_t(text_room) * shape.dim, 4);
        }
        std::vector<AsrState> now(batch);
        for (int b = 0; b < batch; ++b) {
            now[b].pos = lengths[b] - 1;
            now[b].max_steps = max_steps;
            now[b].rms_eps = shape.eps;
        }
        const size_t state_bytes = sizeof(AsrState) * batch;
        gpu.upload(at_of(state), now.data(), state_bytes);
        gpu.upload(at_of(call), &options, sizeof(options));
        copy(at_of(texts).ptr, text, size_t(batch) * options.text_rows * shape.dim * 4);
        gpu.check_cuda(cudaMemsetAsync(seen.ptr, 0, size_t(batch) * shape.vocab, gpu.ctx.stream), "CUDA setup");
        queue(0);
        queue(1);
        if (batch == 1) prefill(embeds, lengths[0]);
        else prefill_rows(embeds, lengths);
        token(View{const_cast<float*>(draws)}, true);
        for (;;) {
            gpu.download(now.data(), at_of(state), state_bytes);
            gpu.finish();
            int last = -1;
            for (const AsrState& row : now) if (!row.done) last = std::max(last, row.pos);
            if (last < 0) break;
            grow(last + 1, last);
            gpu.replay(true, 5 + batch, 1, [&] {
                frame(View{const_cast<float*>(draws)});
                token(View{const_cast<float*>(draws)}, false);
            });
            queue(now[0].step + 1);
        }
        gpu.flush_cache();
        return now[0].step;
    }

    // Logits of the last token that generate() made, before the penalty and the mask.
    void last_logits(float* out) {
        gpu.download(out, at_of(logits), size_t(rows) * shape.vocab * 4);
        gpu.finish();
    }

    void results(int* codes_out, float* hidden_out, int tokens) {
        require(codes_out && hidden_out && tokens > 0 && tokens <= talker.capacity, "Invalid Qwen3-TTS output");
        copy(codes_out, codes.ptr, size_t(tokens) * rows * tts_groups * 4);
        copy(hidden_out, hiddens.ptr, size_t(tokens) * rows * shape.dim * 4);
        gpu.finish();
    }

private:
    TtsShape shape;
    Stack talker, sub;
    View rope, norm, head, first, others, proj, proj_bias, first_table, tables, sub_norm, sub_heads;
    Buffer state, sub_states, call, seen, logits, hidden, texts, codes, hiddens;
    Buffer res, xn, p_qkv, p_q, p_a, p_gu, p_act, place, spans;
    Buffer normed, arrivals, squares, factors;
    int turn = 0;  // which half of `factors` has those of the latest norm
    int rows = 1, room = 0;  // texts of this call, and those that the buffers have room for
    CUfunction k_hidden, k_token, k_first, k_code, k_frame, k_norm, k_attention, k_pair, k_prompt_rope, k_prompt_flash;
    std::array<CUfunction, 2> k_normed, k_residual;
    std::array<CUfunction, 3> k_project;
    std::array<CUfunction, 4> k_wide;
    const float* captured_draws = nullptr;
    cudaEvent_t drawn = nullptr;
    int text_room = 0;
    Buffer dense;
    Packed p_head{}, p_proj{}, p_sub_heads[tts_groups - 1]{};

    void alloc(Buffer& b, size_t count, size_t size) { gpu.reserve(b, count * size); }
    View at_of(const Buffer& b, size_t off = 0) { return gpu.view(b, off); }
    static View shift(View v, size_t bytes) { return {static_cast<uint8_t*>(v.ptr) + bytes}; }
    void copy(void* dst, const void* src, size_t bytes) {
        gpu.check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, gpu.ctx.stream), "CUDA copy");
    }

    // Moves a buffer whose lines get longer. Only the first `live` bytes of the first `used` lines hold data.
    void widen(Buffer& b, size_t lines, size_t used, size_t old_pitch, size_t pitch, size_t live) {
        Buffer wider;
        gpu.reserve(wider, lines * pitch);
        if (live) {
            gpu.check_cuda(cudaMemcpy2DAsync(wider.ptr, pitch, b.ptr, old_pitch, live, used, cudaMemcpyDeviceToDevice, gpu.ctx.stream), "CUDA copy");
            gpu.finish();
        }
        std::swap(b.ptr, wider.ptr);
        std::swap(b.bytes, wider.bytes);
    }

    // The caches of a layer lie together for the rows of a call, however much room there is after them.
    void resize(Stack& s, int capacity, int live) {
        const size_t line = head_dim * 2, lines = s.layers.size() * kv_heads;
        widen(s.keys, lines * room, lines * rows, s.capacity * line, capacity * line, live * line);
        widen(s.values, lines * room, lines * rows, s.capacity * line, capacity * line, live * line);
        s.capacity = capacity;
        Buffer part;
        alloc(part, size_t(room) * heads * ceil_div(capacity, decode_tile) * (head_dim + 2), 4);
        std::swap(s.part.ptr, part.ptr);
        std::swap(s.part.bytes, part.bytes);
    }

    void grow(int need, int live) {
        if (need <= talker.capacity) return;
        // A position takes 115 KB in each row.
        int capacity = std::max(room > 4 ? 512 : 1024, talker.capacity);
        while (capacity < need) capacity *= 2;
        gpu.finish();
        tfcuda::graph_clear(gpu.ctx);
        resize(talker, capacity, live);
        const size_t code_row = size_t(rows) * tts_groups * 4, hidden_row = size_t(rows) * shape.dim * 4, more = room / rows + 1;
        widen(codes, more, 1, live * code_row, capacity * code_row, live * code_row);
        widen(hiddens, more, 1, live * hidden_row, capacity * hidden_row, live * hidden_row);
    }

    // Buffers for the texts of a call.
    void seat(int batch) {
        rows = batch;
        if (batch <= room) return;
        gpu.finish();
        tfcuda::graph_clear(gpu.ctx);
        room = batch;
        for (Buffer* b : {&talker.keys, &talker.values, &sub.keys, &sub.values, &codes, &hiddens}) {
            Buffer drop;
            std::swap(drop.ptr, b->ptr);
            std::swap(drop.bytes, b->bytes);
        }
        talker.capacity = sub.capacity = 0;
        for (Stack* s : {&talker, &sub}) {
            alloc(s->x, size_t(seats()) * s->dim, 4);
            alloc(s->qkv, size_t(seats()) * qkv_dim, 4);
            alloc(s->q, size_t(room) * q_dim, 4);
            alloc(s->a, size_t(seats()) * q_dim, 4);
            alloc(s->act, size_t(seats()) * s->ffn, 4);
        }
        alloc(state, sizeof(AsrState) * room, 1);
        alloc(seen, size_t(room) * shape.vocab, 1);
        alloc(logits, size_t(room) * shape.vocab, 4);
        alloc(hidden, size_t(room) * shape.dim, 4);
        alloc(normed, size_t(room) * 4096, 4);
        alloc(arrivals, size_t(room) * kv_heads, 4);
        alloc(squares, size_t(8) * shape.dim / 16, 4);
        alloc(factors, 2 * seats(), 4);
        gpu.check_cuda(cudaMemsetAsync(arrivals.ptr, 0, size_t(room) * kv_heads * 4, gpu.ctx.stream), "CUDA setup");
        resize(sub, decode_tile, 0);
    }

    // All matrices of the steps, or none if one needs more than 12 bits or finds no memory.
    bool pack_all() {
        struct Job { Packed* to; View from; int rows, cols; bool gates; };
        std::vector<Job> jobs{{&p_head, head, shape.vocab, shape.dim, false}, {&p_proj, proj, shape.sub_dim, shape.dim, false}};
        for (int g = 0; g + 1 < tts_groups; ++g) {
            jobs.push_back({&p_sub_heads[g], shift(sub_heads, size_t(g) * shape.sub_vocab * shape.sub_dim * 2), shape.sub_vocab, shape.sub_dim, false});
        }
        for (Stack* s : {&talker, &sub}) {
            for (Layer& l : s->layers) {
                jobs.push_back({&l.p_qkv, l.qkv, qkv_dim, s->dim, false});
                jobs.push_back({&l.p_out, l.out, s->dim, q_dim, false});
                jobs.push_back({&l.p_gu, l.gu, 2 * s->ffn, s->dim, true});
                jobs.push_back({&l.p_down, l.down, s->dim, s->ffn, false});
            }
        }
        size_t total = 0;
        for (const Job& j : jobs) {
            if (j.rows % 16 || j.cols % 256 || (j.cols > 4096 && j.cols % 512)) return false;
            total += size_t(j.rows) * j.cols / 2 * 3;
        }
        if (cudaMalloc(&dense.ptr, total) != cudaSuccess) return false;
        dense.bytes = total;
        size_t at = 0;
        for (const Job& j : jobs) {
            *j.to = {at_of(dense, at), j.rows, j.cols, 0};
            at += size_t(j.rows) * j.cols / 2 * 3;
            if (!gpu.pack(j.from.ptr, *j.to, j.gates, logits.ptr)) {
                gpu.finish();
                Buffer drop;
                std::swap(drop.ptr, dense.ptr);
                return false;
            }
        }
        gpu.prepare_dense(shape.vocab);
        gpu.finish();
        return true;
    }

    void gemv(int epi, View st, View x, View scale, View w, View y, int n, int k) {
        View none{nullptr};
        gpu.run_gemv(0, epi, {ceil_div(n, 16)}, {128}, st, x, scale, w, none, none, none, none, y, AsrGemvParams{n, k, 0, 0});
    }

    // y = W x or y += W x or SwiGLU for every row. The input is FP16 if wide(), times `scale`.
    bool wide() const { return rows > 8; }
    // next: the product that comes after this one, whose weights it asks for.
    void project(View x, const Packed& m, int epi, View y, const Packed& next, float scale = 1) {
        const int columns = m.cols > 4096 ? 512 : 256;
        const CudaBackend::AsrDense p{m.rows, m.cols, epi, m.dense / scale};
        if (wide()) {
            gpu.run(k_wide[(columns == 512 ? 2 : 0) + (rows > 16)], {m.rows / 16}, {m.cols / columns * 32}, x, m.w, y, p, rows, float(swiglu_scale), ahead(next));
        } else {
            const int tiles = m.cols > 4096 ? 32 : m.cols > 1024 ? 16 : 8;
            gpu.run(k_project[tiles / 16], {m.rows / 16}, {m.cols / (16 * tiles) * 32}, x, m.w, y, p, rows, ahead(next));
        }
    }
    void normed_project(View x, View norm, const Packed& m, int epi, View y, const Packed& next) {
        gpu.run(k_norm, {rows}, {128}, at_of(state), x, norm, at_of(normed), factor(turn), m.cols, int(wide()));
        project(at_of(normed), m, epi, y, next);
    }
    struct Ahead { const void* w; int pieces; };  // as TtsAhead
    // 1.5 MB take 3 us to arrive on an A10G, about as long as one kernel takes to end and the next to start. A frame of one
    // text took 9.39 ms with these, 9.49 with 1 MB, 9.44 with 2 MB, 9.56 with 3 MB and 10.07 without hints.
    static Ahead ahead(const Packed& m) { return {m.w.ptr, int(std::min(size_t(m.rows) * m.cols / 2 * 3, size_t(3) << 19) / 32)}; }
    // Up to four texts have two rows each at the start of a frame.
    int seats() const { return std::max(room, 8); }
    View factor(int half) { return at_of(factors, size_t(half) * seats() * 4); }
    // x += W a, and what chained() needs for the norm of the new x with these weights.
    void residual(View a, const Packed& m, View x, View norm, const Packed& next) {
        const int columns = m.cols > 4096 ? 512 : 256;
        gpu.run(k_residual[columns == 512], {m.rows / 16}, {m.cols / columns * 32}, a, m.w, x, norm, factor(turn), at_of(normed), at_of(squares),
                CudaBackend::AsrDense{m.rows, m.cols, 1, m.dense}, rows, ahead(next));
    }
    // normed_project() after residual(), for the rows from `row` on.
    void chained(const Packed& m, int epi, View y, const Packed& next, int row = 0) {
        gpu.run(k_normed[m.cols > 1024], {m.rows / 16}, {256}, at_of(normed, size_t(row) * m.cols * 4), m.w, y, at_of(squares, size_t(row) * m.cols / 4),
                shift(factor(turn), row * 4), shift(factor(1 - turn), row * 4), CudaBackend::AsrDense{m.rows, m.cols, epi, m.dense}, rows, shape.eps, ahead(next));
        turn = 1 - turn;
    }

    // As step(), for the weights of 12 bits and any number of rows. at: their place, or -1 for that of their states. begun:
    // whether the norm of x is there already. after, next: the weights of the norm and of the product that come next. With
    // more than eight rows the inputs are FP16, and norms have kernels. texts: 0, or half the rows if those are the first two
    // positions of so many texts.
    void step_rows(Stack& s, int at, bool begun, View after, const Packed& next, int texts = 0) {
        const size_t pitch = size_t(texts ? texts : rows) * kv_dim * s.capacity * 2;
        const int chunks = ceil_div(s.capacity, decode_tile);
        const View st = at_of(state), x = at_of(s.x), qkv = at_of(s.qkv), a = at_of(s.a), act = at_of(s.act);
        turn = 0;
        for (size_t i = 0; i < s.layers.size(); ++i) {
            const Layer& l = s.layers[i];
            const bool last = i + 1 == s.layers.size();
            const Packed& then = last ? next : s.layers[i + 1].p_qkv;
            if (i == 0 && begun) project(at_of(normed), l.p_qkv, 0, qkv, l.p_out);
            else if (i == 0 || wide()) normed_project(x, l.in, l.p_qkv, 0, qkv, l.p_out);
            else chained(l.p_qkv, 0, qkv, l.p_out);
            const AsrDecAttnParams p{heads, kv_heads, s.capacity, chunks, text_scale};
            const View keys = at_of(s.keys, i * pitch), values = at_of(s.values, i * pitch);
            if (texts) gpu.run(k_pair, {kv_heads, texts}, {256}, qkv, rope, l.q_norm, l.k_norm, keys, values, a, p, texts, shape.eps);
            else gpu.run(k_attention, {chunks, kv_heads, rows}, {256}, st, at, qkv, rope, l.q_norm, l.k_norm, at_of(s.q), keys, values, at_of(s.part), at_of(arrivals), a, int(wide()), p, shape.eps);
            if (wide()) {
                project(a, l.p_out, 1, x, l.p_gu);
                normed_project(x, l.post, l.p_gu, 2, act, l.p_down);
                project(act, l.p_down, 1, x, then, float(swiglu_scale));
            } else {
                residual(a, l.p_out, x, l.post, l.p_gu);
                chained(l.p_gu, 2, act, l.p_down);
                residual(act, l.p_down, x, last ? after : s.layers[i + 1].in, then);
            }
        }
    }

    // Logits from the residual x that step_rows() left in the rows from `row` on.
    void logits_rows(View x, View norm, const Packed& m, const Packed& next, int row = 0) {
        if (wide()) normed_project(x, norm, m, 0, at_of(logits), next);
        else chained(m, 0, at_of(logits), next, row);
    }

    // One row, with weights of 16 bits.
    void step(Stack& s, View st) {
        const size_t pitch = size_t(kv_dim) * s.capacity * 2;
        const int chunks = ceil_div(s.capacity, decode_tile);
        const View none{nullptr}, x = at_of(s.x), qkv = at_of(s.qkv), q = at_of(s.q), a = at_of(s.a), act = at_of(s.act), part = at_of(s.part);
        const AsrQkv qp{1, heads, kv_heads, s.capacity, shape.eps};
        const AsrDecAttnParams ap{heads, kv_heads, s.capacity, chunks, text_scale};
        for (size_t i = 0; i < s.layers.size(); ++i) {
            const Layer& l = s.layers[i];
            const View k = at_of(s.keys, i * pitch), v = at_of(s.values, i * pitch);
            gemv(0, st, x, l.in, l.qkv, qkv, qkv_dim, s.dim);
            gpu.run(Kernel::decode_rope, {heads + 2 * kv_heads}, {32}, st, qkv, rope, l.q_norm, l.k_norm, q, k, v, qp);
            gpu.run(Kernel::dec_attn_split, {chunks, kv_heads}, {128}, st, q, k, v, part, ap);
            gpu.run(Kernel::dec_attn_merge, {heads}, {128}, st, part, a, ap);
            gemv(1, st, a, none, l.out, x, s.dim, q_dim);
            gemv(2, st, x, l.post, l.gu, act, s.ffn, s.dim);
            gemv(1, st, act, none, l.down, x, s.dim, s.ffn);
        }
    }

    // The next token of the talker, from the residual of its last position, which a prompt or a step has left.
    void token(View draws, bool prompt) {
        const View st = at_of(state);
        gpu.run(k_hidden, {rows}, {256}, st, at_of(talker.x), norm, proj_bias, at_of(hidden), at_of(hiddens), at_of(sub.x), rows);
        if (packed && prompt) normed_project(at_of(talker.x), norm, p_head, 0, at_of(logits), p_proj);
        else if (packed) logits_rows(at_of(talker.x), norm, p_head, p_proj);
        else gemv(0, st, at_of(talker.x), norm, head, at_of(logits), shape.vocab, shape.dim);
        gpu.run(k_token, {rows}, {256}, st, at_of(call), at_of(logits), draws, at_of(seen), at_of(codes), rows);
    }

    // The 15 other codes of the frame, then the talker on their sum.
    void frame(View draws) {
        const View st = at_of(state);
        auto small = [&](int i) {
            if (packed) step_rows(sub, i, i > 0, sub_norm, i ? p_sub_heads[i - 1] : sub.layers[0].p_qkv);
            else step(sub, at_of(sub_states, i * sizeof(AsrState)));
        };
        if (packed) {
            // Its input and its output are FP32, and it is too small for the reading of its weights to count.
            for (int b = 0; b < rows; b += 8)
                gpu.run(k_project[1], {p_proj.rows / 16}, {p_proj.cols / 8}, at_of(hidden, size_t(b) * shape.dim * 4), p_proj.w,
                        at_of(sub.x, size_t(b) * shape.sub_dim * 4), CudaBackend::AsrDense{p_proj.rows, p_proj.cols, 1, p_proj.dense}, std::min(8, rows - b), ahead(sub.layers[0].p_qkv));
        } else {
            gemv(1, st, at_of(hidden), View{nullptr}, proj, at_of(sub.x), shape.sub_dim, shape.dim);
        }
        const int n = rows;
        const bool pairs = packed && 2 * n <= 8;
        if (pairs) {
            // The first two positions in one pass over the weights: the state of the talker, and its code in the rows behind.
            const View x = at_of(sub.x), g = sub.layers[0].in;
            gpu.run(k_norm, {n}, {128}, st, x, g, at_of(normed), factor(0), shape.sub_dim, 0);
            gpu.run(k_first, {n}, {256}, st, first_table, shift(x, size_t(n) * shape.sub_dim * 4), g, at_of(normed, size_t(n) * shape.sub_dim * 4), shift(factor(0), n * 4), 0);
            rows = 2 * n;
            step_rows(sub, 0, true, sub_norm, p_sub_heads[0], n);
            rows = n;
        } else {
            small(0);
            gpu.run(k_first, {rows}, {256}, st, first_table, at_of(sub.x), sub.layers[0].in, at_of(normed), factor(0), int(wide()));
        }
        for (int g = 1; g < tts_groups; ++g) {
            const bool paired = g == 1 && pairs;
            if (!paired) small(g);
            if (packed) logits_rows(at_of(sub.x), sub_norm, p_sub_heads[g - 1], (g + 1 < tts_groups ? sub : talker).layers[0].p_qkv, paired ? n : 0);
            else gemv(0, st, at_of(sub.x), sub_norm, shift(sub_heads, size_t(g - 1) * shape.sub_vocab * shape.sub_dim * 2),
                      at_of(logits), shape.sub_vocab, shape.sub_dim);
            gpu.run(k_code, {rows}, {256}, st, at_of(call), at_of(logits), draws,
                    shift(tables, size_t(g - 1) * shape.sub_vocab * shape.sub_dim * 4), at_of(codes), at_of(sub.x), sub.layers[0].in, at_of(normed), factor(0), int(wide()), g, rows);
        }
        gpu.run(k_frame, {ceil_div(shape.dim, 256), rows}, {256}, st, at_of(call), first, others, at_of(texts), at_of(codes), at_of(talker.x), rows);
        if (packed) step_rows(talker, -1, false, norm, p_head);
        else step(talker, st);
    }

    // Prompts of several rows without padding, in parts of some thousand positions.
    void prefill_rows(const float* embeds, const int* lengths) {
        const int d = shape.dim, f = shape.ffn;
        const size_t cache = size_t(kv_dim) * talker.capacity * 2, pitch = cache * rows;
        for (int first = 0, last = 0; first < rows; first = last) {
            int m = 0;
            std::vector<std::array<int, 2>> where, span;
            for (; last < rows && (last == first || m + lengths[last] <= 8192); ++last) {
                span.push_back({m, lengths[last]});
                for (int t = 0; t < lengths[last]; ++t) where.push_back({last, t});
                m += lengths[last];
            }
            alloc(place, m, 8);
            alloc(spans, rows, 8);
            gpu.upload(at_of(place), where.data(), size_t(m) * 8);
            gpu.upload(at_of(spans), span.data(), span.size() * 8);
            prompt_room(m);
            copy(res.ptr, embeds, size_t(m) * d * 4);
            embeds += size_t(m) * d;
            for (size_t i = 0; i < talker.layers.size(); ++i) {
                const Layer& l = talker.layers[i];
                const View k = at_of(talker.keys, i * pitch), v = at_of(talker.values, i * pitch);
                prompt_gemms(l, m, f, [&] {
                    gpu.run(k_prompt_rope, {(heads + 2 * kv_heads) * m}, {32}, at_of(p_qkv), at_of(place), rope, l.q_norm, l.k_norm, at_of(p_q), k, v,
                            AsrQkv{m, heads, kv_heads, talker.capacity, shape.eps});
                    int most = 0;
                    for (const auto& s : span) most = std::max(most, s[1]);
                    gpu.run(k_prompt_flash, {ceil_div(most, CudaBackend::query_tile), heads, last - first}, {64}, at_of(p_q), shift(k, first * cache),
                            shift(v, first * cache), at_of(p_a), at_of(spans), AsrAttention{0, 0, heads, kv_heads, talker.capacity, text_scale});
                });
            }
            for (int b = first; b < last; ++b)
                copy(static_cast<float*>(talker.x.ptr) + size_t(b) * d, static_cast<float*>(res.ptr) + size_t(span[b - first][0] + lengths[b] - 1) * d, size_t(d) * 4);
        }
    }

    void prompt_room(int m) {
        alloc(res, size_t(m) * shape.dim, 4);
        alloc(xn, size_t(m) * shape.dim, 2);
        alloc(p_qkv, size_t(m) * qkv_dim, 4);
        alloc(p_q, size_t(m) * q_dim, 2);
        alloc(p_a, size_t(m) * q_dim, 2);
        alloc(p_gu, size_t(m) * 2 * shape.ffn, 2);
        alloc(p_act, size_t(m) * shape.ffn, 2);
    }

    // A layer of the talker for m positions. attend: from p_qkv to p_a.
    template <class Attend>
    void prompt_gemms(const Layer& l, int m, int f, Attend attend) {
        const int d = shape.dim;
        auto rms = [&](View w) { gpu.run(Kernel::rmsnorm_f16, {m}, {128}, at_of(res), w, at_of(xn), AsrNormParams{m, d, shape.eps}); };
        rms(l.in);
        gpu.gemm(at_of(xn), l.qkv, at_of(p_qkv), m, qkv_dim, d, true, false, 1);
        attend();
        gpu.gemm(at_of(p_a), l.out, at_of(res), m, d, q_dim, true, true, 1);
        rms(l.post);
        gpu.gemm(at_of(xn), l.gu, at_of(p_gu), m, 2 * f, d, false, false, 1);
        gpu.run(Kernel::swiglu_f16, {ceil_div(f / 4, 64), ceil_div(m, 4)}, {64, 4}, at_of(p_gu), at_of(p_act), AsrActParams{m, f, swiglu_scale});
        gpu.gemm(at_of(p_act), l.down, at_of(res), m, d, f, true, true, 1 / swiglu_scale);
    }

    void prefill(const float* embeds, int m) {
        const int d = shape.dim;
        prompt_room(m);
        copy(res.ptr, embeds, size_t(m) * d * 4);
        const size_t pitch = size_t(kv_dim) * talker.capacity * 2;
        for (size_t i = 0; i < talker.layers.size(); ++i) {
            const Layer& l = talker.layers[i];
            const View k = at_of(talker.keys, i * pitch), v = at_of(talker.values, i * pitch);
            prompt_gemms(l, m, shape.ffn, [&] {
                gpu.run(Kernel::prefill_rope, {(heads + 2 * kv_heads) * m}, {32}, at_of(p_qkv), rope, l.q_norm, l.k_norm, at_of(p_q), k, v,
                        AsrQkv{m, heads, kv_heads, talker.capacity, shape.eps});
                gpu.run(Kernel::text_flash, {ceil_div(m, CudaBackend::query_tile), heads}, {64}, at_of(p_q), k, v, at_of(p_a),
                        AsrAttention{0, m, heads, kv_heads, talker.capacity, text_scale});
            });
        }
        copy(talker.x.ptr, static_cast<float*>(res.ptr) + size_t(m - 1) * d, size_t(d) * 4);
    }
};

template <class F>
int tts_invoke(void* ptr, F&& fn) {
    last_error.clear();
    if (!ptr) { last_error = "Invalid Qwen3-TTS handle"; return -1; }
    auto* e = static_cast<TtsEngine*>(ptr);
    TFCUDA_GUARD_CALL((&e->gpu), last_error, -1);
    try {
        return fn(*e);
    } catch (const std::exception& error) {
        e->gpu.abort();
        last_error = error.what();
        return -1;
    }
}
}  // namespace

extern "C" {

void* tf_qwen3_tts_create(const char* shader, const TtsShape* shape, const void* const* weights, int count) {
    last_error.clear();
    try {
        require(shape && weights, "Missing Qwen3-TTS weights");
        return new TtsEngine(shader, *shape, weights, count);
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

// Whether the steps read weights of 12 bits.
int tf_qwen3_tts_packed(void* h) {
    return tts_invoke(h, [&](TtsEngine& e) { return e.packed ? 1 : 0; });
}

void tf_qwen3_tts_destroy(void* ptr) { delete static_cast<TtsEngine*>(ptr); }

int tf_qwen3_tts_generate(void* h, const float* embeds, const int* lengths, int batch, const float* text, const TtsCall* call, int max_steps,
                          const float* draws, TtsDraw draw, void* draw_ctx, void* draw_stream) {
    return tts_invoke(h, [&](TtsEngine& e) {
        require(call != nullptr, "Missing Qwen3-TTS options");
        return e.generate(embeds, lengths, batch, text, *call, max_steps, draws, draw, draw_ctx, draw_stream);
    });
}

int tf_qwen3_tts_last_logits(void* h, float* out) {
    return tts_invoke(h, [&](TtsEngine& e) { require(out != nullptr, "Missing output"); e.last_logits(out); return 0; });
}

int tf_qwen3_tts_results(void* h, int* codes, float* hidden, int tokens) {
    return tts_invoke(h, [&](TtsEngine& e) { e.results(codes, hidden, tokens); return 0; });
}

}  // extern "C"
