// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Vocoder Engine (tf_vocoder_engine.mm)
// Covers Package 10: Vocos (ConvNeXt-1D + GPU ISTFT) & BigVGAN (ConvTranspose1d + SnakeBeta MRF)

#import "tf_metal_p90_rt.h"

namespace {

struct VocConv1dParams  { int B, T_in, T_out, C_in, C_out, K, stride, pad, dil, groups, has_bias; };
struct VocConvT1dParams { int B, T_in, T_out, C_in, C_out, K, stride, pad; };
struct VocSnakeParams   { int M, C, log_scale, has_beta; };
struct VocAxpbyParams   { float wd, ws; int n; };
struct VocWindowsParams { int B, T, C, K, by_channel; };
struct VocNormParams    { int B, T, C; float eps; };
struct VocProductParams { int M, N, K; };
struct VocOverlapParams { int B, T, n_fft, hop, trim; };

constexpr int MODE_VOCOS = 0; // else BigVGAN

// The weights of a block of Vocos, all in FP32. taps: [7, dim], the second product has the layer scale in it.
struct VocosLayerOffs { NSUInteger taps = 0, dw_b = 0, ln_w = 0, ln_b = 0, pw1_w = 0, pw1_b = 0, pw2_w = 0, pw2_b = 0; };
enum VocEnd { VOC_STORE = 0, VOC_GELU = 1, VOC_ADD = 2 };
struct BgvResBlockOffs {
    int k = 3;
    std::vector<int> dils;
    std::vector<NSUInteger> a1, b1, c1_w, c1_b, a2, b2, c2_w, c2_b;
};
struct BgvUpStageOffs {
    int c_in = 0, c_out = 0, k = 8, stride = 4;
    NSUInteger a = 0, b = 0, up_w = 0, up_b = 0;
    std::vector<BgvResBlockOffs> resblocks;
};

static thread_local std::string g_last_error;

struct VocoderMetalEngine {
    tfp90::MetalBase mb;
    int mode = MODE_VOCOS, in_c = 100;
    int dim = 512, mid_dim = 1536, num_layers = 8, stem_k = 704;
    int n_fft = 1024, hop = 256;
    bool same = false; // as many hops of samples as there are frames, and not one less
    float ln_eps = 1e-6f;
    int up_init_c = 512, log_scale = 1, has_beta = 1;
    std::vector<int> up_rates, up_kernels, res_kernels, res_dils;

    NSUInteger stem_w = 0, stem_b = 0, stem_ln_w = 0, stem_ln_b = 0;
    NSUInteger out_ln_w = 0, out_ln_b = 0, head_w = 0, head_b = 0, window = 0, turns = 0;
    std::vector<VocosLayerOffs> v_layers;
    id<MTLComputePipelineState> p_windows = nil, p_norm[2] = {nil, nil}, p_inverse = nil, p_overlap = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> products;
    id<MTLBuffer> v_rows = nil, v_x = nil, v_y = nil, v_mid = nil, v_frames = nil;

    NSUInteger pre_w = 0, pre_b = 0, post_a = 0, post_b = 0, post_w = 0, post_b_conv = 0;
    std::vector<BgvUpStageOffs> bgv_stages;

    id<MTLComputePipelineState> p_conv1d = nil, p_conv_t1d = nil, p_snake = nil, p_axpby = nil, p_tanh = nil, p_copy = nil;

    id<MTLBuffer> b_in = nil, b_a = nil, b_b = nil, b_c = nil, b_d = nil;
    id<MTLBuffer> b_mrf = nil, b_wav = nil;
    size_t cap_in = 0, cap_act = 0, cap_wav = 0;

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_act = 0;
        mb.drop({ &b_in, &b_a, &b_b, &b_c, &b_d, &b_mrf, &b_wav, &v_rows, &v_x, &v_y, &v_mid, &v_frames });
        return -1;
    }

    // false: no memory, see g_last_error.
    bool ensure_bufs(int B, int T_in, int T_wav) {
        size_t max_t = (size_t)T_in;
        for (int u : up_rates) max_t *= (size_t)u;
        size_t need_act = (size_t)B * max_t * up_init_c * 4;
        mb.ensure_buf(b_in, cap_in, (size_t)B * T_in * in_c * 4);
        if (cap_act < need_act) {
            cap_act = need_act;
            b_a = mb.alloc(need_act); b_b = mb.alloc(need_act);
            b_c = mb.alloc(need_act); b_d = mb.alloc(need_act); b_mrf = mb.alloc(need_act);
        }
        mb.ensure_buf(b_wav, cap_wav, (size_t)B * std::max(T_wav, 1) * 4);
        return mb.has_room(g_last_error);
    }

    // The products take so many rows at a time, for which both factors fit into the last cache of an M1.
    int part_rows() const { return std::min(1008, 2200000 / std::max({dim, mid_dim, stem_k}) / 24 * 24); }
    // The products take no less than nine rows. The buffers have room for the rows that a small part takes too many.
    static constexpr int kLeast = 9;

    size_t samples(int T) const { return (size_t)(same ? T : T - 1) * hop; }

    // Makes room for B items of T frames. false: the GPU has none.
    bool reserve(int B, int T) {
        const size_t rows = (size_t)B * T + kLeast, part = std::min<size_t>(rows, part_rows() + kLeast);
        return mb.reserve({ { &v_rows, rows * stem_k * 4 }, { &v_x, rows * dim * 4 }, { &v_y, rows * dim * 4 },
                            { &v_mid, part * std::max(mid_dim, n_fft + 2) * 4 }, { &v_frames, rows * n_fft * 4 } });
    }

    // The tile for a product, and its kernel. nil: this GPU cannot run it.
    id<MTLComputePipelineState> product(VocEnd end, const tfmetal::BlockTile& t) {
        char name[32];
        snprintf(name, sizeof(name), "voc_product_%dx%dx%d", t.rows, t.outputs, t.unit);
        const std::string key = std::string(name) + "/" + std::to_string(end) + (t.down ? "d" : "");
        const auto it = products.find(key);
        if (it != products.end()) return it->second;
        const int ends[] = { end };
        const bool down[] = { t.down };
        id<MTLComputePipelineState> pso = t.rows && t.parts == 1
            ? tfmetal::make_pipeline(mb.ctx, [NSString stringWithUTF8String:name], ends, 1, down, 1, 52, 51) : nil;
        return products[key] = pso && pso.threadExecutionWidth == 32 ? pso : nil;
    }
    tfmetal::BlockTile tile(int M, int N, int K) const {
        return tfmetal::block_tile([mb.ctx.device supportsFamily:MTLGPUFamilyApple9], M, N, K, false, true);
    }
    // Whether the product can be computed for every number of rows, of which the choice of the tile depends.
    bool has_product(VocEnd end, int N, int K) {
        for (int M : { kLeast, part_rows() }) {
            if (!product(end, tile(M, N, K))) return false;
        }
        return true;
    }

    typedef std::initializer_list<std::pair<id<MTLBuffer>, NSUInteger>> Buffers;
    id<MTLComputeCommandEncoder> bind(Buffers buffers) {
        id<MTLComputeCommandEncoder> e = mb.cenc();
        NSUInteger i = 0;
        for (const auto& b : buffers) [e setBuffer:b.first offset:b.second atIndex:i++];
        return e;
    }

    void encode_product(VocEnd end, id<MTLBuffer> x, NSUInteger x_off, NSUInteger w, NSUInteger b, id<MTLBuffer> out, NSUInteger out_off, int M, int N, int K) {
        id<MTLBuffer> W = mb.weights.buf;
        const tfmetal::BlockTile t = tile(M, N, K);
        const VocProductParams p { M, N, K };
        id<MTLComputeCommandEncoder> e = bind({ { x, x_off }, { W, w }, { W, b }, { out, out_off } });
        [e setBytes:&p length:sizeof(p) atIndex:4];
        tfmetal::dispatch_blocks(e, product(end, t), t, M, N);
    }

    // y = norm(x), after the convolution of a block if there is one.
    void encode_norm(const VocosLayerOffs* conv, id<MTLBuffer> x, NSUInteger scale, NSUInteger shift, id<MTLBuffer> y, int B, int T) {
        id<MTLBuffer> W = mb.weights.buf;
        const VocNormParams p { B, T, dim, ln_eps };
        const NSUInteger lanes = (NSUInteger)dim / 4;
        id<MTLComputeCommandEncoder> e = bind({ { x, 0 }, { W, conv ? conv->taps : 0 }, { W, conv ? conv->dw_b : 0 }, { W, scale }, { W, shift }, { y, 0 } });
        [e setBytes:&p length:sizeof(p) atIndex:6];
        [e setThreadgroupMemoryLength:(lanes + 31) / 32 * 64 atIndex:0];
        [e setComputePipelineState:p_norm[conv ? 1 : 0]];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(T + 7) / 8, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
    }

    // B items of T frames, FP32, [B, C, T] if by_channel, else [B, T, C]. Room for them is reserved.
    bool vocos(id<MTLBuffer> mel, NSUInteger mel_off, bool by_channel, int B, int T, id<MTLBuffer> out, NSUInteger out_off) {
        @autoreleasepool {
            const int M = B * T, D = dim, part = part_rows();
            const NSUInteger row = (NSUInteger)D * 4;
            const auto each_part = [&](auto encode) {
                for (int from = 0; from < M; from += part) encode((NSUInteger)from, std::max(std::min(M - from, part), kLeast));
            };
            mb.begin_pass();
            {
                const VocWindowsParams p { B, T, in_c, stem_k, by_channel ? 1 : 0 };
                id<MTLComputeCommandEncoder> e = bind({ { mel, mel_off }, { v_rows, 0 } });
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mb.disp_threads_2d(p_windows, stem_k - 6 * in_c, M);
            }
            each_part([&](NSUInteger from, int rows) {
                encode_product(VOC_STORE, v_rows, from * stem_k * 4, stem_w, stem_b, v_y, from * row, rows, D, stem_k);
            });
            encode_norm(nullptr, v_y, stem_ln_w, stem_ln_b, v_x, B, T);
            for (const VocosLayerOffs& l : v_layers) {
                encode_norm(&l, v_x, l.ln_w, l.ln_b, v_y, B, T);
                each_part([&](NSUInteger from, int rows) {
                    encode_product(VOC_GELU, v_y, from * row, l.pw1_w, l.pw1_b, v_mid, 0, rows, mid_dim, D);
                    encode_product(VOC_ADD, v_mid, 0, l.pw2_w, l.pw2_b, v_x, from * row, rows, D, mid_dim);
                });
            }
            encode_norm(nullptr, v_x, out_ln_w, out_ln_b, v_y, B, T);
            id<MTLBuffer> W = mb.weights.buf;
            each_part([&](NSUInteger from, int rows) {
                encode_product(VOC_STORE, v_y, from * row, head_w, head_b, v_mid, 0, rows, n_fft + 2, D);
                id<MTLComputeCommandEncoder> e = bind({ { v_mid, 0 }, { W, window }, { W, turns }, { v_frames, from * n_fft * 4 } });
                [e setComputePipelineState:p_inverse];
                [e setThreadgroupMemoryLength:(NSUInteger)(n_fft / 2 + 2) * 8 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)std::min(M - (int)from, part), 1, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger)n_fft / 16, 1, 1)];
            });
            const VocOverlapParams p { B, T, n_fft, hop, (same ? n_fft - hop : n_fft) / 2 };
            id<MTLComputeCommandEncoder> e = bind({ { v_frames, 0 }, { W, window }, { out, out_off } });
            [e setBytes:&p length:sizeof(p) atIndex:3];
            mb.disp_threads_2d(p_overlap, (int)(samples(T) / 4), B, 64, 1);
            return mb.finish_pass(g_last_error);
        }
    }

    // The same from and to the host.
    int forward_vocos(const float* mel_ntc, int B, int T, float* wav_out, int* out_len, double* out_ms) {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t bytes = (size_t)B * samples(T) * 4;
        if (!reserve(B, T)) { g_last_error = "No memory for " + std::to_string(B) + " items of " + std::to_string(T) + " frames"; return failed(); }
        mb.ensure_buf(b_in, cap_in, (size_t)B * T * in_c * 4);
        mb.ensure_buf(b_wav, cap_wav, bytes);
        if (!mb.has_room(g_last_error)) return failed();
        std::memcpy([b_in contents], mel_ntc, (size_t)B * T * in_c * 4);
        if (!vocos(b_in, 0, false, B, T, b_wav, 0)) return failed();
        std::memcpy(wav_out, [b_wav contents], bytes);
        if (out_len) *out_len = (int)samples(T);
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int forward_bigvgan(const float* mel_ntc, int B, int T_in, float* wav_out, int* out_len, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int T_wav = T_in;
            for (int u : up_rates) T_wav *= u;
            if (!ensure_bufs(B, T_in, T_wav)) return failed();
            id<MTLBuffer> W = mb.weights.buf;
            std::memcpy([b_in contents], mel_ntc, (size_t)B * T_in * in_c * 4);

            mb.begin_pass();
            id<MTLBuffer> cur_a = b_a, cur_mrf = b_mrf;
            int cur_T = T_in, cur_C = up_init_c;
            {
                VocConv1dParams cp { B, T_in, T_in, in_c, cur_C, 7, 1, 3, 1, 1, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_in offset:0 atIndex:0];
                [e setBuffer:W offset:pre_w atIndex:1];
                [e setBuffer:W offset:pre_b atIndex:2];
                [e setBuffer:cur_a offset:0 atIndex:3];
                [e setBytes:&cp length:sizeof(cp) atIndex:4];
                mb.disp_threads_2d(p_conv1d, cur_C, B * cur_T);
            }
            for (size_t s = 0; s < bgv_stages.size(); ++s) {
                const auto& st = bgv_stages[s];
                int M = B * cur_T;
                {
                    VocSnakeParams sp { M, cur_C, log_scale, has_beta };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:cur_a offset:0 atIndex:0];
                    [e setBuffer:W offset:st.a atIndex:1];
                    [e setBuffer:has_beta ? W : mb.dummy offset:has_beta ? st.b : 0 atIndex:2];
                    [e setBuffer:b_b offset:0 atIndex:3];
                    [e setBytes:&sp length:sizeof(sp) atIndex:4];
                    mb.disp_threads_2d(p_snake, cur_C, M);
                }
                int next_T = cur_T * st.stride, next_C = st.c_out, pad = (st.k - st.stride) / 2;
                {
                    VocConvT1dParams tp { B, cur_T, next_T, cur_C, next_C, st.k, st.stride, pad };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_b offset:0 atIndex:0];
                    [e setBuffer:W offset:st.up_w atIndex:1];
                    [e setBuffer:W offset:st.up_b atIndex:2];
                    [e setBuffer:cur_a offset:0 atIndex:3];
                    [e setBytes:&tp length:sizeof(tp) atIndex:4];
                    mb.disp_threads_2d(p_conv_t1d, next_C, B * next_T);
                }
                cur_T = next_T; cur_C = next_C;
                int M_cur = B * cur_T, n_el = M_cur * cur_C;
                int n_rb = (int)st.resblocks.size();
                float inv_rb = 1.0f / (float)n_rb;
                for (int r = 0; r < n_rb; ++r) {
                    const auto& rb = st.resblocks[r];
                    {
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:cur_a offset:0 atIndex:0];
                        [e setBuffer:b_c offset:0 atIndex:1];
                        [e setBytes:&n_el length:sizeof(int) atIndex:2];
                        mb.disp_threads_1d(p_copy, n_el);
                    }
                    for (size_t di = 0; di < rb.dils.size(); ++di) {
                        int dil = rb.dils[di], rpad1 = (rb.k * dil - dil) / 2, rpad2 = (rb.k - 1) / 2;
                        {
                            VocSnakeParams sp { M_cur, cur_C, log_scale, has_beta };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_c offset:0 atIndex:0];
                            [e setBuffer:W offset:rb.a1[di] atIndex:1];
                            [e setBuffer:has_beta ? W : mb.dummy offset:has_beta ? rb.b1[di] : 0 atIndex:2];
                            [e setBuffer:b_b offset:0 atIndex:3];
                            [e setBytes:&sp length:sizeof(sp) atIndex:4];
                            mb.disp_threads_2d(p_snake, cur_C, M_cur);
                        }
                        {
                            VocConv1dParams cp1 { B, cur_T, cur_T, cur_C, cur_C, rb.k, 1, rpad1, dil, 1, 1 };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_b offset:0 atIndex:0];
                            [e setBuffer:W offset:rb.c1_w[di] atIndex:1];
                            [e setBuffer:W offset:rb.c1_b[di] atIndex:2];
                            [e setBuffer:b_d offset:0 atIndex:3];
                            [e setBytes:&cp1 length:sizeof(cp1) atIndex:4];
                            mb.disp_threads_2d(p_conv1d, cur_C, M_cur);
                        }
                        {
                            VocSnakeParams sp { M_cur, cur_C, log_scale, has_beta };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_d offset:0 atIndex:0];
                            [e setBuffer:W offset:rb.a2[di] atIndex:1];
                            [e setBuffer:has_beta ? W : mb.dummy offset:has_beta ? rb.b2[di] : 0 atIndex:2];
                            [e setBuffer:b_b offset:0 atIndex:3];
                            [e setBytes:&sp length:sizeof(sp) atIndex:4];
                            mb.disp_threads_2d(p_snake, cur_C, M_cur);
                        }
                        {
                            VocConv1dParams cp2 { B, cur_T, cur_T, cur_C, cur_C, rb.k, 1, rpad2, 1, 1, 1 };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_b offset:0 atIndex:0];
                            [e setBuffer:W offset:rb.c2_w[di] atIndex:1];
                            [e setBuffer:W offset:rb.c2_b[di] atIndex:2];
                            [e setBuffer:b_d offset:0 atIndex:3];
                            [e setBytes:&cp2 length:sizeof(cp2) atIndex:4];
                            mb.disp_threads_2d(p_conv1d, cur_C, M_cur);
                        }
                        {
                            VocAxpbyParams ap { 1.0f, 1.0f, n_el };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_c offset:0 atIndex:0];
                            [e setBuffer:b_d offset:0 atIndex:1];
                            [e setBytes:&ap length:sizeof(ap) atIndex:2];
                            mb.disp_threads_1d(p_axpby, n_el);
                        }
                    }
                    VocAxpbyParams ma { (r == 0) ? 0.0f : 1.0f, inv_rb, n_el };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:cur_mrf offset:0 atIndex:0];
                    [e setBuffer:b_c offset:0 atIndex:1];
                    [e setBytes:&ma length:sizeof(ma) atIndex:2];
                    mb.disp_threads_1d(p_axpby, n_el);
                }
                std::swap(cur_a, cur_mrf);
            }
            int M_fin = B * cur_T;
            {
                VocSnakeParams sp { M_fin, cur_C, log_scale, has_beta };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:cur_a offset:0 atIndex:0];
                [e setBuffer:W offset:post_a atIndex:1];
                [e setBuffer:has_beta ? W : mb.dummy offset:has_beta ? post_b : 0 atIndex:2];
                [e setBuffer:b_b offset:0 atIndex:3];
                [e setBytes:&sp length:sizeof(sp) atIndex:4];
                mb.disp_threads_2d(p_snake, cur_C, M_fin);
            }
            {
                VocConv1dParams cp { B, cur_T, cur_T, cur_C, 1, 7, 1, 3, 1, 1, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_b offset:0 atIndex:0];
                [e setBuffer:W offset:post_w atIndex:1];
                [e setBuffer:W offset:post_b_conv atIndex:2];
                [e setBuffer:b_wav offset:0 atIndex:3];
                [e setBytes:&cp length:sizeof(cp) atIndex:4];
                mb.disp_threads_2d(p_conv1d, 1, M_fin, 1, 64);
            }
            {
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_wav offset:0 atIndex:0];
                [e setBytes:&M_fin length:sizeof(int) atIndex:1];
                mb.disp_threads_1d(p_tanh, M_fin);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(wav_out, [b_wav contents], (size_t)M_fin * 4);
            if (out_len) *out_len = cur_T;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace

extern "C" {
const char* tf_vocoder_last_error() { return g_last_error.c_str(); }
void tf_vocoder_destroy(void* h) { if (h) delete static_cast<VocoderMetalEngine*>(h); }

void* tf_vocoder_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new VocoderMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_vocoder.metal", "vocoder", "tf_vocoder_metal.metallib",
                          {"tf_metal_cnn_core.metal", "tf_metal_blocks.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->mode         = tfp90::j_int(c, "mode", 0);
        eng->in_c         = tfp90::j_int(c, "in_c", 100);
        eng->dim          = tfp90::j_int(c, "dim", 512);
        eng->mid_dim      = tfp90::j_int(c, "mid_dim", 1536);
        eng->num_layers   = tfp90::j_int(c, "num_layers", 8);
        eng->stem_k       = tfp90::j_int(c, "stem_k", 704);
        eng->n_fft        = tfp90::j_int(c, "n_fft", 1024);
        eng->hop          = tfp90::j_int(c, "hop", 256);
        eng->same         = tfp90::j_int(c, "pad_mode", 0) == 1;
        eng->ln_eps       = tfp90::j_float(c, "ln_eps", 1e-6f);
        eng->up_init_c    = tfp90::j_int(c, "up_init_c", 512);
        eng->log_scale    = tfp90::j_int(c, "log_scale", 1);
        eng->has_beta     = tfp90::j_int(c, "has_beta", 1);

        auto read_arr = [&](const char* k, std::vector<int>& dst) {
            id a = c[[NSString stringWithUTF8String:k]];
            if ([a isKindOfClass:[NSArray class]]) for (NSNumber* n in (NSArray*)a) dst.push_back([n intValue]);
        };
        read_arr("up_rates", eng->up_rates); read_arr("up_kernels", eng->up_kernels);
        read_arr("res_kernels", eng->res_kernels); read_arr("res_dils", eng->res_dils);

        auto& m = eng->mb;
        if (eng->mode == MODE_VOCOS) {
            eng->stem_w = m.off("stem.w"); eng->stem_b = m.off("stem.b");
            eng->stem_ln_w = m.off("stem_ln.w"); eng->stem_ln_b = m.off("stem_ln.b");
            eng->out_ln_w = m.off("out_ln.w"); eng->out_ln_b = m.off("out_ln.b");
            eng->head_w = m.off("head.w"); eng->head_b = m.off("head.b");
            eng->window = m.off("window"); eng->turns = m.off("turns");
            for (int i = 0; i < eng->num_layers; ++i) {
                const std::string p = "L" + std::to_string(i) + ".";
                eng->v_layers.push_back({ m.off(p + "taps"), m.off(p + "dw.b"), m.off(p + "ln.w"), m.off(p + "ln.b"),
                                          m.off(p + "pw1.w"), m.off(p + "pw1.b"), m.off(p + "pw2.w"), m.off(p + "pw2.b") });
            }
        } else {
            eng->pre_w = m.off("pre.w"); eng->pre_b = m.off("pre.b");
            eng->post_a = m.off("post.a"); eng->post_b = eng->has_beta ? m.off("post.b") : m.off_opt("post.b");
            eng->post_w = m.off("post.w"); eng->post_b_conv = m.off("post.bc");
            int ch = eng->up_init_c;
            eng->bgv_stages.resize(eng->up_rates.size());
            for (size_t s = 0; s < eng->up_rates.size(); ++s) {
                auto& st = eng->bgv_stages[s];
                st.c_in = ch; st.c_out = ch / 2; st.stride = eng->up_rates[s]; st.k = eng->up_kernels[s];
                std::string sp = "U" + std::to_string(s) + ".";
                st.a = m.off(sp + "a"); st.b = eng->has_beta ? m.off(sp + "b") : m.off_opt(sp + "b");
                st.up_w = m.off(sp + "w"); st.up_b = m.off(sp + "bc");
                st.resblocks.resize(eng->res_kernels.size());
                for (size_t r = 0; r < eng->res_kernels.size(); ++r) {
                    auto& rb = st.resblocks[r];
                    rb.k = eng->res_kernels[r]; rb.dils = eng->res_dils;
                    std::string rp = sp + "R" + std::to_string(r) + ".";
                    for (size_t d = 0; d < rb.dils.size(); ++d) {
                        std::string dp = rp + "D" + std::to_string(d) + ".";
                        rb.a1.push_back(m.off(dp + "a1"));
                        rb.b1.push_back(eng->has_beta ? m.off(dp + "b1") : m.off_opt(dp + "b1"));
                        rb.c1_w.push_back(m.off(dp + "c1.w")); rb.c1_b.push_back(m.off(dp + "c1.b"));
                        rb.a2.push_back(m.off(dp + "a2"));
                        rb.b2.push_back(eng->has_beta ? m.off(dp + "b2") : m.off_opt(dp + "b2"));
                        rb.c2_w.push_back(m.off(dp + "c2.w")); rb.c2_b.push_back(m.off(dp + "c2.b"));
                    }
                }
                ch = st.c_out;
            }
        }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }
        if (eng->mode == MODE_VOCOS) {
            const int half[] = { eng->n_fft / 2 };
            const bool conv[] = { false, true };
            eng->p_windows = m.pso("voc_windows");
            for (int i = 0; i < 2; ++i) eng->p_norm[i] = tfmetal::make_pipeline(m.ctx, @"voc_norm", nullptr, 0, conv + i, 1, 50);
            eng->p_inverse = tfmetal::make_pipeline(m.ctx, @"voc_inverse", half, 1, nullptr, 0, 0, 53);
            eng->p_overlap = m.pso("voc_overlap");
            const NSUInteger lanes = (NSUInteger)eng->dim / 4;
            const bool runs = eng->p_windows && eng->p_overlap && eng->p_norm[0] && eng->p_norm[1] && eng->p_inverse &&
                eng->p_norm[0].maxTotalThreadsPerThreadgroup >= lanes && eng->p_norm[1].maxTotalThreadsPerThreadgroup >= lanes &&
                eng->has_product(VOC_STORE, eng->dim, eng->stem_k) && eng->has_product(VOC_GELU, eng->mid_dim, eng->dim) &&
                eng->has_product(VOC_ADD, eng->dim, eng->mid_dim) && eng->has_product(VOC_STORE, eng->n_fft + 2, eng->dim);
            if (!runs) { g_last_error = "This GPU cannot run the kernels: " + m.ctx.last_error; delete eng; return nullptr; }
            return (void*)eng;
        }
        eng->p_conv1d   = m.pso("voc_conv1d_f32");
        eng->p_conv_t1d = m.pso("voc_conv_transpose1d_f32");
        eng->p_snake    = m.pso("voc_snake_f32");
        eng->p_axpby    = m.pso("voc_axpby_f32");
        eng->p_tanh     = m.pso("voc_tanh_f32");
        eng->p_copy     = m.pso("voc_copy_f32");
        return (void*)eng;
    }
}

int tf_vocoder_forward_f32(void* h, const float* mel, int B, int T, float* wav, int* out_len, double* ms) {
    if (!h || !mel || !wav) return -1;
    auto* eng = static_cast<VocoderMetalEngine*>(h);
    if (eng->mode == MODE_VOCOS) return eng->forward_vocos(mel, B, T, wav, out_len, ms);
    return eng->forward_bigvgan(mel, B, T, wav, out_len, ms);
}

// Room for B items of T frames. 0: the GPU has none, and nothing has begun.
int tf_vocoder_reserve(void* h, int B, int T) {
    auto* eng = static_cast<VocoderMetalEngine*>(h);
    return eng && eng->mode == MODE_VOCOS && B > 0 && T > (eng->same ? 0 : 1) && eng->reserve(B, T) ? 1 : 0;
}

// Vocos for features [B, C, T] and samples in id<MTLBuffer> of the default device, FP32. Nothing else may be at work on them,
// and tf_vocoder_reserve has said that there is room.
int tf_vocoder_decode_buffers(void* h, void* mel, size_t mel_off, int B, int T, void* out, size_t out_off) {
    if (!h || !mel || !out) return -1;
    return static_cast<VocoderMetalEngine*>(h)->vocos((__bridge id<MTLBuffer>)mel, mel_off, true, B, T, (__bridge id<MTLBuffer>)out, out_off) ? 0 : -1;
}
}
