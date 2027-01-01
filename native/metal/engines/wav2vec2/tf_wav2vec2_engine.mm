// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Wav2Vec2 / HuBERT / WavLM Engine (tf_wav2vec2_engine.mm)
// Covers Package 2 — consumes the EXACT same `.tfw` + `.tfw.json` files as Bare-CUDA `libtf_wav2vec2_cuda.so`!

#import "tf_metal_p90_rt.h"

#include <array>
#include <map>
#include <numeric>
#include <tuple>

namespace {

struct Conv0Params     { int B, L_in, T_out, C_out, K, stride, has_bias, J; };
struct GroupNormParams { int B, T, C; float eps; };
struct LayerNormParams { int M, C, has_bias, do_gelu; float eps; };
struct MatrixActParams { int stride, gelu; };
struct ConvActParams   { int T, C, J_from, J_to, has_bias, norm, n_from, n_to, wave, rows_to; float eps; };
struct PosIm2ColParams { int B, T, D, C_g, K, pad, g; };
struct PosFftParams { int B, T, D, C_g, K, G, tiles, tile, row0; };
struct PosScatterParams{ int M, D, C_g, g; };
struct PosMergeParams  { int M, D, is_pre_ln; float eps; };
struct RelBias1DParams { int T, H, num_buckets, max_distance; };
struct WavLMGateParams { int B, T, H, Dh; };
constexpr int W2V_GN_ROWS = 64; // as in tf_wav2vec2.metal
constexpr int W2V_SPLITS = 10; // of the shader

struct W2VAttnParams   { int B, T, H, Dh, has_rel_pos; float scale; };
struct W2VResLnParams  { int M, D, do_ln; float eps; };
struct BiasActParams   { int M, N; };
struct SliceBiasParams { int M, N, N_pad, has_bias; };

struct ConvLayerOffs { NSUInteger w = 0, b = 0, ln_w = 0, ln_b = 0; };
struct EncLayerOffs {
    NSUInteger ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, out_w = 0, out_b = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
    NSUInteger gru_w = 0, gru_b = 0, gru_const = 0;
};

static thread_local std::string g_last_error;

struct W2VMetalEngine {
    tfp90::MetalBase mb;
    tfmetal::M4Gemm m4;
    ~W2VMetalEngine() { m4.destroy(); }
    int num_conv_layers = 7, conv_bias = 0, feat_extract_norm = 0;
    std::vector<int> conv_dim, conv_kernel, conv_stride;
    float ln_eps = 1e-5f;
    int hidden_dim = 768, num_layers = 12, num_heads = 12, head_dim = 64, mlp_dim = 3072;
    int pos_conv_kernel = 128, pos_conv_groups = 16, do_stable_layer_norm = 0;
    int has_rel_pos = 0, num_buckets = 320, max_bucket_distance = 800;
    int has_lm_head = 0, vocab_size = 0, vocab_size_pad = 0;

    std::vector<ConvLayerOffs> convs;
    NSUInteger fp_ln_w = 0, fp_ln_b = 0, fp_proj_w = 0, fp_proj_b = 0;
    std::vector<NSUInteger> pos_conv_w;
    NSUInteger pos_conv_b = 0, enc_ln_w = 0, enc_ln_b = 0, rel_attn_embed = 0;
    std::vector<EncLayerOffs> layers;
    NSUInteger lm_head_w = 0, lm_head_b = 0;

    id<MTLComputePipelineState> p_conv0, p_conv0_gn_part, p_conv0_gn_gelu[2], p_gn_part, p_gn_merge, p_ln_f32, p_conv_stat[2], p_conv_act[2][2][2], p_proj_bias, p_bias_act;
    id<MTLComputePipelineState> p_pos_im2col, p_pos_scatter, p_pos_spectrum, p_pos_fft, p_pos_product2, p_pos_product8, p_pos_ifft, p_pos_merge, p_rel_bias, p_wavlm_gate, p_attn;
    id<MTLComputePipelineState> p_res_post_ln, p_res_pre_ln, p_slice_bias;

    id<MTLBuffer> b_in = nil, b_conv_f32 = nil, b_conv_a = nil, b_conv_b = nil, b_conv_g = nil, b_feat = nil;
    id<MTLBuffer> b_res = nil, b_xnorm = nil, b_pos_in = nil, b_pos_out = nil, b_pos_col = nil, b_pos_g = nil;
    id<MTLBuffer> b_qkv = nil, b_attn = nil, b_mlp = nil, b_gate = nil, b_head_pad = nil, b_out = nil, b_rel = nil;
    size_t cap_in = 0, cap_f32 = 0, cap_a = 0, cap_b = 0, cap_g = 0, cap_feat = 0, cap_out = 0, cap_rel = 0;
    id<MTLBuffer> b_gn_part = nil, b_gn_stat = nil;
    size_t cap_gn_part = 0, cap_gn_stat = 0;
    int cap_B = 0, cap_T = 0, cached_rel_T = -1;

    int output_length(int L_in) const {
        int L = L_in;
        for (int i = 0; i < num_conv_layers; ++i) {
            if (L < conv_kernel[i]) return 0;
            L = (L - conv_kernel[i]) / conv_stride[i] + 1;
        }
        return L;
    }

    int output_rows(int i, int T) const { return (T - conv_kernel[i]) / conv_stride[i] + 1; }

    // Weights of the convolutions as the kernels read them: [tap][C_out] of the first one, [tap][C_in][C_out] of the others,
    // in FP16 where the product takes them so. The split form has the planes W0, W2, (W0 + W2) / 2, (W0 - W2) / 2, W1.
    id<MTLBuffer> b_conv_w = nil;
    std::vector<NSUInteger> conv_w;
    bool fused_conv0 = false, nd_products = false;
    std::vector<id<MTLCommandBuffer>> earlier; // committed parts of this forward

    // Convolution i takes its input in the split form, see w2v_conv_act.
    bool split_form(int i) const { return i >= 1 && i < num_conv_layers && conv_kernel[i] == 3 && conv_stride[i] == 2; }
    // Input of convolution i in FP16: only the first of them, half of the work, where that costs no accuracy.
    bool half_input(int i) const { return i == 1 && half_weights(1); }
    bool half_weights(int i) const { return nd_products && (split_form(i) || conv_kernel[i] == conv_stride[i]); }

    // Before the M3, products of a multiple of 64 rows are 4 to 7 % faster than others, so that up to 4 % more rows cost less.
    // What those rows hold is never read, but the buffers need room for them.
    static constexpr int kPadRows = 64;
    bool pad_rows = false;
    int padded(int rows, int step = kPadRows) const {
        const int to = (rows + step - 1) / step * step;
        return pad_rows && (to - rows) * 25 <= rows ? to : rows;
    }
    static size_t room(size_t rows) { return rows + rows / 25 + 1; }

    bool init_conv_weights() {
        if (@available(macOS 15.0, *)) nd_products = true;
        pad_rows = nd_products && ![mb.ctx.device supportsFamily:MTLGPUFamilyApple9];
        fused_conv0 = feat_extract_norm == 0 && conv_kernel[0] == 10 && conv_stride[0] == 5 && p_conv0_gn_part && p_conv0_gn_gelu[0] && p_conv0_gn_gelu[1];
        NSUInteger bytes = (NSUInteger)conv_dim[0] * conv_kernel[0] * 4;
        conv_w.assign(num_conv_layers, 0);
        for (int i = 1; i < num_conv_layers; ++i) {
            conv_w[i] = bytes = (bytes + 255) / 256 * 256;
            bytes += (NSUInteger)(split_form(i) ? 5 : conv_kernel[i]) * conv_dim[i - 1] * conv_dim[i] * (half_weights(i) ? 2 : 4);
        }
        b_conv_w = mb.alloc(bytes);
        if (!mb.has_room(g_last_error)) return false;
        const char* file = (const char*)[mb.weights.buf contents];
        char* to = (char*)[b_conv_w contents];
        for (int c = 0; c < conv_dim[0]; ++c)
            for (int k = 0; k < conv_kernel[0]; ++k)
                ((float*)to)[(size_t)k * conv_dim[0] + c] = ((const float*)(file + convs[0].w))[(size_t)c * conv_kernel[0] + k];
        for (int i = 1; i < num_conv_layers; ++i) {
            const __fp16* w = (const __fp16*)(file + convs[i].w);
            if (half_weights(i)) conv_planes(i, w, (__fp16*)(to + conv_w[i]));
            else conv_planes(i, w, (float*)(to + conv_w[i]));
        }
        return true;
    }

    template <class V> void conv_planes(int i, const __fp16* w, V* out) const {
        const size_t Cin = conv_dim[i - 1], Cout = conv_dim[i], K = conv_kernel[i], plane = Cin * Cout;
        for (size_t n = 0; n < Cout; ++n)
            for (size_t c = 0; c < Cin; ++c) {
                const __fp16* taps = w + n * K * Cin + c;
                V* o = out + c * Cout + n;
                if (split_form(i)) {
                    const float w0 = taps[0], w2 = taps[2 * Cin];
                    o[0] = (V)w0; o[plane] = (V)w2; o[2 * plane] = (V)(0.5f * (w0 + w2)); o[3 * plane] = (V)(0.5f * (w0 - w2)); o[4 * plane] = (V)taps[Cin];
                } else {
                    for (size_t k = 0; k < K; ++k) o[k * plane] = (V)taps[k * Cin];
                }
            }
    }

    // Commits what is encoded, so that the GPU works while the rest is being encoded.
    void commit_part() {
        mb.end_cenc();
        [mb.cb commit];
        earlier.push_back(mb.cb);
        mb.begin_pass();
    }

    struct Matrix { id<MTLBuffer> buf; NSUInteger off; MPSDataType type; };
    static constexpr MPSDataType F16 = MPSDataTypeFloat16, F32 = MPSDataTypeFloat32;
    id nd_product[2] = {nil, nil}; // MPSNDArrayMatrixMultiplication, the second adds to C

    // The MPSNDArray of each matrix, kept while the lengths stay the same
    std::map<std::tuple<void*, NSUInteger, int, int>, id> nd_arrays;

    id nd_array(const Matrix& m, int rows, int cols) {
        id __strong& found = nd_arrays[{(__bridge void*)m.buf, m.off, rows, m.type == F16 ? cols : -cols}];
        if (!found) {
            if (@available(macOS 15.0, *)) {
                MPSNDArrayDescriptor* d = [MPSNDArrayDescriptor descriptorWithDataType:m.type shape:@[@(rows), @(cols)]];
                d.preferPackedRows = YES;
                found = [[MPSNDArray alloc] initWithBuffer:m.buf offset:m.off descriptor:d];
            }
        }
        return found;
    }

    bool overrun = false; // a product did not fit into its buffers, and was left out

    static bool fits(const Matrix& m, int rows, int cols) {
        return m.off + (NSUInteger)rows * cols * (m.type == F16 ? 2 : 4) <= [m.buf length];
    }

    // C[M, N] = A[M, K] W[K, N], or C += A W. Needs nd_products. Faster than MPSMatrixMultiplication and than the tiles of matmul2d.
    void product(Matrix A, Matrix W, Matrix C, int M, int N, int K, bool add = false) {
        if (!fits(A, M, K) || !fits(W, K, N) || !fits(C, M, N)) { overrun = true; return; }
        if (@available(macOS 15.0, *)) {
            if (!nd_product[add]) {
                MPSNDArrayMatrixMultiplication* made = [[MPSNDArrayMatrixMultiplication alloc] initWithDevice:mb.ctx.device sourceCount:add ? 3 : 2];
                made.alpha = 1.0;
                if (add) made.beta = 1.0;
                nd_product[add] = made;
            }
            id a = nd_array(A, M, K), w = nd_array(W, K, N), c = nd_array(C, M, N);
            [(MPSNDArrayMatrixMultiplication*)nd_product[add] encodeToCommandEncoder:mb.cenc() commandBuffer:mb.cb
                                                                        sourceArrays:add ? @[a, w, c] : @[a, w] destinationArray:c];
        }
    }

    // The same in FP32 with any distance between the rows of A and C
    void product_rows(id<MTLBuffer> A, NSUInteger a_off, NSUInteger a_row, NSUInteger w_off, id<MTLBuffer> C, NSUInteger c_off, NSUInteger c_row,
                      int M, int N, int K, bool add = false) {
        mb.end_cenc();
        MPSMatrixMultiplication* __strong& mm = mb.mm_cache[tfp90::MmKey { M, N, K, add, 0 }];
        if (!mm) {
            mm = [[MPSMatrixMultiplication alloc] initWithDevice:mb.ctx.device transposeLeft:NO transposeRight:NO resultRows:(NSUInteger)M
                                                   resultColumns:(NSUInteger)N interiorColumns:(NSUInteger)K alpha:1.0 beta:add ? 1.0 : 0.0];
        }
        const auto matrix = [](id<MTLBuffer> buf, NSUInteger off, int rows, int cols, NSUInteger row_bytes) {
            return [[MPSMatrix alloc] initWithBuffer:buf offset:off
                                          descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows columns:(NSUInteger)cols
                                                                                          rowBytes:row_bytes dataType:MPSDataTypeFloat32]];
        };
        [mm encodeToCommandBuffer:mb.cb leftMatrix:matrix(A, a_off, M, K, a_row) rightMatrix:matrix(b_conv_w, w_off, K, N, (NSUInteger)N * 4)
                     resultMatrix:matrix(C, c_off, M, N, c_row)];
    }

    // Whether M4Gemm has a faster way than MPS for every product of an encoder layer with M rows: tiles in the registers of a
    // SIMD group, or the kernel for a few rows.
    bool in_registers(int M) const {
        if (!m4.ready || M <= 8) return m4.ready;
        const bool apple9 = [mb.ctx.device supportsFamily:MTLGPUFamilyApple9];
        const auto fits = [&](int N, int K) { return tfmetal::block_tile(apple9, M, N, K).rows > 0; };
        return fits(3 * hidden_dim, hidden_dim) && fits(hidden_dim, hidden_dim) && fits(mlp_dim, hidden_dim) && fits(hidden_dim, mlp_dim);
    }

    // Weights of the encoder products as [K][N], from the first forward on that needs them.
    id<MTLBuffer> b_enc_w = nil;
    struct EncoderW { NSUInteger qkv, out, fc1, fc2; };
    std::vector<EncoderW> enc_w;

    bool turn_encoder_weights() {
        if (b_enc_w) return true;
        const size_t D = hidden_dim, F = mlp_dim, one = (4 * D * D + 2 * D * F) * 2;
        const char* file = (const char*)[mb.weights.buf contents];
        b_enc_w = mb.alloc(num_layers * one);
        if (!mb.has_room(g_last_error)) return false;
        const auto turned = [&](NSUInteger from, NSUInteger to, size_t N, size_t K) {
            const __fp16* w = (const __fp16*)(file + from);
            __fp16* o = (__fp16*)((char*)[b_enc_w contents] + to);
            for (size_t n0 = 0; n0 < N; n0 += 64)
                for (size_t k0 = 0; k0 < K; k0 += 64)
                    for (size_t n = n0; n < std::min(N, n0 + 64); ++n)
                        for (size_t k = k0; k < std::min(K, k0 + 64); ++k) o[k * N + n] = w[n * K + k];
        };
        for (int l = 0; l < num_layers; ++l) {
            const auto& lo = layers[l];
            const NSUInteger at = l * one;
            enc_w.push_back({at, at + 6 * D * D, at + 8 * D * D, at + 8 * D * D + 2 * D * F});
            turned(lo.qkv_w, enc_w[l].qkv, 3 * D, D);
            turned(lo.out_w, enc_w[l].out, D, D);
            turned(lo.fc1_w, enc_w[l].fc1, F, D);
            turned(lo.fc2_w, enc_w[l].fc2, D, F);
        }
        return true;
    }

    // Adds a bias to the first columns of an FP16 matrix [rows, stride]
    void add_bias(id<MTLBuffer> y, int rows, int cols, int stride, NSUInteger bias, bool gelu) {
        MatrixActParams p { stride, gelu };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:y offset:0 atIndex:0]; [e setBuffer:mb.weights.buf offset:bias atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
        mb.disp_threads_2d(p_bias_act, cols / 4, rows);
    }

    // The positional convolution runs through the spectrum: blocks of 256 points, 128 of them new outputs.
    static constexpr int kPosBlock = 128, kPosBins = 129, kPosRows = 16; // kPosRows blocks at a time
    id<MTLBuffer> b_pos_weights = nil, b_pos_spectra[2] = {nil, nil}, b_pos_roots = nil;

    bool init_pos_fft() {
        const int G = pos_conv_groups, C_g = hidden_dim / G;
        if (pos_conv_kernel > kPosBlock || G > 256 || C_g > 64 || C_g % 8 || hidden_dim % 16 || hidden_dim % G) return false;
        if (!p_pos_spectrum || !p_pos_fft || !p_pos_product2 || !p_pos_product8 || !p_pos_ifft) return false;
        std::string err;
        b_pos_roots = mb.alloc(256 * 8);
        id<MTLBuffer> spectrum = mb.alloc((size_t)kPosBins * G * 2 * C_g * C_g * 2);
        for (auto& b : b_pos_spectra) b = mb.alloc((size_t)kPosBins * hidden_dim * kPosRows * 8);
        if (!mb.has_room(err)) return false;
        for (int n = 0; n < 256; ++n) {
            const double a = -2.0 * M_PI * n / 256.0;
            ((float*)[b_pos_roots contents])[2 * n] = (float)std::cos(a);
            ((float*)[b_pos_roots contents])[2 * n + 1] = (float)std::sin(a);
        }
        std::vector<uint64_t> w_off(pos_conv_w.begin(), pos_conv_w.end());
        PosFftParams p { 1, 1, hidden_dim, C_g, pos_conv_kernel, G, 1, 1, 0 };
        mb.begin_pass();
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setComputePipelineState:p_pos_spectrum];
        [e setBuffer:mb.weights.buf offset:0 atIndex:0]; [e setBuffer:spectrum offset:0 atIndex:1];
        [e setBytes:&p length:sizeof(p) atIndex:2]; [e setBuffer:b_pos_roots offset:0 atIndex:3];
        [e setBytes:w_off.data() length:w_off.size() * 8 atIndex:4];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(C_g * C_g), (NSUInteger)G, kPosBins) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        if (!mb.finish_pass(err)) return false;
        b_pos_weights = spectrum;
        return true;
    }

    // b_pos_out = the convolution of b_res, both FP32 [B, T, D]
    void encode_pos_fft(int B, int T) {
        const int blocks = B * ((T + kPosBlock - 1) / kPosBlock);
        PosFftParams p { B, T, hidden_dim, hidden_dim / pos_conv_groups, pos_conv_kernel, pos_conv_groups, 1, 2, 0 };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        for (; p.row0 < blocks; p.row0 += kPosRows) {
            const int rows = std::min(kPosRows, blocks - p.row0);
            p.tile = rows <= 2 ? 2 : 8;
            p.tiles = (rows + p.tile - 1) / p.tile;
            [e setBytes:&p length:sizeof(p) atIndex:2];
            [e setBuffer:b_pos_roots offset:0 atIndex:3];
            [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:b_pos_spectra[0] offset:0 atIndex:1];
            mb.disp_groups(p_pos_fft, hidden_dim / 16, rows, 1, 128);
            [e setBuffer:b_pos_spectra[0] offset:0 atIndex:0]; [e setBuffer:b_pos_weights offset:0 atIndex:1];
            [e setBuffer:b_pos_spectra[1] offset:0 atIndex:3];
            [e setComputePipelineState:rows <= 2 ? p_pos_product2 : p_pos_product8];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(p.C_g / 4), (NSUInteger)(p.G * p.tiles), kPosBins)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)(p.C_g / 4), 8, 1)];
            [e setBuffer:b_pos_spectra[1] offset:0 atIndex:0]; [e setBuffer:b_pos_out offset:0 atIndex:1];
            [e setBuffer:b_pos_roots offset:0 atIndex:3];
            mb.disp_groups(p_pos_ifft, hidden_dim / 16, rows, 1, 128);
        }
    }

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_in = cap_f32 = cap_a = cap_b = cap_g = cap_feat = cap_out = cap_rel = cap_gn_part = cap_gn_stat = 0;
        cap_B = cap_T = 0;
        cached_rel_T = -1;
        nd_arrays.clear(); // it holds the buffers
        mb.drop({ &b_in, &b_conv_f32, &b_conv_a, &b_conv_b, &b_conv_g, &b_feat, &b_res, &b_xnorm, &b_pos_in, &b_pos_out, &b_pos_col,
                  &b_pos_g, &b_qkv, &b_attn, &b_mlp, &b_gate, &b_head_pad, &b_out, &b_rel, &b_gn_part, &b_gn_stat });
        return -1;
    }

    // false: no memory, see g_last_error.
    bool ensure_bufs(int B, int L_in, int T) {
        id<MTLBuffer> before[] = {b_conv_a, b_conv_b, b_conv_g, b_res};
        mb.ensure_buf(b_in, cap_in, (size_t)B * L_in * 4);
        // Room for one wave of the first convolutions and for a group of waves of the others. The products of matrices with gaps
        // between their rows want whole rows, also behind the last one.
        size_t need_a = 0, need_b = 0, need_g = 0;
        const size_t group = wave_group(L_in);
        for (int i = 1, rows = output_rows(0, L_in); i <= num_conv_layers; ++i) {
            const size_t n = i < kGrouped ? 1 : group, J = split_form(i) ? (output_rows(i, rows) + 2) / 3 : 0;
            const size_t in = (J ? 7 : 1) * room(n * (J ? J : rows + 8)) * conv_dim[i - 1] * 4;
            if (i < kGrouped) need_a = std::max(need_a, in); else need_g = std::max(need_g, in);
            if (i == num_conv_layers) break;
            rows = output_rows(i, rows);
            need_b = std::max(need_b, (J ? 5 : 1) * room(n * (J ? J : rows + 8)) * conv_dim[i] * 4);
        }
        mb.ensure_buf(b_conv_a, cap_a, need_a);
        mb.ensure_buf(b_conv_b, cap_b, need_b);
        mb.ensure_buf(b_conv_g, cap_g, need_g);
        const size_t rows0 = output_rows(0, L_in);
        if (!fused_conv0) mb.ensure_buf(b_conv_f32, cap_f32, rows0 * conv_dim[0] * 4);
        mb.ensure_buf(b_gn_part, cap_gn_part, (rows0 / W2V_GN_ROWS + 1) * conv_dim[0] * 8);
        mb.ensure_buf(b_gn_stat, cap_gn_stat, std::max(rows0 * group, (size_t)conv_dim[0]) * 8); // of rows or of channels
        mb.ensure_buf(b_feat, cap_feat, (size_t)B * T * conv_dim[num_conv_layers - 1] * 2);

        if (B > cap_B || T > cap_T) {
            cap_B = std::max(B, cap_B); cap_T = std::max(T, cap_T);
            const size_t nM = room((size_t)cap_B * cap_T);
            int D = hidden_dim, C_g = D / pos_conv_groups;
            b_res = mb.alloc(nM * D * 4); b_xnorm = mb.alloc(nM * D * 2);
            b_pos_in = mb.alloc(nM * D * 2); b_pos_out = mb.alloc(nM * D * 4);
            if (!b_pos_weights) {
                b_pos_col = mb.alloc(nM * (size_t)pos_conv_kernel * C_g * 2);
                b_pos_g = mb.alloc(nM * C_g * 4);
            }
            b_qkv = mb.alloc(nM * 3 * D * 2); b_attn = mb.alloc(nM * D * 2);
            b_mlp = mb.alloc(nM * mlp_dim * 2);
            if (has_rel_pos) b_gate = mb.alloc((size_t)cap_B * num_heads * cap_T * 4);
            if (has_lm_head) b_head_pad = mb.alloc(nM * std::max(vocab_size_pad, 8) * 4);
        }
        if (before[0] != b_conv_a || before[1] != b_conv_b || before[2] != b_conv_g || before[3] != b_res || nd_arrays.size() > 1000) nd_arrays.clear(); // it holds the buffers
        int out_dim = has_lm_head ? vocab_size : hidden_dim;
        mb.ensure_buf(b_out, cap_out, (size_t)B * T * out_dim * 4);
        if (has_rel_pos) mb.ensure_buf(b_rel, cap_rel, (size_t)num_heads * (2 * T - 1) * 4);
        return mb.has_room(g_last_error);
    }

    // Triples of output rows of convolution i with input of `rows` rows for each of n waves, if it takes the split form
    int triples(int i, int rows, int n) const {
        return split_form(i) ? padded((output_rows(i, rows) + 2) / 3, kPadRows / std::gcd(kPadRows, n)) : 0;
    }

    // The first convolutions work on one wave, so that their large matrices stay few. From convolution kGrouped on, a product
    // takes a group of waves, whose rows follow each other: longer matrices are faster.
    static constexpr int kGrouped = 3;
    int wave_group(int L_in) const {
        for (int i = kGrouped; i < num_conv_layers; ++i)
            if (!half_weights(i)) return 1;
        return std::max(1, 320000 / L_in);
    }

    // Convolution i of n waves with J triples or T rows each: from x to its products in b_conv_b
    void encode_conv(int i, id<MTLBuffer> x, int n, int J, int T) {
        const int Cin = conv_dim[i - 1], C = conv_dim[i], K = conv_kernel[i], S = conv_stride[i];
        const bool half = half_weights(i);
        const NSUInteger in_row = (NSUInteger)Cin * (half_input(i) ? 2 : 4), out_row = (NSUInteger)C * 4, plane = (NSUInteger)Cin * C * (half ? 2 : 4);
        const MPSDataType in_type = half_input(i) ? F16 : F32;
        if (J) {
            // plane of the weights, first and number of input rows, first output row, in units of J
            for (const auto& [w, from, rows, to, add] : {std::array<int, 5>{2, 2, 1, 0, 0}, {3, 3, 1, 1, 0}, {4, 4, 3, 2, 0}, {0, 0, 1, 2, 1}, {1, 1, 1, 4, 1}}) {
                const NSUInteger a = from * n * J * in_row, at = conv_w[i] + w * plane, c = to * n * J * out_row;
                if (half) product({x, a, in_type}, {b_conv_w, at, F16}, {b_conv_b, c, F32}, rows * n * J, C, Cin, add);
                else product_rows(x, a, in_row, at, b_conv_b, c, out_row, rows * n * J, C, Cin, add);
            }
        } else if (half) {
            product({x, 0, in_type}, {b_conv_w, conv_w[i], F16}, {b_conv_b, 0, F32}, padded(n * T), C, K * Cin);
        } else {
            // Every g-th window is a row of a matrix whose rows do not overlap.
            const int parts = (K + S - 1) / S;
            for (int g = 0; g < std::min(parts, T); ++g)
                product_rows(x, g * S * in_row, parts * S * in_row, conv_w[i], b_conv_b, g * out_row, parts * out_row, (T - g + parts - 1) / parts, C, K * Cin);
        }
    }

    // Bias, norm and GELU of convolution i for n_from waves of J triples or T rows: from y to the waves from `wave` on, of n_to, in x
    void encode_conv_act(int i, id<MTLBuffer> y, id<MTLBuffer> x, int J, int T, bool has_bias, int n_from, int n_to, int wave) {
        id<MTLBuffer> W = mb.weights.buf;
        const int C = conv_dim[i], next = i + 1;
        const bool packed = next < num_conv_layers && half_weights(next);
        ConvActParams ap { T, C, J, triples(next, T, n_to), has_bias, feat_extract_norm == 1 ? 1 : i == 0 ? 2 : 0, n_from, n_to, wave,
                           packed ? output_rows(next, T) * conv_stride[next] : T, ln_eps };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:y offset:0 atIndex:0]; [e setBytes:&ap length:sizeof(ap) atIndex:2];
        [e setBuffer:has_bias ? W : mb.dummy offset:has_bias ? convs[i].b : 0 atIndex:3];
        if (ap.norm == 1) {
            [e setBuffer:b_gn_stat offset:0 atIndex:1];
            mb.disp_threads_2d(p_conv_stat[J > 0], 32, n_from * T, 32, 1);
        }
        [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:ap.norm ? b_gn_stat : mb.dummy offset:0 atIndex:4];
        [e setBuffer:ap.norm ? W : mb.dummy offset:ap.norm ? convs[i].ln_w : 0 atIndex:5];
        [e setBuffer:ap.norm ? W : mb.dummy offset:ap.norm ? convs[i].ln_b : 0 atIndex:6];
        mb.disp_threads_2d(p_conv_act[J > 0][ap.J_to > 0][half_input(next)], C / 4, n_from * (ap.J_to ? ap.J_to : ap.rows_to));
    }

    // The first convolution of the wave at this offset and its activation, in b_conv_a. Returns its length.
    int encode_conv0(NSUInteger wave, int L_in) {
        id<MTLBuffer> W = mb.weights.buf;
        const int T = output_rows(0, L_in), C = conv_dim[0], chunks = (T + W2V_GN_ROWS - 1) / W2V_GN_ROWS;
        Conv0Params cp { 1, L_in, T, C, conv_kernel[0], conv_stride[0], conv_bias, triples(1, T, 1) };
        GroupNormParams gp { 1, T, C, ln_eps };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:b_in offset:wave atIndex:0]; [e setBytes:&cp length:sizeof(cp) atIndex:4];
        [e setBuffer:conv_bias ? W : mb.dummy offset:conv_bias ? convs[0].b : 0 atIndex:2];
        if (fused_conv0) {
            [e setBuffer:b_conv_w offset:0 atIndex:1]; [e setBuffer:b_gn_part offset:0 atIndex:3];
            mb.disp_threads_2d(p_conv0_gn_part, C / 4, chunks, 32, 1);
        } else {
            [e setBuffer:W offset:convs[0].w atIndex:1]; [e setBuffer:b_conv_f32 offset:0 atIndex:3];
            mb.disp_threads_2d(p_conv0, C, T);
        }
        if (feat_extract_norm == 0) {
            [e setBytes:&gp length:sizeof(gp) atIndex:2];
            if (!fused_conv0) {
                [e setBuffer:b_conv_f32 offset:0 atIndex:0]; [e setBuffer:b_gn_part offset:0 atIndex:1];
                [e setComputePipelineState:p_gn_part];
                [e dispatchThreads:MTLSizeMake((NSUInteger)C, (NSUInteger)chunks, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [e setBuffer:b_gn_part offset:0 atIndex:0]; [e setBuffer:b_gn_stat offset:0 atIndex:1];
            mb.disp_threads_2d(p_gn_merge, C, 1, 32, 1);
        }
        if (fused_conv0) {
            [e setBuffer:b_in offset:wave atIndex:0]; [e setBuffer:b_conv_w offset:0 atIndex:1];
            [e setBuffer:conv_bias ? W : mb.dummy offset:conv_bias ? convs[0].b : 0 atIndex:2];
            [e setBuffer:W offset:convs[0].ln_w atIndex:3]; [e setBuffer:W offset:convs[0].ln_b atIndex:4];
            [e setBuffer:b_gn_stat offset:0 atIndex:5]; [e setBuffer:b_conv_a offset:0 atIndex:6];
            [e setBytes:&cp length:sizeof(cp) atIndex:7];
            mb.disp_threads_2d(p_conv0_gn_gelu[half_input(1)], C / 4, cp.J ? (cp.J + W2V_SPLITS - 1) / W2V_SPLITS : chunks, 32, 1);
        } else {
            encode_conv_act(0, b_conv_f32, b_conv_a, 0, T, false, 1, 1, 0);
        }
        return T;
    }

    // The convolutions of n waves from b on. Leaves the activations of the last one, FP32 [n * T, C], in b_conv_g.
    void encode_convs(int b, int n, int L_in) {
        const int split = std::min(kGrouped, num_conv_layers);
        int T = 0;
        for (int w = 0; w < n; ++w) {
            T = encode_conv0((NSUInteger)(b + w) * L_in * 4, L_in);
            if (b + w == 0) commit_part(); // the GPU starts now
            for (int i = 1; i < split; ++i) {
                const int J = triples(i, T, 1);
                T = output_rows(i, T);
                encode_conv(i, b_conv_a, 1, J, T);
                const bool last = i + 1 == split;
                encode_conv_act(i, b_conv_b, last ? b_conv_g : b_conv_a, J, T, conv_bias, 1, last ? n : 1, last ? w : 0);
            }
            if ((w + 1) * L_in % 80000 < L_in) commit_part();
        }
        for (int i = split; i < num_conv_layers; ++i) {
            const int J = triples(i, T, n);
            T = output_rows(i, T);
            encode_conv(i, b_conv_g, n, J, T);
            encode_conv_act(i, b_conv_b, b_conv_g, J, T, conv_bias, n, n, 0);
        }
    }

    // The normalized features of the last forward (FP16, B * T rows of the last convolution's width): `extract_features`.
    id<MTLBuffer> b_features = nil;
    size_t n_features = 0;

    int copy_features(void* out, size_t values) {
        if (!b_features || values != n_features) { g_last_error = "No features of this size from the last forward"; return -1; }
        std::memcpy(out, [b_features contents], values * 2);
        return 0;
    }

    // The waves in b_in. A row in FP16 is replaced by the row of `full`, FP32 values from which it may have been rounded, if
    // all of them round to it: that rounding is the largest error of the model.
    void load_waves(const void* wav, bool f16, const float* full, int B, int L_in) {
        float* to = (float*)[b_in contents];
        const size_t n = (size_t)L_in;
        if (!f16) { std::memcpy(to, wav, n * B * 4); return; }
        for (int b = 0; b < B; ++b, to += n) {
            const uint16_t* x = (const uint16_t*)wav + b * n;
            if (full && rounds_to(full + b * n, x, n)) {
                std::memcpy(to, full + b * n, n * 4);
            } else {
                widen(x, to, n);
            }
        }
    }

    static bool rounds_to(const float* full, const uint16_t* x, size_t n) {
        for (size_t i = 0; i < n;) {
            const size_t end = std::min(n, i + 4096);
            uint32_t differ = 0;
            for (; i < end; ++i) {
                const __fp16 h = (__fp16)full[i];
                uint16_t bits;
                std::memcpy(&bits, &h, 2);
                differ |= bits ^ x[i];
            }
            if (differ) return false;
        }
        return true;
    }

    // Where a forward reads and writes: FP16 or FP32 in host memory. The GPU writes FP16 to a buffer that is given.
    struct Io {
        bool f16;
        const void* wav;
        const float* full;                  // see load_waves
        void *out, *feat;                   // feat: the normalized features, may be null
        id<MTLBuffer> out_buf, feat_buf;    // hold `out` and `feat`, or nil
        NSUInteger out_off, feat_off;
    };

    static void widen(const void* from, float* to, size_t n) {
        for (size_t i = 0; i < n; ++i) to[i] = ((const __fp16*)from)[i];
    }

    int forward(const Io& io, int B, int L_in, int want_hidden, int* out_T, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int T = output_length(L_in);
            if (B <= 0 || L_in <= 0 || T <= 0) { g_last_error = "Invalid audio length"; return -1; }
            if (out_T) *out_T = T;
            b_features = nil; n_features = 0;
            if (!ensure_bufs(B, L_in, T)) return failed();
            id<MTLBuffer> W = mb.weights.buf;
            load_waves(io.wav, io.f16, io.full, B, L_in);
            const bool logits = has_lm_head && !want_hidden;
            const bool to_out = io.f16 && io.out_buf && !logits; // the last norm writes the output
            const bool to_feat = io.f16 && io.feat_buf;
            id<MTLBuffer> feat = to_feat ? io.feat_buf : b_feat;
            const NSUInteger feat_off = to_feat ? io.feat_off : 0;

            const int D = hidden_dim, M = B * T, R = padded(M); // R: rows of the products of MPS
            const bool by_mps = nd_products && !in_registers(M);
            if (by_mps && !turn_encoder_weights()) return failed();
            int ln_tpg = (D >= 768) ? 256 : 128;

            mb.begin_pass();
            if (has_rel_pos && cached_rel_T != T) {
                RelBias1DParams rp { T, num_heads, num_buckets, max_bucket_distance };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:W offset:rel_attn_embed atIndex:0]; [e setBuffer:b_rel offset:0 atIndex:1];
                [e setBytes:&rp length:sizeof(rp) atIndex:2];
                mb.disp_threads_2d(p_rel_bias, 2 * T - 1, num_heads, 64, 1);
                cached_rel_T = T;
            }

            // Stage 1: Conv feature extractor and the norm of its output
            const int C_cur = conv_dim[num_conv_layers - 1];
            for (int b = 0, group = wave_group(L_in); b < B; b += group) {
                const int n = std::min(group, B - b);
                encode_convs(b, n, L_in);
                LayerNormParams lp { n * T, C_cur, 0, 0, ln_eps };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_conv_g offset:0 atIndex:0]; [e setBuffer:mb.dummy offset:0 atIndex:1];
                [e setBuffer:W offset:fp_ln_w atIndex:2]; [e setBuffer:W offset:fp_ln_b atIndex:3];
                [e setBuffer:feat offset:feat_off + (NSUInteger)b * T * C_cur * 2 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                mb.disp_groups(p_ln_f32, n * T, 1, 1, 128);
            }
            if (!m4.ready || !m4.encode(mb.cenc(), feat, feat_off, W, fp_proj_w, nil, 0, false, b_res, 0, M, D, C_cur, tfmetal::M4_EPI_FLOAT)) {
                mb.gemm_nt(feat, feat_off, W, fp_proj_w, b_res, 0, M, D, C_cur, true);
            }
            {
                BiasActParams bp { M, D };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:fp_proj_b atIndex:1];
                [e setBuffer:b_pos_in offset:0 atIndex:2]; [e setBytes:&bp length:sizeof(bp) atIndex:3];
                mb.disp_threads_2d(p_proj_bias, D, M);
            }

            // Stage 2: Grouped Positional Conv1d
            {
                int G = pos_conv_groups, C_g = D / G, K = pos_conv_kernel, pad = K / 2;
                if (b_pos_weights) {
                    encode_pos_fft(B, T);
                } else {
                    for (int g = 0; g < G; ++g) {
                        {
                            PosIm2ColParams pip { B, T, D, C_g, K, pad, g };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_pos_in offset:0 atIndex:0]; [e setBuffer:b_pos_col offset:0 atIndex:1];
                            [e setBytes:&pip length:sizeof(pip) atIndex:2];
                            mb.disp_threads_2d(p_pos_im2col, K * C_g, M);
                        }
                        mb.gemm_nt(b_pos_col, 0, W, pos_conv_w[g], b_pos_g, 0, M, C_g, K * C_g, true);
                        {
                            PosScatterParams psp { M, D, C_g, g };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_pos_g offset:0 atIndex:0]; [e setBuffer:b_pos_out offset:0 atIndex:1];
                            [e setBytes:&psp length:sizeof(psp) atIndex:2];
                            mb.disp_threads_2d(p_pos_scatter, C_g, M);
                        }
                    }
                }
                PosMergeParams pmp { M, D, do_stable_layer_norm, ln_eps };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:b_pos_out offset:0 atIndex:1];
                [e setBuffer:W offset:pos_conv_b atIndex:2];
                [e setBuffer:W offset:(do_stable_layer_norm ? layers[0].ln1_w : enc_ln_w) atIndex:3];
                [e setBuffer:W offset:(do_stable_layer_norm ? layers[0].ln1_b : enc_ln_b) atIndex:4];
                [e setBuffer:b_xnorm offset:0 atIndex:5]; [e setBytes:&pmp length:sizeof(pmp) atIndex:6];
                mb.disp_groups(p_pos_merge, M, 1, 1, ln_tpg);
            }

            // Stage 3: Transformer Encoder
            for (int l = 0; l < num_layers; ++l) {
                const auto& lo = layers[l];
                if (has_rel_pos) {
                    WavLMGateParams gp { B, T, num_heads, head_dim };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_xnorm offset:0 atIndex:0]; [e setBuffer:W offset:lo.gru_w atIndex:1];
                    [e setBuffer:W offset:lo.gru_b atIndex:2]; [e setBuffer:W offset:lo.gru_const atIndex:3];
                    [e setBuffer:b_gate offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                    mb.disp_groups(p_wavlm_gate, T, B * num_heads, 1, 32);
                }
                if (by_mps) {
                    product({b_xnorm, 0, F16}, {b_enc_w, enc_w[l].qkv, F16}, {b_qkv, 0, F16}, R, 3 * D, D);
                } else if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, lo.qkv_w, nil, 0, false, b_qkv, 0, M, 3 * D, D, tfmetal::M4_EPI_STORE)) {
                    mb.gemm_nt(b_xnorm, 0, W, lo.qkv_w, b_qkv, 0, M, 3 * D, D, false);
                }
                auto tp = tfp90::TiledAttnParams::packed(B, T, num_heads, head_dim, 1.0f / std::sqrt((float)head_dim), true);
                if (has_rel_pos) { tp.rel_row = 2 * T - 1; tp.rel_zero = T - 1; tp.has_gate = 1; }
                if (!mb.tiled_attn(head_dim, tp, {b_qkv}, {b_qkv, (NSUInteger)D * 2}, {b_qkv, (NSUInteger)D * 4}, {b_attn}, {b_rel}, {b_gate}, {W, lo.qkv_b})) {
                    W2VAttnParams ap { B, T, num_heads, head_dim, has_rel_pos, 1.0f / std::sqrt((float)head_dim) };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:W offset:lo.qkv_b atIndex:1];
                    [e setBuffer:has_rel_pos ? b_rel : mb.dummy offset:0 atIndex:2];
                    [e setBuffer:has_rel_pos ? b_gate : mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_attn offset:0 atIndex:4]; [e setBytes:&ap length:sizeof(ap) atIndex:5];
                    mb.disp_groups(p_attn, T, num_heads, B, 32);
                }
                if (by_mps) {
                    product({b_attn, 0, F16}, {b_enc_w, enc_w[l].out, F16}, {b_res, 0, F32}, R, D, D, true);
                } else if (!m4.ready || !m4.encode(mb.cenc(), b_attn, 0, W, lo.out_w, nil, 0, false, b_res, 0, M, D, D, tfmetal::M4_EPI_RESIDUAL)) {
                    mb.gemm_nt(b_attn, 0, W, lo.out_w, b_res, 0, M, D, D, true, 1.0f);
                }
                {
                    W2VResLnParams rlp { M, D, 1, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_res offset:0 atIndex:0];
                    [e setBuffer:W offset:lo.out_b atIndex:1];
                    [e setBuffer:W offset:(do_stable_layer_norm ? lo.ln2_w : lo.ln1_w) atIndex:2];
                    [e setBuffer:W offset:(do_stable_layer_norm ? lo.ln2_b : lo.ln1_b) atIndex:3];
                    [e setBuffer:b_xnorm offset:0 atIndex:4]; [e setBytes:&rlp length:sizeof(rlp) atIndex:5];
                    mb.disp_groups(do_stable_layer_norm ? p_res_pre_ln : p_res_post_ln, M, 1, 1, ln_tpg);
                }
                if (by_mps) {
                    product({b_xnorm, 0, F16}, {b_enc_w, enc_w[l].fc1, F16}, {b_mlp, 0, F16}, R, mlp_dim, D);
                    add_bias(b_mlp, M, mlp_dim, mlp_dim, lo.fc1_b, true);
                    product({b_mlp, 0, F16}, {b_enc_w, enc_w[l].fc2, F16}, {b_res, 0, F32}, R, D, mlp_dim, true);
                } else {
                    if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, lo.fc1_w, W, lo.fc1_b, true, b_mlp, 0, M, mlp_dim, D, tfmetal::M4_EPI_GELU_EXACT)) {
                        mb.gemm_nt(b_xnorm, 0, W, lo.fc1_w, b_mlp, 0, M, mlp_dim, D, false);
                        add_bias(b_mlp, M, mlp_dim, mlp_dim, lo.fc1_b, true);
                    }
                    if (!m4.ready || !m4.encode(mb.cenc(), b_mlp, 0, W, lo.fc2_w, nil, 0, false, b_res, 0, M, D, mlp_dim, tfmetal::M4_EPI_RESIDUAL)) {
                        mb.gemm_nt(b_mlp, 0, W, lo.fc2_w, b_res, 0, M, D, mlp_dim, true, 1.0f);
                    }
                }
                bool has_next = (l + 1 < num_layers);
                const bool last_pre = do_stable_layer_norm && !has_next, to = to_out && !has_next;
                const auto& norm = has_next ? layers[l + 1] : lo;
                W2VResLnParams rlp { M, D, !do_stable_layer_norm || has_next || has_lm_head || to, ln_eps };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:lo.fc2_b atIndex:1];
                [e setBuffer:W offset:last_pre ? enc_ln_w : do_stable_layer_norm ? norm.ln1_w : lo.ln2_w atIndex:2];
                [e setBuffer:W offset:last_pre ? enc_ln_b : do_stable_layer_norm ? norm.ln1_b : lo.ln2_b atIndex:3];
                [e setBuffer:to ? io.out_buf : b_xnorm offset:to ? io.out_off : 0 atIndex:4]; [e setBytes:&rlp length:sizeof(rlp) atIndex:5];
                mb.disp_groups(do_stable_layer_norm && has_next ? p_res_pre_ln : p_res_post_ln, M, 1, 1, ln_tpg);
            }
            if (logits) {
                if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, lm_head_w, nil, 0, false, b_head_pad, 0, M, vocab_size_pad, D, tfmetal::M4_EPI_FLOAT)) {
                    mb.gemm_nt(b_xnorm, 0, W, lm_head_w, b_head_pad, 0, M, vocab_size_pad, D, true);
                }
                SliceBiasParams sbp { M, vocab_size, vocab_size_pad, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_head_pad offset:0 atIndex:0]; [e setBuffer:W offset:lm_head_b atIndex:1];
                [e setBuffer:b_out offset:0 atIndex:2]; [e setBytes:&sbp length:sizeof(sbp) atIndex:3];
                mb.disp_threads_2d(p_slice_bias, vocab_size, M);
            }
            mb.end_cenc();
            [mb.cb commit];
            tfmetal::wait_until_done(mb.cb);
            const bool bad = tfmetal::cb_chain_failed(mb.cb, earlier, g_last_error);
            mb.cb = nil;
            if (bad) return failed();
            if (overrun) { overrun = false; g_last_error = "A product is larger than its buffers"; return -1; }
            n_features = (size_t)M * C_cur;
            b_features = to_feat ? nil : b_feat;
            if (io.feat && !to_feat) {
                if (io.f16) std::memcpy(io.feat, [b_feat contents], n_features * 2);
                else widen([b_feat contents], (float*)io.feat, n_features);
            }
            const float* values = (const float*)[(logits ? b_out : b_res) contents];
            const size_t n = (size_t)M * (logits ? vocab_size : D);
            if (to_out) {
            } else if (io.f16) {
                for (size_t i = 0; i < n; ++i) ((__fp16*)io.out)[i] = (__fp16)values[i];
            } else {
                std::memcpy(io.out, values, n * 4);
            }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace

extern "C" {
const char* tf_wav2vec2_last_error() { return g_last_error.c_str(); }
void tf_wav2vec2_destroy(void* h) { if (h) delete static_cast<W2VMetalEngine*>(h); }

void* tf_wav2vec2_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new W2VMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_wav2vec2.metal", "wav2vec2", "tf_wav2vec2_metal.metallib",
                          {"tf_metal_attn.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        auto read_arr = [&](const char* k, std::vector<int>& dst) {
            id a = c[[NSString stringWithUTF8String:k]];
            if ([a isKindOfClass:[NSArray class]]) for (NSNumber* n in (NSArray*)a) dst.push_back([n intValue]);
        };
        read_arr("conv_dim", eng->conv_dim); read_arr("conv_kernel", eng->conv_kernel); read_arr("conv_stride", eng->conv_stride);
        eng->num_conv_layers = (int)eng->conv_dim.size();
        eng->conv_bias            = tfp90::j_int(c, "conv_bias", 0);
        eng->feat_extract_norm    = tfp90::j_int(c, "feat_extract_norm", 0);
        eng->ln_eps               = tfp90::j_float(c, "ln_eps", 1e-5f);
        eng->hidden_dim           = tfp90::j_int(c, "hidden_dim", 768);
        eng->num_layers           = tfp90::j_int(c, "num_layers", 12);
        eng->num_heads            = tfp90::j_int(c, "num_heads", 12);
        eng->head_dim             = tfp90::j_int(c, "head_dim", eng->hidden_dim / eng->num_heads);
        eng->mlp_dim              = tfp90::j_int(c, "mlp_dim", eng->hidden_dim * 4);
        eng->pos_conv_kernel      = tfp90::j_int(c, "pos_conv_kernel", 128);
        eng->pos_conv_groups      = tfp90::j_int(c, "pos_conv_groups", 16);
        eng->do_stable_layer_norm = tfp90::j_int(c, "do_stable_layer_norm", 0);
        eng->has_rel_pos          = tfp90::j_int(c, "has_rel_pos", 0);
        eng->num_buckets          = tfp90::j_int(c, "num_buckets", 320);
        eng->max_bucket_distance  = tfp90::j_int(c, "max_bucket_distance", 800);
        eng->has_lm_head          = tfp90::j_int(c, "has_lm_head", 0);
        eng->vocab_size           = tfp90::j_int(c, "vocab_size", 0);
        eng->vocab_size_pad       = tfp90::j_int(c, "vocab_size_pad", eng->vocab_size);

        auto& m = eng->mb;
        eng->convs.resize((size_t)eng->num_conv_layers);
        for (int i = 0; i < eng->num_conv_layers; ++i) {
            std::string p = "conv" + std::to_string(i) + ".";
            eng->convs[i].w = m.off(p + "w");
            if (eng->conv_bias) eng->convs[i].b = m.off(p + "b");
            if (i == 0 || eng->feat_extract_norm == 1) {
                eng->convs[i].ln_w = m.off(p + "ln.w"); eng->convs[i].ln_b = m.off(p + "ln.b");
            }
        }
        eng->fp_ln_w = m.off("fp.ln.w"); eng->fp_ln_b = m.off("fp.ln.b");
        eng->fp_proj_w = m.off("fp.proj.w"); eng->fp_proj_b = m.off("fp.proj.b");
        eng->pos_conv_w.resize((size_t)eng->pos_conv_groups);
        for (int g = 0; g < eng->pos_conv_groups; ++g) eng->pos_conv_w[g] = m.off("pos_conv.w.g" + std::to_string(g));
        eng->pos_conv_b = m.off("pos_conv.b");
        eng->enc_ln_w = m.off("enc.ln.w"); eng->enc_ln_b = m.off("enc.ln.b");
        if (eng->has_rel_pos) eng->rel_attn_embed = m.off("rel_attn_embed");
        eng->layers.resize((size_t)eng->num_layers);
        for (int i = 0; i < eng->num_layers; ++i) {
            std::string p = "L" + std::to_string(i) + ".";
            auto& lo = eng->layers[i];
            lo.ln1_w = m.off(p + "ln1.w"); lo.ln1_b = m.off(p + "ln1.b");
            lo.qkv_w = m.off(p + "qkv.w"); lo.qkv_b = m.off(p + "qkv.b");
            lo.out_w = m.off(p + "out.w"); lo.out_b = m.off(p + "out.b");
            lo.ln2_w = m.off(p + "ln2.w"); lo.ln2_b = m.off(p + "ln2.b");
            lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = m.off(p + "fc1.b");
            lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = m.off(p + "fc2.b");
            if (eng->has_rel_pos) {
                lo.gru_w = m.off(p + "gru.w"); lo.gru_b = m.off(p + "gru.b"); lo.gru_const = m.off(p + "gru.const");
            }
        }
        if (eng->has_lm_head) { eng->lm_head_w = m.off("lm_head.w"); eng->lm_head_b = m.off("lm_head.b"); }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }
        if (eng->num_conv_layers < 2) { g_last_error = "Fewer than two convolutions"; delete eng; return nullptr; }
        for (int channels : eng->conv_dim) {
            if (channels % 4 || eng->hidden_dim % 4 || eng->mlp_dim % 4) { g_last_error = "A width is not a multiple of 4"; delete eng; return nullptr; }
        }

        eng->p_conv0        = m.pso("w2v_conv1d_in1_f32");
        eng->p_conv0_gn_part = m.pso("w2v_conv0_gn_part_f32");
        eng->p_conv0_gn_gelu[0] = m.pso("w2v_conv0_gn_gelu_float4");
        eng->p_conv0_gn_gelu[1] = m.pso("w2v_conv0_gn_gelu_half4");
        eng->p_gn_part      = m.pso("w2v_groupnorm_part_f32");
        eng->p_gn_merge     = m.pso("w2v_groupnorm_merge_f32");
        eng->p_ln_f32       = m.pso("w2v_layernorm_f32_to_f16");
        eng->p_bias_act     = m.pso("w2v_bias_act_f16");
        for (int from = 0; from < 2; ++from) eng->p_conv_stat[from] = m.pso(("w2v_conv_row_stat_" + std::to_string(from)).c_str());
        for (int from = 0; from < 2; ++from)
            for (int to = 0; to < 2; ++to)
                for (int half = 0; half + from < 2; ++half)
                    eng->p_conv_act[from][to][half] = m.pso(("w2v_conv_act_" + std::to_string(from) + std::to_string(to) + (half ? "_half4" : "_float4")).c_str());
        eng->p_proj_bias    = m.pso("w2v_proj_bias_copy_f16");
        eng->p_pos_im2col   = m.pso("w2v_pos_im2col_group_f16");
        eng->p_pos_scatter  = m.pso("w2v_scatter_pos_group_f32");
        eng->p_pos_spectrum = m.pso("w2v_pos_spectrum");
        eng->p_pos_fft      = m.pso("w2v_pos_fft");
        eng->p_pos_product2 = m.pso("w2v_pos_product_2");
        eng->p_pos_product8 = m.pso("w2v_pos_product_8");
        eng->p_pos_ifft     = m.pso("w2v_pos_ifft");
        eng->p_pos_merge    = m.pso("w2v_pos_gelu_res_ln");
        eng->p_rel_bias     = m.pso("w2v_wavlm_rel_bias_1d");
        eng->p_wavlm_gate   = m.pso("w2v_wavlm_gate_f32");
        eng->p_attn         = m.pso("w2v_flash_attn_f16");
        eng->p_res_post_ln  = m.pso("w2v_res_bias_post_ln");
        eng->p_res_pre_ln   = m.pso("w2v_res_bias_pre_ln");
        eng->p_slice_bias   = m.pso("w2v_slice_bias_f32");
        if (!eng->init_conv_weights()) { delete eng; return nullptr; }
        eng->init_pos_fft();
        eng->m4.init(m.ctx);
        if (eng->nd_products && !eng->in_registers(1500) && !eng->turn_encoder_weights()) { delete eng; return nullptr; } // 30 s of sound will need them
        eng->m4.save_archive();
        return (void*)eng;
    }
}

int tf_wav2vec2_output_length(void* h, int L_in) {
    return h ? static_cast<W2VMetalEngine*>(h)->output_length(L_in) : -1;
}

int tf_wav2vec2_features_f16(void* h, void* out, size_t values) {
    return h && out ? static_cast<W2VMetalEngine*>(h)->copy_features(out, values) : -1;
}

int tf_wav2vec2_forward_f32(
    void* h, const float* wav, int B, int L_in, int want_hidden, int /*unused_graph*/,
    float* out_ptr, int* out_T, double* out_ms)
{
    if (!h || !wav || !out_ptr) return -1;
    return static_cast<W2VMetalEngine*>(h)->forward({false, wav, nullptr, out_ptr, nullptr, nil, nil, 0, 0}, B, L_in, want_hidden, out_T, out_ms);
}

// Waves, output and, if not null, normalized features in id<MTLBuffer> of the default device that the host can address, all
// FP16 or all FP32. Nothing else may be at work on them. `full`, if not null: FP32 values from which FP16 waves may have been
// rounded, see load_waves. Returns 1 if a buffer is private to the GPU.
int tf_wav2vec2_forward_buffers(
    void* h, void* wav, size_t wav_off, const float* full, void* out, size_t out_off, void* feat, size_t feat_off, int f16,
    int B, int L_in, int want_hidden, double* out_ms)
{
    if (!h || !wav || !out) return -1;
    id<MTLBuffer> in_buf = (__bridge id<MTLBuffer>)wav, out_buf = (__bridge id<MTLBuffer>)out, feat_buf = (__bridge id<MTLBuffer>)feat;
    for (id<MTLBuffer> b : {in_buf, out_buf, feat_buf}) {
        if (b && b.storageMode != MTLStorageModeShared) return 1;
    }
    return static_cast<W2VMetalEngine*>(h)->forward(
        {f16 != 0, (char*)[in_buf contents] + wav_off, full, (char*)[out_buf contents] + out_off, feat_buf ? (char*)[feat_buf contents] + feat_off : nullptr,
         out_buf, feat_buf, out_off, feat_off}, B, L_in, want_hidden, nullptr, out_ms);
}
}
