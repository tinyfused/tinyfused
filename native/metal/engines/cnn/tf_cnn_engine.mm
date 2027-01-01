// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal General CNN Graph Engine (tf_cnn_engine.mm)
// Covers Package 7: ResNet-50, EfficientNetV2, MobileNetV3, ConvNeXt, YOLO C2f+SPPF, PP-OCR LCNet.
// Consumes the EXACT same `.tfw` + `.tfw.json` files as Bare-CUDA `libtf_cnn_cuda.so`!

#import "tf_metal_p90_rt.h"

namespace {

struct CnnIm2ColParams { int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw; };
struct CnnDwConvParams { int B, H_in, W_in, C, H_out, W_out, Kh, Kw, sh, sw, ph, pw, has_bias, act, write_f32, write_f16; };
struct CnnBiasActParams { int M, C, C_src_stride, has_bias, has_gamma, has_res, act, write_f32, write_f16; };
struct CnnScaleBiasActParams { int M, C, C_src_stride, has_bn_scale, has_bias, has_gamma, has_res, act, res_before_act, write_f32, write_f16; };
struct CnnLayoutParams { int B, C, H, W, is_f16; };
struct CnnGemmParams { int M, N, K, has_bn_scale, has_bias, has_gamma, has_res, act, res_before_act, in_is_f16, res_is_f16, write_f32, write_f16; };
struct CnnConv3x3Params { int B, H_in, W_in, C_in, H_out, W_out, C_out, sh, sw, ph, pw, has_bn_scale, has_bias, has_gamma, has_res, act, res_before_act, in_is_f16, res_is_f16, write_f32, write_f16; };
struct CnnConvParams { CnnGemmParams g; int H_in, W_in, C_in, H_out, W_out, kh, kw, sh, sw, ph, pw; };
struct CnnLnParams { int M, C, write_f32, write_f16; float eps; };
struct CnnGnParams { int B, HW, C, G, act, write_f32, write_f16; float eps; };
struct CnnGapParams { int B, HW, C, write_f32, write_f16; };
struct CnnSqueezeParams { int H, HW, C, mid, act, gate, has_b0, has_b1; };
struct CnnGateParams { int HW, C, write_f32, write_f16; }; // C counts the channels in fours
struct CnnPoolParams { int B, H_in, W_in, C, H_out, W_out, Kh, Kw, sh, sw, ph, pw, mode; };
struct CnnUpParams { int B, H_in, W_in, C, H_out, W_out, mode; };
struct CnnConcatParams { int M, C1, C2; };
struct CnnAdd2Params { int n, act; };
struct CnnSliceCParams { int M, C_in, c_start, C_out; };
struct CnnSliceBiasParams { int M, N, N_pad, has_bias, act; };

constexpr int OP_CONV2D = 0, OP_DWCONV2D = 1, OP_POOL2D = 2, OP_GAP = 3, OP_SE_BLOCK = 4;
constexpr int OP_LAYERNORM = 5, OP_GROUPNORM = 6, OP_UPSAMPLE2D = 7, OP_CONCAT2 = 8;
constexpr int OP_LINEAR = 9, OP_ADD2 = 10, OP_SLICE_C = 11;

struct CnnOp {
    int type = 0, in0 = 0, in1 = -1, out = 0;
    int c_in = 0, c_out = 0, c_out_pad = 0, c_mid = 0;
    int kh = 1, kw = 1, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;
    int act = 0, act2 = 7, mode = 0, groups = 1, c_start = 0;
    float eps = 1e-5f;
    NSUInteger w0 = 0, b0 = 0, w1 = 0, b1 = 0, gamma = 0, bn_scale = 0;
    bool has_b0 = false, has_b1 = false, has_gamma = false, has_bn_scale = false;
    bool write_f32 = true, write_f16 = false, res_before_act = false;
    bool pairs = false, pair_res = false; // written, or its residual read, as FP16 and what that leaves out (cnn_rest)
    bool on_halves = false; // a pooling from FP16 to FP16
    bool same_pad = false; // the padding of TensorFlow: ph and pw follow from the size of the image
    int line = 0; // cnn_m4_conv_lines: the values of a line of the kernel with the zeros that fill it up
    id<MTLBuffer> lines = nil;
    id<MTLBuffer> back = nil; // cnn_squeeze: the weights of the second layer as [c_mid][C]
};

struct SlotShape { int H = 0, W = 0, C = 0; };

// The size of what the window of op makes of an image, whose padding is set here where it depends on the size.
static SlotShape slide(CnnOp& op, SlotShape s, int C) {
    const int eh = (op.kh - 1) * op.dh + 1, ew = (op.kw - 1) * op.dw + 1;
    if (!op.same_pad) return { (s.H + 2 * op.ph - eh) / op.sh + 1, (s.W + 2 * op.pw - ew) / op.sw + 1, C };
    const int H = (s.H + op.sh - 1) / op.sh, W = (s.W + op.sw - 1) / op.sw;
    op.ph = std::max((H - 1) * op.sh + eh - s.H, 0) / 2;
    op.pw = std::max((W - 1) * op.sw + ew - s.W, 0) / 2;
    return { H, W, C };
}

static thread_local std::string g_last_error;

struct CnnMetalEngine {
    tfp90::MetalBase mb;
    tfmetal::M4Gemm m4;
    int in_c = 3, num_slots = 4, out_slot = 0, out_dim = 1000, out_is_spatial = 0;
    std::vector<CnnOp> ops;

    ~CnnMetalEngine() { m4.destroy(); }

    id<MTLComputePipelineState> p_dwconv, p_dwconv7x7, p_bias_act_res, p_scale_bias_act_res, p_f32_to_f16;
    id<MTLComputePipelineState> p_nchw_to_nhwc, p_nhwc_to_nchw;
    id<MTLComputePipelineState> p_gemm_64, p_gemm_32, p_conv3x3_64, p_conv3x3_32;
    id<MTLComputePipelineState> p_im2col4_f16, p_im2col16_f16;
    id<MTLComputePipelineState> p_m4_sk4;
    std::unordered_map<std::string, id<MTLComputePipelineState>> m4_pso_cache;
    bool cnn_m4_enabled = false;
    id<MTLComputePipelineState> p_ln, p_gap, p_pool, p_pool_halves, p_up, p_concat2, p_add2, p_slice_c, p_slice_bias;
    id<MTLComputePipelineState> p_dwconv3x3, p_line_sums, p_squeeze, p_gate;

    static constexpr int kZeros = 4096; // values for the pixels outside of an image
    bool has_cnn_m4() const { return cnn_m4_enabled && p_m4_sk4 != nil; }

    // The pipeline of a kernel that ends with cnn_m4_apply_epilogue, for what follows this convolution.
    id<MTLComputePipelineState> get_cnn_m4_pso(const char* name, const CnnOp& op, bool down = false, bool gated = false) {
        const bool flags[] = { op.has_bn_scale, down, op.has_gamma, op.in1 >= 0, op.res_before_act, op.write_f32, op.write_f16, gated, op.pair_res, op.pairs };
        std::string key = std::string(name) + "/" + std::to_string(op.act) + "/";
        for (bool f : flags) key += f ? '1' : '0';
        auto it = m4_pso_cache.find(key);
        if (it != m4_pso_cache.end()) return it->second;
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        const int32_t act = op.act;
        [cv setConstantValue:&act type:MTLDataTypeInt atIndex:0];
        [cv setConstantValues:flags type:MTLDataTypeBool withRange:NSMakeRange(1, sizeof(flags))];
        NSError* err = nil;
        id<MTLFunction> fn = [mb.ctx.lib newFunctionWithName:[NSString stringWithUTF8String:name]
                                              constantValues:cv
                                                       error:&err];
        if (!fn) return nil;
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        if (mb.ctx.archive) desc.binaryArchives = @[mb.ctx.archive];
        id<MTLComputePipelineState> pso = [mb.ctx.device newComputePipelineStateWithDescriptor:desc
                                                                                       options:MTLPipelineOptionNone
                                                                                    reflection:nil
                                                                                         error:&err];
        if (!pso) return nil;
        if (mb.ctx.archive) {
            NSError* aerr = nil;
            if ([mb.ctx.archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                mb.ctx.archive_dirty = true;
            }
        }
        m4_pso_cache[key] = pso;
        return pso;
    }

    bool cnn_m4_uses_splitk(int M, int N, int K) const {
        return N <= 1024 && ((K >= 2048 && M <= 196) || (K >= 512 && M <= 50));
    }

    // The residual of a kernel of cnn_m4.
    id<MTLBuffer> residual(const CnnOp& op) { return op.in1 < 0 ? mb.dummy : op.pair_res ? halves[op.in1] : slots[op.in1]; }

    // What a kernel of cnn_m4 reads and writes besides its rows and weights.
    void bind_m4_conv(id<MTLComputeCommandEncoder> e, id<MTLBuffer> A, id<MTLBuffer> weights, NSUInteger w0, const CnnOp& op) {
        id<MTLBuffer> W = mb.weights.buf, D = mb.dummy;
        [e setBuffer:A offset:0 atIndex:0];
        [e setBuffer:weights offset:w0 atIndex:1];
        [e setBuffer:op.has_bn_scale ? W : D offset:op.has_bn_scale ? op.bn_scale : 0 atIndex:2];
        [e setBuffer:op.has_b0 ? W : D offset:op.has_b0 ? op.b0 : 0 atIndex:3];
        [e setBuffer:op.has_gamma ? W : D offset:op.has_gamma ? op.gamma : 0 atIndex:4];
        [e setBuffer:residual(op) offset:0 atIndex:5];
        [e setBuffer:op.write_f32 ? slots[op.out] : D offset:0 atIndex:6];
        [e setBuffer:op.write_f16 ? halves[op.out] : D offset:0 atIndex:7];
    }

    static CnnGemmParams gemm_params(const CnnOp& op, int M, int K, bool in_is_f16) {
        return { M, op.c_out, K, op.has_bn_scale ? 1 : 0, op.has_b0 ? 1 : 0, op.has_gamma ? 1 : 0, (op.in1 >= 0) ? 1 : 0, op.act,
                 op.res_before_act ? 1 : 0, in_is_f16 ? 1 : 0, 0, op.write_f32 ? 1 : 0, op.write_f16 ? 1 : 0 };
    }

    // The kernel with which a convolution reads the image itself, so that no buffer holds the rows of X. No pipeline: it does not.
    struct Direct { id<MTLComputePipelineState> pso = nil; tfmetal::BlockTile tile {}; int M = 0, K = 0; };

    Direct direct_conv(const CnnOp& op, SlotShape s, int B, int Ho, int Wo) {
        if (!has_cnn_m4() || is_plain(op) || op.in0 == op.out || op.c_out != op.c_out_pad || op.dh != 1 || op.dw != 1) return {};
        const int M = B * Ho * Wo, K = op.kh * (op.lines ? op.line : op.kw * s.C);
        const tfmetal::BlockTile t = conv_tile([mb.ctx.device supportsFamily:MTLGPUFamilyApple9], op, (size_t)B * s.H * s.W, s.C, M, K);
        if (!t.rows) return {};
        char name[40];
        snprintf(name, sizeof(name), "cnn_m4_%s_%dx%dx%d_%d", op.lines ? "lines" : "conv", t.rows, t.outputs, t.unit, t.parts);
        id<MTLComputePipelineState> pso = get_cnn_m4_pso(name, op, t.down);
        return fits(pso, t) ? Direct{ pso, t, M, K } : Direct{};
    }

    static bool fits(id<MTLComputePipelineState> pso, const tfmetal::BlockTile& t) {
        return pso && pso.threadExecutionWidth == 32 && pso.maxTotalThreadsPerThreadgroup >= (NSUInteger)(32 * t.parts);
    }

    // The tile for direct_conv, timed on an M1 and an M3 Pro.
    static tfmetal::BlockTile conv_tile(bool apple9, const CnnOp& op, size_t pixels, int C, int M, int K) {
        if (op.lines) return { 2, 4, op.line / 8, 1, false };
        if (C % 8 || C > kZeros) return {};
        const bool down = pixels * C < (size_t)K * op.c_out; // what is smaller, the image or the weights, stays in the cache
        const int parts = M <= (apple9 ? 400 : 100) && K >= 256 ? 4 : 1;
        const bool threes = (op.c_out + 23) / 24 * 24 <= op.c_out / 8 * 9; // three blocks of outputs waste little
        if (C % 16) return { threes ? 3 : 4, threes ? 3 : 2, 1, 1, down };
        if (C % 32) return parts == 1 && threes ? tfmetal::BlockTile{ 3, 3, 2, 1, down } : tfmetal::BlockTile{ 4, 2, 2, parts, down };
        if (parts > 1) return { 2, 2, 4, parts, down };
        if (apple9 || op.c_out < 256) return { 3, 2, 4, 1, down };
        return { 2, 3, 4, 1, down };
    }

    void encode_direct_conv(const Direct& d, const CnnOp& op, SlotShape s, int Ho, int Wo) {
        id<MTLBuffer> A = op.lines ? slots[op.in0] : half_of(op.in0, d.M / (Ho * Wo) * s.H * s.W * s.C);
        const CnnConvParams cp { gemm_params(op, d.M, d.K, !op.lines), s.H, s.W, s.C, Ho, Wo, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        bind_m4_conv(e, A, op.lines ? op.lines : mb.weights.buf, op.lines ? 0 : op.w0, op);
        [e setBytes:&cp length:sizeof(cp) atIndex:8];
        [e setBuffer:b_zeros offset:0 atIndex:9];
        tfmetal::dispatch_blocks(e, d.pso, d.tile, d.M, op.c_out);
    }

    // The product of the pixels as they lie, in the registers of a SIMD group. No tile: Apple's product is as fast.
    struct Plain { id<MTLComputePipelineState> pso = nil; tfmetal::BlockTile tile {}; };

    Plain plain_product(const CnnOp& op, int M, int K, bool gated) {
        const bool apple9 = [mb.ctx.device supportsFamily:MTLGPUFamilyApple9];
        const int N = op.c_out;
        if (N % 2) return {};
        tfmetal::BlockTile t = tfmetal::block_tile(apple9, M, N, K);
        if (!t.rows && gated && K % 16 == 0) t = K % 32 == 0 ? tfmetal::BlockTile{ 3, 2, 4, 1, M < N } : tfmetal::BlockTile{ 4, 2, 2, 1, M < N };
        if (!t.rows) return {};
        char name[40];
        snprintf(name, sizeof(name), "cnn_m4_blocks_%dx%dx%d_%d", t.rows, t.outputs, t.unit, t.parts);
        id<MTLComputePipelineState> pso = get_cnn_m4_pso(name, op, t.down, gated);
        return fits(pso, t) ? Plain{ pso, t } : Plain{};
    }

    // With gates, [B][K] for images of `pixels` rows, X is first multiplied by them.
    bool encode_plain(const Plain& plain, id<MTLBuffer> X, const CnnOp& op, int M, int K, int pixels = 0) {
        if (!plain.pso) return false;
        const CnnGemmParams gp = gemm_params(op, M, K, true);
        id<MTLComputeCommandEncoder> e = mb.cenc();
        bind_m4_conv(e, X, mb.weights.buf, op.w0, op);
        [e setBytes:&gp length:sizeof(gp) atIndex:8];
        if (pixels) {
            [e setBuffer:b_gates offset:0 atIndex:9];
            [e setBytes:&pixels length:4 atIndex:10];
        }
        return tfmetal::dispatch_blocks(e, plain.pso, plain.tile, M, op.c_out);
    }

    bool encode_m4_conv(id<MTLBuffer> A_f16, const CnnOp& op, int M, int K) {
        if (!has_cnn_m4() || op.c_out != op.c_out_pad) return false;
        id<MTLBuffer> W = mb.weights.buf;
        id<MTLBuffer> D = mb.dummy;
        id<MTLComputeCommandEncoder> e = mb.cenc();
        const int N = op.c_out;
        const CnnGemmParams gp = gemm_params(op, M, K, true);
        auto bind = [&] {
            bind_m4_conv(e, A_f16, W, op.w0, op);
            [e setBytes:&gp length:sizeof(gp) atIndex:8];
        };
        if (encode_plain(plain_product(op, M, K, false), A_f16, op, M, K)) return true;
        if (cnn_m4_uses_splitk(M, N, K)) {
            id<MTLComputePipelineState> p_red = get_cnn_m4_pso("cnn_m4_splitk4_reduce", op);
            if (!p_red) return false;
            [e setComputePipelineState:p_m4_sk4];
            [e setBuffer:A_f16 offset:0 atIndex:0];
            [e setBuffer:W offset:op.w0 atIndex:1];
            [e setBuffer:b_tmp offset:0 atIndex:2];
            [e setBytes:&gp length:sizeof(gp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + 15) / 16), (NSUInteger)((M + 15) / 16), 4)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e setComputePipelineState:p_red];
            [e setBuffer:b_tmp offset:0 atIndex:0];
            [e setBuffer:op.has_bn_scale ? W : D offset:op.has_bn_scale ? op.bn_scale : 0 atIndex:1];
            [e setBuffer:op.has_b0 ? W : D offset:op.has_b0 ? op.b0 : 0 atIndex:2];
            [e setBuffer:op.has_gamma ? W : D offset:op.has_gamma ? op.gamma : 0 atIndex:3];
            [e setBuffer:residual(op) offset:0 atIndex:4];
            [e setBuffer:op.write_f32 ? slots[op.out] : D offset:0 atIndex:5];
            [e setBuffer:op.write_f16 ? halves[op.out] : D offset:0 atIndex:6];
            [e setBytes:&gp length:sizeof(gp) atIndex:7];
            [e dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(N, 32), (NSUInteger)std::min(M, 4), 1)];
            return true;
        }
        const char* kname = "cnn_m4_gemm_16x16_1";
        int tm = 16, tn = 16, nsg = 1;
        if (M >= 2048 && N >= 256) {
            kname = "cnn_m4_gemm_64x32_4"; tm = 64; tn = 32; nsg = 4;
        } else if (M > 64) {
            if (K >= 1024) {
                kname = "cnn_m4_gemm_32x32_4"; tm = 32; tn = 32; nsg = 4;
            } else {
                kname = "cnn_m4_gemm_16x16_1"; tm = 16; tn = 16; nsg = 1;
            }
        } else if (N >= 2048) {
            kname = "cnn_m4_gemm_32x32_4"; tm = 32; tn = 32; nsg = 4;
        } else {
            int c16 = ((M + 15) / 16) * 16;
            int c32 = ((M + 31) / 32) * 32;
            if (c16 <= c32) { kname = "cnn_m4_gemm_16x16_1"; tm = 16; tn = 16; nsg = 1; }
            else            { kname = "cnn_m4_gemm_32x16_1"; tm = 32; tn = 16; nsg = 1; }
        }
        id<MTLComputePipelineState> pso = get_cnn_m4_pso(kname, op);
        if (!pso) return false;
        [e setComputePipelineState:pso];
        bind();
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + tn - 1) / tn), (NSUInteger)((M + tm - 1) / tm), 1)
          threadsPerThreadgroup:MTLSizeMake((NSUInteger)(32 * nsg), 1, 1)];
        return true;
    }

    // A product of the pixels as they lie, into another slot.
    static bool is_plain(const CnnOp& op) {
        return op.type == OP_CONV2D && op.kh == 1 && op.kw == 1 && op.sh == 1 && op.sw == 1 && op.ph == 0 && op.pw == 0 && op.in0 != op.out;
    }

    void encode_conv(const CnnOp& op, SlotShape s, int B, int Ho, int Wo) {
        const int M = B * Ho * Wo, K = op.kh * op.kw * s.C;
        id<MTLBuffer> W = mb.weights.buf, D = mb.dummy;
        const Direct direct = direct_conv(op, s, B, Ho, Wo);
        if (direct.pso) return encode_direct_conv(direct, op, s, Ho, Wo);
        if (is_plain(op) && has_cnn_m4() && op.c_out == op.c_out_pad && encode_m4_conv(half_of(op.in0, M * K), op, M, K)) return;
        if (op.pairs || op.pair_res) { needs_f32 = true; return; } // the kernels below know no pairs
        const bool rounded = is_half[op.in0] && reads_half(op);
        id<MTLBuffer> src = rounded ? halves[op.in0] : slots[op.in0], out32 = op.write_f32 ? slots[op.out] : D, out16 = op.write_f16 ? halves[op.out] : D;
        if (is_plain(op)) {
            const CnnGemmParams gp = gemm_params(op, M, K, rounded);
            auto e = mb.cenc();
            [e setBuffer:src offset:0 atIndex:0];
            [e setBuffer:W offset:op.w0 atIndex:1];
            [e setBuffer:op.has_bn_scale ? W : D offset:op.has_bn_scale ? op.bn_scale : 0 atIndex:2];
            [e setBuffer:op.has_b0 ? W : D offset:op.has_b0 ? op.b0 : 0 atIndex:3];
            [e setBuffer:op.has_gamma ? W : D offset:op.has_gamma ? op.gamma : 0 atIndex:4];
            [e setBuffer:(op.in1 >= 0) ? slots[op.in1] : D offset:0 atIndex:5];
            [e setBuffer:out32 offset:0 atIndex:6];
            [e setBuffer:out16 offset:0 atIndex:7];
            [e setBytes:&gp length:sizeof(gp) atIndex:8];
            if (M <= 64) mb.disp_groups(p_gemm_32, (op.c_out + 63) / 64, (M + 31) / 32, 1, 128);
            else mb.disp_groups(p_gemm_64, (op.c_out + 63) / 64, (M + 63) / 64, 1, 128);
            return;
        }
        if (fused_3x3(op, s.C)) {
            const CnnConv3x3Params cp {
                B, s.H, s.W, s.C, Ho, Wo, op.c_out,
                op.sh, op.sw, op.ph, op.pw,
                op.has_bn_scale ? 1 : 0, op.has_b0 ? 1 : 0, 0,
                (op.in1 >= 0) ? 1 : 0, op.act, op.res_before_act ? 1 : 0,
                rounded ? 1 : 0, 0, op.write_f32 ? 1 : 0, op.write_f16 ? 1 : 0
            };
            auto e = mb.cenc();
            [e setBuffer:src offset:0 atIndex:0];
            [e setBuffer:W offset:op.w0 atIndex:1];
            [e setBuffer:op.has_bn_scale ? W : D offset:op.has_bn_scale ? op.bn_scale : 0 atIndex:2];
            [e setBuffer:op.has_b0 ? W : D offset:op.has_b0 ? op.b0 : 0 atIndex:3];
            [e setBuffer:D offset:0 atIndex:4];
            [e setBuffer:(op.in1 >= 0) ? slots[op.in1] : D offset:0 atIndex:5];
            [e setBuffer:out32 offset:0 atIndex:6];
            [e setBuffer:out16 offset:0 atIndex:7];
            [e setBytes:&cp length:sizeof(cp) atIndex:8];
            if (M <= 256 || (M <= 512 && op.c_out <= 512)) mb.disp_groups(p_conv3x3_32, (op.c_out + 63) / 64, (M + 31) / 32, 1, 128);
            else mb.disp_groups(p_conv3x3_64, (op.c_out + 63) / 64, (M + 63) / 64, 1, 128);
            return;
        }
        // The rows of X are written out.
        const CnnIm2ColParams ip { B, s.H, s.W, s.C, Ho, Wo, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw, op.dh, op.dw };
        auto e = mb.cenc();
        [e setBuffer:src offset:0 atIndex:0];
        [e setBuffer:b_col offset:0 atIndex:1];
        [e setBytes:&ip length:sizeof(ip) atIndex:2];
        if (rounded) {
            const int wide = ((s.C & 15) == 0) ? 16 : 4;
            mb.disp_threads_2d(wide == 16 ? p_im2col16_f16 : p_im2col4_f16, K / wide, M);
        } else {
            mb.disp_im2col(K, M, s.C);
        }
        if (encode_m4_conv(b_col, op, M, K)) return;
        mb.gemm_nt(b_col, 0, W, op.w0, b_tmp, 0, M, op.c_out_pad, K, true);
        e = mb.cenc();
        [e setBuffer:b_tmp offset:0 atIndex:0];
        if (op.has_bn_scale || op.res_before_act) {
            const CnnScaleBiasActParams bp { M, op.c_out, op.c_out_pad, op.has_bn_scale ? 1 : 0, op.has_b0 ? 1 : 0, op.has_gamma ? 1 : 0, (op.in1 >= 0) ? 1 : 0, op.act, op.res_before_act ? 1 : 0, op.write_f32 ? 1 : 0, op.write_f16 ? 1 : 0 };
            [e setBuffer:op.has_bn_scale ? W : D offset:op.has_bn_scale ? op.bn_scale : 0 atIndex:1];
            [e setBuffer:op.has_b0 ? W : D offset:op.has_b0 ? op.b0 : 0 atIndex:2];
            [e setBuffer:op.has_gamma ? W : D offset:op.has_gamma ? op.gamma : 0 atIndex:3];
            [e setBuffer:(op.in1 >= 0) ? slots[op.in1] : D offset:0 atIndex:4];
            [e setBuffer:out32 offset:0 atIndex:5];
            [e setBuffer:out16 offset:0 atIndex:6];
            [e setBytes:&bp length:sizeof(bp) atIndex:7];
            mb.disp_threads_2d(p_scale_bias_act_res, op.c_out, M);
        } else {
            const CnnBiasActParams bp { M, op.c_out, op.c_out_pad, op.has_b0 ? 1 : 0, op.has_gamma ? 1 : 0, (op.in1 >= 0) ? 1 : 0, op.act, op.write_f32 ? 1 : 0, op.write_f16 ? 1 : 0 };
            [e setBuffer:op.has_b0 ? W : D offset:op.has_b0 ? op.b0 : 0 atIndex:1];
            [e setBuffer:op.has_gamma ? W : D offset:op.has_gamma ? op.gamma : 0 atIndex:2];
            [e setBuffer:(op.in1 >= 0) ? slots[op.in1] : D offset:0 atIndex:3];
            [e setBuffer:out32 offset:0 atIndex:4];
            [e setBuffer:out16 offset:0 atIndex:5];
            [e setBytes:&bp length:sizeof(bp) atIndex:6];
            mb.disp_threads_2d(p_bias_act_res, op.c_out, M);
        }
    }

    bool fused_3x3(const CnnOp& op, int C) const {
        return !has_cnn_m4() && op.type == OP_CONV2D && op.kh == 3 && op.kw == 3 && op.dh == 1 && op.dw == 1 &&
               C == op.c_in && op.c_in >= 8 && (op.c_in & 7) == 0 && op.in0 != op.out && !op.has_gamma;
    }

    // The next step, if it is a product of the pixels as they lie that can apply the gates of the squeeze-and-excitation i itself.
    Plain gated_next(size_t i, SlotShape s, int B) {
        if (!has_cnn_m4() || i + 1 == ops.size()) return {};
        const CnnOp &op = ops[i], &next = ops[i + 1];
        const bool alone = next.in0 == op.out && next.in1 != op.out && next.out != op.in0 && dies(i + 1, op.out);
        if (!alone || !is_plain(next) || next.c_out != next.c_out_pad) return {};
        return plain_product(next, B * s.H * s.W, s.C, true);
    }

    // The gates for the images in slot in0.
    void encode_squeeze(const CnnOp& op, SlotShape s, int B, bool summed) {
        id<MTLBuffer> W = mb.weights.buf, D = mb.dummy, images = half_of(op.in0, B * s.H * s.W * s.C);
        id<MTLComputeCommandEncoder> e = mb.cenc();
        if (!summed) {
            const int size[2] = { s.W, s.C / 4 };
            [e setBuffer:images offset:0 atIndex:0];
            [e setBuffer:b_sums offset:0 atIndex:1];
            [e setBytes:size length:sizeof(size) atIndex:2];
            mb.disp_threads_2d(p_line_sums, s.C / 4, B * s.H);
        }
        const CnnSqueezeParams sp { s.H, s.H * s.W, s.C, op.c_mid, op.act, op.act2, op.has_b0 ? 1 : 0, op.has_b1 ? 1 : 0 };
        const int groups = std::min((s.C + 127) / 128, kSqueezeGroups);
        [e setBuffer:b_sums offset:0 atIndex:0];
        [e setBuffer:W offset:op.w0 atIndex:1];
        [e setBuffer:op.has_b0 ? W : D offset:op.has_b0 ? op.b0 : 0 atIndex:2];
        [e setBuffer:op.back offset:0 atIndex:3];
        [e setBuffer:op.has_b1 ? W : D offset:op.has_b1 ? op.b1 : 0 atIndex:4];
        [e setBuffer:b_gates offset:0 atIndex:5];
        [e setBytes:&sp length:sizeof(sp) atIndex:6];
        [e setThreadgroupMemoryLength:(NSUInteger)(groups * op.c_mid * 4 + 15) / 16 * 16 atIndex:0];
        mb.disp_groups(p_squeeze, B, 1, 1, groups * 32);
    }

    static inline int ln_tpg(int C) {
        if ((C & 3) == 0 && C <= 256) return 32;
        return (C >= 512) ? 256 : 128;
    }

    // Whether nobody reads what step i left in slot s: the steps after it write the slot before one reads it.
    bool dies(size_t i, int s) const {
        for (size_t k = i + 1; k < ops.size(); ++k) {
            if (ops[k].in0 == s || ops[k].in1 == s) return false;
            if (ops[k].out == s) return true;
        }
        return s != out_slot;
    }

    static bool is_dwconv3x3(const CnnOp& op) {
        return op.type == OP_DWCONV2D && op.kh == 3 && op.kw == 3 && op.c_in % 4 == 0 && op.in0 != op.out;
    }
    // Whether step i is a depthwise convolution that adds up its lines for the squeeze-and-excitation after it.
    bool leaves_sums(size_t i) const {
        return is_dwconv3x3(ops[i]) && i + 1 < ops.size() && ops[i + 1].type == OP_SE_BLOCK && ops[i + 1].in0 == ops[i].out;
    }
    static bool reads_half(const CnnOp& op) {
        return op.type == OP_LINEAR || op.type == OP_SE_BLOCK || is_dwconv3x3(op) || is_plain(op) || op.on_halves ||
               (op.type == OP_CONV2D && op.in0 != op.out && op.c_in % 4 == 0);
    }
    static bool writes_half(const CnnOp& op) {
        const int type = op.type;
        return type == OP_CONV2D || type == OP_DWCONV2D || type == OP_SE_BLOCK || type == OP_LAYERNORM || type == OP_GROUPNORM || type == OP_GAP || op.on_halves;
    }

    // In which forms the steps after step i read what it writes, before one of them writes the slot again.
    struct Readers { bool f16 = false, f32 = false, all_add = true; std::vector<CnnOp*> adding; }; // all_add: nothing but residuals takes FP32
    Readers readers_of(size_t i) {
        const int s = ops[i].out;
        Readers r;
        bool over = false;
        for (size_t k = i + 1; k < ops.size() && !over; ++k) {
            CnnOp& op = ops[k];
            if (op.in0 == s) {
                (reads_half(op) ? r.f16 : r.f32) = true;
                r.all_add = r.all_add && reads_half(op);
            }
            if (op.in1 == s) {
                r.f32 = true;
                r.all_add = r.all_add && ends_in_m4(op);
                r.adding.push_back(&op);
            }
            over = op.out == s;
        }
        if (!over && s == out_slot) { r.f32 = true; r.all_add = false; }
        return r;
    }

    // Whether a kernel of cnn_m4 does this step for images of every size.
    static bool ends_in_m4(const CnnOp& op) {
        return op.type == OP_CONV2D && op.c_out == op.c_out_pad && op.in0 != op.out && (is_plain(op) || (op.dh == 1 && op.dw == 1 && op.c_in % 8 == 0 && op.c_in <= kZeros));
    }

    // Convolutions read FP16 and everything else FP32: a result is written in the forms that somebody reads. A residual that only
    // kernels of cnn_m4 write and add needs no FP32: they write what FP16 leaves out.
    void choose_forms(bool with_pairs) {
        for (size_t i = 0; i < ops.size(); ++i) {
            CnnOp& op = ops[i];
            op.on_halves = false;
            if (op.type != OP_POOL2D || op.mode != 0 || i == 0) continue;
            const Readers r = readers_of(i);
            op.on_halves = ops[i - 1].type == OP_CONV2D && ops[i - 1].out == op.in0 && ops[i - 1].c_out % 4 == 0 && op.in0 != op.out && r.f16 && !r.f32;
        }
        for (CnnOp& op : ops) op.pairs = op.pair_res = false;
        for (size_t i = 0; i < ops.size(); ++i) {
            CnnOp& op = ops[i];
            const Readers r = readers_of(i);
            op.pairs = with_pairs && r.f32 && r.all_add && ends_in_m4(op);
            op.write_f16 = op.pairs || (r.f16 && writes_half(op));
            op.write_f32 = !op.pairs && (r.f32 || !op.write_f16);
            if (op.pairs) for (CnnOp* next : r.adding) next->pair_res = true;
        }
    }

    void optimize_graph() {
        // 1. Fuse ResNet shortcut in-place (in0 == out) by redirecting to a fresh slot so fused 1x1 GEMM can run!
        for (size_t i = 0; i < ops.size(); ++i) {
            auto& op = ops[i];
            if (op.type == OP_CONV2D && op.kh == 1 && op.kw == 1 && op.in0 == op.out && op.in1 < 0) {
                int old_s = op.out;
                int new_s = num_slots++;
                op.out = new_s;
                for (size_t j = i + 1; j < ops.size(); ++j) {
                    if (ops[j].in0 == old_s) ops[j].in0 = new_s;
                    if (ops[j].in1 == old_s) ops[j].in1 = new_s;
                    if (ops[j].out == old_s) {
                        if (ops[j].type == OP_ADD2 && (ops[j].in0 == new_s || ops[j].in1 == new_s)) {
                            // Keep residual output in old_s so subsequent blocks read old_s!
                            break;
                        }
                        break;
                    }
                }
            }
        }
        // 2. Fuse OP_CONV2D (no res, no act) + immediately following OP_ADD2 -> single fused conv+res+act!
        std::vector<CnnOp> fused;
        fused.reserve(ops.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            if (i + 1 < ops.size() && ops[i].type == OP_CONV2D && ops[i].in1 < 0 && ops[i].act == 0 && !ops[i].has_gamma &&
                ops[i + 1].type == OP_ADD2 && (ops[i + 1].in0 == ops[i].out || ops[i + 1].in1 == ops[i].out)) {
                int conv_out = ops[i].out;
                int other = (ops[i + 1].in0 == conv_out) ? ops[i + 1].in1 : ops[i + 1].in0;
                if (dies(i + 1, conv_out) && ops[i].in0 != ops[i + 1].out) {
                    CnnOp merged = ops[i];
                    merged.in1 = other;
                    merged.out = ops[i + 1].out;
                    merged.act = ops[i + 1].act;
                    merged.res_before_act = true;
                    fused.push_back(merged);
                    ++i;
                    continue;
                }
            }
            fused.push_back(ops[i]);
        }
        ops = std::move(fused);
        // 3. What each step writes.
        choose_forms(has_cnn_m4());
    }

    std::vector<id<MTLBuffer>> slots, halves; // the values of a slot in FP32 and in FP16
    std::vector<size_t> slot_caps, half_caps;
    std::vector<char> is_half; // whether `halves` holds what the slot does
    bool needs_f32 = false; // a step of the pass under way found no kernel for its pairs
    id<MTLBuffer> b_col = nil, b_tmp = nil, b_sums = nil, b_gates = nil, b_zeros = nil;
    id<MTLBuffer> b_io_in = nil, b_io_out = nil;
    size_t cap_col = 0, cap_tmp = 0, cap_sums = 0, cap_gates = 0, cap_io_in = 0, cap_io_out = 0;

    // The most threads, in SIMD groups, and hidden values that cnn_squeeze can have. Each thread takes up to eight channels.
    static constexpr int kSqueezeGroups = 16, kSqueezed = 512;

    // The weights that cnn_squeeze reads the other way round.
    bool turn_squeezes() {
        for (CnnOp& op : ops) {
            if (op.type != OP_SE_BLOCK) continue;
            const int C = op.c_out, mid = op.c_mid;
            if (C % 4 || C > kSqueezeGroups * 256 || mid > kSqueezed) return false;
            op.back = mb.alloc((size_t)C * mid * 2);
            if (!op.back) return false;
            const __fp16* from = (const __fp16*)((const char*)mb.weights.buf.contents + op.w1);
            __fp16* to = (__fp16*)op.back.contents;
            for (int c = 0; c < C; ++c)
                for (int j = 0; j < mid; ++j) to[(size_t)j * C + c] = from[(size_t)c * mid + j];
        }
        return true;
    }

    // The weights for cnn_m4_conv_lines, where a convolution of few channels can use it.
    void fill_lines() {
        for (CnnOp& op : ops) {
            const int n = op.kw * op.c_in, line = (n + 7) / 8 * 8;
            if (op.type != OP_CONV2D || op.c_in % 4 == 0 || line < 16 || line > 24) continue;
            op.lines = [mb.ctx.device newBufferWithLength:(size_t)op.c_out_pad * op.kh * line * 2 options:MTLResourceStorageModeShared];
            if (!op.lines) continue;
            op.line = line;
            const __fp16* from = (const __fp16*)((const char*)mb.weights.buf.contents + op.w0);
            __fp16* to = (__fp16*)op.lines.contents;
            for (int i = 0; i < op.c_out_pad * op.kh; ++i) std::memcpy(to + (size_t)i * line, from + (size_t)i * n, (size_t)n * 2);
        }
    }

    void ensure_private_buf(__strong id<MTLBuffer>& buf, size_t& cap, size_t need) {
        if (cap >= need && buf != nil) return;
        size_t sz = std::max<size_t>(need, 256);
        buf = mb.alloc_private(sz);
        cap = buf ? sz : 0;
    }

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        slots.clear(); halves.clear(); slot_caps.clear(); half_caps.clear();
        mb.drop({ &b_col, &b_tmp, &b_sums, &b_gates, &b_io_in, &b_io_out });
        return -1;
    }

    // Y = X Wᵀ for M rows of X in FP16, with Y in FP32.
    void encode_rows(id<MTLBuffer> X, NSUInteger w, id<MTLBuffer> Y, int M, int N, int K) {
        if (m4.ready && m4.encode(mb.cenc(), X, 0, mb.weights.buf, w, mb.dummy, 0, false, Y, 0, M, N, K, tfmetal::M4_EPI_FLOAT, 1.0f, false, true)) return;
        mb.gemm_nt(X, 0, mb.weights.buf, w, Y, 0, M, N, K, true);
    }

    // Slot s in FP16, n values: as its step wrote them, or rounded now, once for all who read them.
    id<MTLBuffer> half_of(int s, int n) {
        if (!is_half[s]) {
            auto e = mb.cenc();
            [e setBuffer:slots[s] offset:0 atIndex:0];
            [e setBuffer:halves[s] offset:0 atIndex:1];
            [e setBytes:&n length:4 atIndex:2];
            mb.disp_threads_1d(p_f32_to_f16, n);
            is_half[s] = 1;
        }
        return halves[s];
    }

    void ensure_slot(int i, size_t bytes, bool shared) {
        if ((int)slots.size() <= i) { slots.resize(i + 1, nil); slot_caps.resize(i + 1, 0); }
        if (shared && slots[i] && slots[i].storageMode != MTLStorageModeShared) slot_caps[i] = 0; // the CPU reads or writes this one
        if (shared) mb.ensure_buf(slots[i], slot_caps[i], bytes);
        else ensure_private_buf(slots[i], slot_caps[i], bytes);
    }

    int forward_impl(const void* x_ptr, bool x_is_nchw, bool x_is_f16,
                     int B, int H_in, int W_in,
                     void* out_ptr, bool out_is_nchw, bool out_is_f16,
                     int* oh, int* ow, int* oc, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<SlotShape> sh((size_t)std::max(num_slots, 1));
            sh[0] = { H_in, W_in, in_c };
            size_t need_col = 4096, need_tmp = 4096, need_sums = 4096, need_gates = 4096;
            std::vector<size_t> sn((size_t)num_slots, 0), sn16((size_t)num_slots, 0);
            sn[0] = (size_t)B * H_in * W_in * in_c * 4;
            for (auto& op : ops) {
                SlotShape s0 = sh[op.in0], so = s0;
                if (op.type == OP_CONV2D || op.type == OP_DWCONV2D) {
                    so = slide(op, s0, (op.type == OP_DWCONV2D) ? s0.C : op.c_out);
                    if (op.type == OP_CONV2D) {
                        const size_t m = (size_t)B * so.H * so.W, k = (size_t)op.kh * op.kw * s0.C;
                        if (!is_plain(op) && !fused_3x3(op, s0.C) && !direct_conv(op, s0, B, so.H, so.W).pso) { // the last way of encode_conv
                            need_col = std::max(need_col, m * k * 2);
                            need_tmp = std::max(need_tmp, m * op.c_out_pad * 4);
                        }
                        if (has_cnn_m4() && cnn_m4_uses_splitk((int)m, op.c_out, (int)k)) need_tmp = std::max(need_tmp, 4 * m * (size_t)op.c_out * 4);
                    }
                } else if (op.type == OP_POOL2D) {
                    so = slide(op, s0, s0.C);
                } else if (op.type == OP_GAP) { so.H = 1; so.W = 1; }
                else if (op.type == OP_SE_BLOCK) {
                    need_sums = std::max(need_sums, (size_t)B * s0.H * s0.C * 4);
                    need_gates = std::max(need_gates, (size_t)B * s0.C * 2);
                }
                else if (op.type == OP_UPSAMPLE2D) { so.H = s0.H * op.sh; so.W = s0.W * op.sw; }
                else if (op.type == OP_CONCAT2) { so.C = s0.C + sh[op.in1].C; }
                else if (op.type == OP_LINEAR) {
                    so.H = 1; so.W = 1; so.C = op.c_out;
                    need_tmp = std::max(need_tmp, (size_t)B * op.c_out_pad * 4);
                } else if (op.type == OP_SLICE_C) { so.C = op.c_out; }
                if (reads_half(op)) sn16[op.in0] = std::max(sn16[op.in0], (size_t)B * s0.H * s0.W * s0.C * 2);
                if (op.pairs) sn16[op.out] = std::max(sn16[op.out], (size_t)B * so.H * so.W * so.C * 3);
                sh[op.out] = so;
                sn[op.out] = std::max(sn[op.out], (size_t)B * so.H * so.W * so.C * 4);
            }
            SlotShape final_sh = sh[out_slot];
            for (int i = 0; i < num_slots; ++i) {
                if (sn[i] > 0) {
                    bool need_shared = (!x_is_nchw && i == 0) || (!out_is_nchw && !out_is_f16 && i == out_slot);
                    ensure_slot(i, sn[i], need_shared);
                }
                if (sn16[i] > 0) {
                    if ((int)halves.size() <= i) { halves.resize(i + 1, nil); half_caps.resize(i + 1, 0); }
                    ensure_private_buf(halves[i], half_caps[i], sn16[i]);
                }
            }
            is_half.assign((size_t)num_slots, 0);
            ensure_private_buf(b_col, cap_col, need_col);
            ensure_private_buf(b_tmp, cap_tmp, need_tmp);
            ensure_private_buf(b_sums, cap_sums, need_sums);
            ensure_private_buf(b_gates, cap_gates, need_gates);

            size_t in_bytes = (size_t)B * H_in * W_in * in_c * (x_is_f16 ? 2 : 4);
            size_t out_elems = (size_t)B * final_sh.H * final_sh.W * final_sh.C;
            size_t out_bytes = out_elems * (out_is_f16 ? 2 : 4);
            if (x_is_nchw) mb.ensure_buf(b_io_in, cap_io_in, in_bytes);
            if (out_is_nchw || out_is_f16) mb.ensure_buf(b_io_out, cap_io_out, out_bytes);
            if (!mb.has_room(g_last_error)) return failed();
            if (x_is_nchw) {
                std::memcpy(b_io_in.contents, x_ptr, in_bytes);
            } else {
                std::memcpy(slots[0].contents, x_ptr, in_bytes);
            }

            mb.begin_pass();
            if (x_is_nchw) {
                CnnLayoutParams lp { B, in_c, H_in, W_in, x_is_f16 ? 1 : 0 };
                auto e = mb.cenc();
                [e setBuffer:b_io_in offset:0 atIndex:0];
                [e setBuffer:slots[0] offset:0 atIndex:1];
                [e setBytes:&lp length:sizeof(lp) atIndex:2];
                int n_thr = (in_c == 3) ? (B * H_in * W_in) : (B * in_c * H_in * W_in);
                mb.disp_threads_1d(p_nchw_to_nhwc, n_thr);
            }
            sh[0] = { H_in, W_in, in_c };
            id<MTLBuffer> W = mb.weights.buf;
            id<MTLBuffer> D = mb.dummy;

            for (size_t i = 0; i < ops.size(); ++i) {
                CnnOp& op = ops[i];
                SlotShape s0 = sh[op.in0];
                id<MTLBuffer> src0 = slots[op.in0];
                id<MTLBuffer> dst = slots[op.out];
                const int f32 = op.write_f32 ? 1 : 0, f16 = op.write_f16 ? 1 : 0;
                id<MTLBuffer> dst16 = f16 ? halves[op.out] : D;
                if (op.type == OP_CONV2D) {
                    const SlotShape so = slide(op, s0, op.c_out);
                    encode_conv(op, s0, B, so.H, so.W);
                    sh[op.out] = so;
                } else if (op.type == OP_DWCONV2D) {
                    const auto [Ho, Wo, C] = slide(op, s0, s0.C);
                    int M = B * Ho * Wo;
                    CnnDwConvParams dp { B, s0.H, s0.W, s0.C, Ho, Wo, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw, op.has_b0 ? 1 : 0, op.act, f32, f16 };
                    if (is_dwconv3x3(op)) src0 = half_of(op.in0, B * s0.H * s0.W * s0.C);
                    auto e = mb.cenc();
                    [e setBuffer:src0 offset:0 atIndex:0];
                    [e setBuffer:op.has_b0 ? W : D offset:op.has_b0 ? op.b0 : 0 atIndex:2];
                    [e setBuffer:dst offset:0 atIndex:3];
                    [e setBuffer:dst16 offset:0 atIndex:4];
                    [e setBytes:&dp length:sizeof(dp) atIndex:5];
                    if (is_dwconv3x3(op)) {
                        const int with_sums = leaves_sums(i) ? 1 : 0;
                        [e setBuffer:mb.dw_taps(op.w0, s0.C, 9) offset:0 atIndex:1];
                        [e setBuffer:b_zeros offset:0 atIndex:6];
                        [e setBuffer:b_sums offset:0 atIndex:7];
                        [e setBytes:&with_sums length:4 atIndex:8];
                        mb.disp_groups(p_dwconv3x3, (s0.C + 127) / 128, B * Ho, 1, 32);
                    } else if (op.kh == 7 && op.kw == 7 && op.sh == 1 && op.sw == 1 && op.ph == 3 && op.pw == 3 &&
                        (s0.C & 3) == 0 && p_dwconv7x7) {
                        int w4 = (Wo + 3) >> 2;
                        mb.disp_dwconv(p_dwconv7x7, op.w0, s0.C, 49, B * Ho * w4);
                    } else {
                        mb.disp_dwconv(p_dwconv, op.w0, s0.C, op.kh * op.kw, M);
                    }
                    sh[op.out] = { Ho, Wo, s0.C };
                } else if (op.type == OP_POOL2D) {
                    const auto [Ho, Wo, C] = slide(op, s0, s0.C);
                    CnnPoolParams pp { B, s0.H, s0.W, s0.C, Ho, Wo, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw, op.mode };
                    if (op.on_halves) src0 = half_of(op.in0, B * s0.H * s0.W * s0.C);
                    auto e = mb.cenc();
                    [e setBuffer:src0 offset:0 atIndex:0];
                    [e setBuffer:op.on_halves ? dst16 : dst offset:0 atIndex:1];
                    [e setBytes:&pp length:sizeof(pp) atIndex:2];
                    if (op.on_halves) mb.disp_threads_2d(p_pool_halves, s0.C / 4, B * Ho * Wo);
                    else mb.disp_threads_2d(p_pool, s0.C, B * Ho * Wo);
                    sh[op.out] = { Ho, Wo, s0.C };
                } else if (op.type == OP_GAP) {
                    CnnGapParams gp { B, s0.H * s0.W, s0.C, f32, f16 };
                    auto e = mb.cenc();
                    [e setBuffer:src0 offset:0 atIndex:0];
                    [e setBuffer:dst offset:0 atIndex:1];
                    [e setBuffer:dst16 offset:0 atIndex:2];
                    [e setBytes:&gp length:sizeof(gp) atIndex:3];
                    mb.disp_threads_2d(p_gap, s0.C, B, 64, 1);
                    sh[op.out] = { 1, 1, s0.C };
                } else if (op.type == OP_SE_BLOCK) {
                    const int M = B * s0.H * s0.W;
                    encode_squeeze(op, s0, B, i > 0 && leaves_sums(i - 1));
                    if (const Plain next = gated_next(i, s0, B); next.pso) {
                        const CnnOp& product = ops[++i];
                        encode_plain(next, halves[op.in0], product, M, s0.C, s0.H * s0.W);
                        sh[product.out] = { s0.H, s0.W, product.c_out };
                        is_half[product.out] = product.write_f16 ? 1 : 0;
                        continue;
                    }
                    const CnnGateParams gp { s0.H * s0.W, s0.C / 4, f32, f16 };
                    auto e = mb.cenc();
                    [e setBuffer:halves[op.in0] offset:0 atIndex:0];
                    [e setBuffer:b_gates offset:0 atIndex:1];
                    [e setBuffer:dst offset:0 atIndex:2];
                    [e setBuffer:dst16 offset:0 atIndex:3];
                    [e setBytes:&gp length:sizeof(gp) atIndex:4];
                    mb.disp_threads_2d(p_gate, s0.C / 4, M);
                    sh[op.out] = s0;
                } else if (op.type == OP_LAYERNORM) {
                    int M = B * s0.H * s0.W;
                    CnnLnParams lp { M, s0.C, f32, f16, op.eps };
                    auto e = mb.cenc();
                    [e setBuffer:src0 offset:0 atIndex:0];
                    [e setBuffer:W offset:op.w0 atIndex:1];
                    [e setBuffer:W offset:op.b0 atIndex:2];
                    [e setBuffer:dst offset:0 atIndex:3];
                    [e setBuffer:dst16 offset:0 atIndex:4];
                    [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, M, 1, 1, ln_tpg(s0.C));
                    sh[op.out] = s0;
                } else if (op.type == OP_GROUPNORM) {
                    CnnGnParams gp { B, s0.H * s0.W, s0.C, op.groups, op.act, f32, f16, op.eps };
                    auto e = mb.cenc();
                    [e setBuffer:src0 offset:0 atIndex:0];
                    [e setBuffer:W offset:op.w0 atIndex:1];
                    [e setBuffer:W offset:op.b0 atIndex:2];
                    [e setBuffer:dst offset:0 atIndex:3];
                    [e setBuffer:dst16 offset:0 atIndex:4];
                    [e setBytes:&gp length:sizeof(gp) atIndex:5];
                    mb.disp_groupnorm(B, s0.C, op.groups);
                    sh[op.out] = s0;
                } else if (op.type == OP_UPSAMPLE2D) {
                    int Ho = s0.H * op.sh, Wo = s0.W * op.sw;
                    CnnUpParams up { B, s0.H, s0.W, s0.C, Ho, Wo, op.mode };
                    auto e = mb.cenc();
                    [e setBuffer:src0 offset:0 atIndex:0];
                    [e setBuffer:dst offset:0 atIndex:1];
                    [e setBytes:&up length:sizeof(up) atIndex:2];
                    mb.disp_threads_2d(p_up, s0.C, B * Ho * Wo);
                    sh[op.out] = { Ho, Wo, s0.C };
                } else if (op.type == OP_CONCAT2) {
                    SlotShape s1 = sh[op.in1];
                    CnnConcatParams cp { B * s0.H * s0.W, s0.C, s1.C };
                    auto e = mb.cenc();
                    [e setBuffer:src0 offset:0 atIndex:0];
                    [e setBuffer:slots[op.in1] offset:0 atIndex:1];
                    [e setBuffer:dst offset:0 atIndex:2];
                    [e setBytes:&cp length:sizeof(cp) atIndex:3];
                    mb.disp_threads_2d(p_concat2, s0.C + s1.C, cp.M);
                    sh[op.out] = { s0.H, s0.W, s0.C + s1.C };
                } else if (op.type == OP_LINEAR) {
                    id<MTLBuffer> rows = half_of(op.in0, B * s0.C);
                    if (!(m4.ready && op.c_out == op.c_out_pad && op.act == 0 &&
                          m4.encode(mb.cenc(), rows, 0, W, op.w0, op.has_b0 ? W : D, op.has_b0 ? op.b0 : 0, op.has_b0,
                                    dst, 0, B, op.c_out, s0.C, tfmetal::M4_EPI_FLOAT, 1.0f, false, true))) {
                        encode_rows(rows, op.w0, b_tmp, B, op.c_out_pad, s0.C);
                        const CnnSliceBiasParams sp { B, op.c_out, op.c_out_pad, op.has_b0 ? 1 : 0, op.act };
                        auto e = mb.cenc();
                        [e setBuffer:b_tmp offset:0 atIndex:0];
                        [e setBuffer:op.has_b0 ? W : D offset:op.has_b0 ? op.b0 : 0 atIndex:1];
                        [e setBuffer:dst offset:0 atIndex:2];
                        [e setBytes:&sp length:sizeof(sp) atIndex:3];
                        mb.disp_threads_2d(p_slice_bias, op.c_out, B, 64, 1);
                    }
                    sh[op.out] = { 1, 1, op.c_out };
                } else if (op.type == OP_ADD2) {
                    CnnAdd2Params ap { B * s0.H * s0.W * s0.C, op.act };
                    auto e = mb.cenc();
                    [e setBuffer:src0 offset:0 atIndex:0];
                    [e setBuffer:slots[op.in1] offset:0 atIndex:1];
                    [e setBuffer:dst offset:0 atIndex:2];
                    [e setBytes:&ap length:sizeof(ap) atIndex:3];
                    mb.disp_threads_1d(p_add2, ap.n);
                    sh[op.out] = s0;
                } else if (op.type == OP_SLICE_C) {
                    CnnSliceCParams sp { B * s0.H * s0.W, s0.C, op.c_start, op.c_out };
                    auto e = mb.cenc();
                    [e setBuffer:src0 offset:0 atIndex:0];
                    [e setBuffer:dst offset:0 atIndex:1];
                    [e setBytes:&sp length:sizeof(sp) atIndex:2];
                    mb.disp_threads_2d(p_slice_c, op.c_out, sp.M);
                    sh[op.out] = { s0.H, s0.W, op.c_out };
                }
                is_half[op.out] = op.write_f16 ? 1 : 0;
            }

            if (needs_f32) { // nothing has run
                needs_f32 = false;
                mb.drop_pass();
                choose_forms(false);
                return forward_impl(x_ptr, x_is_nchw, x_is_f16, B, H_in, W_in, out_ptr, out_is_nchw, out_is_f16, oh, ow, oc, out_ms);
            }

            SlotShape out_sh = sh[out_slot];
            if (out_is_nchw) {
                CnnLayoutParams lp { B, out_sh.C, out_sh.H, out_sh.W, out_is_f16 ? 1 : 0 };
                auto e = mb.cenc();
                [e setBuffer:slots[out_slot] offset:0 atIndex:0];
                [e setBuffer:b_io_out offset:0 atIndex:1];
                [e setBytes:&lp length:sizeof(lp) atIndex:2];
                mb.disp_threads_1d(p_nhwc_to_nchw, B * out_sh.C * out_sh.H * out_sh.W);
            } else if (out_is_f16) {
                int tot = B * out_sh.H * out_sh.W * out_sh.C;
                auto e = mb.cenc();
                [e setBuffer:slots[out_slot] offset:0 atIndex:0];
                [e setBuffer:b_io_out offset:0 atIndex:1];
                [e setBytes:&tot length:4 atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, tot);
            }

            if (!mb.finish_pass(g_last_error)) return failed();
            const void* src_out = (out_is_nchw || out_is_f16) ? b_io_out.contents : slots[out_slot].contents;
            std::memcpy(out_ptr, src_out, (size_t)B * out_sh.H * out_sh.W * out_sh.C * (out_is_f16 ? 2 : 4));
            if (oh) *oh = out_sh.H;
            if (ow) *ow = out_sh.W;
            if (oc) *oc = out_sh.C;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int forward(const float* x_nhwc, int B, int H_in, int W_in, float* out_ptr, int* oh, int* ow, int* oc, double* out_ms) {
        return forward_impl(x_nhwc, false, false, B, H_in, W_in, out_ptr, false, false, oh, ow, oc, out_ms);
    }
};

} // namespace

extern "C" {
const char* tf_cnn_last_error() { return g_last_error.c_str(); }
void tf_cnn_destroy(void* h) { if (h) delete static_cast<CnnMetalEngine*>(h); }

void* tf_cnn_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new CnnMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_cnn.metal", "cnn", "tf_cnn_metal.metallib",
                          {"tf_metal_cnn_core.metal", "tf_metal_blocks.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->in_c           = tfp90::j_int(c, "in_c", 3);
        eng->num_slots      = tfp90::j_int(c, "num_slots", 4);
        eng->out_slot       = tfp90::j_int(c, "out_slot", 0);
        eng->out_dim        = tfp90::j_int(c, "out_dim", 1000);
        eng->out_is_spatial = tfp90::j_int(c, "out_is_spatial", 0);
        NSArray* ops_arr = c[@"ops"];
        if (![ops_arr isKindOfClass:[NSArray class]]) { g_last_error = "Missing ops"; delete eng; return nullptr; }
        auto get_k = [&](NSDictionary* d, const char* k, bool& present) -> NSUInteger {
            id v = d[[NSString stringWithUTF8String:k]];
            if (![v isKindOfClass:[NSString class]] || [(NSString*)v length] == 0) { present = false; return 0; }
            present = true;
            return eng->mb.off(std::string([(NSString*)v UTF8String]));
        };
        for (NSDictionary* d in ops_arr) {
            CnnOp op;
            op.type = tfp90::j_int(d, "type", 0);
            op.in0 = tfp90::j_int(d, "in0", 0); op.in1 = tfp90::j_int(d, "in1", -1); op.out = tfp90::j_int(d, "out", 0);
            op.c_in = tfp90::j_int(d, "c_in", 0); op.c_out = tfp90::j_int(d, "c_out", 0);
            op.c_out_pad = tfp90::j_int(d, "c_out_pad", op.c_out); op.c_mid = tfp90::j_int(d, "c_mid", 0);
            op.kh = tfp90::j_int(d, "kh", 1); op.kw = tfp90::j_int(d, "kw", 1);
            op.sh = tfp90::j_int(d, "sh", 1); op.sw = tfp90::j_int(d, "sw", 1);
            op.ph = tfp90::j_int(d, "ph", 0); op.pw = tfp90::j_int(d, "pw", 0);
            op.dh = tfp90::j_int(d, "dh", 1); op.dw = tfp90::j_int(d, "dw", 1);
            op.same_pad = tfp90::j_int(d, "same_pad", 0);
            op.act = tfp90::j_int(d, "act", 0); op.act2 = tfp90::j_int(d, "act2", 7);
            op.mode = tfp90::j_int(d, "mode", 0); op.groups = tfp90::j_int(d, "groups", 1);
            op.c_start = tfp90::j_int(d, "c_start", 0); op.eps = tfp90::j_float(d, "eps", 1e-5f);
            bool dummy_p = false;
            op.w0 = get_k(d, "w0", dummy_p); op.b0 = get_k(d, "b0", op.has_b0);
            op.w1 = get_k(d, "w1", dummy_p); op.b1 = get_k(d, "b1", op.has_b1);
            op.gamma = get_k(d, "gamma", op.has_gamma);
            op.bn_scale = get_k(d, "bn_scale", op.has_bn_scale);
            eng->ops.push_back(op);
        }
        if (!eng->mb.missing_key.empty()) { g_last_error = "Missing tensor: " + eng->mb.missing_key; delete eng; return nullptr; }

        eng->mb.init_im2col();
        eng->p_dwconv             = eng->mb.pso_by4("cnn_dwconv2d_f32");
        eng->p_dwconv7x7          = eng->mb.pso("cnn_dwconv7x7_s1_f32_by4");
        if (eng->p_dwconv7x7) eng->mb.by4[(__bridge void*)eng->p_dwconv7x7] = eng->p_dwconv7x7;
        eng->p_bias_act_res       = eng->mb.pso_by4("cnn_bias_act_res_f32");
        eng->p_scale_bias_act_res = eng->mb.pso_by4("cnn_scale_bias_act_res_f32");
        eng->p_f32_to_f16         = eng->mb.pso_by4("cnn_f32_to_f16");
        eng->p_nchw_to_nhwc       = eng->mb.pso("cnn_nchw_to_nhwc_f32");
        eng->p_nhwc_to_nchw       = eng->mb.pso("cnn_nhwc_f32_to_nchw");
        eng->p_gemm_64            = eng->mb.pso("cnn_gemm_64x64_f16");
        eng->p_gemm_32            = eng->mb.pso("cnn_gemm_32x64_f16");
        eng->p_conv3x3_64         = eng->mb.pso("cnn_conv3x3_64x64_f16");
        eng->p_conv3x3_32         = eng->mb.pso("cnn_conv3x3_32x64_f16");
        eng->p_im2col4_f16        = eng->mb.pso("cnn_im2col4_f16_to_f16");
        eng->p_im2col16_f16       = eng->mb.pso("cnn_im2col16_f16_to_f16");
        eng->b_zeros = eng->mb.alloc(CnnMetalEngine::kZeros * 2);
        if (!eng->turn_squeezes()) { g_last_error = "Unsupported size of a squeeze-and-excitation"; eng->mb.has_room(g_last_error); delete eng; return nullptr; }
        if (!eng->mb.has_room(g_last_error)) { delete eng; return nullptr; }
        if (eng->mb.ctx.has_metal4 && !(std::getenv("TF_METAL_DISABLE_M4") && std::getenv("TF_METAL_DISABLE_M4")[0] == '1')) {
            eng->p_m4_sk4 = eng->mb.pso("cnn_m4_gemm_splitk4_16x16_1");
            eng->cnn_m4_enabled = (eng->p_m4_sk4 != nil);
            if (eng->cnn_m4_enabled) eng->fill_lines();
        }
        eng->m4.init(eng->mb.ctx);
        eng->p_ln                 = eng->mb.pso("cnn_layernorm_centered_f32");
        eng->mb.init_groupnorm();
        eng->p_gap          = eng->mb.pso_by4("cnn_global_avg_pool_f32");
        eng->p_dwconv3x3    = eng->mb.pso("cnn_dwconv3x3_lines");
        eng->p_line_sums    = eng->mb.pso("cnn_line_sums");
        eng->p_squeeze      = eng->mb.pso("cnn_squeeze");
        eng->p_gate         = eng->mb.pso("cnn_gate");
        eng->p_pool         = eng->mb.pso_by4("cnn_pool2d_f32");
        eng->p_pool_halves  = eng->mb.pso("cnn_max_pool_halves");
        eng->p_up           = eng->mb.pso_by4("cnn_upsample2d_f32");
        eng->p_concat2      = eng->mb.pso("cnn_concat2_f32");
        eng->p_add2         = eng->mb.pso_by4("cnn_add2_f32");
        eng->p_slice_c      = eng->mb.pso("cnn_slice_c_f32");
        eng->p_slice_bias   = eng->mb.pso("cnn_slice_bias_act_f32");
        eng->optimize_graph();
        return (void*)eng;
    }
}

int tf_cnn_forward_f32(void* h, const float* x, int B, int H, int W, float* out, int* oh, int* ow, int* oc, double* ms) {
    if (!h || !x || !out) return -1;
    return static_cast<CnnMetalEngine*>(h)->forward(x, B, H, W, out, oh, ow, oc, ms);
}

int tf_cnn_forward_nchw(void* h, const void* x_nchw, int is_f16, int B, int H, int W,
                        void* out_nchw, int out_is_f16, int* oh, int* ow, int* oc, double* ms) {
    if (!h || !x_nchw || !out_nchw) return -1;
    auto* eng = static_cast<CnnMetalEngine*>(h);
    return eng->forward_impl(x_nchw, true, is_f16 != 0, B, H, W,
                             out_nchw, eng->out_is_spatial != 0, out_is_f16 != 0, oh, ow, oc, ms);
}
}
