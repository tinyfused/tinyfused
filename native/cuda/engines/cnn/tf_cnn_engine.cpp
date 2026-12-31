// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA General CNN Graph Engine (tf_cnn_engine.cpp)
// Covers Package 7: ResNet, EfficientNetV2, MobileNetV3, ConvNeXt, YOLO (C2f/SPPF), PP-OCR (LCNet).
// Executes an entire BN-folded NHWC CNN graph in a single C++ loop with cuBLASLt Tensor Cores!

#include "tf_cuda_core.h"
#include "../vit/tf_even_plan.h"
#include "tf_mbconv_plan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct CnnIm2ColParams {
    int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw;
};
struct CnnDwConvParams {
    int B, H_in, W_in, C, H_out, W_out, Kh, Kw, sh, sw, ph, pw, has_bias, act;
};

constexpr int OP_CONV2D      = 0;
constexpr int OP_DWCONV2D    = 1;
constexpr int OP_POOL2D      = 2;
constexpr int OP_GAP         = 3;
constexpr int OP_SE_BLOCK    = 4;
constexpr int OP_LAYERNORM   = 5;
constexpr int OP_GROUPNORM   = 6;
constexpr int OP_UPSAMPLE2D  = 7;
constexpr int OP_CONCAT2     = 8;
constexpr int OP_LINEAR      = 9;
constexpr int OP_ADD2        = 10;
constexpr int OP_SLICE_C     = 11;
constexpr int OP_DWCONV7X7_LN = 12;
constexpr int OP_GAP_LN      = 13;

struct CnnOp {
    int type = 0;
    int in0 = 0, in1 = -1, out = 0;
    int c_in = 0, c_out = 0, c_out_pad = 0, c_mid = 0;
    int kh = 1, kw = 1, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1, same_pad = 0;
    int act = 0, act2 = 7, mode = 0, groups = 1, c_start = 0, post_res_act = 0;
    int in_f16 = 0, in1_f16 = 0, out_f16 = 0, fuse_maxpool3x3_s2 = 0;
    int bottleneck = 0;  // this 3x3 convolution and the 1x1 convolution behind it end a ResNet bottleneck
    float eps = 1e-5f;
    uint64_t w0 = 0, b0 = 0, w1 = 0, b1 = 0, gamma = 0, bn_scale = 0;
    void* d_b0_f16 = nullptr;
};

struct CnnConfig {
    int in_c = 3;
    int num_slots = 4;
    int out_slot = 0;
    int out_dim = 1000;
    int out_is_spatial = 0; // 0: [B, out_dim], 1: [B, H, W, C]
    std::vector<CnnOp> ops;
};

static thread_local std::string g_last_error;

static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

static bool parse_cnn_json(
    const std::string& path, CnnConfig& cfg,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* c = root.get("config");
    const auto* t = root.get("tensors");
    if (!c || !t) { err = "Missing config/tensors"; return false; }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);

    cfg.in_c           = c->get_int("in_c", 3);
    cfg.num_slots      = c->get_int("num_slots", 4);
    cfg.out_slot       = c->get_int("out_slot", 0);
    cfg.out_dim        = c->get_int("out_dim", 1000);
    cfg.out_is_spatial = c->get_int("out_is_spatial", 0);

    const auto* ops_j = c->get("ops");
    if (!ops_j || ops_j->type != tfcuda::JsonVal::J_ARR) { err = "Missing config.ops array"; return false; }
    std::string missing;
    auto get_off = [&](const tfcuda::JsonVal* opj, const char* k) -> uint64_t {
        std::string s = opj->get_str(k, "");
        if (s.empty()) return 0;
        return tfcuda::tfw_require(offsets, s, missing);
    };
    cfg.ops.reserve(ops_j->aval.size());
    for (const auto& item : ops_j->aval) {
        CnnOp op;
        op.type      = item.get_int("type", 0);
        op.in0       = item.get_int("in0", 0);
        op.in1       = item.get_int("in1", -1);
        op.out       = item.get_int("out", 0);
        op.c_in      = item.get_int("c_in", 0);
        op.c_out     = item.get_int("c_out", 0);
        op.c_out_pad = item.get_int("c_out_pad", op.c_out);
        op.c_mid     = item.get_int("c_mid", 0);
        op.kh        = item.get_int("kh", 1);
        op.kw        = item.get_int("kw", 1);
        op.sh        = item.get_int("sh", 1);
        op.sw        = item.get_int("sw", 1);
        op.ph        = item.get_int("ph", 0);
        op.pw        = item.get_int("pw", 0);
        op.dh        = item.get_int("dh", 1);
        op.dw        = item.get_int("dw", 1);
        op.same_pad  = item.get_int("same_pad", 0);
        op.act       = item.get_int("act", 0);
        op.act2      = item.get_int("act2", 7);
        op.mode      = item.get_int("mode", 0);
        op.groups    = item.get_int("groups", 1);
        op.c_start   = item.get_int("c_start", 0);
        op.eps       = item.get_float("eps", 1e-5f);
        op.w0        = get_off(&item, "w0");
        op.b0        = get_off(&item, "b0");
        op.w1        = get_off(&item, "w1");
        op.b1        = get_off(&item, "b1");
        op.gamma     = get_off(&item, "gamma");
        op.bn_scale  = get_off(&item, "bn_scale");
        cfg.ops.push_back(op);
    }
    if (!missing.empty()) { err = "Missing tensor: " + missing; return false; }
    return true;
}

struct SlotShape { int H = 0, W = 0, C = 0; };

static inline void resolve_conv_hw_pad(
    const CnnOp& op, int H_in, int W_in, int& Ho, int& Wo, int& ph, int& pw)
{
    const int eh = (op.kh - 1) * op.dh + 1;
    const int ew = (op.kw - 1) * op.dw + 1;
    if (op.same_pad) {
        Ho = (H_in + op.sh - 1) / op.sh;
        Wo = (W_in + op.sw - 1) / op.sw;
        ph = std::max((Ho - 1) * op.sh + eh - H_in, 0) / 2;
        pw = std::max((Wo - 1) * op.sw + ew - W_in, 0) / 2;
    } else {
        Ho = (H_in + 2 * op.ph - eh) / op.sh + 1;
        Wo = (W_in + 2 * op.pw - ew) / op.sw + 1;
        ph = op.ph;
        pw = op.pw;
    }
}

struct CnnCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    CnnConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    CUfunction fn_im2col = nullptr, fn_im2col_v4 = nullptr, fn_im2col_f16_v4 = nullptr, fn_im2col_f16_v8 = nullptr, fn_im2col_nchw = nullptr, fn_im2col_nchw_stem7 = nullptr;
    CUfunction fn_conv1x1_bn_mma = nullptr, fn_conv1x1_bn_mma_128x64 = nullptr;
    CUfunction fn_conv3x3_bn_mma = nullptr, fn_conv3x3_bn_mma_64 = nullptr;
    CUfunction fn_dwconv = nullptr, fn_dwconv_v4 = nullptr, fn_dwconv_7x7_v4 = nullptr, fn_dwconv7x7_ln_f16 = nullptr;
    CUfunction fn_bias_act_res = nullptr, fn_bias_act_res_v4 = nullptr, fn_bias_act_res_flat4 = nullptr;
    CUfunction fn_bias_res_act_v4 = nullptr, fn_bias_res_act_flat4 = nullptr;
    CUfunction fn_scale_bias_act_res = nullptr, fn_scale_bias_act_res_flat4 = nullptr, fn_scale_bias_act_res_vec8_f16 = nullptr;
    CUfunction fn_bn_relu_maxpool3x3_s2_f16 = nullptr, fn_gap_f16_to_f32 = nullptr;
    CUfunction fn_gelu_inplace_vec8 = nullptr;
    CUfunction fn_f32_to_f16 = nullptr, fn_f32_to_f16_flat = nullptr, fn_gemv_f16 = nullptr, fn_gemv_f32 = nullptr;
    CUfunction fn_nchw_to_nhwc = nullptr, fn_nhwc_to_nchw_out = nullptr;
    CUfunction fn_wino_w = nullptr, fn_wino_in = nullptr, fn_wino_out = nullptr, fn_wino_out_f32 = nullptr;
    CUfunction fn_ln = nullptr, fn_ln_narrow = nullptr, fn_gn = nullptr;
    bool stem_direct_nchw = false;
    bool has_heavy_im2col = false;
    void* d_stem_w_k152 = nullptr;
    CUfunction fn_gap = nullptr, fn_gap_ln_f16 = nullptr, fn_se_scale = nullptr, fn_pool = nullptr;
    CUfunction fn_upsample = nullptr, fn_upsample_v4 = nullptr, fn_concat2 = nullptr, fn_add2 = nullptr;
    CUfunction fn_slice_c = nullptr, fn_slice_bias = nullptr;

    int cap_B = 0, cap_H = 0, cap_W = 0;
    std::vector<void*> d_slots;
    std::vector<size_t> d_slot_bytes;
    tfeven::Kernels even;
    bool use_tiles = false;
    void *d_col = nullptr, *d_tmp_f32 = nullptr, *d_se_a = nullptr, *d_se_b = nullptr;
    size_t cap_col = 0, cap_tmp = 0, cap_se = 0;
    std::unordered_set<uint64_t> warmed_graphs;
    std::unordered_map<uint64_t, SlotShape> out_shape_cache;
    std::unordered_map<uint64_t, void*> wino_weights;
    std::unordered_map<uint64_t, void*> dw7_weights; // 7x7 depthwise weights as [49, C] instead of [C, 49]
    // Pinned host staging buffers to avoid slow pageable PCIe bounce-buffer locks
    float* h_pin_in = nullptr;
    float* h_pin_out = nullptr;
    size_t cap_pin_in = 0, cap_pin_out = 0;
    cudaEvent_t ev_sync = nullptr;

    static constexpr uint64_t kOnes = ~0ull;  // the "offset" of a scale of ones, for a convolution with the BatchNorm in its weights
    void* d_ones = nullptr;
    const void* wptr(uint64_t o) const { return o == kOnes ? d_ones : weights.at(o); }

    void gemm(const void* A, const void* B, void* C, int M, int N, int K, bool out_f32, float beta = 0.0f) {
        if (M <= 4 && ((out_f32 && fn_gemv_f32) || (!out_f32 && fn_gemv_f16)) && (beta == 0.0f || beta == 1.0f)) {
            const void* bias = nullptr;
            int has_beta = (beta == 1.0f) ? 1 : 0;
            int act = 0;
            void* args[] = { &A, &B, &bias, &C, &M, &N, &K, &has_beta, &act };
            launch(out_f32 ? fn_gemv_f32 : fn_gemv_f16, (uint32_t)((N + 3) / 4), 1, 1, 128, 1, 1, args);
            return;
        }
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                         out_f32 ? CUDA_R_32F : CUDA_R_16F, C, 1.0f, beta);
    }

    void pretransform_wino(uint64_t w_off, int Co, int Ci) {
        if (!w_off || !fn_wino_w || Ci < 64 || Co < 64 || (Ci & 3) != 0 || (Co & 3) != 0) return;
        if (wino_weights.count(w_off)) return;
        void* d_u = nullptr;
        if (cudaMalloc(&d_u, (size_t)16 * Co * Ci * 2) != cudaSuccess) return;
        const void* w_src = wptr(w_off);
        void* args[] = { &w_src, &d_u, &Co, &Ci };
        launch(fn_wino_w, (uint32_t)((Ci + 31) / 32), (uint32_t)((Co + 7) / 8), 1, 32, 8, 1, args);
        wino_weights[w_off] = d_u;
    }

    void transpose_dw7(uint64_t w_off, int C) {
        if (dw7_weights.count(w_off)) return;
        const size_t n = (size_t)C * 49;
        std::vector<float> in(n), out(n);
        if (cudaMemcpy(in.data(), wptr(w_off), n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return;
        for (size_t c = 0; c < (size_t)C; ++c)
            for (size_t k = 0; k < 49; ++k) out[k * C + c] = in[c * 49 + k];
        void* d = nullptr;
        if (cudaMalloc(&d, n * 4) != cudaSuccess) return;
        if (tfcuda::upload(ctx, d, out.data(), n * 4) != cudaSuccess) { free_dev(d); return; }
        dw7_weights[w_off] = d;
    }

    static inline uint32_t clamp_gy(int n) {
        return (uint32_t)std::min(std::max(n, 1), 65535);
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    bool alloc_failed = false;

    bool ensure_slot(int idx, size_t bytes) {
        if ((int)d_slots.size() <= idx) {
            d_slots.resize(idx + 1, nullptr);
            d_slot_bytes.resize(idx + 1, 0);
        }
        if (d_slot_bytes[idx] < bytes) {
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
            free_dev(d_slots[idx]);
            d_slot_bytes[idx] = 0;
            if (cudaMalloc(&d_slots[idx], bytes) != cudaSuccess) {
                d_slots[idx] = nullptr;
                alloc_failed = true;
                return false;
            }
            d_slot_bytes[idx] = bytes;
        }
        return true;
    }

    bool ensure_scratch(size_t col_bytes, size_t tmp_bytes, size_t se_bytes) {
        bool grew = false;
        if (cap_col < col_bytes) {
            free_dev(d_col); cap_col = 0;
            if (cudaMalloc(&d_col, col_bytes) != cudaSuccess) { d_col = nullptr; alloc_failed = true; return false; }
            cap_col = col_bytes; grew = true;
        }
        if (cap_tmp < tmp_bytes) {
            free_dev(d_tmp_f32); cap_tmp = 0;
            if (cudaMalloc(&d_tmp_f32, tmp_bytes) != cudaSuccess) { d_tmp_f32 = nullptr; alloc_failed = true; return false; }
            cap_tmp = tmp_bytes; grew = true;
        }
        if (cap_se < se_bytes) {
            free_dev(d_se_a); free_dev(d_se_b); cap_se = 0;
            if (cudaMalloc(&d_se_a, se_bytes) != cudaSuccess || cudaMalloc(&d_se_b, se_bytes) != cudaSuccess) {
                free_dev(d_se_a); free_dev(d_se_b); alloc_failed = true; return false;
            }
            cap_se = se_bytes; grew = true;
        }
        if (grew) {
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
        }
        return true;
    }

    void ensure_pinned(size_t in_bytes, size_t out_bytes) {
        if (cap_pin_in < in_bytes) {
            if (h_pin_in) { cudaFreeHost(h_pin_in); h_pin_in = nullptr; }
            if (cudaHostAlloc(&h_pin_in, in_bytes, cudaHostAllocDefault) == cudaSuccess) cap_pin_in = in_bytes;
            else cap_pin_in = 0;
        }
        if (cap_pin_out < out_bytes) {
            if (h_pin_out) { cudaFreeHost(h_pin_out); h_pin_out = nullptr; }
            if (cudaHostAlloc(&h_pin_out, out_bytes, cudaHostAllocDefault) == cudaSuccess) cap_pin_out = out_bytes;
            else cap_pin_out = 0;
        }
    }

    // With `widest` set, only reports the bytes of the largest activation.
    SlotShape plan_and_ensure(int B, int H_in, int W_in, size_t* widest = nullptr) {
        std::vector<SlotShape> shapes((size_t)std::max(cfg.num_slots, 1));
        shapes[0] = { H_in, W_in, cfg.in_c };
        size_t need_col = 4096, need_tmp = 4096, need_se = 4096, largest = 1;
        std::vector<size_t> slot_need((size_t)cfg.num_slots, 0);
        slot_need[0] = (size_t)B * H_in * W_in * cfg.in_c * 4;
        for (const auto& op : cfg.ops) {
            SlotShape s0 = shapes[op.in0];
            SlotShape so = s0;
            if (op.type == OP_CONV2D || op.type == OP_DWCONV2D) {
                int ph_eff = 0, pw_eff = 0;
                resolve_conv_hw_pad(op, s0.H, s0.W, so.H, so.W, ph_eff, pw_eff);
                if (so.H <= 0 || so.W <= 0) { alloc_failed = true; return {0, 0, 0}; }
                so.C = (op.type == OP_DWCONV2D) ? s0.C : op.c_out;
                if (op.type == OP_CONV2D) {
                    size_t m = (size_t)B * so.H * so.W;
                    size_t k = (size_t)op.kh * op.kw * s0.C;
                    if (d_stem_w_k152 && &op == cfg.ops.data() && k == 147) k = 152;
                    need_col = std::max(need_col, m * k * 2);
                    need_tmp = std::max(need_tmp, m * std::max(op.c_out, op.c_out_pad) * 4);
                    if (op.kh == 3 && op.kw == 3 && op.sh == 1 && op.sw == 1 && ph_eff == 1 && pw_eff == 1 && !op.same_pad && op.dh == 1 && op.dw == 1) {
                        size_t ptot = (size_t)B * ((s0.H + 1) / 2) * ((s0.W + 1) / 2);
                        need_col = std::max(need_col, (size_t)16 * ptot * s0.C * 2);
                        need_tmp = std::max(need_tmp, (size_t)16 * ptot * op.c_out * 4);
                    }
                    if (op.fuse_maxpool3x3_s2) {
                        so.H = (so.H + 2 - 3) / 2 + 1;
                        so.W = (so.W + 2 - 3) / 2 + 1;
                    }
                }
            } else if (op.type == OP_POOL2D) {
                so.H = (s0.H + 2 * op.ph - op.kh) / op.sh + 1;
                so.W = (s0.W + 2 * op.pw - op.kw) / op.sw + 1;
            } else if (op.type == OP_GAP || op.type == OP_GAP_LN) {
                so.H = 1; so.W = 1;
            } else if (op.type == OP_SE_BLOCK) {
                need_se = std::max(need_se, (size_t)B * std::max({s0.C, op.c_mid, op.c_out_pad}) * 4);
            } else if (op.type == OP_UPSAMPLE2D) {
                so.H = s0.H * op.sh; so.W = s0.W * op.sw;
            } else if (op.type == OP_CONCAT2) {
                so.C = s0.C + shapes[op.in1].C;
            } else if (op.type == OP_LINEAR) {
                so.H = 1; so.W = 1; so.C = op.c_out;
                need_col = std::max(need_col, (size_t)B * s0.C * 2);
                need_tmp = std::max(need_tmp, (size_t)B * op.c_out_pad * 4);
            } else if (op.type == OP_SLICE_C) {
                so.C = op.c_out;
            }
            shapes[op.out] = so;
            slot_need[op.out] = std::max(slot_need[op.out], (size_t)B * so.H * so.W * so.C * 4);
            largest = std::max(largest, (size_t)B * so.H * so.W * so.C * (op.out_f16 ? 2 : 4));
        }
        if (widest) {
            *widest = largest;
            return shapes[cfg.out_slot];
        }
        for (int i = 0; i < cfg.num_slots; ++i) {
            if (slot_need[i] > 0) ensure_slot(i, slot_need[i]);
        }
        ensure_scratch(need_col, need_tmp, need_se);
        return shapes[cfg.out_slot];
    }

    // Whether the op after this one is a 1x1 convolution that reads this op's FP32 result through an FP16 copy.
    bool next_casts_input(const CnnOp& op) const {
        const size_t next = (size_t)(&op - cfg.ops.data()) + 1;
        if (next >= cfg.ops.size() || op.c_out != op.c_out_pad) return false;
        const CnnOp& n = cfg.ops[next];
        return n.type == OP_CONV2D && n.in0 == op.out && !n.in_f16 &&
               n.kh == 1 && n.kw == 1 && n.sh == 1 && n.sw == 1 && n.ph == 0 && n.pw == 0;
    }

    // Whether a convolution kernel with 64 x 64 tiles beats the library product, which splits K to reach every core. With fewer tiles than
    // cores the idle ones cost that share of K. The library needs more launches, and `extra` is what they cost in the same unit: a
    // 3 x 3 kernel saves the launch that writes the image patches, but a 1 x 1 kernel saves nothing that pays for an idle core.
    // Measured on an A10G. TF_CNN_FILL_CORES=0 takes the fixed limits from before, to compare the two on another card.
    const bool fill_cores = !(getenv("TF_CNN_FILL_CORES") && getenv("TF_CNN_FILL_CORES")[0] == '0');
    bool own_tiles_pay(uint32_t tiles, int K, int64_t extra) const {
        const int64_t cores = std::max(ctx.sm_count, 1);
        return (cores - (int64_t)tiles) * K <= extra * cores;
    }

    // An EfficientNetV2 as fused kernels. `mb_logits` is FP32 [B, classes].
    tfmb::Net mb;
    CnnOp mb_linear;
    void* mb_logits = nullptr;
    size_t mb_logits_bytes = 0;

    // Fills `mb` when the packed operations are those of an EfficientNetV2 and nothing else.
    void find_mbconv() {
        const auto& ops = cfg.ops;
        if (ctx.sm_arch < 75 || cfg.in_c != 3 || cfg.out_is_spatial || ops.size() < 5) return;
        const auto layer = [&](const CnnOp& o) { return tfmb::Layer { wptr(o.w0), o.bn_scale ? wptr(o.bn_scale) : nullptr, wptr(o.b0) }; };
        // A square convolution with "same" padding, BatchNorm and SiLU (act 2) or nothing (act 0) behind it.
        const auto conv = [&](size_t i, int k, int act) {
            if (i >= ops.size()) return false;
            const CnnOp& o = ops[i];
            return o.type == OP_CONV2D && o.kh == k && o.kw == k && o.sh == o.sw && (o.sh == 1 || (o.sh == 2 && k == 3)) && o.dh == 1 && o.dw == 1 &&
                   o.act == act && !o.gamma && o.bn_scale && o.b0 && o.c_out == o.c_out_pad && (k == 1 ? !o.ph && !o.pw : o.same_pad || (o.sh == 1 && o.ph == 1 && o.pw == 1));
        };
        if (!conv(0, 3, 2) || ops[0].sh != 2 || ops[0].c_out != 24 || ops[0].in1 >= 0) return;
        std::vector<tfmb::Block> found;
        int slot = ops[0].out, channels = ops[0].c_out;
        size_t i = 1;
        while (i + 3 < ops.size()) {
            tfmb::Block b;
            b.ci = channels;
            size_t last = i;
            if (conv(i, 3, 2)) {
                b.fused = true;
                b.a = layer(ops[i]);
                b.cm = ops[i].c_out;
                b.stride = ops[i].sh;
                if (ops[i].in1 < 0 && conv(i + 1, 1, 0) && ops[i + 1].in0 == ops[i].out) {
                    last = i + 1;
                    b.b = layer(ops[last]);
                    b.co = ops[last].c_out;
                }
                if (b.ci % 8 || b.cm % 8 || (b.co && b.cm % 32)) return;
            } else if (conv(i, 1, 2) && ops[i].in1 < 0 && ops[i + 1].type == OP_DWCONV2D && ops[i + 2].type == OP_SE_BLOCK && conv(i + 3, 1, 0)) {
                const CnnOp &d = ops[i + 1], &q = ops[i + 2];
                last = i + 3;
                if (d.in0 != ops[i].out || q.in0 != d.out || ops[last].in0 != q.out || d.kh != 3 || d.kw != 3 || d.sh != d.sw || d.sh > 2 || d.act != 2 ||
                    !d.b0 || !(d.same_pad || (d.sh == 1 && d.ph == 1 && d.pw == 1)) || q.act != 2 || q.act2 != 7 || !q.b0 || !q.b1) return;
                b.a = layer(ops[i]);
                b.d = { wptr(d.w0), nullptr, wptr(d.b0) };
                b.r = { wptr(q.w0), nullptr, wptr(q.b0) };
                b.e = { wptr(q.w1), nullptr, wptr(q.b1) };
                b.b = layer(ops[last]);
                b.cm = ops[i].c_out;
                b.co = ops[last].c_out;
                b.cr = q.c_mid;
                b.stride = d.sh;
                if (b.ci % 32 || b.cm % 64 || b.co % 32 || b.cr % 8 || b.cr > 64) return;
            } else break;
            const int out = b.co ? b.co : b.cm;
            b.residual = ops[last].in1 >= 0;
            if (ops[i].in0 != slot || (b.residual && (ops[last].in1 != slot || out != channels || b.stride != 1))) return;
            slot = ops[last].out;
            channels = out;
            found.push_back(b);
            i = last + 1;
        }
        if (i + 3 != ops.size() || !conv(i, 1, 2) || ops[i].in0 != slot || ops[i].in1 >= 0 || ops[i + 1].type != OP_GAP || ops[i + 1].in0 != ops[i].out ||
            ops[i + 2].type != OP_LINEAR || ops[i + 2].in0 != ops[i + 1].out || ops[i + 2].out != cfg.out_slot || ops[i + 2].act || !ops[i + 2].b0 ||
            channels % 32 || ops[i].c_out % 64) return;
        const std::string path = tfcuda::resolve_shader_path("tf_cnn_mbconv_cuda.cuh", "cnn");
        if (path.empty()) return;
        mb.stem = layer(ops[0]);
        mb.stem_channels = ops[0].c_out;
        mb.head = layer(ops[i]);
        mb.head_in = channels;
        mb.head_out = ops[i].c_out;
        mb.blocks = found;
        mb.source = tfcuda::read_text_file_str(path);
        mb_linear = ops[i + 2];
    }

    bool prepare_mbconv(int B, int H, int W) {
        if (!mb.ready()) return false;
        bool moved = false;
        const size_t need = (size_t)B * mb_linear.c_out * 4;
        if (mb_logits_bytes < need) {
            free_dev(mb_logits);
            mb_logits_bytes = 0;
            moved = true;
            if (cudaMalloc(&mb_logits, need) != cudaSuccess) { mb_logits = nullptr; tfcuda::graph_clear(ctx); warmed_graphs.clear(); return false; }
            mb_logits_bytes = need;
        }
        const bool ok = mb.prepare(ctx, B, H, W, moved);
        if (moved) { tfcuda::graph_clear(ctx); warmed_graphs.clear(); }
        return ok;
    }

    void run_mbconv(int B, int H, int W) {
        mb.run_blocks(ctx, B, H, W);
        const void *w = wptr(mb_linear.w0), *b = wptr(mb_linear.b0);
        // The library gets a multiple of eight classes. A head for 10 or 101 of them takes the photos four at a time.
        if (B <= 4 || mb_linear.c_out % 8) {
            int none = 0;
            for (int at = 0; at < B; at += 4) {
                int rows = std::min(4, B - at);
                const void* x = static_cast<const char*>(mb.pooled) + (size_t)at * mb.head_out * 2;
                void* y = static_cast<char*>(mb_logits) + (size_t)at * mb_linear.c_out * 4;
                void* args[] = { &x, &w, &b, &y, &rows, &mb_linear.c_out, &mb.head_out, &none, &none };
                launch(fn_gemv_f32, (uint32_t)((mb_linear.c_out + 3) / 4), 1, 1, 128, 1, 1, args);
            }
        } else {
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, B, mb_linear.c_out, mb.head_out, CUDA_R_16F, mb.pooled, CUDA_R_16F, w, CUDA_R_32F, mb_logits, 1.0f, 0.0f,
                                             CUBLASLT_EPILOGUE_BIAS, b, CUDA_R_32F);
        }
    }

    // Marks the bottlenecks of a ResNet. What adds up along the network then stays in FP16, and vec8 needs a scale to write that.
    void find_bottlenecks() {
        auto& ops = cfg.ops;
        const auto conv = [](const CnnOp& o, int k) {
            return o.type == OP_CONV2D && o.kh == k && o.kw == k && o.sh == o.sw && o.dh == 1 && o.dw == 1 && !o.same_pad && !o.gamma && o.b0 && o.c_out == o.c_out_pad;
        };
        std::vector<char> inner(ops.size(), 0);
        size_t found = 0;
        for (size_t i = 1; i + 1 < ops.size(); ++i) {
            const CnnOp &a = ops[i], &b = ops[i + 1];
            if (!conv(a, 3) || a.sh > 2 || a.ph != 1 || a.pw != 1 || a.act != 1 || a.in1 >= 0 || a.c_in % 8 || a.c_out % 16 ||
                !conv(b, 1) || b.sh != 1 || b.ph || b.pw || b.in0 != a.out || b.in1 < 0 || b.in1 == a.out || !b.post_res_act || b.act != 1 || b.c_out % 32) continue;
            ops[i].bottleneck = 1;
            inner[i] = 1;
            for (size_t j = i; j-- > 0;) if (ops[j].out == a.in0) { inner[j] = 1; break; }
            ++found;
        }
        if (!found || ctx.sm_arch < 75) return;
        const std::string path = tfcuda::resolve_shader_path("tf_cnn_mbconv_cuda.cuh", "cnn");
        int widest = 0;
        for (const auto& o : ops) widest = std::max(widest, o.c_out_pad);
        const std::vector<float> ones((size_t)widest, 1.0f);
        if (path.empty() || cudaMalloc(&d_ones, ones.size() * 4) != cudaSuccess) { d_ones = nullptr; return; }
        if (tfcuda::upload(ctx, d_ones, ones.data(), ones.size() * 4) != cudaSuccess) { free_dev(d_ones); return; }
        mb.source = tfcuda::read_text_file_str(path);
        for (size_t i = 0; i < ops.size(); ++i)
            if (ops[i].type == OP_CONV2D && !ops[i].bn_scale && !ops[i].gamma && ops[i].b0 && !inner[i]) ops[i].bn_scale = kOnes;
    }

    // The 3x3 convolution `a` and the 1x1 convolution `b` with the residual as one launch, on a card without cnn_conv3x3_bn_mma_f16, where they
    // take five. False: not for this size. With more than 64 channels inside, the separate launches are faster.
    bool run_bottleneck(const CnnOp& a, const CnnOp& b, int B, const SlotShape& s) {
        if (!d_ones || fn_conv3x3_bn_mma || a.c_out > 64 || !a.in_f16 || !b.in1_f16 || !b.out_f16) return false;
        tfmb::Block k;
        k.ci = s.C; k.cm = a.c_out; k.co = b.c_out; k.stride = a.sh; k.residual = true;
        k.a = { wptr(a.w0), a.bn_scale ? wptr(a.bn_scale) : d_ones, wptr(a.b0) };
        k.b = { wptr(b.w0), b.bn_scale ? wptr(b.bn_scale) : d_ones, wptr(b.b0) };
        const tfmb::Launch l = mb.bottleneck(ctx, k, B, s.H, s.W, d_slots[a.in0], d_slots[b.in1], d_slots[b.out]);
        if (!l.fn || (int)l.smem > ctx.max_smem_optin) return false;
        tfmb::Net::run(ctx, l);
        return true;
    }

    void run_graph_body(int B, int H_in, int W_in, bool stem_preloaded = false) {
        std::vector<SlotShape> shapes((size_t)std::max(cfg.num_slots, 1));
        shapes[0] = { H_in, W_in, cfg.in_c };
        int col_slot = -1;  // the slot whose FP16 copy d_col holds
        for (size_t op_idx = 0; op_idx < cfg.ops.size(); ++op_idx) {
            auto& op = cfg.ops[op_idx];
            const bool col_ready = (col_slot == op.in0);
            if (op.out == col_slot) col_slot = -1;
            SlotShape s0 = shapes[op.in0];
            void* src0 = d_slots[op.in0];
            void* dst = d_slots[op.out];
            if (op.type == OP_CONV2D) {
                int Ho = 0, Wo = 0, ph_eff = 0, pw_eff = 0;
                resolve_conv_hw_pad(op, s0.H, s0.W, Ho, Wo, ph_eff, pw_eff);
                int M = B * Ho * Wo;
                int K = op.kh * op.kw * s0.C;
                if (op.bottleneck && run_bottleneck(op, cfg.ops[op_idx + 1], B, s0)) {
                    const CnnOp& last = cfg.ops[++op_idx];
                    if (last.out == col_slot) col_slot = -1;
                    shapes[last.out] = { Ho, Wo, last.c_out };
                    continue;
                }
                // Fused Implicit-GEMM 3x3 Conv2d + exact FP32 BN scale/bias/act -> FP16 (sm_80+, zero im2col, zero d_tmp_f32!)
                if (fn_conv3x3_bn_mma && op.kh == 3 && op.kw == 3 && ph_eff == 1 && pw_eff == 1 &&
                    op.dh == 1 && op.dw == 1 && (op.sh == 1 || op.sh == 2) && op.sh == op.sw &&
                    op.in_f16 && op.out_f16 && op.bn_scale != 0 && op.in1 < 0 && op.gamma == 0 &&
                    !op.post_res_act && (op.act == 0 || op.act == 1 || op.act == 2) &&
                    op.c_out == op.c_out_pad && (s0.C & 31) == 0 && (op.c_out & 63) == 0 && M <= 65535 * 64) {
                    const uint32_t gx64 = (uint32_t)(op.c_out >> 6);
                    const uint32_t gy64 = (uint32_t)((M + 63) >> 6);
                    const uint32_t gy128 = (uint32_t)((M + 127) >> 7);
                    const bool use_64 = (fn_conv3x3_bn_mma_64 != nullptr) && (M <= 1024 || gx64 * gy128 < 82u);
                    if (fill_cores ? own_tiles_pay(gx64 * gy64, K, 500) : gx64 * gy64 >= 16u || M >= 196) {
                        const void* wp = wptr(op.w0);
                        const void* sp = wptr(op.bn_scale);
                        const void* bp = op.b0 ? wptr(op.b0) : nullptr;
                        void* ma[] = { &src0, &wp, &sp, &bp, &dst, &B, &s0.H, &s0.W, &Ho, &Wo, &op.sh, &op.sw, &s0.C, &op.c_out, &op.act };
                        if (use_64) {
                            launch(fn_conv3x3_bn_mma_64, gx64, gy64, 1, 128, 1, 1, ma);
                        } else {
                            launch(fn_conv3x3_bn_mma, gx64, gy128, 1, 128, 1, 1, ma);
                        }
                        shapes[op.out] = { Ho, Wo, op.c_out };
                        continue;
                    }
                }
                // Fused 1x1 Conv2d (s=1 or s=2) + exact FP32 BN scale/bias/res/act -> FP16 (sm_80+!)
                // Eliminates d_tmp_f16 DRAM traffic (saves 1.73ms at B=32!) AND guarantees exact FP32 pre-BN D2 parity!
                if (fn_conv1x1_bn_mma && op.kh == 1 && op.kw == 1 && op.ph == 0 && op.pw == 0 &&
                    (op.sh == 1 || op.sh == 2) && op.sh == op.sw &&
                    op.bn_scale != 0 && op.gamma == 0 && (op.act == 0 || op.act == 1 || op.act == 2) &&
                    op.c_out == op.c_out_pad && (s0.C & 31) == 0 && (op.c_out & 63) == 0 && M <= 65535 * 64 &&
                    src0 != dst && !(stem_preloaded && op_idx == 0)) {
                    const uint32_t gx64 = (uint32_t)(op.c_out >> 6);
                    const uint32_t gy64 = (uint32_t)((M + 63) >> 6);
                    const uint32_t gy128 = (uint32_t)((M + 127) >> 7);
                    if (fill_cores ? own_tiles_pay(gx64 * gy64, K, 0) : gx64 * gy64 >= 24u || op.sh == 2 || op.sw == 2) {
                        void* in16 = op.in_f16 ? src0 : d_col;
                        if (!op.in_f16 && !col_ready) {
                            col_slot = (op.out == op.in0) ? -1 : op.in0;
                            int total = B * s0.H * s0.W * s0.C;
                            int grid_c = ((total & 3) == 0) ? (((total >> 2) + 255) / 256) : ((total + 255) / 256);
                            void* ca[] = { &src0, &d_col, &total };
                            launch(fn_f32_to_f16, (uint32_t)grid_c, 1, 1, 256, 1, 1, ca);
                        }
                        const void* wp = wptr(op.w0);
                        const void* sp = wptr(op.bn_scale);
                        const void* bp = op.b0 ? wptr(op.b0) : nullptr;
                        const void* rp = (op.in1 >= 0) ? d_slots[op.in1] : nullptr;
                        if (op.out_f16 && fn_conv1x1_bn_mma_128x64 && M >= 256 && gx64 * gy128 >= 64u) {
                            void* ma[] = { &in16, &wp, &sp, &bp, &rp, &dst,
                                           &B, &s0.H, &s0.W, &Ho, &Wo, &op.sh, &op.sw,
                                           &s0.C, &op.c_out, &op.in1_f16, &op.post_res_act, &op.act };
                            launch(fn_conv1x1_bn_mma_128x64, gx64, gy128, 1, 128, 1, 1, ma);
                        } else {
                            void* out32 = op.out_f16 ? nullptr : dst;
                            void* out16 = op.out_f16 ? dst : (next_casts_input(op) ? d_col : nullptr);
                            if (!op.out_f16 && out16) col_slot = op.out;
                            if (in16 == d_col && out16 == d_col) { out16 = nullptr; col_slot = -1; }
                            void* ma[] = { &in16, &wp, &sp, &bp, &rp, &out32, &out16,
                                           &B, &s0.H, &s0.W, &Ho, &Wo, &op.sh, &op.sw,
                                           &s0.C, &op.c_out, &op.in1_f16, &op.post_res_act, &op.act };
                            launch(fn_conv1x1_bn_mma, gx64, gy64, 1, 128, 1, 1, ma);
                        }
                        shapes[op.out] = { Ho, Wo, op.c_out };
                        continue;
                    }
                }
                if (op.kh == 3 && op.kw == 3 && op.sh == 1 && op.sw == 1 && ph_eff == 1 && pw_eff == 1 && !op.same_pad &&
                    op.dh == 1 && op.dw == 1 && op.c_out == op.c_out_pad && op.gamma == 0 && !op.post_res_act &&
                    !op.in_f16 && s0.H >= 8 && s0.W >= 8 && fn_wino_in && (fn_wino_out_f32 || fn_wino_out) &&
                    wino_weights.count(op.w0) > 0 && (op.in1 < 0 || d_slots[op.in1] != dst)) {
                    col_slot = -1;
                    int nH = (s0.H + 1) >> 1, nW = (s0.W + 1) >> 1;
                    int P_tot = B * nH * nW;
                    int Ci4 = s0.C >> 2, Co4 = op.c_out >> 2;
                    void* a_in[] = { &src0, &d_col, &B, &s0.H, &s0.W, &s0.C };
                    uint32_t bx_i = (Ci4 <= 8) ? 8u : ((Ci4 <= 16) ? 16u : 32u);
                    uint32_t by_i = 256u / bx_i;
                    launch(fn_wino_in, (uint32_t)((Ci4 + bx_i - 1) / bx_i), clamp_gy((P_tot + (int)by_i - 1) / (int)by_i), 1, bx_i, by_i, 1, a_in);
                    const void* bp = op.b0 ? wptr(op.b0) : nullptr;
                    const void* rp = (op.in1 >= 0) ? d_slots[op.in1] : nullptr;
                    uint32_t bx_o = (Co4 <= 8) ? 8u : ((Co4 <= 16) ? 16u : 32u);
                    uint32_t by_o = 256u / bx_o;
                    if (fn_wino_out_f32) {
                        lt_failed |= !tfcuda::lt_gemm(
                            ctx, P_tot, op.c_out, s0.C, false, true,
                            CUDA_R_16F, d_col, s0.C, CUDA_R_16F, wino_weights[op.w0], s0.C, CUDA_R_32F, d_tmp_f32, op.c_out,
                            1.0f, 0.0f, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F,
                            16, (int64_t)P_tot * s0.C, (int64_t)op.c_out * s0.C, (int64_t)P_tot * op.c_out);
                        const void* sp = op.bn_scale ? wptr(op.bn_scale) : nullptr;
                        void* out32 = op.out_f16 ? nullptr : dst;
                        void* out16 = op.out_f16 ? dst : nullptr;
                        void* a_out[] = { &d_tmp_f32, &sp, &bp, &rp, &out32, &out16, &B, &s0.H, &s0.W, &op.c_out, &op.act };
                        launch(fn_wino_out_f32, (uint32_t)((Co4 + bx_o - 1) / bx_o), clamp_gy((P_tot + (int)by_o - 1) / (int)by_o), 1, bx_o, by_o, 1, a_out);
                    } else {
                        lt_failed |= !tfcuda::lt_gemm(
                            ctx, P_tot, op.c_out, s0.C, false, true,
                            CUDA_R_16F, d_col, s0.C, CUDA_R_16F, wino_weights[op.w0], s0.C, CUDA_R_16F, d_tmp_f32, op.c_out,
                            1.0f, 0.0f, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F,
                            16, (int64_t)P_tot * s0.C, (int64_t)op.c_out * s0.C, (int64_t)P_tot * op.c_out);
                        void* a_out[] = { &d_tmp_f32, &bp, &rp, &dst, &B, &s0.H, &s0.W, &op.c_out, &op.act };
                        launch(fn_wino_out, (uint32_t)((Co4 + bx_o - 1) / bx_o), clamp_gy((P_tot + (int)by_o - 1) / (int)by_o), 1, bx_o, by_o, 1, a_out);
                    }
                    shapes[op.out] = { Ho, Wo, op.c_out };
                    continue;
                }
                void* gemm_in = d_col;
                if (stem_preloaded && op_idx == 0) {
                    col_slot = -1;
                } else if (op.kh == 1 && op.kw == 1 && op.sh == 1 && op.sw == 1 && op.ph == 0 && op.pw == 0) {
                    if (op.in_f16) {
                        gemm_in = src0;
                    } else if (!col_ready) {
                        col_slot = (op.out == op.in0) ? -1 : op.in0;
                        int total = M * s0.C;
                        int grid_c = ((total & 3) == 0) ? (((total >> 2) + 255) / 256) : ((total + 255) / 256);
                        void* args[] = { &src0, &d_col, &total };
                        launch(fn_f32_to_f16, (uint32_t)grid_c, 1, 1, 256, 1, 1, args);
                    }
                } else if (op.in_f16 && fn_im2col_f16_v8 && (s0.C & 7) == 0) {
                    col_slot = -1;
                    CnnIm2ColParams ip { B, s0.H, s0.W, s0.C, Ho, Wo, op.kh, op.kw, op.sh, op.sw, ph_eff, pw_eff, op.dh, op.dw };
                    int K8 = K >> 3;
                    void* args[] = { &src0, &d_col, &ip };
                    launch(fn_im2col_f16_v8, (uint32_t)((K8 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                } else if (op.in_f16 && fn_im2col_f16_v4 && (s0.C & 3) == 0) {
                    col_slot = -1;
                    CnnIm2ColParams ip { B, s0.H, s0.W, s0.C, Ho, Wo, op.kh, op.kw, op.sh, op.sw, ph_eff, pw_eff, op.dh, op.dw };
                    int K4 = K >> 2;
                    void* args[] = { &src0, &d_col, &ip };
                    launch(fn_im2col_f16_v4, (uint32_t)((K4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                } else if (fn_im2col_v4 && (s0.C & 3) == 0) {
                    col_slot = -1;
                    CnnIm2ColParams ip { B, s0.H, s0.W, s0.C, Ho, Wo, op.kh, op.kw, op.sh, op.sw, ph_eff, pw_eff, op.dh, op.dw };
                    int K4 = K >> 2;
                    void* args[] = { &src0, &d_col, &ip };
                    launch(fn_im2col_v4, (uint32_t)((K4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                } else {
                    col_slot = -1;
                    CnnIm2ColParams ip { B, s0.H, s0.W, s0.C, Ho, Wo, op.kh, op.kw, op.sh, op.sw, ph_eff, pw_eff, op.dh, op.dw };
                    void* args[] = { &src0, &d_col, &ip };
                    launch(fn_im2col, (uint32_t)((K + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                }
                // Fused stem Conv2d (K=152 aligned when direct NCHW!) + FP32 GEMM + BN + ReLU + 3x3 s=2 MaxPool!
                if (op.fuse_maxpool3x3_s2 && fn_bn_relu_maxpool3x3_s2_f16 && op.bn_scale != 0 &&
                    op.c_out == op.c_out_pad && (op.c_out & 7) == 0) {
                    const bool use_k152 = (stem_preloaded && op_idx == 0 && d_stem_w_k152 != nullptr && K == 147);
                    const int K_eff = use_k152 ? 152 : K;
                    const void* w_use = use_k152 ? d_stem_w_k152 : wptr(op.w0);
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, op.c_out, K_eff, CUDA_R_16F, gemm_in, CUDA_R_16F, w_use,
                                                     CUDA_R_32F, d_tmp_f32, 1.0f, 0.0f);
                    int Hp = (Ho + 2 - 3) / 2 + 1;
                    int Wp = (Wo + 2 - 3) / 2 + 1;
                    int M_out = B * Hp * Wp;
                    int C8 = op.c_out >> 3;
                    const void* sptr = wptr(op.bn_scale);
                    const void* bptr = op.b0 ? wptr(op.b0) : nullptr;
                    void* out16 = op.out_f16 ? dst : nullptr;
                    void* out32 = op.out_f16 ? nullptr : dst;
                    void* pa[] = { &d_tmp_f32, &sptr, &bptr, &out16, &out32, &B, &Ho, &Wo, &Hp, &Wp, &op.c_out, &op.act };
                    launch(fn_bn_relu_maxpool3x3_s2_f16, (uint32_t)((C8 + 7) / 8), clamp_gy((M_out + 31) / 32), 1, 8, 32, 1, pa);
                    shapes[op.out] = { Hp, Wp, op.c_out };
                    continue;
                }
                // High-throughput cuBLASLt + vectorized 2D zero-modulo uint4 BN/bias/res/act -> FP16 (or FP32 if out_f16==0)
                if ((op.out_f16 || op.in1_f16) && op.bn_scale != 0 && op.gamma == 0 && op.c_out == op.c_out_pad &&
                    (op.c_out & 7) == 0 && fn_scale_bias_act_res_vec8_f16) {
                    int src_is_f16 = 0, parts = 1;
                    void* sums = d_tmp_f32;
                    tfeven::EvenParams cut {};
                    // Measured down to 49 rows, stage 4 of ResNet-50 at batch 1.
                    if (const int blocks = use_tiles && M >= 48 ? tfeven::plan(ctx.sm_count, M, op.c_out, K, true, cut) : 0) {
                        const void* w = wptr(op.w0); const void* no_bias = nullptr;
                        void* ea[] = { &gemm_in, &w, &no_bias, &even.parts, &cut };
                        tfcuda::launch_kernel(ctx, tfeven::is_tall(cut) ? even.fn_tall : even.fn, (uint32_t)blocks, 1, 1, 128, 1, 1, tfeven::kSmem, ea);
                        sums = even.parts; parts = cut.parts;
                    } else {
                        gemm(gemm_in, wptr(op.w0), d_tmp_f32, M, op.c_out, K, true);
                    }
                    const void* sptr = wptr(op.bn_scale);
                    const void* bptr = op.b0 ? wptr(op.b0) : nullptr;
                    const void* rptr = (op.in1 >= 0) ? d_slots[op.in1] : nullptr;
                    void* out32 = op.out_f16 ? nullptr : dst;
                    void* out16 = op.out_f16 ? dst : nullptr;
                    int hr = (op.in1 >= 0);
                    int C8 = op.c_out >> 3;
                    uint32_t bx = (C8 <= 8) ? 8u : ((C8 <= 16) ? 16u : 32u);
                    uint32_t by = 256u / bx;
                    void* args[] = { &sums, &sptr, &bptr, &rptr, &out32, &out16, &M, &op.c_out, &src_is_f16, &hr, &op.in1_f16, &op.post_res_act, &op.act, &parts };
                    launch(fn_scale_bias_act_res_vec8_f16, (uint32_t)((C8 + (int)bx - 1) / (int)bx), clamp_gy((M + (int)by - 1) / (int)by), 1, bx, by, 1, args);
                    shapes[op.out] = { Ho, Wo, op.c_out };
                    continue;
                }
                if (op.out_f16 && op.in1 < 0 && op.gamma == 0 && op.c_out == op.c_out_pad && !op.post_res_act) {
                    if (op.bn_scale == 0 && op.d_b0_f16 && (op.act == 0 || op.act == 1) && M > 4) {
                        cublasLtEpilogue_t epi = (op.act == 1) ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
                        if (tfcuda::lt_gemm_nt_supports_epilogue(ctx, M, op.c_out, K, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, epi)) {
                            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, op.c_out, K, CUDA_R_16F, gemm_in, CUDA_R_16F, wptr(op.w0),
                                                             CUDA_R_16F, dst, 1.0f, 0.0f, epi, op.d_b0_f16, CUDA_R_16F);
                            shapes[op.out] = { Ho, Wo, op.c_out };
                            continue;
                        }
                    }
                    // ConvNeXt pwconv1 fast path: FP16 GEMM+bias -> uint4 in-place exact erf-GELU (50% less HBM!).
                    if (op.bn_scale == 0 && op.d_b0_f16 && op.act == 3 && fn_gelu_inplace_vec8 && (op.c_out & 7) == 0 && M > 4) {
                        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, op.c_out, K, CUDA_R_16F, gemm_in, CUDA_R_16F, wptr(op.w0),
                                                         CUDA_R_16F, dst, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, op.d_b0_f16, CUDA_R_16F);
                        size_t total8 = ((size_t)M * op.c_out) >> 3;
                        uint32_t gx = (uint32_t)std::min<size_t>((total8 + 255) / 256, 65535);
                        void* ga[] = { &dst, &total8 };
                        launch(fn_gelu_inplace_vec8, gx, 1, 1, 256, 1, 1, ga);
                        shapes[op.out] = { Ho, Wo, op.c_out };
                        continue;
                    }
                    gemm(gemm_in, wptr(op.w0), d_tmp_f32, M, op.c_out_pad, K, true);
                    const void* bptr = op.b0 ? wptr(op.b0) : nullptr;
                    const void* rptr = nullptr;
                    void* null32 = nullptr;
                    if (op.bn_scale != 0) {
                        const void* sptr = wptr(op.bn_scale);
                        int hr = 0, pra = 0;
                        if (fn_scale_bias_act_res_flat4 && (op.c_out & 3) == 0) {
                            size_t total4 = (size_t)M * (op.c_out >> 2);
                            uint32_t gx = (uint32_t)std::min<size_t>((total4 + 255) / 256, 65535);
                            void* args[] = { &d_tmp_f32, &sptr, &bptr, &rptr, &null32, &dst, &M, &op.c_out, &hr, &pra, &op.act };
                            launch(fn_scale_bias_act_res_flat4, gx, 1, 1, 256, 1, 1, args);
                        } else {
                            void* args[] = { &d_tmp_f32, &sptr, &bptr, &rptr, &null32, &dst, &M, &op.c_out, &op.c_out_pad, &hr, &pra, &op.act };
                            launch(fn_scale_bias_act_res, (uint32_t)((op.c_out + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
                        }
                        shapes[op.out] = { Ho, Wo, op.c_out };
                        continue;
                    }
                    const void* gptr = nullptr;
                    int hb = (op.b0 != 0), hg = 0, hr = 0;
                    if (fn_bias_act_res_flat4 && (op.c_out & 3) == 0) {
                        size_t total4 = (size_t)M * (op.c_out >> 2);
                        uint32_t gx = (uint32_t)std::min<size_t>((total4 + 255) / 256, 65535);
                        void* args[] = { &d_tmp_f32, &bptr, &gptr, &rptr, &null32, &dst, &M, &op.c_out, &hb, &hg, &hr, &op.act };
                        launch(fn_bias_act_res_flat4, gx, 1, 1, 256, 1, 1, args);
                    } else {
                        void* args[] = { &d_tmp_f32, &bptr, &gptr, &rptr, &null32, &dst, &M, &op.c_out, &op.c_out_pad, &hb, &hg, &hr, &op.act };
                        launch(fn_bias_act_res, (uint32_t)((op.c_out + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
                    }
                    shapes[op.out] = { Ho, Wo, op.c_out };
                    continue;
                }
                // The epilogue runs on the product plus the residual, so a ReLU fits here only without a residual or after it.
                if (op.bn_scale == 0 && (op.act == 0 || (op.act == 1 && (op.in1 < 0 || op.post_res_act))) && op.gamma == 0 &&
                    op.c_out == op.c_out_pad && op.b0 != 0 && (op.in1 < 0 || d_slots[op.in1] == dst) && M > 4) {
                    cublasLtEpilogue_t epi = (op.act == 1) ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
                    if (op.act == 0 || tfcuda::lt_gemm_nt_supports_epilogue(ctx, M, op.c_out, K, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, epi)) {
                        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, op.c_out, K, CUDA_R_16F, gemm_in, CUDA_R_16F, wptr(op.w0),
                                                         CUDA_R_32F, dst, 1.0f, (op.in1 >= 0) ? 1.0f : 0.0f,
                                                         epi, wptr(op.b0), CUDA_R_32F);
                        shapes[op.out] = { Ho, Wo, op.c_out };
                        continue;
                    }
                }
                gemm(gemm_in, wptr(op.w0), d_tmp_f32, M, op.c_out_pad, K, true);
                if (op.bn_scale != 0) {
                    const void* sptr = wptr(op.bn_scale);
                    const void* bptr = op.b0 ? wptr(op.b0) : nullptr;
                    const void* rptr = (op.in1 >= 0) ? d_slots[op.in1] : nullptr;
                    // The GEMM has read d_col. If the next op needs this result in FP16, write that copy here too.
                    void* out16 = next_casts_input(op) ? d_col : nullptr;
                    if (out16) col_slot = op.out;
                    int hr = (op.in1 >= 0);
                    if (fn_scale_bias_act_res_flat4 && (op.c_out & 3) == 0 && op.c_out == op.c_out_pad) {
                        size_t total4 = (size_t)M * (op.c_out >> 2);
                        uint32_t gx = (uint32_t)std::min<size_t>((total4 + 255) / 256, 65535);
                        void* args[] = { &d_tmp_f32, &sptr, &bptr, &rptr, &dst, &out16, &M, &op.c_out, &hr, &op.post_res_act, &op.act };
                        launch(fn_scale_bias_act_res_flat4, gx, 1, 1, 256, 1, 1, args);
                    } else {
                        void* args[] = { &d_tmp_f32, &sptr, &bptr, &rptr, &dst, &out16, &M, &op.c_out, &op.c_out_pad, &hr, &op.post_res_act, &op.act };
                        launch(fn_scale_bias_act_res, (uint32_t)((op.c_out + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
                    }
                } else if (op.post_res_act && op.in1 >= 0 && fn_bias_res_act_flat4 && (op.c_out & 3) == 0 && op.c_out == op.c_out_pad) {
                    const void* bptr = wptr(op.b0);
                    const void* rptr = d_slots[op.in1];
                    int hb = (op.b0 != 0);
                    size_t total4 = (size_t)M * (op.c_out >> 2);
                    uint32_t gx = (uint32_t)std::min<size_t>((total4 + 255) / 256, 65535);
                    void* args[] = { &d_tmp_f32, &bptr, &rptr, &dst, &M, &op.c_out, &hb, &op.act };
                    launch(fn_bias_res_act_flat4, gx, 1, 1, 256, 1, 1, args);
                } else if (op.post_res_act && op.in1 >= 0 && fn_bias_res_act_v4 && (op.c_out & 3) == 0 && (op.c_out_pad & 3) == 0) {
                    const void* bptr = wptr(op.b0);
                    const void* rptr = d_slots[op.in1];
                    int hb = (op.b0 != 0);
                    int C4 = op.c_out >> 2;
                    void* args[] = { &d_tmp_f32, &bptr, &rptr, &dst, &M, &op.c_out, &op.c_out_pad, &hb, &op.act };
                    launch(fn_bias_res_act_v4, (uint32_t)((C4 + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
                } else {
                    const void* bptr = wptr(op.b0);
                    const void* gptr = wptr(op.gamma);
                    const void* rptr = (op.in1 >= 0) ? d_slots[op.in1] : nullptr;
                    void* null16 = nullptr;
                    int hb = (op.b0 != 0), hg = (op.gamma != 0), hr = (op.in1 >= 0);
                    if (fn_bias_act_res_flat4 && (op.c_out & 3) == 0 && op.c_out == op.c_out_pad) {
                        size_t total4 = (size_t)M * (op.c_out >> 2);
                        uint32_t gx = (uint32_t)std::min<size_t>((total4 + 255) / 256, 65535);
                        void* args[] = { &d_tmp_f32, &bptr, &gptr, &rptr, &dst, &null16, &M, &op.c_out, &hb, &hg, &hr, &op.act };
                        launch(fn_bias_act_res_flat4, gx, 1, 1, 256, 1, 1, args);
                    } else if (fn_bias_act_res_v4 && (op.c_out & 3) == 0 && (op.c_out_pad & 3) == 0) {
                        int C4 = op.c_out >> 2;
                        void* args[] = { &d_tmp_f32, &bptr, &gptr, &rptr, &dst, &null16, &M, &op.c_out, &op.c_out_pad, &hb, &hg, &hr, &op.act };
                        launch(fn_bias_act_res_v4, (uint32_t)((C4 + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
                    } else {
                        void* args[] = { &d_tmp_f32, &bptr, &gptr, &rptr, &dst, &null16, &M, &op.c_out, &op.c_out_pad, &hb, &hg, &hr, &op.act };
                        launch(fn_bias_act_res, (uint32_t)((op.c_out + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
                    }
                }
                shapes[op.out] = { Ho, Wo, op.c_out };
            } else if (op.type == OP_DWCONV2D) {
                int Ho = 0, Wo = 0, ph_eff = 0, pw_eff = 0;
                resolve_conv_hw_pad(op, s0.H, s0.W, Ho, Wo, ph_eff, pw_eff);
                int M = B * Ho * Wo;
                const void* wp = wptr(op.w0), *bp = wptr(op.b0);
                void* null16 = nullptr;
                CnnDwConvParams dp { B, s0.H, s0.W, s0.C, Ho, Wo, op.kh, op.kw, op.sh, op.sw, ph_eff, pw_eff, (op.b0 != 0), op.act };
                void* args[] = { &src0, &wp, &bp, &dst, &null16, &dp };
                if (fn_dwconv_7x7_v4 && op.kh == 7 && op.kw == 7 && op.sh == 1 && op.sw == 1 &&
                    ph_eff == 3 && pw_eff == 3 && !op.same_pad && dw7_weights.count(op.w0) > 0) {
                    wp = dw7_weights[op.w0];
                    int C4 = s0.C >> 2;
                    int w_tiles = (Wo + 3) >> 2;
                    int total_rows = B * Ho * w_tiles;
                    uint32_t bx = (C4 <= 8) ? 8u : ((C4 <= 16) ? 16u : 32u);
                    uint32_t by = 256u / bx;
                    launch(fn_dwconv_7x7_v4, (uint32_t)((C4 + bx - 1) / bx), clamp_gy((total_rows + (int)by - 1) / (int)by), 1, bx, by, 1, args);
                } else if (fn_dwconv_v4 && (s0.C & 3) == 0) {
                    int C4 = s0.C >> 2;
                    launch(fn_dwconv_v4, (uint32_t)((C4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                } else {
                    launch(fn_dwconv, (uint32_t)((s0.C + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                }
                shapes[op.out] = { Ho, Wo, s0.C };
            } else if (op.type == OP_POOL2D) {
                int Ho = (s0.H + 2 * op.ph - op.kh) / op.sh + 1;
                int Wo = (s0.W + 2 * op.pw - op.kw) / op.sw + 1;
                int M = B * Ho * Wo;
                void* args[] = { &src0, &dst, &B, &s0.H, &s0.W, &s0.C, &Ho, &Wo, &op.kh, &op.kw, &op.sh, &op.sw, &op.ph, &op.pw, &op.mode };
                launch(fn_pool, (uint32_t)((s0.C + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                shapes[op.out] = { Ho, Wo, s0.C };
            } else if (op.type == OP_GAP) {
                int HW = s0.H * s0.W;
                void* null16 = nullptr;
                if (op.in_f16 && fn_gap_f16_to_f32 && (s0.C & 7) == 0) {
                    int C8 = s0.C >> 3;
                    void* args[] = { &src0, &dst, &null16, &B, &HW, &s0.C };
                    launch(fn_gap_f16_to_f32, (uint32_t)((C8 + 63) / 64), (uint32_t)B, 1, 64, 1, 1, args);
                } else {
                    void* args[] = { &src0, &dst, &null16, &B, &HW, &s0.C };
                    launch(fn_gap, (uint32_t)((s0.C + 63) / 64), (uint32_t)B, 1, 64, 1, 1, args);
                }
                shapes[op.out] = { 1, 1, s0.C };
            } else if (op.type == OP_GAP_LN) {
                int HW = s0.H * s0.W;
                const void* wp = wptr(op.w0), *bp = wptr(op.b0);
                uint32_t tpg = 256u;
                if ((s0.C & 3) == 0) {
                    int c4 = s0.C >> 2;
                    if (c4 <= 64) tpg = 64u;
                    else if (c4 <= 96) tpg = 96u;
                    else if (c4 <= 128) tpg = 128u;
                    else if (c4 <= 192) tpg = 192u;
                }
                void* args[] = { &src0, &wp, &bp, &dst, &B, &HW, &s0.C, &op.eps };
                launch(fn_gap_ln_f16, (uint32_t)B, 1, 1, tpg, 1, 1, args);
                shapes[op.out] = { 1, 1, s0.C };
            } else if (op.type == OP_SE_BLOCK) {
                int HW = s0.H * s0.W;
                void* null32 = nullptr;
                {
                    void* args[] = { &src0, &null32, &d_se_a, &B, &HW, &s0.C };
                    launch(fn_gap, (uint32_t)((s0.C + 63) / 64), (uint32_t)B, 1, 64, 1, 1, args);
                }
                gemm(d_se_a, wptr(op.w0), d_se_b, B, op.c_mid, s0.C, true);
                {
                    const void* b0 = wptr(op.b0), *z = nullptr;
                    int hb = (op.b0 != 0), hg = 0, hr = 0;
                    void* args[] = { &d_se_b, &b0, &z, &z, &null32, &d_se_a, &B, &op.c_mid, &op.c_mid, &hb, &hg, &hr, &op.act };
                    launch(fn_bias_act_res, (uint32_t)((op.c_mid + 63) / 64), (uint32_t)((B + 3) / 4), 1, 64, 4, 1, args);
                }
                gemm(d_se_a, wptr(op.w1), d_se_b, B, s0.C, op.c_mid, true);
                {
                    const void* b1 = wptr(op.b1);
                    void* null16 = nullptr;
                    int hb = (op.b1 != 0);
                    int M = B * HW;
                    void* args[] = { &src0, &d_se_b, &b1, &dst, &null16, &B, &HW, &s0.C, &hb, &op.act2 };
                    launch(fn_se_scale, (uint32_t)((s0.C + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                }
                shapes[op.out] = s0;
            } else if (op.type == OP_DWCONV7X7_LN) {
                const void* wp = dw7_weights[op.w0];
                const void* bp = op.b0 ? wptr(op.b0) : nullptr;
                const void* lw = wptr(op.w1);
                const void* lb = wptr(op.b1);
                int has_bias = (op.b0 != 0);
                const int tiles = B * ((s0.H + 1) >> 1) * ((s0.W + 3) >> 2);  // of 2 x 4 pixels
                int C4 = s0.C >> 2;
                uint32_t bx = (C4 <= 32) ? 32u : (uint32_t)(((C4 + 31) / 32) * 32);
                uint32_t by = (bx == 32u) ? 4u : 1u;
                void* args[] = { &src0, &wp, &bp, &lw, &lb, &dst, &B, &s0.H, &s0.W, &s0.C, &has_bias, &op.eps };
                launch(fn_dwconv7x7_ln_f16, 1, clamp_gy((tiles + (int)by - 1) / (int)by), 1, bx, by, 1, args);
                shapes[op.out] = s0;
            } else if (op.type == OP_LAYERNORM) {
                int M = B * s0.H * s0.W;
                const void* wp = wptr(op.w0), *bp = wptr(op.b0);
                void* out32 = op.out_f16 ? nullptr : dst;
                void* out16 = op.out_f16 ? dst : nullptr;
                void* args[] = { &src0, &wp, &bp, &out32, &out16, &M, &s0.C, &op.eps };
                if (s0.C <= 128 && (s0.C & 3) == 0 && fn_ln_narrow) {
                    launch(fn_ln_narrow, 1, clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                } else {
                    uint32_t tpg = (s0.C >= 512) ? 256u : 128u;
                    if ((s0.C & 3) == 0) {
                        int c4 = s0.C >> 2;
                        if (c4 <= 64) tpg = 64u;
                        else if (c4 <= 96) tpg = 96u;
                        else if (c4 <= 128) tpg = 128u;
                        else if (c4 <= 192) tpg = 192u;
                    }
                    launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
                }
                shapes[op.out] = s0;
            } else if (op.type == OP_GROUPNORM) {
                int HW = s0.H * s0.W;
                const void* wp = wptr(op.w0), *bp = wptr(op.b0);
                void* null16 = nullptr;
                void* args[] = { &src0, &wp, &bp, &dst, &null16, &B, &HW, &s0.C, &op.groups, &op.eps, &op.act };
                launch(fn_gn, (uint32_t)B, (uint32_t)op.groups, 1, 256, 1, 1, args);
                shapes[op.out] = s0;
            } else if (op.type == OP_UPSAMPLE2D) {
                int Ho = s0.H * op.sh, Wo = s0.W * op.sw;
                int M = B * Ho * Wo;
                void* args[] = { &src0, &dst, &B, &s0.H, &s0.W, &s0.C, &Ho, &Wo, &op.mode };
                if (fn_upsample_v4 && (s0.C & 3) == 0) {
                    int C4 = s0.C >> 2;
                    launch(fn_upsample_v4, (uint32_t)((C4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                } else {
                    launch(fn_upsample, (uint32_t)((s0.C + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                }
                shapes[op.out] = { Ho, Wo, s0.C };
            } else if (op.type == OP_CONCAT2) {
                SlotShape s1 = shapes[op.in1];
                void* src1 = d_slots[op.in1];
                int M = B * s0.H * s0.W;
                int C_tot = s0.C + s1.C;
                void* args[] = { &src0, &src1, &dst, &M, &s0.C, &s1.C };
                launch(fn_concat2, (uint32_t)((C_tot + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                shapes[op.out] = { s0.H, s0.W, C_tot };
            } else if (op.type == OP_LINEAR) {
                col_slot = -1;
                void* lin_in = d_col;
                if (op.in_f16) {
                    lin_in = src0;
                } else {
                    int total = B * s0.C;
                    int grid_c = ((total & 3) == 0) ? (((total >> 2) + 255) / 256) : ((total + 255) / 256);
                    void* args[] = { &src0, &d_col, &total };
                    launch(fn_f32_to_f16, (uint32_t)grid_c, 1, 1, 256, 1, 1, args);
                }
                if (B <= 4 && fn_gemv_f32 && op.c_out == op.c_out_pad && (op.act == 0 || op.act == 1)) {
                    const void* wb = wptr(op.w0);
                    const void* bp = op.b0 ? wptr(op.b0) : nullptr;
                    int has_beta = 0;
                    void* ga[] = { &lin_in, &wb, &bp, &dst, &B, &op.c_out, &s0.C, &has_beta, &op.act };
                    launch(fn_gemv_f32, (uint32_t)((op.c_out + 3) / 4), 1, 1, 128, 1, 1, ga);
                } else if (op.c_out == op.c_out_pad && op.b0 != 0 && op.act == 0 && B > 4) {
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, B, op.c_out, s0.C, CUDA_R_16F, lin_in, CUDA_R_16F, wptr(op.w0),
                                                     CUDA_R_32F, dst, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(op.b0), CUDA_R_32F);
                } else {
                    gemm(lin_in, wptr(op.w0), d_tmp_f32, B, op.c_out_pad, s0.C, true);
                    const void* bp = wptr(op.b0);
                    int hb = (op.b0 != 0);
                    void* args[] = { &d_tmp_f32, &bp, &dst, &B, &op.c_out, &op.c_out_pad, &hb, &op.act };
                    launch(fn_slice_bias, (uint32_t)((op.c_out + 63) / 64), clamp_gy((B + 3) / 4), 1, 64, 4, 1, args);
                }
                shapes[op.out] = { 1, 1, op.c_out };
            } else if (op.type == OP_ADD2) {
                void* src1 = d_slots[op.in1];
                int n = B * s0.H * s0.W * s0.C;
                int nt = ((n & 3) == 0) ? (n >> 2) : n;
                void* args[] = { &src0, &src1, &dst, &n, &op.act };
                launch(fn_add2, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
                shapes[op.out] = s0;
            } else if (op.type == OP_SLICE_C) {
                int M = B * s0.H * s0.W;
                void* args[] = { &src0, &dst, &M, &s0.C, &op.c_start, &op.c_out };
                launch(fn_slice_c, (uint32_t)((op.c_out + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                shapes[op.out] = { s0.H, s0.W, op.c_out };
            }
        }
    }

    void execute_cached_graph(uint64_t gkey, int B, int H_in, int W_in, bool stem_preloaded = false, bool mbconv = false) {
        const auto body = [&] { mbconv ? run_mbconv(B, H_in, W_in) : run_graph_body(B, H_in, W_in, stem_preloaded); };
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                body();
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 64);  // batches of 1 to 32 photos in two sizes
                    tfcuda::graph_launch(ctx, gkey);
                } else {
                    body();
                }
            } else {
                body();
            }
        } else {
            body();
            warmed_graphs.insert(gkey);
        }
    }

    std::unordered_map<uint64_t, size_t> widest_cache;

    // Bytes that the memory of the card moves in one clock of a core: 2.5 on an L4, 10 on an A100.
    double memory_per_core = 0.0;
    void find_memory_speed() {
        int width = 0, memory = 0, clock = 0;  // bits, and kHz of the memory (two transfers each) and of the cores
        if (cudaDeviceGetAttribute(&width, cudaDevAttrGlobalMemoryBusWidth, ctx.device_id) != cudaSuccess ||
            cudaDeviceGetAttribute(&memory, cudaDevAttrMemoryClockRate, ctx.device_id) != cudaSuccess ||
            cudaDeviceGetAttribute(&clock, cudaDevAttrClockRate, ctx.device_id) != cudaSuccess || clock <= 0) return;
        memory_per_core = width / 8.0 * memory * 2.0 / clock / std::max(ctx.sm_count, 1);
    }

    // Images per pass that keep the largest activation in about 30% of L2, the fastest size on an L4 (48 MB) for ResNet and
    // ConvNeXt at 160 to 512 pixels. Larger passes send every activation through DRAM. Cards with less than 24 MB of L2
    // cannot hold one image, so they keep the large passes. So does a card with fast memory such as an A100, where the additional
    // launches cost more than the memory traffic they save.
    int l2_part(int B, size_t bytes_per_image) const {
        if (ctx.l2_bytes < (24 << 20) || memory_per_core > 5.0) return B;
        const double fit = std::max(0.3 * ctx.l2_bytes / (double)bytes_per_image, 1.0);
        const int passes = std::max(1, (int)(B / fit + 0.5));
        return (B + passes - 1) / passes;
    }

    int choose_microbatch(int B, int H_in, int W_in) {
        size_t& widest = widest_cache[((uint64_t)H_in << 32) | (uint32_t)W_in];
        if (!widest) plan_and_ensure(1, H_in, W_in, &widest);
        B = l2_part(B, widest);
        // Pointwise-heavy or implicit-3x3-MMA graphs don't allocate large 3x3 im2col scratch, so B=32 fits in 1 graph!
        if ((!has_heavy_im2col || fn_conv3x3_bn_mma != nullptr) && H_in * W_in <= 256 * 256) return std::min(B, 32);
        // Keep Winograd/im2col scratch VRAM-bounded (< 1 GiB) for large batches.
        if (B <= 16 && H_in * W_in <= 256 * 256) return B;
        if (H_in * W_in >= 320 * 320) return std::min(B, 8);
        return std::min(B, 16);
    }

    int forward(const float* x_nhwc, int B, int H_in, int W_in, float* out_ptr, int* out_h, int* out_w, int* out_c, double* out_ms) {
        if (B <= 0 || H_in <= 0 || W_in <= 0) { g_last_error = "invalid cnn input shape"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        int mb_max = choose_microbatch(B, H_in, W_in);
        alloc_failed = false;
        SlotShape out_sh = plan_and_ensure(mb_max, H_in, W_in);
        if (alloc_failed) { alloc_failed = false; g_last_error = "cnn cudaMalloc OOM"; return -1; }
        size_t in_sample_elems = (size_t)H_in * W_in * cfg.in_c;
        size_t out_sample_elems = (size_t)out_sh.H * out_sh.W * out_sh.C;
        ensure_pinned((size_t)mb_max * in_sample_elems * 4, (size_t)mb_max * out_sample_elems * 4);

        for (int b0 = 0; b0 < B; b0 += mb_max) {
            int cur_b = std::min(mb_max, B - b0);
            uint64_t gkey = ((uint64_t)cur_b << 32) ^ ((uint64_t)H_in << 16) ^ (uint64_t)W_in;
            size_t in_bytes = (size_t)cur_b * in_sample_elems * 4;
            size_t out_bytes = (size_t)cur_b * out_sample_elems * 4;
            const float* src_h = x_nhwc + (size_t)b0 * in_sample_elems;
            float* dst_h = out_ptr + (size_t)b0 * out_sample_elems;

            if (h_pin_in) {
                std::memcpy(h_pin_in, src_h, in_bytes);
                cudaMemcpyAsync(d_slots[0], h_pin_in, in_bytes, cudaMemcpyHostToDevice, ctx.stream);
            } else {
                cudaMemcpyAsync(d_slots[0], src_h, in_bytes, cudaMemcpyHostToDevice, ctx.stream);
            }
            execute_cached_graph(gkey, cur_b, H_in, W_in);
            if (h_pin_out) {
                cudaMemcpyAsync(h_pin_out, d_slots[cfg.out_slot], out_bytes, cudaMemcpyDeviceToHost, ctx.stream);
            } else {
                cudaMemcpyAsync(dst_h, d_slots[cfg.out_slot], out_bytes, cudaMemcpyDeviceToHost, ctx.stream);
            }
            if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
                lt_failed = false; g_last_error = "cnn forward failed"; return -1;
            }
            if (h_pin_out) std::memcpy(dst_h, h_pin_out, out_bytes);
        }
        if (out_h) *out_h = out_sh.H;
        if (out_w) *out_w = out_sh.W;
        if (out_c) *out_c = out_sh.C;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int forward_ptr(uint64_t in_ptr, size_t in_bytes, int B, int H_in, int W_in,
                    uint64_t out_ptr, size_t out_bytes, uint64_t stream_handle,
                    int* out_h, int* out_w, int* out_c, double* out_ms) {
        if (B <= 0 || H_in <= 0 || W_in <= 0) { g_last_error = "invalid cnn input shape"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        int mb_max = choose_microbatch(B, H_in, W_in);
        alloc_failed = false;
        const bool direct_stem = stem_direct_nchw && fn_im2col_nchw != nullptr;
        uint64_t gkey_max = ((uint64_t)(direct_stem ? 1 : 0) << 62) ^ ((uint64_t)mb_max << 32) ^ ((uint64_t)H_in << 16) ^ (uint64_t)W_in;
        SlotShape out_sh;
        auto it = out_shape_cache.find(gkey_max);
        if (it != out_shape_cache.end() && tfcuda::graph_has(ctx, gkey_max)) {
            out_sh = it->second;
        } else {
            out_sh = plan_and_ensure(mb_max, H_in, W_in);
            if (alloc_failed) { alloc_failed = false; g_last_error = "cnn cudaMalloc OOM"; return -1; }
            if (out_shape_cache.size() >= 64) out_shape_cache.clear();
            out_shape_cache[gkey_max] = out_sh;
        }
        size_t in_sample_bytes = (size_t)H_in * W_in * cfg.in_c * 4;
        size_t out_sample_bytes = (size_t)out_sh.H * out_sh.W * out_sh.C * 4;
        size_t need_in = (size_t)B * in_sample_bytes;
        size_t need_out = (size_t)B * out_sample_bytes;
        if (in_bytes < need_in || out_bytes < need_out) {
            g_last_error = "cnn forward_ptr buffer too small";
            return -1;
        }
        std::string verr;
        tfcuda::DeviceSpan in_sp, out_sp;
        if (!tfcuda::make_device_span((uintptr_t)in_ptr, need_in, 4, (uintptr_t)stream_handle, ctx.device_id, in_sp, verr)) {
            g_last_error = verr; return -1;
        }
        if (!tfcuda::make_device_span((uintptr_t)out_ptr, need_out, 4, (uintptr_t)stream_handle, ctx.device_id, out_sp, verr)) {
            g_last_error = verr; return -1;
        }

        cudaStream_t ext = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_handle));
        bool sync_ext = (ext != ctx.stream);
        if (sync_ext && ev_sync) {
            cudaEventRecord(ev_sync, ext);
            cudaStreamWaitEvent(ctx.stream, ev_sync, 0);
        }
        const char* in_base = static_cast<const char*>(in_sp.ptr);
        char* out_base = static_cast<char*>(out_sp.ptr);
        for (int b0 = 0; b0 < B; b0 += mb_max) {
            int cur_b = std::min(mb_max, B - b0);
            uint64_t gkey = ((uint64_t)cur_b << 32) ^ ((uint64_t)H_in << 16) ^ (uint64_t)W_in;
            cudaMemcpyAsync(d_slots[0], in_base + (size_t)b0 * in_sample_bytes,
                            (size_t)cur_b * in_sample_bytes, cudaMemcpyDeviceToDevice, ctx.stream);
            execute_cached_graph(gkey, cur_b, H_in, W_in);
            cudaMemcpyAsync(out_base + (size_t)b0 * out_sample_bytes, d_slots[cfg.out_slot],
                            (size_t)cur_b * out_sample_bytes, cudaMemcpyDeviceToDevice, ctx.stream);
        }
        if (stream_handle != 0) {
            if (sync_ext && ev_sync) {
                cudaEventRecord(ev_sync, ctx.stream);
                cudaStreamWaitEvent(ext, ev_sync, 0);
            }
            if (ctx.call_error != cudaSuccess || lt_failed) {
                ctx.call_error = cudaSuccess; lt_failed = false;
                g_last_error = "cnn forward_ptr failed"; return -1;
            }
        } else {
            if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
                lt_failed = false; g_last_error = "cnn forward_ptr failed"; return -1;
            }
        }
        if (out_h) *out_h = out_sh.H;
        if (out_w) *out_w = out_sh.W;
        if (out_c) *out_c = out_sh.C;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int forward_nchw_ptr(
        uint64_t in_ptr, size_t in_bytes, int in_is_f16, int B, int H_in, int W_in,
        uint64_t out_ptr, size_t out_bytes, int out_is_f16, uint64_t stream_handle,
        int* out_h, int* out_w, int* out_c, double* out_ms)
    {
        if (B <= 0 || H_in <= 0 || W_in <= 0) { g_last_error = "invalid cnn input shape"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        int mb_max = std::min(B, 32);
        const bool mbconv = prepare_mbconv(mb_max, H_in, W_in) && (B % mb_max == 0 || prepare_mbconv(B % mb_max, H_in, W_in));
        if (!mbconv) mb_max = choose_microbatch(B, H_in, W_in);
        alloc_failed = false;
        const bool direct_stem = stem_direct_nchw && fn_im2col_nchw != nullptr;
        const uint64_t kind = ((uint64_t)(direct_stem ? 1 : 0) << 62) ^ ((uint64_t)(mbconv ? 1 : 0) << 61);
        uint64_t gkey_max = kind ^ ((uint64_t)mb_max << 32) ^ ((uint64_t)H_in << 16) ^ (uint64_t)W_in;
        SlotShape out_sh;
        auto it = out_shape_cache.find(gkey_max);
        if (mbconv) {
            out_sh = { 1, 1, mb_linear.c_out };
        } else if (it != out_shape_cache.end() && tfcuda::graph_has(ctx, gkey_max)) {
            out_sh = it->second;
        } else {
            out_sh = plan_and_ensure(mb_max, H_in, W_in);
            if (alloc_failed) { alloc_failed = false; g_last_error = "cnn cudaMalloc OOM"; return -1; }
            if (out_shape_cache.size() >= 64) out_shape_cache.clear();
            out_shape_cache[gkey_max] = out_sh;
        }
        size_t in_elem_sz = in_is_f16 ? 2u : 4u;
        size_t out_elem_sz = out_is_f16 ? 2u : 4u;
        size_t in_sample_bytes = (size_t)cfg.in_c * H_in * W_in * in_elem_sz;
        size_t out_sample_elems = (size_t)out_sh.H * out_sh.W * out_sh.C;
        size_t out_sample_bytes = out_sample_elems * out_elem_sz;
        size_t need_in = (size_t)B * in_sample_bytes;
        size_t need_out = (size_t)B * out_sample_bytes;
        if (in_bytes < need_in || out_bytes < need_out) {
            g_last_error = "cnn forward_nchw_ptr buffer too small";
            return -1;
        }
        std::string verr;
        tfcuda::DeviceSpan in_sp, out_sp;
        if (!tfcuda::make_device_span((uintptr_t)in_ptr, need_in, in_elem_sz, (uintptr_t)stream_handle, ctx.device_id, in_sp, verr)) {
            g_last_error = verr; return -1;
        }
        if (!tfcuda::make_device_span((uintptr_t)out_ptr, need_out, out_elem_sz, (uintptr_t)stream_handle, ctx.device_id, out_sp, verr)) {
            g_last_error = verr; return -1;
        }

        cudaStream_t ext = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_handle));
        bool all_graphed = true;
        for (int b0 = 0; b0 < B; b0 += mb_max) {
            int cur_b = std::min(mb_max, B - b0);
            uint64_t gkey = kind ^ ((uint64_t)cur_b << 32) ^ ((uint64_t)H_in << 16) ^ (uint64_t)W_in;
            if (!tfcuda::graph_has(ctx, gkey)) { all_graphed = false; break; }
        }
        cudaStream_t saved_stream = ctx.stream;
        bool sync_ext = !all_graphed && (ext != ctx.stream);
        if (all_graphed) {
            ctx.stream = ext;
        } else if (sync_ext && ev_sync) {
            cudaEventRecord(ev_sync, ext);
            cudaStreamWaitEvent(ctx.stream, ev_sync, 0);
        }
        const char* in_base = static_cast<const char*>(in_sp.ptr);
        char* out_base = static_cast<char*>(out_sp.ptr);
        for (int b0 = 0; b0 < B; b0 += mb_max) {
            int cur_b = std::min(mb_max, B - b0);
            uint64_t gkey = kind ^ ((uint64_t)cur_b << 32) ^ ((uint64_t)H_in << 16) ^ (uint64_t)W_in;
            const void* src_chunk = in_base + (size_t)b0 * in_sample_bytes;
            if (mbconv) {
                mb.run_stem(ctx, src_chunk, in_is_f16 != 0, cur_b, H_in, W_in);
            } else if (direct_stem) {
                const auto& op0 = cfg.ops[0];
                int Ho = 0, Wo = 0, ph0 = 0, pw0 = 0;
                resolve_conv_hw_pad(op0, H_in, W_in, Ho, Wo, ph0, pw0);
                int M0 = cur_b * Ho * Wo;
                int K0 = op0.kh * op0.kw * cfg.in_c;
                CnnIm2ColParams ip { cur_b, H_in, W_in, cfg.in_c, Ho, Wo, op0.kh, op0.kw, op0.sh, op0.sw, ph0, pw0, op0.dh, op0.dw };
                if (fn_im2col_nchw_stem7 && cfg.in_c == 3 && op0.kh == 7 && op0.kw == 7 &&
                    op0.sh == 2 && op0.sw == 2 && ph0 == 3 && pw0 == 3 && !op0.same_pad && op0.dh == 1 && op0.dw == 1) {
                    int k_stride = (d_stem_w_k152 != nullptr && op0.fuse_maxpool3x3_s2) ? 152 : 147;
                    void* ia[] = { &src_chunk, &d_col, &cur_b, &H_in, &W_in, &Ho, &Wo, &in_is_f16, &k_stride };
                    launch(fn_im2col_nchw_stem7, (uint32_t)((Wo + 15) >> 4), (uint32_t)((Ho + 3) >> 2), (uint32_t)cur_b, 256, 1, 1, ia);
                } else {
                    void* ia[] = { &src_chunk, &d_col, &ip, &in_is_f16 };
                    launch(fn_im2col_nchw, (uint32_t)((K0 + 31) / 32), clamp_gy((M0 + 7) / 8), 1, 32, 8, 1, ia);
                }
            } else {
                int M_in = cur_b * H_in * W_in;
                void* ca[] = { &src_chunk, &d_slots[0], &cur_b, &cfg.in_c, &H_in, &W_in, &in_is_f16 };
                launch(fn_nchw_to_nhwc, (uint32_t)((cfg.in_c + 31) / 32), clamp_gy((M_in + 7) / 8), 1, 32, 8, 1, ca);
            }
            execute_cached_graph(gkey, cur_b, H_in, W_in, direct_stem, mbconv);
            void* result = mbconv ? mb_logits : d_slots[cfg.out_slot];
            void* dst_chunk = out_base + (size_t)b0 * out_sample_bytes;
            if (cfg.out_is_spatial) {
                int M_out = cur_b * out_sh.H * out_sh.W;
                void* oa[] = { &result, &dst_chunk, &cur_b, &out_sh.H, &out_sh.W, &out_sh.C, &out_is_f16 };
                launch(fn_nhwc_to_nchw_out, (uint32_t)((out_sh.C + 31) / 32), clamp_gy((M_out + 7) / 8), 1, 32, 8, 1, oa);
            } else if (out_is_f16) {
                size_t total = (size_t)cur_b * out_sample_elems;
                uint32_t gx = (uint32_t)std::min<size_t>((total + 255) / 256, 65535);
                void* oa[] = { &result, &dst_chunk, &total };
                launch(fn_f32_to_f16_flat, gx, 1, 1, 256, 1, 1, oa);
            } else {
                cudaMemcpyAsync(dst_chunk, result, (size_t)cur_b * out_sample_bytes,
                                cudaMemcpyDeviceToDevice, ctx.stream);
            }
        }
        if (all_graphed) {
            ctx.stream = saved_stream;
        } else if (sync_ext && ev_sync) {
            cudaEventRecord(ev_sync, ctx.stream);
            cudaStreamWaitEvent(ext, ev_sync, 0);
        }
        if (ctx.call_error != cudaSuccess || lt_failed) {
            ctx.call_error = cudaSuccess; lt_failed = false;
            g_last_error = "cnn forward_nchw_ptr failed"; return -1;
        }
        if (out_h) *out_h = out_sh.H;
        if (out_w) *out_w = out_sh.W;
        if (out_c) *out_c = out_sh.C;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~CnnCudaEngine() {
        for (void*& p : d_slots) free_dev(p);
        for (auto& kv : wino_weights) free_dev(kv.second);
        for (auto& kv : dw7_weights) free_dev(kv.second);
        for (auto& op : cfg.ops) free_dev(op.d_b0_f16);
        free_dev(d_ones); free_dev(d_stem_w_k152); free_dev(mb_logits); mb.release();
        free_dev(d_col); free_dev(d_tmp_f32); free_dev(d_se_a); free_dev(d_se_b); free_dev(even.parts);
        if (h_pin_in) { cudaFreeHost(h_pin_in); h_pin_in = nullptr; }
        if (h_pin_out) { cudaFreeHost(h_pin_out); h_pin_out = nullptr; }
        if (ev_sync) { cudaEventDestroy(ev_sync); ev_sync = nullptr; }
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_cnn_last_error() { return g_last_error.c_str(); }
void tf_cnn_destroy(void* h) { if (h) delete static_cast<CnnCudaEngine*>(h); }

void* tf_cnn_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_cnn_cuda.cuh", "cnn");
    if (resolved.empty()) { g_last_error = "Cannot find tf_cnn_cuda.cuh"; return nullptr; }
    auto* eng = new CnnCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    std::string tfw_s(tfw_path);
    if (!parse_cnn_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_cnn_cuda", src, {}, false, nullptr, tfcuda::kProgramParts);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (cudaEventCreateWithFlags(&eng->ev_sync, cudaEventDisableTiming) != cudaSuccess) {
        g_last_error = "cnn cudaEventCreateWithFlags failed";
        delete eng;
        return nullptr;
    }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_im2col             = gf("cnn_im2col_f32_to_f16");
    eng->fn_im2col_v4          = gf("cnn_im2col_vec4_f32_to_f16");
    eng->fn_im2col_f16_v4      = gf("cnn_im2col_vec4_f16_to_f16");
    eng->fn_im2col_f16_v8      = gf("cnn_im2col_vec8_f16_to_f16");
    eng->fn_im2col_nchw        = gf("cnn_im2col_nchw_f16");
    eng->fn_im2col_nchw_stem7  = gf("cnn_im2col_nchw_stem7x7_s2_f16");
    eng->fn_conv1x1_bn_mma        = tfcuda::find_kernel(eng->ctx, eng->mod, "cnn_conv1x1_bn_mma_f16");
    eng->fn_conv1x1_bn_mma_128x64 = tfcuda::find_kernel(eng->ctx, eng->mod, "cnn_conv1x1_bn_mma_128x64_f16");
    eng->fn_conv3x3_bn_mma        = tfcuda::find_kernel(eng->ctx, eng->mod, "cnn_conv3x3_bn_mma_f16");
    eng->fn_conv3x3_bn_mma_64     = tfcuda::find_kernel(eng->ctx, eng->mod, "cnn_conv3x3_bn_mma_64x64_f16");
    eng->fn_dwconv             = gf("cnn_dwconv2d_f32");
    eng->fn_dwconv_v4          = gf("cnn_dwconv2d_vec4_f32");
    eng->fn_dwconv_7x7_v4      = gf("cnn_dwconv2d_7x7_vec4_f32");
    eng->fn_dwconv7x7_ln_f16   = gf("cnn_dwconv7x7_ln_f16");
    eng->fn_bias_act_res       = gf("cnn_bias_act_res_f32");
    eng->fn_bias_act_res_v4    = gf("cnn_bias_act_res_vec4_f32");
    eng->fn_bias_act_res_flat4 = gf("cnn_bias_act_res_flat4_f32");
    eng->fn_bias_res_act_v4    = gf("cnn_bias_res_act_vec4_f32");
    eng->fn_bias_res_act_flat4 = gf("cnn_bias_res_act_flat4_f32");
    eng->fn_scale_bias_act_res       = gf("cnn_scale_bias_act_res_f32");
    eng->fn_scale_bias_act_res_flat4 = gf("cnn_scale_bias_act_res_flat4_f32");
    eng->fn_scale_bias_act_res_vec8_f16 = gf("cnn_scale_bias_act_res_vec8_f16");
    // Measured on an A10G only, so a card with fast tensor cores keeps the library. TF_CNN_TILES=0 or 1 decides for a comparison.
    const char* tiles = getenv("TF_CNN_TILES");
    bool has_bn = false;
    for (const auto& op : eng->cfg.ops) has_bn |= op.type == OP_CONV2D && op.bn_scale != 0;
    if (has_bn && eng->ctx.sm_arch >= 80) {
        const std::string path = tfcuda::resolve_shader_path("tf_vit_cuda.cuh", "vit");
        if (!path.empty()) tfeven::load(eng->ctx, tfcuda::read_text_file_str(path), 0, eng->even);
        eng->use_tiles = eng->even.parts && (tiles ? tiles[0] != '0' : eng->even.slow_mma);
    }
    eng->fn_bn_relu_maxpool3x3_s2_f16 = gf("cnn_bn_relu_maxpool3x3_s2_f16");
    eng->fn_gap_f16_to_f32     = gf("cnn_global_avg_pool_f16_to_f32");
    eng->fn_gelu_inplace_vec8  = gf("cnn_gelu_inplace_vec8_f16");
    eng->fn_f32_to_f16         = gf("cnn_f32_to_f16");
    eng->fn_f32_to_f16_flat    = gf("cnn_f32_to_f16_flat");
    eng->fn_nchw_to_nhwc       = gf("cnn_nchw_to_nhwc_f32");
    eng->fn_nhwc_to_nchw_out   = gf("cnn_nhwc_to_nchw_out");
    eng->fn_gemv_f16        = gf("cnn_gemv_f16_f16");
    eng->fn_gemv_f32        = gf("cnn_gemv_f16_f32");
    eng->fn_wino_w          = gf("cnn_wino2x2_weights_f16");
    eng->fn_wino_in         = gf("cnn_wino2x2_in_vec4_f32_to_f16");
    eng->fn_wino_out        = gf("cnn_wino2x2_out_vec4_f16_to_f32");
    eng->fn_wino_out_f32    = gf("cnn_wino2x2_out_f32m_vec4");
    eng->fn_ln              = gf("cnn_layernorm_f32");
    eng->fn_ln_narrow       = gf("cnn_layernorm_narrow_f32");
    eng->fn_gn              = gf("cnn_groupnorm_act_f32");
    eng->fn_gap             = gf("cnn_global_avg_pool_f32");
    eng->fn_gap_ln_f16      = gf("cnn_gap_ln_f16");
    eng->fn_se_scale        = gf("cnn_se_scale_f32");
    eng->fn_pool            = gf("cnn_pool2d_f32");
    eng->fn_upsample        = gf("cnn_upsample2d_f32");
    eng->fn_upsample_v4     = gf("cnn_upsample2d_vec4_f32");
    eng->fn_concat2         = gf("cnn_concat2_f32");
    eng->fn_add2            = gf("cnn_add2_f32");
    eng->fn_slice_c         = gf("cnn_slice_c_f32");
    eng->fn_slice_bias      = gf("cnn_slice_bias_act_f32");
    eng->find_mbconv();
    // Graph fusion pass: fuse OP_CONV2D(act=0, in1=-1, gamma=0) + OP_ADD2 -> fused Conv+Bias+Res+Act!
    // Eliminates ResNet bottleneck cnn_add2_f32 (33.7% of ResNet-50 GPU time at B=8/16!).
    {
        auto& ops = eng->cfg.ops;
        std::vector<CnnOp> fused;
        fused.reserve(ops.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            if (i + 1 < ops.size() &&
                ops[i].type == OP_CONV2D && ops[i].act == 0 && ops[i].in1 < 0 && ops[i].gamma == 0 &&
                (ops[i].c_out & 3) == 0 && (ops[i].c_out_pad & 3) == 0 &&
                ops[i + 1].type == OP_ADD2 &&
                (ops[i + 1].in0 == ops[i].out || ops[i + 1].in1 == ops[i].out)) {
                int tmp_slot = ops[i].out;
                int other_slot = (ops[i + 1].in0 == tmp_slot) ? ops[i + 1].in1 : ops[i + 1].in0;
                // Check if tmp_slot is dead after ops[i+1] (not read before being overwritten and not out_slot)
                bool dead = (ops[i + 1].out == tmp_slot) || (tmp_slot != eng->cfg.out_slot);
                if (dead && ops[i + 1].out != tmp_slot) {
                    for (size_t j = i + 2; j < ops.size(); ++j) {
                        if (ops[j].in0 == tmp_slot || ops[j].in1 == tmp_slot) { dead = false; break; }
                        if (ops[j].out == tmp_slot) break;
                    }
                }
                if (dead && other_slot != tmp_slot) {
                    CnnOp fo = ops[i];
                    fo.in1 = other_slot;
                    fo.out = ops[i + 1].out;
                    fo.act = ops[i + 1].act;
                    fo.post_res_act = 1;
                    fused.push_back(fo);
                    ++i; // skip OP_ADD2
                    continue;
                }
            }
            fused.push_back(ops[i]);
        }
        ops.swap(fused);
    }
    eng->find_memory_speed();
    eng->find_bottlenecks();
    // Pre-transform eligible 3x3 stride-1 pad-1 conv weights to Winograd F(2x2, 3x3) FP16!
    {
        std::vector<int> ch((size_t)std::max(eng->cfg.num_slots, 1), 0);
        ch[0] = eng->cfg.in_c;
        for (const auto& op : eng->cfg.ops) {
            int ci = ch[op.in0];
            if (op.type == OP_CONV2D) {
                // Winograd F(2x2, 3x3) FP16 filter transform U = G @ W_fp16 @ G^T rounds already-FP16 weights a
                // second time, pushing ResNet-50 50-input IEEE FP32 mean error above stock FP16 on all 4 distributions
                // (1.014x-1.055x, 49/50 worse on randn B=32) for only 1.0%-2.4% latency savings. Keep direct im2col+GEMM.
                (void)ci;
                ch[op.out] = op.c_out;
            } else if (op.type == OP_DWCONV2D) {
                if (op.kh == 7 && op.kw == 7 && op.sh == 1 && op.sw == 1 && op.ph == 3 && op.pw == 3 && (ci & 3) == 0) {
                    eng->transpose_dw7(op.w0, ci);
                }
                ch[op.out] = ci;
            } else if (op.type == OP_CONCAT2) {
                ch[op.out] = ci + ch[op.in1];
            } else if (op.type == OP_LINEAR || op.type == OP_SLICE_C) {
                ch[op.out] = op.c_out;
            } else {
                ch[op.out] = ci;
            }
        }
        // FP16 intermediate handoff pass: eliminate redundant FP32<->FP16 round-trips between
        // LayerNorm -> 1x1 Conv2d and Conv2d -> Conv2d (ConvNeXt MLP & ResNet bottleneck paths).
        auto slot_dead_after = [&](size_t idx, int slot) -> bool {
            for (size_t j = idx + 1; j < eng->cfg.ops.size(); ++j) {
                if (eng->cfg.ops[j].in0 == slot || eng->cfg.ops[j].in1 == slot) return false;
                if (eng->cfg.ops[j].out == slot) return true;
            }
            return slot != eng->cfg.out_slot;
        };
        auto& ops = eng->cfg.ops;
        // Redirect in-place 1x1 convs (e.g. ResNet shortcut projections where in0 == out) to a fresh slot so
        // fused 1x1 MMA kernels run race-free without im2col/d_tmp fallback!
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].type == OP_CONV2D && ops[i].kh == 1 && ops[i].kw == 1 &&
                ops[i].bn_scale != 0 && ops[i].in0 == ops[i].out && ops[i].in1 != ops[i].out) {
                int old_s = ops[i].out;
                int new_s = eng->cfg.num_slots++;
                ops[i].out = new_s;
                bool overwritten = false;
                for (size_t j = i + 1; j < ops.size(); ++j) {
                    if (ops[j].in0 == old_s) ops[j].in0 = new_s;
                    if (ops[j].in1 == old_s) ops[j].in1 = new_s;
                    if (ops[j].out == old_s) { overwritten = true; break; }
                }
                if (!overwritten && eng->cfg.out_slot == old_s) eng->cfg.out_slot = new_s;
            }
        }
        // ResNet stem + MaxPool fusion: fuse OP_CONV2D(7x7 s=2 p=3 C_in=3 bn_scale!=0 C_out%8==0) + OP_POOL2D(3x3 s=2 p=1 max)!
        // Also pads stem weights K=147 -> 152 (align8) so cuBLASLt uses Ampere s16816_align8 instead of Turing align1!
        if (ops.size() >= 2 && eng->fn_bn_relu_maxpool3x3_s2_f16 &&
            ops[0].type == OP_CONV2D && ops[0].in0 == 0 && ops[0].in1 < 0 && ops[0].gamma == 0 &&
            ops[0].bn_scale != 0 && eng->cfg.in_c == 3 &&
            ops[0].kh == 7 && ops[0].kw == 7 && ops[0].sh == 2 && ops[0].sw == 2 &&
            ops[0].ph == 3 && ops[0].pw == 3 && ops[0].dh == 1 && ops[0].dw == 1 &&
            ops[0].c_out == ops[0].c_out_pad && (ops[0].c_out & 7) == 0 &&
            ops[1].type == OP_POOL2D && ops[1].in0 == ops[0].out &&
            ops[1].kh == 3 && ops[1].kw == 3 && ops[1].sh == 2 && ops[1].sw == 2 &&
            ops[1].ph == 1 && ops[1].pw == 1 && ops[1].mode == 0 &&
            slot_dead_after(1, ops[0].out)) {
            ops[0].out = ops[1].out;
            ops[0].fuse_maxpool3x3_s2 = 1;
            ops.erase(ops.begin() + 1);
            // Build padded [Co, 152] FP16 stem weights on device (5 trailing zeros per row)
            const int co = ops[0].c_out;
            std::vector<uint16_t> h_in((size_t)co * 147), h_pad((size_t)co * 152, 0);
            if (cudaMemcpy(h_in.data(), eng->wptr(ops[0].w0), (size_t)co * 147 * 2, cudaMemcpyDeviceToHost) == cudaSuccess) {
                for (int r = 0; r < co; ++r) {
                    std::memcpy(&h_pad[(size_t)r * 152], &h_in[(size_t)r * 147], 147 * 2);
                }
                void* d_p = nullptr;
                if (cudaMalloc(&d_p, (size_t)co * 152 * 2) == cudaSuccess) {
                    if (tfcuda::upload(eng->ctx, d_p, h_pad.data(), (size_t)co * 152 * 2) == cudaSuccess) {
                        eng->d_stem_w_k152 = d_p;
                    } else {
                        free_dev(d_p);
                    }
                }
            }
        }
        // Full-chain FP16 activation/residual promotion for BN-conv networks (ResNet-50, EfficientNetV2 EdgeResidual):
        // Keeps DWConv/SE in FP32 so EfficientNetV2 keeps 0.35x-of-stock D2 precision & 1.4x B=1 speed.
        // Per-op aliasing check (in1 == out && !in1_f16) keeps basic-block in-place FP32 residuals 100% race-free.
        if (eng->fn_scale_bias_act_res_vec8_f16 && eng->fn_gap_f16_to_f32) {
            std::vector<int> ch_p((size_t)std::max(eng->cfg.num_slots, 1), 0);
            ch_p[0] = eng->cfg.in_c;
            for (size_t i = 0; i < ops.size(); ++i) {
                auto& a = ops[i];
                const int ci_a = ch_p[a.in0];
                const int co_a = (a.type == OP_CONV2D || a.type == OP_LINEAR || a.type == OP_SLICE_C)
                    ? a.c_out : ((a.type == OP_CONCAT2) ? (ci_a + ch_p[a.in1]) : ci_a);
                ch_p[a.out] = co_a;
                if (a.out == eng->cfg.out_slot) continue;
                if (a.type != OP_CONV2D || a.bn_scale == 0 || a.gamma != 0 ||
                    a.c_out != a.c_out_pad || (a.c_out & 7) != 0) continue;
                if (a.in1 >= 0 && a.in1 == a.out && !a.in1_f16) continue;
                int slot = a.out;
                bool ok = true;
                std::vector<std::pair<size_t, int>> readers; // (op_idx, mask: 1=in0, 2=in1)
                for (size_t j = i + 1; j < ops.size(); ++j) {
                    const auto& b = ops[j];
                    int m = (b.in0 == slot ? 1 : 0) | (b.in1 == slot ? 2 : 0);
                    if (m) {
                        bool b_ok = false;
                        if (b.type == OP_CONV2D && (b.bn_scale != 0 || (eng->d_ones && m == 1)) && b.gamma == 0 &&
                            b.c_out == b.c_out_pad && (b.c_out & 7) == 0 &&
                            ((b.kh == 1 && b.kw == 1) || eng->fn_im2col_f16_v4 != nullptr)) {
                            b_ok = true;
                        } else if (b.type == OP_GAP && m == 1 && (co_a & 7) == 0) {
                            b_ok = true;
                        }
                        if (!b_ok) { ok = false; break; }
                        readers.push_back({j, m});
                    }
                    if (b.out == slot) break;
                }
                if (ok && !readers.empty()) {
                    a.out_f16 = 1;
                    for (auto [j, m] : readers) {
                        if (m & 1) ops[j].in_f16 = 1;
                        if (m & 2) ops[j].in1_f16 = 1;
                    }
                }
            }
        }
        for (size_t i = 0; i + 1 < ops.size(); ++i) {
            auto& a = ops[i];
            // Find the sole consumer of a.out (handles ResNet downsampled blocks where shortcut sits between c1 and c2!)
            size_t j = i + 1;
            while (j < ops.size() && ops[j].in0 != a.out && ops[j].in1 != a.out && ops[j].out != a.out) {
                ++j;
            }
            if (j >= ops.size()) continue;
            auto& b = ops[j];
            if (b.type == OP_LINEAR && a.type == OP_LAYERNORM && b.in0 == a.out && b.in0 != b.out && slot_dead_after(j, a.out)) {
                a.out_f16 = 1;
                b.in_f16 = 1;
                continue;
            }
            if (b.type != OP_CONV2D || b.in0 != a.out || b.in1 == a.out) continue;
            if (!slot_dead_after(j, a.out)) continue;
            bool b_is_1x1 = (b.kh == 1 && b.kw == 1 && b.sh == 1 && b.sw == 1 && b.ph == 0 && b.pw == 0);
            bool b_is_wino = (b.kh == 3 && b.kw == 3 && b.sh == 1 && b.sw == 1 && b.ph == 1 && b.pw == 1 &&
                              b.dh == 1 && b.dw == 1 && eng->wino_weights.count(b.w0) > 0);
            if (a.type == OP_LAYERNORM && b_is_1x1) {
                a.out_f16 = 1;
                b.in_f16 = 1;
            } else if (a.type == OP_CONV2D && !a.post_res_act && a.in1 < 0 && a.gamma == 0 &&
                       a.c_out == a.c_out_pad && (a.c_out & 3) == 0 &&
                       !b_is_wino && (b_is_1x1 || (eng->fn_im2col_f16_v4 != nullptr))) {
                bool a_is_wino = (eng->wino_weights.count(a.w0) > 0);
                if (a_is_wino && !eng->fn_wino_out_f32) continue;
                a.out_f16 = 1;
                b.in_f16 = 1;
                if (!a_is_wino && a.bn_scale == 0 && a.b0 != 0 && (a.act == 0 || a.act == 1 || a.act == 3)) {
                    void* d_b16 = nullptr;
                    if (cudaMalloc(&d_b16, (size_t)a.c_out * 2) == cudaSuccess) {
                        const void* b_src = eng->wptr(a.b0);
                        size_t n_b = (size_t)a.c_out;
                        void* ba[] = { &b_src, &d_b16, &n_b };
                        eng->launch(eng->fn_f32_to_f16_flat, (uint32_t)((n_b + 255) / 256), 1, 1, 256, 1, 1, ba);
                        a.d_b0_f16 = d_b16;
                    }
                }
            }
        }
        // ConvNeXt graph fusion: fuse OP_DWCONV2D(7x7, s=1, p=3, act=0, C<=768) + OP_LAYERNORM(out_f16=1) -> OP_DWCONV7X7_LN!
        if (eng->fn_dwconv7x7_ln_f16) {
            std::vector<CnnOp> fused_dw;
            fused_dw.reserve(ops.size());
            for (size_t i = 0; i < ops.size(); ++i) {
                if (i + 1 < ops.size() &&
                    ops[i].type == OP_DWCONV2D && ops[i].kh == 7 && ops[i].kw == 7 &&
                    ops[i].sh == 1 && ops[i].sw == 1 && ops[i].ph == 3 && ops[i].pw == 3 &&
                    ops[i].act == 0 && ops[i].c_out <= 768 && (ops[i].c_out & 3) == 0 &&
                    eng->dw7_weights.count(ops[i].w0) > 0 &&
                    ops[i + 1].type == OP_LAYERNORM && ops[i + 1].in0 == ops[i].out && ops[i + 1].out_f16 == 1 &&
                    slot_dead_after(i + 1, ops[i].out)) {
                    CnnOp fo = ops[i];
                    fo.type = OP_DWCONV7X7_LN;
                    fo.out = ops[i + 1].out;
                    fo.out_f16 = 1;
                    fo.w1 = ops[i + 1].w0;
                    fo.b1 = ops[i + 1].b0;
                    fo.eps = ops[i + 1].eps;
                    fused_dw.push_back(fo);
                    ++i;
                    continue;
                }
                fused_dw.push_back(ops[i]);
            }
            ops.swap(fused_dw);
        }
        // ConvNeXt head fusion: fuse OP_GAP + OP_LAYERNORM(out_f16=1) -> OP_GAP_LN!
        if (eng->fn_gap_ln_f16) {
            std::vector<int> ch2((size_t)std::max(eng->cfg.num_slots, 1), 0);
            ch2[0] = eng->cfg.in_c;
            std::vector<CnnOp> fused_gl;
            fused_gl.reserve(ops.size());
            for (size_t i = 0; i < ops.size(); ++i) {
                int ci = ch2[ops[i].in0];
                int co = (ops[i].type == OP_CONV2D || ops[i].type == OP_LINEAR || ops[i].type == OP_SLICE_C)
                    ? ops[i].c_out : ((ops[i].type == OP_CONCAT2) ? (ci + ch2[ops[i].in1]) : ci);
                if (i + 1 < ops.size() &&
                    ops[i].type == OP_GAP && co > 0 && co <= 1024 && (co & 3) == 0 &&
                    ops[i + 1].type == OP_LAYERNORM && ops[i + 1].in0 == ops[i].out && ops[i + 1].out_f16 == 1 &&
                    slot_dead_after(i + 1, ops[i].out)) {
                    CnnOp fo = ops[i + 1];
                    fo.type = OP_GAP_LN;
                    fo.in0 = ops[i].in0;
                    fo.out_f16 = 1;
                    fused_gl.push_back(fo);
                    ch2[fo.out] = co;
                    ++i;
                    continue;
                }
                fused_gl.push_back(ops[i]);
                ch2[ops[i].out] = co;
            }
            ops.swap(fused_gl);
        }
        // Direct NCHW->im2col stem eligibility & heavy-im2col microbatch detection.
        // Note: ops[0].out == 0 (after stem+maxpool fusion) means slot 0's input image is immediately overwritten, so direct_stem is safe!
        if (!ops.empty() && ops[0].type == OP_CONV2D && ops[0].in0 == 0 &&
            !(ops[0].kh == 1 && ops[0].kw == 1 && ops[0].sh == 1 && ops[0].sw == 1 && ops[0].ph == 0 && ops[0].pw == 0) &&
            (ops[0].out == 0 || slot_dead_after(0, 0))) {
            eng->stem_direct_nchw = true;
        }
        for (const auto& op : ops) {
            if (op.type == OP_CONV2D && (op.kh > 1 || op.kw > 1) && op.c_in >= 64) {
                eng->has_heavy_im2col = true;
                break;
            }
        }
        (void)tfcuda::synchronize(eng->ctx);
    }
    return (void*)eng;
}

int tf_cnn_forward_f32(void* h, const float* x_nhwc, int B, int H, int W, float* out, int* oh, int* ow, int* oc, double* ms) {
    if (!h || !x_nhwc || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<CnnCudaEngine*>(h), g_last_error, -1)
    return static_cast<CnnCudaEngine*>(h)->forward(x_nhwc, B, H, W, out, oh, ow, oc, ms);
}

int tf_cnn_forward_f32_ptr(
    void* h, uint64_t in_ptr, size_t in_bytes, int B, int H, int W,
    uint64_t out_ptr, size_t out_bytes, uint64_t stream_handle,
    int* oh, int* ow, int* oc, double* ms)
{
    if (!h || !in_ptr || !out_ptr) return -1;
    TFCUDA_GUARD_CALL(static_cast<CnnCudaEngine*>(h), g_last_error, -1)
    return static_cast<CnnCudaEngine*>(h)->forward_ptr(
        in_ptr, in_bytes, B, H, W, out_ptr, out_bytes, stream_handle, oh, ow, oc, ms);
}

int tf_cnn_forward_nchw_ptr(
    void* h, uint64_t in_ptr, size_t in_bytes, int in_is_f16, int B, int H, int W,
    uint64_t out_ptr, size_t out_bytes, int out_is_f16, uint64_t stream_handle,
    int* oh, int* ow, int* oc, double* ms)
{
    if (!h || !in_ptr || !out_ptr) return -1;
    TFCUDA_GUARD_CALL(static_cast<CnnCudaEngine*>(h), g_last_error, -1)
    return static_cast<CnnCudaEngine*>(h)->forward_nchw_ptr(
        in_ptr, in_bytes, in_is_f16, B, H, W, out_ptr, out_bytes, out_is_f16,
        stream_handle, oh, ow, oc, ms);
}

} // extern "C"