// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Swin Transformer & SegFormer Engine (tf_swin_segformer_engine.cpp)
// Covers Package 14:
//   - mode 0 (SWIN):      Config-driven Swin-T/S/B/L (pad + cyclic-roll shifted-window 2D-RPB MHSA + patch merging)
//   - mode 1 (SEGFORMER): Config-driven SegFormer B0-B5 (Overlapped Patch + SRA + Mix-FFN DWConv3x3 + All-MLP Head)

#include "tf_cuda_core.h"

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

struct SwinWinParams {
    int B, H, W, Hp, Wp, C, ws, shift;
};
struct SwinFoldHeadParams {
    int B, H, W, C;
    int h[4], w[4];
};

constexpr int MODE_SWIN      = 0;
constexpr int MODE_SEGFORMER = 1;

struct SwinBlockOffs {
    int shift = 0;
    uint64_t ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, rpb = 0, mask = 0, proj_w = 0, proj_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
    void* d_qkv_b_f16 = nullptr;
    void* d_fc1_b_f16 = nullptr;
};

struct SwinStageCfg {
    int dim = 96, depth = 2, heads = 3, mlp_dim = 384, win_size = 7, has_merge = 1;
    std::vector<SwinBlockOffs> blocks;
    uint64_t m_ln_w = 0, m_ln_b = 0, m_fc_w = 0;
};

struct SegBlockOffs {
    uint64_t ln1_w = 0, ln1_b = 0, q_w = 0, q_b = 0, k_w = 0, k_b = 0, v_w = 0, v_b = 0, o_w = 0, o_b = 0;
    uint64_t sr_w = 0, sr_b = 0, sr_ln_w = 0, sr_ln_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, dw_w = 0, dw_b = 0, fc2_w = 0, fc2_b = 0;
};

struct SegStageCfg {
    int c_in = 3, dim = 64, depth = 2, heads = 1, mlp_dim = 256, sr_ratio = 8;
    int pk = 7, ps = 4, pp = 3;
    uint64_t pe_w = 0, pe_b = 0, pe_ln_w = 0, pe_ln_b = 0, fin_ln_w = 0, fin_ln_b = 0;
    uint64_t fold_w = 0;
    std::vector<SegBlockOffs> blocks;
};

struct SwinSegConfig {
    int mode = MODE_SWIN;
    int in_c = 3;
    int patch_size = 4;
    int is_classifier = 1;
    int num_classes = 1000, num_classes_pad = 1000;
    int dec_dim = 256;
    float ln_eps = 1e-5f;
    float pe_ln_eps = 1e-5f;
    float blk_ln_eps = 1e-5f;
    float fin_ln_eps = 1e-5f;
    std::vector<SwinStageCfg> swin_stages;
    std::vector<SegStageCfg> seg_stages;
};

static thread_local std::string g_last_error;
static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }
static inline uint32_t clamp_gy(int n) { return (uint32_t)std::min(std::max(n, 1), 65535); }

static bool parse_swin_seg_json(
    const std::string& path, SwinSegConfig& c,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* cfg = root.get("config");
    const auto* t = root.get("tensors");
    if (!cfg || !t) { err = "Missing config/tensors"; return false; }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);
    c.mode            = cfg->get_int("mode", 0);
    c.in_c            = cfg->get_int("in_c", 3);
    c.patch_size      = cfg->get_int("patch_size", 4);
    c.is_classifier   = cfg->get_int("is_classifier", 1);
    c.num_classes     = cfg->get_int("num_classes", 1000);
    c.num_classes_pad = cfg->get_int("num_classes_pad", ((c.num_classes + 7) / 8) * 8);
    c.dec_dim         = cfg->get_int("dec_dim", 256);
    c.ln_eps          = cfg->get_float("ln_eps", 1e-5f);
    c.pe_ln_eps       = cfg->get_float("pe_ln_eps", c.ln_eps);
    c.blk_ln_eps      = cfg->get_float("blk_ln_eps", c.ln_eps);
    c.fin_ln_eps      = cfg->get_float("fin_ln_eps", c.ln_eps);
    const auto* sj = cfg->get("stages");
    if (!sj || sj->type != tfcuda::JsonVal::J_ARR) { err = "Missing stages"; return false; }
    if (c.mode != MODE_SWIN && sj->aval.size() != 4) { err = "SegFormer requires 4 stages"; return false; }
    if (c.mode == MODE_SWIN) {
        for (const auto& it : sj->aval) {
            SwinStageCfg s;
            s.dim = it.get_int("dim", 96); s.depth = it.get_int("depth", 2);
            s.heads = it.get_int("heads", 3); s.mlp_dim = it.get_int("mlp_dim", s.dim * 4);
            s.win_size = it.get_int("win_size", 7); s.has_merge = it.get_int("has_merge", 0);
            c.swin_stages.push_back(s);
        }
    } else {
        for (const auto& it : sj->aval) {
            SegStageCfg s;
            s.c_in = it.get_int("c_in", 3); s.dim = it.get_int("dim", 64);
            s.depth = it.get_int("depth", 2); s.heads = it.get_int("heads", 1);
            s.mlp_dim = it.get_int("mlp_dim", s.dim * 4); s.sr_ratio = it.get_int("sr_ratio", 1);
            s.pk = it.get_int("pk", 3); s.ps = it.get_int("ps", 2); s.pp = it.get_int("pp", 1);
            c.seg_stages.push_back(s);
        }
    }
    return true;
}

// Device buffers of the SegFormer path: d_in, d_a, d_b, d_c, d_col, d_tmp, one for q/k/v/ao each, d_seg_f[0..3].
enum { SEG_IN, SEG_A, SEG_B, SEG_C, SEG_COL, SEG_TMP, SEG_ATTN, SEG_F0, N_SEG_BUFS = SEG_F0 + 4 };

struct SwinSegCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    SwinSegConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    uint64_t stem_w = 0, stem_b = 0, stem_ln_w = 0, stem_ln_b = 0;
    uint64_t fin_ln_w = 0, fin_ln_b = 0, head_w = 0, head_b = 0;
    uint64_t fold_scale = 0, fold_b = 0;

    CUfunction fn_im2col = nullptr, fn_im2col_v4 = nullptr, fn_dwconv = nullptr, fn_dwconv3x3_gelu = nullptr;
    CUfunction fn_bias_act_res = nullptr, fn_bias_act_res_v4 = nullptr, fn_bias_act_res_flat4 = nullptr;
    CUfunction fn_f32_to_f16 = nullptr, fn_f32_to_f16_flat = nullptr;
    CUfunction fn_im2col_nchw = nullptr, fn_seg_logits_nchw = nullptr;
    CUfunction fn_ln = nullptr, fn_ln_narrow = nullptr, fn_gap = nullptr, fn_fold_head = nullptr, fn_fold_head_v4 = nullptr;
    CUfunction fn_roll_part = nullptr, fn_unpart_unroll = nullptr, fn_split_qkv = nullptr;
    CUfunction fn_add_b16 = nullptr, fn_win_mha = nullptr, fn_win_fa2_hd32 = nullptr, fn_win_fa2_qkv16 = nullptr;
    CUfunction fn_ln_win_part = nullptr, fn_ln_win_part_narrow = nullptr, fn_gelu_inplace_vec8 = nullptr;
    CUfunction fn_patch_merge = nullptr, fn_patch_merge_ln = nullptr, fn_gemv_f32 = nullptr;
    tfcuda::CnnFa2 fa2;
    std::unordered_set<uint64_t> warmed_graphs;
    std::unordered_map<uint64_t, void*> mask_cache;
    cudaEvent_t ev_sync = nullptr;

    void *d_in = nullptr, *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    void *d_col = nullptr, *d_tmp = nullptr, *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ao = nullptr;
    void *d_seg_f[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t cap_act = 0;
    size_t cap_col = 0;
    size_t cap_seg[N_SEG_BUFS] = {};
    bool alloc_failed = false;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void gemm(const void* A, const void* B, void* C, int M, int N, int K, bool out_f32, float beta = 0.0f) {
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                         out_f32 ? CUDA_R_32F : CUDA_R_16F, C, 1.0f, beta);
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    void launch_bias_act_res(
        const void* in_f32, const void* bias, const void* gamma, const void* res_f32,
        void* out_f32, void* out_f16, int M, int C, int C_pad,
        int has_bias, int has_gamma, int has_res, int act)
    {
        if (fn_bias_act_res_flat4 && (C & 3) == 0 && C == C_pad) {
            size_t total4 = (size_t)M * (C >> 2);
            uint32_t gx = (uint32_t)std::min<size_t>((total4 + 255) / 256, 65535);
            void* a[] = { &in_f32, &bias, &gamma, &res_f32, &out_f32, &out_f16,
                          &M, &C, &has_bias, &has_gamma, &has_res, &act };
            launch(fn_bias_act_res_flat4, gx, 1, 1, 256, 1, 1, a);
        } else if (fn_bias_act_res_v4 && (C & 3) == 0 && (C_pad & 3) == 0) {
            int C4 = C >> 2;
            void* a[] = { &in_f32, &bias, &gamma, &res_f32, &out_f32, &out_f16,
                          &M, &C, &C_pad, &has_bias, &has_gamma, &has_res, &act };
            launch(fn_bias_act_res_v4, (uint32_t)((C4 + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, a);
        } else {
            void* a[] = { &in_f32, &bias, &gamma, &res_f32, &out_f32, &out_f16,
                          &M, &C, &C_pad, &has_bias, &has_gamma, &has_res, &act };
            launch(fn_bias_act_res, (uint32_t)((C + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, a);
        }
    }

    static inline uint32_t ln_tpg(int C) {
        if ((C & 3) == 0) {
            int c4 = C >> 2;
            if (c4 <= 64) return 64u;
            if (c4 <= 96) return 96u;
            if (c4 <= 128) return 128u;
            if (c4 <= 192) return 192u;
        }
        return C >= 512 ? 256u : 128u;
    }

    void launch_ln(const void* src, const void* w, const void* b, void* out32, void* out16, int M, int C, float eps) {
        void* a[] = { &src, &w, &b, &out32, &out16, &M, &C, &eps };
        if (C <= 128 && (C & 3) == 0 && fn_ln_narrow) launch(fn_ln_narrow, 1, clamp_gy((M + 7) / 8), 1, 32, 8, 1, a);
        else launch(fn_ln, (uint32_t)M, 1, 1, ln_tpg(C), 1, 1, a);
    }

    // First patch embedding: image -> d_col. It stays outside the captured graph, because the caller's pointer changes.
    // nchw == nullptr reads the NHWC FP32 copy in d_in.
    void launch_stem_im2col(const void* nchw, int is_f16, int B, int H, int W) {
        int k = cfg.patch_size, st = cfg.patch_size, pad = 0;
        if (cfg.mode == MODE_SEGFORMER) { k = cfg.seg_stages[0].pk; st = cfg.seg_stages[0].ps; pad = cfg.seg_stages[0].pp; }
        int oh = (H + 2 * pad - k) / st + 1, ow = (W + 2 * pad - k) / st + 1;
        CnnIm2ColParams ip { B, H, W, cfg.in_c, oh, ow, k, k, st, st, pad, pad, 1, 1 };
        uint32_t gx = (uint32_t)((k * k * cfg.in_c + 31) / 32), gy = clamp_gy((B * oh * ow + 7) / 8);
        if (nchw) {
            void* a[] = { &nchw, &d_col, &ip, &is_f16 };
            launch(fn_im2col_nchw, gx, gy, 1, 32, 8, 1, a);
        } else {
            void* a[] = { &d_in, &d_col, &ip };
            launch(fn_im2col, gx, gy, 1, 32, 8, 1, a);
        }
    }

    static inline uint64_t mask_key(int Hp, int Wp, int ws, int shift) {
        return ((uint64_t)(uint16_t)Hp << 48) | ((uint64_t)(uint16_t)Wp << 32)
             | ((uint64_t)(uint16_t)ws << 16) | (uint64_t)(uint16_t)shift;
    }

    void* get_or_build_mask(int Hp, int Wp, int ws, int shift) {
        if (shift <= 0) return nullptr;
        uint64_t k = mask_key(Hp, Wp, ws, shift);
        auto it = mask_cache.find(k);
        if (it != mask_cache.end()) return it->second;
        int nw_h = Hp / ws, nw_w = Wp / ws, nW = nw_h * nw_w, Sw = ws * ws;
        size_t total = (size_t)nW * Sw * Sw;
        std::vector<float> h_mask(total, 0.0f);
        std::vector<int> reg(Sw);
        for (int wy = 0; wy < nw_h; ++wy) {
            for (int wx = 0; wx < nw_w; ++wx) {
                for (int ly = 0; ly < ws; ++ly) {
                    int y = wy * ws + ly;
                    int hr = (y < Hp - ws) ? 0 : ((y < Hp - shift) ? 1 : 2);
                    for (int lx = 0; lx < ws; ++lx) {
                        int x = wx * ws + lx;
                        int wr = (x < Wp - ws) ? 0 : ((x < Wp - shift) ? 1 : 2);
                        reg[ly * ws + lx] = hr * 3 + wr;
                    }
                }
                size_t wbase = (size_t)(wy * nw_w + wx) * Sw * Sw;
                for (int i = 0; i < Sw; ++i) {
                    int ri = reg[i];
                    float* row = h_mask.data() + wbase + (size_t)i * Sw;
                    for (int j = 0; j < Sw; ++j) {
                        row[j] = (ri != reg[j]) ? -100.0f : 0.0f;
                    }
                }
            }
        }
        if (mask_cache.size() >= 64) {
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
            for (auto& kv : mask_cache) free_dev(kv.second);
            mask_cache.clear();
        }
        void* d_m = nullptr;
        if (cudaMalloc(&d_m, total * sizeof(float)) != cudaSuccess) {
            alloc_failed = true;
            return nullptr;
        }
        if (tfcuda::upload(ctx, d_m, h_mask.data(), total * sizeof(float)) != cudaSuccess) {
            cudaFree(d_m);
            alloc_failed = true;
            return nullptr;
        }
        mask_cache[k] = d_m;
        return d_m;
    }

    bool ensure_swin_masks(int H, int W) {
        int cur_h = H / cfg.patch_size, cur_w = W / cfg.patch_size;
        for (const auto& st : cfg.swin_stages) {
            int ws = st.win_size;
            int Hp = ((cur_h + ws - 1) / ws) * ws;
            int Wp = ((cur_w + ws - 1) / ws) * ws;
            for (const auto& blk : st.blocks) {
                int eff_shift = (std::min(cur_h, cur_w) > ws) ? blk.shift : 0;
                if (eff_shift > 0) {
                    if (!get_or_build_mask(Hp, Wp, ws, eff_shift)) return false;
                }
            }
            if (st.has_merge) {
                cur_h = (cur_h + 1) >> 1;
                cur_w = (cur_w + 1) >> 1;
            }
        }
        return true;
    }

    bool swin_all_fa2_qkv16() const {
        if (!fn_win_fa2_qkv16 || cfg.swin_stages.empty()) return false;
        for (const auto& s : cfg.swin_stages) {
            if (s.dim / s.heads != 32) return false;
        }
        return true;
    }

    bool ensure_bufs(size_t act_bytes, size_t mlp_bytes) {
        size_t need_col = std::max(act_bytes * 2, mlp_bytes);
        if (cap_act >= act_bytes && cap_col >= need_col) return true;
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        free_dev(d_in); free_dev(d_a); free_dev(d_b); free_dev(d_c);
        free_dev(d_col); free_dev(d_tmp); free_dev(d_qkv); free_dev(d_q); free_dev(d_k); free_dev(d_v); free_dev(d_ao);
        cap_act = 0; cap_col = 0;
        const bool fa2_only = swin_all_fa2_qkv16();
        bool ok = true;
        auto cm = [&](void** p, size_t sz) {
            if (!ok) return;
            if (cudaMalloc(p, std::max<size_t>(sz, 256)) != cudaSuccess) { *p = nullptr; ok = false; }
        };
        cm(&d_in, act_bytes); cm(&d_a, act_bytes); cm(&d_b, act_bytes); cm(&d_c, act_bytes);
        cm(&d_col, need_col); cm(&d_tmp, need_col);
        cm(&d_qkv, fa2_only ? std::max((act_bytes * 3) / 2, mlp_bytes / 2) : std::max(act_bytes * 3, mlp_bytes));
        if (!fa2_only) {
            cm(&d_q, act_bytes); cm(&d_k, act_bytes); cm(&d_v, act_bytes);
        }
        cm(&d_ao, act_bytes);
        if (!ok) {
            free_dev(d_in); free_dev(d_a); free_dev(d_b); free_dev(d_c);
            free_dev(d_col); free_dev(d_tmp); free_dev(d_qkv); free_dev(d_q); free_dev(d_k); free_dev(d_v); free_dev(d_ao);
            alloc_failed = true;
            return false;
        }
        cap_act = act_bytes;
        cap_col = need_col;
        return true;
    }

    // Sizes in bytes, indexed by SEG_*. Buffers only grow; any growth drops the captured graphs.
    bool ensure_seg_bufs(const size_t (&need)[N_SEG_BUFS]) {
        bool fits = true;
        for (int i = 0; i < N_SEG_BUFS; ++i) fits = fits && cap_seg[i] >= need[i];
        if (fits) return true;
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        void** bufs[] = { &d_in, &d_a, &d_b, &d_c, &d_col, &d_tmp, &d_q, &d_k, &d_v, &d_ao,
                          &d_seg_f[0], &d_seg_f[1], &d_seg_f[2], &d_seg_f[3] };
        const int size_of[] = { SEG_IN, SEG_A, SEG_B, SEG_C, SEG_COL, SEG_TMP, SEG_ATTN, SEG_ATTN, SEG_ATTN, SEG_ATTN,
                                SEG_F0, SEG_F0 + 1, SEG_F0 + 2, SEG_F0 + 3 };
        constexpr int n = sizeof(bufs) / sizeof(bufs[0]);
        size_t want[N_SEG_BUFS];
        for (int i = 0; i < N_SEG_BUFS; ++i) { want[i] = std::max(cap_seg[i], need[i]); cap_seg[i] = 0; }
        for (auto* b : bufs) free_dev(*b);
        for (int i = 0; i < n; ++i) {
            if (cudaMalloc(bufs[i], std::max<size_t>(want[size_of[i]], 256)) != cudaSuccess) {
                *bufs[i] = nullptr;
                for (auto* b : bufs) free_dev(*b);
                alloc_failed = true;
                return false;
            }
        }
        std::copy(want, want + N_SEG_BUFS, cap_seg);
        return true;
    }

    void swin_out_shape(int H, int W, int& out_tokens, int& out_dim) const {
        int sh = H / cfg.patch_size, sw = W / cfg.patch_size;
        int dim = cfg.swin_stages[0].dim;
        for (const auto& s : cfg.swin_stages) {
            dim = s.dim;
            if (s.has_merge) { sh = (sh + 1) >> 1; sw = (sw + 1) >> 1; }
        }
        if (cfg.is_classifier) {
            out_tokens = 1;
            out_dim = cfg.num_classes;
        } else {
            out_tokens = sh * sw;
            out_dim = dim;
        }
    }

    bool plan_swin(int mb_max, int H, int W) {
        if (H <= 0 || W <= 0 || (H % cfg.patch_size) != 0 || (W % cfg.patch_size) != 0) {
            g_last_error = "swin H/W must be positive multiples of patch_size";
            return false;
        }
        size_t max_act_elems = (size_t)H * W * std::max(cfg.in_c, 4);
        size_t max_mlp_elems = (size_t)(H / cfg.patch_size) * (W / cfg.patch_size) * (cfg.patch_size * cfg.patch_size) * cfg.in_c;
        int sh = H / cfg.patch_size, sw = W / cfg.patch_size;
        for (const auto& s : cfg.swin_stages) {
            int ws = s.win_size;
            int sh_p = ((sh + ws - 1) / ws) * ws;
            int sw_p = ((sw + ws - 1) / ws) * ws;
            max_act_elems = std::max(max_act_elems, (size_t)sh_p * sw_p * std::max(s.dim, 16));
            max_mlp_elems = std::max(max_mlp_elems, (size_t)sh_p * sw_p * std::max(s.mlp_dim, s.dim * 4));
            if (s.has_merge) { sh = (sh + 1) >> 1; sw = (sw + 1) >> 1; }
        }
        max_act_elems = std::max(max_act_elems, (size_t)cfg.num_classes_pad);
        alloc_failed = false;
        if (!ensure_bufs((size_t)mb_max * max_act_elems * 4, (size_t)mb_max * max_mlp_elems * 4)) {
            alloc_failed = false; g_last_error = "swin cudaMalloc OOM"; return false;
        }
        if (!ensure_swin_masks(H, W)) {
            alloc_failed = false; g_last_error = "swin mask cudaMalloc OOM"; return false;
        }
        return true;
    }

    void run_swin_body(int B, int H, int W) {
        int ps = cfg.patch_size;
        int cur_h = H / ps, cur_w = W / ps, cur_c = cfg.swin_stages[0].dim;
        int M0 = B * cur_h * cur_w;
        {
            int K = ps * ps * cfg.in_c;
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M0, cur_c, K, CUDA_R_16F, d_col, CUDA_R_16F, wptr(stem_w),
                                             CUDA_R_32F, d_b, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(stem_b), CUDA_R_32F);
            const void* lw = wptr(stem_ln_w), *lb = wptr(stem_ln_b);
            launch_ln(d_b, lw, lb, d_a, nullptr, M0, cur_c, cfg.ln_eps);
        }

        for (size_t s = 0; s < cfg.swin_stages.size(); ++s) {
            auto& st = cfg.swin_stages[s];
            int D = st.dim, Hh = st.heads, Dh = D / Hh, ws = st.win_size;
            float sc = 1.0f / std::sqrt((float)Dh);
            int M_s = B * cur_h * cur_w;
            int Hp = ((cur_h + ws - 1) / ws) * ws;
            int Wp = ((cur_w + ws - 1) / ws) * ws;
            int M_p = B * Hp * Wp;
            int nW = (Hp / ws) * (Wp / ws);
            int B_win = B * nW, Sw = ws * ws;

            for (int b = 0; b < st.depth; ++b) {
                auto& blk = st.blocks[b];
                int eff_shift = (std::min(cur_h, cur_w) > ws) ? blk.shift : 0;
                const void* ln_w = wptr(blk.ln1_w), *ln_b = wptr(blk.ln1_b), *rpb = wptr(blk.rpb);
                const void* msk = (eff_shift > 0) ? mask_cache[mask_key(Hp, Wp, ws, eff_shift)] : nullptr;
                auto qkv_gemm = [&] {
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_p, 3 * D, D, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(blk.qkv_w),
                                                     CUDA_R_32F, d_qkv, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.qkv_b), CUDA_R_32F);
                };
                if (Dh == 32 && fn_win_fa2_qkv16 && blk.d_qkv_b_f16) {
                    // Narrow 1-warp LN+part for C<=128, FP16 QKV GEMM+bias, uint4-loaded FA2 directly to pixel order
                    SwinWinParams wp { B, cur_h, cur_w, Hp, Wp, D, ws, eff_shift };
                    void* la[] = { &d_a, &ln_w, &ln_b, &d_ao, &wp, &cfg.ln_eps };
                    if (D <= 128 && (D & 3) == 0 && fn_ln_win_part_narrow) {
                        launch(fn_ln_win_part_narrow, 1, clamp_gy((M_p + 7) / 8), 1, 32, 8, 1, la);
                    } else {
                        launch(fn_ln_win_part, (uint32_t)M_p, 1, 1, ln_tpg(D), 1, 1, la);
                    }
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_p, 3 * D, D, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(blk.qkv_w),
                                                     CUDA_R_16F, d_qkv, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, blk.d_qkv_b_f16, CUDA_R_16F);
                    void* ma[] = { &d_qkv, &rpb, &msk, &d_col, &wp, &sc };
                    launch(fn_win_fa2_qkv16, (uint32_t)((Sw + 63) / 64), (uint32_t)Hh, (uint32_t)B_win, 128, 1, 1, ma);
                } else if (Dh == 32 && fn_win_fa2_hd32) {
                    // LN + partition, QKV, attention that reads QKV unsplit and writes the map back in pixel order
                    SwinWinParams wp { B, cur_h, cur_w, Hp, Wp, D, ws, eff_shift };
                    void* la[] = { &d_a, &ln_w, &ln_b, &d_ao, &wp, &cfg.ln_eps };
                    if (D <= 128 && (D & 3) == 0 && fn_ln_win_part_narrow) {
                        launch(fn_ln_win_part_narrow, 1, clamp_gy((M_p + 7) / 8), 1, 32, 8, 1, la);
                    } else {
                        launch(fn_ln_win_part, (uint32_t)M_p, 1, 1, ln_tpg(D), 1, 1, la);
                    }
                    qkv_gemm();
                    void* ma[] = { &d_qkv, &rpb, &msk, &d_col, &wp, &sc };
                    launch(fn_win_fa2_hd32, (uint32_t)((Sw + 63) / 64), (uint32_t)Hh, (uint32_t)B_win, 128, 1, 1, ma);
                } else {
                    launch_ln(d_a, ln_w, ln_b, nullptr, d_col, M_s, D, cfg.ln_eps);
                    void* pa[] = { &d_col, &d_ao, &B, &cur_h, &cur_w, &Hp, &Wp, &D, &ws, &eff_shift };
                    launch(fn_roll_part, (uint32_t)((D + 31) / 32), clamp_gy((M_p + 7) / 8), 1, 32, 8, 1, pa);
                    qkv_gemm();
                    const void* qb = nullptr;
                    void* sa[] = { &d_qkv, &qb, &d_q, &d_k, &d_v, &M_p, &D };
                    launch(fn_split_qkv, (uint32_t)((D + 63) / 64), clamp_gy((M_p + 3) / 4), 1, 64, 4, 1, sa);
                    void* ma[] = { &d_q, &d_k, &d_v, &rpb, &msk, &d_ao, &B_win, &nW, &Sw, &Sw, &Hh, &Dh, &sc };
                    launch(fn_win_mha, (uint32_t)((Sw + 3) / 4), (uint32_t)Hh, (uint32_t)B_win, 128, 1, 1, ma);
                    void* ua[] = { &d_ao, &d_col, &B, &cur_h, &cur_w, &Hp, &Wp, &D, &ws, &eff_shift };
                    launch(fn_unpart_unroll, (uint32_t)((D + 31) / 32), clamp_gy((M_s + 7) / 8), 1, 32, 8, 1, ua);
                }
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_s, D, D, CUDA_R_16F, d_col, CUDA_R_16F, wptr(blk.proj_w),
                                                 CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.proj_b), CUDA_R_32F);
                // LN2 -> Exact erf-GELU MLP + Fused BIAS+res (FP16 fc1+bias -> uint4 in-place exact GELU -> fc2)
                {
                    const void* lw = wptr(blk.ln2_w), *lb = wptr(blk.ln2_b);
                    launch_ln(d_a, lw, lb, nullptr, d_col, M_s, D, cfg.ln_eps);
                }
                void* fc2_in = d_col;
                if (blk.d_fc1_b_f16 && fn_gelu_inplace_vec8 && (st.mlp_dim & 7) == 0) {
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_s, st.mlp_dim, D, CUDA_R_16F, d_col, CUDA_R_16F, wptr(blk.fc1_w),
                                                     CUDA_R_16F, d_tmp, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, blk.d_fc1_b_f16, CUDA_R_16F);
                    size_t total8 = ((size_t)M_s * st.mlp_dim) >> 3;
                    uint32_t gx = (uint32_t)std::min<size_t>((total8 + 255) / 256, 65535);
                    void* ga[] = { &d_tmp, &total8 };
                    launch(fn_gelu_inplace_vec8, gx, 1, 1, 256, 1, 1, ga);
                    fc2_in = d_tmp;
                } else {
                    gemm(d_col, wptr(blk.fc1_w), d_tmp, M_s, st.mlp_dim, D, true);
                    launch_bias_act_res(d_tmp, wptr(blk.fc1_b), nullptr, nullptr, nullptr, d_col,
                                        M_s, st.mlp_dim, st.mlp_dim, 1, 0, 0, 3);
                }
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_s, D, st.mlp_dim, CUDA_R_16F, fc2_in, CUDA_R_16F, wptr(blk.fc2_w),
                                                 CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.fc2_b), CUDA_R_32F);
            }

            if (st.has_merge) {
                int nh = (cur_h + 1) >> 1, nw = (cur_w + 1) >> 1, Mm = B * nh * nw, D4 = 4 * D, D2 = 2 * D;
                const void* lw = wptr(st.m_ln_w), *lb = wptr(st.m_ln_b);
                if (fn_patch_merge_ln && (D & 3) == 0) {
                    void* ma[] = { &d_a, &lw, &lb, &d_col, &B, &cur_h, &cur_w, &D, &cfg.ln_eps };
                    launch(fn_patch_merge_ln, (uint32_t)Mm, 1, 1, ln_tpg(D4), 1, 1, ma);
                } else {
                    void* ma[] = { &d_a, &d_b, &B, &cur_h, &cur_w, &D };
                    launch(fn_patch_merge, (uint32_t)((D + 31) / 32), clamp_gy((Mm + 7) / 8), 1, 32, 8, 1, ma);
                    launch_ln(d_b, lw, lb, nullptr, d_col, Mm, D4, cfg.ln_eps);
                }
                gemm(d_col, wptr(st.m_fc_w), d_a, Mm, D2, D4, true);
                cur_h = nh; cur_w = nw; cur_c = D2;
            }
        }

        // Final LN (-> optional GAP + Classifier Head)
        int HW = cur_h * cur_w, Mf = B * HW;
        {
            const void* lw = wptr(fin_ln_w), *lb = wptr(fin_ln_b);
            launch_ln(d_a, lw, lb, d_b, nullptr, Mf, cur_c, cfg.ln_eps);
        }
        if (cfg.is_classifier) {
            void* null32 = nullptr;
            void* ga[] = { &d_b, &null32, &d_col, &B, &HW, &cur_c };
            launch(fn_gap, (uint32_t)((cur_c + 63) / 64), (uint32_t)B, 1, 64, 1, 1, ga);
            if (B <= 4 && fn_gemv_f32 && cfg.num_classes == cfg.num_classes_pad) {
                const void* wb = wptr(head_w);
                const void* bp = wptr(head_b);
                int has_beta = 0, act = 0;
                void* ha[] = { &d_col, &wb, &bp, &d_b, &B, &cfg.num_classes, &cur_c, &has_beta, &act };
                launch(fn_gemv_f32, (uint32_t)((cfg.num_classes + 3) / 4), 1, 1, 128, 1, 1, ha);
            } else if (cfg.num_classes == cfg.num_classes_pad) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, B, cfg.num_classes, cur_c, CUDA_R_16F, d_col, CUDA_R_16F, wptr(head_w),
                                                 CUDA_R_32F, d_b, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(head_b), CUDA_R_32F);
            } else {
                gemm(d_col, wptr(head_w), d_tmp, B, cfg.num_classes_pad, cur_c, true);
                launch_bias_act_res(d_tmp, wptr(head_b), nullptr, nullptr, d_b, nullptr,
                                    B, cfg.num_classes, cfg.num_classes_pad, 1, 0, 0, 0);
            }
        }
    }

    void exec_swin_graph(uint64_t gkey, int B, int H, int W) {
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_swin_body(B, H, W);
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else {
                    run_swin_body(B, H, W);
                }
            } else {
                run_swin_body(B, H, W);
            }
        } else {
            run_swin_body(B, H, W);
            warmed_graphs.insert(gkey);
        }
    }

    static int swin_chunk(int B, int H, int W) {
        const size_t fit = (size_t)32 * 224 * 224 / ((size_t)H * W);
        return std::min(B, (int)std::min<size_t>(std::max<size_t>(fit, 2), 32));
    }

    int forward_swin_clean(const float* img_nhwc, int B, int H, int W, float* out_logits, double* out_ms) {
        if (B <= 0 || H <= 0 || W <= 0) { g_last_error = "invalid swin input shape"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        int mb_max = swin_chunk(B, H, W);
        uint64_t gkey_max = ((uint64_t)1 << 60) ^ ((uint64_t)mb_max << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
        if (!tfcuda::graph_has(ctx, gkey_max)) {
            if (!plan_swin(mb_max, H, W)) return -1;
        }

        int out_tok = 1, out_d = cfg.num_classes;
        swin_out_shape(H, W, out_tok, out_d);
        size_t in_sample = (size_t)H * W * cfg.in_c;
        size_t out_sample = (size_t)out_tok * out_d;
        for (int b0 = 0; b0 < B; b0 += mb_max) {
            int cur_b = std::min(mb_max, B - b0);
            cudaMemcpyAsync(d_in, img_nhwc + (size_t)b0 * in_sample, (size_t)cur_b * in_sample * 4, cudaMemcpyHostToDevice, ctx.stream);
            launch_stem_im2col(nullptr, 0, cur_b, H, W);
            uint64_t gkey = ((uint64_t)1 << 60) ^ ((uint64_t)cur_b << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
            exec_swin_graph(gkey, cur_b, H, W);
            cudaMemcpyAsync(out_logits + (size_t)b0 * out_sample, d_b,
                            (size_t)cur_b * out_sample * 4, cudaMemcpyDeviceToHost, ctx.stream);
        }
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "swin forward failed"; return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int forward_swin_nchw_ptr(
        uint64_t in_ptr, size_t in_bytes, int in_is_f16, int B, int H, int W,
        uint64_t out_ptr, size_t out_bytes, int out_is_f16, uint64_t stream_handle,
        int* out_tokens_p, int* out_dim_p, double* out_ms)
    {
        if (B <= 0 || H <= 0 || W <= 0) { g_last_error = "invalid swin input shape"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        int mb_max = swin_chunk(B, H, W);
        uint64_t gkey_max = ((uint64_t)1 << 60) ^ ((uint64_t)mb_max << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
        if (!tfcuda::graph_has(ctx, gkey_max)) {
            if (!plan_swin(mb_max, H, W)) return -1;
        }

        int out_tok = 1, out_d = cfg.num_classes;
        swin_out_shape(H, W, out_tok, out_d);
        size_t in_elem = in_is_f16 ? 2u : 4u;
        size_t out_elem = out_is_f16 ? 2u : 4u;
        size_t in_sample_bytes = (size_t)cfg.in_c * H * W * in_elem;
        size_t out_sample_elems = (size_t)out_tok * out_d;
        size_t out_sample_bytes = out_sample_elems * out_elem;
        size_t need_in = (size_t)B * in_sample_bytes;
        size_t need_out = (size_t)B * out_sample_bytes;
        if (in_bytes < need_in || out_bytes < need_out) {
            g_last_error = "swin forward_nchw_ptr buffer too small";
            return -1;
        }
        std::string verr;
        tfcuda::DeviceSpan in_sp, out_sp;
        if (!tfcuda::make_device_span((uintptr_t)in_ptr, need_in, in_elem, (uintptr_t)stream_handle, ctx.device_id, in_sp, verr)) {
            g_last_error = verr; return -1;
        }
        if (!tfcuda::make_device_span((uintptr_t)out_ptr, need_out, out_elem, (uintptr_t)stream_handle, ctx.device_id, out_sp, verr)) {
            g_last_error = verr; return -1;
        }
        cudaStream_t ext = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_handle));
        bool all_graphed = true;
        for (int b0 = 0; b0 < B; b0 += mb_max) {
            int cur_b = std::min(mb_max, B - b0);
            uint64_t gkey = ((uint64_t)1 << 60) ^ ((uint64_t)cur_b << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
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
            const void* src_chunk = in_base + (size_t)b0 * in_sample_bytes;
            launch_stem_im2col(src_chunk, in_is_f16, cur_b, H, W);
            uint64_t gkey = ((uint64_t)1 << 60) ^ ((uint64_t)cur_b << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
            exec_swin_graph(gkey, cur_b, H, W);
            void* dst_chunk = out_base + (size_t)b0 * out_sample_bytes;
            if (out_is_f16) {
                size_t total = (size_t)cur_b * out_sample_elems;
                uint32_t gx = (uint32_t)std::min<size_t>((total + 255) / 256, 65535);
                void* oa[] = { &d_b, &dst_chunk, &total };
                launch(fn_f32_to_f16_flat, gx, 1, 1, 256, 1, 1, oa);
            } else {
                cudaMemcpyAsync(dst_chunk, d_b, (size_t)cur_b * out_sample_bytes,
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
            g_last_error = "swin forward_nchw_ptr failed"; return -1;
        }
        if (out_tokens_p) *out_tokens_p = out_tok;
        if (out_dim_p) *out_dim_p = out_d;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    void run_segformer_body(int B, int H, int W, int H4, int W4) {
        int cur_h = H, cur_w = W, cur_c = cfg.in_c;
        int ns = (int)cfg.seg_stages.size();
        SwinFoldHeadParams fp { B, H4, W4, cfg.dec_dim, {}, {} };
        for (int s = 0; s < ns; ++s) {
            auto& st = cfg.seg_stages[s];
            int nh = (cur_h + 2 * st.pp - st.pk) / st.ps + 1;
            int nw = (cur_w + 2 * st.pp - st.pk) / st.ps + 1;
            int M = B * nh * nw, D = st.dim, K_pe = st.pk * st.pk * cur_c;

            // Overlapped Patch Embed + LN
            {
                if (s > 0) {
                    CnnIm2ColParams ip { B, cur_h, cur_w, cur_c, nh, nw, st.pk, st.pk, st.ps, st.ps, st.pp, st.pp, 1, 1 };
                    void* a1[] = { &d_a, &d_col, &ip };
                    if (fn_im2col_v4 && (cur_c & 3) == 0) {
                        int K4 = K_pe >> 2;
                        launch(fn_im2col_v4, (uint32_t)((K4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, a1);
                    } else {
                        launch(fn_im2col, (uint32_t)((K_pe + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, a1);
                    }
                }
                gemm(d_col, wptr(st.pe_w), d_tmp, M, D, K_pe, true);
                launch_bias_act_res(d_tmp, wptr(st.pe_b), nullptr, nullptr, d_b, nullptr, M, D, D, 1, 0, 0, 0);
                const void* lw = wptr(st.pe_ln_w), *lb = wptr(st.pe_ln_b);
                launch_ln(d_b, lw, lb, d_a, nullptr, M, D, cfg.pe_ln_eps);
            }
            cur_h = nh; cur_w = nw; cur_c = D;
            int HW = cur_h * cur_w, Hh = st.heads, Dh = D / Hh;
            float sc = 1.0f / std::sqrt((float)Dh);

            for (int b = 0; b < st.depth; ++b) {
                auto& blk = st.blocks[b];
                // 1. Efficient Spatial-Reduction Attention (SRA) with FA2
                {
                    const void* lw = wptr(blk.ln1_w), *lb = wptr(blk.ln1_b);
                    launch_ln(d_a, lw, lb, d_b, d_col, M, D, cfg.blk_ln_eps);
                }
                gemm(d_col, wptr(blk.q_w), d_q, M, D, D, false);
                {
                    const void* bp = wptr(blk.q_b);
                    void* a[] = { &d_q, &bp, &M, &D };
                    launch(fn_add_b16, (uint32_t)((D + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, a);
                }
                int Sk = HW, Mk = M;
                void* kv_in = d_col;
                if (st.sr_ratio > 1) {
                    int sr = st.sr_ratio, sh = cur_h / sr, sw = cur_w / sr;
                    Sk = sh * sw; Mk = B * Sk;
                    int Ksr = sr * sr * D;
                    CnnIm2ColParams ip { B, cur_h, cur_w, D, sh, sw, sr, sr, sr, sr, 0, 0, 1, 1 };
                    void* a1[] = { &d_b, &d_col, &ip };
                    if (fn_im2col_v4 && (D & 3) == 0) {
                        int K4 = Ksr >> 2;
                        launch(fn_im2col_v4, (uint32_t)((K4 + 31) / 32), clamp_gy((Mk + 7) / 8), 1, 32, 8, 1, a1);
                    } else {
                        launch(fn_im2col, (uint32_t)((Ksr + 31) / 32), clamp_gy((Mk + 7) / 8), 1, 32, 8, 1, a1);
                    }
                    gemm(d_col, wptr(blk.sr_w), d_tmp, Mk, D, Ksr, true);
                    launch_bias_act_res(d_tmp, wptr(blk.sr_b), nullptr, nullptr, d_c, nullptr, Mk, D, D, 1, 0, 0, 0);
                    const void* lw = wptr(blk.sr_ln_w), *lb = wptr(blk.sr_ln_b);
                    launch_ln(d_c, lw, lb, nullptr, d_col, Mk, D, cfg.blk_ln_eps);
                    kv_in = d_col;
                }
                gemm(kv_in, wptr(blk.k_w), d_k, Mk, D, D, false);
                gemm(kv_in, wptr(blk.v_w), d_v, Mk, D, D, false);
                {
                    const void* kb = wptr(blk.k_b), *vb = wptr(blk.v_b);
                    void* ak[] = { &d_k, &kb, &Mk, &D };
                    launch(fn_add_b16, (uint32_t)((D + 63) / 64), clamp_gy((Mk + 3) / 4), 1, 64, 4, 1, ak);
                    void* av[] = { &d_v, &vb, &Mk, &D };
                    launch(fn_add_b16, (uint32_t)((D + 63) / 64), clamp_gy((Mk + 3) / 4), 1, 64, 4, 1, av);
                }
                fa2.run(ctx, d_q, d_k, d_v, d_ao, B, HW, Sk, Hh, Hh, Dh, 0, sc);
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, D, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(blk.o_w),
                                                 CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.o_b), CUDA_R_32F);

                // 2. Mix-FFN: LN -> FC1(D->mlp) -> DWConv3x3 + exact erf GELU -> FC2(mlp->D) + res
                {
                    const void* lw = wptr(blk.ln2_w), *lb = wptr(blk.ln2_b);
                    launch_ln(d_a, lw, lb, nullptr, d_col, M, D, cfg.blk_ln_eps);
                }
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, st.mlp_dim, D, CUDA_R_16F, d_col, CUDA_R_16F, wptr(blk.fc1_w),
                                                 CUDA_R_32F, d_b, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.fc1_b), CUDA_R_32F);
                {
                    const void* dw = wptr(blk.dw_w), *db = wptr(blk.dw_b);
                    if ((st.mlp_dim & 3) == 0) {
                        int runs = B * cur_h * ((cur_w + 7) / 8);
                        void* da[] = { &d_b, &dw, &db, &d_col, &B, &cur_h, &cur_w, &st.mlp_dim };
                        launch(fn_dwconv3x3_gelu, (uint32_t)((st.mlp_dim / 4 + 31) / 32), clamp_gy((runs + 3) / 4), 1, 32, 4, 1, da);
                    } else {
                        void* null32 = nullptr;
                        CnnDwConvParams dp { B, cur_h, cur_w, st.mlp_dim, cur_h, cur_w, 3, 3, 1, 1, 1, 1, 1, 3 };
                        void* da[] = { &d_b, &dw, &db, &null32, &d_col, &dp };
                        launch(fn_dwconv, (uint32_t)((st.mlp_dim + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, da);
                    }
                }
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, st.mlp_dim, CUDA_R_16F, d_col, CUDA_R_16F, wptr(blk.fc2_w),
                                                 CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.fc2_b), CUDA_R_32F);
            }
            // Stage final LN -> folded projection (linear_fuse chunk * linear_c, D -> dec_dim) at the stage's own size
            {
                const void* lw = wptr(st.fin_ln_w), *lb = wptr(st.fin_ln_b);
                launch_ln(d_a, lw, lb, d_a, d_col, M, D, cfg.fin_ln_eps);
            }
            gemm(d_col, wptr(st.fold_w), d_seg_f[s], M, cfg.dec_dim, D, true);
            fp.h[s] = cur_h; fp.w[s] = cur_w;
        }

        // All-MLP decode head: upsample + sum + BatchNorm + ReLU, then the classifier
        int M4 = B * H4 * W4, dd = cfg.dec_dim;
        {
            const void* sp = wptr(fold_scale), *bp = wptr(fold_b);
            void* ha[] = { &d_seg_f[0], &d_seg_f[1], &d_seg_f[2], &d_seg_f[3], &sp, &bp, &d_col, &fp };
            bool v4 = (dd & 3) == 0;
            int lanes = v4 ? dd >> 2 : dd;
            launch(v4 ? fn_fold_head_v4 : fn_fold_head, (uint32_t)((lanes + 31) / 32), clamp_gy((M4 + 7) / 8), 1, 32, 8, 1, ha);
            gemm(d_col, wptr(head_w), d_tmp, M4, cfg.num_classes_pad, dd, true);  // the caller adds the bias
        }
    }

    void exec_segformer_graph(uint64_t gkey, int B, int H, int W, int H4, int W4) {
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_segformer_body(B, H, W, H4, W4);
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else {
                    run_segformer_body(B, H, W, H4, W4);
                }
            } else {
                run_segformer_body(B, H, W, H4, W4);
            }
        } else {
            run_segformer_body(B, H, W, H4, W4);
            warmed_graphs.insert(gkey);
        }
    }

    bool plan_segformer(int mb_max, int H, int W, bool host_io, int& H4, int& W4) {
        if (H <= 0 || W <= 0) { g_last_error = "invalid segformer input shape"; return false; }
        H4 = (H + 2 * cfg.seg_stages[0].pp - cfg.seg_stages[0].pk) / cfg.seg_stages[0].ps + 1;
        W4 = (W + 2 * cfg.seg_stages[0].pp - cfg.seg_stages[0].pk) / cfg.seg_stages[0].ps + 1;
        if (H4 <= 0 || W4 <= 0) { g_last_error = "segformer spatial input too small"; return false; }
        constexpr size_t F32 = sizeof(float), F16 = sizeof(uint16_t);
        size_t need[N_SEG_BUFS] = {};
        auto grow = [&](int buf, size_t elems, size_t bytes) { need[buf] = std::max(need[buf], (size_t)mb_max * elems * bytes); };
        const size_t hw4 = (size_t)H4 * W4;
        if (host_io) {
            grow(SEG_IN, (size_t)H * W * cfg.in_c, F32);
            grow(SEG_A, hw4 * cfg.num_classes, F32);
        }
        grow(SEG_COL, hw4 * cfg.dec_dim, F16);
        grow(SEG_TMP, hw4 * cfg.num_classes_pad, F32);
        int sh = H, sw = W;
        for (int i = 0; i < (int)cfg.seg_stages.size(); ++i) {
            const auto& s = cfg.seg_stages[i];
            sh = (sh + 2 * s.pp - s.pk) / s.ps + 1;
            sw = (sw + 2 * s.pp - s.pk) / s.ps + 1;
            if (sh <= 0 || sw <= 0) { g_last_error = "segformer stage spatial collapse"; return false; }
            if (s.sr_ratio > 1 && ((sh % s.sr_ratio) != 0 || (sw % s.sr_ratio) != 0)) {
                g_last_error = "segformer feature map not divisible by sr_ratio";
                return false;
            }
            const size_t hw = (size_t)sh * sw, wide = std::max(s.dim, s.mlp_dim);
            grow(SEG_A, hw * s.dim, F32);
            grow(SEG_B, hw * wide, F32);
            if (s.sr_ratio > 1) grow(SEG_C, hw / ((size_t)s.sr_ratio * s.sr_ratio) * s.dim, F32);
            grow(SEG_COL, hw * std::max<size_t>(wide, (size_t)s.pk * s.pk * s.c_in), F16);
            grow(SEG_TMP, hw * s.dim, F32);
            grow(SEG_ATTN, hw * s.dim, F16);
            grow(SEG_F0 + i, hw * cfg.dec_dim, F32);
        }
        alloc_failed = false;
        if (!ensure_seg_bufs(need)) {
            alloc_failed = false; g_last_error = "segformer cudaMalloc OOM"; return false;
        }
        return true;
    }

    // Images per pass: up to 8 * 512 * 512 pixels (which bounds the device buffers), 32 images, at least 2.
    static int seg_chunk(int B, int H, int W) {
        const size_t fit = (size_t)8 * 512 * 512 / ((size_t)H * W);
        return std::min(B, (int)std::min<size_t>(std::max<size_t>(fit, 2), 32));
    }

    int forward_segformer(const float* img_nhwc, int B, int H, int W, float* out_seg, int* out_h, int* out_w, double* out_ms) {
        if (B <= 0 || H <= 0 || W <= 0) { g_last_error = "invalid segformer input shape"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        int mb_max = seg_chunk(B, H, W);
        int H4 = 0, W4 = 0;
        if (!plan_segformer(mb_max, H, W, true, H4, W4)) return -1;

        size_t in_sample = (size_t)H * W * cfg.in_c;
        size_t out_sample = (size_t)H4 * W4 * cfg.num_classes;
        for (int b0 = 0; b0 < B; b0 += mb_max) {
            int cur_b = std::min(mb_max, B - b0);
            cudaMemcpyAsync(d_in, img_nhwc + (size_t)b0 * in_sample, (size_t)cur_b * in_sample * 4, cudaMemcpyHostToDevice, ctx.stream);
            launch_stem_im2col(nullptr, 0, cur_b, H, W);
            uint64_t gkey = ((uint64_t)2 << 60) ^ ((uint64_t)cur_b << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
            exec_segformer_graph(gkey, cur_b, H, W, H4, W4);
            launch_bias_act_res(d_tmp, wptr(head_b), nullptr, nullptr, d_a, nullptr,
                                cur_b * H4 * W4, cfg.num_classes, cfg.num_classes_pad, 1, 0, 0, 0);
            cudaMemcpyAsync(out_seg + (size_t)b0 * out_sample, d_a,
                            (size_t)cur_b * out_sample * 4, cudaMemcpyDeviceToHost, ctx.stream);
        }
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "segformer forward failed"; return -1;
        }
        if (out_h) *out_h = H4;
        if (out_w) *out_w = W4;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int forward_segformer_nchw_ptr(
        uint64_t in_ptr, size_t in_bytes, int in_is_f16, int B, int H, int W,
        uint64_t out_ptr, size_t out_bytes, int out_is_f16, uint64_t stream_handle,
        int* out_h, int* out_w, double* out_ms)
    {
        if (B <= 0 || H <= 0 || W <= 0) { g_last_error = "invalid segformer input shape"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        int mb_max = seg_chunk(B, H, W);
        int H4 = 0, W4 = 0;
        if (!plan_segformer(mb_max, H, W, false, H4, W4)) return -1;

        size_t in_elem = in_is_f16 ? 2u : 4u;
        size_t out_elem = out_is_f16 ? 2u : 4u;
        size_t in_sample_bytes = (size_t)cfg.in_c * H * W * in_elem;
        size_t out_sample_bytes = (size_t)cfg.num_classes * H4 * W4 * out_elem;
        size_t need_in = (size_t)B * in_sample_bytes;
        size_t need_out = (size_t)B * out_sample_bytes;
        if (in_bytes < need_in || out_bytes < need_out) {
            g_last_error = "segformer forward_nchw_ptr buffer too small";
            return -1;
        }
        std::string verr;
        tfcuda::DeviceSpan in_sp, out_sp;
        if (!tfcuda::make_device_span((uintptr_t)in_ptr, need_in, in_elem, (uintptr_t)stream_handle, ctx.device_id, in_sp, verr)) {
            g_last_error = verr; return -1;
        }
        if (!tfcuda::make_device_span((uintptr_t)out_ptr, need_out, out_elem, (uintptr_t)stream_handle, ctx.device_id, out_sp, verr)) {
            g_last_error = verr; return -1;
        }
        cudaStream_t ext = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_handle));
        bool all_graphed = true;
        for (int b0 = 0; b0 < B; b0 += mb_max) {
            int cur_b = std::min(mb_max, B - b0);
            uint64_t gkey = ((uint64_t)2 << 60) ^ ((uint64_t)cur_b << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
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
            const void* src_chunk = in_base + (size_t)b0 * in_sample_bytes;
            launch_stem_im2col(src_chunk, in_is_f16, cur_b, H, W);
            uint64_t gkey = ((uint64_t)2 << 60) ^ ((uint64_t)cur_b << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
            exec_segformer_graph(gkey, cur_b, H, W, H4, W4);
            void* dst_chunk = out_base + (size_t)b0 * out_sample_bytes;
            int hw4 = H4 * W4;
            const void* hb = wptr(head_b);
            void* oa[] = { &d_tmp, &hb, &dst_chunk, &cur_b, &hw4, &cfg.num_classes, &cfg.num_classes_pad, &out_is_f16 };
            launch(fn_seg_logits_nchw, (uint32_t)((cfg.num_classes + 31) / 32), clamp_gy(cur_b * ((hw4 + 31) / 32)), 1, 256, 1, 1, oa);
        }
        if (all_graphed) {
            ctx.stream = saved_stream;
        } else if (sync_ext && ev_sync) {
            cudaEventRecord(ev_sync, ctx.stream);
            cudaStreamWaitEvent(ext, ev_sync, 0);
        }
        if (ctx.call_error != cudaSuccess || lt_failed) {
            ctx.call_error = cudaSuccess; lt_failed = false;
            g_last_error = "segformer forward_nchw_ptr failed"; return -1;
        }
        if (out_h) *out_h = H4;
        if (out_w) *out_w = W4;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~SwinSegCudaEngine() {
        for (auto& st : cfg.swin_stages) {
            for (auto& blk : st.blocks) {
                free_dev(blk.d_qkv_b_f16);
                free_dev(blk.d_fc1_b_f16);
            }
        }
        for (auto& kv : mask_cache) free_dev(kv.second);
        mask_cache.clear();
        free_dev(d_in); free_dev(d_a); free_dev(d_b); free_dev(d_c);
        free_dev(d_col); free_dev(d_tmp); free_dev(d_qkv); free_dev(d_q); free_dev(d_k); free_dev(d_v); free_dev(d_ao);
        for (int i = 0; i < 4; ++i) free_dev(d_seg_f[i]);
        if (ev_sync) { cudaEventDestroy(ev_sync); ev_sync = nullptr; }
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_swin_segformer_last_error() { return g_last_error.c_str(); }
void tf_swin_segformer_destroy(void* h) { if (h) delete static_cast<SwinSegCudaEngine*>(h); }

void* tf_swin_segformer_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_swin_segformer_cuda.cuh", "swin_segformer");
    if (resolved.empty()) { g_last_error = "Cannot find tf_swin_segformer_cuda.cuh"; return nullptr; }
    auto* eng = new SwinSegCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    std::string tfw_s(tfw_path);
    if (!parse_swin_seg_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_swin_segformer_cuda", src, {}, false);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (cudaEventCreateWithFlags(&eng->ev_sync, cudaEventDisableTiming) != cudaSuccess) {
        g_last_error = "swin_segformer cudaEventCreateWithFlags failed";
        delete eng;
        return nullptr;
    }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_im2col             = gf("cnn_im2col_f32_to_f16");
    eng->fn_im2col_v4          = gf("cnn_im2col_vec4_f32_to_f16");
    eng->fn_dwconv             = gf("cnn_dwconv2d_f32");
    eng->fn_dwconv3x3_gelu     = gf("swin_dwconv3x3_gelu_f16");
    eng->fn_bias_act_res       = gf("cnn_bias_act_res_f32");
    eng->fn_bias_act_res_v4    = gf("cnn_bias_act_res_vec4_f32");
    eng->fn_bias_act_res_flat4 = gf("cnn_bias_act_res_flat4_f32");
    eng->fn_f32_to_f16         = gf("cnn_f32_to_f16");
    eng->fn_f32_to_f16_flat    = gf("swin_f32_to_f16_flat");
    eng->fn_im2col_nchw        = gf("swin_im2col_nchw_f16");
    eng->fn_seg_logits_nchw    = gf("swin_seg_logits_nchw");
    eng->fn_ln                 = gf("cnn_layernorm_f32");
    eng->fn_ln_narrow          = gf("swin_layernorm_narrow");
    eng->fn_gap                = gf("cnn_global_avg_pool_f32");
    eng->fn_fold_head          = gf("swin_fold_head_f16");
    eng->fn_fold_head_v4       = gf("swin_fold_head_vec4_f16");
    eng->fn_roll_part          = gf("swin_roll_win_part_f16");
    eng->fn_unpart_unroll      = gf("swin_win_unpart_unroll_f16");
    eng->fn_split_qkv          = gf("swin_split_qkv_f16");
    eng->fn_add_b16            = gf("swin_add_bias_f16");
    eng->fn_win_mha            = gf("swin_win_mha_f16");
    if (cuModuleGetFunction(&eng->fn_win_fa2_hd32, eng->mod, "swin_win_fa2_mma_hd32_f16") != CUDA_SUCCESS) eng->fn_win_fa2_hd32 = nullptr;
    if (cuModuleGetFunction(&eng->fn_win_fa2_qkv16, eng->mod, "swin_win_fa2_mma_hd32_qkv16") != CUDA_SUCCESS) eng->fn_win_fa2_qkv16 = nullptr;
    eng->fn_ln_win_part        = gf("swin_ln_win_part_f16");
    eng->fn_ln_win_part_narrow = gf("swin_ln_win_part_narrow_f16");
    eng->fn_gelu_inplace_vec8  = gf("swin_gelu_inplace_vec8_f16");
    eng->fn_patch_merge        = gf("swin_patch_merge_f32");
    eng->fn_patch_merge_ln     = gf("swin_patch_merge_ln_f16");
    eng->fn_gemv_f32           = gf("cnn_gemv_f16_f32");
    eng->fa2.load(eng->mod);

    if (eng->cfg.mode == MODE_SWIN) {
        eng->stem_w = eng->off("stem.w"); eng->stem_b = eng->off("stem.b");
        eng->stem_ln_w = eng->off("stem.ln.w"); eng->stem_ln_b = eng->off("stem.ln.b");
        for (size_t s = 0; s < eng->cfg.swin_stages.size(); ++s) {
            auto& st = eng->cfg.swin_stages[s];
            st.blocks.resize((size_t)st.depth);
            for (int b = 0; b < st.depth; ++b) {
                auto& blk = st.blocks[b];
                blk.shift = (b % 2 == 1) ? (st.win_size / 2) : 0;
                std::string p = "S" + std::to_string(s) + ".B" + std::to_string(b) + ".";
                blk.ln1_w = eng->off(p + "ln1.w"); blk.ln1_b = eng->off(p + "ln1.b");
                blk.qkv_w = eng->off(p + "qkv.w"); blk.qkv_b = eng->off(p + "qkv.b");
                blk.rpb   = eng->off(p + "rpb");
                blk.mask  = eng->off_opt(p + "mask");
                blk.proj_w = eng->off(p + "proj.w"); blk.proj_b = eng->off(p + "proj.b");
                blk.ln2_w = eng->off(p + "ln2.w"); blk.ln2_b = eng->off(p + "ln2.b");
                blk.fc1_w = eng->off(p + "fc1.w"); blk.fc1_b = eng->off(p + "fc1.b");
                blk.fc2_w = eng->off(p + "fc2.w"); blk.fc2_b = eng->off(p + "fc2.b");
                auto mk_b16 = [&](uint64_t off_b, size_t n_b, void*& out_p) {
                    if (!off_b || !eng->fn_f32_to_f16_flat) return;
                    void* d16 = nullptr;
                    if (cudaMalloc(&d16, n_b * 2) == cudaSuccess) {
                        const void* src_b = eng->wptr(off_b);
                        void* ba[] = { &src_b, &d16, &n_b };
                        eng->launch(eng->fn_f32_to_f16_flat, (uint32_t)((n_b + 255) / 256), 1, 1, 256, 1, 1, ba);
                        out_p = d16;
                    }
                };
                mk_b16(blk.qkv_b, (size_t)3 * st.dim, blk.d_qkv_b_f16);
                mk_b16(blk.fc1_b, (size_t)st.mlp_dim, blk.d_fc1_b_f16);
            }
            if (st.has_merge) {
                std::string mp = "S" + std::to_string(s) + ".M.";
                st.m_ln_w = eng->off(mp + "ln.w"); st.m_ln_b = eng->off(mp + "ln.b");
                st.m_fc_w = eng->off(mp + "fc.w");
            }
        }
        (void)tfcuda::synchronize(eng->ctx);
        eng->fin_ln_w = eng->off("fin.ln.w"); eng->fin_ln_b = eng->off("fin.ln.b");
        if (eng->cfg.is_classifier) {
            eng->head_w = eng->off("head.w"); eng->head_b = eng->off("head.b");
        }
    } else {
        for (size_t s = 0; s < eng->cfg.seg_stages.size(); ++s) {
            auto& st = eng->cfg.seg_stages[s];
            std::string sp = "S" + std::to_string(s) + ".";
            st.pe_w = eng->off(sp + "pe.w"); st.pe_b = eng->off(sp + "pe.b");
            st.pe_ln_w = eng->off(sp + "peln.w"); st.pe_ln_b = eng->off(sp + "peln.b");
            st.blocks.resize((size_t)st.depth);
            for (int b = 0; b < st.depth; ++b) {
                auto& blk = st.blocks[b];
                std::string p = sp + "B" + std::to_string(b) + ".";
                blk.ln1_w = eng->off(p + "ln1.w"); blk.ln1_b = eng->off(p + "ln1.b");
                blk.q_w = eng->off(p + "q.w"); blk.q_b = eng->off(p + "q.b");
                blk.k_w = eng->off(p + "k.w"); blk.k_b = eng->off(p + "k.b");
                blk.v_w = eng->off(p + "v.w"); blk.v_b = eng->off(p + "v.b");
                blk.o_w = eng->off(p + "o.w"); blk.o_b = eng->off(p + "o.b");
                if (st.sr_ratio > 1) {
                    blk.sr_w = eng->off(p + "sr.w"); blk.sr_b = eng->off(p + "sr.b");
                    blk.sr_ln_w = eng->off(p + "srln.w"); blk.sr_ln_b = eng->off(p + "srln.b");
                }
                blk.ln2_w = eng->off(p + "ln2.w"); blk.ln2_b = eng->off(p + "ln2.b");
                blk.fc1_w = eng->off(p + "fc1.w"); blk.fc1_b = eng->off(p + "fc1.b");
                blk.dw_w  = eng->off(p + "dw.w");  blk.dw_b  = eng->off(p + "dw.b");
                blk.fc2_w = eng->off(p + "fc2.w"); blk.fc2_b = eng->off(p + "fc2.b");
            }
            st.fin_ln_w = eng->off(sp + "fln.w"); st.fin_ln_b = eng->off(sp + "fln.b");
            st.fold_w = eng->off(sp + "fold.w");
        }
        eng->fold_scale = eng->off("fold.scale"); eng->fold_b = eng->off("fold.b");
        eng->head_w = eng->off("head.w"); eng->head_b = eng->off("head.b");
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_swin_segformer_destroy(eng);
        return nullptr;
    }
    return (void*)eng;
}

int tf_swin_forward_f32(void* h, const float* img, int B, int H, int W, float* out, double* ms) {
    if (!h || !img || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<SwinSegCudaEngine*>(h), g_last_error, -1)
    return static_cast<SwinSegCudaEngine*>(h)->forward_swin_clean(img, B, H, W, out, ms);
}

int tf_swin_forward_nchw_ptr(
    void* h, uint64_t in_ptr, size_t in_bytes, int in_is_f16, int B, int H, int W,
    uint64_t out_ptr, size_t out_bytes, int out_is_f16, uint64_t stream_handle,
    int* out_tokens, int* out_dim, double* ms)
{
    if (!h || !in_ptr || !out_ptr) return -1;
    TFCUDA_GUARD_CALL(static_cast<SwinSegCudaEngine*>(h), g_last_error, -1)
    return static_cast<SwinSegCudaEngine*>(h)->forward_swin_nchw_ptr(
        in_ptr, in_bytes, in_is_f16, B, H, W, out_ptr, out_bytes, out_is_f16,
        stream_handle, out_tokens, out_dim, ms);
}

int tf_segformer_forward_f32(void* h, const float* img, int B, int H, int W, float* out, int* oh, int* ow, double* ms) {
    if (!h || !img || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<SwinSegCudaEngine*>(h), g_last_error, -1)
    return static_cast<SwinSegCudaEngine*>(h)->forward_segformer(img, B, H, W, out, oh, ow, ms);
}

int tf_segformer_forward_nchw_ptr(
    void* h, uint64_t in_ptr, size_t in_bytes, int in_is_f16, int B, int H, int W,
    uint64_t out_ptr, size_t out_bytes, int out_is_f16, uint64_t stream_handle,
    int* oh, int* ow, double* ms)
{
    if (!h || !in_ptr || !out_ptr) return -1;
    TFCUDA_GUARD_CALL(static_cast<SwinSegCudaEngine*>(h), g_last_error, -1)
    return static_cast<SwinSegCudaEngine*>(h)->forward_segformer_nchw_ptr(
        in_ptr, in_bytes, in_is_f16, B, H, W, out_ptr, out_bytes, out_is_f16,
        stream_handle, oh, ow, ms);
}

} // extern "C"
