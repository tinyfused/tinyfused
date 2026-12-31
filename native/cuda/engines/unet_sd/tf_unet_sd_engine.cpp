// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA UNet (SD 1.5, SDXL, ControlNet) & VAE Decoder Engine (tf_unet_sd_engine.cpp)
// Covers Package 8:
//   - mode 0 (UNET): SD 1.5 / SDXL (with optional add_emb) / ControlNet residual injection
//   - mode 1 (VAE_DECODE): SD 1.5 / SDXL VAE Decoder (post_quant_conv + mid attn + upstages)

#include "tf_cuda_core.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct CnnIm2ColParams {
    int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw;
};

constexpr int MODE_UNET = 0;
constexpr int MODE_VAE  = 1;

struct ResBlockOffs {
    int c_in = 0, c_out = 0, has_skip = 0, has_temb = 0;
    uint64_t gn1_w = 0, gn1_b = 0, c1_w = 0, c1_b = 0;
    uint64_t t_w = 0, t_b = 0;
    uint64_t gn2_w = 0, gn2_b = 0, c2_w = 0, c2_b = 0;
    uint64_t sk_w = 0, sk_b = 0;
};

struct TfBlockOffs {
    uint64_t ln1_w = 0, ln1_b = 0, sa_q = 0, sa_k = 0, sa_v = 0, sa_o = 0, sa_ob = 0;
    uint64_t ln2_w = 0, ln2_b = 0, xa_q = 0, xa_k = 0, xa_v = 0, xa_o = 0, xa_ob = 0;
    uint64_t ln3_w = 0, ln3_b = 0, ff1_w = 0, ff1_b = 0, ff2_w = 0, ff2_b = 0;
};

struct SpatialTfOffs {
    int c = 0, heads = 8, head_dim = 64, ff_dim = 0, depth = 1;
    uint64_t gn_w = 0, gn_b = 0, pin_w = 0, pin_b = 0, pout_w = 0, pout_b = 0;
    std::vector<TfBlockOffs> blocks;
};

struct StageCfg {
    int c = 320;
    int num_res = 2;
    int has_attn = 0;
    int attn_depth = 1;
    int attn_heads = 8;
    int has_down = 0;
    int has_up = 0;
};

struct UnetConfig {
    int mode = MODE_UNET;
    int in_c = 4;
    int out_c = 4;
    int out_c_pad = 8;
    int ctx_dim = 768;
    int temb_in_dim = 320;
    int temb_dim = 1280;
    int add_emb_in_dim = 0; // >0 for SDXL
    int gn_groups = 32;
    float gn_eps = 1e-5f;
    float tf_gn_eps = 1e-6f;
    int has_mid = 1;
    int mid_attn_heads = 8;
    int mid_attn_depth = 1;
    std::vector<StageCfg> stages;
};

static thread_local std::string g_last_error;
static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

static bool parse_unet_json(
    const std::string& path, UnetConfig& cfg,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* c = root.get("config");
    const auto* t = root.get("tensors");
    if (!c || !t) { err = "Missing config/tensors"; return false; }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);

    cfg.mode           = c->get_int("mode", 0);
    cfg.in_c           = c->get_int("in_c", 4);
    cfg.out_c          = c->get_int("out_c", 4);
    cfg.out_c_pad      = c->get_int("out_c_pad", ((cfg.out_c + 7) / 8) * 8);
    cfg.ctx_dim        = c->get_int("ctx_dim", 768);
    cfg.temb_in_dim    = c->get_int("temb_in_dim", 320);
    cfg.temb_dim       = c->get_int("temb_dim", 1280);
    cfg.add_emb_in_dim = c->get_int("add_emb_in_dim", 0);
    cfg.gn_groups      = c->get_int("gn_groups", 32);
    cfg.gn_eps         = c->get_float("gn_eps", 1e-5f);
    cfg.tf_gn_eps      = c->get_float("tf_gn_eps", 1e-6f);
    cfg.has_mid        = c->get_int("has_mid", 1);
    cfg.mid_attn_heads = c->get_int("mid_attn_heads", 8);
    cfg.mid_attn_depth = c->get_int("mid_attn_depth", 1);

    const auto* sj = c->get("stages");
    if (!sj || sj->type != tfcuda::JsonVal::J_ARR) { err = "Missing stages"; return false; }
    for (const auto& it : sj->aval) {
        StageCfg s;
        s.c          = it.get_int("c", 320);
        s.num_res    = it.get_int("num_res", 2);
        s.has_attn   = it.get_int("has_attn", 0);
        s.attn_depth = it.get_int("attn_depth", 1);
        s.attn_heads = it.get_int("attn_heads", 8);
        s.has_down   = it.get_int("has_down", 0);
        s.has_up     = it.get_int("has_up", 0);
        cfg.stages.push_back(s);
    }
    return true;
}

// The weights stay while the engine or a tensor of the caller reads them.
struct SharedWeights {
    void* ptr;
    std::atomic<int> users{1};
    void drop() {
        if (users.fetch_sub(1) != 1) return;
        cudaFree(ptr);
        delete this;
    }
};

// A tensor in the form of DLPack (version 0): PyTorch calls the deleter with its last view of the memory.
struct DlTensor {
    void* data;
    int32_t device_type, device_id, ndim;
    uint8_t code, bits;
    uint16_t lanes;
    int64_t *shape, *strides;
    uint64_t byte_offset;
};
struct DlManaged {
    DlTensor tensor;
    void* manager;
    void (*deleter)(DlManaged*);
};
struct WeightView {
    DlManaged managed;  // the first member, so that the deleter finds the view
    int64_t shape[4];
    SharedWeights* owner;
};
void free_view(DlManaged* m) {
    auto* view = static_cast<WeightView*>(m->manager);
    view->owner->drop();
    delete view;
}

struct UnetSdCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    SharedWeights* shared = nullptr;  // set once the caller has tensors in the weights
    UnetConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    // Weights
    bool has_pq = false;
    uint64_t pq_w = 0, pq_b = 0; // VAE post_quant_conv
    uint64_t cin_w = 0, cin_b = 0;
    uint64_t te1_w = 0, te1_b = 0, te2_w = 0, te2_b = 0;
    uint64_t ae1_w = 0, ae1_b = 0, ae2_w = 0, ae2_b = 0; // SDXL add_emb
    std::vector<std::vector<ResBlockOffs>> down_res;
    std::vector<std::vector<SpatialTfOffs>> down_tf;
    std::vector<uint64_t> down_w, down_b;
    ResBlockOffs mid_r1, mid_r2;
    SpatialTfOffs mid_tf;
    // VAE mid 1-head self-attention
    uint64_t va_gn_w = 0, va_gn_b = 0, va_q = 0, va_qb = 0, va_k = 0, va_kb = 0, va_v = 0, va_vb = 0, va_o = 0, va_ob = 0;
    std::vector<std::vector<ResBlockOffs>> up_res;
    std::vector<std::vector<SpatialTfOffs>> up_tf;
    std::vector<uint64_t> up_w, up_b;
    uint64_t cout_gn_w = 0, cout_gn_b = 0, cout_w = 0, cout_b = 0;

    // Kernels
    CUfunction fn_im2col = nullptr, fn_im2col_vec4 = nullptr, fn_im2col_vec4_f16 = nullptr;
    CUfunction fn_bias_act_res = nullptr, fn_bias_act_res_vec4 = nullptr, fn_f32_to_f16 = nullptr;
    CUfunction fn_gemv_f16 = nullptr, fn_gemv_f32 = nullptr;
    CUfunction fn_ln = nullptr, fn_gn = nullptr, fn_gn_p1 = nullptr, fn_gn_p2 = nullptr;
    CUfunction fn_wino_w = nullptr, fn_wino_in = nullptr, fn_wino_in_f16 = nullptr, fn_wino_out = nullptr;
    CUfunction fn_upsample = nullptr, fn_upsample_v4 = nullptr, fn_concat2 = nullptr;
    CUfunction fn_sin = nullptr, fn_add_temb = nullptr, fn_geglu = nullptr;
    CUfunction fn_softmax = nullptr, fn_add_bias16 = nullptr, fn_add_vec = nullptr;
    CUfunction fn_softmax_scaled = nullptr;
    CUfunction fn_nchw_to_nhwc_f32 = nullptr, fn_nchw_f16_to_nhwc_f32 = nullptr;
    CUfunction fn_nhwc_f32_to_nchw_f32 = nullptr, fn_nhwc_f32_to_nchw_f16 = nullptr;
    CUfunction fn_add_nchw_to_nhwc_f32 = nullptr, fn_add_nchw_f16_to_nhwc_f32 = nullptr;
    CUfunction fn_f16_to_f32 = nullptr;
    CUfunction fn_im2col_strip_f32 = nullptr, fn_im2col_strip_vec4 = nullptr, fn_im2col_strip_f16 = nullptr;
    CUfunction fn_im2col_vec8_f16 = nullptr;
    CUfunction fn_im2col_up2x_strip_vec4 = nullptr, fn_im2col_up2x_strip_f32 = nullptr;
    CUfunction fn_wino_strip_in_f16 = nullptr, fn_wino_strip_in_f32 = nullptr;
    CUfunction fn_wino_up2x_strip_in = nullptr, fn_wino_strip_out = nullptr;
    CUfunction fn_wino_pack = nullptr;                    // sm_75 and newer
    std::unordered_map<int, CUfunction> fn_wino_conv;     // by input channels
    std::unordered_map<int, CUfunction> fn_ff_gate;       // by channels, sm_75 and newer
    std::unordered_map<int, CUfunction> fn_self_attn;     // by width of a head, sm_75 and newer
    CUfunction fn_add_temb_f16 = nullptr, fn_ln_f16 = nullptr;
    CUfunction fn_gn_p1_f16 = nullptr, fn_gn_p2_f16 = nullptr, fn_gn_f16 = nullptr;
    CUfunction fn_concat2_f16 = nullptr, fn_upsample_f16 = nullptr;
    CUfunction fn_f32_add_f16 = nullptr, fn_add_vec_f16 = nullptr;
    CUfunction fn_add_nchw_to_nhwc_f16 = nullptr, fn_add_nchw_f16_to_nhwc_f16 = nullptr;
    CUfunction fn_split3_f16 = nullptr, fn_split2_f16 = nullptr;
    CUfunction fn_fa2_hd40_bq128 = nullptr, fn_fa2_hd64_qkv = nullptr;
    cudaEvent_t ev_caller = nullptr, ev_done = nullptr;
    tfcuda::CnnFa2 fa2, fa2_hd40;
    std::unordered_map<uint64_t, bool> warmed_graphs;
    std::unordered_map<uint64_t, void*> wino_weights; // pre-transformed U[16, Co, Ci] FP16
    std::unordered_map<uint64_t, void*> wino_packed;  // the same in the order of unet_wino_conv
    std::unordered_map<uint64_t, void*> f16_biases;   // pre-converted FP16 biases for native FP16 cuBLASLt epilogue

    // Scratch & Skip buffers
    void *d_in = nullptr, *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_d = nullptr;
    void *d_col = nullptr, *d_tmp = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ao = nullptr;
    void *d_ctx_f32 = nullptr, *d_ctx = nullptr, *d_ctrl_mid = nullptr, *d_gn_stats = nullptr;
    void *d_ts = nullptr, *d_temb = nullptr, *d_temb_silu = nullptr, *d_tproj = nullptr, *d_aemb = nullptr;
    std::vector<void*> d_skips;
    std::vector<size_t> cap_skips;
    size_t cap_in = 0, cap_a = 0, cap_b = 0, cap_d = 0, cap_c = 0, cap_col = 0, cap_tmp = 0, cap_qkv = 0, cap_ctx = 0, cap_ctrl = 0;
    size_t misc_bytes = 0;  // timestep/add-emb/GroupNorm-stats buffers sized by cap_B
    size_t wino_bytes = 0;
    double flop_per_byte = 0.0;  // products of the tensor cores while the card reads one byte of its memory
    // Cards with HBM read faster than their products need, so that going through memory costs them little.
    bool slow_memory() const { return flop_per_byte > 150.0; }
    size_t bias_f16_bytes = 0;
    int cap_B = 0;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }
    const void* bptr16(uint64_t o) const { auto it = f16_biases.find(o); return (it != f16_biases.end()) ? it->second : nullptr; }

    void preconvert_bias_f16(uint64_t b_off, int n) {
        if (!b_off || n <= 0 || !fn_f32_to_f16 || f16_biases.count(b_off)) return;
        void* d_b16 = nullptr;
        size_t sz = std::max<size_t>((size_t)n * 2, 16);
        if (cudaMalloc(&d_b16, sz) != cudaSuccess) return;
        const void* src = wptr(b_off);
        void* args[] = { &src, &d_b16, &n };
        int nt = ((n & 3) == 0) ? (n >> 2) : n;
        launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
        f16_biases[b_off] = d_b16;
        bias_f16_bytes += sz;
    }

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
        // Keep Winograd on high-res stages (<=640ch: all VAE stages + UNet 64x64/32x32);
        // skipping 1280ch 8x8/16x16 stages saves ~1.65 GiB VRAM on 860M SD 1.5 / SDXL UNet!
        if (!w_off || !fn_wino_w || Ci < 64 || Co < 64 || Ci > 640 || Co > 640 ||
            (Ci & 3) != 0 || (Co & 3) != 0) return;
        if (wino_weights.count(w_off)) return;
        void* d_u = nullptr;
        if (cudaMalloc(&d_u, (size_t)16 * Co * Ci * 2) != cudaSuccess) return;
        const void* w_src = wptr(w_off);
        void* args[] = { &w_src, &d_u, &Co, &Ci };
        launch(fn_wino_w, (uint32_t)((Ci + 31) / 32), (uint32_t)((Co + 7) / 8), 1, 32, 8, 1, args);
        wino_weights[w_off] = d_u;
        wino_bytes += (size_t)16 * Co * Ci * 2;
    }

    // Winograd F(2x2, 3x3) saves 10 of 18 FLOP for a pixel and a pair of channels, and reads 14 bytes of weights more
    // for the pair. With few pixels the reading costs more than the products save.
    bool wino_conv_pays(int B, int H, int W, int Ci, int Co) const {
        return fn_wino_pack && fn_wino_conv.count(Ci) && (Co & 31) == 0 && (H & 15) == 0 && (W & 15) == 0 &&
               10.0 * B * H * W > 14.0 * flop_per_byte;
    }

    // Places of 16 x 16 pixels that go through all output channels before the next ones start. A pass over the whole
    // picture for every 32 output channels reads all pixels again if they do not stay in the L2 cache. In 2, 4, 8 ...
    // bands of at most half the cache they are read once, but the weights once for each band.
    int wino_band(int places, int Ci, int Co) const {
        const double half = (ctx.l2_bytes > 0 ? ctx.l2_bytes : 4 << 20) / 2.0;
        const double pixels = 512.0 * Ci * places, weights = 32.0 * Co * Ci;
        int bands = 1;
        while (bands < places && pixels > half * bands) bands *= 2;
        return weights * bands < pixels * (Co / 32 - 1) ? (places + bands - 1) / bands : places;
    }

    // Rows of a batch that go through the whole net before the next ones start. A transformer block reads at once what it
    // has just written. In a larger batch that leaves the L2 cache, and with slow memory each row then takes longer. Fewer
    // rows than two, or than 128 x 128 positions, do not fill the card at the small levels.
    int rows_at_once(int B, int H, int W) const {
        if (!slow_memory()) return B;
        double widest = 1.0;  // bytes of a row in the largest transformer
        for (size_t s = 0; s < cfg.stages.size(); ++s)
            if (cfg.stages[s].has_attn) widest = std::max(widest, 2.0 * (H >> s) * (W >> s) * cfg.stages[s].c);
        const double hold = ctx.l2_bytes / 4.0 / widest, fill = 16384.0 / ((double)H * W);
        return (int)std::max({2.0, std::floor(hold), std::ceil(fill)});
    }

    // Made at the first use: a size that takes another path does not pay for it. That call runs without a graph.
    const void* packed_wino(uint64_t w_off, int Co, int Ci) {
        auto it = wino_packed.find(w_off);
        if (it != wino_packed.end()) return it->second;
        void* packed = nullptr;
        const size_t bytes = (size_t)16 * Co * Ci * 2;
        if (cudaMalloc(&packed, bytes) != cudaSuccess) packed = nullptr;
        if (packed) {
            const void* w = wptr(w_off);
            void* args[] = { &w, &packed, &Co, &Ci };
            launch(fn_wino_pack, (uint32_t)(Ci / 32), (uint32_t)(Co / 8), 1, 32, 8, 1, args);
            wino_bytes += bytes;
        }
        wino_packed[w_off] = packed;
        return packed;
    }

    uint64_t total_vram_bytes() const {
        // Every device allocation the engine owns, including the shared cuBLASLt workspace.
        uint64_t tot = (uint64_t)weights.size_bytes + (uint64_t)wino_bytes + (uint64_t)bias_f16_bytes +
                       cap_in + cap_a + cap_b + cap_d + cap_c + cap_col + cap_tmp +
                       cap_qkv + 2 * (cap_qkv / kv_part()) + cap_qkv / ao_part() + 3 * cap_ctx + cap_ctrl + misc_bytes +
                       (uint64_t)ctx.lt_workspace_bytes;
        for (size_t s : cap_skips) tot += s;
        return tot;
    }

    void run_groupnorm_f16(const void* src_f16, uint64_t gw_off, uint64_t gb_off,
                           void* dst16, int B, int HW, int C, int act, float eps) {
        const void* gw = wptr(gw_off), *gb = wptr(gb_off);
        int G = cfg.gn_groups;
        int base_blocks = B * G;
        int splits = (HW >= 1024 && base_blocks < 256)
            ? std::min(8, std::max(1, (256 + base_blocks - 1) / base_blocks))
            : 1;
        if (splits >= 2 && fn_gn_p1_f16 && fn_gn_p2_f16 && d_gn_stats) {
            void* a1[] = { &src_f16, &d_gn_stats, &B, &HW, &C, &G, &splits };
            launch(fn_gn_p1_f16, (uint32_t)splits, (uint32_t)G, (uint32_t)B, 256, 1, 1, a1);
            void* a2[] = { &src_f16, &d_gn_stats, &gw, &gb, &dst16, &B, &HW, &C, &G, &splits, &eps, &act };
            launch(fn_gn_p2_f16, (uint32_t)splits, (uint32_t)G, (uint32_t)B, 256, 1, 1, a2);
            return;
        }
        void* args[] = { &src_f16, &gw, &gb, &dst16, &B, &HW, &C, &G, &eps, &act };
        launch(fn_gn_f16, (uint32_t)B, (uint32_t)G, 1, 256, 1, 1, args);
    }

    void run_groupnorm(const void* src, uint64_t gw_off, uint64_t gb_off,
                       void* dst32, void* dst16, int B, int HW, int C, int act, float eps) {
        const void* gw = wptr(gw_off), *gb = wptr(gb_off);
        int G = cfg.gn_groups;
        // Strictly deterministic 2-pass split-HW or 1-pass GroupNorm (no SMEM atomicAdd).
        int base_blocks = B * G;
        int splits = (HW >= 1024 && base_blocks < 256)
            ? std::min(8, std::max(1, (256 + base_blocks - 1) / base_blocks))
            : 1;
        if (splits >= 2 && fn_gn_p1 && fn_gn_p2 && d_gn_stats) {
            void* a1[] = { &src, &d_gn_stats, &B, &HW, &C, &G, &splits };
            launch(fn_gn_p1, (uint32_t)splits, (uint32_t)G, (uint32_t)B, 256, 1, 1, a1);
            void* a2[] = { &src, &d_gn_stats, &gw, &gb, &dst32, &dst16, &B, &HW, &C, &G, &splits, &eps, &act };
            launch(fn_gn_p2, (uint32_t)splits, (uint32_t)G, (uint32_t)B, 256, 1, 1, a2);
            return;
        }
        void* args[] = { &src, &gw, &gb, &dst32, &dst16, &B, &HW, &C, &G, &eps, &act };
        launch(fn_gn, (uint32_t)B, (uint32_t)G, 1, 256, 1, 1, args);
    }

    static inline uint32_t clamp_gy(int n) { return (uint32_t)std::min(std::max(n, 1), 65535); }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    static constexpr size_t kMaxColStripBytes = 64ULL * 1024 * 1024;
    static constexpr size_t kMaxVaeColStripBytes = 16ULL * 1024 * 1024;
    static constexpr size_t kVaeAttnRows = 512;

    // Use FP16 activation buffers (d_a/d_b/d_skips) when stage-0 FP32 activations exceed 6 MiB L2 cache
    // (halves HBM traffic & VRAM at large batches like SD 1.5 B>=2); keep full FP32 activations when L2-resident.
    bool use_f16_act(int B, int H, int W) const {
        return cfg.mode == MODE_UNET && !cfg.stages.empty() &&
               (size_t)B * (size_t)H * (size_t)W * (size_t)cfg.stages[0].c * 4 > (6ULL << 20);
    }

    // d_q of the UNet holds the 8 C numbers of a row that GEGLU reads, d_k and d_v the C of a key, d_ao the 4 C after GEGLU.
    size_t kv_part() const { return cfg.mode == MODE_UNET ? 8 : 1; }
    size_t ao_part() const { return cfg.mode == MODE_UNET ? 2 : 1; }

    bool ensure_bufs(int B, int H, int W, int S_ctx) {
        int max_c = 32;
        for (const auto& s : cfg.stages) max_c = std::max(max_c, s.c);
        const size_t strip_cap = (cfg.mode == MODE_VAE) ? kMaxVaeColStripBytes : kMaxColStripBytes;
        const size_t unet_act_eb = use_f16_act(B, H, W) ? 2ULL : 4ULL;

        // Compute exact per-stage peak sizes instead of worst(HW)*worst(C), keeping 512px/1024px VAE <= 1.35x stock VRAM!
        size_t need_in = (size_t)B * (size_t)H * W * std::max(cfg.in_c, 8) * 4;
        size_t need_a = 256, need_b = 256;
        size_t need_d = 256;
        size_t need_c_buf = 256;
        size_t need_col = 256;
        size_t need_tmp = 256;
        size_t need_qkv = 256;
        size_t need_ctrl = 0;

        auto track_stage = [&](int sh, int sw, int c_in_max, int c_out, bool has_attn_st, bool can_strip = true, bool update_ab = true) {
            size_t m = (size_t)B * (size_t)sh * sw;
            size_t elem_b = (cfg.mode == MODE_UNET) ? unet_act_eb : 4ULL;
            if (update_ab) {
                size_t ab = m * (size_t)std::max(c_in_max, c_out) * elem_b;
                need_a = std::max(need_a, ab);
                need_b = std::max(need_b, ab);
            }
            size_t c_bytes = ((c_in_max & 3) == 0 && (c_out & 3) == 0)
                ? (m * (size_t)std::max(c_in_max, c_out) * 2)
                : (m * (size_t)std::max(c_in_max, c_out) * 4);
            need_c_buf = std::max(need_c_buf, c_bytes);
            size_t c_max = (size_t)std::max(c_in_max, c_out);
            size_t raw_col = m * 9ULL * c_max * 2;
            size_t raw_tmp = m * (size_t)c_out * 4;
            // Winograd tile transform needs 16 * P_tot * Ci * 2 when P_tot <= 8192
            int nH = (sh + 1) >> 1, nW = (sw + 1) >> 1;
            int P_tot = B * nH * nW;
            if (can_strip && P_tot <= 8192) {
                size_t wino_col = (size_t)16 * (size_t)P_tot * c_max * 2;
                size_t wino_tmp = (size_t)16 * (size_t)P_tot * (size_t)c_out * 2;
                if (wino_col <= strip_cap) {
                    need_col = std::max(need_col, wino_col);
                    need_tmp = std::max(need_tmp, wino_tmp);
                }
            }
            if (can_strip) {
                size_t min_row_col = (size_t)sw * 9ULL * c_max * 2;
                size_t min_row_tmp = (size_t)sw * (size_t)c_out * 4;
                size_t col_cap = std::max(strip_cap, min_row_col);
                size_t tmp_cap = std::max(strip_cap, min_row_tmp);
                need_col = std::max(need_col, std::min(raw_col, col_cap));
                need_tmp = std::max(need_tmp, (raw_col > col_cap || raw_tmp > tmp_cap) ? std::min(raw_tmp, tmp_cap) : raw_tmp);
            } else {
                need_col = std::max(need_col, raw_col);
                need_tmp = std::max(need_tmp, raw_tmp);
            }
            if (has_attn_st) {
                size_t sq = std::max(m, (size_t)B * (size_t)std::max(S_ctx, 1));
                // ff1 needs M * 8 * C * 2 in d_q during UNet SpatialTf
                size_t mult = (cfg.mode == MODE_UNET) ? 8ULL : 1ULL;
                need_qkv = std::max(need_qkv, sq * mult * (size_t)c_out * 2);
                // SpatialTf GN / VAE mid-attn writes FP32 to d_c and FP16 to d_col + FP32 output GEMM to d_tmp
                need_c_buf = std::max(need_c_buf, m * (size_t)c_out * elem_b);
                need_col = std::max(need_col, m * (size_t)c_out * 2);
                need_tmp = std::max(need_tmp, m * (size_t)c_out * elem_b);
                if (cfg.mode == MODE_UNET) {
                    need_d = std::max(need_d, m * (size_t)c_out * 4);
                }
            }
        };

        if (cfg.mode == MODE_VAE) {
            // Simulate exact asymmetric cur/alt (d_a vs d_b) ping-pong so fused Nearest2x up_conv cuts d_b in half!
            int cur_h = H, cur_w = W, cur_c = cfg.stages[0].c;
            auto write_a = [&](size_t bytes) { need_a = std::max(need_a, bytes); };
            auto write_b = [&](size_t bytes) { need_b = std::max(need_b, bytes); };
            if (has_pq) write_a((size_t)B * cur_h * cur_w * (size_t)cfg.in_c * 4);
            // cin writes d_b -> cur=d_b, alt=d_a
            write_b((size_t)B * cur_h * cur_w * (size_t)cur_c * 4);
            bool cur_is_a = false;
            auto step_alt = [&](int sh, int sw, int co) {
                size_t bytes = (size_t)B * (size_t)sh * sw * (size_t)co * 4;
                if (cur_is_a) write_b(bytes); else write_a(bytes);
                cur_is_a = !cur_is_a;
            };
            // mid_r1 -> mid_attn -> mid_r2
            track_stage(cur_h, cur_w, cur_c, cur_c, true, true, false);
            step_alt(cur_h, cur_w, cur_c);
            step_alt(cur_h, cur_w, cur_c);
            step_alt(cur_h, cur_w, cur_c);
            size_t hw_mid = (size_t)cur_h * cur_w;
            size_t qb_cap = std::max<size_t>(1, strip_cap / std::max<size_t>(hw_mid * 4, 1));
            size_t qb = std::min<size_t>({hw_mid, qb_cap, kVaeAttnRows});
            need_tmp = std::max(need_tmp, qb * hw_mid * 4);
            need_col = std::max(need_col, qb * hw_mid * 2);
            for (const auto& st : cfg.stages) {
                for (int r = 0; r < st.num_res; ++r) {
                    track_stage(cur_h, cur_w, cur_c, st.c, false, true, false);
                    step_alt(cur_h, cur_w, st.c);
                    cur_c = st.c;
                }
                if (st.has_up) {
                    cur_h *= 2;
                    cur_w *= 2;
                    // Fused Nearest2x row-strip conv reads cur (H/2,W/2) and writes alt (H,W) directly (1 swap, no extra buffer!)
                    track_stage(cur_h, cur_w, cur_c, cur_c, false, true, false);
                    step_alt(cur_h, cur_w, cur_c);
                }
            }
            // Final GN writes FP16 (or FP32 if cur_c%4!=0) into alt
            size_t cout_gn_bytes = (size_t)B * (size_t)cur_h * cur_w * (size_t)cur_c * (((cur_c & 3) == 0) ? 2 : 4);
            if (cur_is_a) write_b(cout_gn_bytes); else write_a(cout_gn_bytes);
            need_d = std::max(need_d, (size_t)B * (size_t)cur_h * cur_w * (size_t)cfg.out_c_pad * 4);
            // Alias d_q/k/v/ao inside d_b during mid-attn when d_b fits all 4 (saves 16 MiB at 512px, 64 MiB at 1024px)
            if (need_b >= 4 * need_qkv) need_qkv = 0;
        } else {
            need_d = std::max(need_d, (size_t)B * (size_t)H * W * (size_t)cfg.out_c_pad * 4);
            int cur_h = H, cur_w = W, cur_c = cfg.stages[0].c;
            track_stage(cur_h, cur_w, std::max(cfg.in_c, cur_c), cur_c, false);
            std::vector<int> sh_stk = { cur_h }, sw_stk = { cur_w }, sc_stk = { cur_c };
            for (const auto& st : cfg.stages) {
                for (int r = 0; r < st.num_res; ++r) {
                    track_stage(cur_h, cur_w, cur_c, st.c, st.has_attn != 0);
                    cur_c = st.c;
                    sh_stk.push_back(cur_h); sw_stk.push_back(cur_w); sc_stk.push_back(cur_c);
                }
                if (st.has_down) {
                    int nh = (cur_h + 2 - 3) / 2 + 1;
                    int nw = (cur_w + 2 - 3) / 2 + 1;
                    // Stride-2 downsample conv cannot use stride-1 row-strip streaming; reserve exact Ho*Wo scratch
                    track_stage(nh, nw, cur_c, cur_c, false, false);
                    cur_h = nh; cur_w = nw;
                    sh_stk.push_back(cur_h); sw_stk.push_back(cur_w); sc_stk.push_back(cur_c);
                }
            }
            if (cfg.has_mid) {
                track_stage(cur_h, cur_w, cur_c, cur_c, true);
            }
            need_ctrl = (size_t)B * (size_t)cur_h * cur_w * (size_t)cur_c * 4;
            int ns = (int)cfg.stages.size();
            int sk = (int)sc_stk.size();
            for (int s = 0; s < ns; ++s) {
                const auto& st = cfg.stages[ns - 1 - s];
                for (int r = 0; r < st.num_res + 1; ++r) {
                    int sc = sc_stk[--sk];
                    track_stage(cur_h, cur_w, cur_c + sc, st.c, st.has_attn != 0);
                    cur_c = st.c;
                }
                if (s < ns - 1) {
                    cur_h = sh_stk[sk - 1];
                    cur_w = sw_stk[sk - 1];
                    track_stage(cur_h, cur_w, cur_c, cur_c, false);
                }
            }
        }
        size_t need_ctx = (cfg.mode == MODE_UNET)
            ? (size_t)B * (size_t)std::max(S_ctx, 1) * (size_t)std::max(cfg.ctx_dim, 8) * 2
            : 256;
        // Also ensure d_tmp fits temb/add_emb GEMMs
        need_tmp = std::max(need_tmp, (size_t)B * (size_t)std::max({cfg.temb_dim, max_c, 64}) * 4);
        need_col = std::max(need_col, (size_t)B * (size_t)std::max({cfg.temb_dim, cfg.temb_in_dim, cfg.add_emb_in_dim, 64}) * 2);

        bool realloced = false;
        bool ok = true;
        auto cm = [&](void** p, size_t sz) {
            if (!ok) return;
            if (cudaMalloc(p, std::max<size_t>(sz, 256)) != cudaSuccess) { *p = nullptr; ok = false; }
        };
        if (cap_in < need_in) {
            realloced = true; cap_in = 0;
            free_dev(d_in); cm(&d_in, need_in);
            if (ok) cap_in = need_in;
        }
        if (ok && cap_a < need_a) {
            realloced = true; cap_a = 0;
            free_dev(d_a); cm(&d_a, need_a);
            if (ok) cap_a = need_a;
        }
        if (ok && cap_b < need_b) {
            realloced = true; cap_b = 0;
            free_dev(d_b); cm(&d_b, need_b);
            if (ok) cap_b = need_b;
        }
        if (ok && cap_d < need_d) {
            realloced = true; cap_d = 0;
            free_dev(d_d); cm(&d_d, need_d);
            if (ok) cap_d = need_d;
        }
        if (ok && cap_c < need_c_buf) {
            realloced = true; cap_c = 0;
            free_dev(d_c); cm(&d_c, need_c_buf);
            if (ok) cap_c = need_c_buf;
        }
        if (ok && cap_col < need_col) {
            realloced = true; cap_col = 0;
            free_dev(d_col); cm(&d_col, need_col);
            if (ok) cap_col = need_col;
        }
        if (ok && cap_tmp < need_tmp) {
            realloced = true; cap_tmp = 0;
            free_dev(d_tmp); cm(&d_tmp, need_tmp);
            if (ok) cap_tmp = need_tmp;
        }
        if (ok && need_ctrl > 0 && cap_ctrl < need_ctrl) {
            realloced = true; cap_ctrl = 0;
            free_dev(d_ctrl_mid); cm(&d_ctrl_mid, need_ctrl);
            if (ok) cap_ctrl = need_ctrl;
        }
        if (ok && need_qkv > 0 && cap_qkv < need_qkv) {
            realloced = true; cap_qkv = 0;
            free_dev(d_q); free_dev(d_k); free_dev(d_v); free_dev(d_ao);
            cm(&d_q, need_qkv); cm(&d_k, need_qkv / kv_part()); cm(&d_v, need_qkv / kv_part()); cm(&d_ao, need_qkv / ao_part());
            if (ok) cap_qkv = need_qkv;
        }
        if (ok && cap_ctx < need_ctx) {
            realloced = true; cap_ctx = 0;
            free_dev(d_ctx_f32); free_dev(d_ctx);
            cm(&d_ctx_f32, need_ctx * 2); cm(&d_ctx, need_ctx);
            if (ok) cap_ctx = need_ctx;
        }
        if (ok && cap_B < B) {
            realloced = true; cap_B = 0;
            int nb = std::max(B, 64);
            int td = std::max({cfg.temb_dim, cfg.temb_in_dim, cfg.add_emb_in_dim, max_c, 64});
            free_dev(d_ts); free_dev(d_temb); free_dev(d_temb_silu); free_dev(d_tproj); free_dev(d_aemb); free_dev(d_gn_stats);
            cm(&d_ts, (size_t)nb * 4);
            cm(&d_temb, (size_t)nb * td * 4);
            cm(&d_temb_silu, (size_t)nb * td * 2);
            cm(&d_tproj, (size_t)nb * td * 4);
            cm(&d_aemb, (size_t)nb * td * 4);
            cm(&d_gn_stats, (size_t)nb * std::max(cfg.gn_groups, 64) * 32 * 2 * sizeof(float));
            misc_bytes = (size_t)nb * 4 + (size_t)nb * td * (4 + 2 + 4 + 4) +
                         (size_t)nb * std::max(cfg.gn_groups, 64) * 32 * 2 * sizeof(float);
            if (ok) cap_B = nb;
        }
        if (ok && cfg.mode == MODE_UNET) {
            int cur_h = H, cur_w = W, cur_c = cfg.stages[0].c;
            int idx = 0;
            auto need_sk = [&](size_t bytes) {
                if (!ok) return;
                if ((int)d_skips.size() <= idx) { d_skips.resize(idx + 1, nullptr); cap_skips.resize(idx + 1, 0); }
                if (cap_skips[idx] < bytes) {
                    realloced = true; cap_skips[idx] = 0;
                    free_dev(d_skips[idx]); cm(&d_skips[idx], bytes);
                    if (ok) cap_skips[idx] = bytes;
                }
                ++idx;
            };
            need_sk((size_t)B * cur_h * cur_w * cur_c * unet_act_eb);
            for (const auto& st : cfg.stages) {
                for (int r = 0; r < st.num_res; ++r) {
                    cur_c = st.c;
                    need_sk((size_t)B * cur_h * cur_w * cur_c * unet_act_eb);
                }
                if (st.has_down) {
                    cur_h = (cur_h + 2 - 3) / 2 + 1;
                    cur_w = (cur_w + 2 - 3) / 2 + 1;
                    need_sk((size_t)B * cur_h * cur_w * cur_c * unet_act_eb);
                }
            }
        }
        if (realloced) { tfcuda::graph_clear(ctx); warmed_graphs.clear(); }
        return ok;
    }

    void save_skip(int idx, const void* src, size_t bytes) {
        cudaMemcpyAsync(d_skips[idx], src, bytes, cudaMemcpyDeviceToDevice, ctx.stream);
    }

    void launch_bar(const void* src, const void* bias, const void* gamma, const void* res,
                    void* dst32, void* dst16, int M, int C, int C_stride, int hb, int hg, int hr, int act) {
        void* args[] = { &src, &bias, &gamma, &res, &dst32, &dst16, &M, &C, &C_stride, &hb, &hg, &hr, &act };
        if ((C & 3) == 0 && (C_stride & 3) == 0 && fn_bias_act_res_vec4) {
            int C4 = C >> 2;
            launch(fn_bias_act_res_vec4, (uint32_t)((C4 + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        } else {
            launch(fn_bias_act_res, (uint32_t)((C + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        }
    }

    // dst [M, C] FP32 = A @ W^T + bias, plus res when given. cuBLASLt adds the bias, and a residual that already is in
    // dst, inside the product. Everything else goes through d_tmp and a second pass.
    void gemm_bias(const void* A, uint64_t w_off, uint64_t b_off, void* dst, const void* res,
                   int M, int C, int C_pad, int K, int act = 0) {
        if (C == C_pad && b_off && act == 0 && M > 4 && (!res || res == dst)) {
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, C, K, CUDA_R_16F, A, CUDA_R_16F, wptr(w_off), CUDA_R_32F, dst,
                                             1.0f, res ? 1.0f : 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(b_off), CUDA_R_32F);
            return;
        }
        gemm(A, wptr(w_off), d_tmp, M, C_pad, K, true);
        launch_bar(d_tmp, wptr(b_off), nullptr, res, dst, nullptr, M, C, C_pad, b_off != 0, 0, res != nullptr, act);
    }

    // Native FP16-output GEMM + FP16 bias + optional in-place FP16 residual (eliminates FP32 s1688 & globalKernel!).
    void gemm_bias_f16(const void* A, uint64_t w_off, uint64_t b_off, void* dst16, const void* res16,
                       int M, int C, int C_pad, int K) {
        const void* b16 = bptr16(b_off);
        if (C == C_pad && b16 && M > 4 && (!res16 || res16 == dst16)) {
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, C, K, CUDA_R_16F, A, CUDA_R_16F, wptr(w_off), CUDA_R_16F, dst16,
                                             1.0f, res16 ? 1.0f : 0.0f, CUBLASLT_EPILOGUE_BIAS, b16, CUDA_R_16F);
            return;
        }
        gemm(A, wptr(w_off), d_tmp, M, C_pad, K, true);
        if (b_off) {
            launch_bar(d_tmp, wptr(b_off), nullptr, nullptr, d_tmp, nullptr, M, C, C_pad, 1, 0, 0, 0);
        }
        int n = M * C;
        int nt = ((n & 3) == 0) ? (n >> 2) : n;
        void* args[] = { &d_tmp, &res16, &dst16, &n };
        launch(fn_f32_add_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
    }

    // FP16-activation UNet Conv2d: untouched Winograd coverage (#S38) + native FP16-output s16816 GEMMs!
    void conv2d_nhwc_f16(const void* src, void* dst_f16, uint64_t w_off, uint64_t b_off,
                         int B, int H, int W, int Ci, int Co, int Co_pad, int k, int s, int p,
                         const void* res_f16 = nullptr, bool src_is_f16 = true) {
        if (k == 3 && s == 1 && p == 1 && Co == Co_pad && src_is_f16 && wino_conv_pays(B, H, W, Ci, Co)) {
            if (const void* packed = packed_wino(w_off, Co, Ci)) {
                const void* bias = b_off ? wptr(b_off) : nullptr;
                const int places = B * (H / 16) * (W / 16);
                int band = wino_band(places, Ci, Co);
                void* args[] = { &src, &packed, &bias, &res_f16, &dst_f16, &B, &H, &W, &Co, &band };
                launch(fn_wino_conv[Ci], (uint32_t)(places * (Co / 32)), 1, 1, 256, 1, 1, args);
                return;
            }
        }
        int nH_chk = (H + 1) >> 1, nW_chk = (W + 1) >> 1;
        int P_chk = B * nH_chk * nW_chk;
        size_t out_f32_bytes = (size_t)B * (size_t)H * (size_t)W * (size_t)Co * 4;
        if (k == 3 && s == 1 && p == 1 && Co == Co_pad && H >= 8 && W >= 8 && P_chk <= 8192 &&
            (size_t)16 * (size_t)P_chk * (size_t)Ci * 2 <= cap_col &&
            (size_t)16 * (size_t)P_chk * (size_t)Co * 2 <= cap_tmp &&
            out_f32_bytes <= cap_col && fn_wino_in && fn_wino_out && fn_f32_add_f16) {
            pretransform_wino(w_off, Co, Ci);
            auto wit = wino_weights.find(w_off);
            if (wit != wino_weights.end()) {
                int P_tot = P_chk;
                int Ci4 = Ci >> 2, Co4 = Co >> 2;
                void* a_in[] = { &src, &d_col, &B, &H, &W, &Ci };
                CUfunction fin = (src_is_f16 && fn_wino_in_f16) ? fn_wino_in_f16 : fn_wino_in;
                uint32_t bx_i = (Ci4 <= 8) ? 8u : ((Ci4 <= 16) ? 16u : 32u);
                uint32_t by_i = 256u / bx_i;
                launch(fin, (uint32_t)((Ci4 + bx_i - 1) / bx_i), (uint32_t)((P_tot + by_i - 1) / by_i), 1, bx_i, by_i, 1, a_in);
                lt_failed |= !tfcuda::lt_gemm(
                    ctx, P_tot, Co, Ci, false, true,
                    CUDA_R_16F, d_col, Ci, CUDA_R_16F, wit->second, Ci, CUDA_R_16F, d_tmp, Co,
                    1.0f, 0.0f, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F,
                    16, (int64_t)P_tot * Ci, (int64_t)Co * Ci, (int64_t)P_tot * Co);
                const void* bp = b_off ? wptr(b_off) : nullptr;
                const void* null_res = nullptr;
                int act = 0;
                void* a_out[] = { &d_tmp, &bp, &null_res, &d_col, &B, &H, &W, &Co, &act };
                uint32_t bx_o = (Co4 <= 8) ? 8u : ((Co4 <= 16) ? 16u : 32u);
                uint32_t by_o = 256u / bx_o;
                launch(fn_wino_out, (uint32_t)((Co4 + bx_o - 1) / bx_o), (uint32_t)((P_tot + by_o - 1) / by_o), 1, bx_o, by_o, 1, a_out);
                int n = B * H * W * Co;
                int nt = ((n & 3) == 0) ? (n >> 2) : n;
                void* ac[] = { &d_col, &res_f16, &dst_f16, &n };
                launch(fn_f32_add_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, ac);
                return;
            }
        }
        int Ho = (H + 2 * p - k) / s + 1;
        int Wo = (W + 2 * p - k) / s + 1;
        int M = B * Ho * Wo;
        int K = k * k * Ci;
        if (k == 1 && s == 1 && p == 0) {
            if (src_is_f16) {
                gemm_bias_f16(src, w_off, b_off, dst_f16, res_f16, M, Co, Co_pad, Ci);
                return;
            }
            int n = M * Ci;
            int nt = ((n & 3) == 0) ? (n >> 2) : n;
            void* args[] = { &src, &d_col, &n };
            launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
            gemm_bias_f16(d_col, w_off, b_off, dst_f16, res_f16, M, Co, Co_pad, Ci);
            return;
        }
        if (k == 3 && s == 1 && p == 1 && ((size_t)M * (size_t)K * 2 > cap_col)) {
            size_t img_col_bytes = (size_t)H * (size_t)W * (size_t)K * 2;
            // Pack multiple whole batch images per chunk when >= 2 images fit inside capped cap_col (halves weight reads & split-K!).
            if (B > 1 && img_col_bytes * 2 <= cap_col) {
                int chunk_b = (int)std::min<size_t>((size_t)B, cap_col / std::max<size_t>(img_col_bytes, 1));
                for (int b0 = 0; b0 < B; b0 += chunk_b) {
                    int cb = std::min(chunk_b, B - b0);
                    int mc = cb * H * W;
                    const void* b_src = src_is_f16
                        ? (const void*)(static_cast<const uint16_t*>(src) + (size_t)b0 * (size_t)H * W * Ci)
                        : (const void*)(static_cast<const float*>(src) + (size_t)b0 * (size_t)H * W * Ci);
                    uint16_t* b_dst = static_cast<uint16_t*>(dst_f16) + (size_t)b0 * (size_t)H * W * Co;
                    const uint16_t* b_res = res_f16 ? (static_cast<const uint16_t*>(res_f16) + (size_t)b0 * (size_t)H * W * Co) : nullptr;
                    CnnIm2ColParams ip { cb, H, W, Ci, H, W, 3, 3, 1, 1, 1, 1, 1, 1 };
                    void* args[] = { &b_src, &d_col, &ip };
                    if (src_is_f16 && (Ci & 7) == 0 && fn_im2col_vec8_f16) {
                        int K8 = K >> 3;
                        launch(fn_im2col_vec8_f16, (uint32_t)((K8 + 31) / 32), clamp_gy((mc + 7) / 8), 1, 32, 8, 1, args);
                    } else if ((Ci & 3) == 0 && (src_is_f16 ? fn_im2col_vec4_f16 : fn_im2col_vec4)) {
                        int K4 = K >> 2;
                        launch(src_is_f16 ? fn_im2col_vec4_f16 : fn_im2col_vec4, (uint32_t)((K4 + 31) / 32), clamp_gy((mc + 7) / 8), 1, 32, 8, 1, args);
                    } else {
                        launch(fn_im2col, (uint32_t)((K + 31) / 32), clamp_gy((mc + 7) / 8), 1, 32, 8, 1, args);
                    }
                    gemm_bias_f16(d_col, w_off, b_off, b_dst, b_res, mc, Co, Co_pad, K);
                }
                return;
            }
            size_t row_col_bytes = (size_t)W * (size_t)K * 2;
            int max_rows_col = (int)std::max<size_t>(1, cap_col / std::max<size_t>(row_col_bytes, 1));
            int strip_max = std::max(1, std::min(H, max_rows_col));
            for (int b = 0; b < B; ++b) {
                const void* b_src = src_is_f16
                    ? (const void*)(static_cast<const uint16_t*>(src) + (size_t)b * (size_t)H * W * Ci)
                    : (const void*)(static_cast<const float*>(src) + (size_t)b * (size_t)H * W * Ci);
                uint16_t* b_dst = static_cast<uint16_t*>(dst_f16) + (size_t)b * (size_t)H * W * Co;
                const uint16_t* b_res = res_f16 ? (static_cast<const uint16_t*>(res_f16) + (size_t)b * (size_t)H * W * Co) : nullptr;
                for (int h0 = 0; h0 < H; h0 += strip_max) {
                    int sh = std::min(strip_max, H - h0);
                    int ms = sh * W;
                    void* sa[] = { &b_src, &d_col, &H, &W, &Ci, &h0, &sh };
                    if (src_is_f16 && (Ci & 3) == 0 && fn_im2col_strip_f16) {
                        int Kv = ((Ci & 7) == 0) ? (K >> 3) : (K >> 2);
                        launch(fn_im2col_strip_f16, (uint32_t)((Kv + 31) / 32), clamp_gy((ms + 7) / 8), 1, 32, 8, 1, sa);
                    } else if (!src_is_f16 && (Ci & 3) == 0) {
                        int K4 = K >> 2;
                        launch(fn_im2col_strip_vec4, (uint32_t)((K4 + 31) / 32), clamp_gy((ms + 7) / 8), 1, 32, 8, 1, sa);
                    } else {
                        launch(fn_im2col_strip_f32, (uint32_t)((K + 31) / 32), clamp_gy((ms + 7) / 8), 1, 32, 8, 1, sa);
                    }
                    size_t row_off = (size_t)h0 * (size_t)W * (size_t)Co;
                    gemm_bias_f16(d_col, w_off, b_off, b_dst + row_off, b_res ? (b_res + row_off) : nullptr, ms, Co, Co_pad, K);
                }
            }
            return;
        }
        CnnIm2ColParams ip { B, H, W, Ci, Ho, Wo, k, k, s, s, p, p, 1, 1 };
        void* args[] = { &src, &d_col, &ip };
        if (src_is_f16 && (Ci & 7) == 0 && fn_im2col_vec8_f16) {
            int K8 = K >> 3;
            launch(fn_im2col_vec8_f16, (uint32_t)((K8 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
        } else if ((Ci & 3) == 0 && (src_is_f16 ? fn_im2col_vec4_f16 : fn_im2col_vec4)) {
            int K4 = K >> 2;
            launch(src_is_f16 ? fn_im2col_vec4_f16 : fn_im2col_vec4, (uint32_t)((K4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
        } else {
            launch(fn_im2col, (uint32_t)((K + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
        }
        gemm_bias_f16(d_col, w_off, b_off, dst_f16, res_f16, M, Co, Co_pad, K);
    }

    void conv2d_nhwc(const void* src, void* dst_f32, uint64_t w_off, uint64_t b_off,
                     int B, int H, int W, int Ci, int Co, int Co_pad, int k, int s, int p,
                     int act = 0, const void* res = nullptr, bool src_is_f16 = false) {
        // FP16 Tensor Core Winograd F(2x2, 3x3) for moderate spatial tiles when scratch fits
        int nH_chk = (H + 1) >> 1, nW_chk = (W + 1) >> 1;
        int P_chk = B * nH_chk * nW_chk;
        if (k == 3 && s == 1 && p == 1 && Co == Co_pad && H >= 8 && W >= 8 && P_chk <= 8192 &&
            (size_t)16 * (size_t)P_chk * (size_t)Ci * 2 <= cap_col &&
            (size_t)16 * (size_t)P_chk * (size_t)Co * 2 <= cap_tmp && fn_wino_in && fn_wino_out) {
            pretransform_wino(w_off, Co, Ci);
            auto wit = wino_weights.find(w_off);
            if (wit != wino_weights.end()) {
                int P_tot = P_chk;
                int Ci4 = Ci >> 2, Co4 = Co >> 2;
                void* a_in[] = { &src, &d_col, &B, &H, &W, &Ci };
                CUfunction fin = (src_is_f16 && fn_wino_in_f16) ? fn_wino_in_f16 : fn_wino_in;
                uint32_t bx_i = (Ci4 <= 8) ? 8u : ((Ci4 <= 16) ? 16u : 32u);
                uint32_t by_i = 256u / bx_i;
                launch(fin, (uint32_t)((Ci4 + bx_i - 1) / bx_i), (uint32_t)((P_tot + by_i - 1) / by_i), 1, bx_i, by_i, 1, a_in);
                lt_failed |= !tfcuda::lt_gemm(
                    ctx, P_tot, Co, Ci, false, true,
                    CUDA_R_16F, d_col, Ci, CUDA_R_16F, wit->second, Ci, CUDA_R_16F, d_tmp, Co,
                    1.0f, 0.0f, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F,
                    16, (int64_t)P_tot * Ci, (int64_t)Co * Ci, (int64_t)P_tot * Co);
                const void* bp = b_off ? wptr(b_off) : nullptr;
                void* a_out[] = { &d_tmp, &bp, &res, &dst_f32, &B, &H, &W, &Co, &act };
                uint32_t bx_o = (Co4 <= 8) ? 8u : ((Co4 <= 16) ? 16u : 32u);
                uint32_t by_o = 256u / bx_o;
                launch(fn_wino_out, (uint32_t)((Co4 + bx_o - 1) / bx_o), (uint32_t)((P_tot + by_o - 1) / by_o), 1, bx_o, by_o, 1, a_out);
                return;
            }
        }
        // Tiled/Blocked Winograd F(2x2, 3x3) for SD VAE decoder ONLY (#S38): fits inside 16 MiB scratch with ZERO extra VRAM!
        if (cfg.mode == MODE_VAE && k == 3 && s == 1 && p == 1 && Co == Co_pad && H >= 8 && W >= 8 &&
            fn_wino_strip_in_f16 && fn_wino_strip_in_f32 && fn_wino_strip_out) {
            auto wit = wino_weights.find(w_off);
            if (wit != wino_weights.end()) {
                size_t tr_col = (size_t)16 * (size_t)nW_chk * (size_t)Ci * 2;
                size_t tr_tmp = (size_t)16 * (size_t)nW_chk * (size_t)Co * 2;
                int strip_th = (int)std::min({(size_t)nH_chk, cap_col / std::max<size_t>(tr_col, 1),
                                              cap_tmp / std::max<size_t>(tr_tmp, 1)});
                if (strip_th >= 1) {
                    int Ci4 = Ci >> 2, Co4 = Co >> 2;
                    uint32_t bx_i = (Ci4 <= 8) ? 8u : ((Ci4 <= 16) ? 16u : 32u);
                    uint32_t by_i = 256u / bx_i;
                    uint32_t bx_o = (Co4 <= 8) ? 8u : ((Co4 <= 16) ? 16u : 32u);
                    uint32_t by_o = 256u / bx_o;
                    const void* bp = b_off ? wptr(b_off) : nullptr;
                    CUfunction fin = src_is_f16 ? fn_wino_strip_in_f16 : fn_wino_strip_in_f32;
                    for (int b = 0; b < B; ++b) {
                        const void* b_src = src_is_f16
                            ? (const void*)(static_cast<const uint16_t*>(src) + (size_t)b * (size_t)H * W * Ci)
                            : (const void*)(static_cast<const float*>(src) + (size_t)b * (size_t)H * W * Ci);
                        void* b_dst = static_cast<float*>(dst_f32) + (size_t)b * (size_t)H * W * Co;
                        const void* b_res = res ? (static_cast<const float*>(res) + (size_t)b * (size_t)H * W * Co) : nullptr;
                        for (int th0 = 0; th0 < nH_chk; th0 += strip_th) {
                            int sth = std::min(strip_th, nH_chk - th0);
                            int P_s = sth * nW_chk;
                            void* a_in[] = { &b_src, &d_col, &H, &W, &Ci, &th0, &sth };
                            launch(fin, (uint32_t)((Ci4 + bx_i - 1) / bx_i), clamp_gy((P_s + (int)by_i - 1) / (int)by_i), 1, bx_i, by_i, 1, a_in);
                            lt_failed |= !tfcuda::lt_gemm(
                                ctx, P_s, Co, Ci, false, true,
                                CUDA_R_16F, d_col, Ci, CUDA_R_16F, wit->second, Ci, CUDA_R_16F, d_tmp, Co,
                                1.0f, 0.0f, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F,
                                16, (int64_t)P_s * Ci, (int64_t)Co * Ci, (int64_t)P_s * Co);
                            void* a_out[] = { &d_tmp, &bp, &b_res, &b_dst, &H, &W, &Co, &th0, &sth, &act };
                            launch(fn_wino_strip_out, (uint32_t)((Co4 + bx_o - 1) / bx_o), clamp_gy((P_s + (int)by_o - 1) / (int)by_o), 1, bx_o, by_o, 1, a_out);
                        }
                    }
                    return;
                }
            }
        }
        int Ho = (H + 2 * p - k) / s + 1;
        int Wo = (W + 2 * p - k) / s + 1;
        int M = B * Ho * Wo;
        int K = k * k * Ci;
        // Token-chunk exact streaming for 1x1 conv when FP16 cast or d_tmp exceeds capped scratch!
        if (k == 1 && s == 1 && p == 0 &&
            ((!src_is_f16 && (size_t)M * (size_t)Ci * 2 > cap_col) || (size_t)M * (size_t)Co_pad * 4 > cap_tmp)) {
            int max_m_col = src_is_f16 ? M : (int)std::max<size_t>(1, cap_col / std::max<size_t>((size_t)Ci * 2, 1));
            int max_m_tmp = (int)std::max<size_t>(1, cap_tmp / std::max<size_t>((size_t)Co_pad * 4, 1));
            int chunk_m = std::max(1, std::min({M, max_m_col, max_m_tmp}));
            for (int m0 = 0; m0 < M; m0 += chunk_m) {
                int mc = std::min(chunk_m, M - m0);
                const void* gemm_a = nullptr;
                if (src_is_f16) {
                    gemm_a = static_cast<const uint16_t*>(src) + (size_t)m0 * (size_t)Ci;
                } else {
                    const void* s_ptr = static_cast<const float*>(src) + (size_t)m0 * (size_t)Ci;
                    int n = mc * Ci;
                    int nt = ((n & 3) == 0) ? (n >> 2) : n;
                    void* args[] = { &s_ptr, &d_col, &n };
                    launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
                    gemm_a = d_col;
                }
                void* dst_slice = static_cast<float*>(dst_f32) + (size_t)m0 * (size_t)Co;
                const void* res_slice = res ? (static_cast<const float*>(res) + (size_t)m0 * (size_t)Co) : nullptr;
                gemm_bias(gemm_a, w_off, b_off, dst_slice, res_slice, mc, Co, Co_pad, Ci, act);
            }
            return;
        }
        // Row-strip exact streaming for 3x3 stride-1 conv (any B) when im2col or d_tmp exceeds capped scratch!
        if (k == 3 && s == 1 && p == 1 &&
            ((size_t)M * (size_t)K * 2 > cap_col || (size_t)M * (size_t)Co_pad * 4 > cap_tmp)) {
            size_t row_col_bytes = (size_t)W * (size_t)K * 2;
            size_t row_tmp_bytes = (size_t)W * (size_t)Co_pad * 4;
            int max_rows_col = (int)std::max<size_t>(1, cap_col / std::max<size_t>(row_col_bytes, 1));
            int max_rows_tmp = (int)std::max<size_t>(1, cap_tmp / std::max<size_t>(row_tmp_bytes, 1));
            int strip_max = std::max(1, std::min({H, max_rows_col, max_rows_tmp}));
            for (int b = 0; b < B; ++b) {
                const void* b_src = src_is_f16
                    ? (const void*)(static_cast<const uint16_t*>(src) + (size_t)b * (size_t)H * W * Ci)
                    : (const void*)(static_cast<const float*>(src) + (size_t)b * (size_t)H * W * Ci);
                float* b_dst = static_cast<float*>(dst_f32) + (size_t)b * (size_t)H * W * Co;
                const float* b_res = res ? (static_cast<const float*>(res) + (size_t)b * (size_t)H * W * Co) : nullptr;
                for (int h0 = 0; h0 < H; h0 += strip_max) {
                    int sh = std::min(strip_max, H - h0);
                    int ms = sh * W;
                    void* sa[] = { &b_src, &d_col, &H, &W, &Ci, &h0, &sh };
                    if (src_is_f16 && (Ci & 3) == 0 && fn_im2col_strip_f16) {
                        int Kv = ((Ci & 7) == 0) ? (K >> 3) : (K >> 2);
                        launch(fn_im2col_strip_f16, (uint32_t)((Kv + 31) / 32), clamp_gy((ms + 7) / 8), 1, 32, 8, 1, sa);
                    } else if (!src_is_f16 && (Ci & 3) == 0) {
                        int K4 = K >> 2;
                        launch(fn_im2col_strip_vec4, (uint32_t)((K4 + 31) / 32), clamp_gy((ms + 7) / 8), 1, 32, 8, 1, sa);
                    } else {
                        launch(fn_im2col_strip_f32, (uint32_t)((K + 31) / 32), clamp_gy((ms + 7) / 8), 1, 32, 8, 1, sa);
                    }
                    size_t row_off = (size_t)h0 * (size_t)W * (size_t)Co;
                    void* dst_slice = b_dst + row_off;
                    const void* res_slice = b_res ? (b_res + row_off) : nullptr;
                    gemm_bias(d_col, w_off, b_off, dst_slice, res_slice, ms, Co, Co_pad, K, act);
                }
            }
            return;
        }
        const void* gemm_a = d_col;
        if (k == 1 && s == 1 && p == 0) {
            if (src_is_f16) {
                gemm_a = src;
            } else {
                int n = M * Ci;
                void* args[] = { &src, &d_col, &n };
                int nt = ((n & 3) == 0) ? (n >> 2) : n;
                launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
            }
        } else {
            CnnIm2ColParams ip { B, H, W, Ci, Ho, Wo, k, k, s, s, p, p, 1, 1 };
            void* args[] = { &src, &d_col, &ip };
            if ((Ci & 3) == 0 && (src_is_f16 ? fn_im2col_vec4_f16 : fn_im2col_vec4)) {
                int K4 = K >> 2;
                launch(src_is_f16 ? fn_im2col_vec4_f16 : fn_im2col_vec4, (uint32_t)((K4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
            } else {
                launch(fn_im2col, (uint32_t)((K + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
            }
        }
        gemm_bias(gemm_a, w_off, b_off, dst_f32, res, M, Co, Co_pad, K, act);
    }

    void conv2d_up2x_nhwc(const void* src, void* dst_f32, uint64_t w_off, uint64_t b_off,
                          int B, int H_in, int W_in, int H_out, int W_out, int C) {
        // Fused Nearest2x + Tiled Winograd F(2x2, 3x3) for SD VAE decoder ONLY (#S38)
        if (cfg.mode == MODE_VAE && H_out >= 8 && W_out >= 8 && (C & 3) == 0 &&
            fn_wino_up2x_strip_in && fn_wino_strip_out) {
            auto wit = wino_weights.find(w_off);
            if (wit != wino_weights.end()) {
                int nH = (H_out + 1) >> 1, nW = (W_out + 1) >> 1;
                size_t tr_bytes = (size_t)16 * (size_t)nW * (size_t)C * 2;
                int strip_th = (int)std::min({(size_t)nH, cap_col / std::max<size_t>(tr_bytes, 1),
                                              cap_tmp / std::max<size_t>(tr_bytes, 1)});
                if (strip_th >= 1) {
                    int C4 = C >> 2;
                    uint32_t bx = (C4 <= 8) ? 8u : ((C4 <= 16) ? 16u : 32u);
                    uint32_t by = 256u / bx;
                    const void* bp = b_off ? wptr(b_off) : nullptr;
                    const void* null_res = nullptr;
                    int act = 0;
                    for (int b = 0; b < B; ++b) {
                        const void* b_src = static_cast<const float*>(src) + (size_t)b * (size_t)H_in * W_in * C;
                        void* b_dst = static_cast<float*>(dst_f32) + (size_t)b * (size_t)H_out * W_out * C;
                        for (int th0 = 0; th0 < nH; th0 += strip_th) {
                            int sth = std::min(strip_th, nH - th0);
                            int P_s = sth * nW;
                            void* a_in[] = { &b_src, &d_col, &H_in, &W_in, &H_out, &W_out, &C, &th0, &sth };
                            launch(fn_wino_up2x_strip_in, (uint32_t)((C4 + bx - 1) / bx), clamp_gy((P_s + (int)by - 1) / (int)by), 1, bx, by, 1, a_in);
                            lt_failed |= !tfcuda::lt_gemm(
                                ctx, P_s, C, C, false, true,
                                CUDA_R_16F, d_col, C, CUDA_R_16F, wit->second, C, CUDA_R_16F, d_tmp, C,
                                1.0f, 0.0f, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F,
                                16, (int64_t)P_s * C, (int64_t)C * C, (int64_t)P_s * C);
                            void* a_out[] = { &d_tmp, &bp, &null_res, &b_dst, &H_out, &W_out, &C, &th0, &sth, &act };
                            launch(fn_wino_strip_out, (uint32_t)((C4 + bx - 1) / bx), clamp_gy((P_s + (int)by - 1) / (int)by), 1, bx, by, 1, a_out);
                        }
                    }
                    return;
                }
            }
        }
        int K = 9 * C;
        size_t row_col_bytes = (size_t)W_out * (size_t)K * 2;
        size_t row_tmp_bytes = (size_t)W_out * (size_t)C * 4;
        int max_rows_col = (int)std::max<size_t>(1, cap_col / std::max<size_t>(row_col_bytes, 1));
        int max_rows_tmp = (int)std::max<size_t>(1, cap_tmp / std::max<size_t>(row_tmp_bytes, 1));
        int strip_max = std::max(1, std::min({H_out, max_rows_col, max_rows_tmp}));
        const void* bp = wptr(b_off);
        const void* gp = nullptr;
        void* null16 = nullptr;
        int hb = (b_off != 0), hg = 0, hr = 0, act = 0;
        for (int b = 0; b < B; ++b) {
            const float* b_src = static_cast<const float*>(src) + (size_t)b * (size_t)H_in * W_in * C;
            float* b_dst = static_cast<float*>(dst_f32) + (size_t)b * (size_t)H_out * W_out * C;
            for (int h0 = 0; h0 < H_out; h0 += strip_max) {
                int sh = std::min(strip_max, H_out - h0);
                int ms = sh * W_out;
                void* sa[] = { &b_src, &d_col, &H_in, &W_in, &H_out, &W_out, &C, &h0, &sh };
                if ((C & 3) == 0 && fn_im2col_up2x_strip_vec4) {
                    int K4 = K >> 2;
                    launch(fn_im2col_up2x_strip_vec4, (uint32_t)((K4 + 31) / 32), clamp_gy((ms + 7) / 8), 1, 32, 8, 1, sa);
                } else {
                    launch(fn_im2col_up2x_strip_f32, (uint32_t)((K + 31) / 32), clamp_gy((ms + 7) / 8), 1, 32, 8, 1, sa);
                }
                gemm(d_col, wptr(w_off), d_tmp, ms, C, K, true);
                void* dst_slice = b_dst + (size_t)h0 * (size_t)W_out * (size_t)C;
                launch_bar(d_tmp, bp, gp, nullptr, dst_slice, null16, ms, C, C, hb, hg, hr, act);
            }
        }
    }

    void run_vae_mid_attn(void* cur, void* alt, int B, int H, int W, int C) {
        int HW = H * W, M = B * HW;
        size_t qsz = (size_t)M * (size_t)C * 2;
        void *pq = d_q, *pk = d_k, *pv = d_v, *pao = d_ao;
        if (cap_qkv < qsz) {
            char* base = static_cast<char*>(alt);
            pq = base; pk = base + qsz; pv = base + 2 * qsz; pao = base + 3 * qsz;
        }
        run_groupnorm(cur, va_gn_w, va_gn_b, d_c, d_col, B, HW, C, 0, cfg.gn_eps);
        gemm(d_col, wptr(va_q), pq, M, C, C, false);
        gemm(d_col, wptr(va_k), pk, M, C, C, false);
        gemm(d_col, wptr(va_v), pv, M, C, C, false);
        auto addb = [&](void* buf, uint64_t bo) {
            const void* bp = wptr(bo);
            void* a[] = { &buf, &bp, &M, &C };
            launch(fn_add_bias16, (uint32_t)((C + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, a);
        };
        addb(pq, va_qb); addb(pk, va_kb); addb(pv, va_vb);
        float sc = 1.0f / std::sqrt((float)C);
        if (C <= 160) {
            fa2.run(ctx, pq, pk, pv, pao, B, HW, HW, 1, 1, C, 0, sc);
        } else {
            // Blocked Tensor Core GEMM -> Scaled Softmax -> GEMM (fits inside 16 MiB scratch for any B & HW!)
            size_t row_tmp = (size_t)HW * 4;
            size_t row_col = (size_t)HW * 2;
            int qb_cap = (int)std::max<size_t>(1, std::min(cap_tmp / std::max<size_t>(row_tmp, 1),
                                                           cap_col / std::max<size_t>(row_col, 1)));
            int qb_max = std::min({HW, qb_cap, (int)kVaeAttnRows});
            float prob_scale = (HW > 4096 && fn_softmax_scaled) ? 1024.0f : 1.0f;
            float inv_ps = 1.0f / prob_scale;
            uint32_t tpg = (HW >= 256) ? 256 : 128;
            for (int b = 0; b < B; ++b) {
                size_t base = (size_t)b * (size_t)HW * (size_t)C;
                const uint16_t* kb = static_cast<const uint16_t*>(pk) + base;
                const uint16_t* vb = static_cast<const uint16_t*>(pv) + base;
                for (int q0 = 0; q0 < HW; q0 += qb_max) {
                    int qb = std::min(qb_max, HW - q0);
                    const uint16_t* q_ptr = static_cast<const uint16_t*>(pq) + base + (size_t)q0 * (size_t)C;
                    uint16_t* ao_ptr = static_cast<uint16_t*>(pao) + base + (size_t)q0 * (size_t)C;
                    lt_failed |= !tfcuda::lt_gemm(
                        ctx, qb, HW, C, false, true,
                        CUDA_R_16F, q_ptr, C, CUDA_R_16F, kb, C, CUDA_R_32F, d_tmp, HW);
                    if (fn_softmax_scaled && prob_scale != 1.0f) {
                        void* sa[] = { &d_tmp, &d_col, &qb, &HW, &sc, &prob_scale };
                        launch(fn_softmax_scaled, (uint32_t)qb, 1, 1, tpg, 1, 1, sa);
                    } else {
                        void* sa[] = { &d_tmp, &d_col, &qb, &HW, &sc };
                        launch(fn_softmax, (uint32_t)qb, 1, 1, tpg, 1, 1, sa);
                    }
                    lt_failed |= !tfcuda::lt_gemm(
                        ctx, qb, C, HW, false, false,
                        CUDA_R_16F, d_col, HW, CUDA_R_16F, vb, C, CUDA_R_16F, ao_ptr, C, inv_ps);
                }
            }
        }
        gemm(pao, wptr(va_o), d_tmp, M, C, C, true);
        launch_bar(d_tmp, wptr(va_ob), nullptr, cur, alt, nullptr, M, C, C, 1, 0, 1, 0);
    }

    // FP16-activation ResBlock for MODE_UNET: returns pointer holding the result (x_out if has_skip else x_in in-place!).
    void* run_resblock_f16(ResBlockOffs& rb, void* x_in, void* x_out, int B, int H, int W) {
        int HW = H * W;
        run_groupnorm_f16(x_in, rb.gn1_w, rb.gn1_b, d_c, B, HW, rb.c_in, 2, cfg.gn_eps);
        conv2d_nhwc_f16(d_c, x_out, rb.c1_w, rb.c1_b, B, H, W, rb.c_in, rb.c_out, rb.c_out, 3, 1, 1, nullptr, true);
        if (rb.has_temb) {
            gemm(d_temb_silu, wptr(rb.t_w), d_tproj, B, rb.c_out, cfg.temb_dim, true);
            const void* tb = wptr(rb.t_b);
            int M = B * HW;
            void* args[] = { &x_out, &d_tproj, &tb, &B, &HW, &rb.c_out };
            int cw = ((rb.c_out & 3) == 0) ? (rb.c_out >> 2) : rb.c_out;
            launch(fn_add_temb_f16, (uint32_t)((cw + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        }
        run_groupnorm_f16(x_out, rb.gn2_w, rb.gn2_b, d_c, B, HW, rb.c_out, 2, cfg.gn_eps);
        if (rb.has_skip) {
            conv2d_nhwc_f16(x_in, x_out, rb.sk_w, rb.sk_b, B, H, W, rb.c_in, rb.c_out, rb.c_out, 1, 1, 0, nullptr, true);
            conv2d_nhwc_f16(d_c, x_out, rb.c2_w, rb.c2_b, B, H, W, rb.c_out, rb.c_out, rb.c_out, 3, 1, 1, x_out, true);
            return x_out;
        }
        conv2d_nhwc_f16(d_c, x_in, rb.c2_w, rb.c2_b, B, H, W, rb.c_out, rb.c_out, rb.c_out, 3, 1, 1, x_in, true);
        return x_in;
    }

    void run_attn_f16(void* q, void* k, void* v, void* out, int B, int Sq, int Sk, int H, int Dh, float scale) {
        if (Dh == 40 && fn_fa2_hd40_bq128 && Sq >= 256 &&
            ((H * 40) & 7) == 0 && ((((size_t)k | (size_t)v) & 15u) == 0u)) {
            void* a[] = { &q, &k, &v, &out, &B, &Sq, &Sk, &H, &H, &scale };
            launch(fn_fa2_hd40_bq128, (uint32_t)((Sq + 127) / 128), (uint32_t)H, (uint32_t)B, 256, 1, 1, a);
            return;
        }
        (Dh == 40 ? fa2_hd40 : fa2).run(ctx, q, k, v, out, B, Sq, Sk, H, H, Dh, 0, scale);
    }

    // d_ao [B S, C] = self-attention of the normed rows in d_col [B S, C], with V made transposed. False: not for this
    // size, or for a card with fast memory, where nobody has seen a gain over the kernels with shared memory yet.
    bool self_attn(const TfBlockOffs& blk, int B, int S, int C, int H, int Dh, float scale) {
        auto it = fn_self_attn.find(Dh);
        const int queries = Dh == 40 ? 256 : 128;   // of a block
        if (it == fn_self_attn.end() || S % queries != 0 || H * Dh != C || !slow_memory()) return false;
        const int M = B * S;
        const void *q = d_q, *k = d_k;
        int stride = C;
        if (blk.sa_k == blk.sa_q + (uint64_t)C * (uint64_t)C * 2ULL) {   // one product makes Q and K side by side
            stride = 2 * C;
            k = (const char*)d_q + (size_t)C * 2;
            gemm(d_col, wptr(blk.sa_q), d_q, M, 2 * C, C, false);
        } else {
            gemm(d_col, wptr(blk.sa_q), d_q, M, C, C, false);
            gemm(d_col, wptr(blk.sa_k), d_k, M, C, C, false);
        }
        gemm(wptr(blk.sa_v), d_col, d_v, C, M, C, false);
        void* args[] = { &q, &k, &d_v, &d_ao, &B, &S, &H, &stride, &scale };
        launch(it->second, (uint32_t)(S / queries), (uint32_t)H, (uint32_t)B, 128, 1, 1, args);
        return true;
    }

    // d_ao [M, ff_dim] = GEGLU of the normed rows in d_col [M, C].
    void ff_gate(const TfBlockOffs& blk, int M, int C, int ff_dim) {
        const void* bias = wptr(blk.ff1_b);
        auto it = fn_ff_gate.find(C);
        // One kernel saves writing 8 C numbers for a row and reading them back. It reads the smaller of the two matrices
        // once for every tile of the larger one, so that the smaller one has to stay in the L2 cache. With fewer rows
        // than channels, or with fast memory, the library gains more by its own tiles.
        int rows_first = M < 8 * C ? 1 : 0;
        const double smaller = 2.0 * C * std::min(M, 8 * C);
        if (it != fn_ff_gate.end() && ff_dim == 4 * C && M % 256 == 0 && M >= C && slow_memory() &&
            smaller < 0.75 * ctx.l2_bytes) {
            const void* w = wptr(blk.ff1_w);
            void* args[] = { &d_col, &w, &bias, &d_ao, &M, &rows_first };
            launch(it->second, (uint32_t)(M / 256) * (uint32_t)(ff_dim / 64), 1, 1, 256, 1, 1, args);
            return;
        }
        gemm(d_col, wptr(blk.ff1_w), d_q, M, 2 * ff_dim, C, false);
        void* args[] = { &d_q, &bias, &d_ao, &M, &ff_dim };
        int fw = ((ff_dim & 7) == 0) ? (ff_dim >> 3) : ff_dim;
        launch(fn_geglu, (uint32_t)((fw + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
    }

    void run_spatial_tf_f16(SpatialTfOffs& tf, void* x_io, int B, int H, int W, int S_ctx) {
        int HW = H * W, M = B * HW, C = tf.c;
        uint32_t tpg = (C >= 512) ? 256 : 128;
        run_groupnorm_f16(x_io, tf.gn_w, tf.gn_b, d_col, B, HW, C, 0, cfg.tf_gn_eps);
        float scale = 1.0f / std::sqrt((float)tf.head_dim);
        // Deep SpatialTransformers (SDXL depth >= 2, up to 70 blocks) use native FP16 residual stream
        // so sa_o / xa_o / ff2 run Ampere s16816 FP16-output GEMMs instead of FP32 s1688 (matches stock FP16).
        // Shallow SD 1.5 blocks (depth == 1) keep FP32 d_d unchanged.
        if (tf.depth >= 2 && fn_ln_f16) {
            gemm_bias_f16(d_col, tf.pin_w, tf.pin_b, d_d, nullptr, M, C, C, C);
            float eps = 1e-5f;
            for (int i = 0; i < tf.depth; ++i) {
                const auto& blk = tf.blocks[i];
                {
                    const void* lw = wptr(blk.ln1_w), *lb = wptr(blk.ln1_b);
                    void* args[] = { &d_d, &lw, &lb, &d_col, &M, &C, &eps };
                    launch(fn_ln_f16, (uint32_t)M, 1, 1, tpg, 1, 1, args);
                }
                const bool fused_sa_qkv = fn_split3_f16 && ((C & 7) == 0) &&
                    (blk.sa_k == blk.sa_q + (uint64_t)C * (uint64_t)C * 2ULL) &&
                    (blk.sa_v == blk.sa_k + (uint64_t)C * (uint64_t)C * 2ULL);
                if (self_attn(blk, B, HW, C, tf.heads, tf.head_dim, scale)) {
                    gemm_bias_f16(d_ao, blk.sa_o, blk.sa_ob, d_d, d_d, M, C, C, C);
                } else if (fused_sa_qkv) {
                    gemm(d_col, wptr(blk.sa_q), d_q, M, 3 * C, C, false);
                    if (tf.head_dim == 64 && fn_fa2_hd64_qkv) {
                        void* fa[] = { &d_q, &d_ao, &B, &HW, &tf.heads, &scale };
                        launch(fn_fa2_hd64_qkv, (uint32_t)((HW + 63) / 64), (uint32_t)tf.heads, (uint32_t)B, 128, 1, 1, fa);
                        gemm_bias_f16(d_ao, blk.sa_o, blk.sa_ob, d_d, d_d, M, C, C, C);
                    } else {
                        int C8 = C >> 3;
                        void* sa[] = { &d_q, &d_ao, &d_k, &d_v, &M, &C };
                        launch(fn_split3_f16, (uint32_t)((C8 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, sa);
                        run_attn_f16(d_ao, d_k, d_v, d_q, B, HW, HW, tf.heads, tf.head_dim, scale);
                        gemm_bias_f16(d_q, blk.sa_o, blk.sa_ob, d_d, d_d, M, C, C, C);
                    }
                } else {
                    gemm(d_col, wptr(blk.sa_q), d_q, M, C, C, false);
                    gemm(d_col, wptr(blk.sa_k), d_k, M, C, C, false);
                    gemm(d_col, wptr(blk.sa_v), d_v, M, C, C, false);
                    run_attn_f16(d_q, d_k, d_v, d_ao, B, HW, HW, tf.heads, tf.head_dim, scale);
                    gemm_bias_f16(d_ao, blk.sa_o, blk.sa_ob, d_d, d_d, M, C, C, C);
                }
                {
                    const void* lw = wptr(blk.ln2_w), *lb = wptr(blk.ln2_b);
                    void* args[] = { &d_d, &lw, &lb, &d_col, &M, &C, &eps };
                    launch(fn_ln_f16, (uint32_t)M, 1, 1, tpg, 1, 1, args);
                }
                gemm(d_col, wptr(blk.xa_q), d_q, M, C, C, false);
                int M_ctx = B * S_ctx;
                const bool fused_xa_kv = fn_split2_f16 && ((C & 7) == 0) &&
                    (blk.xa_v == blk.xa_k + (uint64_t)C * (uint64_t)cfg.ctx_dim * 2ULL);
                if (fused_xa_kv) {
                    gemm(d_ctx, wptr(blk.xa_k), d_ao, M_ctx, 2 * C, cfg.ctx_dim, false);
                    int C8 = C >> 3;
                    void* ka[] = { &d_ao, &d_k, &d_v, &M_ctx, &C };
                    launch(fn_split2_f16, (uint32_t)((C8 + 31) / 32), clamp_gy((M_ctx + 7) / 8), 1, 32, 8, 1, ka);
                } else {
                    gemm(d_ctx, wptr(blk.xa_k), d_k, M_ctx, C, cfg.ctx_dim, false);
                    gemm(d_ctx, wptr(blk.xa_v), d_v, M_ctx, C, cfg.ctx_dim, false);
                }
                run_attn_f16(d_q, d_k, d_v, d_ao, B, HW, S_ctx, tf.heads, tf.head_dim, scale);
                gemm_bias_f16(d_ao, blk.xa_o, blk.xa_ob, d_d, d_d, M, C, C, C);
                {
                    const void* lw = wptr(blk.ln3_w), *lb = wptr(blk.ln3_b);
                    void* args[] = { &d_d, &lw, &lb, &d_col, &M, &C, &eps };
                    launch(fn_ln_f16, (uint32_t)M, 1, 1, tpg, 1, 1, args);
                }
                ff_gate(blk, M, C, tf.ff_dim);
                gemm_bias_f16(d_ao, blk.ff2_w, blk.ff2_b, d_d, d_d, M, C, C, tf.ff_dim);
            }
            gemm_bias_f16(d_d, tf.pout_w, tf.pout_b, x_io, x_io, M, C, C, C);
            return;
        }
        // Keep internal SpatialTransformer residual stream d_d in FP32 so SD 1.5 blocks
        // preserve strict zero-slack D2 parity <= stock FP16 across all seeds and batch sizes.
        gemm_bias(d_col, tf.pin_w, tf.pin_b, d_d, nullptr, M, C, C, C);
        for (int i = 0; i < tf.depth; ++i) {
            const auto& blk = tf.blocks[i];
            // 1. Self-Attention
            {
                const void* lw = wptr(blk.ln1_w), *lb = wptr(blk.ln1_b);
                void* null32 = nullptr;
                float eps = 1e-5f;
                void* args[] = { &d_d, &lw, &lb, &null32, &d_col, &M, &C, &eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
            }
            if (!self_attn(blk, B, HW, C, tf.heads, tf.head_dim, scale)) {
                gemm(d_col, wptr(blk.sa_q), d_q, M, C, C, false);
                gemm(d_col, wptr(blk.sa_k), d_k, M, C, C, false);
                gemm(d_col, wptr(blk.sa_v), d_v, M, C, C, false);
                run_attn_f16(d_q, d_k, d_v, d_ao, B, HW, HW, tf.heads, tf.head_dim, scale);
            }
            gemm_bias(d_ao, blk.sa_o, blk.sa_ob, d_d, d_d, M, C, C, C);
            // 2. Cross-Attention
            {
                const void* lw = wptr(blk.ln2_w), *lb = wptr(blk.ln2_b);
                void* null32 = nullptr;
                float eps = 1e-5f;
                void* args[] = { &d_d, &lw, &lb, &null32, &d_col, &M, &C, &eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
            }
            gemm(d_col, wptr(blk.xa_q), d_q, M, C, C, false);
            gemm(d_ctx, wptr(blk.xa_k), d_k, B * S_ctx, C, cfg.ctx_dim, false);
            gemm(d_ctx, wptr(blk.xa_v), d_v, B * S_ctx, C, cfg.ctx_dim, false);
            run_attn_f16(d_q, d_k, d_v, d_ao, B, HW, S_ctx, tf.heads, tf.head_dim, scale);
            gemm_bias(d_ao, blk.xa_o, blk.xa_ob, d_d, d_d, M, C, C, C);
            // 3. GEGLU FFN
            {
                const void* lw = wptr(blk.ln3_w), *lb = wptr(blk.ln3_b);
                void* null32 = nullptr;
                float eps = 1e-5f;
                void* args[] = { &d_d, &lw, &lb, &null32, &d_col, &M, &C, &eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
            }
            ff_gate(blk, M, C, tf.ff_dim);
            gemm_bias(d_ao, blk.ff2_w, blk.ff2_b, d_d, d_d, M, C, C, tf.ff_dim);
        }
        {
            int n = M * C;
            int nt = ((n & 3) == 0) ? (n >> 2) : n;
            void* ca[] = { &d_d, &d_col, &n };
            launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, ca);
        }
        gemm_bias_f16(d_col, tf.pout_w, tf.pout_b, x_io, x_io, M, C, C, C);
    }

    void run_resblock(ResBlockOffs& rb, void* x_in, void* x_out, int B, int H, int W) {
        int HW = H * W;
        bool f16_c1 = ((rb.c_in & 3) == 0);
        bool f16_c2 = ((rb.c_out & 3) == 0);
        // GN1 + SiLU -> FP16 d_c (2x less DRAM traffic for GN write & Conv1 read!)
        run_groupnorm(x_in, rb.gn1_w, rb.gn1_b, f16_c1 ? nullptr : d_c, f16_c1 ? d_c : nullptr, B, HW, rb.c_in, 2, cfg.gn_eps);
        // Conv1 (3x3) -> x_out (x_out != x_in, eliminating redundant full-size d_d buffer -> Spec N6 VRAM!)
        conv2d_nhwc(d_c, x_out, rb.c1_w, rb.c1_b, B, H, W, rb.c_in, rb.c_out, rb.c_out, 3, 1, 1, 0, nullptr, f16_c1);
        // Optional temb projection + add
        if (rb.has_temb) {
            gemm(d_temb_silu, wptr(rb.t_w), d_tproj, B, rb.c_out, cfg.temb_dim, true);
            const void* tb = wptr(rb.t_b);
            int M = B * HW;
            void* args[] = { &x_out, &d_tproj, &tb, &B, &HW, &rb.c_out };
            int cw = ((rb.c_out & 3) == 0) ? (rb.c_out >> 2) : rb.c_out;
            launch(fn_add_temb, (uint32_t)((cw + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        }
        // GN2 + SiLU -> FP16 d_c (x_out is now free!)
        run_groupnorm(x_out, rb.gn2_w, rb.gn2_b, f16_c2 ? nullptr : d_c, f16_c2 ? d_c : nullptr, B, HW, rb.c_out, 2, cfg.gn_eps);
        // Skip connection
        const void* skip_ptr = x_in;
        if (rb.has_skip) {
            conv2d_nhwc(x_in, x_out, rb.sk_w, rb.sk_b, B, H, W, rb.c_in, rb.c_out, rb.c_out, 1, 1, 0);
            skip_ptr = x_out;
        }
        // Conv2 (3x3) + skip -> x_out (safe in-place elementwise residual add when skip_ptr == x_out)
        conv2d_nhwc(d_c, x_out, rb.c2_w, rb.c2_b, B, H, W, rb.c_out, rb.c_out, rb.c_out, 3, 1, 1, 0, skip_ptr, f16_c2);
    }

    void run_spatial_tf(SpatialTfOffs& tf, void* x_io, int B, int H, int W, int S_ctx) {
        int HW = H * W, M = B * HW, C = tf.c;
        uint32_t tpg = (C >= 512) ? 256 : 128;
        // GN -> d_col (FP16 only; skip dead FP32 d_c write!) using tf_gn_eps (1e-6 for diffusers Transformer2DModel!)
        run_groupnorm(x_io, tf.gn_w, tf.gn_b, nullptr, d_col, B, HW, C, 0, cfg.tf_gn_eps);
        // proj_in 1x1 -> d_d
        gemm_bias(d_col, tf.pin_w, tf.pin_b, d_d, nullptr, M, C, C, C);
        float scale = 1.0f / std::sqrt((float)tf.head_dim);
        for (int i = 0; i < tf.depth; ++i) {
            const auto& blk = tf.blocks[i];
            // 1. Self-Attention
            {
                const void* lw = wptr(blk.ln1_w), *lb = wptr(blk.ln1_b);
                void* null32 = nullptr;
                float eps = 1e-5f;
                void* args[] = { &d_d, &lw, &lb, &null32, &d_col, &M, &C, &eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
            }
            gemm(d_col, wptr(blk.sa_q), d_q, M, C, C, false);
            gemm(d_col, wptr(blk.sa_k), d_k, M, C, C, false);
            gemm(d_col, wptr(blk.sa_v), d_v, M, C, C, false);
            run_attn_f16(d_q, d_k, d_v, d_ao, B, HW, HW, tf.heads, tf.head_dim, scale);
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, C, C, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(blk.sa_o),
                                             CUDA_R_32F, d_d, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.sa_ob), CUDA_R_32F);
            // 2. Cross-Attention with text context [B, S_ctx, ctx_dim] (Ampere MMA FA2!)
            {
                const void* lw = wptr(blk.ln2_w), *lb = wptr(blk.ln2_b);
                void* null32 = nullptr;
                float eps = 1e-5f;
                void* args[] = { &d_d, &lw, &lb, &null32, &d_col, &M, &C, &eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
            }
            gemm(d_col, wptr(blk.xa_q), d_q, M, C, C, false);
            gemm(d_ctx, wptr(blk.xa_k), d_k, B * S_ctx, C, cfg.ctx_dim, false);
            gemm(d_ctx, wptr(blk.xa_v), d_v, B * S_ctx, C, cfg.ctx_dim, false);
            run_attn_f16(d_q, d_k, d_v, d_ao, B, HW, S_ctx, tf.heads, tf.head_dim, scale);
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, C, C, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(blk.xa_o),
                                             CUDA_R_32F, d_d, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.xa_ob), CUDA_R_32F);
            // 3. GEGLU FFN
            {
                const void* lw = wptr(blk.ln3_w), *lb = wptr(blk.ln3_b);
                void* null32 = nullptr;
                float eps = 1e-5f;
                void* args[] = { &d_d, &lw, &lb, &null32, &d_col, &M, &C, &eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
            }
            ff_gate(blk, M, C, tf.ff_dim);
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, C, tf.ff_dim, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(blk.ff2_w),
                                             CUDA_R_32F, d_d, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.ff2_b), CUDA_R_32F);
        }
        // proj_out 1x1 + bias + residual in-place onto x_io (eliminates d_tmp + launch_bar!)
        int n = M * C;
        {
            int nt = ((n & 3) == 0) ? (n >> 2) : n;
            void* args[] = { &d_d, &d_col, &n };
            launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
        }
        gemm_bias(d_col, tf.pout_w, tf.pout_b, x_io, x_io, M, C, C, C);
    }

    void run_unet_body(int B, int H, int W, int S_ctx, bool use_ctrl_mid,
                       const void* const* ctrl_down_nchw, int n_ctrl_down, int is_f16) {
        const bool f16_act = use_f16_act(B, H, W);
        const bool use_ctrl_down = (ctrl_down_nchw != nullptr && n_ctrl_down > 0);
        int cur_h = H, cur_w = W, cur_c = cfg.stages[0].c;
        if (f16_act) {
            conv2d_nhwc_f16(d_in, d_b, cin_w, cin_b, B, cur_h, cur_w, cfg.in_c, cur_c, cur_c, 3, 1, 1, nullptr, false);
        } else {
            conv2d_nhwc(d_in, d_b, cin_w, cin_b, B, cur_h, cur_w, cfg.in_c, cur_c, cur_c, 3, 1, 1);
        }
        void* cur = d_b; void* alt = d_a;
        const size_t eb = f16_act ? 2ULL : 4ULL;
        int skip_idx = 0;
        std::vector<int> skip_c, skip_h, skip_w;
        save_skip(skip_idx++, cur, (size_t)B * cur_h * cur_w * cur_c * eb);
        skip_c.push_back(cur_c); skip_h.push_back(cur_h); skip_w.push_back(cur_w);

        int n_stages = (int)cfg.stages.size();
        for (int s = 0; s < n_stages; ++s) {
            const auto& st = cfg.stages[s];
            for (int r = 0; r < st.num_res; ++r) {
                if (f16_act) {
                    if (run_resblock_f16(down_res[s][r], cur, alt, B, cur_h, cur_w) != cur) std::swap(cur, alt);
                } else {
                    run_resblock(down_res[s][r], cur, alt, B, cur_h, cur_w);
                    std::swap(cur, alt);
                }
                cur_c = st.c;
                if (st.has_attn) {
                    if (f16_act) run_spatial_tf_f16(down_tf[s][r], cur, B, cur_h, cur_w, S_ctx);
                    else run_spatial_tf(down_tf[s][r], cur, B, cur_h, cur_w, S_ctx);
                }
                save_skip(skip_idx++, cur, (size_t)B * cur_h * cur_w * cur_c * eb);
                skip_c.push_back(cur_c); skip_h.push_back(cur_h); skip_w.push_back(cur_w);
            }
            if (st.has_down) {
                if (f16_act) conv2d_nhwc_f16(cur, alt, down_w[s], down_b[s], B, cur_h, cur_w, cur_c, cur_c, cur_c, 3, 2, 1, nullptr, true);
                else conv2d_nhwc(cur, alt, down_w[s], down_b[s], B, cur_h, cur_w, cur_c, cur_c, cur_c, 3, 2, 1);
                std::swap(cur, alt);
                cur_h = (cur_h + 2 - 3) / 2 + 1;
                cur_w = (cur_w + 2 - 3) / 2 + 1;
                save_skip(skip_idx++, cur, (size_t)B * cur_h * cur_w * cur_c * eb);
                skip_c.push_back(cur_c); skip_h.push_back(cur_h); skip_w.push_back(cur_w);
            }
        }
        if (use_ctrl_down) {
            int n_add = std::min(n_ctrl_down, skip_idx);
            for (int i = 0; i < n_add; ++i) {
                const void* cp = ctrl_down_nchw[i];
                if (!cp) continue;
                int sc = skip_c[i], sh = skip_h[i], sw = skip_w[i];
                int tot = B * sc * sh * sw;
                void* a[] = { &d_skips[i], &cp, &B, &sc, &sh, &sw };
                CUfunction fn = f16_act
                    ? (is_f16 ? fn_add_nchw_f16_to_nhwc_f16 : fn_add_nchw_to_nhwc_f16)
                    : (is_f16 ? fn_add_nchw_f16_to_nhwc_f32 : fn_add_nchw_to_nhwc_f32);
                launch(fn, (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, a);
            }
        }
        if (cfg.has_mid) {
            if (f16_act) {
                if (run_resblock_f16(mid_r1, cur, alt, B, cur_h, cur_w) != cur) std::swap(cur, alt);
                run_spatial_tf_f16(mid_tf, cur, B, cur_h, cur_w, S_ctx);
                if (run_resblock_f16(mid_r2, cur, alt, B, cur_h, cur_w) != cur) std::swap(cur, alt);
            } else {
                run_resblock(mid_r1, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
                run_spatial_tf(mid_tf, cur, B, cur_h, cur_w, S_ctx);
                run_resblock(mid_r2, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
            }
        }
        if (use_ctrl_mid) {
            int n = B * cur_h * cur_w * cur_c;
            void* args[] = { &cur, &d_ctrl_mid, &n };
            launch(f16_act ? fn_add_vec_f16 : fn_add_vec, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, args);
        }

        for (int s = 0; s < n_stages; ++s) {
            const auto& st = cfg.stages[n_stages - 1 - s];
            int n_up_res = st.num_res + 1;
            for (int r = 0; r < n_up_res; ++r) {
                --skip_idx;
                int sc = skip_c[skip_idx];
                int M = B * cur_h * cur_w;
                void* sk = d_skips[skip_idx];
                {
                    int c_tot = cur_c + sc;
                    if (f16_act) {
                        int cw = (((cur_c | sc) & 7) == 0) ? (c_tot >> 3) : c_tot;
                        void* args[] = { &cur, &sk, &alt, &M, &cur_c, &sc };
                        launch(fn_concat2_f16, (uint32_t)((cw + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                    } else {
                        void* args[] = { &cur, &sk, &alt, &M, &cur_c, &sc };
                        launch(fn_concat2, (uint32_t)((c_tot + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                    }
                }
                std::swap(cur, alt);
                if (f16_act) {
                    if (run_resblock_f16(up_res[s][r], cur, alt, B, cur_h, cur_w) != cur) std::swap(cur, alt);
                } else {
                    run_resblock(up_res[s][r], cur, alt, B, cur_h, cur_w);
                    std::swap(cur, alt);
                }
                cur_c = st.c;
                if (st.has_attn) {
                    if (f16_act) run_spatial_tf_f16(up_tf[s][r], cur, B, cur_h, cur_w, S_ctx);
                    else run_spatial_tf(up_tf[s][r], cur, B, cur_h, cur_w, S_ctx);
                }
            }
            if (s < n_stages - 1) {
                int nh = skip_h[skip_idx - 1], nw = skip_w[skip_idx - 1];
                int M = B * nh * nw;
                {
                    if (f16_act) {
                        int cw = ((cur_c & 7) == 0) ? (cur_c >> 3) : cur_c;
                        void* args[] = { &cur, &alt, &B, &cur_h, &cur_w, &cur_c, &nh, &nw };
                        launch(fn_upsample_f16, (uint32_t)((cw + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                    } else if ((cur_c & 3) == 0 && fn_upsample_v4) {
                        int c4 = cur_c >> 2, umode = 0;
                        void* args[] = { &cur, &alt, &B, &cur_h, &cur_w, &cur_c, &nh, &nw, &umode };
                        launch(fn_upsample_v4, (uint32_t)((c4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                    } else {
                        int umode = 0;
                        void* args[] = { &cur, &alt, &B, &cur_h, &cur_w, &cur_c, &nh, &nw, &umode };
                        launch(fn_upsample, (uint32_t)((cur_c + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                    }
                }
                std::swap(cur, alt);
                cur_h = nh; cur_w = nw;
                if (f16_act) conv2d_nhwc_f16(cur, alt, up_w[s], up_b[s], B, cur_h, cur_w, cur_c, cur_c, cur_c, 3, 1, 1, nullptr, true);
                else conv2d_nhwc(cur, alt, up_w[s], up_b[s], B, cur_h, cur_w, cur_c, cur_c, cur_c, 3, 1, 1);
                std::swap(cur, alt);
            }
        }
        if (f16_act) {
            run_groupnorm_f16(cur, cout_gn_w, cout_gn_b, alt, B, cur_h * cur_w, cur_c, 2, cfg.gn_eps);
            conv2d_nhwc(alt, d_d, cout_w, cout_b, B, cur_h, cur_w, cur_c, cfg.out_c, cfg.out_c_pad, 3, 1, 1, 0, nullptr, true);
        } else {
            bool f16_cout = ((cur_c & 3) == 0);
            run_groupnorm(cur, cout_gn_w, cout_gn_b, f16_cout ? nullptr : alt, f16_cout ? alt : nullptr, B, cur_h * cur_w, cur_c, 2, cfg.gn_eps);
            conv2d_nhwc(alt, d_d, cout_w, cout_b, B, cur_h, cur_w, cur_c, cfg.out_c, cfg.out_c_pad, 3, 1, 1, 0, nullptr, f16_cout);
        }
    }

    int forward_unet(const float* x_nhwc, const float* timesteps, const float* ctx_f32, const float* add_emb_f32,
                     const float* ctrl_mid_f32, int B, int H, int W, int S_ctx, float* out_nhwc, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (!ensure_bufs(B, H, W, S_ctx)) { g_last_error = "unet cudaMalloc OOM"; return -1; }
        bool use_add_emb = (cfg.add_emb_in_dim > 0 && add_emb_f32 != nullptr);
        bool use_ctrl = (ctrl_mid_f32 != nullptr);
        cudaMemcpyAsync(d_in, x_nhwc, (size_t)B * H * W * cfg.in_c * 4, cudaMemcpyHostToDevice, ctx.stream);
        cudaMemcpyAsync(d_ts, timesteps, (size_t)B * 4, cudaMemcpyHostToDevice, ctx.stream);
        cudaMemcpyAsync(d_ctx_f32, ctx_f32, (size_t)B * S_ctx * cfg.ctx_dim * 4, cudaMemcpyHostToDevice, ctx.stream);
        if (use_add_emb) {
            cudaMemcpyAsync(d_aemb, add_emb_f32, (size_t)B * cfg.add_emb_in_dim * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (use_ctrl) {
            int mh = H, mw = W, mc = cfg.stages.back().c;
            for (const auto& st : cfg.stages) if (st.has_down) { mh = (mh + 2 - 3) / 2 + 1; mw = (mw + 2 - 3) / 2 + 1; }
            cudaMemcpyAsync(d_ctrl_mid, ctrl_mid_f32, (size_t)B * mh * mw * mc * 4, cudaMemcpyHostToDevice, ctx.stream);
        }

        auto run_compute = [&]() {
            {
                int ni = B * S_ctx * cfg.ctx_dim;
                void* args[] = { &d_ctx_f32, &d_ctx, &ni };
                int nt = ((ni & 3) == 0) ? (ni >> 2) : ni;
                launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
            }
            {
                float mp = 10000.0f;
                int half = cfg.temb_in_dim >> 1;
                void* args[] = { &d_ts, &d_tproj, &B, &cfg.temb_in_dim, &mp };
                launch(fn_sin, (uint32_t)((half + 63) / 64), (uint32_t)B, 1, 64, 1, 1, args);
            }
            {
                int n = B * cfg.temb_in_dim;
                void* args[] = { &d_tproj, &d_col, &n };
                int nt = ((n & 3) == 0) ? (n >> 2) : n;
                launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
            }
            gemm(d_col, wptr(te1_w), d_tmp, B, cfg.temb_dim, cfg.temb_in_dim, true);
            launch_bar(d_tmp, wptr(te1_b), nullptr, nullptr, nullptr, d_col, B, cfg.temb_dim, cfg.temb_dim, 1, 0, 0, 2);
            gemm(d_col, wptr(te2_w), d_tmp, B, cfg.temb_dim, cfg.temb_dim, true);
            launch_bar(d_tmp, wptr(te2_b), nullptr, nullptr, d_temb, nullptr, B, cfg.temb_dim, cfg.temb_dim, 1, 0, 0, 0);
            if (use_add_emb) {
                int n = B * cfg.add_emb_in_dim;
                void* args[] = { &d_aemb, &d_col, &n };
                int nt = ((n & 3) == 0) ? (n >> 2) : n;
                launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
                gemm(d_col, wptr(ae1_w), d_tmp, B, cfg.temb_dim, cfg.add_emb_in_dim, true);
                launch_bar(d_tmp, wptr(ae1_b), nullptr, nullptr, nullptr, d_col, B, cfg.temb_dim, cfg.temb_dim, 1, 0, 0, 2);
                gemm(d_col, wptr(ae2_w), d_tmp, B, cfg.temb_dim, cfg.temb_dim, true);
                launch_bar(d_tmp, wptr(ae2_b), nullptr, d_temb, d_temb, nullptr, B, cfg.temb_dim, cfg.temb_dim, 1, 0, 1, 0);
            }
            launch_bar(d_temb, nullptr, nullptr, nullptr, nullptr, d_temb_silu, B, cfg.temb_dim, cfg.temb_dim, 0, 0, 0, 2);
            run_unet_body(B, H, W, S_ctx, use_ctrl, nullptr, 0, 0);
        };

        uint64_t gkey = (1ULL << 60) ^ ((uint64_t)B << 44) ^ ((uint64_t)H << 30) ^ ((uint64_t)W << 16) ^
                        ((uint64_t)S_ctx << 2) ^ ((uint64_t)use_add_emb << 1) ^ (uint64_t)use_ctrl;
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs[gkey]) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_compute();
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else {
                    run_compute();
                }
            } else {
                run_compute();
            }
        } else {
            run_compute();
            warmed_graphs[gkey] = true;
        }

        cudaMemcpyAsync(out_nhwc, d_d, (size_t)B * H * W * cfg.out_c * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed || ctx.call_error != cudaSuccess) {
            lt_failed = false;
            g_last_error = ctx.last_error.empty() ? "unet forward failed" : ctx.last_error;
            ctx.call_error = cudaSuccess;
            return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    bool ensure_events() {
        for (cudaEvent_t* ev : {&ev_caller, &ev_done}) {
            if (!*ev && cudaEventCreateWithFlags(ev, cudaEventDisableTiming) != cudaSuccess) {
                g_last_error = "cudaEventCreate failed";
                return false;
            }
        }
        return true;
    }

    int forward_unet_device(
        const void* x_nchw, int is_f16, const float* ts_dev, const void* ctx_dev, const void* add_emb_dev,
        const void* const* ctrl_down_nchw, int n_ctrl_down, const void* ctrl_mid_nchw,
        int B, int H, int W, int S_ctx, void* out_nchw, cudaStream_t caller_stream, double* out_ms)
    {
        auto t0 = std::chrono::steady_clock::now();
        if (!ensure_bufs(B, H, W, S_ctx) || !ensure_events()) return -1;
        if (cudaEventRecord(ev_caller, caller_stream) != cudaSuccess ||
            cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
            g_last_error = "cannot order unet stream after caller stream";
            return -1;
        }
        bool use_add_emb = (cfg.add_emb_in_dim > 0 && add_emb_dev != nullptr);
        bool use_ctrl_mid = (ctrl_mid_nchw != nullptr);
        bool use_ctrl_down = (ctrl_down_nchw != nullptr && n_ctrl_down > 0);

        // Convert caller inputs onto engine internal staging buffers
        {
            int tot = B * cfg.in_c * H * W;
            void* a[] = { &x_nchw, &d_in, &B, &cfg.in_c, &H, &W };
            launch(is_f16 ? fn_nchw_f16_to_nhwc_f32 : fn_nchw_to_nhwc_f32,
                   (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, a);
        }
        cudaMemcpyAsync(d_ts, ts_dev, (size_t)B * 4, cudaMemcpyDeviceToDevice, ctx.stream);
        if (is_f16) {
            cudaMemcpyAsync(d_ctx, ctx_dev, (size_t)B * S_ctx * cfg.ctx_dim * 2, cudaMemcpyDeviceToDevice, ctx.stream);
        } else {
            int ni = B * S_ctx * cfg.ctx_dim;
            void* a[] = { &ctx_dev, &d_ctx, &ni };
            int nt = ((ni & 3) == 0) ? (ni >> 2) : ni;
            launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, a);
        }
        if (use_add_emb) {
            int na = B * cfg.add_emb_in_dim;
            if (is_f16) {
                void* a[] = { &add_emb_dev, &d_aemb, &na };
                launch(fn_f16_to_f32, (uint32_t)((na + 255) / 256), 1, 1, 256, 1, 1, a);
            } else {
                cudaMemcpyAsync(d_aemb, add_emb_dev, (size_t)na * 4, cudaMemcpyDeviceToDevice, ctx.stream);
            }
        }
        if (use_ctrl_mid) {
            int mh = H, mw = W, mc = cfg.stages.back().c;
            for (const auto& st : cfg.stages) if (st.has_down) { mh = (mh + 2 - 3) / 2 + 1; mw = (mw + 2 - 3) / 2 + 1; }
            int tot = B * mc * mh * mw;
            void* a[] = { &ctrl_mid_nchw, &d_ctrl_mid, &B, &mc, &mh, &mw };
            launch(is_f16 ? fn_nchw_f16_to_nhwc_f32 : fn_nchw_to_nhwc_f32,
                   (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, a);
        }

        auto run_compute = [&]() {
            {
                float mp = 10000.0f;
                int half = cfg.temb_in_dim >> 1;
                void* args[] = { &d_ts, &d_tproj, &B, &cfg.temb_in_dim, &mp };
                launch(fn_sin, (uint32_t)((half + 63) / 64), (uint32_t)B, 1, 64, 1, 1, args);
            }
            {
                int n = B * cfg.temb_in_dim;
                void* args[] = { &d_tproj, &d_col, &n };
                int nt = ((n & 3) == 0) ? (n >> 2) : n;
                launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
            }
            gemm(d_col, wptr(te1_w), d_tmp, B, cfg.temb_dim, cfg.temb_in_dim, true);
            launch_bar(d_tmp, wptr(te1_b), nullptr, nullptr, nullptr, d_col, B, cfg.temb_dim, cfg.temb_dim, 1, 0, 0, 2);
            gemm(d_col, wptr(te2_w), d_tmp, B, cfg.temb_dim, cfg.temb_dim, true);
            launch_bar(d_tmp, wptr(te2_b), nullptr, nullptr, d_temb, nullptr, B, cfg.temb_dim, cfg.temb_dim, 1, 0, 0, 0);
            if (use_add_emb) {
                int n = B * cfg.add_emb_in_dim;
                void* args[] = { &d_aemb, &d_col, &n };
                int nt = ((n & 3) == 0) ? (n >> 2) : n;
                launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, args);
                gemm(d_col, wptr(ae1_w), d_tmp, B, cfg.temb_dim, cfg.add_emb_in_dim, true);
                launch_bar(d_tmp, wptr(ae1_b), nullptr, nullptr, nullptr, d_col, B, cfg.temb_dim, cfg.temb_dim, 1, 0, 0, 2);
                gemm(d_col, wptr(ae2_w), d_tmp, B, cfg.temb_dim, cfg.temb_dim, true);
                launch_bar(d_tmp, wptr(ae2_b), nullptr, d_temb, d_temb, nullptr, B, cfg.temb_dim, cfg.temb_dim, 1, 0, 1, 0);
            }
            launch_bar(d_temb, nullptr, nullptr, nullptr, nullptr, d_temb_silu, B, cfg.temb_dim, cfg.temb_dim, 0, 0, 0, 2);
            run_unet_body(B, H, W, S_ctx, use_ctrl_mid, ctrl_down_nchw, n_ctrl_down, is_f16);
        };

        // CUDA Graph replay when ctrl_down pointers are absent (ctrl_down uses caller pointers directly)
        if (!use_ctrl_down) {
            uint64_t gkey = (3ULL << 60) ^ ((uint64_t)B << 44) ^ ((uint64_t)H << 30) ^ ((uint64_t)W << 16) ^
                            ((uint64_t)S_ctx << 2) ^ ((uint64_t)use_add_emb << 1) ^ (uint64_t)use_ctrl_mid;
            if (tfcuda::graph_has(ctx, gkey)) {
                tfcuda::graph_launch(ctx, gkey);
            } else if (warmed_graphs[gkey]) {
                tfcuda::GraphCaptureGuard cap(ctx);
                if (cap.begin()) {
                    run_compute();
                    if (cap.end(gkey)) {
                        tfcuda::graph_evict_if_over(ctx, 8);
                        tfcuda::graph_launch(ctx, gkey);
                    } else {
                        run_compute();
                    }
                } else {
                    run_compute();
                }
            } else {
                run_compute();
                warmed_graphs[gkey] = true;
            }
        } else {
            run_compute();
        }

        {
            int tot = B * cfg.out_c * H * W;
            void* a[] = { &d_d, &out_nchw, &B, &cfg.out_c, &H, &W };
            launch(is_f16 ? fn_nhwc_f32_to_nchw_f16 : fn_nhwc_f32_to_nchw_f32,
                   (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, a);
        }
        if (cudaEventRecord(ev_done, ctx.stream) != cudaSuccess ||
            cudaStreamWaitEvent(caller_stream, ev_done, 0) != cudaSuccess ||
            lt_failed || ctx.call_error != cudaSuccess) {
            lt_failed = false;
            g_last_error = ctx.last_error.empty() ? "unet device forward failed" : ctx.last_error;
            ctx.call_error = cudaSuccess;
            return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int forward_vae_decode(const float* z_nhwc, int B, int H, int W, float* out_nhwc, double* out_ms) {
        int out_h = H, out_w = W;
        for (const auto& st : cfg.stages) if (st.has_up) { out_h *= 2; out_w *= 2; }
        // Micro-batch chunking keeps scratch L2-friendly & fits 512px/1024px cleanly within 1.35x stock VRAM!
        int mb_max = (out_h * out_w >= 512 * 512) ? 1 : ((out_h * out_w >= 128 * 128) ? 4 : 8);
        if (B > mb_max) {
            auto t0 = std::chrono::steady_clock::now();
            size_t in_s = (size_t)H * W * cfg.in_c;
            size_t out_s = (size_t)out_h * out_w * cfg.out_c;
            for (int b0 = 0; b0 < B; b0 += mb_max) {
                int cb = std::min(mb_max, B - b0);
                int rc = forward_vae_decode(z_nhwc + (size_t)b0 * in_s, cb, H, W,
                                            out_nhwc + (size_t)b0 * out_s, nullptr);
                if (rc != 0) return rc;
            }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
        auto t0 = std::chrono::steady_clock::now();
        if (!ensure_bufs(B, H, W, 1)) { g_last_error = "vae cudaMalloc OOM"; return -1; }
        cudaMemcpyAsync(d_in, z_nhwc, (size_t)B * H * W * cfg.in_c * 4, cudaMemcpyHostToDevice, ctx.stream);

        auto run_compute = [&]() {
            void* cur = d_in; void* alt = d_b;
            int cur_h = H, cur_w = W, cur_c = cfg.in_c;
            if (has_pq) {
                conv2d_nhwc(cur, d_a, pq_w, pq_b, B, cur_h, cur_w, cur_c, cur_c, ((cur_c + 7) / 8) * 8, 1, 1, 0);
                cur = d_a;
            }
            conv2d_nhwc(cur, d_b, cin_w, cin_b, B, cur_h, cur_w, cur_c, cfg.stages[0].c, cfg.stages[0].c, 3, 1, 1);
            cur = d_b; alt = d_a;
            cur_c = cfg.stages[0].c;

            // Mid: Res1 -> 1-head Spatial Self-Attention (Blocked Tensor Core GEMM + Softmax!) -> Res2
            run_resblock(mid_r1, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
            run_vae_mid_attn(cur, alt, B, cur_h, cur_w, cur_c); std::swap(cur, alt);
            run_resblock(mid_r2, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);

            for (size_t s = 0; s < cfg.stages.size(); ++s) {
                const auto& st = cfg.stages[s];
                for (int r = 0; r < st.num_res; ++r) {
                    run_resblock(up_res[s][r], cur, alt, B, cur_h, cur_w);
                    std::swap(cur, alt);
                    cur_c = st.c;
                }
                if (st.has_up) {
                    int nh = cur_h * 2, nw = cur_w * 2;
                    conv2d_up2x_nhwc(cur, alt, up_w[s], up_b[s], B, cur_h, cur_w, nh, nw, cur_c);
                    std::swap(cur, alt);
                    cur_h = nh; cur_w = nw;
                }
            }
            bool f16_cout = ((cur_c & 3) == 0);
            run_groupnorm(cur, cout_gn_w, cout_gn_b, f16_cout ? nullptr : alt, f16_cout ? alt : nullptr, B, cur_h * cur_w, cur_c, 2, cfg.gn_eps);
            conv2d_nhwc(alt, d_d, cout_w, cout_b, B, cur_h, cur_w, cur_c, cfg.out_c, cfg.out_c_pad, 3, 1, 1, 0, nullptr, f16_cout);
        };

        uint64_t gkey = (2ULL << 60) ^ ((uint64_t)B << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs[gkey]) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_compute();
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else {
                    run_compute();
                }
            } else {
                run_compute();
            }
        } else {
            run_compute();
            warmed_graphs[gkey] = true;
        }

        cudaMemcpyAsync(out_nhwc, d_d, (size_t)B * out_h * out_w * cfg.out_c * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed || ctx.call_error != cudaSuccess) {
            lt_failed = false;
            g_last_error = ctx.last_error.empty() ? "vae decode failed" : ctx.last_error;
            ctx.call_error = cudaSuccess;
            return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int forward_vae_decode_device(
        const void* z_nchw, int is_f16, int B, int H, int W, void* out_nchw, cudaStream_t caller_stream, double* out_ms)
    {
        int out_h = H, out_w = W;
        for (const auto& st : cfg.stages) if (st.has_up) { out_h *= 2; out_w *= 2; }
        int mb_max = (out_h * out_w >= 512 * 512) ? 1 : ((out_h * out_w >= 128 * 128) ? 4 : 8);
        if (B > mb_max) {
            auto t0 = std::chrono::steady_clock::now();
            size_t esz = is_f16 ? 2ULL : 4ULL;
            size_t in_b = (size_t)cfg.in_c * H * W * esz;
            size_t out_b = (size_t)cfg.out_c * out_h * out_w * esz;
            for (int b0 = 0; b0 < B; b0 += mb_max) {
                int cb = std::min(mb_max, B - b0);
                int rc = forward_vae_decode_device(
                    static_cast<const char*>(z_nchw) + (size_t)b0 * in_b, is_f16, cb, H, W,
                    static_cast<char*>(out_nchw) + (size_t)b0 * out_b, caller_stream, nullptr);
                if (rc != 0) return rc;
            }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
        auto t0 = std::chrono::steady_clock::now();
        if (!ensure_bufs(B, H, W, 1) || !ensure_events()) return -1;
        if (cudaEventRecord(ev_caller, caller_stream) != cudaSuccess ||
            cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
            g_last_error = "cannot order vae stream after caller stream";
            return -1;
        }
        {
            int tot = B * cfg.in_c * H * W;
            void* a[] = { &z_nchw, &d_in, &B, &cfg.in_c, &H, &W };
            launch(is_f16 ? fn_nchw_f16_to_nhwc_f32 : fn_nchw_to_nhwc_f32,
                   (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, a);
        }

        auto run_compute = [&]() {
            void* cur = d_in; void* alt = d_b;
            int cur_h = H, cur_w = W, cur_c = cfg.in_c;
            if (has_pq) {
                conv2d_nhwc(cur, d_a, pq_w, pq_b, B, cur_h, cur_w, cur_c, cur_c, ((cur_c + 7) / 8) * 8, 1, 1, 0);
                cur = d_a;
            }
            conv2d_nhwc(cur, d_b, cin_w, cin_b, B, cur_h, cur_w, cur_c, cfg.stages[0].c, cfg.stages[0].c, 3, 1, 1);
            cur = d_b; alt = d_a;
            cur_c = cfg.stages[0].c;

            run_resblock(mid_r1, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
            run_vae_mid_attn(cur, alt, B, cur_h, cur_w, cur_c); std::swap(cur, alt);
            run_resblock(mid_r2, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);

            for (size_t s = 0; s < cfg.stages.size(); ++s) {
                const auto& st = cfg.stages[s];
                for (int r = 0; r < st.num_res; ++r) {
                    run_resblock(up_res[s][r], cur, alt, B, cur_h, cur_w);
                    std::swap(cur, alt);
                    cur_c = st.c;
                }
                if (st.has_up) {
                    int nh = cur_h * 2, nw = cur_w * 2;
                    conv2d_up2x_nhwc(cur, alt, up_w[s], up_b[s], B, cur_h, cur_w, nh, nw, cur_c);
                    std::swap(cur, alt);
                    cur_h = nh; cur_w = nw;
                }
            }
            bool f16_cout = ((cur_c & 3) == 0);
            run_groupnorm(cur, cout_gn_w, cout_gn_b, f16_cout ? nullptr : alt, f16_cout ? alt : nullptr, B, cur_h * cur_w, cur_c, 2, cfg.gn_eps);
            conv2d_nhwc(alt, d_d, cout_w, cout_b, B, cur_h, cur_w, cur_c, cfg.out_c, cfg.out_c_pad, 3, 1, 1, 0, nullptr, f16_cout);
        };

        uint64_t gkey = (4ULL << 60) ^ ((uint64_t)B << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs[gkey]) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_compute();
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else {
                    run_compute();
                }
            } else {
                run_compute();
            }
        } else {
            run_compute();
            warmed_graphs[gkey] = true;
        }

        {
            int tot = B * cfg.out_c * out_h * out_w;
            void* a[] = { &d_d, &out_nchw, &B, &cfg.out_c, &out_h, &out_w };
            launch(is_f16 ? fn_nhwc_f32_to_nchw_f16 : fn_nhwc_f32_to_nchw_f32,
                   (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1, a);
        }
        if (cudaEventRecord(ev_done, ctx.stream) != cudaSuccess ||
            cudaStreamWaitEvent(caller_stream, ev_done, 0) != cudaSuccess ||
            lt_failed || ctx.call_error != cudaSuccess) {
            lt_failed = false;
            g_last_error = ctx.last_error.empty() ? "vae device decode failed" : ctx.last_error;
            ctx.call_error = cudaSuccess;
            return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~UnetSdCudaEngine() {
        if (ev_caller) cudaEventDestroy(ev_caller);
        if (ev_done) cudaEventDestroy(ev_done);
        free_dev(d_in); free_dev(d_a); free_dev(d_b); free_dev(d_c); free_dev(d_d);
        free_dev(d_col); free_dev(d_tmp); free_dev(d_q); free_dev(d_k); free_dev(d_v); free_dev(d_ao);
        free_dev(d_ctx_f32); free_dev(d_ctx); free_dev(d_ctrl_mid); free_dev(d_gn_stats);
        free_dev(d_ts); free_dev(d_temb); free_dev(d_temb_silu); free_dev(d_tproj); free_dev(d_aemb);
        for (void*& p : d_skips) free_dev(p);
        for (auto& kv : wino_weights) free_dev(kv.second);
        for (auto& kv : wino_packed) free_dev(kv.second);
        for (auto& kv : f16_biases) free_dev(kv.second);
        if (shared) {
            tfcuda::release_weights(ctx, weights.d_ptr);
            weights.d_ptr = nullptr;
            shared->drop();
        }
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

static ResBlockOffs load_res(UnetSdCudaEngine* e, const std::string& p, int ci, int co, bool has_temb) {
    ResBlockOffs r;
    r.c_in = ci; r.c_out = co; r.has_skip = (ci != co) ? 1 : 0; r.has_temb = has_temb ? 1 : 0;
    r.gn1_w = e->off(p + "gn1.w"); r.gn1_b = e->off(p + "gn1.b");
    r.c1_w  = e->off(p + "c1.w");  r.c1_b  = e->off(p + "c1.b");
    if (has_temb) { r.t_w = e->off(p + "t.w"); r.t_b = e->off(p + "t.b"); }
    r.gn2_w = e->off(p + "gn2.w"); r.gn2_b = e->off(p + "gn2.b");
    r.c2_w  = e->off(p + "c2.w");  r.c2_b  = e->off(p + "c2.b");
    if (r.has_skip) { r.sk_w = e->off(p + "sk.w"); r.sk_b = e->off(p + "sk.b"); }
    return r;
}

static SpatialTfOffs load_stf(UnetSdCudaEngine* e, const std::string& p, int c, int heads, int depth) {
    SpatialTfOffs tf;
    tf.c = c; tf.heads = heads; tf.head_dim = c / heads; tf.ff_dim = c * 4; tf.depth = depth;
    tf.gn_w = e->off(p + "gn.w"); tf.gn_b = e->off(p + "gn.b");
    tf.pin_w = e->off(p + "pin.w"); tf.pin_b = e->off(p + "pin.b");
    tf.pout_w = e->off(p + "pout.w"); tf.pout_b = e->off(p + "pout.b");
    tf.blocks.resize((size_t)depth);
    for (int i = 0; i < depth; ++i) {
        std::string bp = p + "B" + std::to_string(i) + ".";
        auto& b = tf.blocks[i];
        b.ln1_w = e->off(bp + "ln1.w"); b.ln1_b = e->off(bp + "ln1.b");
        b.sa_q = e->off(bp + "sa.q"); b.sa_k = e->off(bp + "sa.k"); b.sa_v = e->off(bp + "sa.v");
        b.sa_o = e->off(bp + "sa.o"); b.sa_ob = e->off(bp + "sa.ob");
        b.ln2_w = e->off(bp + "ln2.w"); b.ln2_b = e->off(bp + "ln2.b");
        b.xa_q = e->off(bp + "xa.q"); b.xa_k = e->off(bp + "xa.k"); b.xa_v = e->off(bp + "xa.v");
        b.xa_o = e->off(bp + "xa.o"); b.xa_ob = e->off(bp + "xa.ob");
        b.ln3_w = e->off(bp + "ln3.w"); b.ln3_b = e->off(bp + "ln3.b");
        b.ff1_w = e->off(bp + "ff1.w"); b.ff1_b = e->off(bp + "ff1.b");
        b.ff2_w = e->off(bp + "ff2.w"); b.ff2_b = e->off(bp + "ff2.b");
    }
    return tf;
}

} // namespace

extern "C" {
const char* tf_unet_sd_last_error() { return g_last_error.c_str(); }
void tf_unet_sd_destroy(void* h) { if (h) delete static_cast<UnetSdCudaEngine*>(h); }

void* tf_unet_sd_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_unet_sd_cuda.cuh", "unet_sd");
    if (resolved.empty()) { g_last_error = "Cannot find tf_unet_sd_cuda.cuh"; return nullptr; }
    auto* eng = new UnetSdCudaEngine();
    std::string tfw_s(tfw_path);
    if (!parse_unet_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    size_t lt_ws_mb = (eng->cfg.mode == MODE_VAE) ? 16ULL : 32ULL;
    if (!tfcuda::init_context(eng->ctx, 0, lt_ws_mb)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_unet_sd_cuda", src, {}, false);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_im2col           = gf("cnn_im2col_f32_to_f16");
    eng->fn_im2col_vec4      = gf("cnn_im2col_vec4_f32_to_f16");
    eng->fn_im2col_vec4_f16  = gf("cnn_im2col_vec4_f16_to_f16");
    eng->fn_bias_act_res     = gf("cnn_bias_act_res_f32");
    eng->fn_bias_act_res_vec4 = gf("cnn_bias_act_res_vec4_f32");
    eng->fn_f32_to_f16       = gf("cnn_f32_to_f16");
    eng->fn_gemv_f16         = gf("cnn_gemv_f16_f16");
    eng->fn_gemv_f32         = gf("cnn_gemv_f16_f32");
    eng->fn_ln               = gf("cnn_layernorm_f32");
    eng->fn_gn               = gf("cnn_groupnorm_act_f32");
    eng->fn_gn_p1            = gf("cnn_groupnorm_pass1_f32");
    eng->fn_gn_p2            = gf("cnn_groupnorm_pass2_act_f32");
    eng->fn_wino_w           = gf("cnn_wino2x2_weights_f16");
    eng->fn_wino_in          = gf("cnn_wino2x2_in_vec4_f32_to_f16");
    eng->fn_wino_in_f16      = gf("cnn_wino2x2_in_vec4_f16_to_f16");
    eng->fn_wino_out         = gf("cnn_wino2x2_out_vec4_f16_to_f32");
    eng->fn_upsample         = gf("cnn_upsample2d_f32");
    eng->fn_upsample_v4      = gf("cnn_upsample2d_vec4_f32");
    eng->fn_concat2          = gf("cnn_concat2_f32");
    eng->fn_sin              = gf("unet_sin_embed_f32");
    eng->fn_add_temb         = gf("unet_add_temb_f32");
    eng->fn_geglu            = gf("unet_geglu_f16");
    eng->fn_softmax          = gf("cnn_softmax_f32_to_f16");
    eng->fn_add_bias16       = gf("unet_add_bias_f16");
    eng->fn_add_vec          = gf("unet_add_vec_f32");
    eng->fn_softmax_scaled   = gf("unet_softmax_scaled_f32_to_f16");
    eng->fn_nchw_to_nhwc_f32 = gf("unet_nchw_to_nhwc_f32");
    eng->fn_nchw_f16_to_nhwc_f32 = gf("unet_nchw_f16_to_nhwc_f32");
    eng->fn_nhwc_f32_to_nchw_f32 = gf("unet_nhwc_f32_to_nchw_f32");
    eng->fn_nhwc_f32_to_nchw_f16 = gf("unet_nhwc_f32_to_nchw_f16");
    eng->fn_add_nchw_to_nhwc_f32 = gf("unet_add_nchw_to_nhwc_f32");
    eng->fn_add_nchw_f16_to_nhwc_f32 = gf("unet_add_nchw_f16_to_nhwc_f32");
    eng->fn_f16_to_f32       = gf("unet_f16_to_f32");
    eng->fn_im2col_strip_f32 = gf("unet_im2col_strip_f32_to_f16");
    eng->fn_im2col_strip_vec4 = gf("unet_im2col_strip_vec4_f32_to_f16");
    eng->fn_im2col_strip_f16 = gf("unet_im2col_strip_f16_to_f16");
    eng->fn_im2col_vec8_f16  = gf("unet_im2col_vec8_f16_to_f16");
    eng->fn_im2col_up2x_strip_vec4 = gf("unet_im2col_up2x_strip_vec4_f32_to_f16");
    eng->fn_im2col_up2x_strip_f32 = gf("unet_im2col_up2x_strip_f32_to_f16");
    eng->fn_wino_strip_in_f16 = gf("unet_wino2x2_strip_in_vec4_f16_to_f16");
    eng->fn_wino_strip_in_f32 = gf("unet_wino2x2_strip_in_vec4_f32_to_f16");
    eng->fn_wino_up2x_strip_in = gf("unet_wino2x2_up2x_strip_in_vec4_f32_to_f16");
    eng->fn_wino_strip_out   = gf("unet_wino2x2_strip_out_vec4_f16_to_f32");
    if (cuModuleGetFunction(&eng->fn_wino_pack, eng->mod, "unet_wino_pack_f16") != CUDA_SUCCESS) eng->fn_wino_pack = nullptr;
    for (int ci : {320, 640, 960, 1280, 1920, 2560}) {
        CUfunction fn = nullptr;
        const std::string name = "unet_wino_conv_" + std::to_string(ci) + "_f16";
        if (cuModuleGetFunction(&fn, eng->mod, name.c_str()) == CUDA_SUCCESS) eng->fn_wino_conv[ci] = fn;
    }
    for (int c : {320, 640, 1280}) {
        CUfunction fn = nullptr;
        const std::string name = "unet_ff_gate_" + std::to_string(c) + "_f16";
        if (cuModuleGetFunction(&fn, eng->mod, name.c_str()) == CUDA_SUCCESS) eng->fn_ff_gate[c] = fn;
    }
    for (int d : {40, 64}) {
        CUfunction fn = nullptr;
        const std::string name = "unet_self_attn_hd" + std::to_string(d) + "_f16";
        if (cuModuleGetFunction(&fn, eng->mod, name.c_str()) == CUDA_SUCCESS) eng->fn_self_attn[d] = fn;
    }
    int core_khz = 0, memory_khz = 0, bus_bits = 0;
    cudaDeviceGetAttribute(&core_khz, cudaDevAttrClockRate, eng->ctx.device_id);
    cudaDeviceGetAttribute(&memory_khz, cudaDevAttrMemoryClockRate, eng->ctx.device_id);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, eng->ctx.device_id);
    if (memory_khz > 0 && bus_bits > 0)  // two transfers in a memory clock
        eng->flop_per_byte = 1024.0 * eng->ctx.sm_count * core_khz / (memory_khz * 2.0 * bus_bits / 8);
    eng->fn_add_temb_f16     = gf("unet_add_temb_f16");
    eng->fn_ln_f16           = gf("unet_ln_f16_to_f16");
    eng->fn_gn_p1_f16        = gf("unet_gn_p1_f16");
    eng->fn_gn_p2_f16        = gf("unet_gn_p2_act_f16");
    eng->fn_gn_f16           = gf("unet_gn_act_f16");
    eng->fn_concat2_f16      = gf("unet_concat2_f16");
    eng->fn_upsample_f16     = gf("unet_upsample2d_f16");
    eng->fn_f32_add_f16      = gf("unet_f32_add_f16_to_f16");
    eng->fn_add_vec_f16      = gf("unet_add_vec_f16");
    eng->fn_add_nchw_to_nhwc_f16 = gf("unet_add_nchw_to_nhwc_f16");
    eng->fn_add_nchw_f16_to_nhwc_f16 = gf("unet_add_nchw_f16_to_nhwc_f16");
    eng->fn_split3_f16       = gf("unet_split3_f16");
    eng->fn_split2_f16       = gf("unet_split2_f16");
    eng->fa2.load(eng->mod);
    eng->fa2_hd40 = eng->fa2;
    if (CUfunction fn40 = gf("unet_fa2_hd40_f16")) eng->fa2_hd40.hd48 = fn40;
    if (cuModuleGetFunction(&eng->fn_fa2_hd40_bq128, eng->mod, "unet_fa2_hd40_bq128_bk32_f16") != CUDA_SUCCESS) eng->fn_fa2_hd40_bq128 = nullptr;
    if (cuModuleGetFunction(&eng->fn_fa2_hd64_qkv, eng->mod, "unet_fa2_hd64_qkv_f16") != CUDA_SUCCESS) eng->fn_fa2_hd64_qkv = nullptr;

    const auto& c = eng->cfg;
    eng->cin_w = eng->off("cin.w"); eng->cin_b = eng->off("cin.b");
    eng->cout_gn_w = eng->off("cout.gn.w"); eng->cout_gn_b = eng->off("cout.gn.b");
    eng->cout_w = eng->off("cout.w"); eng->cout_b = eng->off("cout.b");
    int ns = (int)c.stages.size();

    if (c.mode == MODE_UNET) {
        eng->te1_w = eng->off("te1.w"); eng->te1_b = eng->off("te1.b");
        eng->te2_w = eng->off("te2.w"); eng->te2_b = eng->off("te2.b");
        if (c.add_emb_in_dim > 0) {
            eng->ae1_w = eng->off("ae1.w"); eng->ae1_b = eng->off("ae1.b");
            eng->ae2_w = eng->off("ae2.w"); eng->ae2_b = eng->off("ae2.b");
        }
        eng->down_res.resize(ns); eng->down_tf.resize(ns);
        eng->down_w.resize(ns, 0); eng->down_b.resize(ns, 0);
        int cur_c = c.stages[0].c;
        std::vector<int> skip_cs = { cur_c };
        for (int s = 0; s < ns; ++s) {
            const auto& st = c.stages[s];
            for (int r = 0; r < st.num_res; ++r) {
                std::string p = "D" + std::to_string(s) + ".R" + std::to_string(r) + ".";
                eng->down_res[s].push_back(load_res(eng, p, cur_c, st.c, true));
                cur_c = st.c;
                if (st.has_attn) {
                    std::string tp = "D" + std::to_string(s) + ".A" + std::to_string(r) + ".";
                    eng->down_tf[s].push_back(load_stf(eng, tp, cur_c, st.attn_heads, st.attn_depth));
                }
                skip_cs.push_back(cur_c);
            }
            if (st.has_down) {
                std::string dp = "D" + std::to_string(s) + ".dn.";
                eng->down_w[s] = eng->off(dp + "w"); eng->down_b[s] = eng->off(dp + "b");
                skip_cs.push_back(cur_c);
            }
        }
        if (c.has_mid) {
            eng->mid_r1 = load_res(eng, "M.R0.", cur_c, cur_c, true);
            eng->mid_tf = load_stf(eng, "M.A0.", cur_c, c.mid_attn_heads, c.mid_attn_depth);
            eng->mid_r2 = load_res(eng, "M.R1.", cur_c, cur_c, true);
        }

        eng->up_res.resize(ns); eng->up_tf.resize(ns);
        eng->up_w.resize(ns, 0); eng->up_b.resize(ns, 0);
        int sk = (int)skip_cs.size();
        for (int s = 0; s < ns; ++s) {
            const auto& st = c.stages[ns - 1 - s];
            for (int r = 0; r < st.num_res + 1; ++r) {
                int sc = skip_cs[--sk];
                std::string p = "U" + std::to_string(s) + ".R" + std::to_string(r) + ".";
                eng->up_res[s].push_back(load_res(eng, p, cur_c + sc, st.c, true));
                cur_c = st.c;
                if (st.has_attn) {
                    std::string tp = "U" + std::to_string(s) + ".A" + std::to_string(r) + ".";
                    eng->up_tf[s].push_back(load_stf(eng, tp, cur_c, st.attn_heads, st.attn_depth));
                }
            }
            if (s < ns - 1) {
                std::string up = "U" + std::to_string(s) + ".up.";
                eng->up_w[s] = eng->off_opt(up + "w"); eng->up_b[s] = eng->off_opt(up + "b");
            }
        }
    } else {
        // MODE_VAE
        eng->has_pq = (eng->offsets.count("pq.w") > 0);
        eng->pq_w = eng->off_opt("pq.w"); eng->pq_b = eng->off_opt("pq.b");
        int cur_c = c.stages[0].c;
        eng->mid_r1 = load_res(eng, "M.R0.", cur_c, cur_c, false);
        eng->va_gn_w = eng->off("M.A.gn.w"); eng->va_gn_b = eng->off("M.A.gn.b");
        eng->va_q = eng->off("M.A.q"); eng->va_qb = eng->off("M.A.qb");
        eng->va_k = eng->off("M.A.k"); eng->va_kb = eng->off("M.A.kb");
        eng->va_v = eng->off("M.A.v"); eng->va_vb = eng->off("M.A.vb");
        eng->va_o = eng->off("M.A.o"); eng->va_ob = eng->off("M.A.ob");
        eng->mid_r2 = load_res(eng, "M.R1.", cur_c, cur_c, false);
        eng->up_res.resize(ns); eng->up_w.resize(ns, 0); eng->up_b.resize(ns, 0);
        for (int s = 0; s < ns; ++s) {
            const auto& st = c.stages[s];
            for (int r = 0; r < st.num_res; ++r) {
                std::string p = "U" + std::to_string(s) + ".R" + std::to_string(r) + ".";
                eng->up_res[s].push_back(load_res(eng, p, cur_c, st.c, false));
                cur_c = st.c;
            }
            if (st.has_up) {
                std::string up = "U" + std::to_string(s) + ".up.";
                eng->up_w[s] = eng->off(up + "w"); eng->up_b[s] = eng->off(up + "b");
            }
        }
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_unet_sd_destroy(eng);
        return nullptr;
    }
    // The VAE uses the Winograd form of all its 3x3 stride-1 weights, so it is made here. The UNet has two forms and
    // makes the one that a size uses in the first call of that size, which runs without a graph.
    if (c.mode == MODE_VAE) {
        auto pt_rb = [&](const ResBlockOffs& rb) {
            eng->pretransform_wino(rb.c1_w, rb.c_out, rb.c_in);
            eng->pretransform_wino(rb.c2_w, rb.c_out, rb.c_out);
        };
        pt_rb(eng->mid_r1);
        pt_rb(eng->mid_r2);
        for (const auto& v : eng->up_res) for (const auto& rb : v) pt_rb(rb);
    }
    if (c.mode == MODE_UNET) {
        // Pre-convert UNet FP32 biases to FP16 ONCE at create() for native FP16 cuBLASLt epilogue!
        eng->preconvert_bias_f16(eng->cin_b, c.stages[0].c);
        auto pb_rb = [&](const ResBlockOffs& rb) {
            eng->preconvert_bias_f16(rb.c1_b, rb.c_out);
            eng->preconvert_bias_f16(rb.c2_b, rb.c_out);
            if (rb.has_skip) eng->preconvert_bias_f16(rb.sk_b, rb.c_out);
        };
        auto pb_tf = [&](const SpatialTfOffs& tf) {
            eng->preconvert_bias_f16(tf.pin_b, tf.c);
            eng->preconvert_bias_f16(tf.pout_b, tf.c);
            for (const auto& blk : tf.blocks) {
                eng->preconvert_bias_f16(blk.sa_ob, tf.c);
                eng->preconvert_bias_f16(blk.xa_ob, tf.c);
                eng->preconvert_bias_f16(blk.ff2_b, tf.c);
            }
        };
        if (c.has_mid) { pb_rb(eng->mid_r1); pb_tf(eng->mid_tf); pb_rb(eng->mid_r2); }
        for (const auto& v : eng->down_res) for (const auto& rb : v) pb_rb(rb);
        for (const auto& v : eng->down_tf)  for (const auto& tf : v) pb_tf(tf);
        for (int s = 0; s < ns; ++s) if (c.stages[s].has_down) eng->preconvert_bias_f16(eng->down_b[s], c.stages[s].c);
        for (const auto& v : eng->up_res)   for (const auto& rb : v) pb_rb(rb);
        for (const auto& v : eng->up_tf)    for (const auto& tf : v) pb_tf(tf);
        for (int s = 0; s < ns - 1; ++s) eng->preconvert_bias_f16(eng->up_b[s], c.stages[ns - 1 - s].c);
    } else {
        for (int s = 0; s < ns; ++s) {
            if (c.stages[s].has_up) eng->pretransform_wino(eng->up_w[s], c.stages[s].c, c.stages[s].c);
        }
    }
    (void)tfcuda::synchronize(eng->ctx);
    return (void*)eng;
}

int tf_unet_sd_forward(void* h, const float* x, const float* ts, const float* ctx, const float* add_emb,
                       const float* ctrl_mid, int B, int H, int W, int S_ctx, float* out, double* ms) {
    if (!h || !x || !ts || !ctx || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<UnetSdCudaEngine*>(h), g_last_error, -1)
    return static_cast<UnetSdCudaEngine*>(h)->forward_unet(x, ts, ctx, add_emb, ctrl_mid, B, H, W, S_ctx, out, ms);
}

int tf_unet_sd_vae_decode(void* h, const float* z, int B, int H, int W, float* out, double* ms) {
    if (!h || !z || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<UnetSdCudaEngine*>(h), g_last_error, -1)
    return static_cast<UnetSdCudaEngine*>(h)->forward_vae_decode(z, B, H, W, out, ms);
}

int tf_unet_sd_forward_device(
    void* h, uintptr_t x_nchw, int is_f16, uintptr_t ts_f32, uintptr_t ctx_dev, uintptr_t add_emb,
    const uintptr_t* ctrl_down, int n_ctrl_down, uintptr_t ctrl_mid,
    int B, int H, int W, int S_ctx, uintptr_t out_nchw, uintptr_t stream, double* ms)
{
    if (!h || !x_nchw || !ts_f32 || !ctx_dev || !out_nchw || B <= 0 || H <= 0 || W <= 0 || S_ctx <= 0) {
        g_last_error = "Invalid unet device forward args";
        return -1;
    }
    auto* eng = static_cast<UnetSdCudaEngine*>(h);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    std::vector<const void*> cd_ptrs;
    if (ctrl_down && n_ctrl_down > 0) {
        cd_ptrs.reserve((size_t)n_ctrl_down);
        for (int i = 0; i < n_ctrl_down; ++i) cd_ptrs.push_back(reinterpret_cast<const void*>(ctrl_down[i]));
    }
    // Parts of nearly the same size, none smaller than rows_at_once: at most two sizes, each with its own graph.
    const bool whole = !cd_ptrs.empty() || ctrl_mid != 0;
    const int parts = whole ? 1 : std::max(1, B / eng->rows_at_once(B, H, W));
    const uintptr_t eb = is_f16 ? 2 : 4, px = (uintptr_t)H * W * eb;
    double sum = 0.0;
    for (int p = 0, b = 0; p < parts; ++p) {
        const int n = B / parts + (p < B % parts ? 1 : 0);
        double part_ms = 0.0;
        const int rc = eng->forward_unet_device(
            reinterpret_cast<const void*>(x_nchw + b * px * eng->cfg.in_c), is_f16,
            reinterpret_cast<const float*>(ts_f32) + b,
            reinterpret_cast<const void*>(ctx_dev + (uintptr_t)b * S_ctx * eng->cfg.ctx_dim * eb),
            reinterpret_cast<const void*>(add_emb ? add_emb + (uintptr_t)b * eng->cfg.add_emb_in_dim * eb : 0),
            cd_ptrs.empty() ? nullptr : cd_ptrs.data(),
            (int)cd_ptrs.size(),
            reinterpret_cast<const void*>(ctrl_mid),
            n, H, W, S_ctx,
            reinterpret_cast<void*>(out_nchw + b * px * eng->cfg.out_c),
            reinterpret_cast<cudaStream_t>(stream), &part_ms);
        if (rc != 0) return rc;
        sum += part_ms;
        b += n;
    }
    if (ms) *ms = sum;
    return 0;
}

int tf_unet_sd_vae_decode_device(
    void* h, uintptr_t z_nchw, int is_f16, int B, int H, int W, uintptr_t out_nchw, uintptr_t stream, double* ms)
{
    if (!h || !z_nchw || !out_nchw || B <= 0 || H <= 0 || W <= 0) {
        g_last_error = "Invalid vae device decode args";
        return -1;
    }
    auto* eng = static_cast<UnetSdCudaEngine*>(h);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->forward_vae_decode_device(
        reinterpret_cast<const void*>(z_nchw), is_f16, B, H, W,
        reinterpret_cast<void*>(out_nchw),
        reinterpret_cast<cudaStream_t>(stream), ms);
}

// FP16 weights at an offset of the pack as a DLManagedTensor that reads the memory of the engine, or null. The memory
// outlives the engine if need be. The caller gives the result to a consumer of DLPack, which frees it.
void* tf_unet_sd_weight(void* h, uint64_t offset, int ndim, const int64_t* shape) {
    auto* eng = static_cast<UnetSdCudaEngine*>(h);
    if (!eng || !shape || ndim < 1 || ndim > 4 || (offset & 1)) return nullptr;
    uint64_t bytes = 2;
    for (int i = 0; i < ndim; ++i) {
        if (shape[i] < 1 || (uint64_t)shape[i] > eng->weights.size_bytes / bytes) return nullptr;
        bytes *= (uint64_t)shape[i];
    }
    if (!eng->weights.range_ok(offset, bytes)) return nullptr;
    if (!eng->shared) eng->shared = new SharedWeights{eng->weights.d_ptr};
    auto* view = new WeightView();
    for (int i = 0; i < ndim; ++i) view->shape[i] = shape[i];
    view->owner = eng->shared;
    view->owner->users.fetch_add(1);
    view->managed.tensor = {eng->weights.ptr_at(offset), 2 /* CUDA */, eng->ctx.device_id, ndim,
                            2 /* float */, 16, 1, view->shape, nullptr, 0};
    view->managed.manager = view;
    view->managed.deleter = free_view;
    return &view->managed;
}

uint64_t tf_unet_sd_get_vram_bytes(void* h) {
    if (!h) return 0;
    return static_cast<UnetSdCudaEngine*>(h)->total_vram_bytes();
}

} // extern "C"