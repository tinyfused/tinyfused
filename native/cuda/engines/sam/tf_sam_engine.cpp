// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA SAM (Segment Anything ViT-B) C-ABI Engine (C++17)
// Zero PyTorch / ONNX Runtime / TensorRT / nvcc-CLI dependencies!
// Links ONLY against libcuda.so.1, libcudart.so.12, libnvrtc.so.12, libcublasLt.so.12.
//
// Highlights:
//   - Consumes the exact `.tfw` + `.tfw.json` binary packed by `pack_sam_weights.py`
//   - NVRTC runtime compilation + persistent sm_XX CUBIN disk cache (< 1 ms warm load!)
//   - cuBLASLt FP16xFP16->FP32 IEEE-accum GEMMs + Register-to-Register Ampere Tensor Core
//     RelPos FlashAttention-2 (Global 64x64 + Windowed 14x14, ZERO 4096x4096 DRAM buffer!)
//   - Full ImageEncoder + Neck captured into a single CUDA Graph (< 10 us launch overhead!)
//   - Full FP32 PromptEncoder + TwoWayTransformer MaskDecoder + ConvTranspose2d pixel-shuffle
//     + exact 2-step align_corners=False bilinear postprocess on GPU.

#include "tf_cuda_core.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

static thread_local std::string g_last_error;

static inline unsigned int div_up(int a, int b) {
    return (unsigned int)((a + b - 1) / b);
}

static void get_preprocess_shape(int orig_h, int orig_w, int& out_h, int& out_w) {
    double scale = 1024.0 / (double)std::max(orig_h, orig_w);
    out_h = (int)((double)orig_h * scale + 0.5);
    out_w = (int)((double)orig_w * scale + 0.5);
}

struct ViTBlockPtrs {
    bool is_global = false;
    void *norm1_w = nullptr, *norm1_b = nullptr;
    void *qkv_w = nullptr,   *qkv_b = nullptr;
    void *rel_h = nullptr,   *rel_w = nullptr, *rel_hw = nullptr;
    void *proj_w = nullptr,  *proj_b = nullptr;
    void *norm2_w = nullptr, *norm2_b = nullptr;
    void *mlp1_w = nullptr,  *mlp1_b = nullptr;
    void *mlp2_w = nullptr,  *mlp2_b = nullptr;
};

struct DecAttnPtrs {
    void *qw = nullptr, *qb = nullptr;
    void *kw = nullptr, *kb = nullptr;
    void *vw = nullptr, *vb = nullptr;
    void *ow = nullptr, *ob = nullptr;
};

struct DecLayerPtrs {
    DecAttnPtrs sa;
    void *norm1_w = nullptr, *norm1_b = nullptr;
    DecAttnPtrs t2i;
    void *norm2_w = nullptr, *norm2_b = nullptr;
    void *mlp_w1 = nullptr, *mlp_b1 = nullptr, *mlp_w2 = nullptr, *mlp_b2 = nullptr;
    void *norm3_w = nullptr, *norm3_b = nullptr;
    DecAttnPtrs i2t;
    void *norm4_w = nullptr, *norm4_b = nullptr;
};

struct SamCudaEngine {
    static constexpr int kMaxTok = 256;
    static constexpr uint64_t kEncGraphKey = 1;

    tfcuda::Context ctx;
    tfcuda::MappedWeights weights;
    std::string device_info_str;

    // Tiny host copies (~11 KB) for PromptEncoder sparse token construction
    std::vector<float> h_pe_gaussian;    // [2, 128]
    std::vector<float> h_pe_points;      // [5, 256]
    std::vector<float> h_dec_iou_mask;   // [5, 256]

    // Weight device pointers
    void *enc_patch_w = nullptr, *enc_patch_pos_bias = nullptr;
    ViTBlockPtrs blocks[12];
    void *neck_c0_w = nullptr, *neck_ln1_w = nullptr, *neck_ln1_b = nullptr;
    void *neck_c2_w = nullptr, *neck_ln3_w = nullptr, *neck_ln3_b = nullptr;

    void *pe_dense = nullptr, *pe_no_mask = nullptr;
    void *pe_mc0_w = nullptr, *pe_mc0_b = nullptr, *pe_mln1_w = nullptr, *pe_mln1_b = nullptr;
    void *pe_mc3_w = nullptr, *pe_mc3_b = nullptr, *pe_mln4_w = nullptr, *pe_mln4_b = nullptr;
    void *pe_mc6_w = nullptr, *pe_mc6_b = nullptr;

    DecLayerPtrs dec_layers[2];
    DecAttnPtrs dec_final_t2i;
    void *dec_norm_final_w = nullptr, *dec_norm_final_b = nullptr;
    void *dec_up0_w = nullptr, *dec_up0_b = nullptr, *dec_up1_w = nullptr, *dec_up1_b = nullptr;
    void *dec_up3_w = nullptr, *dec_up3_b = nullptr;
    void *dec_hyper_w[4][3]{}, *dec_hyper_b[4][3]{};
    void *dec_iou_w[3]{}, *dec_iou_b[3]{};

    // CUDA kernel functions
    CUmodule mod = nullptr;
    CUfunction fn_resize_h = nullptr;
    CUfunction fn_resize_v_norm_patch = nullptr;
    CUfunction fn_norm_patch_chw = nullptr;
    CUfunction fn_add_pos_ln = nullptr;
    CUfunction fn_add_bias_ln = nullptr;
    CUfunction fn_add_bias_f16 = nullptr;
    CUfunction fn_ln_f32 = nullptr;
    CUfunction fn_gelu_bias = nullptr;
    CUfunction fn_qkv_global = nullptr;
    CUfunction fn_qkv_window = nullptr;
    CUfunction fn_flash_global = nullptr;
    CUfunction fn_flash_window = nullptr;
    CUfunction fn_im2col_3x3 = nullptr;
    CUfunction fn_linear_f32 = nullptr;
    CUfunction fn_add_bias_res_f32 = nullptr;
    CUfunction fn_vec_add_f32 = nullptr;
    CUfunction fn_add_no_mask = nullptr;
    CUfunction fn_mask_c0 = nullptr;
    CUfunction fn_mask_c3 = nullptr;
    CUfunction fn_mask_c6 = nullptr;
    CUfunction fn_dec_sa = nullptr;
    CUfunction fn_dec_t2i = nullptr;
    CUfunction fn_dec_i2t = nullptr;
    CUfunction fn_up0 = nullptr;
    CUfunction fn_up1 = nullptr;
    CUfunction fn_hyper_dot = nullptr;
    CUfunction fn_bilin1 = nullptr;
    CUfunction fn_bilin2_f32 = nullptr;
    CUfunction fn_bilin2_bool = nullptr;

    // Static Device Scratch Buffers — Encoder
    void *d_patch_in = nullptr;  // [4096, 768] f16 (6.3 MB)
    void *d_res = nullptr;       // [4096, 768] f32 (12.6 MB)
    void *d_xnorm = nullptr;     // [4096, 768] f16 (6.3 MB)
    void *d_mlp = nullptr;       // [4096, 3072] f16 (25.2 MB) — also QKV, R_hw, im2col!
    void *d_q = nullptr;         // 300*196*64 f16 (7.53 MB)
    void *d_k = nullptr;         // 7.53 MB
    void *d_v = nullptr;         // 7.53 MB
    void *d_attn_out = nullptr;  // [4096, 768] f16 (6.3 MB)
    void *d_neck_a = nullptr;    // [4096, 256] f32 (4.2 MB)
    void *d_neck_b = nullptr;    // [4096, 256] f16 (2.1 MB)
    void *d_img_emb = nullptr;   // [4096, 256] f32 (4.2 MB)

    // Dynamic input/output staging (Device + Pinned Host)
    size_t cap_in_bytes = 0;
    void *d_in_img = nullptr, *h_in_img = nullptr;
    size_t cap_tmp_bytes = 0;
    void *d_tmp_img = nullptr;
    size_t cap_out_bytes = 0;
    void *d_out_masks = nullptr, *h_out_masks = nullptr;

    // Static Device Scratch Buffers — Decoder (all FP32)
    void *d_tok_pe = nullptr, *h_tok_pe = nullptr;
    void *d_q_tok = nullptr;
    void *d_tok_a = nullptr, *d_tok_b = nullptr, *d_tok_c = nullptr, *d_tok_d = nullptr;
    void *d_tok_mlp = nullptr;
    void *d_keys = nullptr, *d_keys_pe = nullptr;
    void *d_img_128_a = nullptr, *d_img_128_b = nullptr, *d_img_128_c = nullptr;
    void *d_up0_raw = nullptr, *d_up0 = nullptr, *d_up1_raw = nullptr, *d_up1 = nullptr;
    void *d_hyper_h0 = nullptr, *d_hyper_h1 = nullptr, *d_hyper_in = nullptr;
    void *d_low_res = nullptr, *h_low_res = nullptr;
    void *d_iou_out = nullptr, *h_iou_out = nullptr;
    void *d_mid_masks = nullptr;
    void *d_mask_in = nullptr, *h_mask_in = nullptr;
    void *d_mask_c0 = nullptr, *d_mask_c3 = nullptr;

    // Timing events for pure GPU graph encoder timing
    cudaEvent_t ev_enc_start = nullptr, ev_enc_end = nullptr;
    double last_enc_gpu_ms = 0.0;
    int enc_calls = 0;
    bool use_cuda_graph = true;

    // Cached image state
    bool has_image = false;
    int orig_h = 0, orig_w = 0;
    int in_h = 0, in_w = 0;

    // Required tensor: a missing key is recorded and fails create.

    mutable std::string missing_key;

    void* wptr(const std::string& k) {
        void* p = weights.ptr(k);

        if (!p && missing_key.empty()) missing_key = k;
        if (!p) g_last_error = "Missing weight tensor: " + k;
        return p;
    }

    bool alloc_dev(void** p, size_t bytes) {
        cudaError_t ce = cudaMalloc(p, bytes);
        if (ce != cudaSuccess) {
            g_last_error = std::string("cudaMalloc(") + std::to_string(bytes) + ") failed: " + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    bool alloc_host(void** p, size_t bytes) {
        cudaError_t ce = cudaMallocHost(p, bytes);
        if (ce != cudaSuccess) {
            g_last_error = std::string("cudaMallocHost(") + std::to_string(bytes) + ") failed: " + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // Publish a new capacity only when both sides of the transfer exist.
    bool reserve(size_t bytes, size_t& capacity, void*& device, void** host = nullptr) {
        if (bytes <= capacity) return true;
        size_t next = std::max(bytes, capacity * 2);
        void *gpu = nullptr, *pinned = nullptr;
        if (!alloc_dev(&gpu, next)) return false;
        if (host && !alloc_host(&pinned, next)) {
            cudaFree(gpu);
            return false;
        }
        if (device) cudaFree(device);
        if (host && *host) cudaFreeHost(*host);
        device = gpu;
        if (host) *host = pinned;
        capacity = next;
        return true;
    }

    bool checked(cudaError_t result, const char* op) {
        if (result == cudaSuccess) return true;
        g_last_error = std::string(op) + ": " + cudaGetErrorString(result);
        return false;
    }

    bool transfer(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
        return checked(cudaMemcpyAsync(dst, src, bytes, kind, ctx.stream), "cudaMemcpyAsync");
    }

    bool dispatch_error() {
        g_last_error = ctx.last_error;
        return false;
    }

    int finish_call(bool ok) {
        if (ok) return 0;
        // A later enqueue can fail while earlier copies still use pinned buffers.
        const cudaError_t drained = cudaStreamSynchronize(ctx.stream);
        if (drained != cudaSuccess)
            g_last_error += std::string("; drain: ") + cudaGetErrorString(drained);
        return -1;
    }

    bool init(const char* cu_path, const char* core_inc_dir, const char* tfw_path, int device_id) {
        g_last_error.clear();
        if (!tfcuda::init_context(ctx, device_id, 32)) {
            g_last_error = ctx.last_error;
            return false;
        }
        device_info_str = ctx.device_name + " (sm_" + std::to_string(ctx.cc_major) +
                          std::to_string(ctx.cc_minor) + ", " + std::to_string(ctx.sm_count) +
                          " SMs, Bare-CUDA cuBLASLt+RelPosFA2+Graph)";

        if (!tfw_path || !tfw_path[0]) {
            g_last_error = "Null or empty tfw_path";
            return false;
        }
        // Resolve kernel source (supports NULL/empty cu_path via dladdr!)
        std::string resolved_cu = (cu_path && cu_path[0])
            ? std::string(cu_path)
            : tfcuda::resolve_shader_path("tf_sam_cuda.cuh", "sam");
        if (resolved_cu.empty()) {
            g_last_error = "Failed to locate tf_sam_cuda.cuh";
            return false;
        }
        // Load weights with temporary host mmap so we can grab 11 KB of prompt constants, then unmap host!
        if (!tfcuda::load_tfw_weights(ctx, tfw_path, weights, /*keep_host_mmap=*/true)) {
            g_last_error = ctx.last_error;
            return false;
        }
        auto copy_host_f32 = [&](const std::string& key, size_t n_floats, std::vector<float>& dst) -> bool {
            if (!weights.has(key) || !weights.host_ptr) {
                g_last_error = "Missing host weight: " + key;
                return false;
            }
            dst.resize(n_floats);
            memcpy(dst.data(),
                   static_cast<const uint8_t*>(weights.host_ptr) + weights.offset(key),
                   n_floats * sizeof(float));
            return true;
        };
        if (!copy_host_f32("pe.gaussian", 2 * 128, h_pe_gaussian)) return false;
        if (!copy_host_f32("pe.points", 5 * 256, h_pe_points)) return false;
        if (!copy_host_f32("dec.iou_mask_tok", 5 * 256, h_dec_iou_mask)) return false;
        // Release the 206 MB host mmap immediately so Host RSS stays minimal!
        if (weights.host_ptr && weights.host_ptr != MAP_FAILED) {
            munmap(weights.host_ptr, weights.file_size);
            weights.host_ptr = nullptr;
        }
        if (weights.fd >= 0) {
            close(weights.fd);
            weights.fd = -1;
        }

        // Compile or load cached CUBIN for SAM kernels
        std::string cu_src;
        if (!tfcuda::read_text_file(resolved_cu, cu_src)) {
            g_last_error = std::string("Cannot open CUDA kernel source: ") + resolved_cu;
            return false;
        }
        std::vector<std::string> opts;
        if (core_inc_dir && core_inc_dir[0]) {
            opts.push_back(std::string("--include-path=") + core_inc_dir);
        } else {
            auto sl = resolved_cu.find_last_of('/');
            std::string d = (sl != std::string::npos) ? resolved_cu.substr(0, sl) : ".";
            opts.push_back("--include-path=" + d);
        }
        mod = tfcuda::compile_or_load_module(ctx, "tf_sam_cuda", cu_src, opts, /*use_fast_math=*/true);
        if (!mod) {
            g_last_error = ctx.last_error;
            return false;
        }

        auto gk = [&](const char* name) -> CUfunction {
            CUfunction f = tfcuda::get_kernel(ctx, mod, name);
            if (!f) g_last_error = ctx.last_error;
            return f;
        };
        if (!(fn_resize_h            = gk("sam_resize_h"))) return false;
        if (!(fn_resize_v_norm_patch = gk("sam_resize_v_norm_patch"))) return false;
        if (!(fn_norm_patch_chw      = gk("sam_norm_patch_chw_f32"))) return false;
        if (!(fn_add_pos_ln          = gk("sam_add_pos_ln_f32_to_f16"))) return false;
        if (!(fn_add_bias_ln         = gk("sam_add_bias_ln_f32_to_f16"))) return false;
        if (!(fn_add_bias_f16        = gk("sam_add_bias_f32_to_f16"))) return false;
        if (!(fn_ln_f32              = gk("sam_ln_f32_inplace"))) return false;
        if (!(fn_gelu_bias           = gk("sam_gelu_bias_f16"))) return false;
        if (!(fn_qkv_global          = gk("sam_qkv_prep_global"))) return false;
        if (!(fn_qkv_window          = gk("sam_qkv_prep_window"))) return false;
        if (!(fn_flash_global        = gk("sam_flash_attn_global_relpos"))) return false;
        if (!(fn_flash_window        = gk("sam_flash_attn_window_relpos"))) return false;
        if (!(fn_im2col_3x3          = gk("sam_im2col_3x3_f16"))) return false;
        if (!(fn_linear_f32          = gk("sam_linear_f32"))) return false;
        if (!(fn_add_bias_res_f32    = gk("sam_add_bias_res_f32"))) return false;
        if (!(fn_vec_add_f32         = gk("sam_vec_add_f32"))) return false;
        if (!(fn_add_no_mask         = gk("sam_add_no_mask_f32"))) return false;
        if (!(fn_mask_c0             = gk("sam_mask_down_c0"))) return false;
        if (!(fn_mask_c3             = gk("sam_mask_down_c3"))) return false;
        if (!(fn_mask_c6             = gk("sam_mask_down_c6_add"))) return false;
        if (!(fn_dec_sa              = gk("sam_dec_self_attn_f32"))) return false;
        if (!(fn_dec_t2i             = gk("sam_dec_t2i_attn_f32"))) return false;
        if (!(fn_dec_i2t             = gk("sam_dec_i2t_attn_f32"))) return false;
        if (!(fn_up0                 = gk("sam_up0_shuffle_ln_gelu"))) return false;
        if (!(fn_up1                 = gk("sam_up1_shuffle_gelu"))) return false;
        if (!(fn_hyper_dot           = gk("sam_hyper_mask_dot"))) return false;
        if (!(fn_bilin1              = gk("sam_bilinear_step1"))) return false;
        if (!(fn_bilin2_f32          = gk("sam_bilinear_step2_f32"))) return false;
        if (!(fn_bilin2_bool         = gk("sam_bilinear_step2_bool"))) return false;

        // Bind weight pointers
        enc_patch_w        = wptr("enc.patch.w");
        enc_patch_pos_bias = wptr("enc.patch_pos_bias");

        for (int i = 0; i < 12; ++i) blocks[i].is_global = false;
        if (!weights.sam_global_attn_indexes.empty()) {
            for (int idx : weights.sam_global_attn_indexes) {
                if (idx >= 0 && idx < 12) blocks[idx].is_global = true;
            }
        } else {
            blocks[2].is_global = blocks[5].is_global = blocks[8].is_global = blocks[11].is_global = true;
        }
        for (int i = 0; i < 12; ++i) {
            std::string p = "L" + std::to_string(i);
            auto& b = blocks[i];
            b.norm1_w = wptr(p + ".norm1.w"); b.norm1_b = wptr(p + ".norm1.b");
            b.qkv_w   = wptr(p + ".qkv.w");   b.qkv_b   = wptr(p + ".qkv.b");
            if (b.is_global) {
                b.rel_hw = wptr(p + ".rel_hw");
            } else {
                b.rel_h = wptr(p + ".rel_h"); b.rel_w = wptr(p + ".rel_w");
            }
            b.proj_w  = wptr(p + ".proj.w");  b.proj_b  = wptr(p + ".proj.b");
            b.norm2_w = wptr(p + ".norm2.w"); b.norm2_b = wptr(p + ".norm2.b");
            b.mlp1_w  = wptr(p + ".mlp1.w");  b.mlp1_b  = wptr(p + ".mlp1.b");
            b.mlp2_w  = wptr(p + ".mlp2.w");  b.mlp2_b  = wptr(p + ".mlp2.b");
        }

        neck_c0_w  = wptr("neck.c0.w");
        neck_ln1_w = wptr("neck.ln1.w"); neck_ln1_b = wptr("neck.ln1.b");
        neck_c2_w  = wptr("neck.c2.w");
        neck_ln3_w = wptr("neck.ln3.w"); neck_ln3_b = wptr("neck.ln3.b");

        pe_dense   = wptr("pe.dense");
        pe_no_mask = wptr("pe.no_mask");
        pe_mc0_w   = wptr("pe.mc0.w");  pe_mc0_b  = wptr("pe.mc0.b");
        pe_mln1_w  = wptr("pe.mln1.w"); pe_mln1_b = wptr("pe.mln1.b");
        pe_mc3_w   = wptr("pe.mc3.w");  pe_mc3_b  = wptr("pe.mc3.b");
        pe_mln4_w  = wptr("pe.mln4.w"); pe_mln4_b = wptr("pe.mln4.b");
        pe_mc6_w   = wptr("pe.mc6.w");  pe_mc6_b  = wptr("pe.mc6.b");

        auto bind_dec_attn = [&](DecAttnPtrs& a, const std::string& pfx) {
            a.qw = wptr(pfx + ".q.w"); a.qb = wptr(pfx + ".q.b");
            a.kw = wptr(pfx + ".k.w"); a.kb = wptr(pfx + ".k.b");
            a.vw = wptr(pfx + ".v.w"); a.vb = wptr(pfx + ".v.b");
            a.ow = wptr(pfx + ".o.w"); a.ob = wptr(pfx + ".o.b");
        };
        for (int li = 0; li < 2; ++li) {
            std::string p = "dec.L" + std::to_string(li);
            auto& dl = dec_layers[li];
            bind_dec_attn(dl.sa,  p + ".sa");
            dl.norm1_w = wptr(p + ".norm1.w"); dl.norm1_b = wptr(p + ".norm1.b");
            bind_dec_attn(dl.t2i, p + ".t2i");
            dl.norm2_w = wptr(p + ".norm2.w"); dl.norm2_b = wptr(p + ".norm2.b");
            dl.mlp_w1  = wptr(p + ".mlp.w1");  dl.mlp_b1  = wptr(p + ".mlp.b1");
            dl.mlp_w2  = wptr(p + ".mlp.w2");  dl.mlp_b2  = wptr(p + ".mlp.b2");
            dl.norm3_w = wptr(p + ".norm3.w"); dl.norm3_b = wptr(p + ".norm3.b");
            bind_dec_attn(dl.i2t, p + ".i2t");
            dl.norm4_w = wptr(p + ".norm4.w"); dl.norm4_b = wptr(p + ".norm4.b");
        }
        bind_dec_attn(dec_final_t2i, "dec.final_t2i");
        dec_norm_final_w = wptr("dec.norm_final.w"); dec_norm_final_b = wptr("dec.norm_final.b");
        dec_up0_w = wptr("dec.up0.w"); dec_up0_b = wptr("dec.up0.b");
        dec_up1_w = wptr("dec.up1.w"); dec_up1_b = wptr("dec.up1.b");
        dec_up3_w = wptr("dec.up3.w"); dec_up3_b = wptr("dec.up3.b");
        for (int hi = 0; hi < 4; ++hi) {
            for (int li = 0; li < 3; ++li) {
                std::string p = "dec.hyper" + std::to_string(hi);
                dec_hyper_w[hi][li] = wptr(p + ".w" + std::to_string(li));
                dec_hyper_b[hi][li] = wptr(p + ".b" + std::to_string(li));
            }
        }
        for (int li = 0; li < 3; ++li) {
            dec_iou_w[li] = wptr("dec.iou.w" + std::to_string(li));
            dec_iou_b[li] = wptr("dec.iou.b" + std::to_string(li));
        }
        if (!g_last_error.empty()) return false;

        // Allocate static Encoder GPU scratch (~88 MB total!)
        size_t qkv_head_bytes = 300ULL * 196 * 64 * 2;
        if (!alloc_dev(&d_patch_in, 4096ULL * 768 * 2)) return false;
        if (!alloc_dev(&d_res,      4096ULL * 768 * 4)) return false;
        if (!alloc_dev(&d_xnorm,    4096ULL * 768 * 2)) return false;
        if (!alloc_dev(&d_mlp,      4096ULL * 3072 * 2)) return false;
        if (!alloc_dev(&d_q,        qkv_head_bytes)) return false;
        if (!alloc_dev(&d_k,        qkv_head_bytes)) return false;
        if (!alloc_dev(&d_v,        qkv_head_bytes)) return false;
        if (!alloc_dev(&d_attn_out, 4096ULL * 768 * 2)) return false;
        if (!alloc_dev(&d_neck_a,   4096ULL * 256 * 4)) return false;
        if (!alloc_dev(&d_neck_b,   4096ULL * 256 * 2)) return false;
        if (!alloc_dev(&d_img_emb,  4096ULL * 256 * 4)) return false;

        // Allocate static Decoder GPU + pinned host scratch (~50 MB total)
        if (!alloc_dev(&d_tok_pe,    (size_t)kMaxTok * 256 * 4)) return false;
        if (!alloc_host(&h_tok_pe,   (size_t)kMaxTok * 256 * 4)) return false;
        if (!alloc_dev(&d_q_tok,     (size_t)kMaxTok * 256 * 4)) return false;
        if (!alloc_dev(&d_tok_a,     (size_t)kMaxTok * 256 * 4)) return false;
        if (!alloc_dev(&d_tok_b,     (size_t)kMaxTok * 256 * 4)) return false;
        if (!alloc_dev(&d_tok_c,     (size_t)kMaxTok * 256 * 4)) return false;
        if (!alloc_dev(&d_tok_d,     (size_t)kMaxTok * 256 * 4)) return false;
        if (!alloc_dev(&d_tok_mlp,   (size_t)kMaxTok * 2048 * 4)) return false;
        if (!alloc_dev(&d_keys,      4096ULL * 256 * 4)) return false;
        if (!alloc_dev(&d_keys_pe,   4096ULL * 256 * 4)) return false;
        if (!alloc_dev(&d_img_128_a, 4096ULL * 128 * 4)) return false;
        if (!alloc_dev(&d_img_128_b, 4096ULL * 128 * 4)) return false;
        if (!alloc_dev(&d_img_128_c, 4096ULL * 128 * 4)) return false;
        if (!alloc_dev(&d_up0_raw,   4096ULL * 256 * 4)) return false;
        if (!alloc_dev(&d_up0,       16384ULL * 64 * 4)) return false;
        if (!alloc_dev(&d_up1_raw,   16384ULL * 128 * 4)) return false;
        if (!alloc_dev(&d_up1,       65536ULL * 32 * 4)) return false;
        if (!alloc_dev(&d_hyper_h0,  256 * 4)) return false;
        if (!alloc_dev(&d_hyper_h1,  256 * 4)) return false;
        if (!alloc_dev(&d_hyper_in,  4 * 32 * 4)) return false;
        if (!alloc_dev(&d_low_res,   4ULL * 65536 * 4)) return false;
        if (!alloc_host(&h_low_res,  4ULL * 65536 * 4)) return false;
        if (!alloc_dev(&d_iou_out,   4 * 4)) return false;
        if (!alloc_host(&h_iou_out,  4 * 4)) return false;
        if (!alloc_dev(&d_mid_masks, 3ULL * 1024 * 1024 * 4)) return false;
        if (!alloc_dev(&d_mask_in,   65536 * 4)) return false;
        if (!alloc_host(&h_mask_in,  65536 * 4)) return false;
        if (!alloc_dev(&d_mask_c0,   128ULL * 128 * 4 * 4)) return false;
        if (!alloc_dev(&d_mask_c3,   64ULL * 64 * 16 * 4)) return false;

        if (!checked(cudaEventCreate(&ev_enc_start), "cudaEventCreate")) return false;
        if (!checked(cudaEventCreate(&ev_enc_end), "cudaEventCreate")) return false;
        return true;
    }

    // Enqueues the entire 12-block ViT-B ImageEncoder + Neck onto ctx.stream (100% static shapes -> CUDA Graph safe!)
    bool enqueue_encoder_ops() {
        // 1. PatchEmbed: [4096, 768] f16 @ [768, 768]^T f16 -> d_res [4096, 768] f32
        if (!tfcuda::lt_gemm(ctx, 4096, 768, 768, false, true,
                             CUDA_R_16F, d_patch_in, 768,
                             CUDA_R_16F, enc_patch_w, 768,
                             CUDA_R_32F, d_res, 768, 1.0f, 0.0f)) {
            g_last_error = ctx.last_error; return false;
        }

        // 2. Add patch_pos_bias + Block 0 norm1 -> d_xnorm
        {
            int M = 4096, D = 768; float eps = 1e-6f;
            void* p[] = {&d_res, &enc_patch_pos_bias, &blocks[0].norm1_w, &blocks[0].norm1_b, &d_xnorm, &M, &D, &eps};
            if (!tfcuda::launch_kernel(ctx, fn_add_pos_ln, 4096, 1, 1, 256, 1, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }

        // 3. 12 ViT-B Blocks
        for (int i = 0; i < 12; ++i) {
            const auto& B = blocks[i];

            // (a) QKV GEMM: [4096, 768] @ [2304, 768]^T -> d_mlp [4096, 2304] f16
            if (!tfcuda::lt_gemm(ctx, 4096, 2304, 768, false, true,
                                 CUDA_R_16F, d_xnorm, 768,
                                 CUDA_R_16F, B.qkv_w, 768,
                                 CUDA_R_16F, d_mlp, 2304, 1.0f, 0.0f)) {
                g_last_error = ctx.last_error; return false;
            }

            // (b) QKV Prep + RelPos FlashAttention-2 -> d_attn_out [4096, 768] f16
            if (B.is_global) {
                {
                    void* qkv_b = B.qkv_b;
                    void* p[] = {&d_mlp, &qkv_b, &d_q, &d_k, &d_v};
                    if (!tfcuda::launch_kernel(ctx, fn_qkv_global, 1, 256, 12, 16, 16, 1, 0, p)) {
                        g_last_error = ctx.last_error; return false;
                    }
                }
                // R_hw = Q_flat [49152, 64] @ rel_hw [256, 64]^T -> d_mlp [49152, 256] f16
                if (!tfcuda::lt_gemm(ctx, 49152, 256, 64, false, true,
                                     CUDA_R_16F, d_q, 64,
                                     CUDA_R_16F, B.rel_hw, 64,
                                     CUDA_R_16F, d_mlp, 256, 1.0f, 0.0f)) {
                    g_last_error = ctx.last_error; return false;
                }
                {
                    void* p[] = {&d_q, &d_k, &d_v, &d_mlp, &d_attn_out};
                    if (!tfcuda::launch_kernel(ctx, fn_flash_global, 64, 12, 1, 128, 1, 1, 0, p)) {
                        g_last_error = ctx.last_error; return false;
                    }
                }
            } else {
                {
                    void* qkv_b = B.qkv_b;
                    void* p[] = {&d_mlp, &qkv_b, &d_q, &d_k, &d_v};
                    if (!tfcuda::launch_kernel(ctx, fn_qkv_window, 1, div_up(196, 16), 300, 16, 16, 1, 0, p)) {
                        g_last_error = ctx.last_error; return false;
                    }
                }
                {
                    void* rh = B.rel_h;
                    void* rw = B.rel_w;
                    void* p[] = {&d_q, &d_k, &d_v, &rh, &rw, &d_attn_out};
                    if (!tfcuda::launch_kernel(ctx, fn_flash_window, 4, 300, 1, 128, 1, 1, 0, p)) {
                        g_last_error = ctx.last_error; return false;
                    }
                }
            }

            // (c) Proj GEMM with fused FP32 residual add (beta = 1.0f): d_res += d_attn_out @ W_proj^T
            if (!tfcuda::lt_gemm(ctx, 4096, 768, 768, false, true,
                                 CUDA_R_16F, d_attn_out, 768,
                                 CUDA_R_16F, B.proj_w, 768,
                                 CUDA_R_32F, d_res, 768, 1.0f, 1.0f)) {
                g_last_error = ctx.last_error; return false;
            }

            // (d) Fused proj_bias + norm2 -> d_xnorm
            {
                int M = 4096, D = 768, add_b = 1; float eps = 1e-6f;
                void* pb = B.proj_b; void* nw = B.norm2_w; void* nb = B.norm2_b;
                void* p[] = {&d_res, &pb, &nw, &nb, &d_xnorm, &M, &D, &eps, &add_b};
                if (!tfcuda::launch_kernel(ctx, fn_add_bias_ln, 4096, 1, 1, 256, 1, 1, 0, p)) {
                    g_last_error = ctx.last_error; return false;
                }
            }

            // (e+f) MLP lin1: [4096, 768] @ [3072, 768]^T -> d_mlp [4096, 3072] f16
            // Under opt-in FP8 (sm_89+), fuse bias + GELU into cuBLASLt epilogue to save 604 MB DRAM/img.
            bool fused_fc1_gelu = false;
            if (ctx.fp8_auto_enabled && ctx.sm_arch >= 89) {
                uint64_t before = ctx.fp8_gemm_calls;
                if (tfcuda::lt_gemm(ctx, 4096, 3072, 768, false, true,
                                    CUDA_R_16F, d_xnorm, 768,
                                    CUDA_R_16F, B.mlp1_w, 768,
                                    CUDA_R_16F, d_mlp, 3072, 1.0f, 0.0f,
                                    CUBLASLT_EPILOGUE_GELU_BIAS, B.mlp1_b, CUDA_R_32F) &&
                    ctx.fp8_gemm_calls > before) {
                    fused_fc1_gelu = true;
                }
            }
            if (!fused_fc1_gelu) {
                if (!tfcuda::lt_gemm(ctx, 4096, 3072, 768, false, true,
                                     CUDA_R_16F, d_xnorm, 768,
                                     CUDA_R_16F, B.mlp1_w, 768,
                                     CUDA_R_16F, d_mlp, 3072, 1.0f, 0.0f)) {
                    g_last_error = ctx.last_error; return false;
                }
                int M = 4096, D = 3072;
                void* mb = B.mlp1_b;
                void* p[] = {&d_mlp, &mb, &M, &D};
                if (!tfcuda::launch_kernel(ctx, fn_gelu_bias, div_up(3072 / 4, 64), div_up(4096, 4), 1, 64, 4, 1, 0, p)) {
                    g_last_error = ctx.last_error; return false;
                }
            }

            // (g) MLP lin2 with fused FP32 residual add (beta = 1.0f): d_res += d_mlp @ W_mlp2^T
            if (!tfcuda::lt_gemm(ctx, 4096, 768, 3072, false, true,
                                 CUDA_R_16F, d_mlp, 3072,
                                 CUDA_R_16F, B.mlp2_w, 3072,
                                 CUDA_R_32F, d_res, 768, 1.0f, 1.0f)) {
                g_last_error = ctx.last_error; return false;
            }

            // (h) Fused mlp2.bias + next block's norm1 (or cast to f16 for Neck after block 11)
            if (i + 1 < 12) {
                int M = 4096, D = 768, add_b = 1; float eps = 1e-6f;
                void* mb = B.mlp2_b;
                void* nw = blocks[i + 1].norm1_w;
                void* nb = blocks[i + 1].norm1_b;
                void* p[] = {&d_res, &mb, &nw, &nb, &d_xnorm, &M, &D, &eps, &add_b};
                if (!tfcuda::launch_kernel(ctx, fn_add_bias_ln, 4096, 1, 1, 256, 1, 1, 0, p)) {
                    g_last_error = ctx.last_error; return false;
                }
            } else {
                int M = 4096, D = 768;
                void* mb = B.mlp2_b;
                void* p[] = {&d_res, &mb, &d_xnorm, &M, &D};
                if (!tfcuda::launch_kernel(ctx, fn_add_bias_f16, div_up(768 / 4, 64), div_up(4096, 4), 1, 64, 4, 1, 0, p)) {
                    g_last_error = ctx.last_error; return false;
                }
            }
        }

        // 4. Neck: Conv1x1(768->256) + LN2d(256, 1e-6) + im2col + Conv3x3(256->256) + LN2d(256, 1e-6)
        if (!tfcuda::lt_gemm(ctx, 4096, 256, 768, false, true,
                             CUDA_R_16F, d_xnorm, 768,
                             CUDA_R_16F, neck_c0_w, 768,
                             CUDA_R_32F, d_neck_a, 256, 1.0f, 0.0f)) {
            g_last_error = ctx.last_error; return false;
        }
        {
            int M = 4096, D = 256, add_b = 0; float eps = 1e-6f;
            void* dummy = neck_ln1_b;
            void* p[] = {&d_neck_a, &dummy, &neck_ln1_w, &neck_ln1_b, &d_neck_b, &M, &D, &eps, &add_b};
            if (!tfcuda::launch_kernel(ctx, fn_add_bias_ln, 4096, 1, 1, 256, 1, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }
        {
            void* p[] = {&d_neck_b, &d_mlp};
            if (!tfcuda::launch_kernel(ctx, fn_im2col_3x3, 1, 3, 4096, 64, 3, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }
        if (!tfcuda::lt_gemm(ctx, 4096, 256, 2304, false, true,
                             CUDA_R_16F, d_mlp, 2304,
                             CUDA_R_16F, neck_c2_w, 2304,
                             CUDA_R_32F, d_img_emb, 256, 1.0f, 0.0f)) {
            g_last_error = ctx.last_error; return false;
        }
        {
            int M = 4096, D = 256; float eps = 1e-6f;
            void* p[] = {&d_img_emb, &neck_ln3_w, &neck_ln3_b, &M, &D, &eps};
            if (!tfcuda::launch_kernel(ctx, fn_ln_f32, 4096, 1, 1, 256, 1, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }
        return true;
    }

    bool run_encoder_from_patch(std::chrono::steady_clock::time_point t0, double* out_ms) {
        if (!checked(cudaEventRecord(ev_enc_start, ctx.stream), "cudaEventRecord")) return false;
        if (use_cuda_graph && tfcuda::graph_has(ctx, kEncGraphKey)) {
            if (!tfcuda::graph_launch(ctx, kEncGraphKey)) {
                g_last_error = ctx.last_error; return false;
            }
        } else if (use_cuda_graph && enc_calls >= 1) {
            // Call #2: all cuBLASLt plans & internal modules are warmed -> capture & replay!
            if (!tfcuda::graph_begin_capture(ctx)) {
                g_last_error = ctx.last_error; return false;
            }
            if (!enqueue_encoder_ops()) {
                tfcuda::graph_abort_capture(ctx);
                return false;
            }
            if (!tfcuda::graph_end_capture(ctx, kEncGraphKey)) {
                g_last_error = ctx.last_error; return false;
            }
            if (!tfcuda::graph_launch(ctx, kEncGraphKey)) {
                g_last_error = ctx.last_error; return false;
            }
        } else {
            // Call #1 (cold-to-first-mask): run eagerly with ZERO wasted warmup pass!
            if (!enqueue_encoder_ops()) return false;
        }
        if (!checked(cudaEventRecord(ev_enc_end, ctx.stream), "cudaEventRecord")) return false;

        cudaError_t ce = cudaStreamSynchronize(ctx.stream);
        if (ce != cudaSuccess) {
            g_last_error = std::string("Encoder stream sync error: ") + cudaGetErrorString(ce);
            return false;
        }
        float gpu_ms = 0.0f;
        if (!checked(cudaEventElapsedTime(&gpu_ms, ev_enc_start, ev_enc_end), "cudaEventElapsedTime")) return false;
        last_enc_gpu_ms = (double)gpu_ms;
        enc_calls++;
        has_image = true;
        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return true;
    }

    bool set_image_u8(const uint8_t* rgb_hwc, int oh, int ow, int is_bgr, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        has_image = false;
        orig_h = oh; orig_w = ow;
        get_preprocess_shape(oh, ow, in_h, in_w);

        size_t in_bytes  = (size_t)oh * ow * 3;
        size_t tmp_bytes = (size_t)oh * in_w * 3 * sizeof(float);
        if (!reserve(in_bytes, cap_in_bytes, d_in_img, &h_in_img) ||
            !reserve(tmp_bytes, cap_tmp_bytes, d_tmp_img)) return false;

        memcpy(h_in_img, rgb_hwc, in_bytes);
        if (!transfer(d_in_img, h_in_img, in_bytes, cudaMemcpyHostToDevice)) return false;

        {
            void* p[] = {&d_in_img, &d_tmp_img, &oh, &ow, &in_h, &in_w, &is_bgr};
            if (!tfcuda::launch_kernel(ctx, fn_resize_h, div_up(in_w, 16), div_up(oh, 16), 1, 16, 16, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }
        {
            void* p[] = {&d_tmp_img, &d_patch_in, &oh, &ow, &in_h, &in_w};
            if (!tfcuda::launch_kernel(ctx, fn_resize_v_norm_patch, 1024 / 16, 1024 / 16, 1, 16, 16, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }
        return run_encoder_from_patch(t0, out_ms);
    }

    bool set_image_chw_f32(const float* chw, int ih, int iw, int oh, int ow, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        has_image = false;
        orig_h = oh; orig_w = ow; in_h = ih; in_w = iw;

        size_t in_bytes = (size_t)3 * ih * iw * sizeof(float);
        if (!reserve(in_bytes, cap_in_bytes, d_in_img, &h_in_img)) return false;

        memcpy(h_in_img, chw, in_bytes);
        if (!transfer(d_in_img, h_in_img, in_bytes, cudaMemcpyHostToDevice)) return false;
        {
            void* p[] = {&d_in_img, &d_patch_in, &ih, &iw};
            if (!tfcuda::launch_kernel(ctx, fn_norm_patch_chw, 1024 / 16, 1024 / 16, 1, 16, 16, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }
        return run_encoder_from_patch(t0, out_ms);
    }

    bool get_image_embedding(float* out_chw) {
        if (!has_image) { g_last_error = "No image set"; return false; }
        std::vector<float> hwc(4096 * 256);
        cudaError_t ce = cudaMemcpy(hwc.data(), d_img_emb, hwc.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) { g_last_error = cudaGetErrorString(ce); return false; }
        for (int pix = 0; pix < 4096; ++pix) {
            const float* src = hwc.data() + pix * 256;
            for (int c = 0; c < 256; ++c) out_chw[c * 4096 + pix] = src[c];
        }
        return true;
    }

    bool launch_linear_f32(void* dX, void* dW, void* dB, void* dY, int M, int N, int K, int flags) {
        void* p[] = {&dX, &dW, &dB, &dY, &M, &N, &K, &flags};
        unsigned int bx = (unsigned int)std::min(N, 64);
        if (!tfcuda::launch_kernel(ctx, fn_linear_f32, div_up(N, (int)bx), (unsigned int)M, 1, bx, 1, 1, 0, p)) {
            g_last_error = ctx.last_error; return false;
        }
        return true;
    }

    bool predict(
        const float* point_coords, const int* point_labels, int n_points,
        const float* box_xyxy, int has_box,
        const float* mask_input, int has_mask_input,
        int multimask_output, int return_logits,
        void* out_masks_buf, float* out_iou, float* out_low_res,
        double* out_ms)
    {
        if (!has_image) { g_last_error = "Must call set_image before predict"; return false; }
        auto t0 = std::chrono::steady_clock::now();

        int c_out = multimask_output ? 3 : 1;
        int c_off = multimask_output ? 1 : 0;
        size_t out_elem_sz = return_logits ? sizeof(float) : sizeof(uint8_t);
        size_t out_bytes = (size_t)c_out * orig_h * orig_w * out_elem_sz;
        if (!reserve(out_bytes, cap_out_bytes, d_out_masks, &h_out_masks)) return false;

        // 1. PromptEncoder sparse tokens in pinned host buffer (~2 us)
        float* tok_dst = static_cast<float*>(h_tok_pe);
        const float* gauss = h_pe_gaussian.data();
        const float* pt_emb = h_pe_points.data();
        memcpy(tok_dst, h_dec_iou_mask.data(), 5 * 256 * sizeof(float));
        int n_tok = 5;

        auto encode_coord = [&](double ox, double oy, float* dst, const float* add_emb) {
            double tx = ox * ((double)in_w / (double)orig_w) + 0.5;
            double ty = oy * ((double)in_h / (double)orig_h) + 0.5;
            float cx = 2.0f * ((float)tx / 1024.0f) - 1.0f;
            float cy = 2.0f * ((float)ty / 1024.0f) - 1.0f;
            constexpr float kTwoPi = 6.28318530717958647692f;
            for (int j = 0; j < 128; ++j) {
                float a = kTwoPi * (cx * gauss[j] + cy * gauss[128 + j]);
                dst[j]       = sinf(a) + add_emb[j];
                dst[128 + j] = cosf(a) + add_emb[128 + j];
            }
        };

        if (n_points > 0 && point_coords && point_labels) {
            for (int i = 0; i < n_points; ++i) {
                if (n_tok >= kMaxTok) break;
                int lbl = point_labels[i];
                float* dst = tok_dst + n_tok * 256;
                if (lbl == -1) memcpy(dst, pt_emb + 4 * 256, 256 * sizeof(float));
                else if (lbl == 0) encode_coord(point_coords[2*i], point_coords[2*i + 1], dst, pt_emb + 0 * 256);
                else encode_coord(point_coords[2*i], point_coords[2*i + 1], dst, pt_emb + 1 * 256);
                n_tok++;
            }
            if (!has_box && n_tok < kMaxTok) {
                memcpy(tok_dst + n_tok * 256, pt_emb + 4 * 256, 256 * sizeof(float));
                n_tok++;
            }
        }
        if (has_box && box_xyxy && n_tok + 2 <= kMaxTok) {
            encode_coord(box_xyxy[0], box_xyxy[1], tok_dst + (n_tok + 0) * 256, pt_emb + 2 * 256);
            encode_coord(box_xyxy[2], box_xyxy[3], tok_dst + (n_tok + 1) * 256, pt_emb + 3 * 256);
            n_tok += 2;
        }

        size_t tok_bytes = (size_t)n_tok * 256 * sizeof(float);
        if (!transfer(d_tok_pe, h_tok_pe, tok_bytes, cudaMemcpyHostToDevice)) return false;
        if (!transfer(d_q_tok, d_tok_pe, tok_bytes, cudaMemcpyDeviceToDevice)) return false;

        if (has_mask_input && mask_input) {
            memcpy(h_mask_in, mask_input, 65536 * sizeof(float));
            if (!transfer(d_mask_in, h_mask_in, 65536 * sizeof(float), cudaMemcpyHostToDevice)) return false;
        }

        // Dense prompt embeddings -> d_keys
        if (has_mask_input && mask_input) {
            void* p0[] = {&d_mask_in, &pe_mc0_w, &pe_mc0_b, &pe_mln1_w, &pe_mln1_b, &d_mask_c0};
            if (!tfcuda::launch_kernel(ctx, fn_mask_c0, 128/16, 128/16, 1, 16, 16, 1, 0, p0)) return dispatch_error();
            void* p3[] = {&d_mask_c0, &pe_mc3_w, &pe_mc3_b, &pe_mln4_w, &pe_mln4_b, &d_mask_c3};
            if (!tfcuda::launch_kernel(ctx, fn_mask_c3, 64/16, 64/16, 1, 16, 16, 1, 0, p3)) return dispatch_error();
            void* p6[] = {&d_mask_c3, &pe_mc6_w, &pe_mc6_b, &d_img_emb, &d_keys};
            if (!tfcuda::launch_kernel(ctx, fn_mask_c6, 256/64, 4096/4, 1, 64, 4, 1, 0, p6)) return dispatch_error();
        } else {
            void* p[] = {&d_img_emb, &pe_no_mask, &d_keys};
            if (!tfcuda::launch_kernel(ctx, fn_add_no_mask, 1, 4096/4, 1, 64, 4, 1, 0, p)) return dispatch_error();
        }

        int tok_n4 = (n_tok * 256) / 4;
        int img_n4 = (4096 * 256) / 4;
        int D256 = 256, D128 = 128, M4096 = 4096, zero = 0;
        float eps1e5 = 1e-5f;

        // 2. TwoWayTransformer: 2 layers (ALL FP32!)
        for (int li = 0; li < 2; ++li) {
            const auto& DL = dec_layers[li];

            void* q_in = d_q_tok;
            if (li > 0) {
                void* p[] = {&d_q_tok, &d_tok_pe, &d_tok_a, &tok_n4};
                if (!tfcuda::launch_kernel(ctx, fn_vec_add_f32, div_up(tok_n4, 64), 1, 1, 64, 1, 1, 0, p)) return dispatch_error();
                q_in = d_tok_a;
            }
            if (!launch_linear_f32(q_in,    DL.sa.qw, DL.sa.qb, d_tok_b, n_tok, 256, 256, 0)) return false;
            if (!launch_linear_f32(q_in,    DL.sa.kw, DL.sa.kb, d_tok_c, n_tok, 256, 256, 0)) return false;
            if (!launch_linear_f32(d_q_tok, DL.sa.vw, DL.sa.vb, d_tok_d, n_tok, 256, 256, 0)) return false;
            {
                void* p[] = {&d_tok_b, &d_tok_c, &d_tok_d, &d_tok_a, &n_tok};
                if (!tfcuda::launch_kernel(ctx, fn_dec_sa, (unsigned int)n_tok, 8, 1, 32, 1, 1, 0, p)) return dispatch_error();
            }
            if (!launch_linear_f32(d_tok_a, DL.sa.ow, DL.sa.ob, d_q_tok, n_tok, 256, 256, (li == 0) ? 0 : 2)) return false;
            {
                void* nw = DL.norm1_w; void* nb = DL.norm1_b;
                void* p[] = {&d_q_tok, &nw, &nb, &n_tok, &D256, &eps1e5};
                if (!tfcuda::launch_kernel(ctx, fn_ln_f32, (unsigned int)n_tok, 1, 1, 256, 1, 1, 0, p)) return dispatch_error();
            }

            // Cross-attn token-to-image
            {
                void* p1[] = {&d_q_tok, &d_tok_pe, &d_tok_a, &tok_n4};
                if (!tfcuda::launch_kernel(ctx, fn_vec_add_f32, div_up(tok_n4, 64), 1, 1, 64, 1, 1, 0, p1)) return dispatch_error();
                void* p2[] = {&d_keys, &pe_dense, &d_keys_pe, &img_n4};
                if (!tfcuda::launch_kernel(ctx, fn_vec_add_f32, div_up(img_n4, 256), 1, 1, 256, 1, 1, 0, p2)) return dispatch_error();
            }
            if (!launch_linear_f32(d_tok_a, DL.t2i.qw, DL.t2i.qb, d_tok_b, n_tok, 128, 256, 0)) return false;
            if (!tfcuda::lt_gemm(ctx, 4096, 128, 256, false, true, CUDA_R_32F, d_keys_pe, 256, CUDA_R_32F, DL.t2i.kw, 256, CUDA_R_32F, d_img_128_a, 128, 1.0f, 0.0f)) return dispatch_error();
            if (!tfcuda::lt_gemm(ctx, 4096, 128, 256, false, true, CUDA_R_32F, d_keys,    256, CUDA_R_32F, DL.t2i.vw, 256, CUDA_R_32F, d_img_128_b, 128, 1.0f, 0.0f)) return dispatch_error();
            {
                void* kb = DL.t2i.kb; void* vb = DL.t2i.vb;
                void* pk[] = {&d_img_128_a, &kb, &d_img_128_a, &M4096, &D128, &zero};
                if (!tfcuda::launch_kernel(ctx, fn_add_bias_res_f32, 1, 4096/8, 1, 32, 8, 1, 0, pk)) return dispatch_error();
                void* pv[] = {&d_img_128_b, &vb, &d_img_128_b, &M4096, &D128, &zero};
                if (!tfcuda::launch_kernel(ctx, fn_add_bias_res_f32, 1, 4096/8, 1, 32, 8, 1, 0, pv)) return dispatch_error();
                void* pa[] = {&d_tok_b, &d_img_128_a, &d_img_128_b, &d_tok_c, &n_tok};
                if (!tfcuda::launch_kernel(ctx, fn_dec_t2i, (unsigned int)n_tok, 8, 1, 256, 1, 1, 0, pa)) return dispatch_error();
            }
            if (!launch_linear_f32(d_tok_c, DL.t2i.ow, DL.t2i.ob, d_q_tok, n_tok, 256, 128, 2)) return false;
            {
                void* nw = DL.norm2_w; void* nb = DL.norm2_b;
                void* p[] = {&d_q_tok, &nw, &nb, &n_tok, &D256, &eps1e5};
                if (!tfcuda::launch_kernel(ctx, fn_ln_f32, (unsigned int)n_tok, 1, 1, 256, 1, 1, 0, p)) return dispatch_error();
            }

            // MLP + norm3
            if (!launch_linear_f32(d_q_tok,   DL.mlp_w1, DL.mlp_b1, d_tok_mlp, n_tok, 2048, 256, 1)) return false;
            if (!launch_linear_f32(d_tok_mlp, DL.mlp_w2, DL.mlp_b2, d_q_tok,   n_tok, 256, 2048, 2)) return false;
            {
                void* nw = DL.norm3_w; void* nb = DL.norm3_b;
                void* p[] = {&d_q_tok, &nw, &nb, &n_tok, &D256, &eps1e5};
                if (!tfcuda::launch_kernel(ctx, fn_ln_f32, (unsigned int)n_tok, 1, 1, 256, 1, 1, 0, p)) return dispatch_error();
            }

            // Cross-attn image-to-token
            {
                void* p1[] = {&d_q_tok, &d_tok_pe, &d_tok_a, &tok_n4};
                if (!tfcuda::launch_kernel(ctx, fn_vec_add_f32, div_up(tok_n4, 64), 1, 1, 64, 1, 1, 0, p1)) return dispatch_error();
            }
            if (!launch_linear_f32(d_tok_a, DL.i2t.kw, DL.i2t.kb, d_tok_b, n_tok, 128, 256, 0)) return false;
            if (!launch_linear_f32(d_q_tok, DL.i2t.vw, DL.i2t.vb, d_tok_c, n_tok, 128, 256, 0)) return false;
            if (!tfcuda::lt_gemm(ctx, 4096, 128, 256, false, true, CUDA_R_32F, d_keys_pe, 256, CUDA_R_32F, DL.i2t.qw, 256, CUDA_R_32F, d_img_128_a, 128, 1.0f, 0.0f)) return dispatch_error();
            {
                void* qb = DL.i2t.qb;
                void* pq[] = {&d_img_128_a, &qb, &d_img_128_a, &M4096, &D128, &zero};
                if (!tfcuda::launch_kernel(ctx, fn_add_bias_res_f32, 1, 4096/8, 1, 32, 8, 1, 0, pq)) return dispatch_error();
                void* pa[] = {&d_img_128_a, &d_tok_b, &d_tok_c, &d_img_128_c, &n_tok};
                if (!tfcuda::launch_kernel(ctx, fn_dec_i2t, 4096/64, 8/4, 1, 64, 4, 1, 0, pa)) return dispatch_error();
            }
            if (!tfcuda::lt_gemm(ctx, 4096, 256, 128, false, true, CUDA_R_32F, d_img_128_c, 128, CUDA_R_32F, DL.i2t.ow, 128, CUDA_R_32F, d_keys, 256, 1.0f, 1.0f)) return dispatch_error();
            {
                void* ob = DL.i2t.ob; void* nw = DL.norm4_w; void* nb = DL.norm4_b;
                void* po[] = {&d_keys, &ob, &d_keys, &M4096, &D256, &zero};
                if (!tfcuda::launch_kernel(ctx, fn_add_bias_res_f32, 1, 4096/4, 1, 64, 4, 1, 0, po)) return dispatch_error();
                void* pn[] = {&d_keys, &nw, &nb, &M4096, &D256, &eps1e5};
                if (!tfcuda::launch_kernel(ctx, fn_ln_f32, 4096, 1, 1, 256, 1, 1, 0, pn)) return dispatch_error();
            }
        }

        // 3. Final Token-to-Image Attention + norm_final_attn
        {
            void* p1[] = {&d_q_tok, &d_tok_pe, &d_tok_a, &tok_n4};
            if (!tfcuda::launch_kernel(ctx, fn_vec_add_f32, div_up(tok_n4, 64), 1, 1, 64, 1, 1, 0, p1)) return dispatch_error();
            void* p2[] = {&d_keys, &pe_dense, &d_keys_pe, &img_n4};
            if (!tfcuda::launch_kernel(ctx, fn_vec_add_f32, div_up(img_n4, 256), 1, 1, 256, 1, 1, 0, p2)) return dispatch_error();
        }
        if (!launch_linear_f32(d_tok_a, dec_final_t2i.qw, dec_final_t2i.qb, d_tok_b, n_tok, 128, 256, 0)) return false;
        if (!tfcuda::lt_gemm(ctx, 4096, 128, 256, false, true, CUDA_R_32F, d_keys_pe, 256, CUDA_R_32F, dec_final_t2i.kw, 256, CUDA_R_32F, d_img_128_a, 128, 1.0f, 0.0f)) return dispatch_error();
        if (!tfcuda::lt_gemm(ctx, 4096, 128, 256, false, true, CUDA_R_32F, d_keys,    256, CUDA_R_32F, dec_final_t2i.vw, 256, CUDA_R_32F, d_img_128_b, 128, 1.0f, 0.0f)) return dispatch_error();
        {
            void* kb = dec_final_t2i.kb; void* vb = dec_final_t2i.vb;
            void* pk[] = {&d_img_128_a, &kb, &d_img_128_a, &M4096, &D128, &zero};
            if (!tfcuda::launch_kernel(ctx, fn_add_bias_res_f32, 1, 4096/8, 1, 32, 8, 1, 0, pk)) return dispatch_error();
            void* pv[] = {&d_img_128_b, &vb, &d_img_128_b, &M4096, &D128, &zero};
            if (!tfcuda::launch_kernel(ctx, fn_add_bias_res_f32, 1, 4096/8, 1, 32, 8, 1, 0, pv)) return dispatch_error();
            void* pa[] = {&d_tok_b, &d_img_128_a, &d_img_128_b, &d_tok_c, &n_tok};
            if (!tfcuda::launch_kernel(ctx, fn_dec_t2i, (unsigned int)n_tok, 8, 1, 256, 1, 1, 0, pa)) return dispatch_error();
        }
        if (!launch_linear_f32(d_tok_c, dec_final_t2i.ow, dec_final_t2i.ob, d_q_tok, n_tok, 256, 128, 2)) return false;
        {
            void* p[] = {&d_q_tok, &dec_norm_final_w, &dec_norm_final_b, &n_tok, &D256, &eps1e5};
            if (!tfcuda::launch_kernel(ctx, fn_ln_f32, (unsigned int)n_tok, 1, 1, 256, 1, 1, 0, p)) return dispatch_error();
        }

        // 4. Output Upscaling (ConvTranspose2d pixel-shuffle + LN2d + GELU)
        if (!tfcuda::lt_gemm(ctx, 4096, 256, 256, false, true, CUDA_R_32F, d_keys, 256, CUDA_R_32F, dec_up0_w, 256, CUDA_R_32F, d_up0_raw, 256, 1.0f, 0.0f)) return dispatch_error();
        {
            void* p[] = {&d_up0_raw, &dec_up0_b, &dec_up1_w, &dec_up1_b, &d_up0};
            if (!tfcuda::launch_kernel(ctx, fn_up0, 128, 128, 1, 32, 1, 1, 0, p)) return dispatch_error();
        }
        if (!tfcuda::lt_gemm(ctx, 16384, 128, 64, false, true, CUDA_R_32F, d_up0, 64, CUDA_R_32F, dec_up3_w, 64, CUDA_R_32F, d_up1_raw, 128, 1.0f, 0.0f)) return dispatch_error();
        {
            void* p[] = {&d_up1_raw, &dec_up3_b, &d_up1};
            if (!tfcuda::launch_kernel(ctx, fn_up1, 1, 256/8, 256, 32, 8, 1, 0, p)) return dispatch_error();
        }

        // 5. 4 Hypernetwork MLPs (queries[1..4] -> d_hyper_in[0..3, 32])
        for (int hi = 0; hi < 4; ++hi) {
            void* tok_ptr = static_cast<float*>(d_q_tok) + (1 + hi) * 256;
            void* out_ptr = static_cast<float*>(d_hyper_in) + hi * 32;
            if (!launch_linear_f32(tok_ptr,    dec_hyper_w[hi][0], dec_hyper_b[hi][0], d_hyper_h0, 1, 256, 256, 1)) return false;
            if (!launch_linear_f32(d_hyper_h0, dec_hyper_w[hi][1], dec_hyper_b[hi][1], d_hyper_h1, 1, 256, 256, 1)) return false;
            if (!launch_linear_f32(d_hyper_h1, dec_hyper_w[hi][2], dec_hyper_b[hi][2], out_ptr,    1, 32,  256, 0)) return false;
        }

        // 6. IoU Prediction Head (queries[0] -> d_iou_out[4])
        if (!launch_linear_f32(d_q_tok,    dec_iou_w[0], dec_iou_b[0], d_hyper_h0, 1, 256, 256, 1)) return false;
        if (!launch_linear_f32(d_hyper_h0, dec_iou_w[1], dec_iou_b[1], d_hyper_h1, 1, 256, 256, 1)) return false;
        if (!launch_linear_f32(d_hyper_h1, dec_iou_w[2], dec_iou_b[2], d_iou_out,  1, 4,   256, 0)) return false;

        // 7. Mask dot product -> d_low_res [4, 256, 256]
        {
            void* p[] = {&d_hyper_in, &d_up1, &d_low_res};
            if (!tfcuda::launch_kernel(ctx, fn_hyper_dot, 65536/256, 1, 1, 256, 1, 1, 0, p)) return dispatch_error();
        }

        // 8. Two-step exact bilinear PostprocessMasks on GPU
        {
            int s256 = 256, g1024 = 1024;
            void* p1[] = {&d_low_res, &d_mid_masks, &s256, &s256, &in_h, &in_w, &g1024, &g1024, &c_off, &c_out};
            if (!tfcuda::launch_kernel(ctx, fn_bilin1, div_up(in_w, 16), div_up(in_h, 16), (unsigned int)c_out, 16, 16, 1, 0, p1)) return dispatch_error();

            void* p2[] = {&d_mid_masks, &d_out_masks, &in_h, &in_w, &orig_h, &orig_w, &c_out};
            if (!tfcuda::launch_kernel(ctx, return_logits ? fn_bilin2_f32 : fn_bilin2_bool,
                                  div_up(orig_w, 16), div_up(orig_h, 16), (unsigned int)c_out, 16, 16, 1, 0, p2)) return dispatch_error();
        }

        // Async D2H copies of compact outputs -> single synchronize!
        if (out_masks_buf) {
            if (!transfer(h_out_masks, d_out_masks, out_bytes, cudaMemcpyDeviceToHost)) return false;
        }
        if (out_iou) {
            if (!transfer(h_iou_out, d_iou_out, 4 * sizeof(float), cudaMemcpyDeviceToHost)) return false;
        }
        if (out_low_res) {
            if (!transfer(h_low_res, static_cast<const float*>(d_low_res) + c_off * 65536,
                            (size_t)c_out * 65536 * sizeof(float), cudaMemcpyDeviceToHost)) return false;
        }

        cudaError_t ce = cudaStreamSynchronize(ctx.stream);
        if (ce != cudaSuccess) {
            g_last_error = std::string("Decoder stream sync error: ") + cudaGetErrorString(ce);
            return false;
        }

        if (out_masks_buf) memcpy(out_masks_buf, h_out_masks, out_bytes);
        if (out_iou) {
            const float* iou_all = static_cast<const float*>(h_iou_out);
            for (int c = 0; c < c_out; ++c) out_iou[c] = iou_all[c_off + c];
        }
        if (out_low_res) memcpy(out_low_res, h_low_res, (size_t)c_out * 65536 * sizeof(float));

        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return true;
    }

    ~SamCudaEngine() {
        if (ev_enc_start) cudaEventDestroy(ev_enc_start);
        if (ev_enc_end) cudaEventDestroy(ev_enc_end);
        auto fd = [](void*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto fh = [](void*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        fd(d_patch_in); fd(d_res); fd(d_xnorm); fd(d_mlp);
        fd(d_q); fd(d_k); fd(d_v); fd(d_attn_out);
        fd(d_neck_a); fd(d_neck_b); fd(d_img_emb);
        fd(d_in_img); fh(h_in_img); fd(d_tmp_img); fd(d_out_masks); fh(h_out_masks);
        fd(d_tok_pe); fh(h_tok_pe); fd(d_q_tok);
        fd(d_tok_a); fd(d_tok_b); fd(d_tok_c); fd(d_tok_d); fd(d_tok_mlp);
        fd(d_keys); fd(d_keys_pe);
        fd(d_img_128_a); fd(d_img_128_b); fd(d_img_128_c);
        fd(d_up0_raw); fd(d_up0); fd(d_up1_raw); fd(d_up1);
        fd(d_hyper_h0); fd(d_hyper_h1); fd(d_hyper_in);
        fd(d_low_res); fh(h_low_res); fd(d_iou_out); fh(h_iou_out);
        fd(d_mid_masks); fd(d_mask_in); fh(h_mask_in); fd(d_mask_c0); fd(d_mask_c3);
        tfcuda::free_tfw_weights(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

void tf_sam_destroy(void* handle);
void* tf_sam_create(const char* cu_path, const char* core_inc_dir, const char* tfw_path, int device_id) {
    auto* eng = new SamCudaEngine();
    if (!eng->init(cu_path, core_inc_dir, tfw_path, device_id)) {
        delete eng;
        return nullptr;
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
        tf_sam_destroy(eng);
        return nullptr;
    }
    return eng;
}

void tf_sam_destroy(void* handle) {
    delete static_cast<SamCudaEngine*>(handle);
}

const char* tf_sam_last_error() {
    return g_last_error.c_str();
}

const char* tf_sam_device_info(void* handle) {
    return handle ? static_cast<SamCudaEngine*>(handle)->device_info_str.c_str() : "";
}

double tf_sam_last_enc_gpu_ms(void* handle) {
    return handle ? static_cast<SamCudaEngine*>(handle)->last_enc_gpu_ms : 0.0;
}

int tf_sam_has_cuda_graph(void* handle) {
    if (!handle) return 0;
    auto* eng = static_cast<SamCudaEngine*>(handle);
    return tfcuda::graph_has(eng->ctx, SamCudaEngine::kEncGraphKey) ? 1 : 0;
}

int tf_sam_set_image_u8(
    void* handle,
    const uint8_t* rgb_hwc,
    int orig_h, int orig_w,
    int is_bgr,
    double* out_ms)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<SamCudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<SamCudaEngine*>(handle);
    if (!eng || !rgb_hwc) { g_last_error = "Null arg"; return -1; }
    return eng->finish_call(eng->set_image_u8(rgb_hwc, orig_h, orig_w, is_bgr, out_ms));
}

int tf_sam_set_image_chw_f32(
    void* handle,
    const float* chw,
    int in_h, int in_w,
    int orig_h, int orig_w,
    double* out_ms)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<SamCudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<SamCudaEngine*>(handle);
    if (!eng || !chw) { g_last_error = "Null arg"; return -1; }
    return eng->finish_call(eng->set_image_chw_f32(chw, in_h, in_w, orig_h, orig_w, out_ms));
}

int tf_sam_get_image_embedding(void* handle, float* out_chw_256x64x64) {
    if (!handle) { g_last_error = "null handle"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<SamCudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<SamCudaEngine*>(handle);
    if (!eng || !out_chw_256x64x64) { g_last_error = "Null arg"; return -1; }
    return eng->get_image_embedding(out_chw_256x64x64) ? 0 : -1;
}

int tf_sam_predict(
    void* handle,
    const float* point_coords,
    const int*   point_labels,
    int n_points,
    const float* box_xyxy,
    int has_box,
    const float* mask_input_256x256,
    int has_mask_input,
    int multimask_output,
    int return_logits,
    void*  out_masks_buf,
    float* out_iou,
    float* out_low_res,
    double* out_ms)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<SamCudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<SamCudaEngine*>(handle);
    if (!eng) { g_last_error = "Null handle"; return -1; }
    return eng->finish_call(eng->predict(
        point_coords, point_labels, n_points,
        box_xyxy, has_box,
        mask_input_256x256, has_mask_input,
        multimask_output, return_logits,
        out_masks_buf, out_iou, out_low_res, out_ms));
}

} // extern "C"
