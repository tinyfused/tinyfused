// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA BiRefNet-general Engine (C++17 + NVRTC + cuBLASLt + CUDA Graphs)
// ZERO PyTorch / ONNX Runtime / TensorRT / nvcc-CLI at runtime!
// Links ONLY against libcuda.so.1, libcudart.so.12, libnvrtc.so.12, libcublasLt.so.12.
//
// Highlights:
//   - Consumes the exact `.tfw` + `.tfw.json` binary packed by `pack_birefnet_weights.py` (441.8 MB)
//   - cuBLASLt FP16 Tensor Core GEMMs with IEEE FP32 accumulation + fused BIAS / RELU_BIAS / beta=1 residual
//   - Register-to-Register Ampere Tensor Core Swin-L ws=12 Window FlashAttention-2 (ZERO N x N DRAM!)
//   - Ampere Tensor Core Fused Implicit-GEMM DCNv2 (all 20 layers, ZERO 822 MB cols buffer!)
//   - Ampere Tensor Core Fused Implicit-GEMM Conv2d (ZERO im2col DRAM!)
//   - Algebraic final conv_out1 fusion (eliminates 905 MB of 1024^2 DRAM!)
//   - Entire 1024x1024 forward + postprocess captured into ONE CUDA Graph (< 10 us CPU launch)!

#include "tf_cuda_core.h"
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

static thread_local std::string g_last_error;

static inline unsigned int div_up(int a, int b) {
    return (unsigned int)((a + b - 1) / b);
}

enum BfEpi : int {
    EPI_STORE_T = 0,
    EPI_RELU_T  = 2,
    EPI_OFF_MOD = 7,
};

struct SwinBlockPtrs {
    void *norm1_w, *norm1_b;
    void *qkv_w, *qkv_b, *rpb;
    void *proj_w, *proj_b;
    void *norm2_w, *norm2_b;
    void *fc1_w, *fc1_b, *fc2_w, *fc2_b;
};

struct DcnBranchPtrs {
    void *off_mod_w, *off_mod_b;
    void *reg_w, *reg_b;
    int k;
};

struct BasicDecBlkPtrs {
    void *conv_in_w, *conv_in_b;
    DcnBranchPtrs branches[4];
    void *gap_w, *gap_b;
    void *conv1_w, *conv1_b;
    void *conv_out_w, *conv_out_b;
    int c_in, c_out;
};

struct IptBlkPtrs {
    void *conv1_w, *conv1_b;
    void *conv_out_w, *conv_out_b;
    int c_in, c_out;
};

struct BiRefNetCudaEngine {
    static constexpr uint64_t kGraphU8Mask    = 1;
    static constexpr uint64_t kGraphNchwLogit = 2;

    tfcuda::Context ctx;
    tfcuda::MappedWeights weights;
    std::string device_info_str;

    // Weight device pointers
    void *pe_proj_w = nullptr, *pe_proj_b = nullptr, *pe_norm_w = nullptr, *pe_norm_b = nullptr;
    SwinBlockPtrs swin_blocks[4][18]{};
    SwinBlockPtrs half_blocks[2][2]{};
    void* half_red_w[2]{};
    std::vector<void*> d_doubled;
    void *bb_norm_w[4]{}, *bb_norm_b[4]{};
    void *ds_norm_w[3]{}, *ds_norm_b[3]{}, *ds_red_w[3]{};

    BasicDecBlkPtrs blk_squeeze{}, blk_dec4{}, blk_dec3{}, blk_dec2{}, blk_dec1{};
    void *lat_w[3]{}, *lat_b[3]{};
    void *gdt_conv_w[3]{}, *gdt_conv_b[3]{}, *gdt_attn_w[3]{}, *gdt_attn_b[3]{};
    IptBlkPtrs ipt_blks[5]{};
    void *out_w_p1 = nullptr, *out_w_ipt1 = nullptr, *out_b = nullptr;

    // CUDA kernels
    CUmodule mod = nullptr;
    CUfunction fn_pre_u8 = nullptr;
    CUfunction fn_nchw_nhwc = nullptr;
    CUfunction fn_patch_embed = nullptr;
    CUfunction fn_swin_ln1 = nullptr;
    CUfunction fn_win_attn = nullptr;
    CUfunction fn_swin_unroll_ln2 = nullptr;
    CUfunction fn_bias_gelu_f32_f16 = nullptr;
    CUfunction fn_bias_relu_f32_f16 = nullptr;
    CUfunction fn_patch_merge = nullptr;
    CUfunction fn_ln_out = nullptr;
    CUfunction fn_swin_ln1_split = nullptr;
    CUfunction fn_win_attn_f32 = nullptr;
    CUfunction fn_swin_unroll_ln2_split = nullptr;
    CUfunction fn_bias_gelu_split = nullptr;
    CUfunction fn_patch_merge_split = nullptr;
    CUfunction fn_conv2d_32x64 = nullptr;
    CUfunction fn_conv2d_64x64 = nullptr;
    CUfunction fn_conv_sum = nullptr;
    CUfunction fn_dcnv2 = nullptr;
    CUfunction fn_resize_f32 = nullptr;
    CUfunction fn_resize_f16 = nullptr;
    CUfunction fn_resize_add_f32_f16 = nullptr;
    CUfunction fn_to_patches = nullptr;
    CUfunction fn_offmod_k1 = nullptr;
    CUfunction fn_gap_mean = nullptr;
    CUfunction fn_gap_proj = nullptr;
    CUfunction fn_gap_bcast = nullptr;
    CUfunction fn_gdt_gate = nullptr;
    CUfunction fn_final_p1 = nullptr;
    CUfunction fn_final_head = nullptr;
    CUfunction fn_sig_p1 = nullptr;
    CUfunction fn_sig_p2 = nullptr;
    CUfunction fn_probs_u8 = nullptr;

    // Pinned host + Device IO staging
    void *h_io_nchw = nullptr, *d_io_nchw = nullptr;
    void *h_io_u8 = nullptr,   *d_io_u8 = nullptr;
    void *h_inv_max = nullptr, *d_inv_max = nullptr;
    void *h_io_logits = nullptr, *d_io_logits = nullptr;
    void *h_io_mask_u8 = nullptr, *d_io_mask_u8 = nullptr;

    // Elements of a Swin band: large enough for efficient products, small enough for an L2 cache
    // that holds the band's queries, keys and values (or MLP activations) next to its residual.
    static constexpr int kBandElems = 2000000;
    // Blocks that keep every processor of a large card busy in a convolution
    static constexpr int kConvBlocks = 256;

    // Static Device Scratch (~510 MB total)
    void *d_img_f32 = nullptr, *d_img_half = nullptr;
    void *d_x1 = nullptr, *d_x2 = nullptr, *d_x3 = nullptr, *d_x4 = nullptr;
    void *d_res = nullptr, *d_work_a = nullptr, *d_work_b = nullptr, *d_aspp = nullptr, *d_g_tmp = nullptr;
    void *d_mid = nullptr, *d_mid2 = nullptr, *d_off = nullptr, *d_mod = nullptr;
    void *d_gap_mean = nullptr, *d_gap_vec = nullptr, *d_p1_1ch = nullptr;
    void *d_probs = nullptr, *d_tg_min = nullptr, *d_tg_max = nullptr, *d_mm = nullptr;
    void *d_head_coef = nullptr;

    // Graph state & GPU timing
    cudaEvent_t ev_start = nullptr, ev_end = nullptr;
    double last_gpu_ms = 0.0;
    int calls_u8 = 0;
    int calls_nchw = 0;
    bool use_cuda_graph = true;

    // Required tensor: a missing key is recorded and fails create.

    mutable std::string missing_key;

    void* wptr(const std::string& k) {
        void* p = weights.ptr(k);

        if (!p && missing_key.empty()) missing_key = k;
        if (!p) g_last_error = "Missing BiRefNet weight: " + k;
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

    bool init(const char* cu_path, const char* core_inc_dir, const char* tfw_path, int device_id) {
        g_last_error.clear();
        if (!tfcuda::init_context(ctx, device_id, 32)) {
            g_last_error = ctx.last_error;
            return false;
        }
        if (!tfw_path || !tfw_path[0]) {
            g_last_error = "Null or empty tfw_path";
            return false;
        }
        std::string resolved_cu = (cu_path && cu_path[0])
            ? std::string(cu_path)
            : tfcuda::resolve_shader_path("tf_birefnet_cuda.cuh", "birefnet");
        if (resolved_cu.empty()) {
            g_last_error = "Failed to locate tf_birefnet_cuda.cuh";
            return false;
        }
        if (!tfcuda::load_tfw_weights(ctx, tfw_path, weights, /*keep_host_mmap=*/false)) {
            g_last_error = ctx.last_error;
            return false;
        }
        if (!weights.precision.empty() && weights.precision != "fp16") {
            g_last_error = "Bare-CUDA BiRefNet requires fp16 .tfw (got " + weights.precision + ")";
            return false;
        }
        device_info_str = ctx.device_name + " (sm_" + std::to_string(ctx.cc_major) +
                          std::to_string(ctx.cc_minor) + ", " + std::to_string(ctx.sm_count) +
                          " SMs, Bare-CUDA fp16+FP32acc+MMA-DCNv2+Graph)";

        // Compile or load cached CUBIN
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
        mod = tfcuda::compile_or_load_module(ctx, "tf_birefnet_cuda", cu_src, opts, /*use_fast_math=*/true);
        if (!mod) {
            g_last_error = ctx.last_error;
            return false;
        }

        auto gk = [&](const char* name) -> CUfunction {
            CUfunction f = tfcuda::get_kernel(ctx, mod, name);
            if (!f) g_last_error = ctx.last_error;
            return f;
        };
        if (!(fn_pre_u8               = gk("bf_preprocess_u8_to_f32"))) return false;
        if (!(fn_nchw_nhwc            = gk("bf_nchw_to_nhwc_f32"))) return false;
        if (!(fn_patch_embed          = gk("bf_patch_embed_ln"))) return false;
        if (!(fn_swin_ln1             = gk("bf_swin_ln1_winpart_f16"))) return false;
        if (!(fn_win_attn             = gk("bf_swin_window_flash_attn_f16"))) return false;
        if (!(fn_swin_unroll_ln2      = gk("bf_swin_unroll_add_ln2_f32_to_f16"))) return false;
        if (!(fn_bias_gelu_f32_f16    = gk("bf_bias_gelu_f32_to_f16"))) return false;
        if (!(fn_bias_relu_f32_f16    = gk("bf_bias_relu_f32_to_f16"))) return false;
        if (!(fn_patch_merge          = gk("bf_patch_merging_ln_f16"))) return false;
        if (!(fn_ln_out               = gk("bf_layernorm_f32_to_f16_strided"))) return false;
        if (!(fn_swin_ln1_split       = gk("bf_swin_ln1_winpart_split"))) return false;
        if (!(fn_win_attn_f32         = gk("bf_swin_window_flash_attn_f32"))) return false;
        if (!(fn_swin_unroll_ln2_split= gk("bf_swin_unroll_add_ln2_split"))) return false;
        if (!(fn_bias_gelu_split      = gk("bf_bias_gelu_f32_to_split"))) return false;
        if (!(fn_patch_merge_split    = gk("bf_patch_merging_ln_split"))) return false;
        if (!(fn_conv2d_32x64         = gk("bf_conv2d_f16_32x64"))) return false;
        if (!(fn_conv2d_64x64         = gk("bf_conv2d_f16_64x64"))) return false;
        if (!(fn_conv_sum             = gk("bf_conv_sum"))) return false;
        if (!(fn_dcnv2                = gk("bf_dcnv2_f16"))) return false;
        if (!(fn_resize_f32           = gk("bf_resize_ac_f32"))) return false;
        if (!(fn_resize_f16           = gk("bf_resize_ac_f16"))) return false;
        if (!(fn_resize_add_f32_f16   = gk("bf_resize_add_f32_to_f16"))) return false;
        if (!(fn_to_patches           = gk("bf_to_patches_f16"))) return false;
        if (!(fn_offmod_k1            = gk("bf_dcn_offmod_k1_f16"))) return false;
        if (!(fn_gap_mean             = gk("bf_aspp_gap_mean_f16"))) return false;
        if (!(fn_gap_proj             = gk("bf_aspp_gap_proj_f16"))) return false;
        if (!(fn_gap_bcast            = gk("bf_aspp_gap_bcast_f16"))) return false;
        if (!(fn_gdt_gate             = gk("bf_gdt_gate_f16"))) return false;
        if (!(fn_final_p1             = gk("bf_final_p1_dot_f16"))) return false;
        if (!(fn_final_head           = gk("bf_final_head"))) return false;
        if (!(fn_sig_p1               = gk("bf_sigmoid_minmax_p1"))) return false;
        if (!(fn_sig_p2               = gk("bf_sigmoid_minmax_p2"))) return false;
        if (!(fn_probs_u8             = gk("bf_probs_to_u8"))) return false;

        // Bind weight pointers
        pe_proj_w = wptr("bb.patch_embed.proj.w");
        pe_proj_b = wptr("bb.patch_embed.proj.b");
        pe_norm_w = wptr("bb.patch_embed.norm.w");
        pe_norm_b = wptr("bb.patch_embed.norm.b");

        const int depths[4] = {2, 2, 18, 2};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < depths[i]; ++j) {
                std::string p = "bb.layers." + std::to_string(i) + ".blocks." + std::to_string(j);
                auto& b = swin_blocks[i][j];
                b.norm1_w = wptr(p + ".norm1.w"); b.norm1_b = wptr(p + ".norm1.b");
                b.qkv_w   = wptr(p + ".qkv.w");   b.qkv_b   = wptr(p + ".qkv.b");
                b.rpb     = wptr(p + ".rpb");
                b.proj_w  = wptr(p + ".proj.w");  b.proj_b  = wptr(p + ".proj.b");
                b.norm2_w = wptr(p + ".norm2.w"); b.norm2_b = wptr(p + ".norm2.b");
                b.fc1_w   = wptr(p + ".fc1.w");   b.fc1_b   = wptr(p + ".fc1.b");
                b.fc2_w   = wptr(p + ".fc2.w");   b.fc2_b   = wptr(p + ".fc2.b");
            }
            bb_norm_w[i] = wptr("bb.norm" + std::to_string(i) + ".w");
            bb_norm_b[i] = wptr("bb.norm" + std::to_string(i) + ".b");
            if (i < 3) {
                std::string ds = "bb.layers." + std::to_string(i) + ".downsample";
                ds_norm_w[i] = wptr(ds + ".norm.w");
                ds_norm_b[i] = wptr(ds + ".norm.b");
                ds_red_w[i]  = wptr(ds + ".red.w");
            }
        }

        auto bind_dec = [&](BasicDecBlkPtrs& dst, const std::string& name, int cin, int cout) {
            dst.c_in = cin; dst.c_out = cout;
            dst.conv_in_w = wptr(name + ".conv_in.w");
            dst.conv_in_b = wptr(name + ".conv_in.b");
            const char* bnames[4] = {"aspp1", "aspp_deforms.0", "aspp_deforms.1", "aspp_deforms.2"};
            const int bks[4] = {1, 1, 3, 7};
            for (int bi = 0; bi < 4; ++bi) {
                std::string bp = name + ".dec_att." + bnames[bi] + ".atrous_conv";
                dst.branches[bi].k = bks[bi];
                dst.branches[bi].off_mod_w = wptr(bp + ".off_mod.w");
                dst.branches[bi].off_mod_b = wptr(bp + ".off_mod.b");
                dst.branches[bi].reg_w     = wptr(bp + ".reg.w");
                dst.branches[bi].reg_b     = wptr(bp + ".reg.b");
            }
            dst.gap_w      = wptr(name + ".dec_att.gap.w");
            dst.gap_b      = wptr(name + ".dec_att.gap.b");
            dst.conv1_w    = wptr(name + ".dec_att.conv1.w");
            dst.conv1_b    = wptr(name + ".dec_att.conv1.b");
            dst.conv_out_w = wptr(name + ".conv_out.w");
            dst.conv_out_b = wptr(name + ".conv_out.b");
        };
        bind_dec(blk_squeeze, "squeeze_module.0",       5760, 3072);
        bind_dec(blk_dec4,    "decoder.decoder_block4", 3456, 1536);
        bind_dec(blk_dec3,    "decoder.decoder_block3", 1920,  768);
        bind_dec(blk_dec2,    "decoder.decoder_block2",  960,  384);
        bind_dec(blk_dec1,    "decoder.decoder_block1",  480,  192);

        const int lidx[3] = {4, 3, 2};
        for (int i = 0; i < 3; ++i) {
            std::string lp = "decoder.lateral_block" + std::to_string(lidx[i]) + ".conv";
            lat_w[i] = wptr(lp + ".w"); lat_b[i] = wptr(lp + ".b");
            std::string gp = "decoder.gdt_convs_" + std::to_string(lidx[i]) + ".0";
            gdt_conv_w[i] = wptr(gp + ".w"); gdt_conv_b[i] = wptr(gp + ".b");
            std::string ap = "decoder.gdt_convs_attn_" + std::to_string(lidx[i]) + ".0";
            gdt_attn_w[i] = wptr(ap + ".w"); gdt_attn_b[i] = wptr(ap + ".b");
        }

        const int ipt_id[5]   = {5, 4, 3, 2, 1};
        const int ipt_cin[5]  = {3072, 768, 192, 48, 3};
        const int ipt_cout[5] = {384,  384, 192, 96, 48};
        for (int i = 0; i < 5; ++i) {
            std::string ip = "decoder.ipt_blk" + std::to_string(ipt_id[i]);
            ipt_blks[i].c_in       = ipt_cin[i];
            ipt_blks[i].c_out      = ipt_cout[i];
            ipt_blks[i].conv1_w    = wptr(ip + ".conv1.w");
            ipt_blks[i].conv1_b    = wptr(ip + ".conv1.b");
            ipt_blks[i].conv_out_w = wptr(ip + ".conv_out.w");
            ipt_blks[i].conv_out_b = wptr(ip + ".conv_out.b");
        }
        out_w_p1   = wptr("decoder.conv_out1.w_p1");
        out_w_ipt1 = wptr("decoder.conv_out1.w_ipt1");
        out_b      = wptr("decoder.conv_out1.b");
        if (!g_last_error.empty()) return false;

        // Allocate IO staging + static scratch buffers
        if (!alloc_host(&h_io_nchw,   (size_t)3 * 1024 * 1024 * 4)) return false;
        if (!alloc_dev (&d_io_nchw,   (size_t)3 * 1024 * 1024 * 4)) return false;
        if (!alloc_host(&h_io_u8,     (size_t)3 * 1024 * 1024)) return false;
        if (!alloc_dev (&d_io_u8,     (size_t)3 * 1024 * 1024)) return false;
        if (!alloc_host(&h_inv_max,   16)) return false;
        if (!alloc_dev (&d_inv_max,   16)) return false;
        if (!alloc_host(&h_io_logits, (size_t)1024 * 1024 * 4)) return false;
        if (!alloc_dev (&d_io_logits, (size_t)1024 * 1024 * 4)) return false;
        if (!alloc_host(&h_io_mask_u8,(size_t)1024 * 1024)) return false;
        if (!alloc_dev (&d_io_mask_u8,(size_t)1024 * 1024)) return false;

        if (!alloc_dev(&d_img_f32,  (size_t)3 * 1024 * 1024 * 4)) return false;
        if (!alloc_dev(&d_img_half, (size_t)3 * 512 * 512 * 4)) return false;
        if (!alloc_dev(&d_x1,       (size_t)256 * 256 * 384 * 2)) return false;
        if (!alloc_dev(&d_x2,       (size_t)128 * 128 * 768 * 2)) return false;
        if (!alloc_dev(&d_x3,       (size_t)64 * 64 * 1536 * 2)) return false;
        if (!alloc_dev(&d_x4,       (size_t)32 * 32 * 3072 * 2)) return false;
        if (!alloc_dev(&d_res,      (size_t)256 * 256 * 192 * 4)) return false;
        if (!alloc_dev(&d_work_a,   (size_t)64 * 1024 * 1024)) return false;
        if (!alloc_dev(&d_work_b,   (size_t)64 * 1024 * 1024)) return false;
        if (!alloc_dev(&d_aspp,     (size_t)256 * 256 * 1280 * 2)) return false;
        if (!alloc_dev(&d_g_tmp,    (size_t)128 * 128 * 192 * 2)) return false;
        if (!alloc_dev(&d_mid,      (size_t)256 * 256 * 64 * 2)) return false;
        if (!alloc_dev(&d_mid2,     (size_t)256 * 256 * 64 * 2)) return false;
        if (!alloc_dev(&d_off,      (size_t)256 * 256 * 98 * 4)) return false;
        if (!alloc_dev(&d_mod,      (size_t)256 * 256 * 49 * 4)) return false;
        if (!alloc_dev(&d_gap_mean, 64 * 4)) return false;
        if (!alloc_dev(&d_gap_vec,  256 * 2)) return false;
        if (!alloc_dev(&d_p1_1ch,   (size_t)256 * 256 * 4)) return false;
        if (!alloc_dev(&d_probs,    (size_t)1024 * 1024 * 4)) return false;
        if (!alloc_dev(&d_tg_min,   256 * 4)) return false;
        if (!alloc_dev(&d_tg_max,   256 * 4)) return false;
        if (!alloc_dev(&d_mm,       16)) return false;
        if (!fold_image_head() || !double_half_scale_weights()) return false;

        cudaEventCreate(&ev_start);
        cudaEventCreate(&ev_end);
        return true;
    }

    static double half_value(uint16_t h) {
        int e = (h >> 10) & 31, m = h & 1023;
        double v = e ? std::ldexp(1024.0 + m, e - 25) : std::ldexp((double)m, -24);
        return (h & 0x8000) ? -v : v;
    }

    // Folds the image branch at full resolution (conv 3-64, conv 64-48, 1x1 head) into one 5x5
    // convolution with one output. The first convolution's output is padded with zeros, so an
    // output pixel on a border misses the terms of the padded positions: nine cases in total.
    bool fold_image_head() {
        const auto& ib = ipt_blks[4];
        std::vector<float> w1(64 * 27), b1(64), b2(48), head(48), b_out(1);
        std::vector<uint16_t> w2(9 * 64 * 48);
        auto get = [&](auto& v, void* src) { return cudaMemcpy(v.data(), src, v.size() * sizeof(v[0]), cudaMemcpyDeviceToHost) == cudaSuccess; };
        if (!get(w1, ib.conv1_w) || !get(b1, ib.conv1_b) || !get(w2, ib.conv_out_w) || !get(b2, ib.conv_out_b) ||
            !get(head, out_w_ipt1) || !get(b_out, out_b)) {
            g_last_error = "Reading the image head's weights failed";
            return false;
        }
        std::vector<double> coef(9 * 76, 0.0);
        double b_all = b_out[0];
        for (int c = 0; c < 48; ++c) b_all += (double)b2[c] * head[c];
        for (int q = 0; q < 9; ++q) coef[q * 76 + 75] = b_all;
        for (int tap = 0; tap < 9; ++tap) {
            double term[28] = {}; // what the first convolution's output at this position adds
            for (int m = 0; m < 64; ++m) {
                double v = 0.0;
                for (int c = 0; c < 48; ++c) v += (double)half_value(w2[(tap * 64 + m) * 48 + c]) * head[c];
                for (int k = 0; k < 27; ++k) term[k] += v * w1[m * 27 + k];
                term[27] += v * b1[m];
            }
            int ty = tap / 3, tx = tap % 3;
            for (int q = 0; q < 9; ++q) {
                int row = q / 3, col = q % 3;
                if ((row == 0 && ty == 0) || (row == 2 && ty == 2) || (col == 0 && tx == 0) || (col == 2 && tx == 2)) continue;
                for (int k = 0; k < 27; ++k) coef[q * 76 + (ty + k / 9) * 15 + tx * 3 + k % 9] += term[k];
                coef[q * 76 + 75] += term[27];
            }
        }
        std::vector<float> f(coef.begin(), coef.end());
        if (!alloc_dev(&d_head_coef, f.size() * 4)) return false;
        if (tfcuda::upload(ctx, d_head_coef, f.data(), f.size() * 4) != cudaSuccess) {
            g_last_error = "Uploading the folded image head failed";
            return false;
        }
        return true;
    }

    bool enc_conv2d(
        void* X, void* W, void* bias, void* out, void* out2,
        int H, int W_img, int C_in, int C_out, int kh, int kw, int pad,
        int out_stride, int out_col_off, int epi, int n_off_ch = 0)
    {
        int M = H * W_img;
        bool use64 = (M >= 4096 && C_out >= 48);
        int bm = use64 ? 64 : 32;
        CUfunction fn = use64 ? fn_conv2d_64x64 : fn_conv2d_32x64;
        void* o2 = out2 ? out2 : out;
        // Few tiles leave most of the card idle: several blocks then share the work of one tile
        int tiles = div_up(C_out, 64) * div_up(M, bm);
        int parts = ctx.cc_major >= 8 ? std::max(1, kConvBlocks / tiles) : 1;
        void* p[] = {&X, &W, &bias, &out, &o2, &H, &W_img, &C_in, &C_out, &kh, &kw, &pad, &out_stride, &out_col_off, &epi, &n_off_ch, &d_res};
        if (!tfcuda::launch_kernel(ctx, fn, div_up(C_out, 64), div_up(M, bm), parts, 128, 1, 1, 0, p)) {
            g_last_error = ctx.last_error; return false;
        }
        if (parts > 1) {
            void* q[] = {&d_res, &bias, &out, &o2, &M, &C_out, &parts, &out_stride, &out_col_off, &epi, &n_off_ch};
            if (!tfcuda::launch_kernel(ctx, fn_conv_sum, div_up(M * C_out, 256), 1, 1, 256, 1, 1, 0, q)) {
                g_last_error = ctx.last_error; return false;
            }
        }
        return true;
    }

    bool enc_dcnv2(void* X, void* off_buf, void* mod_buf, void* W_reg, void* bias,
                   void* out, int H, int W_img, int k, int out_stride, int out_col_off)
    {
        int M = H * W_img;
        int pad = k / 2;
        void* p[] = {&X, &off_buf, &mod_buf, &W_reg, &bias, &out, &H, &W_img, &k, &pad, &out_stride, &out_col_off};
        if (!tfcuda::launch_kernel(ctx, fn_dcnv2, div_up(M, 64), 1, 1, 256, 1, 1, 0, p)) {
            g_last_error = ctx.last_error; return false;
        }
        return true;
    }

    bool enc_resize(bool is_f32, void* src, void* dst,
                    int H, int W, int OH, int OW, int C,
                    int in_stride, int in_col_off, int out_stride, int out_col_off)
    {
        unsigned int bx = (unsigned int)std::min(C, 64);
        unsigned int by = (unsigned int)std::min(OW, std::max(1, 256 / (int)bx));
        void* p[] = {&src, &dst, &H, &W, &OH, &OW, &C, &in_stride, &in_col_off, &out_stride, &out_col_off};
        if (!tfcuda::launch_kernel(ctx, is_f32 ? fn_resize_f32 : fn_resize_f16,
                                   div_up(C, (int)bx), div_up(OW, (int)by), (unsigned int)OH,
                                   bx, by, 1, 0, p)) {
            g_last_error = ctx.last_error; return false;
        }
        return true;
    }

    // [W; W], the weight of a product whose input rows are split into two FP16 parts
    bool double_weight(void*& w, size_t n) {
        void* dst = nullptr;
        if (!alloc_dev(&dst, 4 * n)) return false;
        d_doubled.push_back(dst);
        if (cudaMemcpyAsync(dst, w, 2 * n, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess ||
            cudaMemcpyAsync((char*)dst + 2 * n, w, 2 * n, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
            g_last_error = "Copying a BiRefNet weight failed";
            return false;
        }
        w = dst;
        return true;
    }

    // Weights of the first two half-scale stages
    bool double_half_scale_weights() {
        for (int i = 0; i < 2; ++i) {
            size_t c2 = (size_t)(192 << i) * (192 << i);
            for (int j = 0; j < 2; ++j) {
                auto& b = half_blocks[i][j];
                b = swin_blocks[i][j];
                if (!double_weight(b.qkv_w, 3 * c2) || !double_weight(b.proj_w, c2) ||
                    !double_weight(b.fc1_w, 4 * c2) || !double_weight(b.fc2_w, 4 * c2)) return false;
            }
            half_red_w[i] = ds_red_w[i];
            if (!double_weight(half_red_w[i], 8 * c2)) return false;
        }
        return true;
    }

    bool enc_swin(void* img_f32, int H_in, int W_in, bool is_full_scale) {
        int Wh = H_in / 4, Ww = W_in / 4;
        {
            void* p[] = {&img_f32, &pe_proj_w, &pe_proj_b, &pe_norm_w, &pe_norm_b, &d_res, &H_in, &W_in};
            if (!tfcuda::launch_kernel(ctx, fn_patch_embed, div_up(Wh * Ww, 64), 1, 1, 192, 1, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }

        const int depths[4] = {2, 2, 18, 2};
        const int heads[4]  = {6, 12, 24, 48};
        const int chans[4]  = {192, 384, 768, 1536};
        void* x_dst[4]      = {d_x1, d_x2, d_x3, d_x4};
        const int full_hw[4]= {256, 128, 64, 32};

        for (int i = 0; i < 4; ++i) {
            int C = chans[i];
            int H_heads = heads[i];
            int Hp = ((Wh + 11) / 12) * 12;
            int Wp = ((Ww + 11) / 12) * 12;
            int nW_x = Wp / 12;
            int nW = (Hp / 12) * nW_x;
            // The first two half-scale stages keep FP32 precision: their rounding errors reach every
            // pixel of the mask through 20 further blocks. Inputs of products are split in two parts.
            bool split = !is_full_scale && i <= 1;
            int parts = split ? 2 : 1;
            int M_hw = Wh * Ww, C4 = 4 * C, nW_y = nW / nW_x;
            // Bands of whole window rows, and of pixel rows for the MLP, that fit in the L2 cache
            int win_rows = std::min(nW_y, std::max(1, kBandElems / (nW_x * 144 * 3 * C)));
            int mlp_rows = M_hw;
            while (mlp_rows > 64 && mlp_rows * C4 > kBandElems) mlp_rows /= 2;
            char *xw = (char*)d_work_a, *big = (char*)d_aspp;

            for (int j = 0; j < depths[i]; ++j) {
                const auto& blk = split ? half_blocks[i][j] : swin_blocks[i][j];
                int shift = (j % 2 == 0) ? 0 : 6;

                for (int wr = 0; wr < nW_y; wr += win_rows) {
                    int w0 = wr * nW_x, n_win = std::min(win_rows, nW_y - wr) * nW_x;
                    // The band's rows without the padding, which needs no matrix products
                    int y0 = 0, rows = 0;
                    for (int y = 0; y < (wr + win_rows) * 12 && y < Hp; ++y) {
                        bool real = y < Wh - shift || y >= Hp - shift;
                        if (real) ++(y < wr * 12 ? y0 : rows);
                    }
                    int n_tok = rows * Ww;
                    if (!n_tok) continue;
                    {
                        void* nw = blk.norm1_w; void* nb = blk.norm1_b;
                        void* p[] = {&d_res, &nw, &nb, &xw, &n_tok, &Wh, &Ww, &C, &shift, &y0};
                        if (!tfcuda::launch_kernel(ctx, split ? fn_swin_ln1_split : fn_swin_ln1, div_up(n_tok, 8), 1, 1, 256, 1, 1, 0, p)) {
                            g_last_error = ctx.last_error; return false;
                        }
                    }
                    if (!tfcuda::lt_gemm(ctx, n_tok, 3 * C, parts * C, false, false,
                                         CUDA_R_16F, xw, parts * C, CUDA_R_16F, blk.qkv_w, 3 * C, CUDA_R_32F, big, 3 * C,
                                         1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, blk.qkv_b, CUDA_R_32F)) {
                        g_last_error = ctx.last_error; return false;
                    }
                    {
                        void* rpb = blk.rpb;
                        void* qkv_b = blk.qkv_b;
                        void* p[] = {&big, &rpb, &xw, &qkv_b, &n_win, &nW_x, &Wh, &Ww, &Hp, &Wp, &H_heads, &C, &shift, &w0, &y0};
                        if (!tfcuda::launch_kernel(ctx, split ? fn_win_attn_f32 : fn_win_attn, (unsigned int)(n_win * H_heads),
                                                   1, 1, split ? 144 : 288, 1, 1, 0, p)) {
                            g_last_error = ctx.last_error; return false;
                        }
                    }
                    if (!tfcuda::lt_gemm(ctx, n_tok, C, parts * C, false, false,
                                         CUDA_R_16F, xw, parts * C, CUDA_R_16F, blk.proj_w, C, CUDA_R_32F, big, C,
                                         1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, blk.proj_b, CUDA_R_32F)) {
                        g_last_error = ctx.last_error; return false;
                    }
                    {
                        void* nw = blk.norm2_w; void* nb = blk.norm2_b;
                        void* p[] = {&d_res, &big, &nw, &nb, &d_work_b, &n_tok, &Wh, &Ww, &C, &shift, &y0};
                        if (!tfcuda::launch_kernel(ctx, split ? fn_swin_unroll_ln2_split : fn_swin_unroll_ln2, div_up(n_tok, 8), 1, 1, 256, 1, 1, 0, p)) {
                            g_last_error = ctx.last_error; return false;
                        }
                    }
                }

                for (int r = 0; r < M_hw; r += mlp_rows) {
                    char* x_in = (char*)d_work_b + (size_t)r * C * parts * 2;
                    float* res = (float*)d_res + (size_t)r * C;
                    if (!tfcuda::lt_gemm(ctx, mlp_rows, C4, parts * C, false, false,
                                         CUDA_R_16F, x_in, parts * C, CUDA_R_16F, blk.fc1_w, C4, CUDA_R_32F, big, C4, 1.0f, 0.0f)) {
                        g_last_error = ctx.last_error; return false;
                    }
                    void* fb = blk.fc1_b;
                    void* p[] = {&big, &fb, &xw, &mlp_rows, &C4};
                    if (!tfcuda::launch_kernel(ctx, split ? fn_bias_gelu_split : fn_bias_gelu_f32_f16, div_up(C4 / 8, 32),
                                               div_up(mlp_rows, 16), 1, 32, 8, 1, 0, p)) {
                        g_last_error = ctx.last_error; return false;
                    }
                    if (!tfcuda::lt_gemm(ctx, mlp_rows, C, parts * C4, false, false,
                                         CUDA_R_16F, xw, parts * C4, CUDA_R_16F, blk.fc2_w, C, CUDA_R_32F, res, C,
                                         1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, blk.fc2_b, CUDA_R_32F)) {
                        g_last_error = ctx.last_error; return false;
                    }
                }
            }

            // Stage output LayerNorm -> x_dst[i] (or resize into upper half if half-scale!)
            if (is_full_scale) {
                int ostr = 2 * C, ooff = 0;
                void* nw = bb_norm_w[i]; void* nb = bb_norm_b[i]; void* dst = x_dst[i];
                void* p[] = {&d_res, &nw, &nb, &dst, &M_hw, &C, &ostr, &ooff};
                if (!tfcuda::launch_kernel(ctx, fn_ln_out, div_up(M_hw, 8), 1, 1, 256, 1, 1, 0, p)) {
                    g_last_error = ctx.last_error; return false;
                }
            } else {
                int ostr = C, ooff = 0;
                void* nw = bb_norm_w[i]; void* nb = bb_norm_b[i];
                void* p[] = {&d_res, &nw, &nb, &d_g_tmp, &M_hw, &C, &ostr, &ooff};
                if (!tfcuda::launch_kernel(ctx, fn_ln_out, div_up(M_hw, 8), 1, 1, 256, 1, 1, 0, p)) {
                    g_last_error = ctx.last_error; return false;
                }
                if (!enc_resize(false, d_g_tmp, x_dst[i], Wh, Ww, full_hw[i], full_hw[i], C, C, 0, 2 * C, C)) return false;
            }

            if (i < 3) {
                int oh = (Wh + 1) / 2, ow = (Ww + 1) / 2;
                {
                    void* nw = ds_norm_w[i]; void* nb = ds_norm_b[i];
                    void* p[] = {&d_res, &nw, &nb, &d_work_a, &Wh, &Ww, &C};
                    if (!tfcuda::launch_kernel(ctx, split ? fn_patch_merge_split : fn_patch_merge, div_up(oh * ow, 8), 1, 1, 256, 1, 1, 0, p)) {
                        g_last_error = ctx.last_error; return false;
                    }
                }
                if (!tfcuda::lt_gemm(ctx, oh * ow, 2 * C, parts * 4 * C, false, false,
                                     CUDA_R_16F, d_work_a, parts * 4 * C,
                                     CUDA_R_16F, split ? half_red_w[i] : ds_red_w[i], 2 * C,
                                     CUDA_R_32F, d_res, 2 * C, 1.0f, 0.0f)) {
                    g_last_error = ctx.last_error; return false;
                }
                Wh = oh; Ww = ow;
            }
        }
        return true;
    }

    bool enc_basic_dec_blk(const BasicDecBlkPtrs& blk, void* in_buf, void* out_buf,
                           int H, int W, int out_stride, int out_col_off)
    {
        int M = H * W;
        if (!enc_conv2d(in_buf, blk.conv_in_w, blk.conv_in_b, d_mid, nullptr,
                        H, W, blk.c_in, 64, 3, 3, 1, 64, 0, EPI_RELU_T)) return false;

        for (int bi = 0; bi < 4; ++bi) {
            const auto& br = blk.branches[bi];
            int k = br.k;
            int K = k * k;
            if (k == 1) {
                void* ow = br.off_mod_w; void* ob = br.off_mod_b;
                void* p[] = {&d_mid, &ow, &ob, &d_off, &d_mod, &M};
                if (!tfcuda::launch_kernel(ctx, fn_offmod_k1, div_up(M, 256), 1, 1, 256, 1, 1, 0, p)) {
                    g_last_error = ctx.last_error; return false;
                }
            } else {
                if (!enc_conv2d(d_mid, br.off_mod_w, br.off_mod_b, d_off, d_mod,
                                H, W, 64, 3 * K, k, k, k / 2, 0, 0, EPI_OFF_MOD, 2 * K)) return false;
            }
            if (!enc_dcnv2(d_mid, d_off, d_mod, br.reg_w, br.reg_b, d_aspp, H, W, k, 1280, bi * 256)) return false;
        }

        // GAP branch
        {
            void* p1[] = {&d_mid, &d_gap_mean, &M};
            if (!tfcuda::launch_kernel(ctx, fn_gap_mean, 64, 1, 1, 256, 1, 1, 0, p1)) { g_last_error = ctx.last_error; return false; }
            void* gw = blk.gap_w; void* gb = blk.gap_b;
            void* p2[] = {&d_gap_mean, &gw, &gb, &d_gap_vec};
            if (!tfcuda::launch_kernel(ctx, fn_gap_proj, 1, 1, 1, 256, 1, 1, 0, p2)) { g_last_error = ctx.last_error; return false; }
            int ostr = 1280, ooff = 1024;
            void* p3[] = {&d_gap_vec, &d_aspp, &M, &ostr, &ooff};
            if (!tfcuda::launch_kernel(ctx, fn_gap_bcast, 1, div_up(M, 4), 1, 64, 4, 1, 0, p3)) { g_last_error = ctx.last_error; return false; }
        }

        // dec_att.conv1: 1x1 1280 -> 64 (f16->f32 into d_res scratch, then fused FP32 bias + ReLU -> d_mid2 f16!)
        if (!tfcuda::lt_gemm(ctx, M, 64, 1280, false, false,
                             CUDA_R_16F, d_aspp, 1280,
                             CUDA_R_16F, blk.conv1_w, 64,
                             CUDA_R_32F, d_res, 64,
                             1.0f, 0.0f)) {
            g_last_error = ctx.last_error; return false;
        }
        {
            int N64 = 64;
            void* cb = blk.conv1_b;
            void* p[] = {&d_res, &cb, &d_mid2, &M, &N64};
            if (!tfcuda::launch_kernel(ctx, fn_bias_relu_f32_f16, 1, div_up(M, 16), 1, 16, 16, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }

        return enc_conv2d(d_mid2, blk.conv_out_w, blk.conv_out_b, out_buf, nullptr,
                          H, W, 64, blk.c_out, 3, 3, 1, out_stride, out_col_off, EPI_STORE_T);
    }

    bool enc_gdt_gate(int idx, void* feat, int H, int W, int C) {
        int M = H * W;
        if (!enc_conv2d(feat, gdt_conv_w[idx], gdt_conv_b[idx], d_mid, nullptr,
                        H, W, C, 16, 3, 3, 1, 16, 0, EPI_RELU_T)) return false;
        void* aw = gdt_attn_w[idx]; void* ab = gdt_attn_b[idx];
        void* p[] = {&d_mid, &aw, &ab, &feat, &M, &C};
        if (!tfcuda::launch_kernel(ctx, fn_gdt_gate, (unsigned int)M, 1, 1, 128, 1, 1, 0, p)) {
            g_last_error = ctx.last_error; return false;
        }
        return true;
    }

    bool enc_ipt_blk(int idx, void* tmp_patch_buf, void* dst_buf, int h, int w, int dst_stride, int dst_col_off) {
        const auto& ib = ipt_blks[idx];
        int H1024 = 1024, W1024 = 1024, hg = 1024 / h, wg = 1024 / w;
        unsigned int bx = (unsigned int)std::min(ib.c_in, 64);
        unsigned int by = (unsigned int)std::min(w, std::max(1, 256 / (int)bx));
        void* p[] = {&d_img_f32, &tmp_patch_buf, &H1024, &W1024, &h, &w, &hg, &wg};
        if (!tfcuda::launch_kernel(ctx, fn_to_patches, div_up(ib.c_in, (int)bx), div_up(w, (int)by), (unsigned int)h, bx, by, 1, 0, p)) {
            g_last_error = ctx.last_error; return false;
        }
        if (!enc_conv2d(tmp_patch_buf, ib.conv1_w, ib.conv1_b, d_mid, nullptr, h, w, ib.c_in, 64, 3, 3, 1, 64, 0, EPI_STORE_T)) return false;
        return enc_conv2d(d_mid, ib.conv_out_w, ib.conv_out_b, dst_buf, nullptr, h, w, 64, ib.c_out, 3, 3, 1, dst_stride, dst_col_off, EPI_STORE_T);
    }

    bool enc_up_plus_lat(void* p_buf, void* x_buf, int lat_i,
                         int h_in, int w_in, int h_out, int w_out, int C, int dst_stride)
    {
        int zero = 0, band = h_out;
        while (band > 1 && band * w_out * C > kBandElems) band /= 2;
        for (int y0 = 0; y0 < h_out; y0 += band) {
            if (!tfcuda::lt_gemm(ctx, band * w_out, C, C, false, false,
                                 CUDA_R_16F, (char*)x_buf + (size_t)y0 * w_out * C * 2, C,
                                 CUDA_R_16F, lat_w[lat_i], C,
                                 CUDA_R_32F, d_aspp, C,
                                 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, lat_b[lat_i], CUDA_R_32F)) {
                g_last_error = ctx.last_error; return false;
            }
            unsigned int bx = (unsigned int)std::min(C, 64);
            unsigned int by = (unsigned int)std::min(w_out, std::max(1, 256 / (int)bx));
            void* p[] = {&p_buf, &d_aspp, &d_work_a, &h_in, &w_in, &h_out, &w_out, &C, &dst_stride, &zero, &y0};
            if (!tfcuda::launch_kernel(ctx, fn_resize_add_f32_f16, div_up(C, (int)bx), div_up(w_out, (int)by), (unsigned int)band, bx, by, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }
        return true;
    }

    // Enqueues the ENTIRE BiRefNet-general forward pass (100% static shapes -> CUDA Graph safe!)
    bool enqueue_forward_ops(bool from_u8, bool produce_mask_u8) {
        if (from_u8) {
            int H = 1024, W = 1024;
            void* p[] = {&d_io_u8, &d_img_f32, &d_inv_max, &H, &W};
            if (!tfcuda::launch_kernel(ctx, fn_pre_u8, (1024 * 1024) / 256, 1, 1, 256, 1, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        } else {
            int hw = 1024 * 1024;
            void* p[] = {&d_io_nchw, &d_img_f32, &hw};
            if (!tfcuda::launch_kernel(ctx, fn_nchw_nhwc, hw / 256, 1, 1, 256, 1, 1, 0, p)) {
                g_last_error = ctx.last_error; return false;
            }
        }

        // Dual Swin-L pyramid (1024^2 + 512^2)
        if (!enc_swin(d_img_f32, 1024, 1024, true)) return false;
        if (!enc_resize(true, d_img_f32, d_img_half, 1024, 1024, 512, 512, 3, 3, 0, 3, 0)) return false;
        if (!enc_swin(d_img_half, 512, 512, false)) return false;

        // Multi-scale concat for squeeze_module
        if (!enc_resize(false, d_x1, d_work_b, 256, 256, 32, 32, 384,  384,  0, 5760, 0)) return false;
        if (!enc_resize(false, d_x2, d_work_b, 128, 128, 32, 32, 768,  768,  0, 5760, 384)) return false;
        if (!enc_resize(false, d_x3, d_work_b,  64,  64, 32, 32, 1536, 1536, 0, 5760, 1152)) return false;
        if (!enc_resize(false, d_x4, d_work_b,  32,  32, 32, 32, 3072, 3072, 0, 5760, 2688)) return false;

        if (!enc_basic_dec_blk(blk_squeeze, d_work_b, d_work_a, 32, 32, 3456, 0)) return false;
        if (!enc_ipt_blk(0, d_work_b, d_work_a, 32, 32, 3456, 3072)) return false;

        if (!enc_basic_dec_blk(blk_dec4, d_work_a, d_work_b, 32, 32, 1536, 0)) return false;
        if (!enc_gdt_gate(0, d_work_b, 32, 32, 1536)) return false;

        if (!enc_up_plus_lat(d_work_b, d_x3, 0, 32, 32, 64, 64, 1536, 1920)) return false;
        if (!enc_ipt_blk(1, d_work_b, d_work_a, 64, 64, 1920, 1536)) return false;

        if (!enc_basic_dec_blk(blk_dec3, d_work_a, d_work_b, 64, 64, 768, 0)) return false;
        if (!enc_gdt_gate(1, d_work_b, 64, 64, 768)) return false;

        if (!enc_up_plus_lat(d_work_b, d_x2, 1, 64, 64, 128, 128, 768, 960)) return false;
        if (!enc_ipt_blk(2, d_work_b, d_work_a, 128, 128, 960, 768)) return false;

        if (!enc_basic_dec_blk(blk_dec2, d_work_a, d_work_b, 128, 128, 384, 0)) return false;
        if (!enc_gdt_gate(2, d_work_b, 128, 128, 384)) return false;

        if (!enc_up_plus_lat(d_work_b, d_x1, 2, 128, 128, 256, 256, 384, 480)) return false;
        if (!enc_ipt_blk(3, d_work_b, d_work_a, 256, 256, 480, 384)) return false;

        if (!enc_basic_dec_blk(blk_dec1, d_work_a, d_work_b, 256, 256, 192, 0)) return false;

        // Algebraic final head (eliminates 905 MB of 1024^2 DRAM!)
        {
            int m256 = 256 * 256;
            void* p[] = {&d_work_b, &out_w_p1, &d_p1_1ch, &m256};
            if (!tfcuda::launch_kernel(ctx, fn_final_p1, m256 / 256, 1, 1, 256, 1, 1, 0, p)) { g_last_error = ctx.last_error; return false; }
        }
        {
            void* p[] = {&d_p1_1ch, &d_img_f32, &d_head_coef, &d_io_logits};
            if (!tfcuda::launch_kernel(ctx, fn_final_head, 1024 / 16, 1024 / 16, 1, 256, 1, 1, 0, p)) { g_last_error = ctx.last_error; return false; }
        }

        if (produce_mask_u8) {
            int n_pix = 1024 * 1024;
            int ntg = 256;
            void* p1[] = {&d_io_logits, &d_probs, &d_tg_min, &d_tg_max, &n_pix};
            if (!tfcuda::launch_kernel(ctx, fn_sig_p1, (unsigned int)ntg, 1, 1, 256, 1, 1, 0, p1)) { g_last_error = ctx.last_error; return false; }
            void* p2[] = {&d_tg_min, &d_tg_max, &d_mm, &ntg};
            if (!tfcuda::launch_kernel(ctx, fn_sig_p2, 1, 1, 1, 256, 1, 1, 0, p2)) { g_last_error = ctx.last_error; return false; }
            void* p3[] = {&d_probs, &d_mm, &d_io_mask_u8, &n_pix};
            if (!tfcuda::launch_kernel(ctx, fn_probs_u8, n_pix / 256, 1, 1, 256, 1, 1, 0, p3)) { g_last_error = ctx.last_error; return false; }
        }
        return true;
    }

    bool execute_graph_or_eager(uint64_t gkey, int& call_count, bool from_u8, bool produce_mask_u8) {
        cudaEventRecord(ev_start, ctx.stream);
        if (use_cuda_graph && tfcuda::graph_has(ctx, gkey)) {
            if (!tfcuda::graph_launch(ctx, gkey)) { g_last_error = ctx.last_error; return false; }
        } else if (use_cuda_graph && call_count >= 1) {
            if (!tfcuda::graph_begin_capture(ctx)) { g_last_error = ctx.last_error; return false; }
            if (!enqueue_forward_ops(from_u8, produce_mask_u8)) {
                tfcuda::graph_abort_capture(ctx);
                return false;
            }
            if (!tfcuda::graph_end_capture(ctx, gkey)) { g_last_error = ctx.last_error; return false; }
            if (!tfcuda::graph_launch(ctx, gkey)) { g_last_error = ctx.last_error; return false; }
        } else {
            if (!enqueue_forward_ops(from_u8, produce_mask_u8)) return false;
        }
        cudaEventRecord(ev_end, ctx.stream);
        call_count++;
        return true;
    }

    ~BiRefNetCudaEngine() {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_end) cudaEventDestroy(ev_end);
        auto fd = [](void*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto fh = [](void*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        fh(h_io_nchw); fd(d_io_nchw); fh(h_io_u8); fd(d_io_u8);
        fh(h_inv_max); fd(d_inv_max); fh(h_io_logits); fd(d_io_logits);
        fh(h_io_mask_u8); fd(d_io_mask_u8);
        fd(d_img_f32); fd(d_img_half);
        fd(d_x1); fd(d_x2); fd(d_x3); fd(d_x4);
        fd(d_res); fd(d_work_a); fd(d_work_b); fd(d_aspp); fd(d_g_tmp);
        fd(d_mid); fd(d_mid2); fd(d_off); fd(d_mod);
        fd(d_gap_mean); fd(d_gap_vec); fd(d_p1_1ch);
        fd(d_probs); fd(d_tg_min); fd(d_tg_max); fd(d_mm); fd(d_head_coef);
        for (void*& p : d_doubled) fd(p);
        tfcuda::free_tfw_weights(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

const char* tf_bf_last_error() { return g_last_error.c_str(); }
const char* tf_bf_device_info(void* handle) { return handle ? static_cast<BiRefNetCudaEngine*>(handle)->device_info_str.c_str() : ""; }
double tf_bf_last_gpu_ms(void* handle) { return handle ? static_cast<BiRefNetCudaEngine*>(handle)->last_gpu_ms : 0.0; }
int tf_bf_has_cuda_graph(void* handle) {
    if (!handle) return 0;
    auto* eng = static_cast<BiRefNetCudaEngine*>(handle);
    return (tfcuda::graph_has(eng->ctx, BiRefNetCudaEngine::kGraphU8Mask) ||
            tfcuda::graph_has(eng->ctx, BiRefNetCudaEngine::kGraphNchwLogit)) ? 1 : 0;
}

void tf_bf_destroy(void* handle);
void* tf_bf_create(const char* cu_path, const char* core_inc_dir, const char* tfw_path, int device_id) {
    auto* eng = new BiRefNetCudaEngine();
    if (!eng->init(cu_path, core_inc_dir, tfw_path, device_id)) {
        delete eng;
        return nullptr;
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
        tf_bf_destroy(eng);
        return nullptr;
    }
    return eng;
}

void tf_bf_destroy(void* handle) {
    delete static_cast<BiRefNetCudaEngine*>(handle);
}

int tf_bf_forward_nchw(void* handle, const float* x_nchw, float* out_logits, double* out_ms_total) {
    if (!handle || !x_nchw || !out_logits) return -1;
    TFCUDA_GUARD_CALL(static_cast<BiRefNetCudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<BiRefNetCudaEngine*>(handle);
    auto t0 = std::chrono::steady_clock::now();
    const size_t in_bytes  = (size_t)3 * 1024 * 1024 * sizeof(float);
    const size_t out_bytes = (size_t)1024 * 1024 * sizeof(float);

    memcpy(eng->h_io_nchw, x_nchw, in_bytes);
    cudaMemcpyAsync(eng->d_io_nchw, eng->h_io_nchw, in_bytes, cudaMemcpyHostToDevice, eng->ctx.stream);
    if (!eng->execute_graph_or_eager(BiRefNetCudaEngine::kGraphNchwLogit, eng->calls_nchw, false, false)) return -1;
    cudaMemcpyAsync(eng->h_io_logits, eng->d_io_logits, out_bytes, cudaMemcpyDeviceToHost, eng->ctx.stream);
    cudaError_t ce = cudaStreamSynchronize(eng->ctx.stream);
    if (ce != cudaSuccess) { g_last_error = cudaGetErrorString(ce); return -1; }

    float gms = 0.0f;
    cudaEventElapsedTime(&gms, eng->ev_start, eng->ev_end);
    eng->last_gpu_ms = (double)gms;
    memcpy(out_logits, eng->h_io_logits, out_bytes);
    if (out_ms_total) *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

int tf_bf_run_u8_to_mask_u8(void* handle, const uint8_t* rgb_1024_u8, uint8_t* out_mask_1024_u8, double* out_ms_total) {
    if (!handle || !rgb_1024_u8 || !out_mask_1024_u8) return -1;
    TFCUDA_GUARD_CALL(static_cast<BiRefNetCudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<BiRefNetCudaEngine*>(handle);
    auto t0 = std::chrono::steady_clock::now();
    const size_t n_bytes = (size_t)3 * 1024 * 1024;

    uint8_t max_px = 0;
    for (size_t i = 0; i < n_bytes; ++i) {
        if (rgb_1024_u8[i] > max_px) {
            max_px = rgb_1024_u8[i];
            if (max_px == 255) break;
        }
    }
    float inv_max = (max_px > 0) ? (1.0f / (float)max_px) : (1.0f / 1e-6f);
    *static_cast<float*>(eng->h_inv_max) = inv_max;
    memcpy(eng->h_io_u8, rgb_1024_u8, n_bytes);

    cudaMemcpyAsync(eng->d_inv_max, eng->h_inv_max, sizeof(float), cudaMemcpyHostToDevice, eng->ctx.stream);
    cudaMemcpyAsync(eng->d_io_u8, eng->h_io_u8, n_bytes, cudaMemcpyHostToDevice, eng->ctx.stream);
    if (!eng->execute_graph_or_eager(BiRefNetCudaEngine::kGraphU8Mask, eng->calls_u8, true, true)) return -1;
    cudaMemcpyAsync(eng->h_io_mask_u8, eng->d_io_mask_u8, (size_t)1024 * 1024, cudaMemcpyDeviceToHost, eng->ctx.stream);
    cudaError_t ce = cudaStreamSynchronize(eng->ctx.stream);
    if (ce != cudaSuccess) { g_last_error = cudaGetErrorString(ce); return -1; }

    float gms = 0.0f;
    cudaEventElapsedTime(&gms, eng->ev_start, eng->ev_end);
    eng->last_gpu_ms = (double)gms;
    memcpy(out_mask_1024_u8, eng->h_io_mask_u8, (size_t)1024 * 1024);
    if (out_ms_total) *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

int tf_bf_test_dcnv2(
    void* handle, int H, int W, int k,
    const float* x_f32, const float* off_f32, const float* mod_f32,
    const float* w_tap_f32, const float* bias_f32, float* out_f32)
{
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<BiRefNetCudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<BiRefNetCudaEngine*>(handle);
    int M = H * W, K = k * k;

    std::vector<__half> hx((size_t)M * 64), hw((size_t)K * 64 * 256), hy((size_t)M * 256);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(x_f32[i]);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2half(w_tap_f32[i]);

    void *dx = nullptr, *doff = nullptr, *dmod = nullptr, *dw = nullptr, *db = nullptr, *dy = nullptr;
    tfcuda::Context& ctx = eng->ctx;
    const bool ok =
        cudaMalloc(&dx, hx.size() * 2) == cudaSuccess && cudaMalloc(&doff, (size_t)M * 2 * K * 4) == cudaSuccess &&
        cudaMalloc(&dmod, (size_t)M * K * 4) == cudaSuccess && cudaMalloc(&dw, hw.size() * 2) == cudaSuccess &&
        cudaMalloc(&db, 256 * 4) == cudaSuccess && cudaMalloc(&dy, hy.size() * 2) == cudaSuccess &&
        tfcuda::upload(ctx, dx, hx.data(), hx.size() * 2) == cudaSuccess &&
        tfcuda::upload(ctx, doff, off_f32, (size_t)M * 2 * K * 4) == cudaSuccess &&
        tfcuda::upload(ctx, dmod, mod_f32, (size_t)M * K * 4) == cudaSuccess &&
        tfcuda::upload(ctx, dw, hw.data(), hw.size() * 2) == cudaSuccess &&
        tfcuda::upload(ctx, db, bias_f32, 256 * 4) == cudaSuccess &&
        eng->enc_dcnv2(dx, doff, dmod, dw, db, dy, H, W, k, 256, 0) &&
        cudaStreamSynchronize(ctx.stream) == cudaSuccess &&
        cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok)
        for (size_t i = 0; i < hy.size(); ++i) out_f32[i] = __half2float(hy[i]);

    cudaFree(dx); cudaFree(doff); cudaFree(dmod); cudaFree(dw); cudaFree(db); cudaFree(dy);
    return ok ? 0 : -1;
}

} // extern "C"
