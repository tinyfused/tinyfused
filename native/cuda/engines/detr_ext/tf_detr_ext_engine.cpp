// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA DETR Family Engine (tf_detr_ext_engine.cpp)
// Covers Package 12:
//   - RT-DETR v2 (Deformable Cross-Attention + Self-Attn + FFN + Class/Box heads)
//   - Table Transformer (Standard DETR Decoder + Class/Box heads)
//   - Grounding DINO (Self-Attn + Text Cross-Attn + Multi-Scale Deformable Cross-Attn + FFN + Heads)

#include "tf_cuda_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct DeformAttnParams {
    int B, Q, S_val, H, Dh, L, P;
    int h0, w0, h1, w1, h2, w2, h3, w3;
    int ldv, lds, aw;
};

// The projections of several matrices that read the same input, stacked into one product. Its row holds their outputs side
// by side. b16 is null when a bias does not fit in FP16; the bias is then a separate pass.
struct Stacked {
    void *w = nullptr, *b = nullptr, *b16 = nullptr;
    int n = 0;
};

struct DetrLayerOffs {
    // Self-Attention
    uint64_t sa_qkv_w = 0, sa_qkv_b = 0, sa_o_w = 0, sa_o_b = 0, ln1_w = 0, ln1_b = 0;
    // Optional Text Cross-Attention (Grounding DINO)
    uint64_t ta_q_w = 0, ta_q_b = 0, ta_k_w = 0, ta_k_b = 0, ta_v_w = 0, ta_v_b = 0;
    uint64_t ta_o_w = 0, ta_o_b = 0, ln_t_w = 0, ln_t_b = 0;
    // Standard Cross-Attention (Table Transformer) OR Multi-Scale Deformable Cross-Attention (RT-DETR / GDINO)
    uint64_t ca_q_w = 0, ca_q_b = 0, ca_k_w = 0, ca_k_b = 0, ca_v_w = 0, ca_v_b = 0;
    uint64_t off_w = 0, off_b = 0, aw_w = 0, aw_b = 0, val_w = 0, val_b = 0;
    uint64_t ca_o_w = 0, ca_o_b = 0, ln2_w = 0, ln2_b = 0;
    // FFN
    uint64_t fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0, ln3_w = 0, ln3_b = 0;
    // FP16 copies of the biases that cuBLASLt adds to an FP16 product
    void *sa_qkv_b16 = nullptr, *ta_q_b16 = nullptr, *ca_q_b16 = nullptr, *fc1_b16 = nullptr;
    Stacked samp;  // sampling offsets, then weights
};

struct DetrConfig {
    int use_deform = 1;      // 0: Standard DETR (Table Transformer), 1: Deformable (RT-DETR v2 / Grounding DINO)
    int has_text_ca = 0;     // 1: Grounding DINO text cross-attention
    int d_model = 256;
    int num_layers = 6;
    int num_heads = 8;
    int mlp_dim = 1024;
    int num_levels = 4;
    int num_points = 4;
    int num_classes = 80;
    int num_classes_pad = 80;
    int act_type = 1;        // 1=ReLU, 3=GELU
    float ln_eps = 1e-5f;
};

static thread_local std::string g_last_error;
static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

static bool parse_detr_json(
    const std::string& path, DetrConfig& c,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* cfg = root.get("config");
    const auto* t = root.get("tensors");
    if (!cfg || !t) { err = "Missing config/tensors"; return false; }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);
    c.use_deform      = cfg->get_int("use_deform", 1);
    c.has_text_ca     = cfg->get_int("has_text_ca", 0);
    c.d_model         = cfg->get_int("d_model", 256);
    c.num_layers      = cfg->get_int("num_layers", 6);
    c.num_heads       = cfg->get_int("num_heads", 8);
    c.mlp_dim         = cfg->get_int("mlp_dim", 1024);
    c.num_levels      = cfg->get_int("num_levels", 4);
    c.num_points      = cfg->get_int("num_points", 4);
    c.num_classes     = cfg->get_int("num_classes", 80);
    c.num_classes_pad = cfg->get_int("num_classes_pad", ((c.num_classes + 7) / 8) * 8);
    c.act_type        = cfg->get_int("act_type", 1);
    c.ln_eps          = cfg->get_float("ln_eps", 1e-5f);
    return true;
}

} // namespace

// A tensor on the engine's GPU: contiguous, FP16 or FP32.
struct tf_detr_ext_tensor { unsigned long long ptr; int is_f16; };
struct tf_detr_ext_tensors { tf_detr_ext_tensor queries, memory, ref_pts, text, cls, box; };

namespace {

struct DetrExtCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    DetrConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    std::vector<DetrLayerOffs> layers;
    uint64_t cls_w = 0, cls_b = 0;
    uint64_t box1_w = 0, box1_b = 0, box2_w = 0, box2_b = 0, box3_w = 0, box3_b = 0;
    void *box1_b16 = nullptr, *box2_b16 = nullptr;
    // What the decoder reads from the image memory (per layer: the sampled values, or keys and values) and from the text
    // (keys and values). Neither changes between layers, so all layers are one product.
    Stacked mem_proj, txt_proj;

    CUfunction fn_ln = nullptr, fn_bias_act_res = nullptr, fn_bias_act_res_v4 = nullptr, fn_f32_to_f16 = nullptr;
    CUfunction fn_add_b16 = nullptr, fn_deform = nullptr, fn_to_f32 = nullptr, fn_to_f16 = nullptr;
    CUfunction fn_fa2_32 = nullptr, fn_fa2_64 = nullptr, fn_fa2_128 = nullptr, fn_mha = nullptr;
    cudaEvent_t ev_sync = nullptr;
    std::unordered_map<uint64_t, bool> warmed_graphs;

    void *d_q_state = nullptr, *d_ref_pts = nullptr, *d_x16 = nullptr, *d_tmp = nullptr;
    void *d_qkv = nullptr, *d_ao = nullptr, *d_samp = nullptr, *d_cls = nullptr, *d_box = nullptr;
    void *d_mem_proj = nullptr, *d_txt_proj = nullptr;
    void *d_stage = nullptr, *d_in16 = nullptr;  // FP32 input of a host caller, and its FP16 copy
    size_t cap_q = 0, cap_m = 0, cap_t = 0, cap_stage = 0, cap_in16 = 0;
    // Pinned host staging buffers eliminate pageable PCIe bounce copies on the host-array path.
    void *h_pin_in = nullptr, *h_pin_out = nullptr;
    size_t cap_pin_in = 0, cap_pin_out = 0;

    static inline size_t align256(size_t n) { return (n + 255) & ~(size_t)255; }

    void ensure_pinned(size_t in_bytes, size_t out_bytes) {
        if (cap_pin_in < in_bytes) {
            if (h_pin_in) { cudaFreeHost(h_pin_in); h_pin_in = nullptr; cap_pin_in = 0; }
            if (cudaHostAlloc(&h_pin_in, std::max<size_t>(in_bytes, 256), cudaHostAllocDefault) == cudaSuccess) {
                cap_pin_in = in_bytes;
            } else {
                h_pin_in = nullptr;
            }
        }
        if (cap_pin_out < out_bytes) {
            if (h_pin_out) { cudaFreeHost(h_pin_out); h_pin_out = nullptr; cap_pin_out = 0; }
            if (cudaHostAlloc(&h_pin_out, std::max<size_t>(out_bytes, 256), cudaHostAllocDefault) == cudaSuccess) {
                cap_pin_out = out_bytes;
            } else {
                h_pin_out = nullptr;
            }
        }
    }

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void gemm(const void* A, const void* B, void* C, int M, int N, int K, bool out_f32, float beta = 0.0f) {
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                         out_f32 ? CUDA_R_32F : CUDA_R_16F, C, 1.0f, beta);
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    size_t samp_off_pad() const { return (size_t)((cfg.num_heads * cfg.num_levels * cfg.num_points * 2 + 7) / 8) * 8; }
    size_t samp_aw_pad() const { return (size_t)((cfg.num_heads * cfg.num_levels * cfg.num_points + 7) / 8) * 8; }

    // Frees `p` and allocates `bytes` for it. The graphs hold the old address, and queued work may still use it.
    bool regrow(void*& p, size_t& cap, size_t bytes) {
        if (p && cap >= bytes) return true;
        cudaStreamSynchronize(ctx.stream);
        tfcuda::graph_clear(ctx); warmed_graphs.clear();
        free_dev(p); cap = 0;
        if (cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) { p = nullptr; return false; }
        cap = bytes;
        return true;
    }

    bool ensure_bufs(int B, int Q, int S_mem, int S_txt) {
        const int D = cfg.d_model;
        const size_t nq = (size_t)B * Q;
        if (cap_q < nq) {
            cudaStreamSynchronize(ctx.stream);
            tfcuda::graph_clear(ctx); warmed_graphs.clear();
            cap_q = 0;
            bool ok = true;
            auto cm = [&](void*& p, size_t bytes) {
                free_dev(p);
                if (ok && cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) { p = nullptr; ok = false; }
            };
            const size_t samp = std::max<size_t>(samp_off_pad() + samp_aw_pad(), 8);
            cm(d_q_state, nq * D * 4);
            cm(d_ref_pts, nq * cfg.num_levels * 2 * 4);
            cm(d_x16,     nq * std::max(D, cfg.mlp_dim) * 2);
            cm(d_tmp,     nq * std::max({3 * D, cfg.mlp_dim, cfg.num_classes_pad, 8}) * 4);
            cm(d_qkv,     nq * (3 * D) * 2);
            cm(d_ao,      nq * D * 2);
            cm(d_samp,    nq * samp * 4);
            cm(d_cls,     nq * cfg.num_classes * 4);
            cm(d_box,     nq * 4 * 4);
            if (!ok) return false;
            cap_q = nq;
        }
        return regrow(d_mem_proj, cap_m, (size_t)B * S_mem * mem_proj.n * 2) &&
               (S_txt <= 0 || regrow(d_txt_proj, cap_t, (size_t)B * S_txt * txt_proj.n * 2));
    }

    // out[M, p.n] = in[M, D] * p, in FP16
    void project(const Stacked& p, const void* in, void* out, int M) {
        const int D = cfg.d_model;
        if (p.b16) {
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, p.n, D, CUDA_R_16F, in, CUDA_R_16F, p.w, CUDA_R_16F, out,
                                             1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, p.b16, CUDA_R_16F);
        } else {
            gemm(in, p.w, out, M, p.n, D, false);
            add_bias(out, p.b, M, p.n);
        }
    }

    void add_bias(void* x, const void* b, int M, int N) {
        void* a[] = { &x, &b, &M, &N };
        launch(fn_add_b16, (uint32_t)((N + 63) / 64), (uint32_t)std::min((M + 3) / 4, 65535), 1, 64, 4, 1, a);
    }

    // out = act(in * w + b) in FP16: cuBLASLt does all of it, or a pass over an FP32 product.
    void layer16(const void* in, uint64_t w, uint64_t b, void* b16, void* out, int M, int N, int K, int act) {
        if (b16 && act <= 1) {
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, in, CUDA_R_16F, wptr(w), CUDA_R_16F, out, 1.0f, 0.0f,
                                             act ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS, b16, CUDA_R_16F);
            return;
        }
        gemm(in, wptr(w), d_tmp, M, N, K, true);
        const void* bp = wptr(b), *z = nullptr;
        void* null32 = nullptr;
        int hb = 1, hg = 0, hr = 0;
        void* a[] = { &d_tmp, &bp, &z, &z, &null32, &out, &M, &N, &N, &hb, &hg, &hr, &act };
        const bool v4 = fn_bias_act_res_v4 && (N & 3) == 0;
        launch(v4 ? fn_bias_act_res_v4 : fn_bias_act_res, (uint32_t)(((v4 ? N >> 2 : N) + 63) / 64),
               (uint32_t)std::min((M + 3) / 4, 65535), 1, 64, 4, 1, a);
    }

    void attention(const void* Q, const void* K, const void* V, void* out, int B, int Sq, int Sk, int ldq, int ldkv) {
        int H = cfg.num_heads, D = cfg.d_model, Dh = D / H;
        float sc = 1.0f / std::sqrt((float)Dh);
        CUfunction fn = Dh <= 32 ? fn_fa2_32 : Dh <= 64 ? fn_fa2_64 : Dh <= 128 ? fn_fa2_128 : nullptr;
        void* a[] = { &Q, &K, &V, &out, &B, &Sq, &Sk, &H, &Dh, &ldq, &ldkv, &D, &sc };
        launch(fn ? fn : fn_mha, (uint32_t)(fn ? (Sq + 63) / 64 : (Sq + 3) / 4), (uint32_t)H, (uint32_t)B, 128, 1, 1, a);
    }

    void convert(CUfunction fn, const void* src, void* dst, size_t n) {
        void* a[] = { &src, &dst, &n };
        launch(fn, (uint32_t)((n + 1023) / 1024), 1, 1, 256, 1, 1, a);
    }

    // The kernels index the memory by these sizes without a check.
    bool accepts(int B, int Q, int S_mem, int S_txt, const int* lvl_hw, bool has_ref) {
        if (B <= 0 || Q <= 0 || S_mem <= 0 || S_txt < 0) { g_last_error = "detr_ext: invalid input shape"; return false; }
        if (!cfg.use_deform) return true;
        if (!has_ref || !lvl_hw) { g_last_error = "detr_ext: this decoder needs reference points and level shapes"; return false; }
        int64_t places = 0;
        for (int l = 0; l < cfg.num_levels; ++l) {
            if (lvl_hw[2 * l] <= 0 || lvl_hw[2 * l + 1] <= 0) { g_last_error = "detr_ext: empty feature level"; return false; }
            places += (int64_t)lvl_hw[2 * l] * lvl_hw[2 * l + 1];
        }
        if (places != S_mem) {
            g_last_error = "detr_ext: the level shapes have " + std::to_string(places) + " places, the memory has " + std::to_string(S_mem);
            return false;
        }
        return true;
    }

    // Host arrays in FP32. Waits for the result.
    int forward(const float* queries, const float* memory, const float* ref_pts, const float* text_feat,
                int B, int Q, int S_mem, int S_txt, const int* lvl_hw,
                float* out_cls, float* out_box, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        const bool use_txt = cfg.has_text_ca && text_feat && S_txt > 0;
        if (!accepts(B, Q, S_mem, S_txt, lvl_hw, ref_pts != nullptr)) return -1;
        const size_t D = cfg.d_model, nq = (size_t)B * Q * D, nm = (size_t)B * S_mem * D, nt = use_txt ? (size_t)B * S_txt * D : 0;
        const size_t nr = cfg.use_deform ? (size_t)B * Q * cfg.num_levels * 2 : 0;
        // The text follows the memory at an aligned address.
        const size_t at_txt = (nm + 127) & ~(size_t)127;
        const size_t stage_elems = nt ? at_txt + nt : nm;
        if (!ensure_bufs(B, Q, S_mem, use_txt ? S_txt : 0) ||
            !regrow(d_stage, cap_stage, (at_txt + nt) * 4) || !regrow(d_in16, cap_in16, (at_txt + nt) * 2)) {
            g_last_error = "detr_ext cudaMalloc OOM"; return -1;
        }
        const size_t q_bytes = nq * 4, ref_bytes = nr * 4, stage_bytes = stage_elems * 4;
        const size_t cls_bytes = (size_t)B * Q * cfg.num_classes * 4, box_bytes = (size_t)B * Q * 4 * 4;
        const size_t off_ref = align256(q_bytes);
        const size_t off_stage = align256(off_ref + ref_bytes);
        const size_t off_box = align256(cls_bytes);
        ensure_pinned(off_stage + stage_bytes, off_box + box_bytes);

        if (h_pin_in) {
            char* pin = static_cast<char*>(h_pin_in);
            std::memcpy(pin, queries, q_bytes);
            cudaMemcpyAsync(d_q_state, pin, q_bytes, cudaMemcpyHostToDevice, ctx.stream);
            if (nr) {
                std::memcpy(pin + off_ref, ref_pts, ref_bytes);
                cudaMemcpyAsync(d_ref_pts, pin + off_ref, ref_bytes, cudaMemcpyHostToDevice, ctx.stream);
            }
            float* pin_stage = reinterpret_cast<float*>(pin + off_stage);
            std::memcpy(pin_stage, memory, nm * 4);
            if (nt) std::memcpy(pin_stage + at_txt, text_feat, nt * 4);
            cudaMemcpyAsync(d_stage, pin_stage, stage_bytes, cudaMemcpyHostToDevice, ctx.stream);
        } else {
            cudaMemcpyAsync(d_q_state, queries, q_bytes, cudaMemcpyHostToDevice, ctx.stream);
            cudaMemcpyAsync(d_stage, memory, nm * 4, cudaMemcpyHostToDevice, ctx.stream);
            if (nr) cudaMemcpyAsync(d_ref_pts, ref_pts, ref_bytes, cudaMemcpyHostToDevice, ctx.stream);
            if (nt) cudaMemcpyAsync(static_cast<float*>(d_stage) + at_txt, text_feat, nt * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        convert(fn_to_f16, d_stage, d_in16, stage_elems);
        decode(d_in16, nt ? static_cast<__half*>(d_in16) + at_txt : nullptr, B, Q, S_mem, S_txt, lvl_hw);

        if (h_pin_out) {
            char* pout = static_cast<char*>(h_pin_out);
            cudaMemcpyAsync(pout, d_cls, cls_bytes, cudaMemcpyDeviceToHost, ctx.stream);
            cudaMemcpyAsync(pout + off_box, d_box, box_bytes, cudaMemcpyDeviceToHost, ctx.stream);
            if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
                lt_failed = false; g_last_error = "detr_ext forward failed"; return -1;
            }
            std::memcpy(out_cls, pout, cls_bytes);
            std::memcpy(out_box, pout + off_box, box_bytes);
        } else {
            cudaMemcpyAsync(out_cls, d_cls, cls_bytes, cudaMemcpyDeviceToHost, ctx.stream);
            cudaMemcpyAsync(out_box, d_box, box_bytes, cudaMemcpyDeviceToHost, ctx.stream);
            if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
                lt_failed = false; g_last_error = "detr_ext forward failed"; return -1;
            }
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // Tensors on this GPU, each in FP32 or FP16. Queues the work in the order of the caller's stream and does not wait.
    int forward_ptr(const tf_detr_ext_tensors& t, int B, int Q, int S_mem, int S_txt, const int* lvl_hw, uint64_t stream_handle) {
        const bool use_txt = cfg.has_text_ca && t.text.ptr && S_txt > 0;
        if (!accepts(B, Q, S_mem, S_txt, lvl_hw, t.ref_pts.ptr != 0)) return -1;
        const size_t D = cfg.d_model, nq = (size_t)B * Q, nm = (size_t)B * S_mem * D, nt = use_txt ? (size_t)B * S_txt * D : 0;
        const size_t nr = cfg.use_deform ? nq * cfg.num_levels * 2 : 0;
        const tf_detr_ext_tensor* all[] = { &t.queries, &t.memory, &t.ref_pts, &t.text, &t.cls, &t.box };
        const size_t count[] = { nq * D, nm, nr, nt, nq * cfg.num_classes, nq * 4 };
        void* at[6] = {};
        for (int i = 0; i < 6; ++i) {
            if (!count[i]) continue;
            const size_t elem = all[i]->is_f16 ? 2 : 4;
            tfcuda::DeviceSpan sp;
            if (!tfcuda::make_device_span((uintptr_t)all[i]->ptr, count[i] * elem, elem, (uintptr_t)stream_handle, ctx.device_id, sp, g_last_error)) return -1;
            at[i] = sp.ptr;
        }
        // cuBLASLt and the 16-byte loads want aligned input. An FP16 tensor that has it is read where it lies.
        const bool mem_as_is = t.memory.is_f16 && (uintptr_t)at[1] % 16 == 0, txt_as_is = !nt || (t.text.is_f16 && (uintptr_t)at[3] % 16 == 0);
        const size_t at_txt = mem_as_is ? 0 : (nm + 127) & ~(size_t)127;
        if (!ensure_bufs(B, Q, S_mem, use_txt ? S_txt : 0) ||
            ((!mem_as_is || !txt_as_is) && !regrow(d_in16, cap_in16, (at_txt + (txt_as_is ? 0 : nt)) * 2))) {
            g_last_error = "detr_ext cudaMalloc OOM"; return -1;
        }
        cudaStream_t ext = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_handle));
        if (!ev_sync && cudaEventCreateWithFlags(&ev_sync, cudaEventDisableTiming) != cudaSuccess) {
            ev_sync = nullptr; g_last_error = "detr_ext: cudaEventCreate failed"; return -1;
        }
        const auto wait = [&](cudaStream_t later, cudaStream_t earlier) {
            return cudaEventRecord(ev_sync, earlier) == cudaSuccess && cudaStreamWaitEvent(later, ev_sync, 0) == cudaSuccess;
        };
        if (!wait(ctx.stream, ext)) { g_last_error = "detr_ext: waiting for the caller's stream failed"; return -1; }

        cudaError_t copied = cudaSuccess;
        const auto to_f32 = [&](int i, void* dst) {
            if (all[i]->is_f16) convert(fn_to_f32, at[i], dst, count[i]);
            else if (cudaError_t e = cudaMemcpyAsync(dst, at[i], count[i] * 4, cudaMemcpyDeviceToDevice, ctx.stream)) copied = e;
        };
        const auto to_f16 = [&](int i, void* dst) {
            if (!all[i]->is_f16) convert(fn_to_f16, at[i], dst, count[i]);
            else if (cudaError_t e = cudaMemcpyAsync(dst, at[i], count[i] * 2, cudaMemcpyDeviceToDevice, ctx.stream)) copied = e;
        };
        to_f32(0, d_q_state);
        if (nr) to_f32(2, d_ref_pts);
        void *mem16 = at[1], *txt16 = at[3];
        if (!mem_as_is) { mem16 = d_in16; to_f16(1, mem16); }
        if (!txt_as_is) { txt16 = static_cast<__half*>(d_in16) + at_txt; to_f16(3, txt16); }
        decode(mem16, txt16, B, Q, S_mem, S_txt, lvl_hw);
        const void* results[] = { d_cls, d_box };
        for (int i = 4; i < 6; ++i) {
            if (all[i]->is_f16) convert(fn_to_f16, results[i - 4], at[i], count[i]);
            else if (cudaError_t e = cudaMemcpyAsync(at[i], results[i - 4], count[i] * 4, cudaMemcpyDeviceToDevice, ctx.stream)) copied = e;
        }
        const bool handed = wait(ext, ctx.stream);
        if (!handed || copied != cudaSuccess || ctx.call_error != cudaSuccess || lt_failed) {
            ctx.call_error = cudaSuccess; lt_failed = false;
            g_last_error = "detr_ext forward failed";
            return -1;
        }
        return 0;
    }

    // From d_q_state, d_ref_pts and the FP16 memory and text to d_cls and d_box. The memory and the text are only read
    // outside the graph, so they may lie anywhere.
    void decode(const void* mem16, const void* txt16, int B, int Q, int S_mem, int S_txt, const int* lvl_hw) {
        int D = cfg.d_model, Mq = B * Q, H = cfg.num_heads, Dh = D / H;
        uint32_t tpg = (D >= 512) ? 256 : 128;
        const bool use_txt = txt16 != nullptr;
        project(mem_proj, mem16, d_mem_proj, B * S_mem);
        if (use_txt) project(txt_proj, txt16, d_txt_proj, B * S_txt);

        auto run_compute = [&]() {
            auto run_ln = [&](uint64_t lnw, uint64_t lnb) {
                const void* lw = wptr(lnw), *lb = wptr(lnb);
                void* la[] = { &d_q_state, &lw, &lb, &d_q_state, &d_x16, &Mq, &D, &cfg.ln_eps };
                launch(fn_ln, (uint32_t)Mq, 1, 1, tpg, 1, 1, la);
            };
            auto gemm_res_ln = [&](const void* a_in, uint64_t w_off, uint64_t b_off, int K_in, uint64_t lnw, uint64_t lnb) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, Mq, D, K_in, CUDA_R_16F, a_in, CUDA_R_16F, wptr(w_off),
                                                 CUDA_R_32F, d_q_state, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(b_off), CUDA_R_32F);
                run_ln(lnw, lnb);
            };

            {
                int n = Mq * D;
                int nt = ((n & 3) == 0) ? (n >> 2) : n;
                void* a[] = { &d_q_state, &d_x16, &n };
                launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, a);
            }

            for (int l = 0; l < cfg.num_layers; ++l) {
                const auto& lo = layers[l];
                // 1. Query self-attention, straight from the [Q K V] rows + fused residual + post-LN
                layer16(d_x16, lo.sa_qkv_w, lo.sa_qkv_b, lo.sa_qkv_b16, d_qkv, Mq, 3 * D, D, 0);
                {
                    const __half* q = static_cast<const __half*>(d_qkv);
                    attention(q, q + D, q + 2 * D, d_ao, B, Q, Q, 3 * D, 3 * D);
                }
                gemm_res_ln(d_ao, lo.sa_o_w, lo.sa_o_b, D, lo.ln1_w, lo.ln1_b);

                // 2. Optional text cross-attention (Grounding DINO)
                if (use_txt) {
                    const __half* kv = static_cast<const __half*>(d_txt_proj) + (size_t)l * 2 * D;
                    layer16(d_x16, lo.ta_q_w, lo.ta_q_b, lo.ta_q_b16, d_qkv, Mq, D, D, 0);
                    attention(d_qkv, kv, kv + D, d_ao, B, Q, S_txt, D, txt_proj.n);
                    gemm_res_ln(d_ao, lo.ta_o_w, lo.ta_o_b, D, lo.ln_t_w, lo.ln_t_b);
                }

                // 3. Cross-attention to the image: multi-scale deformable, or standard (Table Transformer)
                if (cfg.use_deform) {
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, Mq, lo.samp.n, D, CUDA_R_16F, d_x16, CUDA_R_16F, lo.samp.w,
                                                     CUDA_R_32F, d_samp, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, lo.samp.b, CUDA_R_32F);
                    const __half* val = static_cast<const __half*>(d_mem_proj) + (size_t)l * D;
                    DeformAttnParams dp {
                        B, Q, S_mem, H, Dh, cfg.num_levels, cfg.num_points,
                        lvl_hw[0], lvl_hw[1],
                        (cfg.num_levels > 1) ? lvl_hw[2] : 1, (cfg.num_levels > 1) ? lvl_hw[3] : 1,
                        (cfg.num_levels > 2) ? lvl_hw[4] : 1, (cfg.num_levels > 2) ? lvl_hw[5] : 1,
                        (cfg.num_levels > 3) ? lvl_hw[6] : 1, (cfg.num_levels > 3) ? lvl_hw[7] : 1,
                        mem_proj.n, lo.samp.n, (int)samp_off_pad()
                    };
                    void* da[] = { &val, &d_ref_pts, &d_samp, &d_ao, &dp };
                    launch(fn_deform, (uint32_t)((Mq + 3) / 4), (uint32_t)H, 1, (uint32_t)Dh, 4, 1, da);
                } else {
                    const __half* kv = static_cast<const __half*>(d_mem_proj) + (size_t)l * 2 * D;
                    layer16(d_x16, lo.ca_q_w, lo.ca_q_b, lo.ca_q_b16, d_qkv, Mq, D, D, 0);
                    attention(d_qkv, kv, kv + D, d_ao, B, Q, S_mem, D, mem_proj.n);
                }
                gemm_res_ln(d_ao, lo.ca_o_w, lo.ca_o_b, D, lo.ln2_w, lo.ln2_b);

                // 4. FFN + Fused Residual + Post-LN
                // A fused product cannot write over its own input, and d_tmp holds mlp_dim values per row in FP32.
                void* mlp = lo.fc1_b16 && cfg.act_type <= 1 ? d_tmp : d_x16;
                layer16(d_x16, lo.fc1_w, lo.fc1_b, lo.fc1_b16, mlp, Mq, cfg.mlp_dim, D, cfg.act_type);
                gemm_res_ln(mlp, lo.fc2_w, lo.fc2_b, cfg.mlp_dim, lo.ln3_w, lo.ln3_b);
            }

            // 5. Class head + 3-layer box MLP
            if (cfg.num_classes == cfg.num_classes_pad) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, Mq, cfg.num_classes, D, CUDA_R_16F, d_x16, CUDA_R_16F, wptr(cls_w),
                                                 CUDA_R_32F, d_cls, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(cls_b), CUDA_R_32F);
            } else {
                gemm(d_x16, wptr(cls_w), d_tmp, Mq, cfg.num_classes_pad, D, true);
                const void* bp = wptr(cls_b), *z = nullptr;
                void* null16 = nullptr;
                int hb = 1, hg = 0, hr = 0, act = 0;
                void* ca[] = { &d_tmp, &bp, &z, &z, &d_cls, &null16, &Mq, &cfg.num_classes, &cfg.num_classes_pad, &hb, &hg, &hr, &act };
                launch(fn_bias_act_res, (uint32_t)((cfg.num_classes + 63) / 64), (uint32_t)std::min((Mq + 3) / 4, 65535), 1, 64, 4, 1, ca);
            }
            layer16(d_x16, box1_w, box1_b, box1_b16, d_ao, Mq, D, D, 1);
            layer16(d_ao, box2_w, box2_b, box2_b16, d_qkv, Mq, D, D, 1);
            gemm(d_qkv, wptr(box3_w), d_tmp, Mq, 8, D, true);
            {
                const void* bp = wptr(box3_b), *z = nullptr;
                void* null16 = nullptr;
                int hb = 1, hg = 0, hr = 0, act = 7, c4 = 4, c8 = 8;
                void* a[] = { &d_tmp, &bp, &z, &z, &d_box, &null16, &Mq, &c4, &c8, &hb, &hg, &hr, &act };
                launch(fn_bias_act_res, 1, (uint32_t)std::min((Mq + 3) / 4, 65535), 1, 64, 4, 1, a);
            }
        };

        uint64_t gkey = ((uint64_t)B << 48) ^ ((uint64_t)Q << 32) ^ ((uint64_t)S_mem << 16) ^ ((uint64_t)S_txt << 1) ^ (uint64_t)use_txt;
        if (cfg.use_deform && lvl_hw) {
            for (int li = 0; li < cfg.num_levels * 2; ++li) gkey = (gkey * 1315423911ULL) ^ (uint64_t)lvl_hw[li];
        }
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

    }

    static void free_stacked(Stacked& p) { free_dev(p.w); free_dev(p.b); free_dev(p.b16); }

    // Copies FP16 matrices [n, D] with their FP32 biases below each other. half: also keeps the biases in FP16.
    struct Part { uint64_t w, b; int n, n_bias; };
    bool stack(const std::vector<Part>& parts, Stacked& out, bool half) {
        const size_t D = cfg.d_model;
        size_t n = 0, at = 0;
        for (const auto& p : parts) n += p.n;
        if (cudaMalloc(&out.w, n * D * 2) != cudaSuccess) { out.w = nullptr; return false; }
        if (cudaMalloc(&out.b, n * 4) != cudaSuccess) { out.b = nullptr; return false; }
        if (cudaMemsetAsync(out.b, 0, n * 4, ctx.stream) != cudaSuccess) return false;
        for (const auto& p : parts) {
            if (!weights.range_ok(p.w, p.n * D * 2) || !weights.range_ok(p.b, (uint64_t)p.n_bias * 4)) return false;
            if (cudaMemcpyAsync(static_cast<char*>(out.w) + at * D * 2, wptr(p.w), p.n * D * 2, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess ||
                cudaMemcpyAsync(static_cast<char*>(out.b) + at * 4, wptr(p.b), (size_t)p.n_bias * 4, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) return false;
            at += p.n;
        }
        if (tfcuda::synchronize(ctx) != cudaSuccess) return false;
        out.n = (int)n;
        if (half) out.b16 = tfcuda::half_copy(ctx, out.b, n);
        return true;
    }

    bool prepare_weights() {
        const int D = cfg.d_model;
        const auto half = [&](uint64_t b, int n) { return tfcuda::half_copy(ctx, wptr(b), (size_t)n); };
        std::vector<Part> mem, txt;
        for (auto& lo : layers) {
            lo.sa_qkv_b16 = half(lo.sa_qkv_b, 3 * D);
            lo.fc1_b16 = half(lo.fc1_b, cfg.mlp_dim);
            if (cfg.has_text_ca) {
                lo.ta_q_b16 = half(lo.ta_q_b, D);
                txt.push_back({lo.ta_k_w, lo.ta_k_b, D, D});
                txt.push_back({lo.ta_v_w, lo.ta_v_b, D, D});
            }
            if (cfg.use_deform) {
                const int offs = cfg.num_heads * cfg.num_levels * cfg.num_points * 2;
                if (!stack({{lo.off_w, lo.off_b, (int)samp_off_pad(), offs}, {lo.aw_w, lo.aw_b, (int)samp_aw_pad(), offs / 2}}, lo.samp, false)) return false;
                mem.push_back({lo.val_w, lo.val_b, D, D});
            } else {
                lo.ca_q_b16 = half(lo.ca_q_b, D);
                mem.push_back({lo.ca_k_w, lo.ca_k_b, D, D});
                mem.push_back({lo.ca_v_w, lo.ca_v_b, D, D});
            }
        }
        box1_b16 = half(box1_b, D); box2_b16 = half(box2_b, D);
        return stack(mem, mem_proj, true) && (txt.empty() || stack(txt, txt_proj, true));
    }

    ~DetrExtCudaEngine() {
        for (void** p : { &d_q_state, &d_ref_pts, &d_x16, &d_tmp, &d_qkv, &d_ao, &d_samp, &d_cls, &d_box, &d_mem_proj,
                          &d_txt_proj, &d_stage, &d_in16, &box1_b16, &box2_b16 }) free_dev(*p);
        for (auto& lo : layers) {
            for (void** p : { &lo.sa_qkv_b16, &lo.ta_q_b16, &lo.ca_q_b16, &lo.fc1_b16 }) free_dev(*p);
            free_stacked(lo.samp);
        }
        free_stacked(mem_proj); free_stacked(txt_proj);
        if (h_pin_in) { cudaFreeHost(h_pin_in); h_pin_in = nullptr; }
        if (h_pin_out) { cudaFreeHost(h_pin_out); h_pin_out = nullptr; }
        if (ev_sync) cudaEventDestroy(ev_sync);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_detr_ext_last_error() { return g_last_error.c_str(); }
void tf_detr_ext_destroy(void* h) { if (h) delete static_cast<DetrExtCudaEngine*>(h); }

void* tf_detr_ext_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_detr_ext_cuda.cuh", "detr_ext");
    if (resolved.empty()) { g_last_error = "Cannot find tf_detr_ext_cuda.cuh"; return nullptr; }
    auto* eng = new DetrExtCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    std::string tfw_s(tfw_path);
    if (!parse_detr_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_detr_ext_cuda", src, {}, false);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_ln              = gf("cnn_layernorm_f32");
    eng->fn_bias_act_res    = gf("cnn_bias_act_res_f32");
    eng->fn_bias_act_res_v4 = gf("cnn_bias_act_res_vec4_f32");
    eng->fn_f32_to_f16      = gf("cnn_f32_to_f16");
    eng->fn_add_b16 = gf("detr_add_bias_f16");
    eng->fn_deform  = gf("detr_ms_deform_attn_f16");
    eng->fn_to_f32  = gf("detr_f16_to_f32");
    eng->fn_to_f16  = gf("detr_f32_to_f16");
    eng->fn_mha     = gf("detr_mha_f16");
    // Absent below compute capability 7.5: detr_mha_f16 takes over.
    const auto optional = [&](const char* n) { CUfunction f = nullptr; return cuModuleGetFunction(&f, eng->mod, n) == CUDA_SUCCESS ? f : nullptr; };
    eng->fn_fa2_32  = optional("detr_fa2_hd32_f16");
    eng->fn_fa2_64  = optional("detr_fa2_hd64_f16");
    eng->fn_fa2_128 = optional("detr_fa2_hd128_f16");

    const auto& c = eng->cfg;
    if (c.num_layers < 1 || c.num_heads < 1 || c.d_model % c.num_heads || c.d_model / c.num_heads > 512 ||
        (c.use_deform && (c.num_levels < 1 || c.num_levels > 4 || c.num_points < 1 || c.num_levels * c.num_points > 32 || c.d_model / c.num_heads > 256))) {
        g_last_error = "detr_ext: unsupported layers, heads, feature levels or sampling points";
        tf_detr_ext_destroy(eng);
        return nullptr;
    }
    eng->layers.resize((size_t)c.num_layers);
    for (int i = 0; i < c.num_layers; ++i) {
        std::string p = "L" + std::to_string(i) + ".";
        auto& lo = eng->layers[i];
        lo.sa_qkv_w = eng->off(p + "sa.qkv.w"); lo.sa_qkv_b = eng->off(p + "sa.qkv.b");
        lo.sa_o_w = eng->off(p + "sa.o.w"); lo.sa_o_b = eng->off(p + "sa.o.b");
        lo.ln1_w = eng->off(p + "ln1.w"); lo.ln1_b = eng->off(p + "ln1.b");
        if (c.has_text_ca) {
            lo.ta_q_w = eng->off(p + "ta.q.w"); lo.ta_q_b = eng->off(p + "ta.q.b");
            lo.ta_k_w = eng->off(p + "ta.k.w"); lo.ta_k_b = eng->off(p + "ta.k.b");
            lo.ta_v_w = eng->off(p + "ta.v.w"); lo.ta_v_b = eng->off(p + "ta.v.b");
            lo.ta_o_w = eng->off(p + "ta.o.w"); lo.ta_o_b = eng->off(p + "ta.o.b");
            lo.ln_t_w = eng->off(p + "lnt.w");  lo.ln_t_b = eng->off(p + "lnt.b");
        }
        if (c.use_deform) {
            lo.val_w = eng->off(p + "val.w"); lo.val_b = eng->off(p + "val.b");
            lo.off_w = eng->off(p + "off.w"); lo.off_b = eng->off(p + "off.b");
            lo.aw_w  = eng->off(p + "aw.w");  lo.aw_b  = eng->off(p + "aw.b");
        } else {
            lo.ca_q_w = eng->off(p + "ca.q.w"); lo.ca_q_b = eng->off(p + "ca.q.b");
            lo.ca_k_w = eng->off(p + "ca.k.w"); lo.ca_k_b = eng->off(p + "ca.k.b");
            lo.ca_v_w = eng->off(p + "ca.v.w"); lo.ca_v_b = eng->off(p + "ca.v.b");
        }
        lo.ca_o_w = eng->off(p + "ca.o.w"); lo.ca_o_b = eng->off(p + "ca.o.b");
        lo.ln2_w  = eng->off(p + "ln2.w");  lo.ln2_b  = eng->off(p + "ln2.b");
        lo.fc1_w  = eng->off(p + "fc1.w");  lo.fc1_b  = eng->off(p + "fc1.b");
        lo.fc2_w  = eng->off(p + "fc2.w");  lo.fc2_b  = eng->off(p + "fc2.b");
        lo.ln3_w  = eng->off(p + "ln3.w");  lo.ln3_b  = eng->off(p + "ln3.b");
    }
    eng->cls_w  = eng->off("cls.w");  eng->cls_b  = eng->off("cls.b");
    eng->box1_w = eng->off("box1.w"); eng->box1_b = eng->off("box1.b");
    eng->box2_w = eng->off("box2.w"); eng->box2_b = eng->off("box2.b");
    eng->box3_w = eng->off("box3.w"); eng->box3_b = eng->off("box3.b");
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_detr_ext_destroy(eng);
        return nullptr;
    }
    if (!eng->prepare_weights()) {
        g_last_error = "detr_ext: preparing the weights failed";
        tf_detr_ext_destroy(eng);
        return nullptr;
    }
    return (void*)eng;
}

int tf_detr_ext_forward_f32(void* h, const float* q, const float* mem, const float* ref_pts, const float* txt,
                            int B, int Q, int S_mem, int S_txt, const int* lvl_hw,
                            float* out_cls, float* out_box, double* ms) {
    if (!h || !q || !mem || !out_cls || !out_box) return -1;
    TFCUDA_GUARD_CALL(static_cast<DetrExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<DetrExtCudaEngine*>(h)->forward(q, mem, ref_pts, txt, B, Q, S_mem, S_txt, lvl_hw, out_cls, out_box, ms);
}

int tf_detr_ext_forward_ptr(void* h, const tf_detr_ext_tensors* t, int B, int Q, int S_mem, int S_txt,
                            const int* lvl_hw, unsigned long long stream) {
    if (!h || !t) return -1;
    TFCUDA_GUARD_CALL(static_cast<DetrExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<DetrExtCudaEngine*>(h)->forward_ptr(*t, B, Q, S_mem, S_txt, lvl_hw, stream);
}

} // extern "C"
