// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Time-Series Forecaster Engine (tf_ts_forecaster_engine.cpp)
// Supports Chronos-Bolt (T5 6L Enc + 1-Step 6L Dec) and PatchTST (Folded-BN 3L Enc).
// Zero PyTorch / ONNX / TensorRT dependencies — CUDA + NVRTC + cuBLASLt + CUDA Graphs only.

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
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr int FAMILY_CHRONOS_BOLT = 0;
constexpr int FAMILY_PATCHTST = 1;

struct TsChronosBoltDynParams {
    int B_actual;
    int L_ctx;
    int H_out;
    int _pad;
};

// Mirrors of the structures of the resident decoder kernel.
struct TsDecoderLayer {
    const void *vo_w, *q_w, *o_w, *wi_w, *wo_w, *ca_ln, *ff_ln, *next_ln;
};

struct TsDecoderArgs {
    const void *layers, *start, *first_ln, *hid_b, *hid_w, *res_w, *out_w, *kv, *mask;
    void *scratch, *counter, *out;
    int count, S;
    float eps;
};

// Mirror of the structure of the direct cross attention.
struct TsCrossArgs {
    const void *res, *delta, *ln, *q_w, *kv_w, *enc, *mask;
    void* out;
    int S;
    float eps;
};

struct TsPatchTstDynParams {
    int B_actual;
    int has_obs_mask;
    int _pad0;
    int _pad1;
};

struct TsForecasterConfig {
    bool patchtst_fp32 = false;
    size_t projection_bytes() const { return patchtst_fp32 ? sizeof(float) : sizeof(uint16_t); }
    cudaDataType_t projection_type() const { return patchtst_fp32 ? CUDA_R_32F : CUDA_R_16F; }
    int family_id = FAMILY_CHRONOS_BOLT;
    int d_model = 512;
    int d_kv = 64;
    int d_ff = 2048;
    int num_heads = 8;
    int num_layers = 6;
    int num_decoder_layers = 6;
    float ln_eps = 1e-6f;
    float norm_eps = 1e-5f;
    float minimum_scale = 1e-5f;
    int patch_size = 16;
    int patch_stride = 16;
    int context_length = 2048;
    int prediction_length = 64;
    int use_reg_token = 1;
    int num_quantiles = 9;
    int rel_attn_num_buckets = 32;
    int rel_attn_max_distance = 128;
    // PatchTST specific
    int num_input_channels = 7;
    int num_patches = 42;
    int sequence_start = 8;
    int seq_len = 43;
    int use_cls_token = 1;
    int pre_norm = 1;
    int norm_type = 0; // 0 = batchnorm (folded affine), 1 = layernorm
    int has_bias = 1;
};

struct CbEncBlockOffs {
    uint64_t sa_ln_w = 0, sa_qkv_w = 0, sa_o_w = 0;
    uint64_t ff_ln_w = 0, ff_wi_w = 0, ff_wo_w = 0;
};

struct CbDecBlockOffs {
    uint64_t sa_ln_w = 0, sa_v_w = 0, sa_o_w = 0;
    uint64_t ca_ln_w = 0, ca_q_w = 0, ca_kv_w = 0, ca_o_w = 0;
    uint64_t ff_ln_w = 0, ff_wi_w = 0, ff_wo_w = 0;
    void* d_sa_vo_w = nullptr; // Pre-folded (sa_o_w @ sa_v_w) on GPU during create()
};

struct PtBlockOffs {
    uint64_t norm1_scale = 0, norm1_shift = 0;
    uint64_t norm3_scale = 0, norm3_shift = 0;
    uint64_t qkv_w = 0, qkv_b = 0;
    uint64_t o_w = 0, o_b = 0;
    uint64_t ff0_w = 0, ff0_b = 0;
    uint64_t ff3_w = 0, ff3_b = 0;
    // FP16 bias copies populated at create() for cuBLASLt epilogue fusion
    void* d_qkv_b_f16 = nullptr;
    void* d_ff0_b_f16 = nullptr;
};

static thread_local std::string g_last_error;

static int next_pow2_b(int B) {
    if (B <= 1) return 1;
    if (B <= 2) return 2;
    if (B <= 4) return 4;
    if (B <= 8) return 8;
    if (B <= 16) return 16;
    if (B <= 32) return 32;
    if (B <= 64) return 64;
    if (B <= 128) return 128;
    if (B <= 256) return 256;
    return B;
}

static uint64_t make_graph_key(int family_id, int b_bucket, int s_param) {
    return (static_cast<uint64_t>(family_id & 0xF) << 48) |
           (static_cast<uint64_t>(b_bucket & 0xFFFF) << 24) |
           static_cast<uint64_t>(s_param & 0xFFFFFF);
}

static bool parse_tfw_json(
    const std::string& json_path,
    TsForecasterConfig& cfg,
    std::unordered_map<std::string, uint64_t>& offsets,
    std::string& err_out)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(json_path, root, err_out)) return false;
    if (!root.has("config")) {
        err_out = "Manifest missing 'config': " + json_path;
        return false;
    }
    const tfcuda::JsonVal* tbl = root.get("offsets");
    if (!tbl || tbl->type != tfcuda::JsonVal::J_OBJ) {
        tbl = root.get("tensors");
    }
    if (!tbl || tbl->type != tfcuda::JsonVal::J_OBJ) {
        err_out = "Manifest missing 'offsets'/'tensors': " + json_path;
        return false;
    }
    const auto& c = root.at("config");
    std::string fam = root.get_str("model_family", c.get_str("model_family", ""));
    auto get_opt_int2 = [&](const char* k1, const char* k2, int def, int& out) -> bool {
        const tfcuda::JsonVal* v1 = c.get(k1);
        const tfcuda::JsonVal* v2 = c.get(k2);
        if (v1 && v2) {
            int a = 0, b = 0;
            if (!v1->try_int(a) || !v2->try_int(b) || a != b) return false;
            out = a;
            return true;
        }
        if (v1) return v1->try_int(out);
        if (v2) return v2->try_int(out);
        out = def;
        return true;
    };
    if (fam == "chronos_bolt") {
        cfg.family_id = FAMILY_CHRONOS_BOLT;
        bool ok = true;
        ok = ok && c.get_opt_int("d_model", 512, cfg.d_model);
        ok = ok && c.get_opt_int("d_kv", 64, cfg.d_kv);
        ok = ok && c.get_opt_int("d_ff", 2048, cfg.d_ff);
        ok = ok && c.get_opt_int("num_heads", 8, cfg.num_heads);
        ok = ok && c.get_opt_int("num_layers", 6, cfg.num_layers);
        ok = ok && c.get_opt_int("num_decoder_layers", 6, cfg.num_decoder_layers);
        cfg.ln_eps                = c.get_float("ln_eps", 1e-6f);
        cfg.norm_eps              = c.get_float("norm_eps", 1e-5f);
        ok = ok && c.get_opt_int("patch_size", 16, cfg.patch_size);
        ok = ok && c.get_opt_int("patch_stride", cfg.patch_size, cfg.patch_stride);
        ok = ok && c.get_opt_int("context_length", 2048, cfg.context_length);
        ok = ok && c.get_opt_int("prediction_length", 64, cfg.prediction_length);
        ok = ok && c.get_opt_int("use_reg_token", 1, cfg.use_reg_token);
        ok = ok && c.get_opt_int("num_quantiles", 9, cfg.num_quantiles);
        ok = ok && get_opt_int2("rel_num_buckets", "rel_attn_num_buckets", 32, cfg.rel_attn_num_buckets);
        ok = ok && get_opt_int2("rel_max_distance", "rel_attn_max_distance", 128, cfg.rel_attn_max_distance);
        cfg.num_input_channels    = 1;
        if (!ok || cfg.d_model <= 0 || cfg.d_model > 8192 || cfg.d_kv <= 0 || cfg.d_kv > 512 ||
            cfg.d_ff <= 0 || cfg.d_ff > 65536 || cfg.num_heads <= 0 || cfg.num_heads > 128 ||
            cfg.num_layers <= 0 || cfg.num_layers > 128 ||
            cfg.num_decoder_layers <= 0 || cfg.num_decoder_layers > 128 ||
            cfg.patch_size <= 0 || cfg.patch_size > 4096 ||
            cfg.patch_stride <= 0 || cfg.patch_stride > 4096 ||
            cfg.context_length <= 0 || cfg.context_length > 65536 ||
            cfg.prediction_length <= 0 || cfg.prediction_length > 8192 ||
            cfg.num_quantiles <= 0 || cfg.num_quantiles > 256 ||
            cfg.rel_attn_num_buckets <= 0 || cfg.rel_attn_num_buckets > 1024 ||
            cfg.rel_attn_max_distance <= 0 || cfg.rel_attn_max_distance > 8192) {
            err_out = "Invalid Chronos-Bolt geometry in manifest: " + json_path;
            return false;
        }
    } else if (fam == "patchtst") {
        cfg.family_id = FAMILY_PATCHTST;
        bool ok = true;
        ok = ok && c.get_opt_int("d_model", 128, cfg.d_model);
        ok = ok && get_opt_int2("num_attention_heads", "num_heads", 16, cfg.num_heads);
        ok = ok && c.get_opt_int("d_kv", cfg.num_heads > 0 ? cfg.d_model / cfg.num_heads : 8, cfg.d_kv);
        ok = ok && c.get_opt_int("d_ff", 512, cfg.d_ff);
        ok = ok && c.get_opt_int("num_layers", 3, cfg.num_layers);
        cfg.num_decoder_layers    = 0;
        cfg.norm_eps              = c.get_float("norm_eps", 1e-5f);
        cfg.minimum_scale         = c.get_float("minimum_scale", 1e-5f);
        ok = ok && get_opt_int2("patch_length", "patch_size", 12, cfg.patch_size);
        ok = ok && c.get_opt_int("patch_stride", cfg.patch_size, cfg.patch_stride);
        ok = ok && c.get_opt_int("context_length", 512, cfg.context_length);
        ok = ok && c.get_opt_int("prediction_length", 96, cfg.prediction_length);
        ok = ok && c.get_opt_int("num_input_channels", 7, cfg.num_input_channels);
        ok = ok && c.get_opt_int("use_cls_token", 1, cfg.use_cls_token);
        ok = ok && c.get_opt_int("pre_norm", 1, cfg.pre_norm);
        ok = ok && c.get_opt_int("norm_type", 0, cfg.norm_type);
        ok = ok && c.get_opt_int("has_bias", 1, cfg.has_bias);
        if (!ok || cfg.d_model <= 0 || cfg.d_model > 8192 || cfg.d_kv <= 0 || cfg.d_kv > 512 ||
            cfg.d_ff <= 0 || cfg.d_ff > 65536 || cfg.num_heads <= 0 || cfg.num_heads > 128 ||
            cfg.num_layers <= 0 || cfg.num_layers > 128 ||
            cfg.patch_size <= 0 || cfg.patch_size > 4096 ||
            cfg.patch_stride <= 0 || cfg.patch_stride > 4096 ||
            cfg.context_length < cfg.patch_size || cfg.context_length > 65536 ||
            cfg.prediction_length <= 0 || cfg.prediction_length > 8192 ||
            cfg.num_input_channels <= 0 || cfg.num_input_channels > 4096) {
            err_out = "Invalid PatchTST geometry in manifest: " + json_path;
            return false;
        }
        int64_t def_np64 = (static_cast<int64_t>(cfg.context_length) - cfg.patch_size) / cfg.patch_stride + 1;
        if (!c.get_opt_int("num_patches", static_cast<int>(def_np64), cfg.num_patches) ||
            cfg.num_patches <= 0 || cfg.num_patches > 65536) {
            err_out = "Invalid PatchTST num_patches in manifest: " + json_path;
            return false;
        }
        int64_t new_len64         = static_cast<int64_t>(cfg.patch_size) +
                                    static_cast<int64_t>(cfg.patch_stride) * (cfg.num_patches - 1);
        int64_t expected_seq64    = static_cast<int64_t>(cfg.num_patches) + (cfg.use_cls_token ? 1 : 0);
        if (!c.get_opt_int("sequence_start", static_cast<int>(static_cast<int64_t>(cfg.context_length) - new_len64), cfg.sequence_start) ||
            !c.get_opt_int("seq_len", static_cast<int>(expected_seq64), cfg.seq_len)) {
            err_out = "Invalid or out-of-range PatchTST sequence integer in manifest: " + json_path;
            return false;
        }
        int64_t last_patch_end64  = static_cast<int64_t>(cfg.sequence_start) + new_len64;
        if (cfg.sequence_start < 0 || cfg.seq_len <= 0 || cfg.seq_len > 65536 ||
            static_cast<int64_t>(cfg.seq_len) != expected_seq64 ||
            last_patch_end64 > static_cast<int64_t>(cfg.context_length)) {
            err_out = "Invalid PatchTST sequence geometry in manifest: " + json_path;
            return false;
        }
        cfg.num_quantiles         = 0;
    } else {
        err_out = "Unsupported ts_forecaster model_family: '" + fam + "'";
        return false;
    }

    for (const auto& kv : tbl->oval) {
        if (kv.second->type == tfcuda::JsonVal::J_OBJ) {
            offsets[kv.first] = kv.second->at("offset").as_u64(0);
        } else {
            offsets[kv.first] = kv.second->as_u64(0);
        }
    }
    return true;
}

struct TsForecasterCudaEngine {
    std::atomic<uint64_t> patchtst_calls{0};
    tfcuda::Context ctx;
    CUmodule mod = nullptr;
    tfcuda::DeviceWeights weights;
    TsForecasterConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;

    // Chronos-Bolt offsets
    uint64_t cb_dec_start_emb = 0, cb_reg_token = 0;
    uint64_t cb_in_hid_w = 0, cb_in_hid_b = 0, cb_in_out_w = 0, cb_in_res_w = 0, cb_in_comb_b = 0;
    uint64_t cb_enc_rel_bias = 0, cb_enc_rel_lut = 0;
    uint64_t cb_enc_final_ln_w = 0, cb_dec_final_ln_w = 0;
    uint64_t cb_out_hid_w = 0, cb_out_hid_b = 0, cb_out_out_w = 0, cb_out_res_w = 0, cb_out_comb_b = 0;
    std::vector<CbEncBlockOffs> cb_enc_blocks;
    std::vector<CbDecBlockOffs> cb_dec_blocks;

    // PatchTST offsets
    uint64_t pt_emb_w = 0, pt_emb_b = 0, pt_cls_token = 0, pt_pos_enc = 0;
    uint64_t pt_head_w = 0, pt_head_b = 0;
    std::vector<PtBlockOffs> pt_blocks;

    // Static GPU-folded weight slab (created once at create() time)
    uint8_t* d_folded_slab = nullptr;
    size_t folded_slab_bytes = 0;
    void* d_pt_pos_table = nullptr;

    // Resident decoder: one slab with the K/V weights of all layers, the layer table, two scratch
    // buffers and the step counter. decoder_batch is the largest batch it takes, 0 for none.
    static constexpr int decoder_rows = 512;
    std::string decoder_src;
    bool decoder_tried[4] = {};
    uint8_t* d_decoder_slab = nullptr;
    void *d_dec_kv_w = nullptr, *d_dec_layers = nullptr, *d_dec_scratch = nullptr, *d_dec_counter = nullptr;
    int decoder_batch = 0;

    // CUDA kernels
    CUfunction fn_cb_prep = nullptr;
    CUfunction fn_bias_relu = nullptr;
    CUfunction fn_relu = nullptr;
    CUfunction fn_bias_gelu = nullptr;
    CUfunction fn_gelu_vec8 = nullptr;
    CUfunction fn_pt_f32_to_f16 = nullptr;
    CUfunction fn_cb_seq_asm_rms = nullptr;
    CUfunction fn_res_add_rms = nullptr;
    CUfunction fn_cb_init_dec_rms = nullptr;
    CUfunction fn_cb_enc_attn = nullptr;
    CUfunction fn_cb_dec_xattn = nullptr;
    CUfunction fn_cb_dec_xattn_direct[3] = {};  // for 1, 2 and 4 series in a block, null for other widths
    CUfunction fn_res_add2_rms = nullptr;
    CUfunction fn_gemv_fp16 = nullptr;
    CUfunction fn_cb_decoder[4] = {};  // resident decoders for 1, 2, 4 and 8 series, null until the first use
    CUfunction fn_cb_unscale = nullptr;
    CUfunction fn_pt_revin = nullptr;
    CUfunction fn_pt_embed_pos = nullptr;
    CUfunction fn_pt_mha_hd8 = nullptr;
    CUfunction fn_pt_mha_hd8_f32 = nullptr;
    CUfunction fn_pt_mha_hd8_mma = nullptr;
    CUfunction fn_pt_mha_warp = nullptr;
    CUfunction fn_res_add_bias = nullptr;
    CUfunction fn_pt_unscale = nullptr;
    CUfunction fn_pt_split_loc_scale = nullptr;
    CUfunction fn_pt_build_pos = nullptr;

    // PatchTST in one launch: its weights, and the memory of the host in which ts_pt_look reports on the values of a call
    static constexpr int whole_warps = 8;
    CUfunction fn_pt_whole = nullptr, fn_pt_look = nullptr;
    uint8_t* d_pt_whole = nullptr;
    size_t pt_whole_bytes = 0;
    unsigned pt_whole_shared = 0;
    uint32_t* h_pt_reports = nullptr;  // [SMs]
    uint32_t pt_look_number = 0;

    // Pinned host + device dynamic params
    TsChronosBoltDynParams* h_cb_dyn = nullptr;
    TsChronosBoltDynParams* d_cb_dyn = nullptr;
    TsPatchTstDynParams* h_pt_dyn = nullptr;
    TsPatchTstDynParams* d_pt_dyn = nullptr;
    int last_pt_B = -1;
    int last_pt_has_mask = -1;
    cudaEvent_t ev_in = nullptr;
    cudaEvent_t ev_out = nullptr;

    // Pinned host + device I/O buffers
    size_t cap_in_bytes = 0, cap_mask_bytes = 0, cap_out_bytes = 0;
    float* h_in = nullptr;
    float* d_in = nullptr;
    uint8_t* h_obs_mask = nullptr;
    uint8_t* d_obs_mask = nullptr;
    float* h_out = nullptr;
    float* d_out = nullptr;

    // Device workspace (shared layout sized per family)
    int cap_B = 0;
    int cap_S = 0;
    size_t cap_rows = 0, cap_kv_rows = 0;  // most of B * S in one call, not the product of the maxima
    size_t workspace_bytes = 0;
    // Chronos-Bolt workspace
    void* d_patches = nullptr;     // fp16 [B * N_patch, 2 * P]
    void* d_patch_emb = nullptr;   // fp32 [B * N_patch, D]
    void* d_attn_mask = nullptr;   // u8   [B * S_enc]
    void* d_loc_scale = nullptr;   // float2 [B] or [B * C]
    void* d_res = nullptr;         // fp32 [B * S, D] or [B * C * S, D]
    void* d_xnorm = nullptr;       // fp16 [B * S, D] or [B * C * S, D]
    void* d_qkv = nullptr;         // fp16 [B * S, 3 * D] or [B * C * S, 3 * D]
    void* d_attn = nullptr;        // fp16 [B * S, D] or [B * C * S, D]
    void* d_delta = nullptr;       // fp16 [B * S, D] or [B * C * S, D]
    void* d_mlp = nullptr;         // fp16 [B * S, d_ff] or [B * C * S, d_ff]
    void* d_enc_out = nullptr;     // fp16 [B * S_enc, D]
    void* d_dec_res = nullptr;     // fp32 [B, D]
    void* d_dec_xnorm = nullptr;   // fp16 [B, D]
    void* d_dec_kv = nullptr;      // fp16 [min(B, decoder_batch) * S, layers * 2 * D]
    void* d_dec_q = nullptr;       // fp16 [B, D]
    void* d_dec_attn = nullptr;    // fp16 [B, D]
    void* d_dec_delta = nullptr;   // fp16 [B, D]
    void* d_dec_mlp = nullptr;     // fp16 [B, d_ff]
    void* d_qraw = nullptr;        // fp32 [B, Q * pred_len] or [B * C, pred_len]
    // PatchTST specific workspace
    void* d_pt_scaled = nullptr;   // fp32 [B * C, L]
    void* d_pt_cls_res = nullptr;  // fp32 [B * C, D]
    void* d_pt_cls_h = nullptr;    // fp16 [B * C, D]

    std::unordered_set<uint64_t> warmed_keys;
    mutable std::string missing_key;
    mutable std::string span_error;

    uint64_t off(const std::string& k, size_t nbytes = 0) const {
        uint64_t o = tfcuda::tfw_require(offsets, k, missing_key);
        if (!missing_key.empty()) return 0;
        if (!weights.range_ok(o, nbytes)) {
            if (span_error.empty()) {
                span_error = "Tensor '" + k + "' span [" + std::to_string(o) + ", +" +
                             std::to_string(nbytes) + ") exceeds .tfw size (" +
                             std::to_string(weights.size_bytes) + " B)";
            }
            return 0;
        }
        return o;
    }

    void* wptr(uint64_t byte_off) const {
        return weights.ptr_at(byte_off);
    }

    static int decoder_index(int batch) { return batch == 1 ? 0 : batch == 2 ? 1 : batch == 4 ? 2 : 3; }

    // The results stay right without the resident decoder, so only this line tells why a forecast is slower.
    static void report_no_decoder(int batch, const std::string& reason) {
        std::fprintf(stderr, "[ts_forecaster] the resident Chronos-Bolt decoder for a batch of %d is not used: %s\n",
                     batch, reason.substr(0, reason.find('\n')).c_str());
    }

    // Compiles the resident decoder of one batch size on its first use. Not for use inside a graph capture.
    void prepare_decoder(int batch) {
        const int index = decoder_index(batch);
        if (decoder_tried[index]) return;
        decoder_tried[index] = true;
        const std::string number = std::to_string(batch);
        CUmodule decoder = tfcuda::compile_or_load_module(
            ctx, "ts_forecaster_decoder", "#define TSF_DEC_B " + number + "\n" + decoder_src, {}, false);
        CUfunction kernel = decoder ? tfcuda::get_kernel(ctx, decoder, ("ts_cb_decoder_" + number).c_str()) : nullptr;
        // Every block must be resident at the same time, or the first wait would never end.
        int resident = 0;
        if (!kernel) {
            report_no_decoder(batch, ctx.last_error);
            ctx.last_error.clear();
        } else if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, 256, 0) != CUDA_SUCCESS ||
                   resident < 1) {
            report_no_decoder(batch, "its blocks do not fit on the GPU");
        } else {
            fn_cb_decoder[index] = kernel;
        }
    }

    void clear_graphs() {
        tfcuda::graph_clear(ctx);
        warmed_keys.clear();
    }

    void free_io() {
        if (h_cb_dyn)   { cudaFreeHost(h_cb_dyn);   h_cb_dyn = nullptr; }
        if (d_cb_dyn)   { cudaFree(d_cb_dyn);       d_cb_dyn = nullptr; }
        if (h_pt_dyn)   { cudaFreeHost(h_pt_dyn);   h_pt_dyn = nullptr; }
        if (d_pt_dyn)   { cudaFree(d_pt_dyn);       d_pt_dyn = nullptr; }
        if (h_in)       { cudaFreeHost(h_in);       h_in = nullptr; }
        if (d_in)       { cudaFree(d_in);           d_in = nullptr; }
        if (h_obs_mask) { cudaFreeHost(h_obs_mask); h_obs_mask = nullptr; }
        if (d_obs_mask) { cudaFree(d_obs_mask);     d_obs_mask = nullptr; }
        if (h_out)      { cudaFreeHost(h_out);      h_out = nullptr; }
        if (d_out)      { cudaFree(d_out);          d_out = nullptr; }
        cap_in_bytes = cap_mask_bytes = cap_out_bytes = 0;
    }

    void free_workspace() {
        auto cf = [](void*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_patches); cf(d_patch_emb); cf(d_attn_mask); cf(d_loc_scale);
        cf(d_res); cf(d_xnorm); cf(d_qkv); cf(d_attn); cf(d_delta); cf(d_mlp);
        cf(d_enc_out); cf(d_dec_res); cf(d_dec_xnorm); cf(d_dec_kv); cf(d_dec_q);
        cf(d_dec_attn); cf(d_dec_delta); cf(d_dec_mlp); cf(d_qraw);
        cf(d_pt_scaled); cf(d_pt_cls_res); cf(d_pt_cls_h);
        cap_B = cap_S = 0;
        cap_rows = cap_kv_rows = 0;
        workspace_bytes = 0;
    }

    ~TsForecasterCudaEngine() {
        clear_graphs();
        free_workspace();
        if (d_decoder_slab) cudaFree(d_decoder_slab);
        if (d_pt_whole) cudaFree(d_pt_whole);
        if (h_pt_reports) cudaFreeHost(h_pt_reports);
        if (d_folded_slab) {
            cudaFree(d_folded_slab);
            d_folded_slab = nullptr;
            folded_slab_bytes = 0;
        }
        free_io();
        if (ev_in) { cudaEventDestroy(ev_in); ev_in = nullptr; }
        if (ev_out) { cudaEventDestroy(ev_out); ev_out = nullptr; }
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    template <typename T>
    bool ensure_io_pair(T*& hbuf, T*& dbuf, size_t& cap, size_t need_bytes) {
        size_t need = std::max<size_t>(need_bytes, 4096);
        if (need <= cap) return true;
        clear_graphs();
        if (hbuf) { cudaFreeHost(hbuf); hbuf = nullptr; }
        if (dbuf) { cudaFree(dbuf); dbuf = nullptr; }
        size_t alloc_sz = std::max(need, cap * 2);
        cap = 0;
        if (cudaMallocHost(&hbuf, alloc_sz) != cudaSuccess) hbuf = nullptr;
        if (hbuf && cudaMalloc(&dbuf, alloc_sz) != cudaSuccess) dbuf = nullptr;
        if (!hbuf || !dbuf) {
            if (hbuf) { cudaFreeHost(hbuf); hbuf = nullptr; }
            cudaGetLastError();
            g_last_error = "Failed to allocate I/O buffer (" + std::to_string(alloc_sz) + " B)";
            return false;
        }
        cap = alloc_sz;
        return true;
    }

    bool ensure_cb_workspace(int B_bucket, int S_enc) {
        const size_t rows = static_cast<size_t>(B_bucket) * S_enc;
        const size_t kv_rows = static_cast<size_t>(std::min(B_bucket, decoder_batch)) * S_enc;
        if (B_bucket <= cap_B && S_enc <= cap_S && rows <= cap_rows && kv_rows <= cap_kv_rows) return true;
        // Before the release, which forgets them. Otherwise two shapes that each need more of one would rebuild every call.
        const int nB = std::max(B_bucket, cap_B), nS = std::max(S_enc, cap_S);
        const size_t nM = std::max(rows, cap_rows), nKv = std::max(kv_rows, cap_kv_rows);
        clear_graphs();
        free_workspace();

        int D = cfg.d_model;
        int P = cfg.patch_size;
        int out_dim = cfg.num_quantiles * cfg.prediction_length;

        size_t tot = 0;
        auto alloc_zero = [&](void*& ptr, size_t bytes) -> bool {
            size_t b = std::max<size_t>(bytes, 4096);
            if (cudaMalloc(&ptr, b) != cudaSuccess) return false;
            // On the engine's own stream: a fill on the default stream could land after the first kernels.
            if (cudaMemsetAsync(ptr, 0, b, ctx.stream) != cudaSuccess) return false;
            tot += b;
            return true;
        };

        bool ok =
            alloc_zero(d_patches,   nM * static_cast<size_t>(2 * P) * 2) &&
            alloc_zero(d_patch_emb, nM * static_cast<size_t>(D) * 4) &&
            alloc_zero(d_attn_mask, nM) &&
            alloc_zero(d_loc_scale, static_cast<size_t>(nB) * 8) &&
            alloc_zero(d_res,       nM * static_cast<size_t>(D) * 4) &&
            alloc_zero(d_xnorm,     nM * static_cast<size_t>(D) * 2) &&
            alloc_zero(d_qkv,       nM * static_cast<size_t>(3 * D) * 2) &&
            alloc_zero(d_attn,      nM * static_cast<size_t>(D) * 2) &&
            alloc_zero(d_delta,     nM * static_cast<size_t>(D) * 2) &&
            alloc_zero(d_mlp,       nM * static_cast<size_t>(cfg.d_ff) * 2) &&
            alloc_zero(d_enc_out,   nM * static_cast<size_t>(D) * 2) &&
            alloc_zero(d_dec_res,   static_cast<size_t>(nB) * static_cast<size_t>(D) * 4) &&
            alloc_zero(d_dec_xnorm, static_cast<size_t>(nB) * static_cast<size_t>(D) * 2) &&
            alloc_zero(d_dec_kv,    nKv * static_cast<size_t>(cfg.num_decoder_layers * 2 * D) * 2) &&
            alloc_zero(d_dec_q,     static_cast<size_t>(nB) * static_cast<size_t>(D) * 2) &&
            alloc_zero(d_dec_attn,  static_cast<size_t>(nB) * static_cast<size_t>(D) * 2) &&
            alloc_zero(d_dec_delta, static_cast<size_t>(nB) * static_cast<size_t>(D) * 2) &&
            alloc_zero(d_dec_mlp,   static_cast<size_t>(nB) * static_cast<size_t>(cfg.d_ff) * 2) &&
            alloc_zero(d_qraw,      static_cast<size_t>(nB) * static_cast<size_t>(out_dim) * 4);
        if (!ok) {
            cudaGetLastError();
            free_workspace();
            // With nothing kept from earlier shapes, this one may still fit.
            if (nB != B_bucket || nS != S_enc || nM != rows || nKv != kv_rows) return ensure_cb_workspace(B_bucket, S_enc);
            g_last_error = "cudaMalloc Chronos-Bolt workspace failed";
            return false;
        }
        cap_B = nB;
        cap_S = nS;
        cap_rows = nM;
        cap_kv_rows = nKv;
        workspace_bytes = tot;
        return true;
    }

    bool ensure_pt_workspace(int B_bucket) {
        if (B_bucket <= cap_B && cfg.seq_len <= cap_S) return true;
        const int nB = std::max(B_bucket, cap_B);  // before the release, which forgets it
        clear_graphs();
        free_workspace();

        int C = cfg.num_input_channels;
        int L = cfg.context_length;
        int S = cfg.seq_len;
        int D = cfg.d_model;
        const auto projection = cfg.projection_bytes();
        size_t nBC = static_cast<size_t>(nB) * static_cast<size_t>(C);
        size_t nM = nBC * static_cast<size_t>(S);

        size_t tot = 0;
        auto alloc_zero = [&](void*& ptr, size_t bytes) -> bool {
            size_t b = std::max<size_t>(bytes, 4096);
            if (cudaMalloc(&ptr, b) != cudaSuccess) return false;
            // On the engine's own stream: a fill on the default stream could land after the first kernels.
            if (cudaMemsetAsync(ptr, 0, b, ctx.stream) != cudaSuccess) return false;
            tot += b;
            return true;
        };

        bool ok =
            alloc_zero(d_pt_scaled,  nBC * static_cast<size_t>(L) * 4) &&
            alloc_zero(d_loc_scale,  nBC * 8) &&
            alloc_zero(d_res,        nM * static_cast<size_t>(D) * 4) &&
            alloc_zero(d_xnorm,      nM * static_cast<size_t>(D) * projection) &&
            alloc_zero(d_qkv,        nM * static_cast<size_t>(3 * D) * projection) &&
            alloc_zero(d_attn,       nM * static_cast<size_t>(D) * projection) &&
            alloc_zero(d_delta,      nM * static_cast<size_t>(D) * projection) &&
            alloc_zero(d_mlp,        nM * static_cast<size_t>(cfg.d_ff) * projection) &&
            alloc_zero(d_pt_cls_res, nBC * static_cast<size_t>(D) * 4) &&
            alloc_zero(d_pt_cls_h,   nBC * static_cast<size_t>(D) * projection) &&
            alloc_zero(d_qraw,       nBC * static_cast<size_t>(cfg.prediction_length) * 4);
        if (!ok) {
            cudaGetLastError();
            free_workspace();
            g_last_error = "cudaMalloc PatchTST workspace failed";
            return false;
        }
        cap_B = nB;
        cap_S = S;
        workspace_bytes = tot;
        return true;
    }

    bool launch(
        CUfunction fn,
        unsigned gx, unsigned gy, unsigned gz,
        unsigned bx, unsigned by, unsigned bz,
        void** args)
    {
        if (!tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args)) {
            g_last_error = ctx.last_error;
            return false;
        }
        return true;
    }

    bool gemm_nt(
        const void* dA, int M, int K, cudaDataType_t dtA,
        const void* dB, int N, cudaDataType_t dtB,
        void* dC, cudaDataType_t dtC,
        float alpha = 1.0f, float beta = 0.0f,
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT,
        const void* bias = nullptr,
        cudaDataType_t bias_dt = CUDA_R_32F)
    {
        if (!tfcuda::lt_gemm_nt(ctx, M, N, K, dtA, dA, dtB, dB, dtC, dC, alpha, beta, epilogue, bias, bias_dt)) {
            g_last_error = ctx.last_error;
            return false;
        }
        return true;
    }

    bool launch_gemv_fp16(
        const void* dX, const void* dW, const void* dBias, void* dY,
        int N, int K, int apply_relu, int out_f32, int accumulate)
    {
        void* pX = const_cast<void*>(dX);
        void* pW = const_cast<void*>(dW);
        void* pB = const_cast<void*>(dBias);
        void* pY = dY;
        void* args[] = { &pX, &pW, &pB, &pY, &N, &K, &apply_relu, &out_f32, &accumulate };
        unsigned gx = static_cast<unsigned>((N + 3) / 4);
        return launch(fn_gemv_fp16, gx, 1, 1, 128, 1, 1, args);
    }

    // Residual add, RMSNorm, query, keys, values and attention as separate kernels, for widths without a direct one.
    bool record_cross_attention(const CbDecBlockOffs& db, int B, int S_enc) {
        int D = cfg.d_model, H_heads = cfg.num_heads, kv_stride = 2 * D;
        float ln_eps = cfg.ln_eps;
        {
            void* p_caln = wptr(db.ca_ln_w);
            void* args[] = { &d_dec_res, &d_dec_delta, &p_caln, &d_dec_xnorm, &B, &D, &ln_eps };
            if (!launch(fn_res_add_rms, static_cast<unsigned>(B), 1, 1, D >= 512 ? 128u : 64u, 1, 1, args)) return false;
        }
        if (B == 1) {
            if (!launch_gemv_fp16(d_dec_xnorm, wptr(db.ca_q_w), nullptr, d_dec_q, D, D, 0, 0, 0)) return false;
        } else if (!gemm_nt(d_dec_xnorm, B, D, CUDA_R_16F, wptr(db.ca_q_w), D, CUDA_R_16F, d_dec_q, CUDA_R_16F)) {
            return false;
        }
        // Reuse d_qkv buffer for KV_enc [B * S_enc, 2 * D]
        if (!gemm_nt(d_enc_out, B * S_enc, D, CUDA_R_16F, wptr(db.ca_kv_w), 2 * D, CUDA_R_16F,
                     d_qkv, CUDA_R_16F)) return false;
        void* args[] = { &d_dec_q, &d_qkv, &d_attn_mask, &d_dec_attn, &B, &S_enc, &H_heads, &kv_stride };
        return launch(fn_cb_dec_xattn, static_cast<unsigned>(H_heads), static_cast<unsigned>(B), 1, 128, 1, 1, args);
    }

    // ---------------------------------------------------------------------
    // Chronos-Bolt Forward Graph Recording
    // ---------------------------------------------------------------------
    bool record_chronos_bolt_ops(
        int B_bucket, int N_patch, bool fuse_enc_relu, bool fuse_dec_relu)
    {
        int P = cfg.patch_size;
        int P_stride = cfg.patch_stride;
        int D = cfg.d_model;
        int H_heads = cfg.num_heads;
        int Q = cfg.num_quantiles;
        int pred_len = cfg.prediction_length;
        int use_reg = cfg.use_reg_token;
        int S_enc = N_patch + use_reg;
        int M_p = B_bucket * N_patch;
        int M_enc = B_bucket * S_enc;
        int in_dim = 2 * P;
        int out_dim = Q * pred_len;
        int rms_tpg = (D >= 512) ? 128 : 64;
        float norm_eps = cfg.norm_eps;
        float ln_eps = cfg.ln_eps;
        int num_buckets = cfg.rel_attn_num_buckets;
        int max_dist = cfg.rel_attn_max_distance;
        int d_ff = cfg.d_ff;

        // 1. InstanceNorm + Left-Pad Patchify
        {
            void* args[] = {
                &d_in, &d_patches, &d_attn_mask, &d_loc_scale, &d_cb_dyn,
                &B_bucket, &N_patch, &P, &P_stride, &S_enc, &use_reg, &norm_eps
            };
            if (!launch(fn_cb_prep, static_cast<unsigned>(B_bucket), 1, 1, 256, 1, 1, args)) {
                return false;
            }
        }

        // 2. Input Patch Embedding ResidualBlock (2*P -> d_ff -> D)
        if (!gemm_nt(d_patches, M_p, in_dim, CUDA_R_16F,
                     wptr(cb_in_hid_w), d_ff, CUDA_R_16F,
                     d_mlp, CUDA_R_16F)) return false;
        {
            void* p_b = wptr(cb_in_hid_b);
            void* args[] = { &d_mlp, &p_b, &M_p, &d_ff };
            unsigned gx = static_cast<unsigned>(((d_ff / 4) + 63) / 64);
            unsigned gy = static_cast<unsigned>((M_p + 3) / 4);
            if (!launch(fn_bias_relu, gx, gy, 1, 64, 4, 1, args)) return false;
        }
        if (!gemm_nt(d_patches, M_p, in_dim, CUDA_R_16F,
                     wptr(cb_in_res_w), D, CUDA_R_16F,
                     d_patch_emb, CUDA_R_32F, 1.0f, 0.0f)) return false;
        if (!gemm_nt(d_mlp, M_p, d_ff, CUDA_R_16F,
                     wptr(cb_in_out_w), D, CUDA_R_16F,
                     d_patch_emb, CUDA_R_32F, 1.0f, 1.0f)) return false;

        // 3. Assemble [patch_emb + in_comb_b, reg_token] + Encoder Layer-0 Pre-RMSNorm
        {
            void* p_comb = wptr(cb_in_comb_b);
            void* p_reg = wptr(cb_reg_token);
            void* p_ln0 = wptr(cb_enc_blocks[0].sa_ln_w);
            void* args[] = {
                &d_patch_emb, &p_comb, &p_reg, &p_ln0, &d_res, &d_xnorm,
                &B_bucket, &N_patch, &S_enc, &D, &use_reg, &ln_eps
            };
            if (!launch(fn_cb_seq_asm_rms, static_cast<unsigned>(M_enc), 1, 1,
                        static_cast<unsigned>(rms_tpg), 1, 1, args)) return false;
        }

        // 4. T5 Encoder Stack
        void* p_rel_bias = wptr(cb_enc_rel_bias);
        void* p_rel_lut  = wptr(cb_enc_rel_lut);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const CbEncBlockOffs& eb = cb_enc_blocks[static_cast<size_t>(l)];

            // 4.1 Self-Attention with exact T5 relative-position bias (scale = 1.0)
            if (!gemm_nt(d_xnorm, M_enc, D, CUDA_R_16F,
                         wptr(eb.sa_qkv_w), 3 * D, CUDA_R_16F,
                         d_qkv, CUDA_R_16F)) return false;
            {
                void* args[] = {
                    &d_qkv, &d_attn_mask, &p_rel_bias, &p_rel_lut, &d_attn,
                    &B_bucket, &S_enc, &H_heads, &num_buckets, &max_dist
                };
                unsigned gx = static_cast<unsigned>((S_enc + 31) / 32);
                if (!launch(fn_cb_enc_attn, gx, static_cast<unsigned>(H_heads),
                            static_cast<unsigned>(B_bucket), 64, 1, 1, args)) return false;
            }
            if (!gemm_nt(d_attn, M_enc, D, CUDA_R_16F,
                         wptr(eb.sa_o_w), D, CUDA_R_16F,
                         d_delta, CUDA_R_16F)) return false;
            {
                void* p_fln = wptr(eb.ff_ln_w);
                void* args[] = { &d_res, &d_delta, &p_fln, &d_xnorm, &M_enc, &D, &ln_eps };
                if (!launch(fn_res_add_rms, static_cast<unsigned>(M_enc), 1, 1,
                            static_cast<unsigned>(rms_tpg), 1, 1, args)) return false;
            }

            // 4.2 DenseReluDense FFN
            if (fuse_enc_relu) {
                if (!gemm_nt(d_xnorm, M_enc, D, CUDA_R_16F,
                             wptr(eb.ff_wi_w), d_ff, CUDA_R_16F,
                             d_mlp, CUDA_R_16F, 1.0f, 0.0f, CUBLASLT_EPILOGUE_RELU)) return false;
            } else {
                if (!gemm_nt(d_xnorm, M_enc, D, CUDA_R_16F,
                             wptr(eb.ff_wi_w), d_ff, CUDA_R_16F,
                             d_mlp, CUDA_R_16F)) return false;
                void* args[] = { &d_mlp, &M_enc, &d_ff };
                unsigned gx = static_cast<unsigned>(((d_ff / 4) + 63) / 64);
                unsigned gy = static_cast<unsigned>((M_enc + 3) / 4);
                if (!launch(fn_relu, gx, gy, 1, 64, 4, 1, args)) return false;
            }
            if (!gemm_nt(d_mlp, M_enc, d_ff, CUDA_R_16F,
                         wptr(eb.ff_wo_w), D, CUDA_R_16F,
                         d_delta, CUDA_R_16F)) return false;

            // Residual add + next layer SA norm (or encoder final norm on last layer)
            void* p_next_ln = (l + 1 < cfg.num_layers)
                                  ? wptr(cb_enc_blocks[static_cast<size_t>(l + 1)].sa_ln_w)
                                  : wptr(cb_enc_final_ln_w);
            void* p_dst_h = (l + 1 < cfg.num_layers) ? d_xnorm : d_enc_out;
            {
                void* args[] = { &d_res, &d_delta, &p_next_ln, &p_dst_h, &M_enc, &D, &ln_eps };
                if (!launch(fn_res_add_rms, static_cast<unsigned>(M_enc), 1, 1,
                            static_cast<unsigned>(rms_tpg), 1, 1, args)) return false;
            }
        }

        // 5. T5 1-Step Non-Autoregressive Decoder (T_dec = 1)
        const bool resident =
            B_bucket <= decoder_batch && S_enc <= decoder_rows && fn_cb_decoder[decoder_index(B_bucket)];
        if (resident) {
            const int kv_dim = cfg.num_decoder_layers * 2 * D;
            if (!gemm_nt(d_enc_out, M_enc, D, CUDA_R_16F, d_dec_kv_w, kv_dim, CUDA_R_16F,
                         d_dec_kv, CUDA_R_16F)) return false;
            TsDecoderArgs dec{d_dec_layers, wptr(cb_dec_start_emb), wptr(cb_dec_blocks[0].sa_ln_w),
                              wptr(cb_out_hid_b), wptr(cb_out_hid_w), wptr(cb_out_res_w), wptr(cb_out_out_w),
                              d_dec_kv, d_attn_mask, d_dec_scratch, d_dec_counter, d_qraw,
                              cfg.num_decoder_layers, S_enc, ln_eps};
            void* args[] = { &dec };
            const CUresult status = cuLaunchCooperativeKernel(
                fn_cb_decoder[decoder_index(B_bucket)], static_cast<unsigned>(ctx.sm_count), 1, 1, 256, 1, 1, 0,
                ctx.stream, args);
            if (status != CUDA_SUCCESS) {
                const char* message = nullptr;
                cuGetErrorString(status, &message);
                g_last_error = std::string("Launch of the resident decoder failed: ") + (message ? message : "unknown");
                return false;
            }
        } else {
            void* p_start = wptr(cb_dec_start_emb);
            void* p_ln0 = wptr(cb_dec_blocks[0].sa_ln_w);
            void* args[] = { &p_start, &p_ln0, &d_dec_res, &d_dec_xnorm, &B_bucket, &D, &ln_eps };
            if (!launch(fn_cb_init_dec_rms, static_cast<unsigned>(B_bucket), 1, 1,
                        static_cast<unsigned>(rms_tpg), 1, 1, args)) return false;
        }

        // About one block on each of the 80 or so SMs of a large card, and the fewest reads of the weights.
        const int together = B_bucket % 4 == 0 && B_bucket >= 32 ? 4 : B_bucket % 2 == 0 && B_bucket >= 16 ? 2 : 1;
        const CUfunction direct = fn_cb_dec_xattn_direct[together / 2];

        bool use_gemv = (B_bucket == 1);
        for (int l = 0; l < (resident ? 0 : cfg.num_decoder_layers); ++l) {
            const CbDecBlockOffs& db = cb_dec_blocks[static_cast<size_t>(l)];

            // 5.1 T_dec=1 Self-Attention collapses identically to GPU-folded (O @ V)
            if (use_gemv) {
                if (!launch_gemv_fp16(d_dec_xnorm, db.d_sa_vo_w, nullptr, d_dec_delta,
                                      D, D, 0, 0, 0)) return false;
            } else {
                if (!gemm_nt(d_dec_xnorm, B_bucket, D, CUDA_R_16F,
                             db.d_sa_vo_w, D, CUDA_R_16F,
                             d_dec_delta, CUDA_R_16F)) return false;
            }
            // 5.2 Cross-Attention (one query over the S_enc encoder rows)
            if (direct) {
                TsCrossArgs cross{d_dec_res, d_dec_delta, wptr(db.ca_ln_w), wptr(db.ca_q_w), wptr(db.ca_kv_w),
                                  d_enc_out, d_attn_mask, d_dec_attn, S_enc, ln_eps};
                void* args[] = { &cross };
                if (!launch(direct, static_cast<unsigned>(H_heads),
                            static_cast<unsigned>(B_bucket / together), 1, 256, 1, 1, args)) return false;
            } else if (!record_cross_attention(db, B_bucket, S_enc)) {
                return false;
            }
            void* d_ca_delta = direct ? d_dec_q : d_dec_delta;
            if (use_gemv) {
                if (!launch_gemv_fp16(d_dec_attn, wptr(db.ca_o_w), nullptr, d_ca_delta,
                                      D, D, 0, 0, 0)) return false;
            } else {
                if (!gemm_nt(d_dec_attn, B_bucket, D, CUDA_R_16F,
                             wptr(db.ca_o_w), D, CUDA_R_16F,
                             d_ca_delta, CUDA_R_16F)) return false;
            }
            {
                void* p_fln = wptr(db.ff_ln_w);
                void* one[] = { &d_dec_res, &d_dec_delta, &p_fln, &d_dec_xnorm, &B_bucket, &D, &ln_eps };
                // The direct kernel leaves the sum with the self attention to this one.
                void* two[] = { &d_dec_res, &d_dec_delta, &d_ca_delta, &p_fln, &d_dec_xnorm, &B_bucket, &D, &ln_eps };
                if (!launch(direct ? fn_res_add2_rms : fn_res_add_rms,
                            static_cast<unsigned>(B_bucket), 1, 1, static_cast<unsigned>(rms_tpg), 1, 1,
                            direct ? two : one)) return false;
            }

            // 5.3 Decoder DenseReluDense FFN
            if (use_gemv) {
                if (!launch_gemv_fp16(d_dec_xnorm, wptr(db.ff_wi_w), nullptr, d_dec_mlp,
                                      d_ff, D, 1, 0, 0)) return false;
                if (!launch_gemv_fp16(d_dec_mlp, wptr(db.ff_wo_w), nullptr, d_dec_delta,
                                      D, d_ff, 0, 0, 0)) return false;
            } else {
                if (fuse_dec_relu) {
                    if (!gemm_nt(d_dec_xnorm, B_bucket, D, CUDA_R_16F,
                                 wptr(db.ff_wi_w), d_ff, CUDA_R_16F,
                                 d_dec_mlp, CUDA_R_16F, 1.0f, 0.0f, CUBLASLT_EPILOGUE_RELU)) return false;
                } else {
                    if (!gemm_nt(d_dec_xnorm, B_bucket, D, CUDA_R_16F,
                                 wptr(db.ff_wi_w), d_ff, CUDA_R_16F,
                                 d_dec_mlp, CUDA_R_16F)) return false;
                    void* args[] = { &d_dec_mlp, &B_bucket, &d_ff };
                    unsigned gx = static_cast<unsigned>(((d_ff / 4) + 63) / 64);
                    unsigned gy = static_cast<unsigned>((B_bucket + 3) / 4);
                    if (!launch(fn_relu, gx, gy, 1, 64, 4, 1, args)) return false;
                }
                if (!gemm_nt(d_dec_mlp, B_bucket, d_ff, CUDA_R_16F,
                             wptr(db.ff_wo_w), D, CUDA_R_16F,
                             d_dec_delta, CUDA_R_16F)) return false;
            }

            void* p_next_ln = (l + 1 < cfg.num_decoder_layers)
                                  ? wptr(cb_dec_blocks[static_cast<size_t>(l + 1)].sa_ln_w)
                                  : wptr(cb_dec_final_ln_w);
            {
                void* args[] = { &d_dec_res, &d_dec_delta, &p_next_ln, &d_dec_xnorm, &B_bucket, &D, &ln_eps };
                if (!launch(fn_res_add_rms, static_cast<unsigned>(B_bucket), 1, 1,
                            static_cast<unsigned>(rms_tpg), 1, 1, args)) return false;
            }
        }

        // 6. Output Patch Embedding ResidualBlock (D -> d_ff -> Q * pred_len)
        if (resident) {
            // The resident kernel has written d_qraw.
        } else if (use_gemv) {
            if (!launch_gemv_fp16(d_dec_xnorm, wptr(cb_out_hid_w), wptr(cb_out_hid_b), d_dec_mlp,
                                  d_ff, D, 1, 0, 0)) return false;
            if (!launch_gemv_fp16(d_dec_xnorm, wptr(cb_out_res_w), nullptr, d_qraw,
                                  out_dim, D, 0, 1, 0)) return false;
            if (!launch_gemv_fp16(d_dec_mlp, wptr(cb_out_out_w), nullptr, d_qraw,
                                  out_dim, d_ff, 0, 1, 1)) return false;
        } else {
            if (!gemm_nt(d_dec_xnorm, B_bucket, D, CUDA_R_16F,
                         wptr(cb_out_hid_w), d_ff, CUDA_R_16F,
                         d_dec_mlp, CUDA_R_16F)) return false;
            {
                void* p_b = wptr(cb_out_hid_b);
                void* args[] = { &d_dec_mlp, &p_b, &B_bucket, &d_ff };
                unsigned gx = static_cast<unsigned>(((d_ff / 4) + 63) / 64);
                unsigned gy = static_cast<unsigned>((B_bucket + 3) / 4);
                if (!launch(fn_bias_relu, gx, gy, 1, 64, 4, 1, args)) return false;
            }
            if (!gemm_nt(d_dec_xnorm, B_bucket, D, CUDA_R_16F,
                         wptr(cb_out_res_w), out_dim, CUDA_R_16F,
                         d_qraw, CUDA_R_32F, 1.0f, 0.0f)) return false;
            if (!gemm_nt(d_dec_mlp, B_bucket, d_ff, CUDA_R_16F,
                         wptr(cb_out_out_w), out_dim, CUDA_R_16F,
                         d_qraw, CUDA_R_32F, 1.0f, 1.0f)) return false;
        }

        // 7. Output Bias + Linear Inverse InstanceNorm -> [B_actual, Q, H_out]
        {
            void* p_ob = wptr(cb_out_comb_b);
            void* args[] = { &d_qraw, &p_ob, &d_loc_scale, &d_out, &d_cb_dyn, &Q, &pred_len };
            unsigned gx = static_cast<unsigned>((pred_len + 31) / 32);
            unsigned gy = static_cast<unsigned>((Q + 7) / 8);
            if (!launch(fn_cb_unscale, gx, gy, static_cast<unsigned>(B_bucket), 32, 8, 1, args)) {
                return false;
            }
        }
        return true;
    }

    // ---------------------------------------------------------------------
    // PatchTST Forward Graph Recording (Folded BatchNorm1d + Last-Layer CLS Slice)
    // ---------------------------------------------------------------------
    bool record_patchtst_ops(int B_bucket) {
        const auto storage = cfg.projection_type();
        int C = cfg.num_input_channels;
        int L = cfg.context_length;
        int P_len = cfg.patch_size;
        int P_stride = cfg.patch_stride;
        int seq_start = cfg.sequence_start;
        int S = cfg.seq_len;
        int D = cfg.d_model;
        int d_ff = cfg.d_ff;
        int H_heads = cfg.num_heads;
        int Dh = cfg.d_kv;
        int pred_len = cfg.prediction_length;
        int use_cls = cfg.use_cls_token;
        float min_scale = cfg.minimum_scale;

        int BC = B_bucket * C;
        int M = BC * S;

        // 1. RevIN (PatchTSTStdScaler) + [B, L, C] -> [B*C, L]
        {
            void* args[] = {
                &d_in, &d_obs_mask, &d_pt_scaled, &d_loc_scale, &d_pt_dyn,
                &B_bucket, &L, &C, &min_scale
            };
            if (!launch(fn_pt_revin, static_cast<unsigned>(BC), 1, 1, 256, 1, 1, args)) return false;
        }

        // 2. Fused Patchify + Linear(P_len -> D) + CLS token + PosEnc + Layer-0 Pre-BN1 affine
        {
            void* p_ew = wptr(pt_emb_w);
            void* p_pos = d_pt_pos_table;
            void* p_bn_sc = wptr(pt_blocks[0].norm1_scale);
            void* p_bn_sh = wptr(pt_blocks[0].norm1_shift);
            void* args[] = {
                &d_pt_scaled, &p_ew, &p_pos, &p_bn_sc, &p_bn_sh, &d_res, &d_xnorm,
                &BC, &L, &P_len, &P_stride, &seq_start, &S, &D, &use_cls
            };
            unsigned bx = static_cast<unsigned>(std::min(128, std::max(32, D)));
            if (!launch(fn_pt_embed_pos, static_cast<unsigned>(S), static_cast<unsigned>(BC), 1,
                        bx, 1, 1, args)) return false;
        }

        const bool fuse_qkv_b = !cfg.patchtst_fp32 &&
            tfcuda::lt_gemm_nt_supports_epilogue(ctx, M, 3 * D, D, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLASLT_EPILOGUE_BIAS);

        // 3. Pre-BN Transformer Encoder Layers (BN applied in FP32 inside embed/res kernels before FP16 round!)
        for (int l = 0; l < cfg.num_layers; ++l) {
            const PtBlockOffs& pb = pt_blocks[static_cast<size_t>(l)];
            bool last_cls_opt = (l == cfg.num_layers - 1) && (use_cls != 0);
            int S_q = last_cls_opt ? 1 : S;
            int M_out = last_cls_opt ? BC : M;
            int res_step = last_cls_opt ? S : 1;

            // 3.1 QKV GEMM (with fused FP16 bias epilogue in FP32 accumulator when supported)
            const bool qkv_fused = fuse_qkv_b && (pb.d_qkv_b_f16 != nullptr);
            if (!gemm_nt(d_xnorm, M, D, storage,
                         wptr(pb.qkv_w), 3 * D, storage,
                         d_qkv, storage, 1.0f, 0.0f,
                         qkv_fused ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT,
                         qkv_fused ? pb.d_qkv_b_f16 : nullptr, CUDA_R_16F)) return false;

            // 3.2 Multi-Head Attention (Tensor Core m16n8k8 Dh=8 on sm_75+, SMEM-tiled f32/f16 otherwise)
            void* p_qkv_b = qkv_fused ? nullptr : wptr(pb.qkv_b);
            if (Dh == 8 && !cfg.patchtst_fp32 && fn_pt_mha_hd8_mma) {
                void* args[] = { &d_qkv, &p_qkv_b, &d_attn, &BC, &S_q, &S, &H_heads };
                unsigned gx = static_cast<unsigned>((S_q + 63) / 64);
                if (!launch(fn_pt_mha_hd8_mma, gx, static_cast<unsigned>(H_heads),
                            static_cast<unsigned>(BC), 128, 1, 1, args)) return false;
            } else if (Dh == 8 && !cfg.patchtst_fp32) {
                void* args[] = { &d_qkv, &p_qkv_b, &d_attn, &BC, &S_q, &S, &H_heads };
                unsigned gx = static_cast<unsigned>((S_q + 63) / 64);
                if (!launch(fn_pt_mha_hd8, gx, static_cast<unsigned>(H_heads),
                            static_cast<unsigned>(BC), 64, 1, 1, args)) return false;
            } else if (Dh == 8 && cfg.patchtst_fp32 && fn_pt_mha_hd8_f32) {
                void* args[] = { &d_qkv, &p_qkv_b, &d_attn, &BC, &S_q, &S, &H_heads };
                unsigned gx = static_cast<unsigned>((S_q + 63) / 64);
                if (!launch(fn_pt_mha_hd8_f32, gx, static_cast<unsigned>(H_heads),
                            static_cast<unsigned>(BC), 64, 1, 1, args)) return false;
            } else {
                void* args[] = { &d_qkv, &p_qkv_b, &d_attn, &BC, &S_q, &S, &H_heads, &Dh };
                unsigned gx = static_cast<unsigned>((S_q + 3) / 4);
                if (!launch(fn_pt_mha_warp, gx, static_cast<unsigned>(H_heads),
                            static_cast<unsigned>(BC), 128, 1, 1, args)) return false;
            }

            // 3.3 Out projection + residual add + Pre-BN3 affine (+ CLS slice on last layer)
            if (!gemm_nt(d_attn, M_out, D, storage,
                         wptr(pb.o_w), D, storage,
                         d_delta, storage)) return false;
            void* res_dst = last_cls_opt ? d_pt_cls_res : d_res;
            void* xh_dst  = last_cls_opt ? d_pt_cls_h   : d_xnorm;
            {
                void* p_ob = wptr(pb.o_b);
                void* p_bn3_sc = wptr(pb.norm3_scale);
                void* p_bn3_sh = wptr(pb.norm3_shift);
                void* args[] = { &d_res, &d_delta, &p_ob, &p_bn3_sc, &p_bn3_sh, &res_dst, &xh_dst, &M_out, &D, &res_step };
                unsigned gx = static_cast<unsigned>(((D / 4) + 63) / 64);
                unsigned gy = static_cast<unsigned>((M_out + 3) / 4);
                if (!launch(fn_res_add_bias, gx, gy, 1, 64, 4, 1, args)) return false;
            }

            // 3.4 FFN (with fused FP16 bias epilogue + uint4 exact erf-GELU when supported)
            const bool ff0_fused = !cfg.patchtst_fp32 && (pb.d_ff0_b_f16 != nullptr) &&
                fn_gelu_vec8 && ((d_ff & 7) == 0) &&
                tfcuda::lt_gemm_nt_supports_epilogue(ctx, M_out, d_ff, D, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLASLT_EPILOGUE_BIAS);
            if (!gemm_nt(xh_dst, M_out, D, storage,
                         wptr(pb.ff0_w), d_ff, storage,
                         d_mlp, storage, 1.0f, 0.0f,
                         ff0_fused ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT,
                         ff0_fused ? pb.d_ff0_b_f16 : nullptr, CUDA_R_16F)) return false;
            if (ff0_fused) {
                size_t total8 = (static_cast<size_t>(M_out) * static_cast<size_t>(d_ff)) >> 3;
                unsigned gx = static_cast<unsigned>(std::min<size_t>((total8 + 255) / 256, 65535));
                void* args[] = { &d_mlp, &total8 };
                if (!launch(fn_gelu_vec8, gx, 1, 1, 256, 1, 1, args)) return false;
            } else {
                void* p_fb = wptr(pb.ff0_b);
                void* args[] = { &d_mlp, &p_fb, &M_out, &d_ff };
                unsigned gx = static_cast<unsigned>(((d_ff / 4) + 63) / 64);
                unsigned gy = static_cast<unsigned>((M_out + 3) / 4);
                if (!launch(fn_bias_gelu, gx, gy, 1, 64, 4, 1, args)) return false;
            }
            if (!gemm_nt(d_mlp, M_out, d_ff, storage,
                         wptr(pb.ff3_w), D, storage,
                         d_delta, storage)) return false;
            {
                void* p_f3b = wptr(pb.ff3_b);
                const bool has_next = (l + 1 < cfg.num_layers);
                void* p_next_sc = has_next ? wptr(pt_blocks[static_cast<size_t>(l + 1)].norm1_scale) : nullptr;
                void* p_next_sh = has_next ? wptr(pt_blocks[static_cast<size_t>(l + 1)].norm1_shift) : nullptr;
                int step1 = 1;
                void* args[] = { &res_dst, &d_delta, &p_f3b, &p_next_sc, &p_next_sh, &res_dst, &xh_dst, &M_out, &D, &step1 };
                unsigned gx = static_cast<unsigned>(((D / 4) + 63) / 64);
                unsigned gy = static_cast<unsigned>((M_out + 3) / 4);
                if (!launch(fn_res_add_bias, gx, gy, 1, 64, 4, 1, args)) return false;
            }
        }

        // 4. Prediction Head: CLS [BC, D] @ head_w [pred_len, D]^T -> [BC, pred_len] fp32
        if (!gemm_nt(d_pt_cls_h, BC, D, storage,
                     wptr(pt_head_w), pred_len, storage,
                     d_qraw, CUDA_R_32F, 1.0f, 0.0f)) return false;

        // 5. Head Bias + Inverse RevIN + Transpose [BC, pred_len] -> [B, pred_len, C]
        {
            void* p_hb = wptr(pt_head_b);
            void* args[] = { &d_qraw, &p_hb, &d_loc_scale, &d_out, &d_pt_dyn, &C, &pred_len };
            unsigned gx = static_cast<unsigned>((pred_len + 31) / 32);
            if (!launch(fn_pt_unscale, gx, static_cast<unsigned>(C),
                        static_cast<unsigned>(B_bucket), 32, 1, 1, args)) return false;
        }
        return true;
    }

    // ---------------------------------------------------------------------
    // Chronos-Bolt Host Entry
    // ---------------------------------------------------------------------
    // CUDA launches at most 65,535 blocks along y and z. Series do not depend on each other, so a larger batch runs in
    // parts. The kernels have `blocks` blocks for a series there, or one block for four of its `rows` rows.
    static int max_series(int blocks, int rows) {
        const int limit = static_cast<int>(tfcuda::kMaxGridYZ);
        return tfcuda::largest_part(std::max(1, std::min(limit / blocks, 4 * limit / rows)), next_pow2_b);
    }

    template <class Run>
    static int in_parts(int B, int part, double* out_ms_total, Run&& run) {
        double total = 0.0;
        for (int first = 0; first < B; first += part) {
            double ms = 0.0;
            const int status = run(first, std::min(part, B - first), &ms);
            if (status != 0) return status;
            total += ms;
        }
        if (out_ms_total) *out_ms_total = total;
        return 0;
    }

    int run_chronos_bolt(
        const float* ctx_ptr,
        int B, int L_ctx_raw, int H_out,
        int use_graph_flag,
        float* out_quantiles,
        double* out_ms_total)
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (cfg.family_id != FAMILY_CHRONOS_BOLT) {
            g_last_error = "Engine loaded a PatchTST checkpoint, not Chronos-Bolt";
            return -1;
        }
        if (B <= 0 || L_ctx_raw <= 0 || H_out <= 0 || H_out > cfg.prediction_length) {
            g_last_error = "Invalid Chronos-Bolt input dimensions";
            return -1;
        }
        int P = cfg.patch_size;
        int P_stride = cfg.patch_stride;
        int Q = cfg.num_quantiles;
        int L_ctx = std::min(L_ctx_raw, cfg.context_length);
        int ctx_tail_off = L_ctx_raw - L_ctx;
        int rem = L_ctx % P;
        int padded_len = L_ctx + ((rem != 0) ? (P - rem) : 0);
        int N_patch = (padded_len - P) / P_stride + 1;
        int S_enc = N_patch + cfg.use_reg_token;

        const int part = max_series(1, S_enc);
        if (B > part) {
            return in_parts(B, part, out_ms_total, [&](int first, int n, double* ms) {
                const size_t at = static_cast<size_t>(first);
                return run_chronos_bolt(ctx_ptr + at * L_ctx_raw, n, L_ctx_raw, H_out, use_graph_flag,
                                        out_quantiles + at * Q * H_out, ms);
            });
        }

        bool use_graph = (use_graph_flag >= 0) && (B <= 256);
        // Eager runs use the bucket too: the tuner then picks one GEMM kernel for both and their results are equal.
        int B_bucket = next_pow2_b(B);

        size_t in_bytes = static_cast<size_t>(B) * static_cast<size_t>(L_ctx) * sizeof(float);
        size_t out_bytes = static_cast<size_t>(B) * static_cast<size_t>(Q) * static_cast<size_t>(H_out) * sizeof(float);

        if (!ensure_io_pair(h_in, d_in, cap_in_bytes, in_bytes)) return -1;
        if (!ensure_io_pair(h_out, d_out, cap_out_bytes, out_bytes)) return -1;
        if (!ensure_cb_workspace(B_bucket, S_enc)) return -1;
        if (B_bucket <= decoder_batch && S_enc <= decoder_rows) prepare_decoder(B_bucket);

        if (ctx_tail_off == 0) {
            std::memcpy(h_in, ctx_ptr, in_bytes);
        } else {
            for (int b = 0; b < B; ++b) {
                std::memcpy(h_in + static_cast<size_t>(b) * static_cast<size_t>(L_ctx),
                            ctx_ptr + static_cast<size_t>(b) * static_cast<size_t>(L_ctx_raw) + ctx_tail_off,
                            static_cast<size_t>(L_ctx) * sizeof(float));
            }
        }
        cudaMemcpyAsync(d_in, h_in, in_bytes, cudaMemcpyHostToDevice, ctx.stream);

        h_cb_dyn->B_actual = B;
        h_cb_dyn->L_ctx = L_ctx;
        h_cb_dyn->H_out = H_out;
        h_cb_dyn->_pad = 0;
        cudaMemcpyAsync(d_cb_dyn, h_cb_dyn, sizeof(TsChronosBoltDynParams), cudaMemcpyHostToDevice, ctx.stream);

        int M_enc = B_bucket * S_enc;
        bool fuse_enc_relu = tfcuda::lt_gemm_nt_supports_epilogue(
            ctx, M_enc, cfg.d_ff, cfg.d_model, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLASLT_EPILOGUE_RELU);
        bool fuse_dec_relu = (B_bucket > 1) && tfcuda::lt_gemm_nt_supports_epilogue(
            ctx, B_bucket, cfg.d_ff, cfg.d_model, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLASLT_EPILOGUE_RELU);

        uint64_t gkey = make_graph_key(FAMILY_CHRONOS_BOLT, B_bucket, N_patch);
        if (use_graph) {
            if (tfcuda::graph_has(ctx, gkey)) {
                if (!tfcuda::graph_launch(ctx, gkey)) {
                    g_last_error = ctx.last_error;
                    return -2;
                }
            } else if (warmed_keys.count(gkey) > 0) {
                tfcuda::GraphCaptureGuard cap(ctx);
                if (!cap.begin()) {
                    g_last_error = ctx.last_error;
                    return -2;
                }
                bool ok = record_chronos_bolt_ops(B_bucket, N_patch, fuse_enc_relu, fuse_dec_relu);
                if (!ok || !cap.end(gkey)) {
                    if (ok) g_last_error = ctx.last_error;
                    return -2;
                }
                tfcuda::graph_evict_if_over(ctx, 32);
                if (!tfcuda::graph_launch(ctx, gkey)) {
                    g_last_error = ctx.last_error;
                    return -2;
                }
            } else {
                if (!record_chronos_bolt_ops(B_bucket, N_patch, fuse_enc_relu, fuse_dec_relu)) {
                    return -2;
                }
                tfcuda::flush_autotune_cache(ctx);
                warmed_keys.insert(gkey);
            }
        } else {
            if (!record_chronos_bolt_ops(B_bucket, N_patch, fuse_enc_relu, fuse_dec_relu)) {
                return -2;
            }
            tfcuda::flush_autotune_cache(ctx);
        }

        cudaError_t cerr = cudaMemcpyAsync(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost, ctx.stream);
        if (cerr != cudaSuccess) {
            g_last_error = std::string("cudaMemcpyAsync(D2H) failed: ") + cudaGetErrorString(cerr);
            return -2;
        }
        cerr = cudaStreamSynchronize(ctx.stream);
        if (cerr != cudaSuccess) {
            g_last_error = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(cerr);
            return -2;
        }
        std::memcpy(out_quantiles, h_out, out_bytes);
        if (out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_outer).count();
        }
        return 0;
    }

    // ---------------------------------------------------------------------
    // PatchTST Host Entry
    // ---------------------------------------------------------------------
    int run_patchtst(
        const float* past_ptr,
        const uint8_t* obs_mask_ptr,
        int B, int L_ctx, int C,
        int use_graph_flag,
        float* out_pred,
        double* out_ms_total)
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (cfg.family_id != FAMILY_PATCHTST) {
            g_last_error = "Engine loaded a Chronos-Bolt checkpoint, not PatchTST";
            return -1;
        }
        if (B <= 0 || L_ctx != cfg.context_length || C != cfg.num_input_channels) {
            g_last_error = "Invalid PatchTST input dimensions (expected L=" +
                           std::to_string(cfg.context_length) + ", C=" +
                           std::to_string(cfg.num_input_channels) + ")";
            return -1;
        }

        const int part = max_series(C, C * cfg.seq_len);
        if (B > part) {
            return in_parts(B, part, out_ms_total, [&](int first, int n, double* ms) {
                const size_t at = static_cast<size_t>(first) * C;
                return run_patchtst(past_ptr + at * L_ctx, obs_mask_ptr ? obs_mask_ptr + at * L_ctx : nullptr,
                                    n, L_ctx, C, use_graph_flag, out_pred + at * cfg.prediction_length, ms);
            });
        }

        bool use_graph = (use_graph_flag >= 0) && (B <= 256);
        int B_bucket = next_pow2_b(B);  // for eager runs too, as in Chronos-Bolt

        size_t elem_in = static_cast<size_t>(B) * static_cast<size_t>(L_ctx) * static_cast<size_t>(C);
        size_t in_bytes = elem_in * sizeof(float);
        size_t mask_bytes = obs_mask_ptr ? elem_in : 4096;
        size_t out_bytes = static_cast<size_t>(B) * static_cast<size_t>(cfg.prediction_length) *
                           static_cast<size_t>(C) * sizeof(float);

        if (!ensure_io_pair(h_in, d_in, cap_in_bytes, in_bytes)) return -1;
        if (!ensure_io_pair(h_obs_mask, d_obs_mask, cap_mask_bytes, mask_bytes)) return -1;
        if (!ensure_io_pair(h_out, d_out, cap_out_bytes, out_bytes)) return -1;
        if (!ensure_pt_workspace(B_bucket)) return -1;

        std::memcpy(h_in, past_ptr, in_bytes);
        cudaMemcpyAsync(d_in, h_in, in_bytes, cudaMemcpyHostToDevice, ctx.stream);
        if (obs_mask_ptr) {
            std::memcpy(h_obs_mask, obs_mask_ptr, elem_in);
            cudaMemcpyAsync(d_obs_mask, h_obs_mask, elem_in, cudaMemcpyHostToDevice, ctx.stream);
        }

        int has_mask_i = obs_mask_ptr ? 1 : 0;
        if (B != last_pt_B || has_mask_i != last_pt_has_mask) {
            h_pt_dyn->B_actual = B;
            h_pt_dyn->has_obs_mask = has_mask_i;
            h_pt_dyn->_pad0 = 0;
            h_pt_dyn->_pad1 = 0;
            cudaMemcpyAsync(d_pt_dyn, h_pt_dyn, sizeof(TsPatchTstDynParams), cudaMemcpyHostToDevice, ctx.stream);
            last_pt_B = B;
            last_pt_has_mask = has_mask_i;
        }

        uint64_t gkey = make_graph_key(FAMILY_PATCHTST, B_bucket, cfg.seq_len);
        if (use_graph) {
            if (tfcuda::graph_has(ctx, gkey)) {
                if (!tfcuda::graph_launch(ctx, gkey)) {
                    g_last_error = ctx.last_error;
                    return -2;
                }
            } else if (warmed_keys.count(gkey) > 0) {
                tfcuda::GraphCaptureGuard cap(ctx);
                if (!cap.begin()) {
                    g_last_error = ctx.last_error;
                    return -2;
                }
                bool ok = record_patchtst_ops(B_bucket);
                if (!ok || !cap.end(gkey)) {
                    if (ok) g_last_error = ctx.last_error;
                    return -2;
                }
                tfcuda::graph_evict_if_over(ctx, 32);
                if (!tfcuda::graph_launch(ctx, gkey)) {
                    g_last_error = ctx.last_error;
                    return -2;
                }
            } else {
                if (!record_patchtst_ops(B_bucket)) return -2;
                tfcuda::flush_autotune_cache(ctx);
                warmed_keys.insert(gkey);
            }
        } else {
            if (!record_patchtst_ops(B_bucket)) return -2;
            tfcuda::flush_autotune_cache(ctx);
        }

        cudaError_t cerr = cudaMemcpyAsync(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost, ctx.stream);
        if (cerr != cudaSuccess) {
            g_last_error = std::string("cudaMemcpyAsync(D2H) failed: ") + cudaGetErrorString(cerr);
            return -2;
        }
        cudaError_t serr = cudaStreamSynchronize(ctx.stream);
        if (serr != cudaSuccess) {
            g_last_error = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(serr);
            return -2;
        }
        std::memcpy(out_pred, h_out, out_bytes);
        ++patchtst_calls;
        if (out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_outer).count();
        }
        return 0;
    }

    // Prepares ts_pt_whole. A network that it cannot hold keeps the separate kernels.
    void prepare_patchtst_whole(const std::string& src) {
        const int D = cfg.d_model, S = cfg.seq_len, FF = cfg.d_ff, P = cfg.patch_size, L = cfg.context_length, OUT = cfg.prediction_length;
        const int K = D / 16, up = FF / 16, groups = (S + 15) / 16 * 2;
        // Without tensor cores the split products cost more than the graph.
        if (ctx.sm_arch < 75 || cfg.d_kv != 8 || D % 16 || FF % 16 || P % 4 || cfg.patch_stride % 4 || cfg.sequence_start % 4 ||
            K > whole_warps || (OUT + 15) / 16 > whole_warps || S > 64) return;

        // Shared memory holds the residual, and next to it either queries, keys and values or hidden values.
        const int tile = 512, residual = groups * K * tile, fixed = 256, room = ctx.max_smem_optin - fixed - residual;
        int pass = K, chunk = up;
        while (pass > 1 && 3 * groups * pass * tile > room) pass = pass % 2 ? 1 : pass / 2;
        while (chunk > 1 && groups * chunk * tile > room) chunk = chunk % 2 ? 1 : chunk / 2;
        const int needed = std::max({ 3 * groups * pass * tile, groups * chunk * tile, up * tile, L * 4 });
        if (needed > room || K % 2 || up % 2 || pass % 2 || chunk % 2) return;  // a warp fetches weights two by two

        std::string head;
        const auto define = [&](const char* name, int value) { head += "#define PTW_" + std::string(name) + " " + std::to_string(value) + "\n"; };
        define("D", D); define("FF", FF); define("LAYERS", cfg.num_layers); define("S", S); define("P", P);
        define("STRIDE", cfg.patch_stride); define("START", cfg.sequence_start); define("L", L); define("OUT", OUT);
        define("PASS", pass); define("CHUNK", chunk);
        CUmodule module = tfcuda::compile_or_load_module(ctx, "ts_forecaster_patchtst", head + src, {}, false);
        CUfunction whole = module ? tfcuda::get_kernel(ctx, module, "ts_pt_whole") : nullptr;
        CUfunction look = whole ? tfcuda::get_kernel(ctx, module, "ts_pt_look") : nullptr;
        CUfunction split = look ? tfcuda::get_kernel(ctx, module, "ts_pt_split") : nullptr;
        if (!split || !pack_patchtst_whole(module, split) || !tfcuda::set_kernel_max_smem(ctx, whole, residual + needed)) {
            // The forecasts stay right without it, so only this line tells why they take longer.
            std::fprintf(stderr, "[ts_forecaster] PatchTST runs as separate kernels: %s\n", ctx.last_error.substr(0, ctx.last_error.find('\n')).c_str());
            ctx.last_error.clear();
            cudaGetLastError();
            return;
        }
        pt_whole_shared = static_cast<unsigned>(residual + needed);
        fn_pt_look = look;
        fn_pt_whole = whole;
    }

    // Copies the weights in the form that ts_pt_whole reads. The normalizations are affine, so they become a part of the products
    // that follow: w (s x + t) + b = (w s) x + (w t + b).
    bool pack_patchtst_whole(CUmodule module, CUfunction split) {
        const int D = cfg.d_model, S = cfg.seq_len, FF = cfg.d_ff, P = cfg.patch_size, OUT = cfg.prediction_length, layers = cfg.num_layers;
        std::vector<float> host(weights.size_bytes / sizeof(float));
        if (cudaMemcpy(host.data(), weights.d_ptr, host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            ctx.last_error = "the weights cannot be read back";
            return false;
        }
        struct Matrix { std::vector<float> values; int N, K; size_t at; };
        struct Vector { std::vector<float> values; size_t at; };
        std::vector<Matrix> matrices;
        std::vector<Vector> vectors;
        std::vector<size_t> table;  // offsets in the order of the fields of PtwNet
        size_t bytes = 0;
        const auto up = [](size_t n, size_t to) { return (n + to - 1) / to * to; };
        const auto vector = [&](std::vector<float> values) {
            vectors.push_back({ std::move(values), bytes });
            bytes += up(vectors.back().values.size() * 4, 256);
            return vectors.back().at;
        };
        const auto plain = [&](uint64_t at, size_t n) { return std::vector<float>(host.begin() + at / 4, host.begin() + at / 4 + n); };
        // Places a product and returns the offsets of its weights and its bias.
        const auto product = [&](uint64_t w, uint64_t b, int N, int K, const uint64_t* scale, const uint64_t* shift) {
            Matrix m{ plain(w, static_cast<size_t>(N) * K), N, K, 0 };
            std::vector<float> bias = plain(b, static_cast<size_t>(N));
            if (scale) for (int n = 0; n < N; ++n) {
                double sum = bias[n];
                for (int k = 0; k < K; ++k) {
                    float& v = m.values[static_cast<size_t>(n) * K + k];
                    sum += static_cast<double>(v) * host[*shift / 4 + k];
                    v = static_cast<float>(static_cast<double>(v) * host[*scale / 4 + k]);
                }
                bias[n] = static_cast<float>(sum);
            }
            bias.resize(up(bias.size(), 16));
            m.at = bytes;
            bytes += up(up(N, 16) * up(K, 16) * 3, 256);
            matrices.push_back(std::move(m));
            return std::pair<size_t, size_t>(matrices.back().at, vector(std::move(bias)));
        };
        for (int l = 0; l < layers; ++l) {
            const PtBlockOffs& b = pt_blocks[static_cast<size_t>(l)];
            const std::pair<size_t, size_t> all[4] = {
                product(b.qkv_w, b.qkv_b, 3 * D, D, &b.norm1_scale, &b.norm1_shift), product(b.o_w, b.o_b, D, D, nullptr, nullptr),
                product(b.ff0_w, b.ff0_b, FF, D, &b.norm3_scale, &b.norm3_shift), product(b.ff3_w, b.ff3_b, D, FF, nullptr, nullptr) };
            for (const auto& one : all) table.push_back(one.first);
            for (const auto& one : all) table.push_back(one.second);
        }
        const auto head = product(pt_head_w, pt_head_b, OUT, D, nullptr, nullptr);
        const size_t patch = vector(plain(pt_emb_w, static_cast<size_t>(D) * P));
        // The positions in the order of a product: a lane has two rows, and the columns n and n + 8 of both.
        const int groups = (S + 15) / 16 * 2;
        std::vector<float> plain_positions(static_cast<size_t>(S) * D), positions(static_cast<size_t>(D) * groups * 8, 0.0f);
        if (cudaMemcpy(plain_positions.data(), d_pt_pos_table, plain_positions.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            ctx.last_error = "the positions cannot be read back";
            return false;
        }
        for (int tile = 0; tile < D / 16; ++tile) for (int g = 0; g < groups; ++g) for (int lane = 0; lane < 32; ++lane) for (int j = 0; j < 4; ++j) {
            const int row = g * 8 + (lane & 3) * 2 + (j & 1), n = tile * 16 + (lane >> 2) + (j >> 1) * 8;
            if (row < S) positions[static_cast<size_t>((tile * groups + g) * 32 + lane) * 4 + j] = plain_positions[static_cast<size_t>(row) * D + n];
        }
        const size_t position = vector(std::move(positions));
        for (const size_t at : { head.first, head.second, patch, position }) table.push_back(at);

        size_t largest = 0;
        for (const Matrix& m : matrices) {
            largest = std::max(largest, m.values.size());
            for (const float v : m.values) if (!(std::fabs(v) < 60000.0f)) {
                ctx.last_error = "a weight is too large for FP16";
                return false;
            }
        }
        CUdeviceptr constants = 0;
        size_t constant_bytes = 0;
        std::vector<uint64_t> net(table.size() + 1);
        void* d_plain = nullptr;
        bool ok = cuModuleGetGlobal(&constants, &constant_bytes, module, "ts_ptw_net") == CUDA_SUCCESS && constant_bytes == net.size() * 8 &&
                  cudaMalloc(&d_pt_whole, bytes) == cudaSuccess && cudaMalloc(&d_plain, largest * 4) == cudaSuccess &&
                  cudaMallocHost(&h_pt_reports, static_cast<size_t>(ctx.sm_count) * 4) == cudaSuccess &&
                  cudaMemsetAsync(d_pt_whole, 0, bytes, ctx.stream) == cudaSuccess;
        for (const Vector& v : vectors) ok = ok && cudaMemcpyAsync(d_pt_whole + v.at, v.values.data(), v.values.size() * 4, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
        for (Matrix& m : matrices) {
            void* to = d_pt_whole + m.at;
            void* args[] = { &d_plain, &to, &m.N, &m.K };
            ok = ok && cudaMemcpyAsync(d_plain, m.values.data(), m.values.size() * 4, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess &&
                 tfcuda::launch_kernel(ctx, split, static_cast<unsigned>((m.values.size() + 255) / 256), 1, 1, 256, 1, 1, 0, args) &&
                 cudaStreamSynchronize(ctx.stream) == cudaSuccess;
        }
        for (size_t i = 0; i < table.size(); ++i) net[i] = reinterpret_cast<uint64_t>(d_pt_whole + table[i]);
        uint64_t last = 0;
        std::memcpy(&last, &cfg.minimum_scale, sizeof(float));
        net[table.size()] = last;
        ok = ok && cuMemcpyHtoD(constants, net.data(), net.size() * 8) == CUDA_SUCCESS;
        if (d_plain) cudaFree(d_plain);
        if (!ok) {
            if (ctx.last_error.empty()) ctx.last_error = "its weights cannot be placed";
            return false;
        }
        std::fill_n(h_pt_reports, ctx.sm_count, 0u);
        pt_whole_bytes = bytes;
        return true;
    }

    // Whether one launch can forecast from these values: 1, 0 when there is no kernel for this network or the card refuses a value,
    // or -1. The card looks at them on the stream of the caller, also on the default one, and no forecast starts. The caller holds
    // the lock of the handle from the launch to the answer, so the reports always belong to this call: no other one can make it
    // refuse, or wait for an answer that is gone.
    int accepts_patchtst(const void* past, int B, void* stream) {
        const int64_t series = static_cast<int64_t>(B) * cfg.num_input_channels;
        if (!fn_pt_whole || series > 0x7fffffff) return 0;
        pt_look_number = pt_look_number % 0x7fffffffu + 1u;
        size_t count = static_cast<size_t>(series) * cfg.context_length;
        const int blocks = static_cast<int>(std::min<int64_t>(series, ctx.sm_count));
        void* args[] = { &past, &count, &h_pt_reports, &pt_look_number };
        if (cuLaunchKernel(fn_pt_look, static_cast<unsigned>(blocks), 1, 1, 256, 1, 1, 0, static_cast<CUstream>(stream), args,
                           nullptr) != CUDA_SUCCESS) {
            g_last_error = "PatchTST cannot look at the values";
            return -1;
        }
        const volatile uint32_t* reports = h_pt_reports;
        bool accepted = true;
        for (int i = 0; i < blocks; ++i) {
            uint32_t report = reports[i];
            for (uint32_t spin = 1; report >> 1 != pt_look_number; ++spin) {
                if (spin % 4096 == 0 && cuStreamQuery(static_cast<CUstream>(stream)) != CUDA_ERROR_NOT_READY && reports[i] >> 1 != pt_look_number) {
                    g_last_error = "PatchTST got no answer on the values";
                    return -1;
                }
                report = reports[i];
            }
            accepted = accepted && !(report & 1u);
        }
        return accepted ? 1 : 0;
    }

    // Starts the one launch of a forecast on the stream of the caller, also on the default one. Returns 0, or -2.
    int start_patchtst_whole(const void* past, int B, void* pred, void* loc, void* scale, void* stream) {
        int C = cfg.num_input_channels;
        void* args[] = { &past, &pred, &loc, &scale, &C };
        if (cuLaunchKernel(fn_pt_whole, static_cast<unsigned>(B) * static_cast<unsigned>(C), 1, 1, whole_warps * 32, 1, 1, pt_whole_shared,
                           static_cast<CUstream>(stream), args, nullptr) != CUDA_SUCCESS) {
            g_last_error = "PatchTST launch failed";
            return -2;
        }
        ++patchtst_calls;
        return 0;
    }

    int run_patchtst_device(
        const float* past_dev,
        const uint8_t* obs_mask_dev,
        int B, int L_ctx, int C,
        int use_graph_flag,
        float* out_pred_dev,
        float* out_loc_dev,
        float* out_scale_dev,
        cudaStream_t caller_stream,
        double* out_ms_total)
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (cfg.family_id != FAMILY_PATCHTST) {
            g_last_error = "Engine loaded a Chronos-Bolt checkpoint, not PatchTST";
            return -1;
        }
        if (B <= 0 || L_ctx != cfg.context_length || C != cfg.num_input_channels || !past_dev || !out_pred_dev) {
            g_last_error = "Invalid PatchTST device input dimensions";
            return -1;
        }

        if (fn_pt_whole && !obs_mask_dev && out_loc_dev && out_scale_dev && static_cast<int64_t>(B) * C <= 0x7fffffff) {
            const int rc = start_patchtst_whole(past_dev, B, out_pred_dev, out_loc_dev, out_scale_dev, caller_stream);
            if (out_ms_total) *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
            return rc;
        }

        const int part = max_series(C, C * cfg.seq_len);
        if (B > part) {
            return in_parts(B, part, out_ms_total, [&](int first, int n, double* ms) {
                const size_t at = static_cast<size_t>(first) * C;
                return run_patchtst_device(
                    past_dev + at * L_ctx,
                    obs_mask_dev ? obs_mask_dev + at * L_ctx : nullptr,
                    n, L_ctx, C, use_graph_flag,
                    out_pred_dev + at * cfg.prediction_length,
                    out_loc_dev ? out_loc_dev + at : nullptr,
                    out_scale_dev ? out_scale_dev + at : nullptr,
                    caller_stream, ms);
            });
        }

        bool use_graph = (use_graph_flag >= 0) && (B <= 256);
        int B_bucket = next_pow2_b(B);

        size_t elem_in = static_cast<size_t>(B) * static_cast<size_t>(L_ctx) * static_cast<size_t>(C);
        size_t in_bytes = elem_in * sizeof(float);
        size_t mask_bytes = obs_mask_dev ? elem_in : 4096;
        size_t out_bytes = static_cast<size_t>(B) * static_cast<size_t>(cfg.prediction_length) *
                           static_cast<size_t>(C) * sizeof(float);

        if (!ensure_io_pair(h_in, d_in, cap_in_bytes, in_bytes)) return -1;
        if (!ensure_io_pair(h_obs_mask, d_obs_mask, cap_mask_bytes, mask_bytes)) return -1;
        if (!ensure_io_pair(h_out, d_out, cap_out_bytes, out_bytes)) return -1;
        if (!ensure_pt_workspace(B_bucket)) return -1;

        uint64_t gkey = make_graph_key(FAMILY_PATCHTST, B_bucket, cfg.seq_len);
        bool direct_replay = (caller_stream != nullptr && caller_stream != ctx.stream &&
                              use_graph && tfcuda::graph_has(ctx, gkey));
        cudaStream_t saved_stream = ctx.stream;
        if (direct_replay) {
            ctx.stream = caller_stream;
        } else if (caller_stream != ctx.stream) {
            if (cudaEventRecord(ev_in, caller_stream) != cudaSuccess ||
                cudaStreamWaitEvent(ctx.stream, ev_in, 0) != cudaSuccess) {
                g_last_error = "PatchTST caller stream sync failed";
                return -2;
            }
        }
        auto restore_stream = [&]() { ctx.stream = saved_stream; };

        if (cudaMemcpyAsync(d_in, past_dev, in_bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
            restore_stream(); g_last_error = "PatchTST D2D input copy failed"; return -2;
        }
        if (obs_mask_dev) {
            if (cudaMemcpyAsync(d_obs_mask, obs_mask_dev, elem_in, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                restore_stream(); g_last_error = "PatchTST D2D mask copy failed"; return -2;
            }
        }

        int has_mask_i = obs_mask_dev ? 1 : 0;
        if (B != last_pt_B || has_mask_i != last_pt_has_mask) {
            h_pt_dyn->B_actual = B;
            h_pt_dyn->has_obs_mask = has_mask_i;
            h_pt_dyn->_pad0 = 0;
            h_pt_dyn->_pad1 = 0;
            cudaMemcpyAsync(d_pt_dyn, h_pt_dyn, sizeof(TsPatchTstDynParams), cudaMemcpyHostToDevice, ctx.stream);
            last_pt_B = B;
            last_pt_has_mask = has_mask_i;
        }

        if (direct_replay) {
            if (!tfcuda::graph_launch(ctx, gkey)) {
                restore_stream(); g_last_error = ctx.last_error; return -2;
            }
        } else if (use_graph) {
            if (tfcuda::graph_has(ctx, gkey)) {
                if (!tfcuda::graph_launch(ctx, gkey)) {
                    restore_stream(); g_last_error = ctx.last_error; return -2;
                }
            } else if (warmed_keys.count(gkey) > 0) {
                tfcuda::GraphCaptureGuard cap(ctx);
                if (!cap.begin()) {
                    restore_stream(); g_last_error = ctx.last_error; return -2;
                }
                bool ok = record_patchtst_ops(B_bucket);
                if (!ok || !cap.end(gkey)) {
                    restore_stream();
                    if (ok) g_last_error = ctx.last_error;
                    return -2;
                }
                tfcuda::graph_evict_if_over(ctx, 32);
                if (!tfcuda::graph_launch(ctx, gkey)) {
                    restore_stream(); g_last_error = ctx.last_error; return -2;
                }
            } else {
                if (!record_patchtst_ops(B_bucket)) { restore_stream(); return -2; }
                tfcuda::flush_autotune_cache(ctx);
                warmed_keys.insert(gkey);
            }
        } else {
            if (!record_patchtst_ops(B_bucket)) { restore_stream(); return -2; }
            tfcuda::flush_autotune_cache(ctx);
        }

        if (cudaMemcpyAsync(out_pred_dev, d_out, out_bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
            restore_stream(); g_last_error = "PatchTST D2D out copy failed"; return -2;
        }
        if (out_loc_dev && out_scale_dev && fn_pt_split_loc_scale) {
            int n_ls = B * C;
            unsigned gx = static_cast<unsigned>(std::min((n_ls + 255) / 256, 65535));
            void* args[] = { &d_loc_scale, &out_loc_dev, &out_scale_dev, &n_ls };
            if (!launch(fn_pt_split_loc_scale, gx, 1, 1, 256, 1, 1, args)) {
                restore_stream(); return -2;
            }
        }
        restore_stream();
        if (!direct_replay && caller_stream != ctx.stream) {
            if (cudaEventRecord(ev_out, ctx.stream) != cudaSuccess ||
                cudaStreamWaitEvent(caller_stream, ev_out, 0) != cudaSuccess) {
                g_last_error = "PatchTST caller post-sync failed";
                return -2;
            }
        }
        ++patchtst_calls;
        if (out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_outer).count();
        }
        return 0;
    }
};

} // namespace

extern "C" {

const char* tf_tsf_last_error(void) {
    return g_last_error.c_str();
}

void tf_tsf_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<TsForecasterCudaEngine*>(handle);
}

void* tf_tsf_create(const char* kernels_cuh_path, const char* tfw_path, int device_id) {
    if (!tfw_path || !tfw_path[0]) {
        g_last_error = "Null or empty tfw_path passed to tf_tsf_create";
        return nullptr;
    }
    std::string resolved_cuh = (kernels_cuh_path && kernels_cuh_path[0])
        ? std::string(kernels_cuh_path)
        : tfcuda::resolve_shader_path("tf_ts_forecaster_cuda.cuh", "ts_forecaster");
    if (resolved_cuh.empty()) {
        g_last_error = "Failed to resolve tf_ts_forecaster_cuda.cuh";
        return nullptr;
    }
    std::string cu_src = tfcuda::read_text_file_str(resolved_cuh);
    if (cu_src.empty()) {
        g_last_error = "Failed to read CUDA kernel file: " + resolved_cuh;
        return nullptr;
    }

    auto* eng = new TsForecasterCudaEngine();
    std::string json_path = std::string(tfw_path) + ".json";
    if (!parse_tfw_json(json_path, eng->cfg, eng->offsets, g_last_error)) {
        delete eng;
        return nullptr;
    }

    if (eng->cfg.family_id == FAMILY_PATCHTST && eng->offsets.count("head_w_f32")) {
        eng->cfg.patchtst_fp32 = true;
        cu_src.insert(0, "#define TF_PATCHTST_FP32 1\n");
    }

    if (eng->cfg.family_id == FAMILY_CHRONOS_BOLT && eng->cfg.d_model % 256 == 0 && eng->cfg.d_ff % 256 == 0 &&
        eng->cfg.d_ff >= eng->cfg.d_model && eng->cfg.d_model + eng->cfg.d_ff <= 10240) {
        eng->decoder_src = "#define TSF_DEC_D " + std::to_string(eng->cfg.d_model) + "\n#define TSF_DEC_FF " +
                           std::to_string(eng->cfg.d_ff) + "\n#define TSF_DEC_OUT " +
                           std::to_string(eng->cfg.num_quantiles * eng->cfg.prediction_length) + "\n" + cu_src;
        // One block holds the state of all series in shared memory.
        eng->decoder_batch = 1;
        while (eng->decoder_batch < 8 && 2 * eng->decoder_batch * (eng->cfg.d_model + eng->cfg.d_ff) <= 10240)
            eng->decoder_batch *= 2;
    }

    // Released models have 256, 384, 512 or 768. The kernel needs a multiple of 256, and its shared memory
    // ends at 768. The others keep the separate kernels.
    const int cross_width = eng->cfg.family_id == FAMILY_CHRONOS_BOLT && eng->cfg.d_model % 256 == 0 &&
                            eng->cfg.d_model <= 768 ? eng->cfg.d_model : 0;
    if (cross_width) cu_src.insert(0, "#define TSF_CROSS_D " + std::to_string(cross_width) + "\n");

    // Validate architecture constraints cleanly before GPU init
    if (eng->cfg.d_model <= 0 || (eng->cfg.d_model % 8) != 0 ||
        eng->cfg.d_ff <= 0 || (eng->cfg.d_ff % 8) != 0 ||
        eng->cfg.num_layers <= 0 || eng->cfg.num_heads <= 0) {
        g_last_error = "Invalid ts_forecaster dimensions in manifest";
        delete eng;
        return nullptr;
    }
    if (eng->cfg.family_id == FAMILY_CHRONOS_BOLT) {
        if (eng->cfg.d_kv != 64 || eng->cfg.num_heads * 64 != eng->cfg.d_model ||
            eng->cfg.num_decoder_layers <= 0 ||
            eng->cfg.rel_attn_num_buckets <= 0 || eng->cfg.rel_attn_num_buckets > 64 ||
            eng->cfg.rel_attn_max_distance <= 0 || eng->cfg.rel_attn_max_distance > 256 ||
            eng->cfg.patch_size <= 0 || (eng->cfg.patch_size * 2) % 8 != 0) {
            g_last_error = "Unsupported Chronos-Bolt configuration in manifest";
            delete eng;
            return nullptr;
        }
    } else {
        if (eng->cfg.d_kv <= 0 || eng->cfg.d_kv > 64 ||
            eng->cfg.num_heads * eng->cfg.d_kv != eng->cfg.d_model ||
            eng->cfg.patch_size <= 0 || eng->cfg.patch_size > 64 ||
            eng->cfg.num_input_channels <= 0 || eng->cfg.use_cls_token == 0 ||
            eng->cfg.pre_norm == 0 || eng->cfg.norm_type != 0 || eng->cfg.has_bias == 0 ||
            eng->cfg.prediction_length <= 0) {
            g_last_error = "Unsupported PatchTST configuration in manifest";
            delete eng;
            return nullptr;
        }
    }

    // The tuner is on by default. Without it Chronos-Bolt took 13% longer for one series on an A10G.
    eng->ctx.autotune_default = true;
    if (!tfcuda::init_context(eng->ctx, device_id, 16)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (eng->cfg.family_id == FAMILY_CHRONOS_BOLT && eng->ctx.sm_arch < 75) {
        // The encoder attention has no body below sm_75 and would write nothing.
        g_last_error = "Chronos-Bolt CUDA engine requires compute capability >= 7.5 (Turing or newer); found sm_" +
                       std::to_string(eng->ctx.sm_arch) + " (" + eng->ctx.device_name + ")";
        delete eng;
        return nullptr;
    }

    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "ts_forecaster_cuda", cu_src, {}, false);
    if (!eng->mod) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_path, eng->weights)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }

    auto gk = [&](const char* name) { return tfcuda::get_kernel(eng->ctx, eng->mod, name); };
    eng->fn_cb_prep         = gk("ts_cb_instance_norm_patch_f16");
    eng->fn_bias_relu       = gk("ts_bias_relu_f16");
    eng->fn_relu            = gk("ts_relu_f16");
    eng->fn_bias_gelu       = gk("ts_pt_bias_gelu");
    eng->fn_gelu_vec8       = gk("ts_pt_gelu_inplace_vec8_f16");
    eng->fn_pt_f32_to_f16   = gk("ts_pt_f32_to_f16_flat");
    eng->fn_cb_seq_asm_rms  = gk("ts_cb_assemble_seq_rmsnorm_f16");
    eng->fn_res_add_rms     = gk("ts_res_add_rmsnorm_f16");
    eng->fn_res_add2_rms    = gk("ts_res_add2_rmsnorm_f16");
    eng->fn_cb_init_dec_rms = gk("ts_cb_init_dec_rmsnorm_f16");
    eng->fn_cb_enc_attn     = gk("ts_cb_enc_flash_attn2_relpos_hd64");
    eng->fn_cb_dec_xattn    = gk("ts_cb_dec_cross_attn_hd64");
    if (cross_width) {
        eng->fn_cb_dec_xattn_direct[0] = gk("ts_cb_dec_cross_attn_direct_1");
        eng->fn_cb_dec_xattn_direct[1] = gk("ts_cb_dec_cross_attn_direct_2");
        eng->fn_cb_dec_xattn_direct[2] = gk("ts_cb_dec_cross_attn_direct_4");
        for (CUfunction fn : eng->fn_cb_dec_xattn_direct) {
            if (fn) continue;
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }
    }
    eng->fn_gemv_fp16       = gk("ts_gemv_fp16_nt");
    int cooperative = 0;
    if (eng->decoder_batch &&
        (cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, eng->ctx.device_id) != cudaSuccess ||
         !cooperative)) {
        eng->report_no_decoder(eng->decoder_batch, "the GPU has no cooperative launch");
        eng->decoder_batch = 0;
    }
    eng->fn_cb_unscale      = gk("ts_cb_unscale_f32");
    eng->fn_pt_revin        = gk("ts_pt_revin_stats_f32");
    eng->fn_pt_embed_pos    = gk("ts_pt_patch_embed_pos");
    eng->fn_pt_mha_hd8      = gk("ts_pt_mha_hd8_f16");
    eng->fn_pt_mha_hd8_f32  = gk("ts_pt_mha_hd8_f32");
    if (cuModuleGetFunction(&eng->fn_pt_mha_hd8_mma, eng->mod, "ts_pt_mha_hd8_mma_f16") != CUDA_SUCCESS) eng->fn_pt_mha_hd8_mma = nullptr;
    eng->fn_pt_mha_warp     = gk("ts_pt_mha_warp");
    eng->fn_res_add_bias    = gk("ts_pt_res_add_bias");
    eng->fn_pt_unscale      = gk("ts_pt_unscale_transpose_f32");
    eng->fn_pt_split_loc_scale = gk("ts_pt_split_loc_scale_f32");
    eng->fn_pt_build_pos    = gk("ts_pt_build_pos_table_f32");

    if (!eng->fn_cb_prep || !eng->fn_bias_relu || !eng->fn_relu || !eng->fn_bias_gelu ||
        !eng->fn_gelu_vec8 || !eng->fn_pt_f32_to_f16 ||
        !eng->fn_cb_seq_asm_rms || !eng->fn_res_add_rms || !eng->fn_res_add2_rms || !eng->fn_cb_init_dec_rms ||
        !eng->fn_cb_enc_attn || !eng->fn_cb_dec_xattn || !eng->fn_gemv_fp16 ||
        !eng->fn_cb_unscale || !eng->fn_pt_revin || !eng->fn_pt_embed_pos ||
        !eng->fn_pt_mha_hd8 || !eng->fn_pt_mha_warp || !eng->fn_res_add_bias ||
        !eng->fn_pt_unscale || !eng->fn_pt_build_pos) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }

    if (cudaMallocHost(&eng->h_cb_dyn, sizeof(TsChronosBoltDynParams)) != cudaSuccess ||
        cudaMalloc(&eng->d_cb_dyn, sizeof(TsChronosBoltDynParams)) != cudaSuccess ||
        cudaMallocHost(&eng->h_pt_dyn, sizeof(TsPatchTstDynParams)) != cudaSuccess ||
        cudaMalloc(&eng->d_pt_dyn, sizeof(TsPatchTstDynParams)) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_out, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        g_last_error = "Failed to allocate dynamic parameter buffers or stream events";
        delete eng;
        return nullptr;
    }

    // Bind ALL required tensors strictly via checked span validation
    if (eng->cfg.family_id == FAMILY_CHRONOS_BOLT) {
        const size_t D = static_cast<size_t>(eng->cfg.d_model);
        const size_t H = static_cast<size_t>(eng->cfg.num_heads);
        const size_t d_ff = static_cast<size_t>(eng->cfg.d_ff);
        const size_t in_dim = static_cast<size_t>(eng->cfg.patch_size) * 2u;
        const size_t out_dim = static_cast<size_t>(eng->cfg.num_quantiles) *
                               static_cast<size_t>(eng->cfg.prediction_length);
        const size_t nb = static_cast<size_t>(eng->cfg.rel_attn_num_buckets);
        const size_t lut_len = 2u * static_cast<size_t>(eng->cfg.rel_attn_max_distance) + 1u;

        eng->cb_dec_start_emb  = eng->off("dec_start_emb", D * 4u);
        eng->cb_reg_token      = eng->off("reg_token", D * 4u);
        eng->cb_in_hid_w       = eng->off("in_hid_w", d_ff * in_dim * 2u);
        eng->cb_in_hid_b       = eng->off("in_hid_b", d_ff * 4u);
        eng->cb_in_out_w       = eng->off("in_out_w", D * d_ff * 2u);
        eng->cb_in_res_w       = eng->off("in_res_w", D * in_dim * 2u);
        eng->cb_in_comb_b      = eng->off("in_comb_b", D * 4u);
        eng->cb_enc_rel_bias   = eng->off("enc_rel_bias", nb * H * 4u);
        eng->cb_enc_rel_lut    = eng->off("enc_rel_lut", lut_len);
        eng->cb_enc_final_ln_w = eng->off("enc_final_ln_w", D * 4u);
        eng->cb_dec_final_ln_w = eng->off("dec_final_ln_w", D * 4u);
        eng->cb_out_hid_w      = eng->off("out_hid_w", d_ff * D * 2u);
        eng->cb_out_hid_b      = eng->off("out_hid_b", d_ff * 4u);
        eng->cb_out_out_w      = eng->off("out_out_w", out_dim * d_ff * 2u);
        eng->cb_out_res_w      = eng->off("out_res_w", out_dim * D * 2u);
        eng->cb_out_comb_b     = eng->off("out_comb_b", out_dim * 4u);

        eng->cb_enc_blocks.resize(static_cast<size_t>(eng->cfg.num_layers));
        for (int i = 0; i < eng->cfg.num_layers; ++i) {
            std::string p = "enc.l" + std::to_string(i) + ".";
            CbEncBlockOffs& eb = eng->cb_enc_blocks[static_cast<size_t>(i)];
            eb.sa_ln_w  = eng->off(p + "sa_ln_w", D * 4u);
            eb.sa_qkv_w = eng->off(p + "sa_qkv_w", 3u * D * D * 2u);
            eb.sa_o_w   = eng->off(p + "sa_o_w", D * D * 2u);
            eb.ff_ln_w  = eng->off(p + "ff_ln_w", D * 4u);
            eb.ff_wi_w  = eng->off(p + "ff_wi_w", d_ff * D * 2u);
            eb.ff_wo_w  = eng->off(p + "ff_wo_w", D * d_ff * 2u);
        }
        eng->cb_dec_blocks.resize(static_cast<size_t>(eng->cfg.num_decoder_layers));
        for (int i = 0; i < eng->cfg.num_decoder_layers; ++i) {
            std::string p = "dec.l" + std::to_string(i) + ".";
            CbDecBlockOffs& db = eng->cb_dec_blocks[static_cast<size_t>(i)];
            db.sa_ln_w = eng->off(p + "sa_ln_w", D * 4u);
            db.sa_v_w  = eng->off(p + "sa_v_w", D * D * 2u);
            db.sa_o_w  = eng->off(p + "sa_o_w", D * D * 2u);
            db.ca_ln_w = eng->off(p + "ca_ln_w", D * 4u);
            db.ca_q_w  = eng->off(p + "ca_q_w", D * D * 2u);
            db.ca_kv_w = eng->off(p + "ca_kv_w", 2u * D * D * 2u);
            db.ca_o_w  = eng->off(p + "ca_o_w", D * D * 2u);
            db.ff_ln_w = eng->off(p + "ff_ln_w", D * 4u);
            db.ff_wi_w = eng->off(p + "ff_wi_w", d_ff * D * 2u);
            db.ff_wo_w = eng->off(p + "ff_wo_w", D * d_ff * 2u);
        }
    } else {
        const size_t D = static_cast<size_t>(eng->cfg.d_model);
        const size_t d_ff = static_cast<size_t>(eng->cfg.d_ff);
        const size_t S = static_cast<size_t>(eng->cfg.seq_len);
        const size_t pl = static_cast<size_t>(eng->cfg.patch_size);
        const size_t pred = static_cast<size_t>(eng->cfg.prediction_length);

        auto projection = [&](const std::string& name, size_t count) {
            const auto key = eng->cfg.patchtst_fp32 ? name + "_f32" : name;
            return eng->off(key, count * eng->cfg.projection_bytes());
        };
        eng->pt_emb_w     = eng->off("emb_w", D * pl * 4u);
        eng->pt_emb_b     = eng->off("emb_b", D * 4u);
        eng->pt_cls_token = eng->off("cls_token", eng->cfg.use_cls_token ? D * 4u : 0u);
        eng->pt_pos_enc   = eng->off("pos_enc", S * D * 4u);
        eng->pt_head_w    = projection("head_w", pred * D);
        eng->pt_head_b    = eng->off("head_b", pred * 4u);

        eng->pt_blocks.resize(static_cast<size_t>(eng->cfg.num_layers));
        for (int i = 0; i < eng->cfg.num_layers; ++i) {
            std::string p = "l" + std::to_string(i) + ".";
            PtBlockOffs& pb = eng->pt_blocks[static_cast<size_t>(i)];
            pb.norm1_scale = eng->off(p + "norm1_scale", D * 4u);
            pb.norm1_shift = eng->off(p + "norm1_shift", D * 4u);
            pb.norm3_scale = eng->off(p + "norm3_scale", D * 4u);
            pb.norm3_shift = eng->off(p + "norm3_shift", D * 4u);
            pb.qkv_w = projection(p + "qkv_w", 3u * D * D);
            pb.qkv_b = eng->off(p + "qkv_b", 3u * D * 4u);
            pb.o_w   = projection(p + "o_w", D * D);
            pb.o_b   = eng->off(p + "o_b", D * 4u);
            pb.ff0_w = projection(p + "ff0_w", d_ff * D);
            pb.ff0_b = eng->off(p + "ff0_b", d_ff * 4u);
            pb.ff3_w = projection(p + "ff3_w", D * d_ff);
            pb.ff3_b = eng->off(p + "ff3_b", D * 4u);
        }
    }

    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
        delete eng;
        return nullptr;
    }
    if (!eng->span_error.empty()) {
        g_last_error = eng->span_error;
        delete eng;
        return nullptr;
    }

    // One-shot GPU weight folding at create() time:
    //   - Chronos-Bolt: fold decoder self-attn (O @ V) per layer (T_dec == 1!)
    //   - PatchTST: fold emb_b/cls_token/pos_enc -> pos_table and static BN1d affine into QKV/FF0!
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~static_cast<size_t>(255u); };
    if (eng->cfg.family_id == FAMILY_CHRONOS_BOLT) {
        int D = eng->cfg.d_model;
        size_t mat_bytes = align256(static_cast<size_t>(D) * static_cast<size_t>(D) * 2u);
        size_t total = mat_bytes * static_cast<size_t>(eng->cfg.num_decoder_layers);
        if (cudaMalloc(&eng->d_folded_slab, total) != cudaSuccess) {
            cudaGetLastError();
            g_last_error = "Failed to allocate folded decoder self-attention slab";
            delete eng;
            return nullptr;
        }
        eng->folded_slab_bytes = total;
        for (int i = 0; i < eng->cfg.num_decoder_layers; ++i) {
            CbDecBlockOffs& db = eng->cb_dec_blocks[static_cast<size_t>(i)];
            db.d_sa_vo_w = eng->d_folded_slab + static_cast<size_t>(i) * mat_bytes;
            if (!tfcuda::lt_gemm(
                    eng->ctx, D, D, D, false, false,
                    CUDA_R_16F, eng->wptr(db.sa_o_w), D,
                    CUDA_R_16F, eng->wptr(db.sa_v_w), D,
                    CUDA_R_16F, db.d_sa_vo_w, D)) {
                g_last_error = eng->ctx.last_error;
                delete eng;
                return nullptr;
            }
        }
        if (eng->decoder_batch) {
            const size_t count = static_cast<size_t>(eng->cfg.num_decoder_layers);
            const size_t kv_bytes = 2u * static_cast<size_t>(D) * static_cast<size_t>(D) * 2u;
            const size_t table = align256(count * kv_bytes);
            const size_t scratch = table + align256(count * sizeof(TsDecoderLayer));
            const size_t counter = scratch + align256(2u * static_cast<size_t>(eng->decoder_batch) *
                                                      static_cast<size_t>(eng->cfg.d_ff) * 8u);
            std::vector<TsDecoderLayer> layers(count);
            bool ok = cudaMalloc(&eng->d_decoder_slab, counter + 256u) == cudaSuccess;
            for (size_t i = 0; i < count && ok; ++i) {
                const CbDecBlockOffs& db = eng->cb_dec_blocks[i];
                layers[i] = {db.d_sa_vo_w, eng->wptr(db.ca_q_w), eng->wptr(db.ca_o_w), eng->wptr(db.ff_wi_w),
                             eng->wptr(db.ff_wo_w), eng->wptr(db.ca_ln_w), eng->wptr(db.ff_ln_w),
                             eng->wptr(i + 1 < count ? eng->cb_dec_blocks[i + 1].sa_ln_w : eng->cb_dec_final_ln_w)};
                ok = cudaMemcpyAsync(eng->d_decoder_slab + i * kv_bytes, eng->wptr(db.ca_kv_w), kv_bytes,
                                     cudaMemcpyDeviceToDevice, eng->ctx.stream) == cudaSuccess;
            }
            ok = ok && cudaMemsetAsync(eng->d_decoder_slab + scratch, 0, counter + 256u - scratch,
                                       eng->ctx.stream) == cudaSuccess &&
                 tfcuda::upload(eng->ctx, eng->d_decoder_slab + table, layers.data(),
                                count * sizeof(TsDecoderLayer)) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                g_last_error = "Failed to set up the resident decoder";
                delete eng;
                return nullptr;
            }
            eng->d_dec_kv_w = eng->d_decoder_slab;
            eng->d_dec_layers = eng->d_decoder_slab + table;
            eng->d_dec_scratch = eng->d_decoder_slab + scratch;
            eng->d_dec_counter = eng->d_decoder_slab + counter;
        }
    } else {
        int D = eng->cfg.d_model;
        int d_ff = eng->cfg.d_ff;
        int S = eng->cfg.seq_len;
        int use_cls = eng->cfg.use_cls_token;
        size_t pos_b = align256(static_cast<size_t>(S) * static_cast<size_t>(D) * 4u);
        size_t qkv_b16 = eng->cfg.patchtst_fp32 ? 0u : align256(static_cast<size_t>(3 * D) * 2u);
        size_t ff0_b16 = eng->cfg.patchtst_fp32 ? 0u : align256(static_cast<size_t>(d_ff) * 2u);
        size_t total = pos_b + (qkv_b16 + ff0_b16) * static_cast<size_t>(eng->cfg.num_layers);
        if (cudaMalloc(&eng->d_folded_slab, total) != cudaSuccess) {
            cudaGetLastError();
            g_last_error = "Failed to allocate PatchTST init table slab";
            delete eng;
            return nullptr;
        }
        eng->folded_slab_bytes = total;
        size_t cur = 0;
        eng->d_pt_pos_table = eng->d_folded_slab + cur;
        cur += pos_b;
        {
            void* p_eb = eng->wptr(eng->pt_emb_b);
            void* p_cls = eng->wptr(eng->pt_cls_token);
            void* p_pe = eng->wptr(eng->pt_pos_enc);
            void* args[] = { &p_eb, &p_cls, &p_pe, &eng->d_pt_pos_table, &S, &D, &use_cls };
            unsigned gx = static_cast<unsigned>((D + 127) / 128);
            if (!eng->launch(eng->fn_pt_build_pos, gx, static_cast<unsigned>(S), 1, 128, 1, 1, args)) {
                delete eng;
                return nullptr;
            }
        }
        if (!eng->cfg.patchtst_fp32) {
            for (int i = 0; i < eng->cfg.num_layers; ++i) {
                PtBlockOffs& pb = eng->pt_blocks[static_cast<size_t>(i)];
                pb.d_qkv_b_f16 = eng->d_folded_slab + cur; cur += qkv_b16;
                pb.d_ff0_b_f16 = eng->d_folded_slab + cur; cur += ff0_b16;
                {
                    const void* src = eng->wptr(pb.qkv_b);
                    size_t n = static_cast<size_t>(3 * D);
                    void* args[] = { &src, &pb.d_qkv_b_f16, &n };
                    if (!eng->launch(eng->fn_pt_f32_to_f16, static_cast<unsigned>((n + 255) / 256), 1, 1, 256, 1, 1, args)) {
                        delete eng;
                        return nullptr;
                    }
                }
                {
                    const void* src = eng->wptr(pb.ff0_b);
                    size_t n = static_cast<size_t>(d_ff);
                    void* args[] = { &src, &pb.d_ff0_b_f16, &n };
                    if (!eng->launch(eng->fn_pt_f32_to_f16, static_cast<unsigned>((n + 255) / 256), 1, 1, 256, 1, 1, args)) {
                        delete eng;
                        return nullptr;
                    }
                }
            }
        }
    }
    if (cudaStreamSynchronize(eng->ctx.stream) != cudaSuccess) {
        cudaGetLastError();
        g_last_error = "Failed to synchronize one-shot weight folding during create()";
        delete eng;
        return nullptr;
    }
    if (eng->cfg.patchtst_fp32) eng->prepare_patchtst_whole(cu_src);

    return eng;
}

int tf_tsf_get_info(
    void* handle,
    int* out_family_id,
    int* out_d_model,
    int* out_num_layers,
    int* out_num_decoder_layers,
    int* out_num_heads,
    int* out_head_dim,
    int* out_context_length,
    int* out_prediction_length,
    int* out_num_quantiles,
    int* out_num_input_channels,
    int* out_patch_size)
{
    if (!handle) {
        g_last_error = "Null handle passed to tf_tsf_get_info";
        return -1;
    }
    auto* eng = static_cast<TsForecasterCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    if (out_family_id)          *out_family_id          = eng->cfg.family_id;
    if (out_d_model)            *out_d_model            = eng->cfg.d_model;
    if (out_num_layers)         *out_num_layers         = eng->cfg.num_layers;
    if (out_num_decoder_layers) *out_num_decoder_layers = eng->cfg.num_decoder_layers;
    if (out_num_heads)          *out_num_heads          = eng->cfg.num_heads;
    if (out_head_dim)           *out_head_dim           = eng->cfg.d_kv;
    if (out_context_length)     *out_context_length     = eng->cfg.context_length;
    if (out_prediction_length)  *out_prediction_length  = eng->cfg.prediction_length;
    if (out_num_quantiles)      *out_num_quantiles      = eng->cfg.num_quantiles;
    if (out_num_input_channels) *out_num_input_channels = eng->cfg.num_input_channels;
    if (out_patch_size)         *out_patch_size         = eng->cfg.patch_size;
    return 0;
}

uint64_t tf_tsf_patchtst_calls(void* handle) {
    auto* eng = static_cast<TsForecasterCudaEngine*>(handle);
    return eng ? eng->patchtst_calls.load() : 0;
}

int tf_tsf_patchtst_fp32(void* handle) {
    auto* eng = static_cast<TsForecasterCudaEngine*>(handle);
    return eng && eng->cfg.patchtst_fp32;
}

uint64_t tf_tsf_get_vram_bytes(void* handle) {
    if (!handle) return 0;
    auto* eng = static_cast<TsForecasterCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, 0)
    return static_cast<uint64_t>(
        eng->weights.size_bytes + eng->folded_slab_bytes + eng->pt_whole_bytes + eng->workspace_bytes +
        eng->ctx.lt_workspace_bytes + eng->cap_in_bytes + eng->cap_mask_bytes + eng->cap_out_bytes);
}

int tf_tsf_chronos_bolt_forward_f32(
    void* handle,
    const float* context_f32,
    int B,
    int L_ctx,
    int H_out,
    int use_graph_flag,
    float* out_quantiles_f32,
    double* out_ms_total)
{
    if (!handle || !context_f32 || !out_quantiles_f32) {
        g_last_error = "Null pointer passed to tf_tsf_chronos_bolt_forward_f32";
        return -1;
    }
    auto* eng = static_cast<TsForecasterCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->run_chronos_bolt(context_f32, B, L_ctx, H_out, use_graph_flag, out_quantiles_f32, out_ms_total);
}

int tf_tsf_patchtst_forward_f32(
    void* handle,
    const float* past_values_f32,
    const uint8_t* past_observed_mask_u8,
    int B,
    int L_ctx,
    int C,
    int use_graph_flag,
    float* out_pred_f32,
    double* out_ms_total)
{
    if (!handle || !past_values_f32 || !out_pred_f32) {
        g_last_error = "Null pointer passed to tf_tsf_patchtst_forward_f32";
        return -1;
    }
    auto* eng = static_cast<TsForecasterCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->run_patchtst(past_values_f32, past_observed_mask_u8, B, L_ctx, C,
                             use_graph_flag, out_pred_f32, out_ms_total);
}

int tf_tsf_patchtst_forward_device(
    void* handle,
    const void* past_values_dev_f32,
    const void* past_observed_mask_dev_u8,
    int B,
    int L_ctx,
    int C,
    int use_graph_flag,
    void* out_pred_dev_f32,
    void* out_loc_dev_f32,
    void* out_scale_dev_f32,
    void* caller_stream,
    double* out_ms_total)
{
    if (!handle || !past_values_dev_f32 || !out_pred_dev_f32) {
        g_last_error = "Null pointer passed to tf_tsf_patchtst_forward_device";
        return -1;
    }
    auto* eng = static_cast<TsForecasterCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->run_patchtst_device(
        static_cast<const float*>(past_values_dev_f32),
        static_cast<const uint8_t*>(past_observed_mask_dev_u8),
        B, L_ctx, C, use_graph_flag,
        static_cast<float*>(out_pred_dev_f32),
        static_cast<float*>(out_loc_dev_f32),
        static_cast<float*>(out_scale_dev_f32),
        static_cast<cudaStream_t>(caller_stream),
        out_ms_total);
}

// Whether tf_tsf_patchtst_start can forecast from these values, which are all observed: 1, or 0 when this network or card needs
// tf_tsf_patchtst_forward_device or a value is not finite or very large, or -1. Waits until the card has looked at the values on
// the stream of the caller. No forecast starts.
int tf_tsf_patchtst_accepts(
    void* handle,
    const void* past_values_dev_f32,
    int B,
    void* caller_stream)
{
    if (!handle || !past_values_dev_f32 || B <= 0) {
        g_last_error = "Invalid argument passed to tf_tsf_patchtst_accepts";
        return -1;
    }
    auto* eng = static_cast<TsForecasterCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->accepts_patchtst(past_values_dev_f32, B, caller_stream);
}

// Starts a forecast from values that tf_tsf_patchtst_accepts has accepted, on the stream of the caller. Returns 0, or a
// negative value.
int tf_tsf_patchtst_start(
    void* handle,
    const void* past_values_dev_f32,
    int B,
    void* out_pred_dev_f32,
    void* out_loc_dev_f32,
    void* out_scale_dev_f32,
    void* caller_stream)
{
    if (!handle || !past_values_dev_f32 || !out_pred_dev_f32 || !out_loc_dev_f32 || !out_scale_dev_f32 || B <= 0) {
        g_last_error = "Invalid argument passed to tf_tsf_patchtst_start";
        return -1;
    }
    auto* eng = static_cast<TsForecasterCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    if (!eng->fn_pt_whole) {
        g_last_error = "PatchTST has no single kernel for this network";
        return -1;
    }
    return eng->start_patchtst_whole(past_values_dev_f32, B, out_pred_dev_f32, out_loc_dev_f32, out_scale_dev_f32, caller_stream);
}

} // extern "C"
