// SPDX-License-Identifier: MIT
// tinyfused Bare-Metal Apple Silicon Chronos-2 Engine (tf_chronos2_engine.mm)
// Zero PyTorch / MLX / CoreML / ONNX dependencies — Metal + MetalPerformanceShaders + Foundation only.

#import "tf_metal_core.h"
#import "tf_metal_relu.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct ChronosPrepParams {
    int B, L_ctx, N_ctx, N_fut, L_fut, P, S;
    int use_arcsinh, use_reg, has_fut_cov;
    float time_scale, norm_eps;
};
struct ElemParams       { int M, N; };
struct SeqAsmParams     { int B, N_ctx, N_fut, S, D, use_reg; float eps; };
struct RmsNormParams    { int M, D; float eps; };
struct RopeParams       { int B, S, H, Dh; };
struct TimeAttnParams   { int B, S, H, Dh, first, rows; };
struct LastRowsParams   { int S, rows, D; float eps; };
struct UnscaleParams    { int B, N_fut, Q, P, H, use_arcsinh; };

struct MpsMmKey {
    int M, N, K, beta_int;
    bool operator==(const MpsMmKey& o) const {
        return M == o.M && N == o.N && K == o.K && beta_int == o.beta_int;
    }
};
struct MpsMmHash {
    size_t operator()(const MpsMmKey& k) const {
        return (((size_t)k.M * 1315423911u) ^ ((size_t)k.N * 2654435761u) ^ ((size_t)k.K * 97531u) ^ (size_t)k.beta_int);
    }
};

struct TFChronos2Config {
    int d_model = 768;
    int d_kv = 64;
    int d_ff = 3072;
    int num_heads = 12;
    int num_layers = 12;
    float ln_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int patch_size = 16;
    int context_length = 8192;
    int max_output_patches = 64;
    int time_encoding_scale = 8192;
    int use_arcsinh = 1;
    int use_reg_token = 1;
    int num_quantiles = 21;
};

struct BlockOffs {
    NSUInteger t_ln_w = 0, t_qkv_w = 0, t_o_w = 0;
    NSUInteger g_ln_w = 0, g_qkv_w = 0, g_o_w = 0, g_vo_w = 0;
    NSUInteger ff_ln_w = 0, ff_wi_w = 0, ff_wo_w = 0;
};

static thread_local std::string g_last_error;

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static std::string read_text_file(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static bool parse_tfw_json(
    const std::string& json_path,
    TFChronos2Config& cfg,
    std::unordered_map<std::string, NSUInteger>& offsets,
    std::string& err_out)
{
    @autoreleasepool {
        NSString* p = [NSString stringWithUTF8String:json_path.c_str()];
        NSData* data = [NSData dataWithContentsOfFile:p];
        if (!data) { err_out = "Failed to read manifest: " + json_path; return false; }
        NSError* err = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (![root isKindOfClass:[NSDictionary class]]) {
            err_out = "Invalid JSON in manifest: " + json_path;
            return false;
        }
        NSDictionary* dict = (NSDictionary*)root;
        NSDictionary* c = dict[@"config"];
        NSDictionary* t = dict[@"tensors"];
        if (![c isKindOfClass:[NSDictionary class]] || ![t isKindOfClass:[NSDictionary class]]) {
            err_out = "Manifest missing config/tensors";
            return false;
        }
        auto gi = [&](NSString* k, int def) -> int {
            id v = c[k];
            return (v && [v isKindOfClass:[NSNumber class]]) ? [v intValue] : def;
        };
        auto gf = [&](NSString* k, float def) -> float {
            id v = c[k];
            return (v && [v isKindOfClass:[NSNumber class]]) ? [v floatValue] : def;
        };

        cfg.d_model             = gi(@"d_model", 768);
        cfg.d_kv                = gi(@"d_kv", 64);
        cfg.d_ff                = gi(@"d_ff", 3072);
        cfg.num_heads           = gi(@"num_heads", 12);
        cfg.num_layers          = gi(@"num_layers", 12);
        cfg.ln_eps              = gf(@"ln_eps", 1e-6f);
        cfg.rope_theta          = gf(@"rope_theta", 10000.0f);
        cfg.patch_size          = gi(@"patch_size", 16);
        cfg.context_length      = gi(@"context_length", 8192);
        cfg.max_output_patches  = gi(@"max_output_patches", 64);
        cfg.time_encoding_scale = gi(@"time_encoding_scale", cfg.context_length);
        cfg.use_arcsinh         = gi(@"use_arcsinh", 1);
        cfg.use_reg_token       = gi(@"use_reg_token", 1);
        cfg.num_quantiles       = gi(@"num_quantiles", 21);

        for (NSString* key in t) {
            offsets[std::string([key UTF8String])] = (NSUInteger)[t[key] unsignedLongLongValue];
        }
        return true;
    }
}

static inline MPSMatrix* wrap_mps_buf(id<MTLBuffer> buf, NSUInteger offset, int rows, int cols, MPSDataType dt) {
    NSUInteger rb = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)cols dataType:dt];
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows
                                                                   columns:(NSUInteger)cols
                                                                  rowBytes:rb
                                                                  dataType:dt];
    return [[MPSMatrix alloc] initWithBuffer:buf offset:offset descriptor:d];
}

struct Chronos2Engine : tfmetal::Room {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::ReluLayers relu; // the feed-forward layers

    ~Chronos2Engine() { m4.destroy(); }
    tfmetal::MappedWeights weights;
    TFChronos2Config cfg;
    std::unordered_map<std::string, NSUInteger> offsets;

    NSUInteger rope_inv_freq = 0, reg_token = 0;
    NSUInteger in_hid_w = 0, in_hid_b = 0, in_out_w = 0, in_res_w = 0, in_comb_b = 0;
    NSUInteger final_ln_w = 0;
    NSUInteger out_hid_w = 0, out_hid_b = 0, out_out_w = 0, out_res_w = 0, out_comb_b = 0;
    std::vector<BlockOffs> blocks;

    // Pre-wrapped static FP16 weight MPSMatrix objects
    MPSMatrix* m_in_hid_w = nil;
    MPSMatrix* m_in_out_w = nil;
    MPSMatrix* m_in_res_w = nil;
    MPSMatrix* m_out_hid_w = nil;
    MPSMatrix* m_out_out_w = nil;
    MPSMatrix* m_out_res_w = nil;
    std::vector<MPSMatrix*> m_t_qkv_w, m_t_o_w, m_g_qkv_w, m_g_o_w, m_g_vo_w, m_ff_wi_w, m_ff_wo_w;

    std::unordered_map<MpsMmKey, MPSMatrixMultiplication*, MpsMmHash> mps_mm_cache;

    // Pipelines
    id<MTLComputePipelineState> pso_prep = nil;
    id<MTLComputePipelineState> pso_bias_relu = nil;
    id<MTLComputePipelineState> pso_relu = nil;
    id<MTLComputePipelineState> pso_seq_asm_rms = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_res_add_rmsnorm = nil;
    id<MTLComputePipelineState> pso_rope = nil;
    id<MTLComputePipelineState> pso_time_attn = nil;
    id<MTLComputePipelineState> pso_group_attn = nil;
    id<MTLComputePipelineState> pso_last_rows_add_rmsnorm = nil;
    id<MTLComputePipelineState> pso_unscale = nil;

    // Reusable Shared I/O buffers
    size_t cap_ctx_bytes = 0, cap_fut_bytes = 0, cap_out_bytes = 0, cap_grp_bytes = 0;
    id<MTLBuffer> b_ctx_in = nil;
    id<MTLBuffer> b_fut_in = nil;
    id<MTLBuffer> b_grp_start = nil;
    id<MTLBuffer> b_grp_len = nil;
    id<MTLBuffer> b_grp_members = nil;
    id<MTLBuffer> b_out_shared = nil;

    // Reusable Private GPU scratch buffers
    int cap_B = 0, cap_S = 0, cap_Nfut = 0;
    id<MTLBuffer> b_patches = nil;     // Private fp16 [B*(N_ctx+N_fut), 3*P]
    id<MTLBuffer> b_patch_emb = nil;   // Private fp32 [B*(N_ctx+N_fut), D]
    id<MTLBuffer> b_attn_mask = nil;   // Private uchar [B*S]
    id<MTLBuffer> b_loc_scale = nil;   // Private float2 [B]
    id<MTLBuffer> b_res = nil;         // Private fp32 [B*S, D]
    id<MTLBuffer> b_xnorm = nil;       // Private fp16 [B*S, D]
    id<MTLBuffer> b_qkv = nil;         // Private fp16 [B*S, 3*D]
    id<MTLBuffer> b_attn = nil;        // Private fp16 [B*S, D]
    id<MTLBuffer> b_delta = nil;       // Private fp16 [B*S, D] (pure FP16 GEMM output before fused fp32 residual add!)
    id<MTLBuffer> b_mlp = nil;         // Private fp16 [B*S, d_ff]
    id<MTLBuffer> b_qraw = nil;        // Private fp32 [B*N_fut, Q*P]

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    MPSMatrix* wrap_w(NSUInteger offset, int rows, int cols) {
        return wrap_mps_buf(weights.buf, offset, rows, cols, MPSDataTypeFloat16);
    }

    // After a call that failed, the next one makes its buffers again.
    int failed(int code) {
        cap_ctx_bytes = cap_fut_bytes = cap_grp_bytes = cap_out_bytes = 0;
        cap_B = cap_S = cap_Nfut = 0;
        drop({ &b_ctx_in, &b_fut_in, &b_grp_start, &b_grp_len, &b_grp_members, &b_out_shared, &b_patches, &b_patch_emb, &b_attn_mask,
               &b_loc_scale, &b_res, &b_xnorm, &b_qkv, &b_attn, &b_delta, &b_mlp, &b_qraw });
        return code;
    }

    void ensure_shared(id<MTLBuffer> __strong & buf, size_t& cap, size_t bytes) {
        size_t need = std::max<size_t>(bytes, 4096);
        if (need > cap) {
            buf = kept([ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared]);
            cap = need;
        }
    }

    void ensure_grp_bufs(int B) {
        size_t need = std::max<size_t>((size_t)B * sizeof(int), 4096);
        if (need > cap_grp_bytes) {
            b_grp_start   = kept([ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared]);
            b_grp_len     = kept([ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared]);
            b_grp_members = kept([ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared]);
            cap_grp_bytes = need;
        }
    }

    void ensure_workspace(int B, int S, int N_fut) {
        if (B <= cap_B && S <= cap_S && N_fut <= cap_Nfut) return;
        int nB = std::max(B, cap_B);
        int nS = std::max(S, cap_S);
        int nNf = std::max(N_fut, cap_Nfut);
        size_t nM = (size_t)nB * (size_t)nS;
        int D = cfg.d_model;
        int P = cfg.patch_size;
        int out_dim = cfg.num_quantiles * P;

        b_patches   = kept([ctx.device newBufferWithLength:nM * (3 * P) * 2 options:MTLResourceStorageModePrivate]);
        b_patch_emb = kept([ctx.device newBufferWithLength:nM * D * 4 options:MTLResourceStorageModePrivate]);
        b_attn_mask = kept([ctx.device newBufferWithLength:std::max<size_t>(nM, 4096) options:MTLResourceStorageModePrivate]);
        b_loc_scale = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * 8, 4096) options:MTLResourceStorageModePrivate]);
        b_res       = kept([ctx.device newBufferWithLength:nM * D * 4 options:MTLResourceStorageModePrivate]);
        b_xnorm     = kept([ctx.device newBufferWithLength:nM * D * 2 options:MTLResourceStorageModePrivate]);
        b_qkv       = kept([ctx.device newBufferWithLength:nM * 3 * D * 2 options:MTLResourceStorageModePrivate]);
        b_attn      = kept([ctx.device newBufferWithLength:nM * D * 2 options:MTLResourceStorageModePrivate]);
        b_delta     = kept([ctx.device newBufferWithLength:nM * D * 2 options:MTLResourceStorageModePrivate]);
        b_mlp       = kept([ctx.device newBufferWithLength:nM * cfg.d_ff * 2 options:MTLResourceStorageModePrivate]);
        b_qraw      = kept([ctx.device newBufferWithLength:(size_t)nB * nNf * out_dim * 4 options:MTLResourceStorageModePrivate]);

        cap_B = nB; cap_S = nS; cap_Nfut = nNf;
    }

    bool encode_matmul(
        id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> __strong& active,
        id<MTLBuffer> bA, NSUInteger a_off, int M, int K, MPSDataType dtA,
        MPSMatrix* mW, int N,
        id<MTLBuffer> bC, NSUInteger c_off, MPSDataType dtC,
        double alpha = 1.0, double beta = 0.0, bool relu = false)
    {
        if (m4.ready && (M >= 4 || K % 128 == 0) &&  // the kernel for one to three rows needs whole blocks of K
            dtA == MPSDataTypeFloat16 &&
            mW.rowBytes == (NSUInteger)K * sizeof(uint16_t) &&
            [MPSMatrixDescriptor rowBytesForColumns:K dataType:dtA] == (NSUInteger)K * sizeof(uint16_t) &&
            [MPSMatrixDescriptor rowBytesForColumns:N dataType:dtC] ==
                (NSUInteger)N * (dtC == MPSDataTypeFloat32 ? 4 : 2)) {
            const auto epi = beta == 1.0 ? tfmetal::M4_EPI_RESIDUAL
                           : relu ? tfmetal::M4_EPI_RELU
                           : dtC == MPSDataTypeFloat32 ? tfmetal::M4_EPI_FLOAT : tfmetal::M4_EPI_STORE;
            if (!active) active = [cb computeCommandEncoder];
            if (m4.encode(active, bA, a_off, mW.data, mW.offset, nil, 0, false, bC, c_off,
                          M, N, K, epi, (float)alpha)) return relu;
        }
        [active endEncoding];
        active = nil;
        MPSMatrix* mA = wrap_mps_buf(bA, a_off, M, K, dtA);
        MPSMatrix* mC = wrap_mps_buf(bC, c_off, M, N, dtC);
        MpsMmKey key { M, N, K, (beta > 0.5) ? 1 : 0 };
        MPSMatrixMultiplication* mm = nil;
        auto it = mps_mm_cache.find(key);
        if (it != mps_mm_cache.end()) {
            mm = it->second;
        } else {
            mm = [[MPSMatrixMultiplication alloc]
                initWithDevice:ctx.device
                 transposeLeft:NO
                transposeRight:YES
                    resultRows:(NSUInteger)M
                 resultColumns:(NSUInteger)N
               interiorColumns:(NSUInteger)K
                         alpha:alpha
                          beta:beta];
            mps_mm_cache[key] = mm;
        }
        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mW resultMatrix:mC];
        return false;
    }

    void encode_res_add_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> residual, id<MTLBuffer> bDelta, NSUInteger w_off, int M, int D,
                                NSUInteger tpg) {
        RmsNormParams rp { M, D, cfg.ln_eps };
        [enc setComputePipelineState:pso_res_add_rmsnorm];
        [enc setBuffer:residual offset:0 atIndex:0];
        [enc setBuffer:bDelta offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:w_off atIndex:2];
        [enc setBuffer:b_xnorm offset:0 atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    int run_forward(
        const float* ctx_ptr,
        int B, int L_ctx_raw,
        const int32_t* group_ids,
        const float* fut_cov_ptr,
        int L_fut,
        int H,
        int layers_per_commit,
        float* out_quantiles,
        double* out_ms_total)
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (B <= 0 || L_ctx_raw <= 0 || H <= 0) {
            g_last_error = "Invalid Chronos-2 input dimensions (B, L_ctx, H must be > 0)";
            return -1;
        }
        int P = cfg.patch_size;
        int L_ctx = std::min(L_ctx_raw, cfg.context_length);
        int N_ctx = (L_ctx + P - 1) / P;
        int N_fut = (H + P - 1) / P;
        int S = N_ctx + cfg.use_reg_token + N_fut;

        // Check whether all series are in singleton groups (no cross-series mixing)
        bool all_singleton = true;
        if (group_ids != nullptr && B > 1) {
            std::unordered_map<int32_t, int> seen;
            seen.reserve((size_t)B * 2);
            for (int b = 0; b < B; ++b) {
                if (++seen[group_ids[b]] > 1) {
                    all_singleton = false;
                    break;
                }
            }
        }

        // Interactive 60 Hz UI guardrail (lpc == -2):
        // Automatically micro-batch large batches when series are singleton groups so every GPU slice < 2 ms!
        if (layers_per_commit == -2 && B > 1 && all_singleton) {
            double per_series_work = (double)S * (double)cfg.d_model;
            int sub_B = std::max(1, (int)(260000.0 / std::max(per_series_work, 1.0)));
            if (sub_B < B) {
                int Q = cfg.num_quantiles;
                for (int b0 = 0; b0 < B; b0 += sub_B) {
                    int cb_n = std::min(sub_B, B - b0);
                    const float* c_sub = ctx_ptr + (size_t)b0 * L_ctx_raw;
                    const float* f_sub = fut_cov_ptr ? (fut_cov_ptr + (size_t)b0 * L_fut) : nullptr;
                    float* o_sub = out_quantiles + (size_t)b0 * Q * H;
                    int rc = run_forward_chunk(c_sub, cb_n, L_ctx_raw, nullptr, true, f_sub, L_fut, H, layers_per_commit, o_sub);
                    if (rc != 0) return rc;
                }
                if (out_ms_total) {
                    *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
                }
                return 0;
            }
        }

        int rc = run_forward_chunk(ctx_ptr, B, L_ctx_raw, group_ids, all_singleton, fut_cov_ptr, L_fut, H, layers_per_commit, out_quantiles);
        if (rc == 0 && out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
        }
        return rc;
    }

    int run_forward_chunk(
        const float* ctx_ptr,
        int B, int L_ctx_raw,
        const int32_t* group_ids,
        bool all_singleton,
        const float* fut_cov_ptr,
        int L_fut,
        int H,
        int layers_per_commit,
        float* out_quantiles)
    {
        @autoreleasepool {
            int P = cfg.patch_size;
            int D = cfg.d_model;
            int Q = cfg.num_quantiles;
            int L_ctx = std::min(L_ctx_raw, cfg.context_length);
            int ctx_tail_off = L_ctx_raw - L_ctx;
            int N_ctx = (L_ctx + P - 1) / P;
            int N_fut = (H + P - 1) / P;
            int S = N_ctx + cfg.use_reg_token + N_fut;
            int M = B * S;
            int M_p = B * (N_ctx + N_fut);
            int M_out = B * N_fut;
            int in_dim = 3 * P;
            int out_dim = Q * P;

            size_t ctx_bytes = (size_t)B * (size_t)L_ctx * sizeof(float);
            bool has_fut = (fut_cov_ptr != nullptr && L_fut > 0);
            int L_fut_eff = has_fut ? std::min(L_fut, N_fut * P) : 0;
            size_t out_bytes = (size_t)B * (size_t)Q * (size_t)H * sizeof(float);
            ensure_shared(b_ctx_in, cap_ctx_bytes, ctx_bytes);
            ensure_shared(b_fut_in, cap_fut_bytes, has_fut ? (size_t)B * L_fut_eff * sizeof(float) : 4096);
            if (!all_singleton) ensure_grp_bufs(B);
            ensure_workspace(B, S, N_fut);
            ensure_shared(b_out_shared, cap_out_bytes, out_bytes);
            if (!has_room(g_last_error)) return failed(-1);

            // 1. Copy context (truncated to last context_length) into Shared buffer
            float* ctx_dst = (float*)[b_ctx_in contents];
            if (ctx_tail_off == 0) {
                std::memcpy(ctx_dst, ctx_ptr, ctx_bytes);
            } else {
                for (int b = 0; b < B; ++b) {
                    std::memcpy(ctx_dst + (size_t)b * L_ctx,
                                ctx_ptr + (size_t)b * L_ctx_raw + ctx_tail_off,
                                (size_t)L_ctx * sizeof(float));
                }
            }

            // Copy optional future_covariates
            if (has_fut) {
                float* fdst = (float*)[b_fut_in contents];
                if (L_fut_eff == L_fut) {
                    std::memcpy(fdst, fut_cov_ptr, (size_t)B * L_fut_eff * sizeof(float));
                } else {
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(fdst + (size_t)b * L_fut_eff,
                                    fut_cov_ptr + (size_t)b * L_fut,
                                    (size_t)L_fut_eff * sizeof(float));
                    }
                }
            }

            // Build compact group CSR for GroupSelfAttention when !all_singleton
            if (!all_singleton) {
                std::unordered_map<int32_t, std::vector<int>> buckets;
                for (int b = 0; b < B; ++b) {
                    int32_t g = group_ids ? group_ids[b] : b;
                    buckets[g].push_back(b);
                }
                int* gs = (int*)[b_grp_start contents];
                int* gl = (int*)[b_grp_len contents];
                int* gm = (int*)[b_grp_members contents];
                int cur = 0;
                for (auto& kv : buckets) {
                    int start = cur;
                    int len = (int)kv.second.size();
                    for (int idx : kv.second) {
                        gm[cur++] = idx;
                        gs[idx] = start;
                        gl[idx] = len;
                    }
                }
            }

            // Command buffer management for 60 Hz UI guardrail
            if (layers_per_commit == -1) layers_per_commit = tfmetal::layers_per_commit((double)B * S * D * (8.0 * D + 2.0 * cfg.d_ff + 2.0 * S), cfg.num_layers);
            bool split_half = (layers_per_commit == -2);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLCommandBuffer> prev_cb = nil;
            std::vector<id<MTLCommandBuffer>> sent_cbs;  // checked after the final wait (serial queue)
            id<MTLComputeCommandEncoder> active = nil;
            auto compute = [&]() {
                if (!active) active = [cb computeCommandEncoder];
                return active;
            };
            auto end_compute = [&]() {
                [active endEncoding];
                active = nil;
            };
            auto flush_cb = [&]() {
                end_compute();
                if (split_half && prev_cb) {
                    tfmetal::wait_until_done(prev_cb);
                    prev_cb = nil;
                }
                sent_cbs.push_back(cb);
                [cb commit];
                if (split_half) prev_cb = cb;
                cb = [ctx.queue commandBuffer];
            };

            NSUInteger rms_tpg = (D >= 768) ? 128 : 64;

            // -----------------------------------------------------------------
            // Stage 1: InstanceNorm + Patchify + Input ResidualBlock + SeqAsm + L0 RMSNorm
            // -----------------------------------------------------------------
            {
                id<MTLComputeCommandEncoder> enc = compute();
                ChronosPrepParams pp {
                    B, L_ctx, N_ctx, N_fut, L_fut_eff, P, S,
                    cfg.use_arcsinh, cfg.use_reg_token, has_fut ? 1 : 0,
                    (float)cfg.time_encoding_scale, 1e-5f
                };
                [enc setComputePipelineState:pso_prep];
                [enc setBuffer:b_ctx_in offset:0 atIndex:0];
                [enc setBuffer:b_fut_in offset:0 atIndex:1];
                [enc setBuffer:b_patches offset:0 atIndex:2];
                [enc setBuffer:b_attn_mask offset:0 atIndex:3];
                [enc setBuffer:b_loc_scale offset:0 atIndex:4];
                [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (!m4.ready) end_compute();
            }

            // Input ResidualBlock:
            //   hid = ReLU(patches @ in_hid_w^T + in_hid_b)  [M_p, d_ff] fp16 (stored in b_mlp)
            //   patch_emb = patches @ in_res_w^T + hid @ in_out_w^T  [M_p, D] fp32
            encode_matmul(cb, active, b_patches, 0, M_p, in_dim, MPSDataTypeFloat16,
                          m_in_hid_w, cfg.d_ff, b_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0);
            {
                id<MTLComputeCommandEncoder> enc = compute();
                ElemParams ep { M_p, cfg.d_ff };
                [enc setComputePipelineState:pso_bias_relu];
                [enc setBuffer:b_mlp offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:in_hid_b atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.d_ff / 4), (NSUInteger)M_p, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                if (!m4.ready) end_compute();
            }
            encode_matmul(cb, active, b_patches, 0, M_p, in_dim, MPSDataTypeFloat16,
                          m_in_res_w, D, b_patch_emb, 0, MPSDataTypeFloat32, 1.0, 0.0);
            encode_matmul(cb, active, b_mlp, 0, M_p, cfg.d_ff, MPSDataTypeFloat16,
                          m_in_out_w, D, b_patch_emb, 0, MPSDataTypeFloat32, 1.0, 1.0);

            // Assemble [ctx_emb, reg_token, fut_emb] + in_comb_b -> b_res (fp32) & L0 t_ln -> b_xnorm (fp16)
            {
                id<MTLComputeCommandEncoder> enc = compute();
                SeqAsmParams sap { B, N_ctx, N_fut, S, D, cfg.use_reg_token, cfg.ln_eps };
                [enc setComputePipelineState:pso_seq_asm_rms];
                [enc setBuffer:b_patch_emb offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:in_comb_b atIndex:1];
                [enc setBuffer:weights.buf offset:reg_token atIndex:2];
                [enc setBuffer:weights.buf offset:blocks[0].t_ln_w atIndex:3];
                [enc setBuffer:b_res offset:0 atIndex:4];
                [enc setBuffer:b_xnorm offset:0 atIndex:5];
                [enc setBytes:&sap length:sizeof(sap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(rms_tpg, 1, 1)];
                if (!m4.ready) end_compute();
            }
            if (split_half) flush_cb();

            // -----------------------------------------------------------------
            // Stage 2: L Chronos-2 Encoder Blocks (TimeAttn + GroupAttn + FFN)
            // -----------------------------------------------------------------
            // Only the last N_fut positions are read at the end. In the last block the others matter as keys and values of the time
            // attention and nowhere else, so everything after that works on N_fut positions per series, with a residual of their own.
            id<MTLBuffer> residual = b_res;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const BlockOffs& bo = blocks[l];
                const bool last = l + 1 == cfg.num_layers;
                const int rows = last ? N_fut : S, M_l = B * rows;

                // 2.1 TimeSelfAttention: QKV GEMM + RoPE + FlashAttn2 + O GEMM (beta=1 into b_res!)
                encode_matmul(cb, active, b_xnorm, 0, M, D, MPSDataTypeFloat16,
                              m_t_qkv_w[l], 3 * D, b_qkv, 0, MPSDataTypeFloat16, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = compute();
                    RopeParams rp { B, S, cfg.num_heads, cfg.d_kv };
                    [enc setComputePipelineState:pso_rope];
                    [enc setBuffer:b_qkv offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:rope_inv_freq atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.d_kv / 2), (NSUInteger)cfg.num_heads, (NSUInteger)M)
                   threadsPerThreadgroup:MTLSizeMake((NSUInteger)(cfg.d_kv / 2), (NSUInteger)std::min(4, cfg.num_heads), 1)];

                    TimeAttnParams tap { B, S, cfg.num_heads, cfg.d_kv, S - rows, rows };
                    [enc setComputePipelineState:pso_time_attn];
                    [enc setBuffer:b_qkv offset:0 atIndex:0];
                    [enc setBuffer:b_attn_mask offset:0 atIndex:1];
                    [enc setBuffer:b_attn offset:0 atIndex:2];
                    [enc setBytes:&tap length:sizeof(tap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 31) / 32), (NSUInteger)cfg.num_heads, (NSUInteger)B)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (!m4.ready) end_compute();
                }
                // Pure FP16->FP16 O GEMM (fastest Apple Silicon AMX path!) + fused fp32 res add + g_ln!
                encode_matmul(cb, active, b_attn, 0, M_l, D, MPSDataTypeFloat16,
                              m_t_o_w[l], D, b_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);

                // 2.2 GroupSelfAttention
                {
                    id<MTLComputeCommandEncoder> enc = compute();
                    if (last) {
                        LastRowsParams lp { S, rows, D, cfg.ln_eps };
                        [enc setComputePipelineState:pso_last_rows_add_rmsnorm];
                        [enc setBuffer:residual offset:0 atIndex:0];
                        [enc setBuffer:b_delta offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:bo.g_ln_w atIndex:2];
                        [enc setBuffer:b_xnorm offset:0 atIndex:3];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                        residual = b_patch_emb;  // free since the first norm, and at least M_out rows long
                        [enc setBuffer:residual offset:0 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M_l, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(rms_tpg, 1, 1)];
                    } else {
                        encode_res_add_rmsnorm(enc, residual, b_delta, bo.g_ln_w, M_l, D, rms_tpg);
                    }
                    if (!m4.ready) end_compute();
                }
                if (split_half) flush_cb();

                if (all_singleton) {
                    // Exact singleton-group fast path: pure FP16->FP16 GEMM + fused res add + ff_ln!
                    encode_matmul(cb, active, b_xnorm, 0, M_l, D, MPSDataTypeFloat16,
                                  m_g_vo_w[l], D, b_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                } else {
                    encode_matmul(cb, active, b_xnorm, 0, M_l, D, MPSDataTypeFloat16,
                                  m_g_qkv_w[l], 3 * D, b_qkv, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    {
                        id<MTLComputeCommandEncoder> enc = compute();
                        TimeAttnParams gap { B, S, cfg.num_heads, cfg.d_kv, S - rows, rows };
                        [enc setComputePipelineState:pso_group_attn];
                        [enc setBuffer:b_qkv offset:0 atIndex:0];
                        [enc setBuffer:b_attn_mask offset:0 atIndex:1];
                        [enc setBuffer:b_grp_start offset:0 atIndex:2];
                        [enc setBuffer:b_grp_len offset:0 atIndex:3];
                        [enc setBuffer:b_grp_members offset:0 atIndex:4];
                        [enc setBuffer:b_attn offset:0 atIndex:5];
                        [enc setBytes:&gap length:sizeof(gap) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 3) / 4), (NSUInteger)cfg.num_heads, (NSUInteger)B)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        if (!m4.ready) end_compute();
                    }
                    encode_matmul(cb, active, b_attn, 0, M_l, D, MPSDataTypeFloat16,
                                  m_g_o_w[l], D, b_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                }

                // 2.3 FeedForward: fused res add + RMSNorm + WI + ReLU + WO (pure FP16!)
                {
                    id<MTLComputeCommandEncoder> enc = compute();
                    encode_res_add_rmsnorm(enc, residual, b_delta, bo.ff_ln_w, M_l, D, rms_tpg);
                    if (!m4.ready) end_compute();
                }
                if (!relu.encode(compute(), m4, l, b_xnorm, M_l, b_mlp, b_delta, false)) {
                    if (!encode_matmul(cb, active, b_xnorm, 0, M_l, D, MPSDataTypeFloat16,
                                  m_ff_wi_w[l], cfg.d_ff, b_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0, true)) {
                        id<MTLComputeCommandEncoder> enc = compute();
                        ElemParams ep { M_l, cfg.d_ff };
                        [enc setComputePipelineState:pso_relu];
                        [enc setBuffer:b_mlp offset:0 atIndex:0];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.d_ff / 4), (NSUInteger)M_l, 1)
                       threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        if (!m4.ready) end_compute();
                    }
                    encode_matmul(cb, active, b_mlp, 0, M_l, cfg.d_ff, MPSDataTypeFloat16,
                                  m_ff_wo_w[l], D, b_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                }

                // Prep next layer's TimeSelfAttention RMSNorm, or the final one (fused with WO residual add!)
                {
                    id<MTLComputeCommandEncoder> enc = compute();
                    encode_res_add_rmsnorm(enc, residual, b_delta, last ? final_ln_w : blocks[l + 1].t_ln_w, M_l, D, rms_tpg);
                    if (!m4.ready) end_compute();
                }

                if (split_half || (layers_per_commit > 0 && ((l + 1) % layers_per_commit) == 0)) {
                    flush_cb();
                }
            }

            // -----------------------------------------------------------------
            // Stage 3: Output ResidualBlock + Unscale
            // -----------------------------------------------------------------
            encode_matmul(cb, active, b_xnorm, 0, M_out, D, MPSDataTypeFloat16,
                          m_out_hid_w, cfg.d_ff, b_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0);
            {
                id<MTLComputeCommandEncoder> enc = compute();
                ElemParams ep { M_out, cfg.d_ff };
                [enc setComputePipelineState:pso_bias_relu];
                [enc setBuffer:b_mlp offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:out_hid_b atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.d_ff / 4), (NSUInteger)M_out, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                if (!m4.ready) end_compute();
            }
            encode_matmul(cb, active, b_xnorm, 0, M_out, D, MPSDataTypeFloat16,
                          m_out_res_w, out_dim, b_qraw, 0, MPSDataTypeFloat32, 1.0, 0.0);
            encode_matmul(cb, active, b_mlp, 0, M_out, cfg.d_ff, MPSDataTypeFloat16,
                          m_out_out_w, out_dim, b_qraw, 0, MPSDataTypeFloat32, 1.0, 1.0);

            {
                id<MTLComputeCommandEncoder> enc = compute();
                UnscaleParams up { B, N_fut, Q, P, H, cfg.use_arcsinh };
                [enc setComputePipelineState:pso_unscale];
                [enc setBuffer:b_qraw offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:out_comb_b atIndex:1];
                [enc setBuffer:b_loc_scale offset:0 atIndex:2];
                [enc setBuffer:b_out_shared offset:0 atIndex:3];
                [enc setBytes:&up length:sizeof(up) atIndex:4];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)H, (NSUInteger)Q, (NSUInteger)B)
               threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(32, H), (NSUInteger)std::min(8, Q), 1)];
                if (!m4.ready) end_compute();
            }

            if (split_half && prev_cb) {
                tfmetal::wait_until_done(prev_cb);
                prev_cb = nil;
            }
            end_compute();
            [cb commit];
            tfmetal::wait_until_done(cb);

            if ([cb status] == MTLCommandBufferStatusError) {
                NSError* err = [cb error];
                g_last_error = err ? std::string([[err localizedDescription] UTF8String]) : "Metal command buffer error";
                return failed(-2);
            }
            for (id<MTLCommandBuffer> s : sent_cbs)
                if (tfmetal::cb_failed(s, g_last_error)) return failed(-2);

            if (out_quantiles) {
                std::memcpy(out_quantiles, [b_out_shared contents], out_bytes);
            }
            return 0;
        }
    }
};

} // namespace

extern "C" {

const char* tf_chronos2_last_error() {
    return g_last_error.c_str();
}

void tf_chronos2_destroy(void* handle);
void* tf_chronos2_create(const char* common_msl_path, const char* chronos2_msl_path, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path passed to tf_chronos2_create";
            return nullptr;
        }
        (void)common_msl_path;
        std::string p_msl = tfmetal::resolve_shader_path(chronos2_msl_path, "tf_chronos2.metal", "chronos2");
        std::string msl = read_text_file(p_msl.c_str());
        if (msl.empty()) {
            g_last_error = "Failed to read MSL file: " + p_msl;
            return nullptr;
        }

        if (!tfmetal::add_shaders(msl, {"tf_metal_blocks.metal", "tf_metal_step.metal", "tf_metal_relu.metal"}, g_last_error)) return nullptr;
        auto* eng = new Chronos2Engine();
        std::string json_path = std::string(tfw_path) + ".json";
        if (!parse_tfw_json(json_path, eng->cfg, eng->offsets, g_last_error)) {
            delete eng;
            return nullptr;
        }
        if (eng->cfg.d_kv != 64) {
            g_last_error = "Chronos-2 engine currently requires d_kv == 64";
            delete eng;
            return nullptr;
        }

        char archive_buf[64];
        snprintf(archive_buf, sizeof(archive_buf), "chronos2_%016llx.metallib",
                 (unsigned long long)fnv1a64(msl));
        if (!tfmetal::init_context(eng->ctx, msl, tfmetal::archive_cache_path(archive_buf))) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }
        eng->m4.init(eng->ctx);
        if (!tfmetal::mmap_weights(eng->ctx, tfw_path, eng->weights)) {
            g_last_error = eng->ctx.last_error;
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }

        // Compile PSOs
        eng->pso_prep        = tfmetal::make_pipeline(eng->ctx, @"chronos_instance_norm_patch_f16");
        eng->pso_bias_relu   = tfmetal::make_pipeline(eng->ctx, @"chronos_bias_relu_f16");
        eng->pso_relu        = tfmetal::make_pipeline(eng->ctx, @"chronos_relu_f16");
        eng->pso_seq_asm_rms = tfmetal::make_pipeline(eng->ctx, @"chronos_assemble_seq_rmsnorm_f16");
        eng->pso_rmsnorm         = tfmetal::make_pipeline(eng->ctx, @"chronos_rmsnorm_f32_to_f16");
        eng->pso_res_add_rmsnorm = tfmetal::make_pipeline(eng->ctx, @"chronos_res_add_rmsnorm_f16");
        eng->pso_rope            = tfmetal::make_pipeline(eng->ctx, @"chronos_rope_qkv_inplace_f16");
        eng->pso_time_attn       = tfmetal::make_pipeline(eng->ctx, @"chronos_time_flash_attn2_hd64");
        eng->pso_group_attn      = tfmetal::make_pipeline(eng->ctx, @"chronos_group_attn_hd64");
        eng->pso_last_rows_add_rmsnorm = tfmetal::make_pipeline(eng->ctx, @"chronos_last_rows_add_rmsnorm_f16");
        eng->pso_unscale         = tfmetal::make_pipeline(eng->ctx, @"chronos_unscale_rearrange_f32");

        if (!eng->pso_prep || !eng->pso_bias_relu || !eng->pso_relu || !eng->pso_seq_asm_rms ||
            !eng->pso_rmsnorm || !eng->pso_res_add_rmsnorm || !eng->pso_rope || !eng->pso_time_attn ||
            !eng->pso_group_attn || !eng->pso_last_rows_add_rmsnorm || !eng->pso_unscale) {
            g_last_error = eng->ctx.last_error;
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        tfmetal::save_archive(eng->ctx);

        // Bind static weight offsets & pre-wrap MPSMatrix weights
        const auto& c = eng->cfg;
        int D = c.d_model;
        int in_dim = 3 * c.patch_size;
        int out_dim = c.num_quantiles * c.patch_size;

        eng->rope_inv_freq = eng->off("rope_inv_freq");
        eng->reg_token     = eng->off("reg_token");
        eng->in_hid_w      = eng->off("in_hid_w");
        eng->in_hid_b      = eng->off("in_hid_b");
        eng->in_out_w      = eng->off("in_out_w");
        eng->in_res_w      = eng->off("in_res_w");
        eng->in_comb_b     = eng->off("in_comb_b");
        eng->final_ln_w    = eng->off("final_ln_w");
        eng->out_hid_w     = eng->off("out_hid_w");
        eng->out_hid_b     = eng->off("out_hid_b");
        eng->out_out_w     = eng->off("out_out_w");
        eng->out_res_w     = eng->off("out_res_w");
        eng->out_comb_b    = eng->off("out_comb_b");

        eng->m_in_hid_w  = eng->wrap_w(eng->in_hid_w, c.d_ff, in_dim);
        eng->m_in_out_w  = eng->wrap_w(eng->in_out_w, D, c.d_ff);
        eng->m_in_res_w  = eng->wrap_w(eng->in_res_w, D, in_dim);
        eng->m_out_hid_w = eng->wrap_w(eng->out_hid_w, c.d_ff, D);
        eng->m_out_out_w = eng->wrap_w(eng->out_out_w, out_dim, c.d_ff);
        eng->m_out_res_w = eng->wrap_w(eng->out_res_w, out_dim, D);

        eng->blocks.resize(c.num_layers);
        eng->m_t_qkv_w.resize(c.num_layers);
        eng->m_t_o_w.resize(c.num_layers);
        eng->m_g_qkv_w.resize(c.num_layers);
        eng->m_g_o_w.resize(c.num_layers);
        eng->m_g_vo_w.resize(c.num_layers);
        eng->m_ff_wi_w.resize(c.num_layers);
        eng->m_ff_wo_w.resize(c.num_layers);

        for (int i = 0; i < c.num_layers; ++i) {
            std::string p = "l" + std::to_string(i) + ".";
            BlockOffs& bo = eng->blocks[i];
            bo.t_ln_w  = eng->off(p + "t_ln_w");
            bo.t_qkv_w = eng->off(p + "t_qkv_w");
            bo.t_o_w   = eng->off(p + "t_o_w");
            bo.g_ln_w  = eng->off(p + "g_ln_w");
            bo.g_qkv_w = eng->off(p + "g_qkv_w");
            bo.g_o_w   = eng->off(p + "g_o_w");
            bo.g_vo_w  = eng->off(p + "g_vo_w");
            bo.ff_ln_w = eng->off(p + "ff_ln_w");
            bo.ff_wi_w = eng->off(p + "ff_wi_w");
            bo.ff_wo_w = eng->off(p + "ff_wo_w");

            eng->m_t_qkv_w[i] = eng->wrap_w(bo.t_qkv_w, 3 * D, D);
            eng->m_t_o_w[i]   = eng->wrap_w(bo.t_o_w, D, D);
            eng->m_g_qkv_w[i] = eng->wrap_w(bo.g_qkv_w, 3 * D, D);
            eng->m_g_o_w[i]   = eng->wrap_w(bo.g_o_w, D, D);
            eng->m_g_vo_w[i]  = eng->wrap_w(bo.g_vo_w, D, D);
            eng->m_ff_wi_w[i] = eng->wrap_w(bo.ff_wi_w, c.d_ff, D);
            eng->m_ff_wo_w[i] = eng->wrap_w(bo.ff_wo_w, D, c.d_ff);
        }

        if (!eng->missing_key.empty()) {

            g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;

            tf_chronos2_destroy(eng);

            return nullptr;

        }

        std::vector<tfmetal::ReluLayers::Layer> ffn;
        for (const BlockOffs& bo : eng->blocks) ffn.push_back({ bo.ff_wi_w, bo.ff_wo_w, false });
        eng->relu.init(eng->ctx, eng->weights.buf, ffn, c.d_ff, D);
        return eng;
    }
}

void tf_chronos2_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = static_cast<Chronos2Engine*>(handle);
        eng->mps_mm_cache.clear();
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

int tf_chronos2_get_info(
    void* handle,
    int* d_model, int* num_layers, int* num_heads, int* head_dim,
    int* patch_size, int* num_quantiles, int* context_length, int* max_output_patches)
{
    if (!handle) return -1;
    auto* eng = static_cast<Chronos2Engine*>(handle);
    if (d_model)            *d_model            = eng->cfg.d_model;
    if (num_layers)         *num_layers         = eng->cfg.num_layers;
    if (num_heads)          *num_heads          = eng->cfg.num_heads;
    if (head_dim)           *head_dim           = eng->cfg.d_kv;
    if (patch_size)         *patch_size         = eng->cfg.patch_size;
    if (num_quantiles)      *num_quantiles      = eng->cfg.num_quantiles;
    if (context_length)     *context_length     = eng->cfg.context_length;
    if (max_output_patches) *max_output_patches = eng->cfg.max_output_patches;
    return 0;
}

int tf_chronos2_forward_f32(
    void* handle,
    const float* context_f32,
    int B, int L_ctx,
    const int32_t* group_ids_i32,
    const float* future_cov_f32,
    int L_fut,
    int H,
    int layers_per_commit,
    float* out_quantiles_f32,
    double* out_ms_total)
{
    if (!handle || !context_f32 || !out_quantiles_f32) {
        g_last_error = "Null pointer passed to tf_chronos2_forward_f32";
        return -1;
    }
    auto* eng = static_cast<Chronos2Engine*>(handle);
    return eng->run_forward(context_f32, B, L_ctx, group_ids_i32, future_cov_f32, L_fut, H,
                            layers_per_commit, out_quantiles_f32, out_ms_total);
}

} // extern "C"
