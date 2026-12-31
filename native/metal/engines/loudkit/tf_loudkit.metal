// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Apple Silicon LoudKit & Chatterbox specialized kernels.
// Assumes tf_metal_common.metal + tf_metal_conv1d.metal are prepended.
//
// Covers all 3 neural stages on Apple Silicon Metal 3 / Metal 4:
//   - Stage 0: Native Philox-4x32-10 Box-Muller Gaussian field + BF12 pack/unpack
//   - Stage 1: T3 Llama GQA/MHA + Llama-3 RoPE + SwiGLU (FP16 / BF12 / Q8_g32)
//              supporting single, fusion_mtp2 (head2 + exact-GELU fuse), and B=2 CFG
//   - Stage 2a: STRICT FP32 simdgroup_float8x8 RelPos Conformer Encoder + Conv1d
//   - Stage 2b: FP16 1D U-Net Flow Velocity Estimator (<16 KB FA-2, CausalResnet, Mish, exact GELU)
//   - Stage 3: STRICT FP32 HiFT Vocoder (F0, bit-exact 9-harmonic NSF cumsum + Philox,
//              16-pt Hann STFT/iSTFT, FP32 sliding-window dilated Conv1d, Snake, LeakyReLU)

constant float LK_LOG2E     = 1.44269504088896340736f;
constant float LK_TWO_PI    = 6.28318530717958647692f;
constant float LK_HALF_PI   = 1.57079632679489661923f;
constant float LK_NEG_LARGE = -1.0e30f;

// Exact 16-pt periodic Hann window and DFT LUTs (matches torch.hann_window(16))
constant float LK_HANN16[16] = {
    0.000000000f, 0.038060248f, 0.146446615f, 0.308658302f,
    0.500000000f, 0.691341758f, 0.853553414f, 0.961939812f,
    1.000000000f, 0.961939752f, 0.853553295f, 0.691341579f,
    0.500000000f, 0.308658183f, 0.146446496f, 0.038060218f
};
constant float LK_HANN16_SQ[16] = {
    0.000000000f, 0.001448583f, 0.021446612f, 0.095269948f,
    0.250000000f, 0.477953434f, 0.728553414f, 0.925328195f,
    1.000000000f, 0.925328076f, 0.728553236f, 0.477953166f,
    0.250000000f, 0.095269874f, 0.021446576f, 0.001448580f
};
constant float LK_COS16[16] = {
     1.000000000f,  0.923879533f,  0.707106781f,  0.382683432f,
     0.000000000f, -0.382683432f, -0.707106781f, -0.923879533f,
    -1.000000000f, -0.923879533f, -0.707106781f, -0.382683432f,
     0.000000000f,  0.382683432f,  0.707106781f,  0.923879533f
};
constant float LK_SIN16[16] = {
     0.000000000f,  0.382683432f,  0.707106781f,  0.923879533f,
     1.000000000f,  0.923879533f,  0.707106781f,  0.382683432f,
     0.000000000f, -0.382683432f, -0.707106781f, -0.923879533f,
    -1.000000000f, -0.923879533f, -0.707106781f, -0.382683432f
};

template <typename V> // float or float4
inline V lk_gelu_exact(V x) {
    V z = x * 0.70710678118654752440f;
    V a = fabs(z);
    V t = 1.0f / (1.0f + 0.3275911f * a);
    V poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
           + t * (-1.453152027f + t * 1.061405429f))));
    V erf_a = 1.0f - poly * exp(-a * a);
    return 0.5f * x * (1.0f + select(-erf_a, erf_a, z >= 0.0f));
}

inline float lk_mish(float x) {
    float sp = (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log(1.0f + exp(x)));
    return x * tf_tanh(sp);
}

// =========================================================================
// 0. NATIVE PHILOX-4x32-10 + BOX-MULLER GAUSSIAN FIELD & BF12 PACK/UNPACK
// =========================================================================

inline uint4 lk_philox_4x32_10(uint4 c, uint2 k) {
    constexpr uint M0 = 0xD2511F53u;
    constexpr uint M1 = 0xCD9E8D57u;
    constexpr uint W0 = 0x9E3779B9u;
    constexpr uint W1 = 0xBB67AE85u;
    uint c0 = c.x, c1 = c.y, c2 = c.z, c3 = c.w;
    uint k0 = k.x, k1 = k.y;
    _Pragma("unroll")
    for (int r = 0; r < 10; ++r) {
        uint hi0 = mulhi(c0, M0);
        uint lo0 = c0 * M0;
        uint hi1 = mulhi(c2, M1);
        uint lo1 = c2 * M1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return uint4(c0, c1, c2, c3);
}

// High-accuracy FP32 Box-Muller cos-only normal from two uint32 Philox words.
// Exact 32-bit hi/lo split matches FP64 sqrt(-2*log((b1+0.5)/2^32)) * cos(2*pi*(b2+0.5)/2^32) to < 5e-7!
inline float lk_box_muller_cos(uint b1, uint b2) {
    float neg2log;
    if (b1 >= 0xFFFF0000u) {
        float d = (float(0xFFFFFFFFu - b1) + 0.5f) * 2.3283064365386963e-10f;
        neg2log = 2.0f * (d + 0.5f * d * d);
    } else if (b1 < 0x00800000u) {
        float u1 = (float(b1) + 0.5f) * 2.3283064365386963e-10f;
        neg2log = -2.0f * metal::precise::log(u1);
    } else {
        float u_hi = float(b1 >> 8) * 5.9604644775390625e-8f;
        float u_lo = (float(b1 & 0xFFu) + 0.5f) * 2.3283064365386963e-10f;
        neg2log = -2.0f * (metal::precise::log(u_hi) + u_lo / u_hi);
    }
    uint q = b2 >> 30;
    uint rem = b2 & 0x3FFFFFFFu;
    float frac_hi = float(rem >> 10) * 9.5367431640625e-7f;
    float frac_lo = (float(rem & 0x3FFu) + 0.5f) * 9.313225746154785e-10f;
    constexpr float HPI_HI =  1.5707963705062866f;
    constexpr float HPI_LO = -4.3711390001862428e-8f;
    float th_hi = frac_hi * HPI_HI;
    float th_lo = fma(frac_hi, HPI_LO, frac_lo * HPI_HI);
    float c0 = metal::precise::cos(th_hi);
    float s0 = metal::precise::sin(th_hi);
    float c = fma(-s0, th_lo, c0);
    float s = fma( c0, th_lo, s0);
    float cos_val = (q == 0u) ? c : ((q == 1u) ? -s : ((q == 2u) ? -c : s));
    return metal::precise::sqrt(max(neg2log, 0.0f)) * cos_val;
}

struct LkPhiloxParams {
    uint seed_lo;
    uint seed_hi;
    uint stream;
    int rows;
    int cols;
    int transposed; // 0: [rows, cols], 1: [cols, rows]
};

// Grid: (ceil(cols/4), rows, 1), computes 4 normals per thread via 2 Philox calls!
kernel void lk_philox_gaussian_field_f32(
    device float* out [[buffer(0)]],
    constant LkPhiloxParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    int quad = int(gid.x);
    int row = int(gid.y);
    int col0 = quad * 4;
    if (row >= p.rows || col0 >= p.cols) return;

    uint2 key = uint2(p.seed_lo, p.seed_hi);
    uint4 r1 = lk_philox_4x32_10(uint4(uint(quad), uint(row), p.stream, 0u), key);
    uint4 r2 = lk_philox_4x32_10(uint4(uint(quad), uint(row), p.stream + 1u, 0u), key);

    float z0 = lk_box_muller_cos(r1.x, r2.x);
    float z1 = lk_box_muller_cos(r1.y, r2.y);
    float z2 = lk_box_muller_cos(r1.z, r2.z);
    float z3 = lk_box_muller_cos(r1.w, r2.w);

    if (p.transposed == 0) {
        size_t base = (size_t)row * (size_t)p.cols + (size_t)col0;
        out[base + 0] = z0;
        if (col0 + 1 < p.cols) out[base + 1] = z1;
        if (col0 + 2 < p.cols) out[base + 2] = z2;
        if (col0 + 3 < p.cols) out[base + 3] = z3;
    } else {
        out[(size_t)(col0 + 0) * p.rows + row] = z0;
        if (col0 + 1 < p.cols) out[(size_t)(col0 + 1) * p.rows + row] = z1;
        if (col0 + 2 < p.cols) out[(size_t)(col0 + 2) * p.rows + row] = z2;
        if (col0 + 3 < p.cols) out[(size_t)(col0 + 3) * p.rows + row] = z3;
    }
}

// BF12 packer & unpacker (matches tfmetal::pack_bf12_pool ABI byte-for-byte)
struct LkBf12PackParams {
    int N, K, esc_cap, pad0;
};

struct LkBf12RawEsc {
    int row;
    ushort col;
    ushort val_bits;
};

kernel void lk_pack_bf12(
    device const ushort* src      [[buffer(0)]],
    device uchar*        W_hi8    [[buffer(1)]],
    device uchar*        W_lo4    [[buffer(2)]],
    device atomic_uint*  esc_cnt  [[buffer(3)]],
    device LkBf12RawEsc* esc_raw  [[buffer(4)]],
    constant LkBf12PackParams& p  [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int K2 = p.K >> 1;
    uint total = uint(p.N) * uint(K2);
    if (gid >= total) return;

    int row = int(gid) / K2;
    int col0 = (int(gid) - row * K2) << 1;
    ushort2 w = *(device const ushort2*)(src + (size_t)gid * 2);

    uchar hi0, lo0, hi1, lo1;
    {
        uint h32 = uint(w.x);
        uint exp_b = (h32 >> 10) & 0x1Fu;
        uint rb  = 3u + ((h32 >> 3) & 1u);
        uint hr  = (h32 + rb) & ~7u;
        uint hre = (hr >> 10) & 0x1Fu;
        if (exp_b >= 16u || hre >= 16u) {
            uint slot = atomic_fetch_add_explicit(esc_cnt, 1u, memory_order_relaxed);
            if (int(slot) < p.esc_cap) esc_raw[slot] = { row, ushort(col0), w.x };
            hi0 = 0u; lo0 = 0u;
        } else {
            hi0 = uchar(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo0 = uchar((hr >> 3) & 0xFu);
        }
    }
    {
        uint h32 = uint(w.y);
        uint exp_b = (h32 >> 10) & 0x1Fu;
        uint rb  = 3u + ((h32 >> 3) & 1u);
        uint hr  = (h32 + rb) & ~7u;
        uint hre = (hr >> 10) & 0x1Fu;
        if (exp_b >= 16u || hre >= 16u) {
            uint slot = atomic_fetch_add_explicit(esc_cnt, 1u, memory_order_relaxed);
            if (int(slot) < p.esc_cap) esc_raw[slot] = { row, ushort(col0 + 1), w.y };
            hi1 = 0u; lo1 = 0u;
        } else {
            hi1 = uchar(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo1 = uchar((hr >> 3) & 0xFu);
        }
    }
    W_hi8[(size_t)gid * 2 + 0] = hi0;
    W_hi8[(size_t)gid * 2 + 1] = hi1;
    W_lo4[(size_t)gid]         = uchar(lo0 | (lo1 << 4));
}

inline float4 lk_unpack_bf12_x4(uchar4 hi, ushort lo16) {
    ushort4 h    = ushort4(hi);
    ushort4 nib  = ushort4(lo16 & 0xFu, (lo16 >> 4) & 0xFu, (lo16 >> 8) & 0xFu, (lo16 >> 12) & 0xFu);
    ushort4 bits = ((h & 0x80u) << 8) | ((h & 0x7Fu) << 7) | (nib << 3);
    return float4(as_type<half4>(bits));
}

// =========================================================================
// 1. STAGE 1: T3 LLAMA GQA/MHA + ROPE + SWIGLU (PREFILL & DECODE)
// =========================================================================

struct LkRmsNormParams {
    int M;
    int D;
    float eps;
    int out_f32; // 0: write half, 1: write float
};

kernel void lk_t3_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device void* out [[buffer(2)]],
    constant LkRmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device const float* xr = x + (size_t)row * p.D;
    float sum2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        sum2 = fma(v, v, sum2);
    }
    threadgroup float s_sum2[32];
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum2[sg] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint nsg = tpg >> 5;
        for (uint j = 0; j < nsg; ++j) tot += s_sum2[j];
        s_sum2[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_sum2[0];
    if (p.out_f32) {
        device float* yr = ((device float*)out) + (size_t)row * p.D;
        for (int i = int(tid); i < p.D; i += int(tpg)) {
            yr[i] = float(half(xr[i] * inv)) * w[i];
        }
    } else {
        device half* yr = ((device half*)out) + (size_t)row * p.D;
        for (int i = int(tid); i < p.D; i += int(tpg)) {
            yr[i] = half(float(half(xr[i] * inv)) * w[i]);
        }
    }
}

struct LkT3PrefillRopeParams {
    int B;
    int S;
    int pos0;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int max_len;
};

// Splits fused QKV [B, S, (H_q + 2*H_kv)*64] half -> Q [B, H_q, S, 64] half + K/V cache [B, H_kv, max_len, 64] half
// Applies exact FP32 Llama-3 NeoX split-half RoPE!
// Grid: (max(H_q, H_kv), S, B), TG: (32, 1, 1) (each thread handles pair (d, d+32)!)
kernel void lk_t3_prefill_rope_kv_scatter(
    device const half* qkv [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    device half* Q_out [[buffer(2)]],
    device half* K_cache [[buffer(3)]],
    device half* V_cache [[buffer(4)]],
    constant LkT3PrefillRopeParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int s = int(tgid.y);
    int b = int(tgid.z);
    if (s >= p.S || b >= p.B) return;

    int d = int(lane);
    int half_d = p.head_dim >> 1; // 32
    if (d >= half_d) return;

    int q_dim = p.n_heads * p.head_dim;
    int kv_dim = p.n_kv_heads * p.head_dim;
    int row_stride = q_dim + 2 * kv_dim;
    device const half* row = qkv + (size_t)(b * p.S + s) * row_stride;

    int pos = p.pos0 + s;
    float theta = float(pos) * inv_freq[d];
    float c = float(half(cos(theta)));
    float sn = float(half(sin(theta)));

    if (h < p.n_heads) {
        int off = h * p.head_dim;
        float q0 = float(row[off + d]);
        float q1 = float(row[off + d + half_d]);
        size_t q_dst = (((size_t)b * p.n_heads + h) * p.S + s) * p.head_dim;
        Q_out[q_dst + d]          = half(q0 * c - q1 * sn);
        Q_out[q_dst + d + half_d] = half(q1 * c + q0 * sn);
    }
    if (h < p.n_kv_heads) {
        int k_off = q_dim + h * p.head_dim;
        int v_off = q_dim + kv_dim + h * p.head_dim;
        float k0 = float(row[k_off + d]);
        float k1 = float(row[k_off + d + half_d]);
        size_t kv_dst = (((size_t)b * p.n_kv_heads + h) * p.max_len + pos) * p.head_dim;
        K_cache[kv_dst + d]          = half(k0 * c - k1 * sn);
        K_cache[kv_dst + d + half_d] = half(k1 * c + k0 * sn);
        V_cache[kv_dst + d]          = row[v_off + d];
        V_cache[kv_dst + d + half_d] = row[v_off + d + half_d];
    }
}

// Causal GQA prefill attention: 1 simdgroup (32 threads) per (qt, h, b), Dh=64 (2 elems/lane)
// Grid: (S, H_q, B), TG: (32, 1, 1)
kernel void lk_t3_prefill_gqa_attn(
    device const half* Q [[buffer(0)]],       // [B, H_q, S, 64]
    device const half* K_cache [[buffer(1)]], // [B, H_kv, max_len, 64]
    device const half* V_cache [[buffer(2)]], // [B, H_kv, max_len, 64]
    device half* ctx_out [[buffer(3)]],       // [B, S, H_q * 64]
    constant LkT3PrefillRopeParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int qt = int(tgid.x);
    int h  = int(tgid.y);
    int b  = int(tgid.z);
    if (qt >= p.S || h >= p.n_heads || b >= p.B) return;

    int kv_h = h / (p.n_heads / p.n_kv_heads);
    int d0 = int(lane);
    int d1 = d0 + 32;
    size_t q_off = (((size_t)b * p.n_heads + h) * p.S + qt) * 64;
    float q0 = float(Q[q_off + d0]);
    float q1 = float(Q[q_off + d1]);

    device const half* Kh = K_cache + ((size_t)b * p.n_kv_heads + kv_h) * (size_t)p.max_len * 64;
    device const half* Vh = V_cache + ((size_t)b * p.n_kv_heads + kv_h) * (size_t)p.max_len * 64;

    int k_end = p.pos0 + qt + 1;
    float m_val = LK_NEG_LARGE;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    constexpr float scale = 0.125f; // 1 / sqrt(64)

    for (int kt = 0; kt < k_end; ++kt) {
        size_t ko = (size_t)kt * 64;
        float k0 = float(Kh[ko + d0]);
        float k1 = float(Kh[ko + d1]);
        float sc = simd_sum(fma(q0, k0, q1 * k1)) * scale;
        float nm = max(m_val, sc);
        float alpha = exp(clamp(m_val - nm, -80.0f, 0.0f));
        float w = exp(clamp(sc - nm, -80.0f, 0.0f));
        l_val = fma(l_val, alpha, w);
        a0 = fma(a0, alpha, w * float(Vh[ko + d0]));
        a1 = fma(a1, alpha, w * float(Vh[ko + d1]));
        m_val = nm;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    size_t out_off = ((size_t)b * p.S + qt) * (p.n_heads * 64) + (size_t)h * 64;
    ctx_out[out_off + d0] = half(a0 * inv_l);
    ctx_out[out_off + d1] = half(a1 * inv_l);
}

// Single-step decode embedding: x[b, d] = speech_emb[tok[b], d] + speech_pos_emb[speech_pos, d]
struct LkT3DecEmbParams {
    int D;
    int B;
    int tok0;
    int tok1;
    int speech_pos;
};

kernel void lk_t3_dec_embed(
    device const half* speech_emb [[buffer(0)]],
    device const half* speech_pos_emb [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    constant LkT3DecEmbParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x);
    int b = int(gid.y);
    if (d >= p.D || b >= p.B) return;
    int tok = (b == 0) ? p.tok0 : p.tok1;
    float v = float(speech_emb[(size_t)tok * p.D + d]) + float(speech_pos_emb[(size_t)p.speech_pos * p.D + d]);
    x_out[(size_t)b * p.D + d] = v;
}

// Helper for fusion_mtp2: build [h_norm; speech_emb[first_tok]] -> out[2*D]
// and [speech_emb[a]; speech_emb[b]] -> out[2*D], plus 0.5*(e_a+e_b) + speech_pos_emb[pair_pos] -> base_out[D]
struct LkMtp2PrepParams {
    int D;
    int tok_a;
    int tok_b;
    int pair_pos;
    int mode; // 0: concat(h_norm, e_a), 1: concat(e_a, e_b) + base_out = 0.5*(e_a+e_b) + pos
};

kernel void lk_t3_mtp2_prep(
    device const float* h_norm [[buffer(0)]],
    device const half* speech_emb [[buffer(1)]],
    device const half* speech_pos_emb [[buffer(2)]],
    device float* cat_out [[buffer(3)]],
    device float* base_out [[buffer(4)]],
    constant LkMtp2PrepParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int d = int(gid);
    if (d >= p.D) return;
    if (p.mode == 0) {
        cat_out[d]       = h_norm[d];
        cat_out[p.D + d] = float(speech_emb[(size_t)p.tok_a * p.D + d]);
    } else {
        float ea = float(speech_emb[(size_t)p.tok_a * p.D + d]);
        float eb = float(speech_emb[(size_t)p.tok_b * p.D + d]);
        cat_out[d]       = ea;
        cat_out[p.D + d] = eb;
        base_out[d]      = 0.5f * (ea + eb) + float(speech_pos_emb[(size_t)p.pair_pos * p.D + d]);
    }
}

// Zero-SRAM Direct L1-Cached T3 Decode GEMV (ROWS_PER_SG = 2 or 4, 4 SGs = 128 threads!)
// Eliminates all threadgroup memory (0 B -> maximum occupancy!), xs copies, and barriers!
// flags: bit0=has_bias, bit1=residual_add, bit3=gelu_exact
struct LkT3GemvParams {
    int N, K, B, flags;
    int quant_mode; // 0=fp16, 1=q8_g32
    int n_esc;
    float eps;
    int pad0;
};

template <int RPS>
kernel void lk_t3_gemv_nocopy(
    device const float* x_in [[buffer(0)]],   // [B, K] (L1-hot!)
    device const void* W [[buffer(1)]],       // [N, K] f16 or int8
    device const half* Ws [[buffer(2)]],      // [N, K/32] f16 (q8 only)
    device const float* bias [[buffer(3)]],   // [N] optional
    device const float* ln_w [[buffer(4)]],   // unused (kept for ABI compat)
    device float* out [[buffer(5)]],          // [B, N]
    constant LkT3GemvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)ln_w;
    int b = int(tgid.y);
    if (b >= p.B) return;
    int K = p.K;
    device const float* xb = x_in + (size_t)b * K;

    int r0 = int(tgid.x) * (4 * RPS) + int(sgid) * RPS;
    if (r0 >= p.N) return;
    bool v1 = (r0 + 1 < p.N);
    bool v2 = (RPS > 2) && (r0 + 2 < p.N);
    bool v3 = (RPS > 2) && (r0 + 3 < p.N);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int k_end256 = K & ~255;

    if (p.quant_mode == 0) {
        device const half* Wh = (device const half*)W;
        device const half* w0 = Wh + (size_t)r0 * K;
        device const half* w1 = v1 ? (w0 + K)     : w0;
        device const half* w2 = v2 ? (w0 + 2 * K) : w0;
        device const half* w3 = v3 ? (w0 + 3 * K) : w0;
        for (int k = int(lane) * 8; k < k_end256; k += 256) {
            float4 xlo = *(device const float4*)(xb + k);
            float4 xhi = *(device const float4*)(xb + k + 4);
            uint4 u0 = *(device const uint4*)(w0 + k);
            a0 += dot(float4(as_type<half4>(u0.xy)), xlo) + dot(float4(as_type<half4>(u0.zw)), xhi);
            if (v1) { uint4 u1 = *(device const uint4*)(w1 + k); a1 += dot(float4(as_type<half4>(u1.xy)), xlo) + dot(float4(as_type<half4>(u1.zw)), xhi); }
            if (RPS > 2 && v2) { uint4 u2 = *(device const uint4*)(w2 + k); a2 += dot(float4(as_type<half4>(u2.xy)), xlo) + dot(float4(as_type<half4>(u2.zw)), xhi); }
            if (RPS > 2 && v3) { uint4 u3 = *(device const uint4*)(w3 + k); a3 += dot(float4(as_type<half4>(u3.xy)), xlo) + dot(float4(as_type<half4>(u3.zw)), xhi); }
        }
        for (int k = k_end256 + int(lane) * 4; k < K; k += 128) {
            float4 xv = *(device const float4*)(xb + k);
            a0 += dot(float4(*(device const half4*)(w0 + k)), xv);
            if (v1) a1 += dot(float4(*(device const half4*)(w1 + k)), xv);
            if (RPS > 2 && v2) a2 += dot(float4(*(device const half4*)(w2 + k)), xv);
            if (RPS > 2 && v3) a3 += dot(float4(*(device const half4*)(w3 + k)), xv);
        }
    } else {
        device const char* Wq = (device const char*)W;
        int nGroups = K >> 5;
        device const char* w0 = Wq + (size_t)r0 * K;
        device const half* s0 = Ws + (size_t)r0 * nGroups;
        device const char* w1 = v1 ? (w0 + K)     : w0;
        device const half* s1 = v1 ? (s0 + nGroups) : s0;
        device const char* w2 = v2 ? (w0 + 2 * K) : w0;
        device const half* s2 = v2 ? (s0 + 2 * nGroups) : s0;
        device const char* w3 = v3 ? (w0 + 3 * K) : w0;
        device const half* s3 = v3 ? (s0 + 3 * nGroups) : s0;
        for (int k = int(lane) * 8; k < k_end256; k += 256) {
            int g = k >> 5;
            float4 xlo = *(device const float4*)(xb + k);
            float4 xhi = *(device const float4*)(xb + k + 4);
            uint2 u0 = *(device const uint2*)(w0 + k);
            a0 += float(s0[g]) * (dot(float4(as_type<char4>(u0.x)), xlo) + dot(float4(as_type<char4>(u0.y)), xhi));
            if (v1) { uint2 u1 = *(device const uint2*)(w1 + k); a1 += float(s1[g]) * (dot(float4(as_type<char4>(u1.x)), xlo) + dot(float4(as_type<char4>(u1.y)), xhi)); }
            if (RPS > 2 && v2) { uint2 u2 = *(device const uint2*)(w2 + k); a2 += float(s2[g]) * (dot(float4(as_type<char4>(u2.x)), xlo) + dot(float4(as_type<char4>(u2.y)), xhi)); }
            if (RPS > 2 && v3) { uint2 u3 = *(device const uint2*)(w3 + k); a3 += float(s3[g]) * (dot(float4(as_type<char4>(u3.x)), xlo) + dot(float4(as_type<char4>(u3.y)), xhi)); }
        }
        for (int k = k_end256 + int(lane) * 4; k < K; k += 128) {
            int g = k >> 5;
            float4 xv = *(device const float4*)(xb + k);
            a0 += float(s0[g]) * dot(float4(*(device const char4*)(w0 + k)), xv);
            if (v1) a1 += float(s1[g]) * dot(float4(*(device const char4*)(w1 + k)), xv);
            if (RPS > 2 && v2) a2 += float(s2[g]) * dot(float4(*(device const char4*)(w2 + k)), xv);
            if (RPS > 2 && v3) a3 += float(s3[g]) * dot(float4(*(device const char4*)(w3 + k)), xv);
        }
    }

    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (RPS > 2 && v2) a2 = simd_sum(a2);
    if (RPS > 2 && v3) a3 = simd_sum(a3);

    if (lane == 0) {
        if (p.flags & 1) {
            a0 += bias[r0 + 0];
            if (v1) a1 += bias[r0 + 1];
            if (RPS > 2 && v2) a2 += bias[r0 + 2];
            if (RPS > 2 && v3) a3 += bias[r0 + 3];
        }
        if (p.flags & 8) {
            a0 = lk_gelu_exact(a0);
            if (v1) a1 = lk_gelu_exact(a1);
            if (RPS > 2 && v2) a2 = lk_gelu_exact(a2);
            if (RPS > 2 && v3) a3 = lk_gelu_exact(a3);
        }
        device float* ob = out + (size_t)b * p.N;
        if (p.flags & 2) {
            ob[r0 + 0] += a0;
            if (v1) ob[r0 + 1] += a1;
            if (RPS > 2 && v2) ob[r0 + 2] += a2;
            if (RPS > 2 && v3) ob[r0 + 3] += a3;
        } else {
            ob[r0 + 0] = a0;
            if (v1) ob[r0 + 1] = a1;
            if (RPS > 2 && v2) ob[r0 + 2] = a2;
            if (RPS > 2 && v3) ob[r0 + 3] = a3;
        }
    }
}

template [[host_name("lk_t3_gemv_2r")]] kernel void lk_t3_gemv_nocopy<2>(device const float*, device const void*, device const half*, device const float*, device const float*, device float*, constant LkT3GemvParams&, uint2, uint, uint);
template [[host_name("lk_t3_gemv_4r")]] kernel void lk_t3_gemv_nocopy<4>(device const float*, device const void*, device const half*, device const float*, device const float*, device float*, constant LkT3GemvParams&, uint2, uint, uint);

// Zero-SRAM BF12 2-plane + CSR escape list GEMV (25% less DRAM BW than FP16, 0 B SRAM!)
template <int RPS>
kernel void lk_t3_gemv_bf12_nocopy(
    device const float* x_in     [[buffer(0)]],
    device const uchar* W_hi8    [[buffer(1)]],
    device const uchar* W_lo4    [[buffer(2)]],
    device const int* esc_ptr    [[buffer(3)]],
    device const ushort* esc_col [[buffer(4)]],
    device const half* esc_val   [[buffer(5)]],
    device const float* bias     [[buffer(6)]],
    device const float* ln_w     [[buffer(7)]],
    device float* out            [[buffer(8)]],
    constant LkT3GemvParams& p   [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)ln_w;
    int b = int(tgid.y);
    if (b >= p.B) return;
    int K = p.K;
    int K2 = K >> 1;
    device const float* xb = x_in + (size_t)b * K;

    int r0 = int(tgid.x) * (4 * RPS) + int(sgid) * RPS;
    if (r0 >= p.N) return;
    bool v1 = (r0 + 1 < p.N);
    bool v2 = (RPS > 2) && (r0 + 2 < p.N);
    bool v3 = (RPS > 2) && (r0 + 3 < p.N);

    device const uchar* wh0 = W_hi8 + (size_t)r0 * K;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * K2;
    int k_end256 = K & ~255;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
        float4 xlo = *(device const float4*)(xb + gk);
        float4 xhi = *(device const float4*)(xb + gk + 4);
        int gk2 = gk >> 1;
        {
            uint2 h = *(device const uint2*)(wh0 + gk); uint l = *(device const uint*)(wl0 + gk2);
            a0 += dot(lk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
                + dot(lk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi);
        }
        if (v1) {
            uint2 h = *(device const uint2*)(wh0 + K + gk); uint l = *(device const uint*)(wl0 + K2 + gk2);
            a1 += dot(lk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
                + dot(lk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi);
        }
        if (RPS > 2 && v2) {
            uint2 h = *(device const uint2*)(wh0 + 2 * K + gk); uint l = *(device const uint*)(wl0 + 2 * K2 + gk2);
            a2 += dot(lk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
                + dot(lk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi);
        }
        if (RPS > 2 && v3) {
            uint2 h = *(device const uint2*)(wh0 + 3 * K + gk); uint l = *(device const uint*)(wl0 + 3 * K2 + gk2);
            a3 += dot(lk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
                + dot(lk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi);
        }
    }
    for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
        float4 xv = *(device const float4*)(xb + gk);
        int gk2 = gk >> 1;
        a0 += dot(lk_unpack_bf12_x4(*(device const uchar4*)(wh0 + gk), *(device const ushort*)(wl0 + gk2)), xv);
        if (v1) a1 += dot(lk_unpack_bf12_x4(*(device const uchar4*)(wh0 + K + gk),     *(device const ushort*)(wl0 + K2 + gk2)),     xv);
        if (RPS > 2 && v2) a2 += dot(lk_unpack_bf12_x4(*(device const uchar4*)(wh0 + 2 * K + gk), *(device const ushort*)(wl0 + 2 * K2 + gk2)), xv);
        if (RPS > 2 && v3) a3 += dot(lk_unpack_bf12_x4(*(device const uchar4*)(wh0 + 3 * K + gk), *(device const ushort*)(wl0 + 3 * K2 + gk2)), xv);
    }

    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (RPS > 2 && v2) a2 = simd_sum(a2);
    if (RPS > 2 && v3) a3 = simd_sum(a3);

    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * xb[esc_col[e]];
            if (v1) for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * xb[esc_col[e]];
            if (RPS > 2 && v2) for (int e = esc_ptr[r0 + 2], ee = esc_ptr[r0 + 3]; e < ee; ++e) a2 += float(esc_val[e]) * xb[esc_col[e]];
            if (RPS > 2 && v3) for (int e = esc_ptr[r0 + 3], ee = esc_ptr[r0 + 4]; e < ee; ++e) a3 += float(esc_val[e]) * xb[esc_col[e]];
        }
        if (p.flags & 1) {
            a0 += bias[r0 + 0];
            if (v1) a1 += bias[r0 + 1];
            if (RPS > 2 && v2) a2 += bias[r0 + 2];
            if (RPS > 2 && v3) a3 += bias[r0 + 3];
        }
        if (p.flags & 8) {
            a0 = lk_gelu_exact(a0);
            if (v1) a1 = lk_gelu_exact(a1);
            if (RPS > 2 && v2) a2 = lk_gelu_exact(a2);
            if (RPS > 2 && v3) a3 = lk_gelu_exact(a3);
        }
        device float* ob = out + (size_t)b * p.N;
        if (p.flags & 2) {
            ob[r0 + 0] += a0;
            if (v1) ob[r0 + 1] += a1;
            if (RPS > 2 && v2) ob[r0 + 2] += a2;
            if (RPS > 2 && v3) ob[r0 + 3] += a3;
        } else {
            ob[r0 + 0] = a0;
            if (v1) ob[r0 + 1] = a1;
            if (RPS > 2 && v2) ob[r0 + 2] = a2;
            if (RPS > 2 && v3) ob[r0 + 3] = a3;
        }
    }
}

template [[host_name("lk_t3_gemv_2r_bf12")]] kernel void lk_t3_gemv_bf12_nocopy<2>(device const float*, device const uchar*, device const uchar*, device const int*, device const ushort*, device const half*, device const float*, device const float*, device float*, constant LkT3GemvParams&, uint2, uint, uint);
template [[host_name("lk_t3_gemv_4r_bf12")]] kernel void lk_t3_gemv_bf12_nocopy<4>(device const float*, device const uchar*, device const uchar*, device const int*, device const ushort*, device const half*, device const float*, device const float*, device float*, constant LkT3GemvParams&, uint2, uint, uint);

// Zero-SRAM Direct L1-Cached SwiGLU Gate+Up GEMV (FP16 / Q8_g32): W = [gate[I, D]; up[I, D]]
// Grid: (ceil(I/8), B, 1), TG: (128, 1, 1) -> 4 SGs x 2 output rows = 8 rows/TG (264 TGs for I=2112!)
kernel void lk_t3_rmsnorm_swiglu(
    device const float* x_in [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device const void* W [[buffer(2)]],
    device const half* Ws [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LkT3GemvParams& p [[buffer(5)]], // N = inter_pad (I), K = D (1024)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)ln_w;
    int b = int(tgid.y);
    if (b >= p.B) return;
    int D = p.K;
    int I = p.N;
    device const float* xb = x_in + (size_t)b * D;

    int g0 = int(tgid.x) * 8 + int(sgid) * 2;
    if (g0 >= I) return;
    bool v1 = (g0 + 1 < I);
    int u0 = g0 + I;

    float gt0 = 0.0f, gt1 = 0.0f, up0 = 0.0f, up1 = 0.0f;
    if (p.quant_mode == 0) {
        device const half* Wh = (device const half*)W;
        for (int k = int(lane) * 8; k < D; k += 256) {
            float4 xlo = *(device const float4*)(xb + k);
            float4 xhi = *(device const float4*)(xb + k + 4);
            uint4 qg0 = *(device const uint4*)(Wh + (size_t)g0 * D + k);
            uint4 qu0 = *(device const uint4*)(Wh + (size_t)u0 * D + k);
            gt0 += dot(float4(as_type<half4>(qg0.xy)), xlo) + dot(float4(as_type<half4>(qg0.zw)), xhi);
            up0 += dot(float4(as_type<half4>(qu0.xy)), xlo) + dot(float4(as_type<half4>(qu0.zw)), xhi);
            if (v1) {
                uint4 qg1 = *(device const uint4*)(Wh + (size_t)(g0 + 1) * D + k);
                uint4 qu1 = *(device const uint4*)(Wh + (size_t)(u0 + 1) * D + k);
                gt1 += dot(float4(as_type<half4>(qg1.xy)), xlo) + dot(float4(as_type<half4>(qg1.zw)), xhi);
                up1 += dot(float4(as_type<half4>(qu1.xy)), xlo) + dot(float4(as_type<half4>(qu1.zw)), xhi);
            }
        }
    } else {
        device const char* Wq = (device const char*)W;
        int nGroups = D >> 5;
        for (int k = int(lane) * 8; k < D; k += 256) {
            int g = k >> 5;
            float4 xlo = *(device const float4*)(xb + k);
            float4 xhi = *(device const float4*)(xb + k + 4);
            uint2 qg0 = *(device const uint2*)(Wq + (size_t)g0 * D + k);
            uint2 qu0 = *(device const uint2*)(Wq + (size_t)u0 * D + k);
            gt0 += float(Ws[(size_t)g0 * nGroups + g]) * (dot(float4(as_type<char4>(qg0.x)), xlo) + dot(float4(as_type<char4>(qg0.y)), xhi));
            up0 += float(Ws[(size_t)u0 * nGroups + g]) * (dot(float4(as_type<char4>(qu0.x)), xlo) + dot(float4(as_type<char4>(qu0.y)), xhi));
            if (v1) {
                uint2 qg1 = *(device const uint2*)(Wq + (size_t)(g0 + 1) * D + k);
                uint2 qu1 = *(device const uint2*)(Wq + (size_t)(u0 + 1) * D + k);
                gt1 += float(Ws[(size_t)(g0 + 1) * nGroups + g]) * (dot(float4(as_type<char4>(qg1.x)), xlo) + dot(float4(as_type<char4>(qg1.y)), xhi));
                up1 += float(Ws[(size_t)(u0 + 1) * nGroups + g]) * (dot(float4(as_type<char4>(qu1.x)), xlo) + dot(float4(as_type<char4>(qu1.y)), xhi));
            }
        }
    }

    gt0 = simd_sum(gt0); up0 = simd_sum(up0);
    if (v1) { gt1 = simd_sum(gt1); up1 = simd_sum(up1); }
    if (lane == 0) {
        device float* ob = out + (size_t)b * I;
        ob[g0] = tf_silu(gt0) * up0;
        if (v1) ob[g0 + 1] = tf_silu(gt1) * up1;
    }
}

// Zero-SRAM BF12 SwiGLU Gate+Up GEMV (4 SGs x 2 rows = 8 rows/TG!)
kernel void lk_t3_rmsnorm_swiglu_bf12(
    device const float* x_in     [[buffer(0)]],
    device const float* ln_w     [[buffer(1)]],
    device const uchar* W_hi8    [[buffer(2)]],
    device const uchar* W_lo4    [[buffer(3)]],
    device const int* esc_ptr    [[buffer(4)]],
    device const ushort* esc_col [[buffer(5)]],
    device const half* esc_val   [[buffer(6)]],
    device float* out            [[buffer(7)]],
    constant LkT3GemvParams& p   [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)ln_w;
    int b = int(tgid.y);
    if (b >= p.B) return;
    int D = p.K;
    int D2 = D >> 1;
    int I = p.N;
    device const float* xb = x_in + (size_t)b * D;

    int g0 = int(tgid.x) * 8 + int(sgid) * 2;
    if (g0 >= I) return;
    bool v1 = (g0 + 1 < I);
    int u0 = g0 + I;

    device const uchar* wh_g0 = W_hi8 + (size_t)g0 * D;
    device const uchar* wl_g0 = W_lo4 + (size_t)g0 * D2;
    device const uchar* wh_u0 = W_hi8 + (size_t)u0 * D;
    device const uchar* wl_u0 = W_lo4 + (size_t)u0 * D2;
    float gt0 = 0.0f, gt1 = 0.0f, up0 = 0.0f, up1 = 0.0f;

    for (int gk = int(lane) * 8; gk < D; gk += 256) {
        float4 xlo = *(device const float4*)(xb + gk);
        float4 xhi = *(device const float4*)(xb + gk + 4);
        int gk2 = gk >> 1;
        uint2 hg0 = *(device const uint2*)(wh_g0 + gk); uint lg0 = *(device const uint*)(wl_g0 + gk2);
        uint2 hu0 = *(device const uint2*)(wh_u0 + gk); uint lu0 = *(device const uint*)(wl_u0 + gk2);
        gt0 += dot(lk_unpack_bf12_x4(as_type<uchar4>(hg0.x), ushort(lg0 & 0xFFFFu)), xlo)
             + dot(lk_unpack_bf12_x4(as_type<uchar4>(hg0.y), ushort(lg0 >> 16)),     xhi);
        up0 += dot(lk_unpack_bf12_x4(as_type<uchar4>(hu0.x), ushort(lu0 & 0xFFFFu)), xlo)
             + dot(lk_unpack_bf12_x4(as_type<uchar4>(hu0.y), ushort(lu0 >> 16)),     xhi);
        if (v1) {
            uint2 hg1 = *(device const uint2*)(wh_g0 + D + gk); uint lg1 = *(device const uint*)(wl_g0 + D2 + gk2);
            uint2 hu1 = *(device const uint2*)(wh_u0 + D + gk); uint lu1 = *(device const uint*)(wl_u0 + D2 + gk2);
            gt1 += dot(lk_unpack_bf12_x4(as_type<uchar4>(hg1.x), ushort(lg1 & 0xFFFFu)), xlo)
                 + dot(lk_unpack_bf12_x4(as_type<uchar4>(hg1.y), ushort(lg1 >> 16)),     xhi);
            up1 += dot(lk_unpack_bf12_x4(as_type<uchar4>(hu1.x), ushort(lu1 & 0xFFFFu)), xlo)
                 + dot(lk_unpack_bf12_x4(as_type<uchar4>(hu1.y), ushort(lu1 >> 16)),     xhi);
        }
    }

    gt0 = simd_sum(gt0); up0 = simd_sum(up0);
    if (v1) { gt1 = simd_sum(gt1); up1 = simd_sum(up1); }
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[g0 + 0], ee = esc_ptr[g0 + 1]; e < ee; ++e) gt0 += float(esc_val[e]) * xb[esc_col[e]];
            for (int e = esc_ptr[u0 + 0], ee = esc_ptr[u0 + 1]; e < ee; ++e) up0 += float(esc_val[e]) * xb[esc_col[e]];
            if (v1) {
                for (int e = esc_ptr[g0 + 1], ee = esc_ptr[g0 + 2]; e < ee; ++e) gt1 += float(esc_val[e]) * xb[esc_col[e]];
                for (int e = esc_ptr[u0 + 1], ee = esc_ptr[u0 + 2]; e < ee; ++e) up1 += float(esc_val[e]) * xb[esc_col[e]];
            }
        }
        device float* ob = out + (size_t)b * I;
        ob[g0] = tf_silu(gt0) * up0;
        if (v1) ob[g0 + 1] = tf_silu(gt1) * up1;
    }
}

// Decode RoPE + KV Cache write (1 step at `pos`)
// Grid: (max(H_q, H_kv), B, 1), TG: (32, 1, 1)
struct LkT3DecAttnParams {
    int B;
    int pos;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int max_len;
};

kernel void lk_t3_dec_rope_kv_write(
    device float* qkv [[buffer(0)]],         // [B, (H_q + 2*H_kv)*64] float
    device const float* inv_freq [[buffer(1)]],
    device half* K_cache [[buffer(2)]],      // [B, H_kv, max_len, 64] half
    device half* V_cache [[buffer(3)]],      // [B, H_kv, max_len, 64] half
    constant LkT3DecAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int b = int(tgid.y);
    int d = int(lane);
    if (b >= p.B || d >= 32) return;

    int q_dim = p.n_heads * 64;
    int kv_dim = p.n_kv_heads * 64;
    int row_stride = q_dim + 2 * kv_dim;
    device float* row = qkv + (size_t)b * row_stride;

    float theta = float(p.pos) * inv_freq[d];
    float c = float(half(cos(theta)));
    float sn = float(half(sin(theta)));

    if (h < p.n_heads) {
        int off = h * 64;
        float q0 = row[off + d];
        float q1 = row[off + d + 32];
        row[off + d]      = q0 * c - q1 * sn;
        row[off + d + 32] = q1 * c + q0 * sn;
    }
    if (h < p.n_kv_heads) {
        int k_off = q_dim + h * 64;
        int v_off = q_dim + kv_dim + h * 64;
        float k0 = row[k_off + d];
        float k1 = row[k_off + d + 32];
        size_t kv_dst = (((size_t)b * p.n_kv_heads + h) * p.max_len + p.pos) * 64;
        K_cache[kv_dst + d]      = half(k0 * c - k1 * sn);
        K_cache[kv_dst + d + 32] = half(k1 * c + k0 * sn);
        V_cache[kv_dst + d]      = half(row[v_off + d]);
        V_cache[kv_dst + d + 32] = half(row[v_off + d + 32]);
    }
}

// Multi-SG Decode GQA Attention (4 SGs = 128 threads per (head, batch)!)
// Grid: (H_q, B, 1), TG: (128, 1, 1)
kernel void lk_t3_dec_gqa_attn(
    device const float* qkv [[buffer(0)]],   // [B, (H_q + 2*H_kv)*64] (Q already rotated!)
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* ctx_out [[buffer(3)]],     // [B, H_q * 64]
    constant LkT3DecAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid.x);
    int b = int(tgid.y);
    if (h >= p.n_heads || b >= p.B) return;

    int q_dim = p.n_heads * 64;
    int kv_dim = p.n_kv_heads * 64;
    int row_stride = q_dim + 2 * kv_dim;
    device const float* q_row = qkv + (size_t)b * row_stride + h * 64;

    int d0 = int(lane);
    int d1 = d0 + 32;
    float q0 = q_row[d0];
    float q1 = q_row[d1];

    int kv_h = h / (p.n_heads / p.n_kv_heads);
    device const half* Kh = K_cache + ((size_t)b * p.n_kv_heads + kv_h) * (size_t)p.max_len * 64;
    device const half* Vh = V_cache + ((size_t)b * p.n_kv_heads + kv_h) * (size_t)p.max_len * 64;

    int seq_len = p.pos + 1;
    float m_val = LK_NEG_LARGE;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    constexpr float scale = 0.125f;

    for (int t = int(sgid); t < seq_len; t += 4) {
        size_t ko = (size_t)t * 64;
        float sc = simd_sum(fma(q0, float(Kh[ko + d0]), q1 * float(Kh[ko + d1]))) * scale;
        float nm = max(m_val, sc);
        float alpha = (m_val > -1e29f) ? exp(clamp(m_val - nm, -80.0f, 0.0f)) : 0.0f;
        float w = exp(clamp(sc - nm, -80.0f, 0.0f));
        l_val = fma(l_val, alpha, w);
        a0 = fma(a0, alpha, w * float(Vh[ko + d0]));
        a1 = fma(a1, alpha, w * float(Vh[ko + d1]));
        m_val = nm;
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_a[4][64];
    if (lane == 0) { s_m[sgid] = m_val; s_l[sgid] = l_val; }
    s_a[sgid][d0] = a0;
    s_a[sgid][d1] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float tot_l = 0.0f;
        float fa0 = 0.0f, fa1 = 0.0f;
        for (int s = 0; s < 4; ++s) {
            if (s_l[s] <= 0.0f) continue;
            float w = exp(clamp(s_m[s] - gm, -80.0f, 0.0f));
            tot_l = fma(s_l[s], w, tot_l);
            fa0 = fma(s_a[s][d0], w, fa0);
            fa1 = fma(s_a[s][d1], w, fa1);
        }
        float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
        device float* out_h = ctx_out + (size_t)b * q_dim + h * 64;
        out_h[d0] = fa0 * inv_l;
        out_h[d1] = fa1 * inv_l;
    }
}

// =========================================================================
// 3. STAGE 2a: FLOW CONFORMER ENCODER (STRICT FP32!)
// =========================================================================

struct LkFlowEmbParams {
    int T;
    int D;
};

kernel void lk_flow_tok_embed_f32(
    device const int* tokens [[buffer(0)]],
    device const float4* table4 [[buffer(1)]],
    device float4* out4 [[buffer(2)]],
    constant LkFlowEmbParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int D4 = p.D >> 2;
    int c4 = int(gid.x);
    int t  = int(gid.y);
    if (c4 >= D4 || t >= p.T) return;
    int tok = tokens[t];
    out4[(size_t)t * D4 + c4] = table4[(size_t)tok * D4 + c4];
}

struct LkLnScaleParams {
    int M;
    int D;
    float eps;
    float scale;
};

kernel void lk_ln_scale_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]], // may alias x!
    constant LkLnScaleParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device const float* xr = x + (size_t)row * p.D;
    device float* yr = y + (size_t)row * p.D;
    float sum = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) sum += xr[i];
    threadgroup float s_m[32], s_v[32];
    sum = simd_sum(sum);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_m[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float tot = 0.0f;
        for (uint j = 0; j < nsg; ++j) tot += s_m[j];
        s_m[0] = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_m[0];
    float sum2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float d = xr[i] - mean;
        sum2 = fma(d, d, sum2);
    }
    sum2 = simd_sum(sum2);
    if ((tid & 31) == 0) s_v[sg] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) tot2 += s_v[j];
        s_v[0] = rsqrt(max(tot2 / float(p.D), 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_v[0];
    float sc = p.scale;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        yr[i] = ((xr[i] - mean) * inv * w[i] + b[i]) * sc;
    }
}

// EspnetRelPositionalEncoding in FP32. Row r belongs to query i and key j with r = pad16(T) - 1 + j - i, that is to the
// position i - j. With this offset, the 8 queries from a multiple of 8 on and 8 keys start in the same 8 rows for every T.
kernel void lk_rel_pos_emb_f32(
    device float* pos_emb [[buffer(0)]],
    constant LkFlowEmbParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) // [D / 2, rows]
{
    int pair = int(gid.x);
    int row  = int(gid.y);
    float pos = float(((p.T + 15) & ~15) - 1 - row);
    float div = exp(float(2 * pair) * (-9.210340371976184f / float(p.D)));
    float ang = pos * div;
    pos_emb[(size_t)row * p.D + 2 * pair]     = sin(ang);
    pos_emb[(size_t)row * p.D + 2 * pair + 1] = cos(ang);
}

// Nearest 2x time upsample [T_in, 512] -> [2*T_in, 512]
kernel void lk_upsample2_f32(
    device const float4* src4 [[buffer(0)]],
    device float4* dst4 [[buffer(1)]],
    constant LkFlowEmbParams& p [[buffer(2)]], // T = T_in, D = 512
    uint2 gid [[thread_position_in_grid]])
{
    int D4 = p.D >> 2;
    int c4 = int(gid.x);
    int t  = int(gid.y);
    if (c4 >= D4 || t >= 2 * p.T) return;
    dst4[(size_t)t * D4 + c4] = src4[(size_t)(t >> 1) * D4 + c4];
}

// =========================================================================
// 4. STAGE 2b: FLOW 1D U-NET VELOCITY ESTIMATOR (FP16 FAST PATH)
// =========================================================================

struct LkEstConcatInParams {
    int T;
    int is_uncond; // 0: cond (x, mu, spks, cond), 1: uncond (x, 0, 0, 0)
};

// Concat [x(80), mu(80), spks(80), cond(80)] -> out[T, 320] half
kernel void lk_est_concat_in_f16(
    device const float* x [[buffer(0)]],    // [T, 80]
    device const float* mu [[buffer(1)]],   // [T, 80]
    device const float* spks [[buffer(2)]], // [80]
    device const float* cond [[buffer(3)]], // [T, 80]
    device half* out [[buffer(4)]],         // [T, 320]
    constant LkEstConcatInParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= 320 || t >= p.T) return;
    float v = 0.0f;
    if (c < 80) {
        v = x[(size_t)t * 80 + c];
    } else if (p.is_uncond == 0) {
        if (c < 160) v = mu[(size_t)t * 80 + (c - 80)];
        else if (c < 240) v = spks[c - 160];
        else v = cond[(size_t)t * 80 + (c - 240)];
    }
    out[(size_t)t * 320 + c] = half(v);
}

// Fused LayerNorm(256, eps=1e-5) + Mish + optional (+ t_proj[c]) -> out_f16 and/or out_f32!
struct LkEstLnMishParams {
    int T;
    int D; // 256
    int add_t;
    int write_f16;
    float eps;
};

kernel void lk_est_ln_mish(
    device float* x [[buffer(0)]],           // [T, D] f32 (also written if !write_f16)
    device const float* w [[buffer(1)]],     // [D]
    device const float* b [[buffer(2)]],     // [D]
    device const float* t_proj [[buffer(3)]],// [D] optional
    device half* out_f16 [[buffer(4)]],      // [T, D] optional
    constant LkEstLnMishParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) // TG = 128 threads (2 elems/thread for D=256!)
{
    if (int(row) >= p.T) return;
    device float* xr = x + (size_t)row * p.D;
    float v0 = xr[tid];
    float v1 = xr[tid + 128];
    float s = simd_sum(v0 + v1);
    threadgroup float sm[4], sv[4];
    uint sg = tid >> 5;
    if ((tid & 31) == 0) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 256.0f);
    float d0 = v0 - mean, d1 = v1 - mean;
    float s2 = simd_sum(fma(d0, d0, d1 * d1));
    if ((tid & 31) == 0) sv[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(max((sv[0] + sv[1] + sv[2] + sv[3]) * (1.0f / 256.0f), 0.0f) + p.eps);

    float y0 = lk_mish(d0 * inv * w[tid] + b[tid]);
    float y1 = lk_mish(d1 * inv * w[tid + 128] + b[tid + 128]);
    if (p.add_t) {
        y0 += t_proj[tid];
        y1 += t_proj[tid + 128];
    }
    if (p.write_f16) {
        device half* oh = out_f16 + (size_t)row * p.D;
        oh[tid]       = half(y0);
        oh[tid + 128] = half(y1);
    } else {
        xr[tid]       = y0;
        xr[tid + 128] = y1;
    }
}

// Concat [h(256), skip(256)] -> cat_f16 [T, 512]
kernel void lk_est_concat_skip_f16(
    device const float4* h4 [[buffer(0)]],
    device const float4* skip4 [[buffer(1)]],
    device half4* out4 [[buffer(2)]],
    constant int& T [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x); // 0..127
    int t  = int(gid.y);
    if (c4 >= 128 || t >= T) return;
    float4 v = (c4 < 64) ? h4[(size_t)t * 64 + c4] : skip4[(size_t)t * 64 + (c4 - 64)];
    out4[(size_t)t * 128 + c4] = half4(v);
}

struct LkEulerParams {
    int N;
    float dt;
    float w_cond;   // 1.0 for single_path, (1+w) for cfg
    float w_uncond; // 0.0 for single_path, -w for cfg
};

kernel void lk_est_euler_step_f32(
    device float* x [[buffer(0)]],
    device const float* v_cond [[buffer(1)]],
    device const float* v_uncond [[buffer(2)]],
    constant LkEulerParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    int i = int(gid);
    if (i >= p.N) return;
    float v = p.w_cond * v_cond[i] + ((p.w_uncond != 0.0f) ? (p.w_uncond * v_uncond[i]) : 0.0f);
    x[i] = fma(p.dt, v, x[i]);
}

// =========================================================================
// 5. STAGE 3: HIFT VOCODER (STRICT FP32!)
// =========================================================================

// F0 classifier head: f0[t] = fabs(dot(h[t], w) + b)
// Grid: (T, 1, 1), TG: (128, 1, 1)
kernel void lk_hift_f0_head_f32(
    device const float* h [[buffer(0)]], // [T, 512]
    device const float* w [[buffer(1)]], // [512]
    device const float* b [[buffer(2)]], // [1]
    device float* f0 [[buffer(3)]],      // [T]
    constant int& T [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (int(t) >= T) return;
    device const float* hr = h + (size_t)t * 512;
    float acc = 0.0f;
    for (int d = int(tid); d < 512; d += 128) acc = fma(hr[d], w[d], acc);
    acc = simd_sum(acc);
    threadgroup float sm[4];
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        f0[t] = fabs(sm[0] + sm[1] + sm[2] + sm[3] + b[0]);
    }
}

struct LkNsfParams {
    int T_frames;
    int upsample; // 480
    float inv_sr; // 1.0 / 24000.0
    uint seed_lo;
    uint seed_hi;
    uint noise_stream; // 1 (consumes streams 1 & 2)
};

// One addition that the compiler does not merge with its neighbours
inline float lk_add_exact(float a, float b) {
#if __METAL_VERSION__ >= 320
    #pragma METAL fp math_mode(safe)
#endif
    return a + b;
}

// acc + r + r + ... (n additions, n >= 2, acc >= 0, r >= 0) with the rounding of every addition
inline float lk_add_repeatedly(float acc, float r, int n) {
#if __METAL_VERSION__ >= 320
    // Inside one binade every addition after the first moves acc by the same number of ulps.
    float first = lk_add_exact(acc, r);
    uint a = as_type<uint>(acc), b = as_type<uint>(first);
    uint last = b + uint(n - 1) * (as_type<uint>(lk_add_exact(first, r)) - b);
    if ((a >> 23) == (last >> 23)) return as_type<float>(last);
#endif
    for (int i = 0; i < n; ++i) acc = lk_add_exact(acc, r);
    return acc;
}

// Pass 1 of the NSF phase: 9 threads compute the exact sums at every quarter of a frame,
// chunk_base[9, 4 * T_frames], so that pass 2 can start at each of them.
kernel void lk_hift_nsf_frame_bases_f32(
    device const float* f0 [[buffer(0)]],       // [T_frames]
    device float* chunk_base [[buffer(1)]],     // [9, 4 * T_frames]
    constant LkNsfParams& p [[buffer(2)]],
    uint h [[thread_index_in_threadgroup]])
{
    if (h >= 9) return;
    float mult = float(h + 1) * p.inv_sr;
    float acc = 0.0f;
    device float* base = chunk_base + h * uint(p.T_frames * 4);
    for (int f = 0; f < p.T_frames; ++f) {
        float r = f0[f] * mult;
        for (int c = 0; c < 4; ++c) {
            base[f * 4 + c] = acc;
            acc = lk_add_repeatedly(acc, r, p.upsample >> 2);
        }
    }
}

// Pass 2 of NSF source synthesis (4x chunked parallel!):
// Grid: (4 * T_frames, 1, 1), TG: (32, 1, 1) (lanes 0..8 = 9 harmonics!)
// Zero intermediate 8.8 MB noise buffer! Exact FP32 cumsum + inline Philox-4x32-10!
kernel void lk_hift_nsf_source_f32(
    device const float* f0 [[buffer(0)]],         // [T_frames]
    device const float* chunk_base [[buffer(1)]], // [9, 4 * T_frames]
    device const float* phase_off [[buffer(2)]],  // [9]
    device const float* ms_w [[buffer(3)]],       // [9]
    device const float* ms_b [[buffer(4)]],       // [1]
    device float* source [[buffer(5)]],           // [T_frames * 480]
    constant LkNsfParams& p [[buffer(6)]],
    uint chunk_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int f = int(chunk_id >> 2);
    int c = int(chunk_id & 3u);
    if (f >= p.T_frames) return;
    bool active = (lane < 9u);
    float f0_val = f0[f];
    float voiced = (f0_val > 10.0f) ? 1.0f : 0.0f;
    float noise_amp = (voiced > 0.5f) ? 0.003f : (0.1f / 3.0f);

    float acc = active ? chunk_base[(size_t)lane * (size_t)(p.T_frames * 4) + (size_t)chunk_id] : 0.0f;
    float r = active ? (f0_val * float(lane + 1) * p.inv_sr) : 0.0f;
    float ph0 = active ? phase_off[lane] : 0.0f;
    float w_h = active ? ms_w[lane] : 0.0f;
    float b0 = ms_b[0];

    uint2 key = uint2(p.seed_lo, p.seed_hi);
    int chunk_sz = p.upsample >> 2; // 120 (multiple of 4)
    int base_t = f * p.upsample + c * chunk_sz;

    for (int s0 = 0; s0 < chunk_sz; s0 += 4) {
        uint quad = uint(base_t + s0) >> 2;
        uint4 u1b = uint4(0u), u2b = uint4(0u);
        if (active) {
            u1b = lk_philox_4x32_10(uint4(quad, lane, p.noise_stream, 0u), key);
            u2b = lk_philox_4x32_10(uint4(quad, lane, p.noise_stream + 1u, 0u), key);
        }
        uint b1_arr[4] = { u1b.x, u1b.y, u1b.z, u1b.w };
        uint b2_arr[4] = { u2b.x, u2b.y, u2b.z, u2b.w };

        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) {
            float contrib = 0.0f;
            if (active) {
                acc = lk_add_exact(acc, r);
                float frac = acc - floor(acc);
                float sn = 0.1f * sin(LK_TWO_PI * frac + ph0);
                float nz = lk_box_muller_cos(b1_arr[j], b2_arr[j]);
                float exc = fma(sn, voiced, noise_amp * nz);
                contrib = exc * w_h;
            }
            float tot = simd_sum(contrib);
            if (lane == 0u) {
                source[base_t + s0 + j] = tf_tanh(tot + b0);
            }
        }
    }
}

// 16-pt periodic Hann Forward STFT (n_fft=16, hop=4, center=True reflect(8,8))
// Output: s_stft[n_frames, 18] = [real(0..8), imag(0..8)] (matches torch.stft!), then LK_ZERO_ROWS rows of zeros
struct LkStft16Params {
    int N_wav;
    int n_frames; // N_wav / 4 + 1
};

kernel void lk_stft16_forward_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]], // [n_frames, 18]
    constant LkStft16Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int f = int(gid);
    device float* of = out + (size_t)f * 18;
    if (f >= p.n_frames) {
        for (int k = 0; k < 18; ++k) of[k] = 0.0f;
        return;
    }

    float s[16];
    int base = f * 4 - 8;
    if (base >= 0 && base + 16 <= p.N_wav) {
        _Pragma("unroll")
        for (int n = 0; n < 16; ++n) s[n] = x[base + n] * LK_HANN16[n];
    } else {
        for (int n = 0; n < 16; ++n) {
            int idx = base + n;
            if (idx < 0) idx = -idx;
            else if (idx >= p.N_wav) idx = 2 * p.N_wav - 2 - idx;
            idx = clamp(idx, 0, p.N_wav - 1);
            s[n] = x[idx] * LK_HANN16[n];
        }
    }

    // k = 0 (DC) and k = 8 (Nyquist)
    float re0 = 0.0f, re8 = 0.0f;
    _Pragma("unroll")
    for (int n = 0; n < 16; ++n) {
        re0 += s[n];
        re8 += (n & 1) ? -s[n] : s[n];
    }
    of[0]  = re0;
    of[9]  = 0.0f;
    of[8]  = re8;
    of[17] = 0.0f;

    // Real-DFT symmetry for k = 1..7
    float ev[8], od[8];
    ev[0] = s[0];
    od[0] = 0.0f;
    _Pragma("unroll")
    for (int n = 1; n < 8; ++n) {
        ev[n] = s[n] + s[16 - n];
        od[n] = s[n] - s[16 - n];
    }
    float s8 = s[8];

    _Pragma("unroll")
    for (int k = 1; k < 8; ++k) {
        float re = ev[0] + ((k & 1) ? -s8 : s8);
        float im = 0.0f;
        int m = k;
        _Pragma("unroll")
        for (int n = 1; n < 8; ++n) {
            re = fma(ev[n], LK_COS16[m], re);
            im = fma(-od[n], LK_SIN16[m], im);
            m = (m + k) & 15;
        }
        of[k]     = re;
        of[9 + k] = im;
    }
}

// 16-pt Inverse STFT Step A: post[n_frames, 20] (the last two columns are padding) -> windowed frames[n_frames, 16]
kernel void lk_istft16_frames_f32(
    device const float* post [[buffer(0)]],
    device float* frames [[buffer(1)]],
    constant LkStft16Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int f = int(gid);
    if (f >= p.n_frames) return;

    device const float* pf = post + (size_t)f * 20;
    float zr[9], zi[9];
    _Pragma("unroll")
    for (int k = 0; k < 9; ++k) {
        float mag = min(exp(clamp(pf[k], -80.0f, 10.0f)), 100.0f);
        float ph = sin(pf[9 + k]);
        zr[k] = mag * cos(ph);
        zi[k] = mag * sin(ph);
    }

    device float* of = frames + (size_t)f * 16;
    float v8 = zr[0] + zr[8];
    _Pragma("unroll")
    for (int k = 1; k < 8; ++k) {
        v8 += ((k & 1) ? -2.0f : 2.0f) * zr[k];
    }
    of[0] = 0.0f;          // LK_HANN16[0] == 0
    of[8] = v8 * 0.0625f;  // 1/16 * LK_HANN16[8]

    _Pragma("unroll")
    for (int n = 1; n < 8; ++n) {
        float even_part = zr[0] + ((n & 1) ? -zr[8] : zr[8]);
        float odd_part = 0.0f;
        int m = n;
        _Pragma("unroll")
        for (int k = 1; k < 8; ++k) {
            even_part = fma(2.0f * zr[k], LK_COS16[m], even_part);
            odd_part  = fma(2.0f * zi[k], LK_SIN16[m], odd_part);
            m = (m + n) & 15;
        }
        float w = 0.0625f * LK_HANN16[n];
        of[n]      = (even_part - odd_part) * w;
        of[16 - n] = (even_part + odd_part) * w;
    }
}

// 16-pt Inverse STFT Step B: zero-atomic OLA + Hann^2 norm + clamp(-0.99, 0.99)
kernel void lk_istft16_ola_clamp_f32(
    device const float* frames [[buffer(0)]],
    device float* audio [[buffer(1)]],
    constant LkStft16Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int t = int(gid);
    if (t >= p.N_wav) return;

    int tp = t + 8;
    int num = tp - 15;
    int f_min = (num <= 0) ? 0 : ((num + 3) >> 2);
    int f_max = min(p.n_frames - 1, tp >> 2);

    float acc = 0.0f;
    float w_acc = 0.0f;
    for (int f = f_min; f <= f_max; ++f) {
        int n = tp - (f << 2);
        acc += frames[(size_t)f * 16 + n];
        w_acc += LK_HANN16_SQ[n];
    }
    float y = (w_acc > 1e-8f) ? (acc / w_acc) : 0.0f;
    audio[t] = clamp(y, -0.99f, 0.99f);
}

// =========================================================================
// Convolutions and products with streamed weights (tf_products), for the flow and the vocoder.
// Threadgroup: one simdgroup, 8 * TF_FLOAT_BLOCKS rows, 32 output columns.
// Inputs are read without bounds checks. Where a convolution looks outside its input, zeros lie before row 0 and
// behind the last row; in the vocoder every kernel that writes such an input adds LK_ZERO_ROWS rows of zeros.
// One step of a vocoder ResBlock is two times lk_hift_residual: b = snake(conv(a)), then x += conv(b), a = snake(x).
// =========================================================================
constant int LK_ZERO_ROWS = 64;

inline float4 lk_snake(float4 x, float4 alpha) {
    float4 s = sin(alpha * x);
    return fma(s * s, 1.0f / (alpha + 1e-9f), x);
}

struct LkSnakeParams { int T, C; };

// Grid: [C / 4, T + LK_ZERO_ROWS]
kernel void lk_snake_f32(
    device const float4* X [[buffer(0)]],
    device const float4* alpha [[buffer(1)]],
    device float4* out [[buffer(2)]],
    constant LkSnakeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int i = int(gid.y) * (p.C / 4) + int(gid.x);
    out[i] = int(gid.y) < p.T ? lk_snake(X[i], alpha[gid.x]) : float4(0.0f);
}

inline float4 lk_lrelu(float4 x, float slope) { return select(x * slope, x, x >= 0.0f); }

struct LkConvParams { int T, C_in, C_out, K, dilation, stride, pad, skip, add, end; float slope; int groups, plane, zeros; };

// The products of the rows from t0 and the columns [n0, n0 + 32), zeros behind the last row
template <typename M, typename V>
inline void lk_products(thread simdgroup_float8x8 (&acc)[TF_FLOAT_BLOCKS][4], device const V* A, device const V* W,
                        constant LkConvParams& p, int t0, int n0) {
    tf_clear(acc);
    if (t0 >= p.T) return;
    device const V* w = W + n0 * tf_pad32(p.C_in) * p.K;
    device const V* a = A + (t0 * p.stride - p.pad) * p.C_in;
    for (int c0 = 0; c0 < p.C_in; c0 += 32) w = tf_products<M>(acc, a + c0, p.stride * p.C_in, p.dilation * p.C_in, w, p.K);
}

constant int LK_LINEAR = 0;
constant int LK_ELU    = 1;
constant int LK_LRELU  = 2;
constant int LK_SILU   = 3;
constant int LK_GELU   = 4;

// out = activation(conv(A)) with p.zeros rows of zeros behind it, or, with p.add, out += activation(conv(A)).
// A product with a matrix is the convolution with K = 1.
template <int ACT, typename M, typename V, typename OUT>
kernel void lk_conv(
    device const V* A [[buffer(0)]],          // [T, C_in]
    device const V* W [[buffer(1)]],
    device const float4* bias [[buffer(2)]],
    device OUT* out [[buffer(3)]],            // [T, C_out]
    constant LkConvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 rows[64];
    simdgroup_float8x8 acc[TF_FLOAT_BLOCKS][4];
    int t0 = int(tgid.y) * TF_FLOAT_BLOCKS * 8, n0 = int(tgid.x) * 32, l4 = int(lane & 7), c4 = n0 / 4 + l4;
    lk_products<M>(acc, A, W, p, t0, n0);
    for (int i = 0; i < TF_FLOAT_BLOCKS; ++i) {
        tf_store_rows(acc[i], rows);
        for (int r = int(lane >> 3); r < 8; r += 4) {
            int t = t0 + i * 8 + r, at = t * (p.C_out / 4) + c4;
            if (t >= p.T + p.zeros || c4 >= p.C_out / 4) continue;
            float4 y = rows[r * 8 + l4] + bias[c4];
            if (t >= p.T) y = 0.0f;
            else if (ACT == LK_ELU) y = select(exp(y) - 1.0f, y, y >= 0.0f);
            else if (ACT == LK_LRELU) y = lk_lrelu(y, p.slope);
            else if (ACT == LK_SILU) y = y / (1.0f + exp(-y));
            else if (ACT == LK_GELU) y = lk_gelu_exact(y);
            if (p.add) y += float4(out[at]);
            out[at] = OUT(y);
        }
    }
}

#define LK_CONV(NAME, ACT, M, V, OUT) \
    template [[host_name(NAME)]] kernel void lk_conv<ACT, M, V, OUT>(device const V*, device const V*, device const float4*, device OUT*, constant LkConvParams&, uint2, uint)
LK_CONV("lk_conv_elu", LK_ELU, simdgroup_float8x8, float, float4);
LK_CONV("lk_conv_lrelu", LK_LRELU, simdgroup_float8x8, float, float4);
LK_CONV("lk_conv_silu", LK_SILU, simdgroup_float8x8, float, float4);
LK_CONV("lk_conv_linear", LK_LINEAR, simdgroup_float8x8, float, float4);
LK_CONV("lk_conv_f16_gelu", LK_GELU, simdgroup_half8x8, half, half4);
LK_CONV("lk_conv_f16_to_f32", LK_LINEAR, simdgroup_half8x8, half, float4);

// =========================================================================
// Attention with 8 heads of 64 columns and no mask. lk_qkv_* and lk_pos_f32 are products like lk_conv that write
//   queries [8][T][64], scaled for the softmax,
//   keys    [8][T / 32][8 columns / 8][4 rows / 8] blocks of 8x8, transposed,
//   values  [8][T / 32][4 rows / 8][8 columns / 8] blocks of 8x8,
// with T rounded up to 32, one behind the other.
// =========================================================================
inline int lk_pad32(int n) { return (n + 31) & ~31; }

// Columns [4 * c4, 4 * c4 + 4) of row t of one head
template <typename V>
inline void lk_store_keys(device V* keys, int t, int c4, vec<V, 4> x) {
    device V* at = keys + (t & ~31) * 64 + ((c4 >> 1) * 4 + ((t & 31) >> 3)) * 64 + (c4 & 1) * 32 + (t & 7);
    at[0] = x.x; at[8] = x.y; at[16] = x.z; at[24] = x.w;
}

template <typename V>
inline void lk_store_values(device vec<V, 4>* values, int t, int c4, vec<V, 4> x) {
    values[(t & ~31) * 16 + ((((t & 31) >> 3) * 8 + (c4 >> 1)) * 8 + (t & 7)) * 2 + (c4 & 1)] = x;
}

// out: queries, keys, values and, with a second bias for them, the queries again
template <typename M, typename V>
kernel void lk_qkv(
    device const V* A [[buffer(0)]],          // [T, C_in]
    device const V* W [[buffer(1)]],
    device const float4* bias [[buffer(2)]],  // [3 or 4][512]
    device vec<V, 4>* out [[buffer(3)]],
    constant LkConvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr bool RELATIVE = is_same<V, float>::value;
    constexpr float SCALE = RELATIVE ? 0.125f : 0.125f * LK_LOG2E; // of a softmax with exp or exp2
    threadgroup float4 rows[64];
    simdgroup_float8x8 acc[TF_FLOAT_BLOCKS][4];
    int t0 = int(tgid.y) * TF_FLOAT_BLOCKS * 8, l4 = int(lane & 7), column = int(tgid.x) * 8 + l4, c4 = column & 15;
    int head = lk_pad32(p.T) * 16, part = head * 8, at = head * ((column >> 4) & 7);
    lk_products<M>(acc, A, W, p, t0, int(tgid.x) * 32);
    for (int i = 0; i < TF_FLOAT_BLOCKS; ++i) {
        tf_store_rows(acc[i], rows);
        for (int r = int(lane >> 3); r < 8; r += 4) {
            int t = t0 + i * 8 + r;
            if (t >= p.T) continue;
            float4 x = rows[r * 8 + l4], y = x + bias[column];
            if (column < 128) {
                out[at + t * 16 + c4] = vec<V, 4>(y * SCALE);
                if (RELATIVE) out[3 * part + at + t * 16 + c4] = vec<V, 4>((x + bias[column + 384]) * SCALE);
            } else if (column < 256) lk_store_keys((device V*)(out + part + at), t, c4, vec<V, 4>(y));
            else lk_store_values(out + 2 * part + at, t, c4, vec<V, 4>(y));
        }
    }
}

template [[host_name("lk_qkv_f16")]] kernel void lk_qkv<simdgroup_half8x8, half>(device const half*, device const half*, device const float4*, device half4*, constant LkConvParams&, uint2, uint);
template [[host_name("lk_qkv_f32")]] kernel void lk_qkv<simdgroup_float8x8, float>(device const float*, device const float*, device const float4*, device float4*, constant LkConvParams&, uint2, uint);

// The positions in the layout of the keys
kernel void lk_pos_f32(
    device const float* A [[buffer(0)]],      // [T, 512]
    device const float* W [[buffer(1)]],
    device float* out [[buffer(3)]],
    constant LkConvParams& p [[buffer(4)]],   // T: a multiple of 32
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 rows[64];
    simdgroup_float8x8 acc[TF_FLOAT_BLOCKS][4];
    int t0 = int(tgid.y) * TF_FLOAT_BLOCKS * 8, l4 = int(lane & 7), column = int(tgid.x) * 8 + l4;
    lk_products<simdgroup_float8x8>(acc, A, W, p, t0, int(tgid.x) * 32);
    for (int i = 0; i < TF_FLOAT_BLOCKS; ++i) {
        tf_store_rows(acc[i], rows);
        for (int r = int(lane >> 3); r < 8; r += 4)
            if (t0 + i * 8 + r < p.T) lk_store_keys(out + (column >> 4) * p.T * 64, t0 + i * 8 + r, column & 15, rows[r * 8 + l4]);
    }
}

// Attention of the encoder with relative positions: the score of query i and key j is q1[i] @ k[j] + q2[i] @ p[i - j].
// Work is divided as in lk_est_attention_f16. For 8 queries and the keys [k0, k0 + 32), `shifted` holds the products with
// 40 rows of positions: row r of the queries needs the 32 columns from 7 - r on. The first 8 columns are the last of the tile before.
// Grid: [T / 16, 8], threadgroup: 64
[[max_total_threads_per_threadgroup(64)]]
kernel void lk_relpos_attention_f32(
    device const float* Q1 [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* Q2 [[buffer(3)]],
    device const float* P [[buffer(4)]],      // rows as in lk_rel_pos_emb_f32
    device float4* out [[buffer(5)]],         // [T, 512]
    constant int& T [[buffer(6)]],
    constant int& positions [[buffer(7)]],    // rows of P
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 scores[16 * 8], probs[16 * 8], result[16 * 16];
    threadgroup float shifted[16 * 40], scaling[2 * 64], shared[2][16];
    int q0 = int(tgid.x) * 16, h = int(tgid.y), row = int(lane) & 15, part = int(sg) * 2 + (int(lane) >> 4);
    int head = h * lk_pad32(T) * 64, r = row & 7;
    device const float* q1 = Q1 + head + q0 * 64;
    device const float* q2 = Q2 + head + q0 * 64;
    device const float* k = K + head + sg * 128;
    device const float* v = V + head + sg * 256;
    device const float* positions_of_head = P + h * positions * 64;
    int first = ((T + 15) >> 4) * 2 - 1 - q0 / 8; // block of 8 positions for the queries q0... and the keys 0...

    simdgroup_float8x8 acc[2][4];
    tf_clear(acc);
    _Pragma("unroll")
    for (int i = 0; i < 2; ++i) scaling[(int(sg) * 2 + i) * 32 + int(lane)] = 0.0f;
    {
        simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        int block = first - int(sg);
        _Pragma("unroll")
        for (int d = 0; d < 8; ++d) {
            simdgroup_float8x8 q, position;
            simdgroup_load(q, q2 + sg * 512 + d * 8, 64);
            simdgroup_load(position, positions_of_head + (block >> 2) * 2048 + (d * 4 + (block & 3)) * 64, 8);
            simdgroup_multiply_accumulate(s, q, position, s);
        }
        simdgroup_store(s, shifted + sg * 320, 40);
    }
    float m = LK_NEG_LARGE, sum = 0.0f; // sum: over this simdgroup's keys
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k0 = 0; k0 < T; k0 += 32, k += 2048, v += 2048) {
        {
            simdgroup_float8x8 s[2][2];
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) s[i >> 1][i & 1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d) {
                simdgroup_float8x8 q[2], key[2];
                _Pragma("unroll")
                for (int i = 0; i < 2; ++i) {
                    simdgroup_load(q[i], q1 + i * 512 + d * 8, 64);
                    simdgroup_load(key[i], k + (d * 4 + i) * 64, 8);
                }
                _Pragma("unroll")
                for (int i = 0; i < 4; ++i) simdgroup_multiply_accumulate(s[i >> 1][i & 1], q[i >> 1], key[i & 1], s[i >> 1][i & 1]);
            }
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i)
                simdgroup_store(s[i >> 1][i & 1], (threadgroup float*)scores + (i >> 1) * 256 + sg * 16 + (i & 1) * 8, 32);
        }
        {
            simdgroup_float8x8 s[2][2];
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) s[i >> 1][i & 1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            int block = first + k0 / 8 + int(sg) * 2; // the queries q0 + 8... need the blocks from here on, q0... one later
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d) {
                simdgroup_float8x8 q[2], position[3];
                _Pragma("unroll")
                for (int i = 0; i < 2; ++i) simdgroup_load(q[i], q2 + i * 512 + d * 8, 64);
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i)
                    simdgroup_load(position[i], positions_of_head + ((block + i) >> 2) * 2048 + (d * 4 + ((block + i) & 3)) * 64, 8);
                _Pragma("unroll")
                for (int i = 0; i < 4; ++i)
                    simdgroup_multiply_accumulate(s[i >> 1][i & 1], q[i >> 1], position[1 - (i >> 1) + (i & 1)], s[i >> 1][i & 1]);
            }
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) simdgroup_store(s[i >> 1][i & 1], shifted + (i >> 1) * 320 + 8 + sg * 16 + (i & 1) * 8, 40);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int at = row * 8 + part * 2;
        int4 key = k0 + part * 8 + int4(0, 1, 2, 3);
        bool4 valid0 = key < T, valid1 = key + 4 < T;
        threadgroup const packed_float4* by_position = (threadgroup const packed_float4*)(shifted + row * 40 + 7 - r + part * 8);
        float4 s0 = select(float4(LK_NEG_LARGE), scores[at] + float4(by_position[0]), valid0);
        float4 s1 = select(float4(LK_NEG_LARGE), scores[at + 1] + float4(by_position[1]), valid1);
        float4 s4 = max(s0, s1);
        float top = max(max(s4.x, s4.y), max(s4.z, s4.w));
        top = max(top, simd_shuffle(top, ushort(lane ^ 16)));
        if (lane < 16) shared[sg][row] = top;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(lane) + int(sg) * 32; i < 128; i += 64) shifted[(i >> 3) * 40 + (i & 7)] = shifted[(i >> 3) * 40 + 32 + (i & 7)];
        top = max(shared[0][row], shared[1][row]);
        float scale = 1.0f;
        if (top - m > 30.0f) {
            scale = exp(max(m - top, -80.0f));
            m = top;
        }
        float4 p0 = select(0.0f, exp(max(s0 - m, -80.0f)), valid0), p1 = select(0.0f, exp(max(s1 - m, -80.0f)), valid1);
        probs[at] = p0;
        probs[at + 1] = p1;
        float mass = dot(p0 + p1, float4(1.0f));
        sum = fma(sum, scale, mass + simd_shuffle(mass, ushort(lane ^ 16)));
        if (sg == 0 && lane < 16) scaling[(row >> 3) * 64 + r * 9] = scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_any(scale != 1.0f)) {
            _Pragma("unroll")
            for (int i = 0; i < 2; ++i) {
                simdgroup_float8x8 diagonal;
                simdgroup_load(diagonal, scaling + i * 64, 8);
                _Pragma("unroll")
                for (int d = 0; d < 4; ++d) simdgroup_multiply(acc[i][d], diagonal, acc[i][d]);
            }
        }

        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) {
            simdgroup_float8x8 p[2];
            _Pragma("unroll")
            for (int i = 0; i < 2; ++i) simdgroup_load(p[i], (threadgroup float*)probs + i * 256 + j * 8, 32);
            _Pragma("unroll")
            for (int d = 0; d < 4; ++d) {
                simdgroup_float8x8 value;
                simdgroup_load(value, v + (j * 8 + d) * 64, 8);
                _Pragma("unroll")
                for (int i = 0; i < 2; ++i) simdgroup_multiply_accumulate(acc[i][d], p[i], value, acc[i][d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < 16) shared[sg][row] = sum;
    _Pragma("unroll")
    for (int i = 0; i < 8; ++i) simdgroup_store(acc[i >> 2][i & 3], (threadgroup float*)result + (i >> 2) * 512 + sg * 32 + (i & 3) * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q0 + row >= T) return;
    float inverse = 1.0f / (shared[0][row] + shared[1][row]);
    for (int i = part * 4; i < part * 4 + 4; ++i) out[(q0 + row) * 128 + h * 16 + i] = result[row * 16 + i] * inverse;
}

// Self-attention of the estimator, with the inputs of lk_qkv_f16. Keys behind the last row are masked.
// One threadgroup computes 16 query rows of one head with two simdgroups. For the scores and the softmax, each of them
// takes 16 of the 32 keys of a tile: lane l has the row l % 16 and 8 keys. For the products with V, each of them
// takes all 32 keys and 32 of the 64 columns. The softmax is kept relative to a running maximum m of every row;
// it is only moved when the scores exceed it by 15 (probabilities up to 2^15 fit into half).
// Grid: [T / 16, 8], threadgroup: 64
[[max_total_threads_per_threadgroup(64)]]
kernel void lk_est_attention_f16(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half4* out [[buffer(3)]],      // [T, 512]
    constant int& T [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 scores[16 * 8], result[16 * 16];
    threadgroup half4 probs[16 * 8];
    threadgroup float scaling[2 * 64], shared[2][16];
    int q0 = int(tgid.x) * 16, h = int(tgid.y), row = int(lane) & 15, part = int(sg) * 2 + (int(lane) >> 4);
    int head = h * lk_pad32(T) * 64;
    device const half* k = K + head + sg * 128;
    device const half* v = V + head + sg * 256;

    simdgroup_half8x8 q[2][8];
    simdgroup_float8x8 acc[2][4];
    _Pragma("unroll")
    for (int i = 0; i < 2; ++i) {
        _Pragma("unroll")
        for (int d = 0; d < 8; ++d) simdgroup_load(q[i][d], Q + head + (q0 + i * 8) * 64 + d * 8, 64);
        scaling[(int(sg) * 2 + i) * 32 + int(lane)] = 0.0f;
    }
    tf_clear(acc);
    float m = LK_NEG_LARGE, sum = 0.0f; // sum: over this simdgroup's keys
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k0 = 0; k0 < T; k0 += 32, k += 2048, v += 2048) {
        {
            simdgroup_float8x8 s[2][2];
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) s[i >> 1][i & 1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d) {
                simdgroup_half8x8 key[2];
                _Pragma("unroll")
                for (int j = 0; j < 2; ++j) simdgroup_load(key[j], k + (d * 4 + j) * 64, 8);
                _Pragma("unroll")
                for (int i = 0; i < 4; ++i) simdgroup_multiply_accumulate(s[i >> 1][i & 1], q[i >> 1][d], key[i & 1], s[i >> 1][i & 1]);
            }
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i)
                simdgroup_store(s[i >> 1][i & 1], (threadgroup float*)scores + (i >> 1) * 256 + sg * 16 + (i & 1) * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int at = row * 8 + part * 2;
        int4 key = k0 + part * 8 + int4(0, 1, 2, 3);
        bool4 valid0 = key < T, valid1 = key + 4 < T;
        float4 s0 = select(float4(LK_NEG_LARGE), scores[at], valid0), s1 = select(float4(LK_NEG_LARGE), scores[at + 1], valid1);
        float4 s4 = max(s0, s1);
        float top = max(max(s4.x, s4.y), max(s4.z, s4.w));
        top = max(top, simd_shuffle(top, ushort(lane ^ 16)));
        if (lane < 16) shared[sg][row] = top;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        top = max(shared[0][row], shared[1][row]);
        float scale = 1.0f;
        if (top - m > 15.0f) {
            scale = fast::exp2(max(m - top, -115.0f));
            m = top;
        }
        float4 p0 = select(0.0f, fast::exp2(max(s0 - m, -115.0f)), valid0), p1 = select(0.0f, fast::exp2(max(s1 - m, -115.0f)), valid1);
        probs[at] = half4(p0);
        probs[at + 1] = half4(p1);
        float mass = dot(p0 + p1, float4(1.0f));
        sum = fma(sum, scale, mass + simd_shuffle(mass, ushort(lane ^ 16)));
        if (sg == 0 && lane < 16) scaling[(row >> 3) * 64 + (row & 7) * 9] = scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_any(scale != 1.0f)) {
            _Pragma("unroll")
            for (int i = 0; i < 2; ++i) {
                simdgroup_float8x8 diagonal;
                simdgroup_load(diagonal, scaling + i * 64, 8);
                _Pragma("unroll")
                for (int d = 0; d < 4; ++d) simdgroup_multiply(acc[i][d], diagonal, acc[i][d]);
            }
        }

        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 p[2];
            _Pragma("unroll")
            for (int i = 0; i < 2; ++i) simdgroup_load(p[i], (threadgroup half*)probs + i * 256 + j * 8, 32);
            _Pragma("unroll")
            for (int d = 0; d < 4; ++d) {
                simdgroup_half8x8 value;
                simdgroup_load(value, v + (j * 8 + d) * 64, 8);
                _Pragma("unroll")
                for (int i = 0; i < 2; ++i) simdgroup_multiply_accumulate(acc[i][d], p[i], value, acc[i][d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < 16) shared[sg][row] = sum;
    _Pragma("unroll")
    for (int i = 0; i < 8; ++i) simdgroup_store(acc[i >> 2][i & 3], (threadgroup float*)result + (i >> 2) * 512 + sg * 32 + (i & 3) * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q0 + row >= T) return;
    float inverse = 1.0f / (shared[0][row] + shared[1][row]);
    for (int i = part * 4; i < part * 4 + 4; ++i) out[(q0 + row) * 128 + h * 16 + i] = half4(result[row * 16 + i] * inverse);
}

constant int LK_END_STORE = 0; // out = y
constant int LK_END_SNAKE = 1; // out = y, A = snake(y) for the next step
constant int LK_END_MEAN  = 2; // A = lrelu(y / 3), the mean of three blocks, for the next upsampling
constant int LK_END_ACT   = 3; // A = snake(y)

// The rest of a ResBlock convolution for row t: y += (skip ? X : 0) + (add ? out : 0), then one of LK_END_*
inline void lk_hift_finish(float4 y, int t, int c4, constant LkConvParams& p, device const float4* alpha,
                           device const float4* X, device float4* A, device float4* out) {
    int at = t * (p.C_out / 4) + c4;
    if (t >= p.T) {
        if (p.end != LK_END_STORE && t < p.T + LK_ZERO_ROWS) A[at] = float4(0.0f);
        return;
    }
    if (p.skip) y += X[at];
    if (p.add) y += out[at];
    if (p.end == LK_END_STORE || p.end == LK_END_SNAKE) out[at] = y;
    if (p.end == LK_END_SNAKE || p.end == LK_END_ACT) A[at] = lk_snake(y, alpha[c4]);
    if (p.end == LK_END_MEAN) A[at] = lk_lrelu(y * (1.0f / 3.0f), p.slope);
}

kernel void lk_hift_residual(
    device const float* B [[buffer(0)]],      // [T, C_in]
    device const float* W [[buffer(1)]],
    device const float4* bias [[buffer(2)]],
    device const float4* alpha [[buffer(3)]], // of the Snake behind it
    device float4* A [[buffer(4)]],           // [T, C_out]
    constant LkConvParams& p [[buffer(5)]],
    device const float4* X [[buffer(6)]],     // [T, C_out]
    device float4* out [[buffer(7)]],         // [T, C_out], may be X
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 rows[64];
    simdgroup_float8x8 acc[TF_FLOAT_BLOCKS][4];
    int t0 = int(tgid.y) * TF_FLOAT_BLOCKS * 8, n0 = int(tgid.x) * 32, l4 = int(lane & 7), c4 = n0 / 4 + l4;
    lk_products<simdgroup_float8x8>(acc, B, W, p, t0, n0);
    for (int i = 0; i < TF_FLOAT_BLOCKS; ++i) {
        tf_store_rows(acc[i], rows);
        for (int r = int(lane >> 3); r < 8; r += 4)
            lk_hift_finish(rows[r * 8 + l4] + bias[c4], t0 + i * 8 + r, c4, p, alpha, X, A, out);
    }
}

// The same with the Toom-Cook method: 7 products give the 4 output rows t, t + d, t + 2d, t + 3d for 4 taps
// (d: dilation), where the direct form takes 16. Input, weights and output are polynomials with these rows or
// taps as coefficients, evaluated at the points 0, 1, -1, 1/2, -1/2, 2 and infinity. K taps are `groups` times four.
// Row u of the transformed input belongs to the output rows from lk_toom_row(u) on.
constant float LK_TOOM_IN[7][7] = {
    {1.0f / 5, -1.0f / 10, -1.0f, 1.0f / 2, 4.0f / 5, -2.0f / 5, 0.0f},
    {0.0f, -2.0f / 9, -1.0f / 9, 1.0f, 4.0f / 9, -4.0f / 9, 0.0f},
    {0.0f, 1.0f / 6, -1.0f / 4, -7.0f / 12, 1.0f, -1.0f / 3, 0.0f},
    {0.0f, 1.0f / 2, 3.0f / 4, -1.0f, -3.0f / 4, 1.0f / 2, 0.0f},
    {0.0f, -2.0f / 5, 1.0f, 0.0f, -1.0f, 2.0f / 5, 0.0f},
    {0.0f, 1.0f / 5, 0.0f, -1.0f, 0.0f, 4.0f / 5, 0.0f},
    {0.0f, -1.0f / 5, 1.0f / 10, 1.0f, -1.0f / 2, -4.0f / 5, 2.0f / 5}};
constant float LK_TOOM_OUT[4][7] = {
    {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f},
    {0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, 0.0f},
    {0.0f, 1.0f, 1.0f, 0.25f, 0.25f, 4.0f, 0.0f},
    {0.0f, 1.0f, -1.0f, 0.125f, -0.125f, 8.0f, 1.0f}};

inline int lk_toom_row(int u, int dilation) { return (u / dilation) * 4 * dilation + u % dilation; }

// Grid: [C / 4, transformed rows]
kernel void lk_hift_toom_input(
    device const float4* B [[buffer(0)]],     // [T, C]
    device float4* V [[buffer(1)]],           // [7, plane, C]
    constant LkConvParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x), u = int(gid.y), C4 = p.C_in / 4, t = lk_toom_row(u, p.dilation) - p.pad;
    float4 x[7];
    _Pragma("unroll")
    for (int i = 0; i < 7; ++i) x[i] = B[min(t + i * p.dilation, p.T) * C4 + c4]; // row T is zero
    _Pragma("unroll")
    for (int f = 0; f < 7; ++f) {
        float4 v = 0.0f;
        _Pragma("unroll")
        for (int i = 0; i < 7; ++i) v = fma(x[i], LK_TOOM_IN[f][i], v);
        V[(f * p.plane + u) * C4 + c4] = v;
    }
}

// Threadgroup: 8 * BLOCKS transformed rows, 32 output columns, one simdgroup per point
template <int BLOCKS>
[[max_total_threads_per_threadgroup(224)]]
kernel void lk_hift_toom(
    device const float* V [[buffer(0)]],
    device const float* W [[buffer(1)]],      // one stream per point
    device const float4* bias [[buffer(2)]],
    device const float4* alpha [[buffer(3)]],
    device float4* A [[buffer(4)]],
    constant LkConvParams& p [[buffer(5)]],
    device const float4* X [[buffer(6)]],
    device float4* out [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int ROWS = BLOCKS * 8;
    threadgroup float4 points[7 * ROWS * 8];
    int u0 = int(tgid.y) * ROWS, n0 = int(tgid.x) * 32, C = p.C_out;
    device const float* w = W + (int(sg) * C + n0) * C * p.groups;
    device const float* v = V + (int(sg) * p.plane + u0) * C;
    simdgroup_float8x8 acc[BLOCKS][4];
    tf_clear(acc);
    for (int c0 = 0; c0 < C; c0 += 32) w = tf_products<simdgroup_float8x8>(acc, v + c0, C, p.dilation * C, w, p.groups);
    for (int i = 0; i < BLOCKS; ++i) tf_store_rows(acc[i], points + (int(sg) * ROWS + i * 8) * 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < ROWS * 8; i += 224) {
        int t = lk_toom_row(u0 + i / 8, p.dilation), c4 = n0 / 4 + i % 8;
        float4 y[7];
        _Pragma("unroll")
        for (int f = 0; f < 7; ++f) y[f] = points[f * ROWS * 8 + i];
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) {
            float4 sum = bias[c4];
            _Pragma("unroll")
            for (int f = 0; f < 7; ++f) sum = fma(y[f], LK_TOOM_OUT[j][f], sum);
            lk_hift_finish(sum, t + j * p.dilation, c4, p, alpha, X, A, out);
        }
    }
}

template [[host_name("lk_hift_toom_2")]] kernel void lk_hift_toom<2>(device const float*, device const float*, device const float4*, device const float4*, device float4*, constant LkConvParams&, device const float4*, device float4*, uint2, uint, uint);
template [[host_name("lk_hift_toom_3")]] kernel void lk_hift_toom<3>(device const float*, device const float*, device const float4*, device const float4*, device float4*, constant LkConvParams&, device const float4*, device float4*, uint2, uint, uint);

struct HiftUpParams { int T_out, C_in, C_out, taps, stride, pad, reflect; };

// ConvTranspose1d. Input row q and phase f give the raw output row q * stride + f - pad from the
// input rows q - taps + 1 ... q. `reflect` puts a copy of the raw row 1 in front.
kernel void lk_hift_up(
    device const float* A [[buffer(0)]],      // [T_in, C_in]
    device const float* W [[buffer(1)]],      // one stream per phase
    device const float4* bias [[buffer(2)]],
    device float4* X [[buffer(3)]],           // [T_out, C_out]
    constant HiftUpParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 rows[64];
    simdgroup_float8x8 acc[TF_FLOAT_BLOCKS][4];
    int q0 = int(tgid.y) * TF_FLOAT_BLOCKS * 8, n0 = int(tgid.x) * 32, phase = int(tgid.z), l4 = int(lane & 7), c4 = n0 / 4 + l4;
    device const float* w = W + (phase * p.C_out + n0) * p.C_in * p.taps;
    device const float* a = A + (q0 - p.taps + 1) * p.C_in;
    tf_clear(acc);
    for (int c0 = 0; c0 < p.C_in; c0 += 32) w = tf_products<simdgroup_float8x8>(acc, a + c0, p.C_in, p.C_in, w, p.taps);
    for (int i = 0; i < TF_FLOAT_BLOCKS; ++i) {
        tf_store_rows(acc[i], rows);
        for (int r = int(lane >> 3); r < 8; r += 4) {
            int raw = (q0 + i * 8 + r) * p.stride + phase - p.pad, t = raw + p.reflect;
            if (raw < 0 || t >= p.T_out) continue;
            float4 y = rows[r * 8 + l4] + bias[c4];
            X[t * (p.C_out / 4) + c4] = y;
            if (p.reflect && raw == 1) X[c4] = y;
        }
    }
}

kernel void lk_copy_f32(
    device const float4* X [[buffer(0)]],
    device float4* out [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = X[i];
}
