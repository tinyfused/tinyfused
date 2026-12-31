// SPDX-License-Identifier: MIT
// The feed-forward layers y = max(0, x W1^T), out = y W2^T of T5 and of the models that descend from it. For a token about one value
// in twenty is not zero after the ReLU. The kernels leave out what that makes needless, the result stays the same:
//   relu_in_f16   for a few rows. A copy of W1 with 8 bits a weight proves for most outputs that they are not positive
//                 (|x . e| <= |x| |e| as in pick_scan_f16), and only the others are computed from the FP16 weights.
//   relu_out      takes 8 rows at a time and reads only the rows of W2 (turned, [F, D]) for which one of them has a value.
// Needs tf_metal_blocks.metal and tf_metal_step.metal before it.

struct ReluParams { int M, F, D; };             // rows, values after the ReLU, channels
constant int RELU_ROWS [[function_constant(43)]];  // of relu_in_f16, at most 4
constant int RELU_LOADS [[function_constant(44)]]; // D / 128, at most 8
constant bool RELU_ADD [[function_constant(45)]];  // out += in FP32, otherwise out = in FP16

// live[f / 32] has a bit for each value that is not zero in one of the rows. Grid: one SIMD group for each block of 32 outputs.
kernel void relu_in_f16(
    device const half4* X [[buffer(0)]],
    device const rgba8snorm<half4>* Q [[buffer(1)]], // copy and unit as pick_pack_f16 and pick_error_f16 leave them
    device const float2* unit [[buffer(2)]],
    device const half4* W [[buffer(3)]],
    device half* Y [[buffer(4)]],
    device uint* live [[buffer(5)]],
    constant ReluParams& p [[buffer(6)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int D4 = p.D >> 2, first = int(block) * 32;
    float sum[4];
    half4 x[4][8];
    PICK_EACH(m, RELU_ROWS) { sum[m] = 0.0f; PICK_EACH(l, RELU_LOADS) x[m][l] = X[m * D4 + l * 32 + int(lane)]; }
    Q += size_t(block) * D4 * 32 + lane;
    for (int k = 0; k < D4; k += 4) {
        half4 w[4];
        PICK_EACH(u, 4) w[u] = half4(Q[(k + u) * 32]);
        PICK_EACH(m, RELU_ROWS) {
            half4 v[4];
            float s = 0.0f;
            PICK_EACH(u, 4) v[u] = X[m * D4 + k + u];
            PICK_EACH(u, 4) s += dot(float4(w[u]), float4(v[u]));
            sum[m] += s;
        }
    }
    const float2 t = unit[first + int(lane)];
    bool look = false;
    PICK_EACH(m, RELU_ROWS) {
        float s = 0.0f;
        PICK_EACH(l, RELU_LOADS) s += dot(float4(x[m][l]), float4(x[m][l]));
        const float mid = sum[m] * t.x;
        look |= mid + sqrt(simd_sum(s)) * 1.0001f * t.y + 1e-6f * fabs(mid) > 0.0f;
    }
    half y[4] = {0.0h, 0.0h, 0.0h, 0.0h};
    for (uint todo = simd_or(look ? 1u << lane : 0u); todo != 0;) { // four outputs at a time
        int n[4];
        half4 w[4][8];
        PICK_EACH(j, 4) { n[j] = todo != 0 ? int(ctz(todo)) : -1; todo &= todo - 1; }
        PICK_EACH(j, 4) PICK_EACH(l, RELU_LOADS) w[j][l] = W[size_t(first + max(n[j], n[0])) * D4 + l * 32 + int(lane)];
        PICK_EACH(m, RELU_ROWS) PICK_EACH(j, 4) {
            float s = 0.0f;
            PICK_EACH(l, RELU_LOADS) s += dot(float4(w[j][l]), float4(x[m][l]));
            s = simd_sum(s);
            if (n[j] == int(lane)) y[m] = half(max(s, 0.0f));
        }
    }
    bool any = false;
    PICK_EACH(m, RELU_ROWS) { Y[m * p.F + first + int(lane)] = y[m]; any |= y[m] != 0.0h; }
    const uint bits = simd_or(any ? 1u << lane : 0u);
    if (lane == 0) live[block] = bits;
}

// The same bits for the rows of any Y, live[block of 8 rows][f / 32]. Grid: [F / 32, blocks of rows], one SIMD group each.
kernel void relu_live_f16(
    device const half* Y [[buffer(0)]],
    device uint* live [[buffer(1)]],
    constant ReluParams& p [[buffer(2)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int first = int(at.y) * 8;
    half v[8];
    PICK_EACH(m, 8) v[m] = Y[size_t(min(first + m, p.M - 1)) * p.F + at.x * 32 + lane];
    bool any = false;
    PICK_EACH(m, 8) any |= v[m] != 0.0h;
    const uint bits = simd_or(any ? 1u << lane : 0u);
    if (lane == 0) live[at.y * (p.F / 32) + at.x] = bits;
}

// Grid: [blocks of 8 * RN outputs, blocks of 8 rows], P SIMD groups each, which share the values. Threadgroup memory: F ushort.
template <int RN, int P>
kernel void relu_out(
    device const half* Y [[buffer(0)]],
    device const uint* live [[buffer(1)]],
    device const half* W [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant ReluParams& p [[buffer(4)]],
    threadgroup ushort* lists [[threadgroup(0)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // The numbers of the live values, collected from their bits.
    const int words = p.F / 32 / P;
    threadgroup ushort* list = lists + int(sg) * words * 32;
    int count = 0;
    for (int from = int(sg) * words, w = from; w < from + words; w += 32) {
        const int word = w + int(lane);
        uint bits = word < from + words ? live[at.y * (p.F / 32) + word] : 0;
        const int own = int(popcount(bits));
        for (int i = count + simd_prefix_exclusive_sum(own); bits != 0; ++i, bits &= bits - 1) list[i] = ushort(word * 32 + int(ctz(bits)));
        count += simd_sum(own);
    }
    // Each SIMD group reads its own list only, but on an M1 the barrier of a SIMD group lets lanes read old values now and then.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Matrices of 8 rows x 8 live values and 8 live values x 8 outputs.
    const int row = block_row(lane), col = block_col(lane), m = int(at.y) * 8 + row, n0 = int(at.x) * 8 * RN + col;
    device const half* y0 = Y + size_t(min(m, p.M - 1)) * p.F;
    simdgroup_matrix<float, 8, 8> sum[RN];
    BLOCK_EACH(n, RN) sum[n] = simdgroup_matrix<float, 8, 8>(0.0f);
    for (int i = 0; i < count; i += 8) {
        simdgroup_matrix<half, 8, 8> y, w[RN];
        const int a = i + col, last = count - 1;
        block_pair(y) = select(half2(0.0h), half2(y0[list[min(a, last)]], y0[list[min(a + 1, last)]]), bool2(a <= last, a < last));
        device const half* w0 = W + size_t(list[min(i + row, last)]) * p.D + n0;
        BLOCK_EACH(n, RN) block_pair(w[n]) = *reinterpret_cast<device const half2*>(w0 + 8 * n);
        BLOCK_EACH(n, RN) simdgroup_multiply_accumulate(sum[n], y, w[n], sum[n]);
    }
    threadgroup float2 part[P][P > 1 ? RN * 32 : 1];
    if (P > 1) {
        BLOCK_EACH(n, RN) part[sg][n * 32 + int(lane)] = block_pair(sum[n]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    BLOCK_EACH(n, RN) if (n % P == int(sg)) {
        float2 s = P > 1 ? float2(0.0f) : block_pair(sum[n]);
        if (P > 1) BLOCK_EACH(j, P) s += part[j][n * 32 + int(lane)];
        if (m >= p.M || n0 + 8 * n >= p.D) continue;
        const size_t to = size_t(m) * p.D + n0 + 8 * n;
        if (RELU_ADD) *reinterpret_cast<device packed_float2*>(static_cast<device float*>(out) + to) += s;
        else *reinterpret_cast<device half2*>(static_cast<device half*>(out) + to) = half2(s);
    }
}
template [[host_name("relu_out_4x8")]] kernel decltype(relu_out<4, 8>) relu_out<4, 8>;
template [[host_name("relu_out_8x4")]] kernel decltype(relu_out<8, 4>) relu_out<8, 4>;
template [[host_name("relu_out_8x2")]] kernel decltype(relu_out<8, 2>) relu_out<8, 2>;
template [[host_name("relu_out_8x1")]] kernel decltype(relu_out<8, 1>) relu_out<8, 1>;

// W2[D, F] -> [F, D]. Grid: [D, F].
kernel void relu_turn_f16(
    device const half* W [[buffer(0)]],
    device half* turned [[buffer(1)]],
    constant ReluParams& p [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    turned[size_t(at.y) * p.D + at.x] = W[size_t(at.x) * p.F + at.y];
}
