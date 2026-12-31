// SPDX-License-Identifier: Apache-2.0
#include "tf_cuda_common.cuh"
#include "tf_cuda_wmma.cuh"
using half = __half;

// FP32 diagnostics bypass WMMA and the packed half2 vector paths.
#ifdef TF_GLINER_FP32
using Value = float;
__device__ float narrow(float x) { return x; }
#else
using Value = half;
__device__ half narrow(float x) { return __float2half_rn(x); }
#endif

struct Params {
    int rows, d, seq, heads, span, buckets, max_pos;
    int words, classes, width, mode, base;
    float eps;
};

#define ITEM (int(group) * 128 + int(tid) + p.base)
#define THREAD_IDS const unsigned group = blockIdx.x, tid = threadIdx.x

__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, offset);
    return x;
}

__device__ float warp_max(float x) {
    for (int offset = 16; offset; offset >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset));
    return x;
}

__device__ float reduce_sum(float x, unsigned tid, float* scratch) {
    float sum = warp_sum(x);
    if (!(tid % 32)) scratch[tid / 32] = sum;
    __syncthreads();
    float total = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    __syncthreads();
    return total;
}

__device__ float reduce_max(float x, unsigned tid, float* scratch) {
    float maximum = warp_max(x);
    if (!(tid % 32)) scratch[tid / 32] = maximum;
    __syncthreads();
    float result = fmaxf(fmaxf(scratch[0], scratch[1]), fmaxf(scratch[2], scratch[3]));
    __syncthreads();
    return result;
}

extern "C" __global__ void gliner_embed(const int* tokens, const Value* embed,
                         const Value* pos, const Value* type,
                         float* out, void*, void*, Params p) {
    THREAD_IDS;
    int index = ITEM, row = index / p.d, c = index % p.d;
    if (row >= p.rows) return;
    const int* t = tokens + row * 4;
    float value = float(embed[size_t(t[0]) * p.d + c]);
    if (p.mode & 1) value += float(pos[t[1] * p.d + c]);
    if (p.mode & 2) value += float(type[t[3] * p.d + c]);
    out[index] = value;
}

extern "C" __global__ void gliner_norm(float* x, const float* scale,
                        const float* bias, Value* out,
                        const int* tokens, const float* products, const float* product_bias, Params p) {
    THREAD_IDS;
    int row = int(group) + p.base;
    x += row * p.d;
    out += row * p.d;
    const bool active = !(p.mode & 4) || tokens[row * 4 + 2];
    const bool residual = p.mode & 16;
#ifndef TF_GLINER_FP32
    if (p.d % 4 == 0) {
        auto src = reinterpret_cast<float4*>(x);
        auto dst = reinterpret_cast<half2*>(out);
        auto w = reinterpret_cast<const float4*>(scale);
        auto b = reinterpret_cast<const float4*>(bias);
        float sum = 0;
        for (int c = int(tid); c < p.d / 4; c += 32) {
            float4 v = src[c];
            if (residual) {
                const float4 p4 = reinterpret_cast<const float4*>(products)[row * (p.d / 4) + c];
                const float4 b4 = __ldg(reinterpret_cast<const float4*>(product_bias) + c);
                v.x += p4.x + b4.x;
                v.y += p4.y + b4.y;
                v.z += p4.z + b4.z;
                v.w += p4.w + b4.w;
                src[c] = v;
            }
            sum += (v.x + v.y) + (v.z + v.w);
        }
        const float mean = warp_sum(sum) / p.d;
        float variance = 0;
        for (int c = int(tid); c < p.d / 4; c += 32) {
            const float4 v = src[c];
            const float a = v.x - mean, b = v.y - mean, c0 = v.z - mean, d = v.w - mean;
            variance += (a*a + b*b) + (c0*c0 + d*d);
        }
        const float inv = rsqrtf(warp_sum(variance) / p.d + p.eps);
        for (int c = int(tid); c < p.d / 4; c += 32) {
            const float4 v = src[c], a = __ldg(w + c), z = __ldg(b + c);
            const half2 h0 = active ? __floats2half2_rn((v.x-mean)*inv*a.x+z.x, (v.y-mean)*inv*a.y+z.y)
                                    : __float2half2_rn(0);
            const half2 h1 = active ? __floats2half2_rn((v.z-mean)*inv*a.z+z.z, (v.w-mean)*inv*a.w+z.w)
                                    : __float2half2_rn(0);
            dst[2*c] = h0;
            dst[2*c + 1] = h1;
            if (p.mode & 8) {
                const float2 a0 = __half22float2(h0), a1 = __half22float2(h1);
                src[c] = make_float4(a0.x, a0.y, a1.x, a1.y);
            }
        }
        return;
    }
#endif
    if (residual)
        for (int c = int(tid); c < p.d; c += 32) x[c] += products[row * p.d + c] + product_bias[c];
    float sum = 0;
    for (int c = int(tid); c < p.d; c += 32) sum += x[c];
    float mean = warp_sum(sum) / p.d;
    float var = 0;
    for (int c = int(tid); c < p.d; c += 32) {
        float centered = x[c] - mean;
        var += centered * centered;
    }
    float inv = rsqrtf(warp_sum(var) / p.d + p.eps);
    for (int c = int(tid); c < p.d; c += 32) {
        int i = c;
        Value normalized = narrow(active ? (x[i] - mean) * inv * scale[c] + bias[c] : 0.0f);
        out[i] = normalized;
        if (p.mode & 8) x[i] = float(normalized);
    }
}

extern "C" __global__ void gliner_widen(const Value* x, float* out, void*, void*, void*, void*, void*, Params p) {
    THREAD_IDS;
    int i = ITEM;
    if (i < p.rows * p.d) out[i] = float(x[i]);
}

__device__ int relative_index(int delta, Params p) {
    int mid = p.buckets / 2;
    int distance = abs(delta);
    if (mid && distance > mid) {
        float ratio = logf(float(distance) / mid) / logf(float(p.max_pos - 1) / mid);
        int bucket = mid + int(ceilf(ratio * (mid - 1)));
        delta = delta < 0 ? -bucket : bucket;
    }
    return min(max(delta + p.span, 0), 2 * p.span - 1);
}

extern "C" __global__ void gliner_attention(const Value* qkv, const Value* relative,
                             const int* tokens, Value* out, void*, void*, void*, Params p) {
    THREAD_IDS;
    int index = int(group) + p.base, row = index / p.heads;
    int head = index % p.heads, size = p.d / p.heads;
    int query = row % p.seq, base = row - query, stride = 3 * p.d;
    int lane = int(tid) % 32, simd = int(tid) / 32;
    int component = head * size;
    __shared__ float scratch[4];
    __shared__ float logits[2048];
    float maximum = -INFINITY;
    float scale = rsqrtf(float(size * (p.span ? 3 : 1)));
    bool visible = !p.span || tokens[row * 4 + 2];
    for (int key = simd; key < p.seq; key += 4) {
        bool active = visible && tokens[(base + key) * 4 + 2];
        float score = -INFINITY;
        if (active) {
            const Value* q = qkv + row * stride + component;
            const Value* k = qkv + (base + key) * stride + component + p.d;
            int rel = p.span ? relative_index(query - key, p) : 0;
            float dot = 0;
#ifndef TF_GLINER_FP32
            if (size % 2 == 0 && p.span) {
                const Value* rq = relative + rel * stride + component;
                const Value* rk = rq + p.d;
                for (int c = lane; c < size / 2; c += 32) {
                    const float2 qc = __half22float2(reinterpret_cast<const half2*>(q)[c]);
                    const float2 kc = __half22float2(reinterpret_cast<const half2*>(k)[c]);
                    const float2 pk = __half22float2(reinterpret_cast<const half2*>(rk)[c]);
                    const float2 pq = __half22float2(reinterpret_cast<const half2*>(rq)[c]);
                    dot += (qc.x*kc.x + qc.y*kc.y) + (qc.x*pk.x + qc.y*pk.y) + (kc.x*pq.x + kc.y*pq.y);
                }
            } else
#endif
            {
                for (int c = lane; c < size; c += 32) {
                    float qc = float(q[c]), kc = float(k[c]);
                    dot += qc * kc;
                    if (p.span) {
                        int r = rel * stride + component + c;
                        dot += qc * float(relative[r + p.d]) + kc * float(relative[r]);
                    }
                }
            }
            score = warp_sum(dot) * scale;
        }
        if (!lane) {
            logits[key] = score;
            maximum = fmaxf(maximum, score);
        }
    }
    maximum = reduce_max(maximum, tid, scratch);
    float sum = 0;
    for (int key = int(tid); key < p.seq; key += 128) {
        float prob = visible ? expf(logits[key] - maximum) : 0;
        logits[key] = prob;
        sum += prob;
    }
    float inv_sum = 1.0f / fmaxf(reduce_sum(sum, tid, scratch), 1.0f);
    for (int c = int(tid); c < size; c += 128) {
        float value = 0;
        for (int key = 0; key < p.seq; ++key)
            value += logits[key] * float(qkv[(base + key) * stride + component + c + 2 * p.d]);
        out[row * p.d + component + c] = narrow(value * inv_sum);
    }
}

extern "C" __global__ void gliner_flash(
    const half* qkv, const int* tokens, half* out,
    const half* relative, void*, void*, void*, Params p) {
#if TF_SM_ARCH >= 70
    // A warp owns 16 queries and streams K/V tiles through shared memory.
    // Tensor cores handle QK and PV. Split probabilities carry their FP32
    // residual into the second PV multiply before the online update.
    using namespace tfwmma;
    constexpr int tile = 16;
    extern __shared__ __align__(32) unsigned char storage[];
    const int lane = threadIdx.x, block = int(blockIdx.x) + p.base;
    const int seq = p.seq, tiles = (seq + tile - 1) / tile;
    const int batch = block / (tiles * p.heads), head = block / tiles % p.heads;
    const int query = block % tiles * tile;
    const int width = p.d / p.heads, pitch = (width + tile - 1) / tile * tile;
    const int stride = 3 * p.d;
    const half* input = qkv + size_t(batch * seq) * stride + head * width;
    half* sq = reinterpret_cast<half*>(storage);
    half* sk = sq + tile * pitch;
    half* sv = sk + tile * pitch;
    float* scores = reinterpret_cast<float*>(sv + tile * pitch);
    float* output = scores + tile * tile;
    float* product = output + tile * pitch;
    half* probs = reinterpret_cast<half*>(product + tile * tile);
    half* error = probs + tile * tile;

    for (int i = lane; i < tile * pitch; i += 32) {
        const int row = i / pitch, c = i % pitch;
        sq[i] = query + row < seq && c < width ? input[(query + row) * stride + c] : half(0);
        output[i] = 0;
    }
    const int row = lane / 2, part = lane % 2;
    const float scale = rsqrtf(float(width * (p.span ? 3 : 1)));
    const float minus_inf = -__int_as_float(0x7f800000);
    const bool query_visible = query + row < seq &&
        (!p.span || tokens[(batch * seq + query + row) * 4 + 2]);
    float peak = minus_inf, total = 0;
    for (int start = 0; start < seq; start += tile) {
        const int length = min(tile, seq - start);
        const unsigned visible = __ballot_sync(0xffffffffu, lane < length &&
            tokens[(batch * seq + start + lane) * 4 + 2] != 0);
        if (!visible) continue;
        for (int i = lane; i < tile * pitch; i += 32) {
            const int key = i / pitch, c = i % pitch;
            const bool valid = (visible & (1u << key)) && c < width;
            sk[i] = valid ? input[(start + key) * stride + p.d + c] : half(0);
        }
        __syncwarp();
        fragment<accumulator, tile, tile, tile, float> qk;
        fill_fragment(qk, 0.f);
        for (int c = 0; c < pitch; c += tile) {
            fragment<matrix_a, tile, tile, tile, half, row_major> q;
            fragment<matrix_b, tile, tile, tile, half, col_major> k;
            load_matrix_sync(q, sq + c, pitch);
            load_matrix_sync(k, sk + c, pitch);
            mma_sync(qk, q, k, qk);
        }
        store_matrix_sync(scores, qk, tile, mem_row_major);
        __syncwarp();
        if (p.span) {
            // Each tile has at most 31 distinct signed offsets. Multiply Q/K by
            // the corresponding position vectors, then gather the diagonals.
            for (int direction = 0; direction < 2; ++direction) {
                const half* content = direction ? sk : sq;
                for (int chunk = 0; chunk < 2; ++chunk) {
                    const int pos = relative_index(query - start + lane % tile + chunk * tile - (tile - 1), p);
                    for (int i = lane; i < tile * pitch; i += 32) {
                        const int rel = __shfl_sync(0xffffffffu, pos, i / pitch);
                        const int c = i % pitch;
                        const half* pos = relative + rel * stride + head * width;
                        sv[i] = c < width ? pos[(direction ? 0 : p.d) + c] : half(0);
                    }
                    __syncwarp();
                    fill_fragment(qk, 0.f);
                    for (int c = 0; c < pitch; c += tile) {
                        fragment<matrix_a, tile, tile, tile, half, row_major> a;
                        fragment<matrix_b, tile, tile, tile, half, col_major> b;
                        load_matrix_sync(a, content + c, pitch);
                        load_matrix_sync(b, sv + c, pitch);
                        mma_sync(qk, a, b, qk);
                    }
                    store_matrix_sync(product, qk, tile, mem_row_major);
                    __syncwarp();
                    for (int i = lane; i < tile * tile; i += 32) {
                        const int q = i / tile, k = i % tile;
                        const int index = q - k + (tile - 1) - chunk * tile;
                        if (index >= 0 && index < tile)
                            scores[i] += product[(direction ? k : q) * tile + index];
                    }
                    __syncwarp();
                }
            }
        }
        float next = peak;
        float logits[tile / 2];
        for (int j = part; j < tile; j += 2) {
            float score = minus_inf;
            if (query_visible && (visible & (1u << j))) score = scores[row * tile + j] * scale;
            logits[j / 2] = score;
            next = fmaxf(next, score);
        }
        next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 1));
        const float carry = isfinite(peak) ? expf(peak - next) : 0.f;
        float sum = 0;
        for (int j = part; j < tile; j += 2) {
            const float weight = isfinite(logits[j / 2]) ? expf(logits[j / 2] - next) : 0.f;
            const int index = row * tile + j;
            probs[index] = half(weight);
            error[index] = half(weight - float(probs[index]));
            sum += weight;
        }
        total = fmaf(total, carry, sum + __shfl_xor_sync(0xffffffffu, sum, 1));
        peak = next;
        for (int i = lane; i < tile * pitch; i += 32) {
            const int key = i / pitch, c = i % pitch;
            sv[i] = (visible & (1u << key)) && c < width
                ? input[(start + key) * stride + 2 * p.d + c] : half(0);
        }
        __syncwarp();
        fragment<matrix_a, tile, tile, tile, half, row_major> p0, p1;
        load_matrix_sync(p0, probs, tile);
        load_matrix_sync(p1, error, tile);
        for (int c = 0; c < pitch; c += tile) {
            fragment<matrix_b, tile, tile, tile, half, row_major> v;
            fragment<accumulator, tile, tile, tile, float> pv;
            load_matrix_sync(v, sv + c, pitch);
            fill_fragment(pv, 0.f);
            mma_sync(pv, p0, v, pv);
            mma_sync(pv, p1, v, pv);
            store_matrix_sync(product, pv, tile, mem_row_major);
            __syncwarp();
            for (int j = part; j < tile; j += 2) {
                const int index = row * pitch + c + j;
                output[index] = fmaf(output[index], carry, product[row * tile + j]);
            }
            __syncwarp();
        }
    }
    if (query + row < seq) {
        const int target = (batch * seq + query + row) * p.d + head * width;
        for (int c = part; c < width; c += 2) out[target + c] = half(output[row * pitch + c] / fmaxf(total, 1.f));
    }
#endif
}

extern "C" __global__ void gliner_gather(const Value* x, const int* indices,
                          Value* out, void*, void*, void*, void*, Params p) {
    THREAD_IDS;
    int i = ITEM, row = i / p.d;
    if (row >= p.rows) return;
    int token = indices[row];
    out[i] = token < 0 ? narrow(0) : x[(row / p.words * p.seq + token) * p.d + i % p.d];
}

extern "C" __global__ void gliner_mean(const Value* x, const int* tokens,
                        Value* out, void*, void*, void*, void*, Params p) {
    THREAD_IDS;
    int i = ITEM, label = i / p.d, c = i % p.d;
    if (label >= p.classes) return;
    float sum = 0;
    int count = 0;
    for (int j = 0; j < p.seq; ++j) {
        int row = label * p.seq + j;
        if (tokens[row * 4 + 2]) {
            sum += float(x[row * p.d + c]);
            ++count;
        }
    }
    out[i] = narrow(sum / count);
}

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

extern "C" __global__ void gliner_lstm(const float* input, const Value* recurrent,
                        const Value* words, const int* indices,
                        Value* out, float* carry, void*, Params p) {
    THREAD_IDS;
    int index = int(group) + p.base, half_d = p.d / 2;
    int batch = index / 2, direction = index % 2, first = batch * p.words;
    __shared__ float state[2][512];
#ifdef TF_GLINER_FP32
    // GLiNER-small: 128 threads own two adjacent cells each. Load the
    // paired columns of all gates together, retaining the original j order.
    if (p.d == 512) {
        const int i = 2 * int(tid);
        const int gate = direction * 1024 + i;
        const int offset = index * 512 + i;
        state[p.seq & 1][i] = p.seq ? carry[offset] : 0.f;
        state[p.seq & 1][i+1] = p.seq ? carry[offset+1] : 0.f;
        float c0 = p.seq ? carry[offset+256] : 0.f;
        float c1 = p.seq ? carry[offset+257] : 0.f;
        __syncthreads();
        for (int step = p.seq; step < p.span; ++step) {
            const int row = first + (direction ? p.words - 1 - step : step);
            float h0 = 0.f, h1 = 0.f;
            if (indices[row] >= 0) {
                float2 g[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    g[k] = *reinterpret_cast<const float2*>(input + row * 2048 + gate + k * 256);
                #pragma unroll 8
                for (int j = 0; j < 256; ++j) {
                    const float x = state[step & 1][j];
                    const float* w = recurrent + j * 2048 + gate;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 pair = __ldg(reinterpret_cast<const float2*>(w + k * 256));
                        g[k].x += x * pair.x;
                        g[k].y += x * pair.y;
                    }
                }
                c0 = sigmoid(g[1].x) * c0 + sigmoid(g[0].x) * tanhf(g[2].x);
                c1 = sigmoid(g[1].y) * c1 + sigmoid(g[0].y) * tanhf(g[2].y);
                h0 = sigmoid(g[3].x) * tanhf(c0);
                h1 = sigmoid(g[3].y) * tanhf(c1);
            }
            state[(step + 1) & 1][i] = h0;
            state[(step + 1) & 1][i+1] = h1;
            const int dst = row * 512 + direction * 256 + i;
            out[dst] = (p.mode ? words[dst] : 0.f) + h0;
            out[dst+1] = (p.mode ? words[dst+1] : 0.f) + h1;
            __syncthreads();
        }
        if (p.span < p.words) {
            carry[offset] = state[p.span & 1][i];
            carry[offset+1] = state[p.span & 1][i+1];
            carry[offset+256] = c0;
            carry[offset+257] = c1;
        }
        return;
    }
#endif
    __shared__ float cell[512];
    for (int i = int(tid); i < half_d; i += 128) {
        state[p.seq % 2][i] = p.seq ? carry[index * p.d + i] : 0;
        cell[i] = p.seq ? carry[index * p.d + half_d + i] : 0;
    }
    __syncthreads();
    for (int step = p.seq; step < p.span; ++step) {
        int row = first + (direction ? p.words - 1 - step : step);
        for (int i = int(tid); i < half_d; i += 128) {
            float g[4] = {};
            if (indices[row] >= 0) {
                int gate = direction * 4 * half_d + i;
                for (int k = 0; k < 4; ++k)
                    g[k] = input[row * 4 * p.d + gate + k * half_d];
                for (int j = 0; j < half_d; ++j) {
                    const Value* w = recurrent + j * 4 * p.d + gate;
                    for (int k = 0; k < 4; ++k)
                        g[k] += state[step % 2][j] * float(w[k * half_d]);
                }
                cell[i] = sigmoid(g[1]) * cell[i] + sigmoid(g[0]) * tanhf(g[2]);
            }
            float h = indices[row] >= 0 ? sigmoid(g[3]) * tanhf(cell[i]) : 0;
            state[(step + 1) % 2][i] = h;
            int dst = row * p.d + direction * half_d + i;
            out[dst] = narrow((p.mode ? float(words[dst]) : 0.0f) + h);
        }
        __syncthreads();
    }
    if (p.span < p.words) {
        for (int i = int(tid); i < half_d; i += 128) {
            carry[index * p.d + i] = state[p.span % 2][i];
            carry[index * p.d + half_d + i] = cell[i];
        }
    }
}

// The 256-wide LSTM over whole sentences. Reading its 2 MB of weights again for every word
// takes far longer than the arithmetic, so 64 resident blocks keep them in registers. A block
// owns eight units of one direction and a warp owns one unit: lane % 4 selects the gate, and
// the eight lanes of a gate each hold 32 of its 256 weights. The hidden state goes through
// `carry`, which has room for two copies because the cells stay in the blocks.
extern "C" __global__ __launch_bounds__(256) void gliner_lstm_persistent(
    const float* input, const Value* recurrent, const Value* words, const int* indices,
    Value* out, volatile float* carry, unsigned* arrived, Params p) {
    constexpr int hidden = 256, blocks = 32, kept = 32, most = 8;
    const int lane = threadIdx.x % 32, gate = lane % 4, part = lane / 4;
    const int direction = blockIdx.x / blocks;
    const int unit = blockIdx.x % blocks * 8 + threadIdx.x / 32;
    const int row = direction * 1024 + gate * hidden + unit;
    float weight[kept];
    #pragma unroll
    for (int i = 0; i < kept; ++i) weight[i] = float(recurrent[(i * 8 + part) * 2048 + row]);
    __shared__ float state[most][hidden];
    float cell[most] = {};
    for (int step = 0; step < p.words; ++step) {
        for (int b = 0; b < p.classes; ++b)
            state[b][threadIdx.x] = step ? carry[(2 * b + direction) * 512 + step % 2 * hidden + threadIdx.x] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < most; ++b) {
            if (b >= p.classes) break;
            const int word = b * p.words + (direction ? p.words - 1 - step : step);
            float h = 0.f;
            if (indices[word] >= 0) {
                float g = part ? 0.f : input[word * 2048 + row];
                #pragma unroll
                for (int i = 0; i < kept; ++i) g = fmaf(state[b][i * 8 + part], weight[i], g);
                g += __shfl_xor_sync(0xffffffff, g, 4);
                g += __shfl_xor_sync(0xffffffff, g, 8);
                g += __shfl_xor_sync(0xffffffff, g, 16);
                g = gate == 2 ? tanhf(g) : sigmoid(g);
                const float forget = __shfl_xor_sync(0xffffffff, g, 1);
                const float update = __shfl_xor_sync(0xffffffff, g, 2);
                const float output = __shfl_xor_sync(0xffffffff, g, 3);
                // Only gate 0 sees the input, forget, cell and output gates in this order.
                cell[b] = fmaf(forget, cell[b], g * update);
                h = output * tanhf(cell[b]);
            }
            if (lane == 0) {
                const int dst = word * 512 + direction * hidden + unit;
                carry[(2 * b + direction) * 512 + (step + 1) % 2 * hidden + unit] = h;
                out[dst] = narrow((p.mode ? float(words[dst]) : 0.f) + h);
            }
        }
        tf_grid_sync(arrived, step + 1, p.words);
    }
}

extern "C" __global__ void gliner_span_sum(const float* start, const float* end,
                        const float* bias, Value* out, void*, void*, void*, Params p) {
    THREAD_IDS;
    const int i = ITEM, span = i / p.d, component = i % p.d;
    if (span >= p.rows) return;
    const int first = span / p.width, last = first + span % p.width;
    out[i] = last < p.words ? Value(fmaxf(0.f, start[first * p.d + component] +
                                                end[last * p.d + component] + bias[component])) : Value(0);
}

extern "C" __global__ void gliner_mask(const int* words, const int* labels,
                        float* out, void*, void*, void*, void*, Params p) {
    THREAD_IDS;
    int i = ITEM, span = i / p.classes;
    if (span >= p.rows) return;
    int last = span / p.width + span % p.width;
    if (last >= p.words || words[last] < 0 || (!p.mode && labels[i % p.classes] < 0))
        out[i] = -INFINITY;
}

__device__ float activate(float value, int mode) {
    if (mode == 6) return fmaxf(value, 0.0f);
    if (mode == 8) return 0.5f * value * (1.0f + tanhf(0.7978845608f * (value + 0.044715f * value * value * value)));
    if (mode != 7) return value;
#ifdef TF_GLINER_FP32
    return 0.5f * value * (1.0f + erff(value * 0.7071067812f));
#else
    float x = fabsf(value * 0.7071067812f);
    float t = 1.0f / (1.0f + 0.3275911f * x);
    float polynomial = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                        - 0.284496736f) * t + 0.254829592f) * t;
    return 0.5f * value * (1.0f + copysignf(1.0f - polynomial * expf(-x * x), value));
#endif
}

__device__ void store_value(void* out, int i, float value, int mode) {
    if (mode == 4) ((float*)out)[i] += value;
    else if (mode == 5) ((float*)out)[i] = value;
    else ((Value*)out)[i] = narrow(activate(value, mode));
}

extern "C" __global__ void gliner_epilogue(const float* raw, const float* bias,
                            void* out, void*, void*, void*, void*, Params p) {
    THREAD_IDS;
    int i = ITEM;
    if (i < p.rows * p.d) store_value(out, i, raw[i] + (p.heads ? bias[i % p.d] : 0), p.mode);
}

extern "C" __global__ void gliner_quantize(const half* src, signed char* dst, float* scales,
                                            void*, void*, void*, void*, Params p) {
    const int row = int(blockIdx.x) + p.base, lane = threadIdx.x;
    src += size_t(row) * p.d;
    dst += size_t(row) * p.d;
    float largest = 0.f;
    for (int c = lane; c < p.d; c += 32) largest = fmaxf(largest, fabsf(float(src[c])));
    const float max_value = warp_max(largest);
    const float scale = max_value > 0.f ? max_value / 127.f : 1.f;
    if (lane == 0) scales[row] = scale;
    const float inv = 1.f / scale;
    for (int c = lane; c < p.d; c += 32)
        dst[c] = static_cast<signed char>(__float2int_rn(float(src[c]) * inv));
}

extern "C" __global__ void gliner_dequantize(const int* src, const float* xscale, const float* wscale,
    const float* bias, void* out, void*, void*, Params p) {
    THREAD_IDS;
    const int i = ITEM;
    if (i >= p.rows * p.d) return;
    const int c = i % p.d;
    const float value = float(src[i]) * (xscale[i / p.d] * wscale[c]) + bias[c];
    store_value(out, i, value, p.mode);
}
