// SPDX-License-Identifier: MIT
// Resize, crop and normalize 8-bit RGB photos with the integers of the host libraries (see tf_photo.h).
// Two passes: along the rows and then along the columns, or the other way round, with 8-bit pixels between them. A table holds
// the normalized value of every byte. One launch does a pass of all photos, and every block belongs to one of them.
#include <cuda_fp16.h>

struct PhotoAxis { const int* first; const int* count; const int* taps; int width, bits; };  // taps[out][width]
struct PhotoItem {  // `turned`: the first pass goes along the columns
    const unsigned char* src; unsigned char* mid; void* out; const float* table;
    PhotoAxis a, b;
    int stride, mid_w, mid_h, out_w, out_h, turned, block_a, block_b;
};
struct PhotoItems { const PhotoItem* items; int count, f16; };

static __device__ __forceinline__ int photo_byte(int sum, int bits) { return max(0, min(255, sum >> bits)); }

// The photo of this block: the last one whose first block is not behind it.
template <bool SECOND> static __device__ __forceinline__ PhotoItem photo_of(const PhotoItems& all, int& i) {
    int lo = 0, hi = all.count - 1;
    while (lo < hi) {
        const int at = (lo + hi + 1) / 2;
        if ((SECOND ? all.items[at].block_b : all.items[at].block_a) <= (int)blockIdx.x) lo = at; else hi = at - 1;
    }
    const PhotoItem p = all.items[lo];
    i = ((int)blockIdx.x - (SECOND ? p.block_b : p.block_a)) * (int)blockDim.x + (int)threadIdx.x;
    return p;
}

extern "C" __global__ void photo_first(PhotoItems all) {
    int i;
    const PhotoItem p = photo_of<false>(all, i);
    if (i >= p.mid_w * p.mid_h) return;
    const int y = i / p.mid_w, x = i - y * p.mid_w, at = p.turned ? y : x, n = p.a.count[at], half = 1 << (p.a.bits - 1);
    const int* taps = p.a.taps + (size_t)at * p.a.width;
    const unsigned char* s = p.src + (size_t)(p.turned ? p.a.first[at] : y) * p.stride + 3 * (p.turned ? x : p.a.first[at]);
    const int step = p.turned ? p.stride : 3;
    int r = half, g = half, b = half;
    for (int k = 0; k < n; ++k, s += step) {
        const int w = taps[k];
        r += w * s[0]; g += w * s[1]; b += w * s[2];
    }
    reinterpret_cast<uchar4*>(p.mid)[i] = make_uchar4(photo_byte(r, p.a.bits), photo_byte(g, p.a.bits), photo_byte(b, p.a.bits), 0);
}

extern "C" __global__ void photo_second(PhotoItems all) {
    int i;
    const PhotoItem p = photo_of<true>(all, i);
    const int area = p.out_w * p.out_h;
    if (i >= area) return;
    const int y = i / p.out_w, x = i - y * p.out_w, at = p.turned ? x : y, n = p.b.count[at], half = 1 << (p.b.bits - 1);
    const int* taps = p.b.taps + (size_t)at * p.b.width;
    const uchar4* s = reinterpret_cast<const uchar4*>(p.mid) + (size_t)(p.turned ? y : p.b.first[at]) * p.mid_w + (p.turned ? p.b.first[at] : x);
    const int step = p.turned ? 1 : p.mid_w;
    int sum[3] = {half, half, half};
    for (int k = 0; k < n; ++k, s += step) {
        const int w = taps[k];
        const uchar4 v = *s;
        sum[0] += w * v.x; sum[1] += w * v.y; sum[2] += w * v.z;
    }
    for (int c = 0; c < 3; ++c) {
        const float v = p.table[c * 256 + photo_byte(sum[c], p.b.bits)];
        if (all.f16) reinterpret_cast<__half*>(p.out)[c * area + i] = __float2half(v);
        else reinterpret_cast<float*>(p.out)[c * area + i] = v;
    }
}

// The class of every pixel of a photo: the scores of a small map, enlarged with bilinear weights as PyTorch does it, and the
// first of the largest. First the scores of one place are put next to each other, then every pixel reads four places.
struct PhotoScores { const void* scores; void* turned; unsigned char *out, *seen; int classes, wide, h, w, out_h, out_w; };  // wide: classes, a multiple of 4

// A block of 256 threads turns 64 places x 16 classes in shared memory, so that it reads and writes whole pieces of the memory.
template <class T> static __device__ __forceinline__ void scores_turn(const PhotoScores& p) {
    __shared__ __align__(16) unsigned char tile[64 * 16 * sizeof(T)];
    const int me = (int)threadIdx.x, area = p.w * p.h, from = (int)blockIdx.x * 64, first = (int)blockIdx.y * 16;
    T* const t = reinterpret_cast<T*>(tile);
    const int column = me & 63, row = (me >> 6) * 4, i = from + column;
    if (i < area) {
        const T* s = static_cast<const T*>(p.scores) + i;
        for (int j = row; j < row + 4; ++j) t[column * 16 + j] = first + j < p.classes ? s[(size_t)(first + j) * area] : T(0.0f);
    }
    __syncthreads();
    const int place = me >> 2, k = (me & 3) * 4;
    if (from + place < area && first + k < p.wide) {
        T* d = static_cast<T*>(p.turned) + (size_t)(from + place) * p.wide + first + k;
        if (sizeof(T) == 2) *reinterpret_cast<uint2*>(d) = *reinterpret_cast<const uint2*>(t + place * 16 + k);
        else *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(t + place * 16 + k);
    }
}
extern "C" __global__ void scores_turn_f16(PhotoScores p) { scores_turn<__half>(p); }
extern "C" __global__ void scores_turn_f32(PhotoScores p) { scores_turn<float>(p); }

static __device__ __forceinline__ float4 scores_at(const float* s, int k) { return reinterpret_cast<const float4*>(s)[k]; }
static __device__ __forceinline__ float4 scores_at(const __half* s, int k) {
    const uint2 v = reinterpret_cast<const uint2*>(s)[k];
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

// Blocks of 32 x 8 pixels, so that the places they read are few.
template <class T> static __device__ __forceinline__ void scores_pick(const PhotoScores& p) {
    __shared__ unsigned int here_bits[8];
    const int me = (int)(threadIdx.y * 32 + threadIdx.x), x = (int)(blockIdx.x * 32 + threadIdx.x), y = (int)(blockIdx.y * 8 + threadIdx.y);
    if (me < 8) here_bits[me] = 0u;
    __syncthreads();
    if (x < p.out_w && y < p.out_h) {
        const float fx = fmaxf(((float)x + 0.5f) * ((float)p.w / (float)p.out_w) - 0.5f, 0.0f), fy = fmaxf(((float)y + 0.5f) * ((float)p.h / (float)p.out_h) - 0.5f, 0.0f);
        const int x0 = min((int)fx, p.w - 1), y0 = min((int)fy, p.h - 1), x1 = min(x0 + 1, p.w - 1), y1 = min(y0 + 1, p.h - 1);
        const float wx = fx - (float)x0, wy = fy - (float)y0;
        const float a = (1.0f - wy) * (1.0f - wx), b = (1.0f - wy) * wx, c = wy * (1.0f - wx), d = wy * wx;
        const T* s = static_cast<const T*>(p.turned);
        const T *sa = s + (size_t)(y0 * p.w + x0) * p.wide, *sb = s + (size_t)(y0 * p.w + x1) * p.wide;
        const T *sc = s + (size_t)(y1 * p.w + x0) * p.wide, *sd = s + (size_t)(y1 * p.w + x1) * p.wide;
        float best = 0.0f;
        int at = -1;
        for (int k = 0; k < p.wide / 4; ++k) {
            const float4 va = scores_at(sa, k), vb = scores_at(sb, k), vc = scores_at(sc, k), vd = scores_at(sd, k);
            const float v[4] = {a * va.x + b * vb.x + c * vc.x + d * vd.x, a * va.y + b * vb.y + c * vc.y + d * vd.y,
                                a * va.z + b * vb.z + c * vc.z + d * vd.z, a * va.w + b * vb.w + c * vc.w + d * vd.w};
            for (int j = 0; j < 4; ++j) {
                const int kind = 4 * k + j;
                // Match Transformers FP16 bilinear output rounding before argmax so tie-breaking agrees with the SDK.
                const float val = (sizeof(T) == 2) ? __half2float(__float2half(v[j])) : v[j];
                // The first one wins a tie, and the first that is not a number wins over all numbers.
                if (kind < p.classes && (at < 0 || (best == best && !(val <= best)))) { best = val; at = kind; }
            }
        }
        p.out[(size_t)y * p.out_w + x] = (unsigned char)at;
        atomicOr(&here_bits[at >> 5], 1u << (at & 31));
    }
    __syncthreads();
    if ((here_bits[me >> 5] >> (me & 31)) & 1u) {
        atomicOr(reinterpret_cast<unsigned int*>(p.seen) + (me >> 2), 1u << ((me & 3) * 8));
    }
}
extern "C" __global__ void scores_pick_f16(PhotoScores p) { scores_pick<__half>(p); }
extern "C" __global__ void scores_pick_f32(PhotoScores p) { scores_pick<float>(p); }

// The people of a photo, each warped to one size with the bits of scipy.ndimage.affine_transform (order 1, zeros outside, no rotation).
// SciPy computes in FP64 and rounds after every product and sum, so nothing here may be fused.
struct PhotoPeople {
    const unsigned char* src; const int* row_at; const double* boxes; void* out;  // boxes[person]: step and shift of the rows, then of the columns
    int stride, first_row, first_col, w, h, people, out_w, out_h, f16, pad;
    float table[3][256];
};

extern "C" __global__ void photo_people(PhotoPeople p) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x), area = p.out_w * p.out_h, person = i / area;
    if (person >= p.people) return;
    const int at = i - person * area, y = at / p.out_w, x = at - y * p.out_w;
    const double* box = p.boxes + 4 * (size_t)person;
    const double row = __dadd_rn(box[1], __dmul_rn((double)y, box[0])), col = __dadd_rn(box[3], __dmul_rn((double)x, box[2]));
    int value[3] = {0, 0, 0};
    if (row >= 0.0 && row <= (double)(p.h - 1) && col >= 0.0 && col <= (double)(p.w - 1)) {
        const double row0 = floor(row), col0 = floor(col);
        // The last weight is what the first one leaves, which is not always the fraction itself.
        const double wy0 = __dsub_rn(1.0, __dsub_rn(row, row0)), wy1 = __dsub_rn(1.0, wy0);
        const double wx0 = __dsub_rn(1.0, __dsub_rn(col, col0)), wx1 = __dsub_rn(1.0, wx0);
        const int y0 = (int)row0, x0 = (int)col0, right = x0 + 1 < p.w ? 3 : 0;  // past the edge the weight is zero
        const unsigned char* a = p.src + (size_t)p.row_at[y0 - p.first_row] * p.stride + 3 * (x0 - p.first_col);
        const unsigned char* b = p.src + (size_t)p.row_at[min(y0 + 1, p.h - 1) - p.first_row] * p.stride + 3 * (x0 - p.first_col);
        for (int c = 0; c < 3; ++c) {
            double t = __dmul_rn(__dmul_rn((double)a[c], wy0), wx0);
            t = __dadd_rn(t, __dmul_rn(__dmul_rn((double)a[c + right], wy0), wx1));
            t = __dadd_rn(t, __dmul_rn(__dmul_rn((double)b[c], wy1), wx0));
            t = __dadd_rn(t, __dmul_rn(__dmul_rn((double)b[c + right], wy1), wx1));
            value[c] = t > 0.0 ? min((int)__dadd_rn(t, 0.5), 255) : 0;
        }
    }
    for (int c = 0; c < 3; ++c) {
        const float v = p.table[c][value[c]];
        const size_t to = ((size_t)person * 3 + c) * area + at;
        if (p.f16) reinterpret_cast<__half*>(p.out)[to] = __float2half(v);
        else reinterpret_cast<float*>(p.out)[to] = v;
    }
}

// The first of the largest values of every heatmap, and the seven values around it of what scipy.ndimage.gaussian_filter makes of the
// maps: FP64 sums along the columns, rounded to FP32, then along the rows. The seven places are those that the post-processing reads
// from the flat array of all maps, each with an edge of one place around it. Without a value above zero the peak is at (-1, -1), and
// the places before it lie in the map before, or at the end of the last one.
#define PEAK_RADIUS 16
struct PosePeak { float best; int at; float around[7]; int nan; };
struct PosePeaks { const float* maps; PosePeak* out; int count, h, w, radius; double weights[PEAK_RADIUS + 1]; };

// d c b a | a b c d | d c b a
static __device__ __forceinline__ int pose_mirror(int i, int n) {
    if (i >= 0 && i < n) return i;
    i %= 2 * n;
    if (i < 0) i += 2 * n;
    return i < n ? i : 2 * n - 1 - i;
}

extern "C" __global__ void pose_peaks(PosePeaks p) {
    __shared__ float top[256], column[7][2 * PEAK_RADIUS + 1], done[7];
    __shared__ int top_at[256], missing;
    const int me = (int)threadIdx.x, map = (int)blockIdx.x, area = p.h * p.w;
    const float* s = p.maps + (size_t)map * area;
    if (me == 0) missing = 0;
    __syncthreads();
    float best = 0.0f;
    int at = area;  // nothing seen yet
    for (int i = me; i < area; i += 256) {
        const float v = s[i];
        if (v != v) missing = 1;
        if (v > best || at == area) { best = v; at = i; }
    }
    top[me] = best;
    top_at[me] = at;
    __syncthreads();
    for (int half = 128; half; half >>= 1) {
        if (me < half) {
            const float v = top[me + half];
            const int i = top_at[me + half];
            if (i < area && (v > top[me] || (v == top[me] && i < top_at[me]) || top_at[me] == area)) { top[me] = v; top_at[me] = i; }
        }
        __syncthreads();
    }
    best = top[0];
    at = top_at[0];

    const int r = p.radius, taps = 2 * r + 1, wide = p.w + 2, padded = wide * (p.h + 2);
    const int which = me / taps;
    if (which < 7) {
        const int px = best > 0.0f ? at % p.w : -1, py = best > 0.0f ? at / p.w : -1;
        const int away[7] = {0, 1, wide, wide + 1, -wide - 1, -1, -wide};
        long long flat = (long long)map * padded + (py + 1) * wide + px + 1 + away[which];
        if (flat < 0) flat += (long long)p.count * padded;
        const float* m = p.maps + (size_t)(flat / padded) * area;
        const int place = (int)(flat % padded), y = max(0, min(p.h - 1, place / wide - 1)), x = max(0, min(p.w - 1, place % wide - 1));
        const float* c = m + pose_mirror(x + me % taps - r, p.w);
        double sum = __dmul_rn((double)c[(size_t)y * p.w], p.weights[0]);
        for (int d = r; d > 0; --d) {
            const double pair = __dadd_rn((double)c[(size_t)pose_mirror(y - d, p.h) * p.w], (double)c[(size_t)pose_mirror(y + d, p.h) * p.w]);
            sum = __dadd_rn(sum, __dmul_rn(pair, p.weights[d]));
        }
        column[which][me % taps] = (float)sum;
    }
    __syncthreads();
    if (me < 7) {
        const float* c = column[me] + r;
        double sum = __dmul_rn((double)c[0], p.weights[0]);
        for (int d = r; d > 0; --d) sum = __dadd_rn(sum, __dmul_rn(__dadd_rn((double)c[-d], (double)c[d]), p.weights[d]));
        done[me] = (float)sum;
    }
    __syncthreads();
    if (me == 0) {
        PosePeak* out = p.out + map;
        out->best = best;
        out->at = at;
        for (int k = 0; k < 7; ++k) out->around[k] = done[k];
        out->nan = missing;
    }
}
