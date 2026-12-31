// SPDX-License-Identifier: MIT
// Shared shader body, included as NVRTC or MSL text by the owning engines.
#pragma once

inline constexpr const char* v02_shader = R"TFV02(
struct Step {
    int op, count, p[16];
};

#ifdef __METAL_VERSION__
using ResizeIndex = ulong;
#else
using ResizeIndex = unsigned long long;
#endif

GPU_FN int udp_reflect(int i, int n) {
    const int pos = (i % (2 * n) + 2 * n) % (2 * n);
    return pos < n ? pos : 2 * n - 1 - pos;
}

GPU_FN float udp_log(IN float* x, int row, int col, int h, int w, int channels, int ch) {
    const float gaussian[] = {0.498674597f, 0.228309867f, 0.021910233f, 0.000440741727f, 1.85838727e-6f, 1.64249156e-9f};
    row = row < 0 ? 0 : (row >= h ? h - 1 : row);
    col = col < 0 ? 0 : (col >= w ? w - 1 : col);
    float sum = 0;
    for (int dx = -5; dx <= 5; ++dx) {
        float vertical = 0;
        for (int dy = -5; dy <= 5; ++dy) {
            const int at = udp_reflect(row + dy, h) * w + udp_reflect(col + dx, w);
            vertical = fmaf(gaussian[dy < 0 ? -dy : dy], x[at * channels + ch], vertical);
        }
        sum = fmaf(gaussian[dx < 0 ? -dx : dx], vertical, sum);
    }
    return logf(fmaxf(0.001f, fminf(50.0f, sum)));
}

GPU_FN void evaluate(IN float* x, IN float* w, IN float* b, IN float* z,
                     OUT float* out, Step step, int i) {
    const int m = step.p[0], d = step.p[1], c = step.p[2];
    switch (step.op) {
    case 0: { // turn_mean: [frames, width] and [width] -> probability
        float sum = 0;
        for (int k = 0; k < m * d; ++k) sum = fmaf(x[k], w[k % d], sum);
        out[0] = 1.0f / (1.0f + expf(-(sum / float(m) + b[0])));
        break;
    }
    case 1: { // udp: [height, width, channels] -> [channels, 3]
        int best = 0;
        float score = x[i];
        bool flat = true;
        for (int q = 0; q < m * d; ++q) {
            const float sample = x[q * c + i];
            if (!isfinite(sample)) { score = AS_FLOAT(0x7fc00000); break; }
            if (sample > score) { best = q; score = sample; }
            flat = flat && sample == x[i];
        }
        float px = -1, py = -1;
        if (score > 0) {
            const int col = best % d, row = best / d;
            px = float(col);
            py = float(row);
            if (!flat) {
                const float mid = udp_log(x, row, col, m, d, c, i);
                const float left = udp_log(x, row, col - 1, m, d, c, i);
                const float right = udp_log(x, row, col + 1, m, d, c, i);
                const float top = udp_log(x, row - 1, col, m, d, c, i);
                const float bottom = udp_log(x, row + 1, col, m, d, c, i);
                const float dx = (right - left) * 0.5f, dy = (bottom - top) * 0.5f;
                const float xx = right + left - 2 * mid + 1.1920929e-7f;
                const float yy = bottom + top - 2 * mid + 1.1920929e-7f;
                const float down = udp_log(x, row + 1, col + 1, m, d, c, i);
                const float up = udp_log(x, row - 1, col - 1, m, d, c, i);
                const float xy = ((down - right - bottom + mid) + (up - left - top + mid)) * 0.5f;
                const float det = xx * yy - xy * xy;
                if (det != 0) {
                    px += (xy * dy - yy * dx) / det;
                    py += (xy * dx - xx * dy) / det;
                }
            }
        }
        out[i * 3] = px;
        out[i * 3 + 1] = py;
        out[i * 3 + 2] = score;
        break;
    }
    case 2: { // l2: [width] -> [width]
        float sum = 0;
        for (int k = 0; k < m; ++k) sum = fmaf(x[k], x[k], sum);
        out[i] = isnan(sum) ? sum : x[i] / fmaxf(sqrtf(sum), 1e-12f);
        break;
    }
    case 3: { // linear: [rows, width] x [out, width]
        const int row = i / c, col = i % c;
        float sum = b[col];
        for (int k = 0; k < d; ++k) sum = fmaf(x[row * d + k], w[col * d + k], sum);
        out[i] = sum;
        break;
    }
    case 4: { // layer/rms norm, optional residual; shifted mean for layer norm
        const int row = (i / d) * d;
        const float h = x[i] + (step.p[3] ? z[i] : 0);
        const float shift = c ? 0 : x[row] + (step.p[3] ? z[row] : 0);
        float mean = 0, m2 = 0;
        for (int k = 0; k < d; ++k) {
            const float a = x[row + k] + (step.p[3] ? z[row + k] : 0) - shift;
            mean += a;
            m2 = fmaf(a, a, m2);
        }
        mean = c ? 0 : mean / float(d);
        const float variance = fmaf(-mean, mean, m2 / float(d));
        const float rstd = 1.0f / sqrtf(variance + AS_FLOAT(step.p[4]));
        out[i] = fmaf(h - shift, rstd, -mean * rstd) * w[i % d] + b[i % d];
        break;
    }
    case 5: { // add/separable broadcast
        out[i] = x[i] + w[i % m];
        break;
    }
    case 6: { // activation
        const float f = x[i];
        if (m == 0) out[i] = isnan(f) ? f : fmaxf(0, f);
        if (m == 1) out[i] = f * (0.5f + 0.5f * erff(f * 0.7071067811865475f));
        if (m == 2) out[i] = (f / (1 + expf(-f))) * w[i];
        if (m == 3) out[i] = f < 0 ? f * w[i % d] : f;
        if (m == 4) out[i] = tanhf(f);
        if (m == 5) out[i] = 1 / (1 + expf(-f));
        break;
    }
    case 7: { // NHWC convolution or transposed convolution
        const int oh = c, ow = step.p[3], ci = step.p[4], co = step.p[5];
        const int kh = step.p[6], kw = step.p[7], sy = step.p[8], sx = step.p[9];
        const int py = step.p[10], px = step.p[11], groups = step.p[12];
        const int transposed = step.p[13];
        const int out_c = i % co, out_x = i / co % ow, out_y = i / (co * ow) % oh;
        const int width = ci / groups, base = out_c / (co / groups) * width;
        float sum = b[out_c];
        for (int ky = 0; ky < kh; ++ky) {
            int iy = transposed ? out_y + py - ky : out_y * sy + ky - py;
            if (transposed) { if (iy % sy) continue; iy /= sy; }
            if (iy < 0 || iy >= m) continue;
            for (int kx = 0; kx < kw; ++kx) {
                int ix = transposed ? out_x + px - kx : out_x * sx + kx - px;
                if (transposed) { if (ix % sx) continue; ix /= sx; }
                if (ix < 0 || ix >= d) continue;
                const int in_at = (iy * d + ix) * ci + base;
                const int weight_at = ((out_c * kh + ky) * kw + kx) * width;
                for (int j = 0; j < width; ++j) sum = fmaf(x[in_at + j], w[weight_at + j], sum);
            }
        }
        out[i] = sum;
        break;
    }
    case 8: { // NHWC resize, align_corners or half-pixel bilinear; nearest for FPN
        const int ow = step.p[3], channels = step.p[4], mode = step.p[5];
        if (m == c && d == ow) { out[i] = x[i]; break; }
        const int ox = i / channels % ow, oy = i / (ow * channels);
        const int ch = i % channels;
        if (mode == 2) {
            const int iy = int(ResizeIndex(oy) * m / c), ix = int(ResizeIndex(ox) * d / ow);
            out[i] = x[(iy * d + ix) * channels + ch];
            break;
        }
        const float y = mode == 1 ? float(oy) * float(m - 1) / float(c > 1 ? c - 1 : 1)
                                  : fmaxf(0, (float(oy) + 0.5f) * float(m) / float(c) - 0.5f);
        const float xx = mode == 1 ? float(ox) * float(d - 1) / float(ow > 1 ? ow - 1 : 1)
                                   : fmaxf(0, (float(ox) + 0.5f) * float(d) / float(ow) - 0.5f);
        const int y0 = int(y) < m ? int(y) : m - 1, x0 = int(xx) < d ? int(xx) : d - 1;
        const int y1 = y0 + 1 < m ? y0 + 1 : y0, x1 = x0 + 1 < d ? x0 + 1 : x0;
        const float a = x[(y0 * d + x0) * channels + ch], b0 = x[(y0 * d + x1) * channels + ch];
        const float a1 = x[(y1 * d + x0) * channels + ch], b1 = x[(y1 * d + x1) * channels + ch];
        const float top = fmaf(xx - float(x0), b0 - a, a);
        const float bottom = fmaf(xx - float(x0), b1 - a1, a1);
        out[i] = fmaf(y - float(y0), bottom - top, top);
        break;
    }
    case 9: { // GQA with FP32 online softmax, [sequence, heads, D]
        const int kv_heads = step.p[3], width = step.p[4], causal = step.p[5];
        const int query = i / (c * width), qh = i / width % c, dim = i % width;
        const int kh = qh / (c / kv_heads);
        int end = causal ? query + 1 : d;
        if (step.p[6] && z[0] < float(end)) end = int(z[0]);
        const int q_off = (query * c + qh) * width;
        const float scale = 1.0f / sqrtf(float(width));
        float peak = -3.402823466e38f, den = 0, value = 0;
        for (int j = 0; j < end; ++j) {
            const int kv_off = (j * kv_heads + kh) * width;
            float dot = 0;
            for (int k = 0; k < width; ++k) dot = fmaf(x[q_off + k], w[kv_off + k], dot);
            dot *= scale;
            const float next = fmaxf(peak, dot);
            const float previous = expf(peak - next), current = expf(dot - next);
            den = fmaf(previous, den, current);
            value = fmaf(previous, value, current * b[kv_off + dim]);
            peak = next;
        }
        out[i] = value / den;
        break;
    }
    case 10: { // split-half RoPE with an unrotated tail for odd D
        const int rotated = step.p[3], half_dim = rotated / 2;
        const int dim = i % c, row = i / (c * d);
        if (dim >= rotated) { out[i] = x[i]; break; }
        const bool right = dim >= half_dim;
        const int freq = (row * half_dim + dim % half_dim) * 2;
        const float paired = x[right ? i - half_dim : i + half_dim];
        out[i] = fmaf(x[i], w[freq], (right ? paired : -paired) * w[freq + 1]);
        break;
    }
    case 11: { // token embedding, token IDs as exact float32 integers
        const float id = x[i / d];
        out[i] = id >= 0 && id < float(c) && id == floorf(id) ? w[int(id) * d + i % d] : NAN_VALUE;
        break;
    }
    case 12: { // slice with independent input and output row widths
        out[i] = x[i / d * c + i % d + step.p[3]];
        break;
    }
    case 13: { // softmax along each row
        const int start = i / m * m;
        float peak = -3.402823466e38f, den = 0;
        for (int k = 0; k < m; ++k) peak = fmaxf(peak, x[start + k]);
        for (int k = 0; k < m; ++k) den += expf(x[start + k] - peak);
        out[i] = expf(x[i] - peak) / den;
        break;
    }
    case 14: { // attentive or mean time pooling
        float sum = 0;
        for (int j = 0; j < m; ++j) sum = fmaf(x[j * d + i], c ? w[j] : 1.0f / float(m), sum);
        out[i] = sum;
        break;
    }
    case 15: { // NHWC -> NCHW
        const int pixel = i % (m * d), channel = i / (m * d);
        out[i] = x[pixel * c + channel];
        break;
    }
    case 16: { // affine
        out[i] = fmaf(x[i], w[i % m], b[i % m]);
        break;
    }
    case 17: { // last row
        out[i] = x[(m - 1) * d + i];
        break;
    }
    case 18: { // channelwise time norm (Wav2Vec2 feature extractor)
        const int channel = i % d;
        float mean = 0, sq = 0;
        for (int j = 0; j < m; ++j) mean += x[j * d + channel];
        mean /= float(m);
        for (int j = 0; j < m; ++j) {
            const float delta = x[j * d + channel] - mean;
            sq = fmaf(delta, delta, sq);
        }
        out[i] = (x[i] - mean) / sqrtf(sq / float(m) + 1e-5f) * w[channel] + b[channel];
        break;
    }
    case 20: { // concatenate flat outputs
        out[i] = i < m ? x[i] : w[i - m];
        break;
    }

    case 19: { // NCHW -> NHWC
        const int pixel = i / c, channel = i % c;
        out[i] = x[channel * m * d + pixel];
        break;
    }
    case 21: { // last-token probability over the complete vocabulary
        float peak = -3.402823466e38f, den = 0;
        for (int j = 0; j < m; ++j) peak = fmaxf(peak, x[j]);
        for (int j = 0; j < m; ++j) den += expf(x[j] - peak);
        out[i] = expf(x[d] - peak) / den;
        break;
    }
    case 22: { // spatial max pool
        const int channels = step.p[4], width = step.p[3];
        const int ox = i / channels % width, oy = i / (width * channels);
        const int sy = step.p[7], sx = step.p[8], py = step.p[9], px = step.p[10];
        float best = -3.402823466e38f;
        for (int ky = 0; ky < step.p[5]; ++ky) {
            const int iy = oy * sy + ky - py;
            if (iy < 0 || iy >= m) continue;
            for (int kx = 0; kx < step.p[6]; ++kx) {
                const int ix = ox * sx + kx - px;
                if (ix >= 0 && ix < d) best = fmaxf(best, x[(iy * d + ix) * channels + i % channels]);
            }
        }
        out[i] = best;
        break;
    }
    case 24: { // upstream Wav2Vec2 convolution length or training pooling length
        const int valid = int(x[0]);
        int len = valid;
        if (m) {
            for (int j = 0; j < 7; ++j) len = len >= step.p[2 + j]
                ? (len - step.p[2 + j]) / step.p[9 + j] + 1 : 0;
        } else {
            len = (valid * c + d - 1) / d;
        }
        out[i] = float(len);
        break;
    }
    case 25: {
        out[i] = float(i / m) < w[0] ? x[i] : (d ? -1e9f : 0.0f);
        break;
    }
    }
}

GPU_FN float im2col(IN float* x, Step step, int i) {
    const int h = step.p[0], w = step.p[1], ow = step.p[3], ci = step.p[4];
    const int kh = step.p[6], kw = step.p[7], sy = step.p[8], sx = step.p[9];
    const int py = step.p[10], px = step.p[11], transposed = step.p[13];
    const int row = i / (ci * kh * kw);
    const int ky = (i / (ci * kw)) % kh, kx = (i / ci) % kw;
    const int oy = row / ow, ox = row % ow;
    int iy = oy * sy + ky - py, ix = ox * sx + kx - px;
    if (transposed) {
        iy = oy + py - ky; ix = ox + px - kx;
        if (iy % sy || ix % sx) return 0;
        iy /= sy; ix /= sx;
    }
    return iy >= 0 && iy < h && ix >= 0 && ix < w ? x[(iy * w + ix) * ci + i % ci] : 0;
}


GPU_FN float rope_value(IN float* packed, IN float* factors, int index, int row, int d, int rotated) {
    if (d >= rotated) return packed[index];
    const int half_d = rotated / 2;
    const bool right = d >= half_d;
    const int frequency = row * rotated + (d % half_d) * 2;
    return fmaf(packed[index], factors[frequency],
                (right ? packed[index - half_d] : -packed[index + half_d]) * factors[frequency + 1]);
}

template<typename T>
GPU_FN void scatter_packed(IN float* packed, IN float* factors, OUT T* q, OUT T* k, OUT T* v,
                           Step step, int i) {
    const int seq = step.p[0], q_heads = step.p[2], kv_heads = step.p[3], width = step.p[4];
    const int heads = q_heads + 2 * kv_heads;
    const int row = i / (heads * width), head = i / width % heads, d = i % width;
    if (head < q_heads + kv_heads) {
        const T value = T(rope_value(packed, factors, i, row, d, step.p[6]));
        if (head < q_heads) q[(head * seq + row) * width + d] = value;
        else k[((head - q_heads) * seq + row) * width + d] = value;
    } else {
        v[((head - q_heads - kv_heads) * seq + row) * width + d] = T(packed[i]);
    }
}

template<typename T, bool HeadMajor, bool Packed>
GPU_FN void attention_warp(IN T* q, IN T* k, IN T* v, IN float* packed, IN float* factors, IN float* limit,
                           OUT float* out, Step step, int row_head, int lane) {
    constexpr int lanes = 32, registers = 4;
    const int query_heads = step.p[2], kv_heads = step.p[3], width = step.p[4];
    const int row = row_head / query_heads, h = row_head % query_heads;
    const int kh = h / (query_heads / kv_heads);
    const int total = query_heads + 2 * kv_heads, rotated = step.p[6];
    const int dst = row_head * width;
    int end = step.p[5] ? row + 1 : step.p[1];
    if (!Packed && !HeadMajor && step.p[6] && limit[0] < float(end)) end = int(limit[0]);
    const int q_off = HeadMajor ? (h * step.p[0] + row) * width : dst;
    const float scale = 1.0f / sqrtf(float(width));
    float query[registers] = {}, acc[registers] = {};
    for (int j = 0; j < registers; ++j) {
        const int d = j * lanes + lane;
        if (d >= width) continue;
        query[j] = Packed ? rope_value(packed, factors, (row * total + h) * width + d, row, d, rotated)
                          : float(q[q_off + d]);
    }
    float max_score = -3.402823466e38f, den = 0;
    for (int key = 0; key < end; ++key) {
        const int kv_off = HeadMajor ? (kh * step.p[1] + key) * width : (key * kv_heads + kh) * width;
        const int p_off = (key * total + query_heads + kh) * width;
        float score = 0;
        for (int j = 0; j < registers; ++j) {
            const int d = j * lanes + lane;
            if (d >= width) continue;
            const float key_value = Packed ? rope_value(packed, factors, p_off + d, key, d, rotated)
                                           : float(k[kv_off + d]);
            score = fmaf(query[j], key_value, score);
        }
        score = WARP_SUM(score) * scale;
        const float peak = fmaxf(max_score, score);
        const float past = expf(max_score - peak), present = expf(score - peak);
        for (int j = 0; j < registers; ++j) {
            const int d = j * lanes + lane;
            if (d >= width) continue;
            const float value = Packed ? packed[p_off + kv_heads * width + d] : float(v[kv_off + d]);
            acc[j] = fmaf(past, acc[j], present * value);
        }
        den = fmaf(past, den, present);
        max_score = peak;
    }
    for (int j = 0; j < registers; ++j) {
        const int d = j * lanes + lane;
        if (d < width) out[dst + d] = acc[j] / den;
    }
}
)TFV02";
