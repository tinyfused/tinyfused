// SPDX-License-Identifier: Apache-2.0
#pragma once

// Compiled into each host library and prepended to its runtime shader. The
// backend supplies the address spaces, SIMD reductions, and kernel entry points.
inline constexpr const char* tf_rf_detr_gpu_source = R"RF(
struct Params { int work, base, v[16]; float epsilon; };

RF_FN int rf_min(int a, int b) { return a < b ? a : b; }
RF_FN int rf_max(int a, int b) { return a > b ? a : b; }
RF_FN int rf_clamp(int a, int hi) { return rf_min(rf_max(a, 0), hi); }
RF_FN float rf_mix(float a, float b, float t) { return a + (b - a) * t; }
RF_FN float rf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
RF_FN float rf_act(float x, int op) {
    if (op == 1) return x * rf_sigmoid(x);
    if (op == 6) return fmax(x, 0.0f);
    if (op == 7) {
        float a = fabs(x) * 0.7071067811865475f;
        float t = 1.0f / (1.0f + 0.3275911f * a);
        float erf_a = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) *
                             t - 0.284496736f) * t + 0.254829592f) * t) * exp(-a * a);
        return 0.5f * x * (1.0f + (x < 0.0f ? -erf_a : erf_a));
    }
    return x;
}

RF_FN float4 rf_plus4(float4 a, float4 b) {
    return rf_make4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

RF_FN float4 rf_times4(float4 a, float b) {
    return rf_make4(a.x * b, a.y * b, a.z * b, a.w * b);
}

RF_FN float4 rf_mix4(float4 a, float4 b, float t) {
    return rf_make4(rf_mix(a.x, b.x, t), rf_mix(a.y, b.y, t),
                    rf_mix(a.z, b.z, t), rf_mix(a.w, b.w, t));
}

RF_FN float4 rf_pixel(RF_IN void* raw, int i, int dtype) {
    if (dtype) {
        RF_IN float* f = (RF_IN float*)raw + i * 3;
        return rf_make4(f[0], f[1], f[2], 0);
    }
    RF_IN unsigned char* u = (RF_IN unsigned char*)raw + i * 3;
    return rf_make4(float(u[0]) / 255.0f, float(u[1]) / 255.0f, float(u[2]) / 255.0f, 0);
}

RF_FN void patch(int i, Params p, RF_OUT half* out, RF_IN void* image) {
    int patch = p.v[2], grid_w = p.v[1];
    int row = i / (patch * patch), px = i % patch, py = i / patch % patch;
    int h = p.v[3], w = p.v[4], dtype = p.v[5];
    float scale_x = float(w) / float(grid_w * patch);
    float scale_y = float(h) / float(p.v[0] * patch);
    float x = (float(row % grid_w * patch + px) + 0.5f) * scale_x - 0.5f;
    float y = (float(row / grid_w * patch + py) + 0.5f) * scale_y - 0.5f;
    float4 value;
    if (scale_x <= 1.0f && scale_y <= 1.0f) {
        int ix = int(floor(x)), iy = int(floor(y));
        int lo = rf_clamp(iy, h - 1) * w;
        int hi = rf_clamp(iy + 1, h - 1) * w;
        int a = rf_clamp(ix, w - 1), b = rf_clamp(ix + 1, w - 1);
        float4 first = rf_mix4(rf_pixel(image, lo + a, dtype), rf_pixel(image, lo + b, dtype), x - float(ix));
        float4 second = rf_mix4(rf_pixel(image, hi + a, dtype), rf_pixel(image, hi + b, dtype), x - float(ix));
        value = rf_mix4(first, second, y - float(iy));
    } else {
        // Widen the triangular filter when shrinking the source.
        float sx = fmax(1.0f, scale_x), sy = fmax(1.0f, scale_y);
        int start_x = rf_clamp(int(ceil(x - sx)), w - 1);
        int end_x = rf_clamp(int(floor(x + sx)), w - 1);
        int start_y = rf_clamp(int(ceil(y - sy)), h - 1);
        int end_y = rf_clamp(int(floor(y + sy)), h - 1);
        float sum = 0.0f;
        value = rf_make4(0, 0, 0, 0);
        for (int iy = start_y; iy <= end_y; ++iy) {
            float wy = fmax(0.0f, 1.0f - fabs(y - float(iy)) / sy);
            for (int ix = start_x; ix <= end_x; ++ix) {
                float weight = wy * fmax(0.0f, 1.0f - fabs(x - float(ix)) / sx);
                value = rf_plus4(value, rf_times4(rf_pixel(image, iy * w + ix, dtype), weight));
                sum += weight;
            }
        }
        value = rf_make4(value.x / sum, value.y / sum, value.z / sum, 0);
    }
    out[i * 3] = half((value.x - 0.485f) / 0.229f);
    out[i * 3 + 1] = half((value.y - 0.456f) / 0.224f);
    out[i * 3 + 2] = half((value.z - 0.406f) / 0.225f);
}

RF_FN float rf_cubic(float x, float a) {
    x = fabs(x);
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

RF_FN float rf_position(RF_IN half* pos, int y, int x, int h, int w,
                        int ph, int pw, int d, int c) {
    if (h == ph && w == pw) return float(pos[(1 + y * w + x) * d + c]);
    const float sy = float(ph) / float(h), sx = float(pw) / float(w);
    const float iy = (float(y) + 0.5f) * sy - 0.5f;
    const float ix = (float(x) + 0.5f) * sx - 0.5f;
    float fy = fmax(1.0f, sy), fx = fmax(1.0f, sx);
    int min_y = rf_max(0, int(ceil(iy - 2.0f * fy)));
    int min_x = rf_max(0, int(ceil(ix - 2.0f * fx)));
    int max_y = rf_min(ph - 1, int(floor(iy + 2.0f * fy)));
    int max_x = rf_min(pw - 1, int(floor(ix + 2.0f * fx)));
    float value = 0.0f, total = 0.0f;
    for (int row = min_y; row <= max_y; ++row) {
        float wy = rf_cubic((iy - float(row)) / fy, -0.5f);
        for (int col = min_x; col <= max_x; ++col) {
            float weight = wy * rf_cubic((ix - float(col)) / fx, -0.5f);
            value += weight * float(pos[(1 + row * pw + col) * d + c]);
            total += weight;
        }
    }
    return value / total;
}

RF_FN void tokens(int i, Params p, RF_OUT half* out, RF_IN half* x,
                  RF_IN half* cls, RF_IN half* pos, RF_IN half* reg) {
    int d = p.v[2], local = i / d % p.v[5], channel = i % d;
    if (!local) {
        out[i] = half(float(cls[channel]) + float(pos[channel]));
        return;
    }
    if (local < p.v[6]) {
        out[i] = reg[(local - 1) * d + channel];
        return;
    }
    int w = p.v[1], wh = p.v[3], ww = p.v[4], windows = w / ww;
    int window = i / d / p.v[5], pix = local - p.v[6];
    int row = (window / windows) * wh + pix / ww;
    int col = (window % windows) * ww + pix % ww;
    float pe = rf_position(pos, row, col, p.v[0], w, p.v[7], p.v[8], d, channel);
    out[i] = half(float(x[(row * w + col) * d + channel]) + pe);
}

RF_FN void extract(int i, Params p, RF_OUT half* out, RF_IN half* x) {
    int w = p.v[0], d = p.v[1], wh = p.v[2], ww = p.v[3];
    int row = i / d / w, col = i / d % w;
    int window = row / wh * (w / ww) + col / ww;
    int local = p.v[5] + row % wh * ww + col % ww;
    out[i] = x[(window * p.v[4] + local) * d + i % d];
}

RF_FN void copy(int i, Params p, RF_OUT void* out, RF_IN void* x) {
    if (p.v[15]) i *= 4;
    int cols = p.v[0], row = i / cols, c = i % cols;
    int from = row * p.v[1] + p.v[3] + c, to = row * p.v[2] + p.v[4] + c;
    if (p.v[15]) rf_copy4((RF_OUT half*)out + to, (RF_IN half*)x + from);
    else ((RF_OUT half*)out)[to] = ((RF_IN half*)x)[from];
}

RF_FN void im2col(int i, Params p, RF_OUT half* out, RF_IN half* x) {
    if (p.v[15]) i *= 4;
    int h = p.v[0], w = p.v[1], d = p.v[2], ow = p.v[3], k = p.v[4], s = p.v[5];
    int pix = i / (d * k * k), shift = i / d;
    int y = pix / ow * s + shift / k % k - k / 2;
    int z = pix % ow * s + shift % k - k / 2;
    bool valid = y >= 0 && y < h && z >= 0 && z < w;
    int from = (y * w + z) * d + i % d;
    if (p.v[15]) {
        if (valid) rf_copy4(out + i, x + from);
        else rf_put4(out + i, rf_make4(0, 0, 0, 0));
    } else out[i] = valid ? x[from] : half(0);
}

RF_FN void upscale(int i, Params p, RF_OUT half* out, RF_IN half* x) {
    int w = p.v[0], d = p.v[1], y = i / d / w, col = i / d % w;
    int pixel = (y / 2) * p.v[2] + col / 2;
    int sub = (y % 2) * 2 + col % 2;
    out[i] = x[(pixel * 4 + sub) * d + i % d];
}

RF_FN void add(int i, Params p, RF_OUT half* out, RF_IN void* x, RF_IN half* y) {
    float a = p.v[0] ? ((RF_IN float*)x)[i] : float(((RF_IN half*)x)[i]);
    out[i] = half(a + float(y[i]));
}

RF_FN float norm_load(int i, Params p, RF_IN void* x, RF_IN half* residual) {
    float a = p.v[2] ? ((RF_IN float*)x)[i] : float(((RF_IN half*)x)[i]);
    if (p.v[3]) a += float(residual[i]);
#ifdef RF_FUSE_CONV_BIAS
    if (p.v[6]) a += float(residual[i % p.v[0]]);
#endif
    return p.v[5] ? float(half(a)) : a;
}

RF_FN float4 norm_load4(int i, Params p, RF_IN void* x, RF_IN half* residual) {
    float4 a = p.v[2] ? rf_float4((RF_IN float*)x + i) : rf_half4((RF_IN half*)x + i);
    if (p.v[3]) a = rf_plus4(a, rf_half4(residual + i));
#ifdef RF_FUSE_CONV_BIAS
    if (p.v[6]) a = rf_plus4(a, rf_half4(residual + i % p.v[0]));
#endif
    if (p.v[5]) a = rf_make4(float(half(a.x)), float(half(a.y)), float(half(a.z)), float(half(a.w)));
    return a;
}

RF_FN float norm_value(float x, float mean, float inv, float w, float b, int act) {
    return rf_act((x - mean) * inv * w + b, act);
}

RF_FN void norm(int row, int lane, Params p, RF_OUT half* out, RF_IN void* x,
                RF_IN half* w, RF_IN half* b, RF_IN half* residual, RF_OUT half* saved) {
    int d = p.v[0], start = row * d;
    float sum = 0.0f, squares = 0.0f;
    for (int c = lane; c < d; c += 32) sum += norm_load(start + c, p, x, residual);
    float mean = RF_SUM(sum) / float(d);
    for (int c = lane; c < d; c += 32) {
        float center = norm_load(start + c, p, x, residual) - mean;
        squares += center * center;
    }
    float inv = rsqrt(RF_SUM(squares) / float(d) + p.epsilon);
    if (d % 4 == 0) {
        for (int c = lane * 4; c < d; c += 128) {
            float4 a = norm_load4(start + c, p, x, residual);
            float4 scale = rf_half4(w + c), bias = rf_half4(b + c);
            if (p.v[4]) rf_put4(saved + start + c, a);
            rf_put4(out + start + c, rf_make4(norm_value(a.x, mean, inv, scale.x, bias.x, p.v[1]),
                                             norm_value(a.y, mean, inv, scale.y, bias.y, p.v[1]),
                                             norm_value(a.z, mean, inv, scale.z, bias.z, p.v[1]),
                                             norm_value(a.w, mean, inv, scale.w, bias.w, p.v[1])));
        }
        return;
    }
    for (int c = lane; c < d; c += 32) {
        float a = norm_load(start + c, p, x, residual);
        if (p.v[4]) saved[start + c] = half(a);
        out[start + c] = half(norm_value(a, mean, inv, float(w[c]), float(b[c]), p.v[1]));
    }
}

// One SIMD group per query/head. A lane owns one score in a 32-key
// tile and a stripe of the value accumulator. Rescale once per tile.
RF_FN void flash(int item, int lane, Params p, RF_OUT half* out,
                 RF_IN half* q, RF_IN half* k, RF_IN half* v) {
    int d = p.v[1], heads = p.v[2], seq = p.v[3], stride = p.v[4];
    int depth = d / heads, query = item % p.v[0], head = item / p.v[0] * depth;
    int start = query / seq * seq;
    RF_IN half* qrow = q + query * stride + head;
    float scale = rsqrt(float(depth));
    float high = -INFINITY, total = 0.0f;
    float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int base = 0; base < seq; base += 32) {
        int count = rf_min(32, seq - base);
        RF_IN half* krow = k + (start + base + rf_min(lane, count - 1)) * stride + head;
        float score = 0.0f;
        if (depth >= 32 && depth % 4 == 0) {
            for (int c = 0; c < depth; c += 4) {
                float4 a = rf_half4(qrow + c), b = rf_half4(krow + c);
                score += a.x * b.x;
                score += a.y * b.y;
                score += a.z * b.z;
                score += a.w * b.w;
            }
        } else {
            for (int c = 0; c < depth; ++c) score += float(qrow[c]) * float(krow[c]);
        }
        score = lane < count ? score * scale : -INFINITY;
        float next = fmax(high, RF_MAX(score));
        float factor = exp(high - next);
        float prob = exp(score - next);
        total = total * factor + RF_SUM(prob);
        for (int c = 0; c < 4; ++c) accum[c] *= factor;
        for (int key = 0; key < count; ++key) {
            float a = RF_SHUFFLE(prob, key);
            RF_IN half* value = v + (start + base + key) * stride + head;
            for (int c = 0; c < 4; ++c)
                if (lane + 32 * c < depth) accum[c] += a * float(value[lane + 32 * c]);
        }
        high = next;
    }
    for (int c = 0; c < 4; ++c)
        if (lane + 32 * c < depth) out[query * d + head + lane + 32 * c] = half(accum[c] / total);
}

RF_FN int rf_level(int pixel, Params p, int start) {
    int level = 0;
    while (level + 1 < p.v[start] && pixel >= p.v[start + (level + 1) * 3 + 3]) ++level;
    return level;
}

RF_FN float rf_anchor(int pixel, int component, Params p, int start) {
    int level = rf_level(pixel, p, start), i = start + level * 3;
    int h = p.v[i + 1], w = p.v[i + 2], local = pixel - p.v[i + 3];
    if (component == 0) return (float(local % w) + 0.5f) / float(w);
    if (component == 1) return (float(local / w) + 0.5f) / float(h);
    return 0.05f * float(1 << level);
}

RF_FN void scores(int row, Params p, RF_OUT float* out, RF_IN float* classes) {
    float x = rf_anchor(row, 0, p, 2), y = rf_anchor(row, 1, p, 2);
    float best = -INFINITY;
    if (x > 0.01f && x < 0.99f && y > 0.01f && y < 0.99f)
        for (int c = 0; c < p.v[0]; ++c) best = fmax(best, classes[row * p.v[0] + c]);
    out[row] = best;
}

RF_FN bool rf_better(float score, int index, float other, int other_index) {
    return score > other || (score == other && index < other_index);
}

RF_FN void topk_sort(int lane, Params p, RF_OUT int* out, RF_IN float* scores,
                     RF_LOCAL float* best, RF_LOCAL int* indices) {
    int size = 1;
    while (size < p.v[0]) size *= 2;
    for (int i = lane; i < size; i += 256) {
        best[i] = i < p.v[0] ? scores[i] : -INFINITY;
        indices[i] = i;
    }
    RF_BARRIER();
    for (int span = 2; span <= size; span *= 2) {
        for (int step = span / 2; step; step /= 2) {
            for (int pair = lane; pair < size / 2; pair += 256) {
                const int i = (pair / step) * (2 * step) + pair % step;
                const int j = i + step;
                const float a = best[i], b = best[j];
                const int ia = indices[i], ib = indices[j];
                if (rf_better(b, ib, a, ia) == ((i & span) == 0)) {
                    best[i] = b;
                    indices[i] = ib;
                    best[j] = a;
                    indices[j] = ia;
                }
            }
            RF_BARRIER();
        }
    }
    for (int i = lane; i < p.v[1]; i += 256) out[i] = indices[i];
}

RF_FN void topk(int lane, Params p, RF_OUT int* out, RF_IN float* scores,
                RF_LOCAL float* best, RF_LOCAL int* indices) {
    float current = -INFINITY, ceiling = INFINITY;
    int index = 2147483647, limit = -1;
    for (int rank = 0; rank < p.v[1]; ++rank) {
        if (rank == 0 || index == limit) {
            current = -INFINITY;
            index = 2147483647;
            for (int i = lane; i < p.v[0]; i += 256) {
                float value = scores[i];
                if (rf_better(ceiling, limit, value, i) && rf_better(value, i, current, index)) {
                    current = value;
                    index = i;
                }
            }
        }
        best[lane] = current;
        indices[lane] = index;
        RF_BARRIER();
        for (int step = 128; step; step /= 2) {
            if (lane < step && rf_better(best[lane + step], indices[lane + step], best[lane], indices[lane])) {
                best[lane] = best[lane + step];
                indices[lane] = indices[lane + step];
            }
            RF_BARRIER();
        }
        limit = indices[0];
        ceiling = best[0];
        if (lane == 0) out[rank] = limit;
        RF_BARRIER();
    }
}

RF_FN void gather(int i, Params p, RF_OUT half* out, RF_IN half* x, RF_IN int* ix) {
    int d = p.v[0];
    out[i] = x[ix[i / d] * d + i % d];
}

RF_FN void proposal(int i, Params p, RF_OUT float* out, RF_IN int* ix) {
    out[i] = rf_anchor(ix[i / 4], i % 4, p, 0);
}

RF_FN void refine(int i, Params p, RF_OUT float* out, RF_IN float* reference, RF_IN void* dx) {
    float ref = reference[i];
    float delta = p.v[1] ? float(((RF_IN half*)dx)[i]) : ((RF_IN float*)dx)[i];
    if (p.v[0]) {
        int c = i % 4;
        out[i] = c < 2 ? ref + delta * reference[i + 2] : ref * exp(delta);
    } else {
        ref = fmax(1e-5f, fmin(1.0f - 1e-5f, ref));
        out[i] = rf_sigmoid(log(ref / (1.0f - ref)) + delta);
    }
}

RF_FN void sine(int i, Params p, RF_OUT half* out, RF_IN float* box) {
    int stride = p.v[0] * 2, dim = p.v[0] / 2, f = i % dim;
    int component = i % stride / dim;
    if (component < 2) component = 1 - component;
    float t = box[i / stride * 4 + component] * 6.283185307179586f /
              pow(10000.0f, float(f & ~1) / float(dim));
    out[i] = half(f % 2 ? cos(t) : sin(t));
}

RF_FN float rf_sample(RF_IN half* values, int d, int c, int start, int h, int w, float y, float x) {
    if (!(y > -1.0f && x > -1.0f && y < float(h) && x < float(w))) return 0.0f;
    int iy = int(floor(y)), ix = int(floor(x));
    float fy = y - float(iy), fx = x - float(ix);
    float result = 0.0f;
    for (int j = 0; j < 2; ++j) {
        int sy = iy + j;
        if (sy < 0 || sy >= h) continue;
        for (int k = 0; k < 2; ++k) {
            int sx = ix + k;
            if (sx < 0 || sx >= w) continue;
            result += (j ? fy : 1.0f - fy) * (k ? fx : 1.0f - fx) *
                      float(values[(start + sy * w + sx) * d + c]);
        }
    }
    return result;
}

RF_FN float4 rf_sample4(RF_IN half* values, int d, int c, int start, int h, int w, float y, float x) {
    float4 out = rf_make4(0, 0, 0, 0);
    if (!(y > -1.0f && x > -1.0f && y < float(h) && x < float(w))) return out;
    int iy = int(floor(y)), ix = int(floor(x));
    float fy = y - float(iy), fx = x - float(ix);
    for (int j = 0; j < 2; ++j) {
        int sy = iy + j;
        if (sy < 0 || sy >= h) continue;
        for (int k = 0; k < 2; ++k) {
            int sx = ix + k;
            if (sx < 0 || sx >= w) continue;
            float a = (j ? fy : 1.0f - fy) * (k ? fx : 1.0f - fx);
            out = rf_plus4(out, rf_times4(rf_half4(values + (start + sy * w + sx) * d + c), a));
        }
    }
    return out;
}

RF_FN void deform(int i, Params p, RF_OUT half* out, RF_IN half* values, RF_IN float* boxes,
                  RF_IN float* offsets, RF_IN float* weights) {
    const bool vector = p.v[15] != 0;
    if (vector) i *= 4;
    int d = p.v[0], heads = p.v[1], points = p.v[2], levels = p.v[3], c = i % d;
    int query = i / d, head = c / (d / heads), samples = points * levels;
    int start = (query * heads + head) * samples;
    float high = -INFINITY;
    for (int j = 0; j < samples; ++j) high = fmax(high, weights[start + j]);
    float4 box = rf_float4(boxes + query * 4);
    float bw = box.z * (0.5f / float(points));
    float bh = box.w * (0.5f / float(points));
    float total = 0.0f, sum = 0.0f;
    float4 sums = rf_make4(0, 0, 0, 0);
    for (int j = 0; j < samples; ++j) {
        int l = 4 + (j / points) * 3;
        int h = p.v[l], w = p.v[l + 1], row = p.v[l + 2];
        int sample = start + j;
        float x = (box.x + offsets[sample * 2] * bw) * float(w) - 0.5f;
        float y = (box.y + offsets[sample * 2 + 1] * bh) * float(h) - 0.5f;
        float a = exp(weights[sample] - high);
        total += a;
        if (vector) sums = rf_plus4(sums, rf_times4(rf_sample4(values, d, c, row, h, w, y, x), a));
        else sum += a * rf_sample(values, d, c, row, h, w, y, x);
    }
    if (vector) rf_put4(out + i, rf_make4(sums.x / total, sums.y / total, sums.z / total, sums.w / total));
    else out[i] = half(sum / total);
}

RF_FN void rf_store_gemm(int i, int activation, RF_OUT void* out, float sum) {
    if (activation == 5) ((RF_OUT float*)out)[i] = sum;
    else ((RF_OUT half*)out)[i] = half(rf_act(sum, activation));
}

#define RF_ITEMS \
RF_ITEM(patch, patch(i, p, (RF_OUT half*)o, a)) \
RF_ITEM(tokens, tokens(i, p, (RF_OUT half*)o, (RF_IN half*)a, (RF_IN half*)b, (RF_IN half*)c, (RF_IN half*)d)) \
RF_ITEM(extract, extract(i, p, (RF_OUT half*)o, (RF_IN half*)a)) \
RF_ITEM(copy, copy(i, p, o, a)) \
RF_ITEM(im2col, im2col(i, p, (RF_OUT half*)o, (RF_IN half*)a)) \
RF_ITEM(upscale, upscale(i, p, (RF_OUT half*)o, (RF_IN half*)a)) \
RF_ITEM(add, add(i, p, (RF_OUT half*)o, a, (RF_IN half*)b)) \
RF_ITEM(scores, scores(i, p, (RF_OUT float*)o, (RF_IN float*)a)) \
RF_ITEM(gather, gather(i, p, (RF_OUT half*)o, (RF_IN half*)a, (RF_IN int*)b)) \
RF_ITEM(proposal, proposal(i, p, (RF_OUT float*)o, (RF_IN int*)a)) \
RF_ITEM(refine, refine(i, p, (RF_OUT float*)o, (RF_IN float*)a, b)) \
RF_ITEM(sine, sine(i, p, (RF_OUT half*)o, (RF_IN float*)a)) \
RF_ITEM(deform, deform(i, p, (RF_OUT half*)o, (RF_IN half*)a, (RF_IN float*)b, (RF_IN float*)c, (RF_IN float*)d)) \
RF_ITEM(epilogue, rf_store_gemm(i, p.v[3], o, (p.v[5] ? float(((RF_IN half*)a)[i]) : ((RF_IN float*)a)[i]) + float(((RF_IN half*)b)[i % p.v[1]])))
)RF";
