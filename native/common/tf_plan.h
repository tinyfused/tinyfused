// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <initializer_list>
#include <unordered_map>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace v02 {
struct Step {
    int32_t op, count, p[16];
};

struct Slice {
    uint32_t offset;
    uint32_t weight;
};

struct Dispatch {
    Step step;
    Slice sources[4];
    uint32_t output;
};

struct Gemm {
    int32_t rows, cols, width;
    float scale = 1.0f;
    uint32_t cached_weight = UINT32_MAX;
};

inline Gemm gemm_shape(const Step& s) {
    if (s.op == 3) return {s.p[0], s.p[2], s.p[1]};
    if (s.op == 7 && s.p[12] == 1) return {s.p[2] * s.p[3], s.p[5], s.p[4] * s.p[6] * s.p[7]};
    return {};
}

struct MixedScratch {
    std::vector<Gemm> gemms;
    uint32_t lhs_bytes = 0, rhs_bytes = 0, weight_bytes = 0;

    explicit MixedScratch(const std::vector<Dispatch>& steps) {
        std::unordered_map<uint64_t, uint32_t> cached;
        auto half_bytes = [](int a, int b) {
            uint64_t bytes = (uint64_t(a) * b * 2 + 255) & ~uint64_t(255);
            if (bytes >= UINT32_MAX) throw std::invalid_argument("GEMM scratch exceeds 4 GiB");
            return uint32_t(bytes);
        };
        for (const auto& step : steps) {
            auto g = gemm_shape(step.step);
            if (g.rows) {
                lhs_bytes = std::max(lhs_bytes, half_bytes(g.rows, g.width));
                const auto bytes = half_bytes(g.cols, g.width);
                const auto weight = step.sources[1];
                if (weight.weight) {
                    const auto extent = uint32_t(g.cols) * g.width;
                    const auto key = (uint64_t(weight.offset) << 32) | extent;
                    const auto [it, fresh] = cached.emplace(key, weight_bytes);
                    g.cached_weight = it->second;
                    if (fresh) {
                        if (bytes >= UINT32_MAX - weight_bytes) throw std::invalid_argument("GEMM weights exceed 4 GiB");
                        weight_bytes += bytes;
                    }
                } else {
                    rhs_bytes = std::max(rhs_bytes, bytes);
                }
            }
            gemms.push_back(g);
        }
    }
};

struct AttentionScratch {
    uint32_t q_bytes = 0, kv_bytes = 0;

    explicit AttentionScratch(const std::vector<Dispatch>& steps) {
        for (const auto& step : steps) {
            if (step.step.op != 23) continue;
            const auto* p = step.step.p;
            const uint32_t query = uint32_t(p[0]) * p[2] * p[4] * 2;
            const uint32_t kv = uint32_t(p[0]) * p[3] * p[4] * 2;
            q_bytes = std::max(q_bytes, query);
            kv_bytes = std::max(kv_bytes, kv);
        }
    }
};

using Extents = std::array<uint64_t, 4>;
constexpr uint64_t max_operand_elements = UINT32_MAX / 4;

inline uint64_t elements(std::initializer_list<uint64_t> factors) {
    uint64_t result = 1;
    for (auto factor : factors) {
        if (!factor) return 0;
        if (result > max_operand_elements / factor) return max_operand_elements + 1;
        result *= factor;
    }
    return result;
}

inline Extents operand_sizes(const Step& step) {
    const auto* p = step.p;
    for (auto value : step.p) {
        if (value < 0) throw std::invalid_argument("Invalid operation parameters");
    }
    const auto n = uint64_t(step.count);
    const auto m = uint64_t(p[0]), d = uint64_t(p[1]), c = uint64_t(p[2]), e = uint64_t(p[3]);
    const auto f = uint64_t(p[4]), g = uint64_t(p[5]), h = uint64_t(p[6]);
    switch (step.op) {
    case 0: if (m && d && n == 1) return {elements({m, d}), d, 1}; break;
    case 1: if (n == c) return {elements({m, d, c})}; break;
    case 2: if (n == m) return {m}; break;
    case 3: if (n == elements({m, c})) return {elements({m, d}), elements({c, d}), c}; break;
    case 4: if (n == elements({m, d}) && c <= 1 && e <= 1 && f) return {n, d, d, e ? n : 0}; break;
    case 5: if (m && n % m == 0) return {n, m}; break;
    case 6:
        if (m == 2) return {n, n};
        if (m == 3 && d && n % d == 0) return {n, d};
        if (m <= 5 && m != 3) return {n};
        break;
    case 7: {
        const auto groups = uint64_t(p[12]);
        if (m && d && groups && f && g && h && p[7] && p[8] && p[9] &&
            f % groups == 0 && g % groups == 0 && p[13] <= 1 && n == elements({c, e, g})) {
            return {elements({m, d, f}), elements({g, h, uint64_t(p[7]), f / groups}), g};
        }
        break;
    }
    case 8: if (m && d && g <= 2 && n == elements({c, e, f})) return {elements({m, d, f})}; break;
    case 9:
        if (d && e && c % e == 0 && g <= 1 && (!g || m == d) && h <= 1 && n == elements({m, c, f})) {
            const auto kv = elements({d, e, f});
            return {n, kv, kv, h};
        }
        break;
    case 10: if (n == elements({m, d, c}) && e && e <= c && e % 2 == 0) return {n, elements({m, e})}; break;
    case 11: if (c && n == elements({m, d})) return {m, elements({d, c})}; break;
    case 12: if (n == elements({m, d}) && e + d <= c) return {elements({m, c})}; break;
    case 13: if (m && n % m == 0) return {n}; break;
    case 14: if (m && n == d && c <= 1) return {elements({m, d}), c ? m : 0}; break;
    case 15: case 19: if (n == elements({m, d, c})) return {n}; break;
    case 16: if (m && n % m == 0) return {n, m, m}; break;
    case 17: if (m && n == d) return {elements({m, d})}; break;
    case 18: if (n == elements({m, d})) return {n, d, d}; break;
    case 20: if (m && d && n == m + d) return {m, d}; break;
    case 21: if (n == 1 && d < m) return {m}; break;
    case 22:
        if (std::all_of(p, p + 9, [](int value) { return value > 0; }) && n == elements({c, e, f})) {
            return {elements({m, d, f})};
        }
        break;
    case 23:
        if (m == d && e && c % e == 0 && f >= 1 && f <= 128 && g <= 1 &&
            h && h <= f && h % 2 == 0 && n == elements({m, c, f})) {
            return {elements({m, c + 2 * e, f}), elements({m, h})};
        }
        break;
    case 24:
        if (n == 1 && ((!m && d && c) || (m == 1 && std::all_of(p + 2, p + 16, [](int v) { return v > 0; })))) {
            return {1};
        }
        break;
    case 25: if (m && n % m == 0 && d <= 1) return {n, 1}; break;
    }
    throw std::invalid_argument("Invalid operation shape");
}

struct Interval {
    uint64_t start, end;
    bool external_input = false;

    bool contains(Interval other) const { return start <= other.start && other.end <= end; }
    bool overlaps(Interval other) const { return start < other.end && other.start < end; }
};

struct Plan {
    std::vector<Dispatch> dispatches;
    std::vector<uint8_t> external_sources;
    uint32_t arena_bytes, input_bytes, output_bytes, output_offset;

    Plan(const Dispatch* steps, size_t count, uint32_t arena, uint32_t input,
         uint32_t output, uint32_t offset, size_t weight_bytes)
        : arena_bytes(arena), input_bytes(input), output_bytes(output), output_offset(offset) {
        if (!steps || !count || !input || !output || input > arena ||
            offset > arena || output > arena - offset || (arena | input | output | offset) % 4) {
            throw std::invalid_argument("Invalid voice/pose/face execution plan");
        }
        dispatches.assign(steps, steps + count);
        external_sources.reserve(count);
        std::vector<Interval> live{{0, input, true}};
        for (const auto& step : dispatches) {
            if (step.step.count <= 0 || step.step.count > (1 << 29)) {
                throw std::invalid_argument("Invalid operation count");
            }
            const auto sizes = operand_sizes(step.step);
            const uint64_t bytes = uint64_t(step.step.count) * (step.step.op == 1 ? 12 : 4);
            const Interval dest{step.output, uint64_t(step.output) + bytes};
            if (step.output % 4 || dest.end > arena) {
                throw std::invalid_argument("Invalid operation destination");
            }
            uint8_t input_sources = 0;
            for (size_t j = 0; j < sizes.size(); ++j) {
                const auto& src = step.sources[j];
                if (!sizes[j] && !src.offset && !src.weight) continue;
                const Interval read{src.offset, uint64_t(src.offset) + sizes[j] * 4};
                if (!sizes[j] || sizes[j] > max_operand_elements || src.weight > 1 || src.offset % 4) {
                    throw std::invalid_argument("Invalid operation source extent");
                }
                if (src.weight) {
                    if (read.end > weight_bytes) throw std::invalid_argument("Invalid operation source extent");
                } else {
                    const auto slot = std::find_if(live.begin(), live.end(), [read](Interval slot) { return slot.contains(read); });
                    if (slot == live.end()) throw std::invalid_argument("Invalid operation source extent");
                    if (dest.overlaps(read)) throw std::invalid_argument("Operation source and destination overlap");
                    if (slot->external_input) input_sources |= uint8_t(1u << j);
                }
            }
            external_sources.push_back(input_sources);
            live.erase(std::remove_if(live.begin(), live.end(), [dest](Interval slot) { return slot.overlaps(dest); }), live.end());
            live.push_back(dest);
        }
        if (live.back().start != offset || live.back().end != uint64_t(offset) + output) {
            throw std::invalid_argument("Invalid operation output count or offset");
        }
    }
};
}
