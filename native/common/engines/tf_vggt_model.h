// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tf_tfw_format.h"

namespace vggt {

struct Config {
    int patch, dim, depth, heads, registers, backbone_depth, backbone_grid;
    int camera_depth, camera_heads, camera_iterations, features, output_features;
    std::array<int, 4> taps, channels;

    template<class Json> static Config read(Json json) {
        auto bounded = [&](const char* key, int low, int high) {
            uint64_t n = json.at(key).integer();
            if (n < uint64_t(low) || n > uint64_t(high))
                throw std::runtime_error(std::string("Invalid VGGT configuration field ") + key);
            return int(n);
        };
        Config c{
            bounded("patch_size", 1, 64), bounded("embed_dim", 4, 2048),
            bounded("depth", 4, 64), bounded("num_heads", 1, 64),
            bounded("register_tokens", 0, 32), bounded("backbone_depth", 1, 64),
            bounded("backbone_grid", 1, 128), bounded("camera_depth", 1, 16),
            bounded("camera_heads", 1, 64), bounded("camera_iterations", 1, 16),
            bounded("dpt_features", 8, 1024), bounded("dpt_output_features", 1, 256),
            {}, {}
        };
        auto taps = json.at("intermediate_layer_idx");
        auto channels = json.at("dpt_channels");
        if (taps.length() != 4 || channels.length() != 4 || c.dim % c.heads ||
            (c.dim / c.heads) % 4 || c.dim / c.heads > 128 ||
            (2 * c.dim) % c.camera_heads || (2 * c.dim) / c.camera_heads > 128 ||
            c.features % 8)
            throw std::runtime_error("Invalid VGGT attention or DPT dimensions");
        for (int i = 0; i < 4; ++i) {
            uint64_t tap = taps.at(i).integer(), n = channels.at(i).integer();
            if (tap >= uint64_t(c.depth) || (i && tap <= uint64_t(c.taps[i - 1])) ||
                n < 4 || n > 2048 || n % 4)
                throw std::runtime_error("Invalid VGGT tap or DPT channel count");
            c.taps[i] = int(tap);
            c.channels[i] = int(n);
        }
        return c;
    }
};

inline std::string layer(const std::string& base, int i) {
    return base + "." + std::to_string(i);
}

struct Model {
    struct ConvWeight { size_t source, packed; int channels, outputs; };
    Config cfg{};
    std::unordered_map<std::string, size_t> offsets;
    std::unordered_map<size_t, size_t> conv_offsets;
    std::unordered_map<size_t, size_t> winograd_offsets;
    std::vector<ConvWeight> conv_weights;
    std::vector<std::pair<size_t, int>> biases; // offset and length of each product's bias
    size_t conv_bytes = 0;
    size_t winograd_bytes = 0;

    template<class Json, class Range>
    void bind(Json manifest, size_t file_size, Range range_ok) {
        if (manifest.at("format").string() != "tfw_vggt" ||
            manifest.at("version").integer() != 1 ||
            manifest.at("total_bytes").integer() != file_size ||
            !file_size || file_size % tfcommon::kTfwPageAlign)
            throw std::runtime_error("Invalid VGGT manifest format or weight size");
        cfg = Config::read(manifest.at("config"));
        const auto tensors = manifest.at("tensors");
        const auto offset_table = manifest.at("offsets");
        std::vector<std::pair<size_t, size_t>> spans;

        auto tensor = [&](const std::string& name, std::initializer_list<int> dims, bool half) {
            auto entry = tensors.at(name);
            auto shape = entry.at("shape");
            size_t bytes = half ? 2 : 4;
            int i = 0;
            if (shape.length() != dims.size())
                throw std::runtime_error("Invalid or missing VGGT tensor " + name);
            for (int n : dims) {
                if (shape.at(i++).integer() != uint64_t(n))
                    throw std::runtime_error("Invalid VGGT tensor shape for " + name);
                bytes *= size_t(n);
            }
            const uint64_t off = entry.at("offset").integer();
            if (entry.at("dtype").string() != (half ? "float16" : "float32") ||
                entry.at("nbytes").integer() != bytes || off % tfcommon::kTfwTensorAlign ||
                off >= file_size || !range_ok(off, bytes) ||
                (offset_table.present() && offset_table.at(name).integer() != off))
                throw std::runtime_error("Invalid VGGT tensor span or dtype for " + name);
            offsets.emplace(name, size_t(off));
            spans.emplace_back(size_t(off), size_t(off) + bytes);
        };

        auto norm = [&](const std::string& name, int n) {
            tensor(name + ".weight", {n}, false);
            tensor(name + ".bias", {n}, false);
        };
        auto linear = [&](const std::string& name, int n, int k, bool bias = true) {
            tensor(name + ".weight", {n, k}, true);
            if (!bias) return;
            tensor(name + ".bias", {n}, false);
            biases.emplace_back(offsets.at(name + ".bias"), n);
        };
        auto conv3 = [&](const std::string& name, int n, int channels, bool bias = true) {
            linear(name, n, 9 * channels, bias);
            if (channels % 4) return;
            const size_t source = offsets.at(name + ".weight");
            conv_offsets.emplace(source, conv_bytes);
            conv_weights.push_back({source, conv_bytes, channels, n});
            conv_bytes += tfcommon::tfw_align_up(size_t(n) * 9 * channels * sizeof(uint16_t), 256);
            if (channels % 8 == 0 && n % 8 == 0) {
                winograd_offsets.emplace(source, winograd_bytes);
                winograd_bytes += size_t(n) * 16 * channels * sizeof(uint16_t);
            }
        };
        auto blocks = [&](const std::string& prefix, int count, int d, int heads, bool qknorm) {
            for (int i = 0; i < count; ++i) {
                const auto p = layer(prefix, i);
                norm(p + ".norm1", d);
                norm(p + ".norm2", d);
                linear(p + ".attn.qkv", 3 * d, d);
                linear(p + ".attn.proj", d, d);
                linear(p + ".mlp.fc1", 4 * d, d);
                linear(p + ".mlp.fc2", d, 4 * d);
                tensor(p + ".ls1.gamma", {d}, false);
                tensor(p + ".ls2.gamma", {d}, false);
                if (qknorm) {
                    norm(p + ".attn.q_norm", d / heads);
                    norm(p + ".attn.k_norm", d / heads);
                }
            }
        };
        const int d = cfg.dim, camera = 2 * d;
        const std::string p = "aggregator.patch_embed";
        linear(p + ".patch_embed.proj", d, 3 * cfg.patch * cfg.patch);
        tensor(p + ".cls_token", {d}, false);
        tensor(p + ".pos_embed", {1 + cfg.backbone_grid * cfg.backbone_grid, d}, false);
        tensor("aggregator.camera_token", {2, d}, false);
        if (cfg.registers) {
            tensor(p + ".register_tokens", {cfg.registers, d}, false);
            tensor("aggregator.register_token", {2, cfg.registers, d}, false);
        }
        blocks(p + ".blocks", cfg.backbone_depth, d, cfg.heads, false);
        norm(p + ".norm", d);
        blocks("aggregator.frame_blocks", cfg.depth, d, cfg.heads, true);
        blocks("aggregator.global_blocks", cfg.depth, d, cfg.heads, true);
        blocks("camera_head.trunk", cfg.camera_depth, camera, cfg.camera_heads, false);
        norm("camera_head.token_norm", camera);
        norm("camera_head.trunk_norm", camera);
        tensor("camera_head.empty_pose_tokens", {9}, false);
        linear("camera_head.embed_pose", camera, 9);
        linear("camera_head.poseLN_modulation.1", 3 * camera, camera);
        linear("camera_head.pose_branch.fc1", d, camera);
        linear("camera_head.pose_branch.fc2", 9, d);

        const int f = cfg.features;
        for (const std::string head : {"depth_head", "point_head"}) {
            norm(head + ".norm", camera);
            const auto scratch = head + ".scratch";
            for (int i = 0; i < 4; ++i) {
                int n = cfg.channels[i];
                linear(layer(head + ".projects", i), n, camera);
                if (i < 2) {
                    int scale = 4 >> i;
                    linear(layer(head + ".resize_layers", i), n * scale * scale, n);
                }
                if (i == 3) conv3(layer(head + ".resize_layers", i), n, n);
                conv3(scratch + ".layer" + std::to_string(i + 1) + "_rn", f, n, false);
                auto ref = scratch + ".refinenet" + std::to_string(i + 1);
                linear(ref + ".out_conv", f, f);
                for (int unit = i == 3 ? 2 : 1; unit <= 2; ++unit) {
                    auto rcu = ref + ".resConfUnit" + std::to_string(unit);
                    conv3(rcu + ".conv1", f, f);
                    conv3(rcu + ".conv2", f, f);
                }
            }
            conv3(scratch + ".output_conv1", f / 2, f);
            conv3(scratch + ".output_conv2.0", cfg.output_features, f / 2);
            linear(scratch + ".output_conv2.2", head == "depth_head" ? 2 : 4, cfg.output_features);
        }
        if (tensors.object_size() != spans.size() ||
            (offset_table.present() && offset_table.object_size() != spans.size()))
            throw std::runtime_error("Unexpected VGGT tensor entries");
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i - 1].second)
                throw std::runtime_error("Overlapping VGGT tensor spans");
    }
};

struct Shape {
    int views, height, width, dtype;
    int gh, gw, patches, tokens, pixels;

    Shape(const Config& c, int s, int h, int w, int type)
        : views(s), height(h), width(w), dtype(type) {
        if (s < 1 || h < 1 || w < 1 || h % c.patch || w % c.patch ||
            (type != 0 && type != 1) || int64_t(h) * w > INT_MAX / 64 ||
            int64_t(s) * h * w > INT_MAX / 12)
            throw std::runtime_error("Expected VGGT RGB views with positive patch-aligned dimensions");
        gh = h / c.patch;
        gw = w / c.patch;
        patches = gh * gw;
        tokens = patches + 1 + c.registers;
        pixels = s * h * w;
        if (int64_t(s) * tokens * std::max(c.dim * 4, c.heads * 96) > INT_MAX ||
            int64_t(s) * c.camera_heads * 96 > INT_MAX ||
            int64_t(c.backbone_grid) * gw * c.dim > INT_MAX ||
            int64_t(h) * w * std::max(c.features, c.output_features) > INT_MAX ||
            int64_t(patches) * 16 * std::max(c.features, c.channels[0]) > INT_MAX ||
            int64_t(patches) * 4 * std::max(c.features, c.channels[1]) > INT_MAX ||
            int64_t(patches) * 64 * (c.features / 2) > INT_MAX)
            throw std::runtime_error("VGGT workspace dimensions exceed GPU indexing range");
    }

    bool operator==(const Shape& b) const {
        return views == b.views && height == b.height && width == b.width && dtype == b.dtype;
    }
};

} // namespace vggt
