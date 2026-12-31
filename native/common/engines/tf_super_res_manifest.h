// SPDX-License-Identifier: MIT
#pragma once

#include "tf_super_res_model.h"

namespace super_res {

// Readers enforce JSON types. The shared binder enforces architecture and byte layout.
template<class Manifest, class Range>
Plan bind_manifest(const Manifest& json, size_t file_size, Range in_range) {
    require(json.str("format") == "tfw_super_res", "Invalid super_res manifest format");
    const auto arch = json.str("arch");
    require(arch == "span" || arch == "rrdbnet", "Invalid super_res architecture");
    const bool span = arch == "span";
    const auto layout = json.has("span_layout") ? json.str("span_layout") : "specified";
    require(layout == "specified" || (span && layout == "upstream"), "Invalid super_res SPAN layout");
    const int scale = json.integer("scale");
    const auto mean = json.has("rgb_mean") ? json.rgb_mean() : std::array<float, 3>{};
    Config cfg{span, layout == "upstream", scale,
               json.opt_int("channels", span ? 48 : 64),
               json.opt_int("num_blocks", span ? 6 : 23),
               json.opt_int("growth_channels", span ? 0 : 32),
               json.opt_int("pixel_unshuffle", !span && scale == 2 ? 2 : 1),
               json.has("input_range") ? json.number("input_range") : 1.0f, mean};
    require(json.bytes("total_bytes") == file_size, "super_res weights size does not match manifest");

    std::vector<std::pair<size_t, size_t>> spans;
    Plan plan(cfg, [&](const std::string& name, int rows, int cols) {
        const size_t bytes = cols ? size_t(rows) * cols * 2 : size_t(rows) * 4;
        const size_t offset = json.tensor(name, rows, cols, bytes);
        require(offset % 256 == 0 && in_range(offset, bytes),
                "Invalid super_res tensor range for " + name);
        spans.emplace_back(offset, offset + bytes);
        return offset;
    });
    require(json.tensor_count() == spans.size(), "Unexpected super_res tensor entries");
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
        require(spans[i - 1].second <= spans[i].first, "Overlapping super_res tensor ranges");
    return plan;
}

} // namespace super_res
