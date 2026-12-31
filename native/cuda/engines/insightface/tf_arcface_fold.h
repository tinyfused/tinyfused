// SPDX-License-Identifier: MIT
#pragma once
#include "../../../common/tf_plan.h"

// A residual block prepares the input of each 3x3 convolution: it adds the shortcut, then scales every
// channel (affine) or bends the negative values (PReLU). The kernel that gathers the patches does this as it reads.
namespace tfarc {
struct Fold {
    int map = -1;  // the affine or PReLU step that this convolution takes over
    int sum = -1;  // the residual addition before it, whose result is stored too
};

class Folding {
    const v02::Plan& plan;

    static v02::Interval written(const v02::Dispatch& d) {
        return {d.output, d.output + uint64_t(d.step.count) * (d.step.op == 1 ? 12 : 4)};
    }

    static bool reads(const v02::Dispatch& d, v02::Interval range) {
        const auto sizes = v02::operand_sizes(d.step);
        for (int j = 0; j < 4; ++j) {
            const uint64_t start = d.sources[j].offset;
            if (sizes[j] && !d.sources[j].weight && range.overlaps({start, start + sizes[j] * 4})) return true;
        }
        return false;
    }

    // The step that wrote all of the first operand of step i, if the caller did not supply it.
    int producer(int i) const {
        const auto& d = plan.dispatches[i];
        if (d.sources[0].weight || plan.external_sources[i]) return -1;
        const uint64_t start = d.sources[0].offset, end = start + v02::operand_sizes(d.step)[0] * 4;
        for (int j = i - 1; j >= 0; --j) {
            const auto out = written(plan.dispatches[j]);
            if (out.overlaps({start, end})) return out.start == start && out.end == end && !plan.external_sources[j] ? j : -1;
        }
        return -1;
    }

    // Nothing but `user` reads the result of step j before step `until`, or before another step replaces it.
    bool unread(int j, int user, int until) const {
        const auto out = written(plan.dispatches[j]);
        for (int k = j + 1; k < until; ++k) {
            if (k != user && reads(plan.dispatches[k], out)) return false;
            if (out.overlaps(written(plan.dispatches[k]))) return true;
        }
        return true;
    }

    // The operands of step j still hold their values when convolution i gathers its last batch of patches.
    bool kept(int j, int i, int map, bool batches) const {
        for (int k = j + 1; k < i + batches; ++k)
            if (k != map && reads(plan.dispatches[j], written(plan.dispatches[k]))) return false;
        return true;
    }

    static bool aligned(const v02::Dispatch& d) {
        return !((d.sources[0].offset | d.sources[1].offset | d.sources[2].offset | d.output) & 15);
    }

public:
    explicit Folding(const v02::Plan& p) : plan(p) {}

    // `batches`: the convolution writes its first rows before it has gathered the last patches.
    Fold find(int i, bool batches) const {
        const auto* conv = plan.dispatches[i].step.p;
        const int channels = conv[4], map = producer(i);
        if (map < 0) return {};
        const auto& m = plan.dispatches[map];
        const bool affine = m.step.op == 16 && m.step.p[0] == channels;
        const bool prelu = m.step.op == 6 && m.step.p[0] == 3 && m.step.p[1] == channels;
        if ((!affine && !prelu) || m.sources[0].weight || !m.sources[1].weight || !aligned(m) ||
            !unread(map, i, int(plan.dispatches.size())) || !kept(map, i, map, batches)) return {};
        const int sum = producer(map);
        if (sum < 0) return {map};
        const auto& s = plan.dispatches[sum];
        const auto total = written(s);
        bool stored = conv[8] == 1 && conv[9] == 1 && s.step.op == 5 && s.step.p[0] == s.step.count &&
                      !s.sources[0].weight && !s.sources[1].weight && aligned(s) && unread(sum, map, i) &&
                      kept(sum, i, map, batches);
        for (int k = sum + 1; k <= i; ++k) stored = stored && (k == map || !total.overlaps(written(plan.dispatches[k])));
        return {map, stored ? sum : -1};
    }
};
}  // namespace tfarc
