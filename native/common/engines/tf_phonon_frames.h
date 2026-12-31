// SPDX-License-Identifier: MIT
// The order in which the Metal and CUDA engines run Phonon frames.
#pragma once

#include <algorithm>

namespace phonon {

constexpr int max_running = 8;

// Generates up to `budget` frames and returns their number, or -1 after an error. Speech ends `tail` frames
// after the first frame, from min_frames on, whose EOS logit is above the threshold. A frame starts while
// earlier ones run if it is needed whatever their logits are. submit(k) starts frame k, and wait(k, eos) waits
// for it and reads its logit. Both return false on an error; other frames can still be running then.
template <class Submit, class Wait>
int generate(int budget, int min_frames, double threshold, int tail, Submit submit, Wait wait) {
    int end = budget, sent = 0;
    bool found = false;
    for (int done = 0; done < end; ++done) {
        while (sent < end && sent - done < max_running && sent - std::max(done, min_frames) <= tail) {
            if (!submit(sent)) return -1;
            ++sent;
        }
        float eos = 0.0f;
        if (!wait(done, eos)) return -1;
        if (!found && done >= min_frames && eos > threshold) {
            found = true;
            end = std::min(end, done + tail + 1);
        }
    }
    return end;
}

}  // namespace phonon
