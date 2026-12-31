// SPDX-License-Identifier: MIT
#pragma once

// The end of a beam search on the finished state of a decode, for the Metal and the CUDA engine. The kernels only
// collect the texts that ended by themselves; which live beams count too depends on the original.

#include <algorithm>
#include <cmath>
#include <numeric>

namespace tfwhisper {

// How many finished texts end the search, or -1 if the kernels could not hold them all. openai_candidates is its
// max_candidates; 0 stands for CTranslate2, which rounds beam_size * patience and may finish beam_size texts more
// in the step that gets there.
inline int beam_target(int beam_size, float patience, int openai_candidates, int store) {
    const int target = openai_candidates ? openai_candidates : std::max(1, int(std::lround(float(beam_size) * patience)));
    const int most = openai_candidates || beam_size == 1 ? target : target - 1 + beam_size;
    return target < 1 || (beam_size > 1 && most > store) ? -1 : target;
}

// The tokens that the search has sampled, the end of text included. Greedy search does not count that one.
template <class State>
int steps_taken(const State& st) {
    return st.beam_size == 1 ? std::min(st.step + 1, st.max_steps) : st.step;
}

// Adds the live beams that the original ranks and returns the best text.
//
// openai-whisper (BeamSearchDecoder.finalize, MaximumLikelihoodRanker) keeps the first target_finished texts and
// fills up to beam_size with the best live beams, whatever ended the search. It divides Python floats.
//
// CTranslate2 (BeamSearch::search) ends each of its first beam_size candidates at the last step and none before.
// Its scores are FP32.
template <class State>
int rank_beams(State& st, bool openai) {
    constexpr int kFinished = int(sizeof(st.fin_len) / sizeof(int)), kBeams = int(sizeof(st.seq_len) / sizeof(int));
    int most = st.n_finished;
    if (openai) {
        st.n_finished = std::min(st.n_finished, st.target_finished);
        most = st.beam_size;
    } else if (st.step >= st.max_steps) {
        // Of the first beam_size candidates these ended by themselves at this step, the others are live.
        most += st.beam_size - int(std::count(st.fin_len, st.fin_len + st.n_finished, st.step - 1));
    }
    // Of two equal sums the later beam comes first in openai-whisper, numpy.argsort(scores)[::-1]. CTranslate2 has
    // the beams in the order of their ranks.
    int order[kBeams];
    std::iota(order, order + st.active_beams, 0);
    std::sort(order, order + st.active_beams, [&](int a, int b) {
        if (st.beam_score[a] != st.beam_score[b]) return st.beam_score[a] > st.beam_score[b];
        return openai ? a > b : a < b;
    });
    for (int i = 0; i < st.active_beams && st.n_finished < std::min(most, kFinished); ++i) {
        const int f = st.n_finished++;
        std::copy_n(st.out_tokens[st.ping][order[i]], st.step, st.fin_tokens[f]);
        st.fin_len[f] = st.step;
        st.fin_cum_lp[f] = st.beam_score[order[i]];
    }
    const auto score = [&](int f) {
        return openai ? double(st.fin_cum_lp[f]) / std::max(1, st.fin_len[f])
                      : double(st.fin_cum_lp[f] / std::pow(float(st.fin_len[f]), st.length_penalty));
    };
    int best = 0;
    for (int f = 1; f < st.n_finished; ++f)
        if (score(f) > score(best)) best = f;
    st.fin_score[best] = float(score(best));
    return best;
}

} // namespace tfwhisper
