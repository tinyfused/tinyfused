// SPDX-License-Identifier: MIT
#pragma once

// Host-side beam search controller that reproduces Hugging Face Transformers
// `GenerationMixin._beam_search` (transformers 5.x, the vectorized
// implementation) for one EOS token and num_return_sequences == 1.
//
// The GPU engine owns the model. Each step it runs every running row
// (batch * beams rows, row r = b * beams + i), turns the row's logits into the
// processed log-probabilities HF scores with (log_softmax, then the engine's
// logits processors, then renormalisation if requested), and hands this
// controller the row's top `keep()` (token, log-prob) pairs. The controller
// returns, per running row, the parent row whose KV cache the row continues
// and the token it feeds next.
//
// Arithmetic follows HF's float32 tensor ops in the same order, so equal model
// log-probabilities give equal hypotheses and equal output sequences.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tfbeam {

// HF `early_stopping`: False uses the current-length heuristic, True stops a
// batch item once `beams` hypotheses are finished, "never" uses max_length.
enum class EarlyStop { Heuristic = 0, Always = 1, Never = 2 };

struct Config {
    int batch = 1;
    int beams = 1;
    int eos = 0;
    int prompt_len = 1;   // decoder_prompt_len
    int max_length = 2;   // HF max_length, prompt included
    double length_penalty = 1.0; // a Python float in HF: keep double for pow()
    EarlyStop early = EarlyStop::Heuristic;
    bool forced_eos = false; // ForcedEOSTokenLogitsProcessor: only EOS at max_length - 1
};

class Search {
public:
    explicit Search(Config c) : cfg(c), steps(c.max_length - c.prompt_len) {
        if (c.batch < 1 || c.beams < 1 || c.prompt_len < 1 || steps < 1 || c.eos < 0 ||
            !std::isfinite(c.length_penalty))
            throw std::invalid_argument("Invalid beam search configuration");
        const size_t slots = size_t(c.batch) * c.beams;
        run_tokens.assign(slots * steps, 0);
        run_score.assign(slots, 0.0f);
        fin_tokens.assign(slots * steps, 0);
        fin_len.assign(slots, 0);
        fin_score.assign(slots, kMasked);
        fin_done.assign(slots, 0);
        unsatisfied.assign(c.batch, 1);
        parent.resize(slots);
        next.resize(slots);
        for (int b = 0; b < c.batch; ++b)
            for (int i = 1; i < c.beams; ++i) run_score[size_t(b) * c.beams + i] = kMasked;
    }

    int rows() const { return cfg.batch * cfg.beams; }
    // Candidates the engine must supply per row: HF keeps max(2, 1 + n_eos) * beams.
    int keep() const { return 2 * cfg.beams; }
    // Tokens generated so far (the next step writes position `generated()`).
    int generated() const { return len; }
    bool finished() const { return stopped; }
    // True once this step is the last one: only EOS remains when forced_eos is set.
    bool forcing_eos() const { return cfg.forced_eos && cfg.prompt_len + len == cfg.max_length - 1; }

    // Row r continues the KV cache of row parents()[r] and feeds tokens()[r].
    const std::vector<int>& parents() const { return parent; }
    const std::vector<int>& tokens() const { return next; }

    // cand_lp / cand_tok hold rows() x keep() entries: each row's top keep()
    // processed log-probabilities in descending order. Returns true while the
    // search continues, in which case parents() and tokens() are valid.
    bool step(const float* cand_lp, const int* cand_tok) {
        if (stopped) throw std::logic_error("beam search already finished");
        const int B = cfg.beams, K = keep();
        const int cur = cfg.prompt_len + len; // HF cur_len
        const bool force = forcing_eos();
        const bool last_len = cur + 1 >= cfg.max_length;
        bool all_hit = true;
        std::vector<Cand> top(K);
        std::vector<Cand> pool;
        pool.reserve(size_t(B) * K);
        std::vector<float> merged_score;
        std::vector<int> order;
        for (int b = 0; b < cfg.batch; ++b) {
            pool.clear();
            for (int i = 0; i < B; ++i) {
                const size_t row = size_t(b) * B + i;
                const float base = run_score[row];
                if (force) {
                    // log_softmax over a row with one finite entry gives 0 for EOS.
                    pool.push_back({base + 0.0f, cfg.eos, i});
                    for (int k = 1; k < K; ++k)
                        pool.push_back({-std::numeric_limits<float>::infinity(), -1, i});
                    continue;
                }
                for (int k = 0; k < K; ++k) {
                    const size_t at = row * K + k;
                    pool.push_back({base + cand_lp[at], cand_tok[at], i});
                }
            }
            // torch.topk over beams * vocab: highest first, lower flat index first on ties.
            std::stable_sort(pool.begin(), pool.end(), [&](const Cand& x, const Cand& y) {
                if (x.score != y.score) return x.score > y.score;
                return flat(x) < flat(y);
            });
            std::copy_n(pool.begin(), K, top.begin());
            std::vector<char> hit(K);
            for (int k = 0; k < K; ++k) {
                hit[k] = top[k].token == cfg.eos || last_len;
                all_hit = all_hit && hit[k];
            }

            // _get_running_beams_for_next_iteration
            std::vector<float> running(K);
            for (int k = 0; k < K; ++k) running[k] = top[k].score + (hit[k] ? -1.0e9f : 0.0f);
            order.resize(K);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int x, int y) { return running[x] > running[y]; });
            std::vector<int> new_tokens(size_t(B) * steps);
            std::vector<float> new_score(B);
            for (int i = 0; i < B; ++i) {
                const Cand& c = top[order[i]];
                const size_t from = (size_t(b) * B + c.beam) * steps;
                std::copy_n(run_tokens.begin() + from, len, new_tokens.begin() + size_t(i) * steps);
                new_tokens[size_t(i) * steps + len] = c.token;
                new_score[i] = running[order[i]];
                parent[size_t(b) * B + i] = b * B + c.beam;
                next[size_t(b) * B + i] = c.token;
            }

            // _update_finished_beams
            const float denom = float(std::pow(double(cur + 1 - cfg.prompt_len), cfg.length_penalty));
            bool full = cfg.early == EarlyStop::Always;
            for (int i = 0; i < B && full; ++i) full = fin_done[size_t(b) * B + i];
            merged_score.resize(size_t(B) + K);
            for (int i = 0; i < B; ++i) merged_score[i] = fin_score[size_t(b) * B + i];
            for (int k = 0; k < K; ++k) {
                float s = top[k].score / denom;
                s += full ? -1.0e9f : 0.0f;
                s += unsatisfied[b] ? 0.0f : -1.0e9f;
                s += (hit[k] && k < B) ? 0.0f : -1.0e9f;
                merged_score[size_t(B) + k] = s;
            }
            order.resize(size_t(B) + K);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int x, int y) { return merged_score[x] > merged_score[y]; });
            std::vector<int> f_tokens(size_t(B) * steps);
            std::vector<int> f_len(B);
            std::vector<float> f_score(B);
            std::vector<char> f_done(B);
            for (int i = 0; i < B; ++i) {
                const int src = order[i];
                f_score[i] = merged_score[src];
                if (src < B) {
                    const size_t from = size_t(b) * B + src;
                    std::copy_n(fin_tokens.begin() + from * steps, steps, f_tokens.begin() + size_t(i) * steps);
                    f_len[i] = fin_len[from];
                    f_done[i] = fin_done[from];
                } else {
                    const Cand& c = top[src - B];
                    const size_t from = (size_t(b) * B + c.beam) * steps;
                    std::copy_n(run_tokens.begin() + from, len, f_tokens.begin() + size_t(i) * steps);
                    f_tokens[size_t(i) * steps + len] = c.token;
                    f_len[i] = len + 1;
                    f_done[i] = hit[src - B] && (src - B) < B;
                }
            }
            for (int i = 0; i < B; ++i) {
                const size_t slot = size_t(b) * B + i;
                std::copy_n(f_tokens.begin() + size_t(i) * steps, steps, fin_tokens.begin() + slot * steps);
                fin_len[slot] = f_len[i];
                fin_score[slot] = f_score[i];
                fin_done[slot] = f_done[i];
                std::copy_n(new_tokens.begin() + size_t(i) * steps, steps, run_tokens.begin() + slot * steps);
                run_score[slot] = new_score[i];
            }
        }
        ++len;

        // _check_early_stop_heuristic and _beam_search_has_unfinished_sequences
        const int cur_after = cfg.prompt_len + len;
        const double hypothetical = (cfg.early == EarlyStop::Never && cfg.length_penalty > 0.0)
            ? double(cfg.max_length - cfg.prompt_len) : double(cur_after - cfg.prompt_len);
        const float best_denom = float(std::pow(hypothetical, cfg.length_penalty));
        bool any_unsatisfied = false, all_finished = true;
        for (int b = 0; b < cfg.batch; ++b) {
            const size_t first = size_t(b) * cfg.beams;
            float worst = fin_score[first];
            for (int i = 1; i < cfg.beams; ++i) worst = std::min(worst, fin_score[first + i]);
            const float best = run_score[first] / best_denom;
            bool improvable = false;
            for (int i = 0; i < cfg.beams; ++i) {
                improvable = improvable || best > (fin_done[first + i] ? worst : -1.0e9f);
                all_finished = all_finished && fin_done[first + i];
            }
            unsatisfied[b] = unsatisfied[b] && improvable;
            any_unsatisfied = any_unsatisfied || unsatisfied[b];
        }
        const bool open = !(all_finished && cfg.early == EarlyStop::Always);
        stopped = !(any_unsatisfied && open && !all_hit) || len >= steps;
        return !stopped;
    }

    // The best finished hypothesis of batch item b, without the prompt.
    std::vector<int> best(int b) const {
        const size_t slot = size_t(b) * cfg.beams;
        return {fin_tokens.begin() + slot * steps, fin_tokens.begin() + slot * steps + fin_len[slot]};
    }
    float best_score(int b) const { return fin_score[size_t(b) * cfg.beams]; }

private:
    static constexpr float kMasked = -1.0e9f;
    struct Cand { float score; int token; int beam; };
    long long flat(const Cand& c) const { return (long long)c.beam * (1LL << 31) + c.token; }

    Config cfg;
    int steps;
    int len = 0;
    bool stopped = false;
    std::vector<int> run_tokens, fin_tokens, fin_len, parent, next;
    std::vector<float> run_score, fin_score;
    std::vector<char> fin_done, unsatisfied;
};

} // namespace tfbeam
