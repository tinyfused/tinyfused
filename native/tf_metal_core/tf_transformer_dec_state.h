// SPDX-License-Identifier: MIT
// Shared C++ DecState definition matching native/tf_metal_core/tf_transformer_dec.metal byte-for-byte.
// Used by Whisper (small/medium/turbo/distil-large-v3), Florence-2 (BART Post-LN),
// and any future encoder-decoder bare-Metal engine.
#pragma once

#include <cstdint>

namespace tfmetal {

inline constexpr int kDecMaxBeams = 8;
inline constexpr int kDecMaxCtx = 1024;
inline constexpr int kDecMaxFinHyp = 16;
inline constexpr int kDecXAttnSplit = 8;

// Must match struct DecState in tf_transformer_dec.metal byte-for-byte!
struct DecState {
    int pos;                // next token position to feed into decoder (0..kDecMaxCtx-1)
    int step;               // number of generated tokens after prompt (0, 1, 2, ...)
    int max_steps;          // max new tokens to generate
    int prompt_len;         // initial prompt length
    int beam_size;          // 1 (greedy), 3 (Florence-2), 5 (Whisper), .. 8
    int active_beams;       // 1 at step 0, then beam_size
    int done;               // 1 when decoding complete
    int n_finished;         // count of finished hypotheses
    // Finished texts that end the search (early_stopping=True, or beam_size * patience in Whisper).
    // tf_fl_beam_commit: 0 for early_stopping=False, -1 for "never".
    int target_finished;
    float length_penalty;   // beam length penalty exponent
    // Whisper token / timestamp rule parameters
    int eot_id;
    int no_ts_id;
    int ts_begin_id;
    int blank_tok_id;
    int use_ts_rules;
    int suppress_blank;
    int max_init_ts;        // max_initial_timestamp_index (e.g., 50), or -1
    // Generic HuggingFace / Florence-2 decoder rule parameters
    int eos_id;             // e.g., 2 for BART / Florence-2
    int no_repeat_ngram;    // e.g., 3 (default) or 0 (disabled)
    // >= 0: the first new token (HF forced_bos_token_id), else -1. A host may put it at the end of
    // dec_prompt itself. Then nothing is forced, and the length penalty still counts it as new.
    int forced_bos_id;
    int ping;               // double-buffer toggle (0 or 1)
    int best_fin_idx;
    int forced_eos_at_max;  // 1: only eos_id on the last step (HF ForcedEOSTokenLogitsProcessor)
    int eot_ranks;          // Whisper's beam search: how many of the best candidates may end a text

    int   cur_tok[kDecMaxBeams];
    float beam_score[kDecMaxBeams];
    int   seq_len[kDecMaxBeams];

    float fin_score[kDecMaxFinHyp];
    float fin_cum_lp[kDecMaxFinHyp];
    int   fin_len[kDecMaxFinHyp];

    int    out_tokens[2][kDecMaxBeams][kDecMaxCtx];
    int    fin_tokens[kDecMaxFinHyp][kDecMaxCtx];
    int8_t kv_map[2][kDecMaxBeams][kDecMaxCtx];
};

static_assert(sizeof(DecState) % 16 == 0, "DecState size must remain 16-byte aligned");

} // namespace tfmetal
