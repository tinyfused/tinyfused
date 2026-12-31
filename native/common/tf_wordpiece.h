// SPDX-License-Identifier: MIT
// The tokenizer of BERT (BertNormalizer, BertPreTokenizer, WordPiece) for many short texts on one processor core.
//
// Everything that depends on Unicode comes from the original tokenizer: the caller asks it once per character what it
// makes of that character and stores the answer with set_char. A text with a character that is not stored yet, or with
// one that has no meaning on its own, is not guessed: its status says so and the caller gives it to the original.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace tfcommon {

class WordPiece {
public:
    enum Status : uint8_t { DONE = 0, UNKNOWN_CHAR = 1, ORIGINAL = 2 };
    enum Kind : uint8_t { LETTER = 0, SPACE = 1, PUNCTUATION = 2 };
    static constexpr int MAX_BYTES = 62;  // the longest entry of the vocabulary, without the ##

    // Entry i holds the bytes [offs[i], offs[i + 1]) of blob. False: this vocabulary is not for this class.
    bool load(const char* blob, const int64_t* offs, int32_t n, int32_t unk, int32_t cls, int32_t sep, int32_t max_chars) {
        if (n <= 0 || max_chars <= 0 || unk < 0 || cls < 0 || sep < 0) return false;
        unk_ = unk, cls_ = cls, sep_ = sep, max_chars_ = max_chars;
        blob_.assign(blob, (size_t)offs[n]);
        size_t size = 64;
        while (size < (size_t)n * 4) size *= 2;
        for (int side = 0; side < 2; ++side) {
            table_[side].assign(size, Slot{0, 0, 0, -1});
            std::memset(lengths_[side], 0, sizeof lengths_[side]);
        }
        mask_ = size - 1;
        for (int32_t i = 0; i < n; ++i) {
            const char* s = blob_.data() + offs[i];
            int64_t len = offs[i + 1] - offs[i];
            const int side = len > 2 && s[0] == '#' && s[1] == '#';
            // "##" and "##x" are also words of their own. The normalizer cuts at every #, so neither can be looked up.
            if (side) s += 2, len -= 2;
            if (len <= 0) continue;
            if (len > MAX_BYTES) return false;
            const uint64_t h = hash(s, (int)len);
            size_t at = place(h);
            while (table_[side][at].id >= 0) at = (at + 1) & mask_;
            table_[side][at] = Slot{h, (uint32_t)(s - blob_.data()), (uint32_t)len, i};
            lengths_[side][(uint8_t)s[0]] |= 1ull << len;
        }
        std::memset(ascii_, UNSET, sizeof ascii_);
        chars_.clear();
        return true;
    }

    // What the original makes of one character: the characters it leaves (none, one or more) and the kind of each.
    // count < 0 stands for a character that gets its meaning from its neighbours.
    bool set_char(uint32_t c, const uint32_t* to, const uint8_t* kinds, int count) {
        Char v;
        v.original = count < 0;
        for (int i = 0; i < count; ++i) {
            if (kinds[i] > PUNCTUATION) return false;
            v.parts.push_back({to[i], kinds[i]});
        }
        if (c < 128) {
            if (count > 1 || (count == 1 && to[0] > 127)) return false;
            ascii_[c] = (uint8_t)(count < 0 ? (int)ONLY_ORIGINAL : count == 0 ? (int)DROP : (int)kinds[0]);
            ascii_to_[c] = count == 1 ? (char)to[0] : 0;
        } else {
            chars_[c] = std::move(v);
        }
        return true;
    }

    // The tokens of one text without the special ones, `room` of them at most.
    Status text(const char* s, int64_t n, int64_t room, std::vector<int32_t>& out) {
        const size_t base = out.size(), end = base + (size_t)std::max<int64_t>(room, 0);
        word_.clear(), count_ = 0;
        for (int64_t i = 0; i < n;) {
            const uint8_t b = (uint8_t)s[i];
            if (b < 128) {
                ++i;
                const uint8_t kind = ascii_[b];
                if (kind == LETTER) {
                    word_.push_back(ascii_to_[b]), ++count_;
                } else if (kind == SPACE) {
                    flush(out);
                } else if (kind == PUNCTUATION) {
                    flush(out), word_.push_back(ascii_to_[b]), count_ = 1, flush(out);
                } else if (kind != DROP) {
                    return kind == UNSET ? UNKNOWN_CHAR : ORIGINAL;
                }
            } else {
                uint32_t c;
                const int len = decode(s + i, n - i, c);
                if (!len) return ORIGINAL;
                i += len;
                const auto it = chars_.find(c);
                if (it == chars_.end()) return UNKNOWN_CHAR;
                if (it->second.original) return ORIGINAL;
                for (const Part& p : it->second.parts) {
                    if (p.kind != LETTER) flush(out);
                    if (p.kind != SPACE) append(p.c), ++count_;
                    if (p.kind == PUNCTUATION) flush(out);
                }
            }
            // The rest of a long text does not count, but a later word cannot change what stands here either.
            if (out.size() >= end) {
                out.resize(end);
                word_.clear(), count_ = 0;
                return rest(s + i, n - i);
            }
        }
        flush(out);
        if (out.size() > end) out.resize(end);
        return DONE;
    }

    int32_t cls() const { return cls_; }
    int32_t sep() const { return sep_; }

private:
    struct Slot {
        uint64_t hash;
        uint32_t at, len;
        int32_t id;
    };
    struct Part {
        uint32_t c;
        uint8_t kind;
    };
    struct Char {
        bool original = false;
        std::vector<Part> parts;
    };
    enum : uint8_t { DROP = 3, ONLY_ORIGINAL = 4, UNSET = 5 };
    static constexpr uint64_t PRIME = 0x9E3779B97F4A7C15ull;

    static uint64_t step(uint64_t h, char c) { return h * PRIME + (uint8_t)c + 1; }
    static uint64_t hash(const char* s, int n) {
        uint64_t h = 0;
        for (int i = 0; i < n; ++i) h = step(h, s[i]);
        return h;
    }
    size_t place(uint64_t h) const { return (size_t)((h ^ (h >> 29)) * 0xBF58476D1CE4E5B9ull >> 32) & mask_; }

    int32_t find(int side, uint64_t h, const char* s, int len) const {
        for (size_t at = place(h);; at = (at + 1) & mask_) {
            const Slot& v = table_[side][at];
            if (v.id < 0) return -1;
            if (v.hash == h && v.len == (uint32_t)len && !std::memcmp(blob_.data() + v.at, s, (size_t)len)) return v.id;
        }
    }

    // One word: the longest entry that fits, then the longest one for what is left. A word with a part that no entry
    // fits, and one of too many characters, is one unknown token.
    void flush(std::vector<int32_t>& out) {
        if (word_.empty()) return;
        const size_t base = out.size();
        const int n = (int)word_.size();
        const char* w = word_.data();
        bool known = count_ <= max_chars_;
        for (int at = 0, side = 0; known && at < n; side = 1) {
            const int most = std::min(n - at, MAX_BYTES);
            uint64_t left = lengths_[side][(uint8_t)w[at]] & (~0ull >> (63 - most));
            const int reach = left ? 63 - __builtin_clzll(left) : 0;
            prefix_[0] = 0;
            for (int i = 0; i < reach; ++i) prefix_[i + 1] = step(prefix_[i], w[at + i]);
            int32_t id = -1;
            while (left) {
                const int len = 63 - __builtin_clzll(left);
                left &= ~(1ull << len);
                id = find(side, prefix_[len], w + at, len);
                if (id >= 0) {
                    out.push_back(id), at += len;
                    break;
                }
            }
            known = id >= 0;
        }
        if (!known) out.resize(base), out.push_back(unk_);
        word_.clear(), count_ = 0;
    }

    // Past the last token that counts only the question remains whether the text is one for the original.
    Status rest(const char* s, int64_t n) const {
        for (int64_t i = 0; i < n;) {
            const uint8_t b = (uint8_t)s[i];
            if (b < 128) {
                ++i;
                if (ascii_[b] >= ONLY_ORIGINAL) return ascii_[b] == UNSET ? UNKNOWN_CHAR : ORIGINAL;
                continue;
            }
            uint32_t c;
            const int len = decode(s + i, n - i, c);
            if (!len) return ORIGINAL;
            i += len;
            const auto it = chars_.find(c);
            if (it != chars_.end() && it->second.original) return ORIGINAL;
        }
        return DONE;
    }

    static int decode(const char* s, int64_t n, uint32_t& c) {
        const uint8_t b = (uint8_t)s[0];
        const int len = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC2 ? 2 : 0;
        if (!len || len > n) return 0;
        c = b & (0xFF >> (len + 1));
        for (int i = 1; i < len; ++i) {
            if (((uint8_t)s[i] & 0xC0) != 0x80) return 0;
            c = c << 6 | ((uint8_t)s[i] & 0x3F);
        }
        return len;
    }
    void append(uint32_t c) {
        if (c < 0x80) {
            word_.push_back((char)c);
        } else if (c < 0x800) {
            word_.push_back((char)(0xC0 | c >> 6)), word_.push_back((char)(0x80 | (c & 63)));
        } else if (c < 0x10000) {
            word_.push_back((char)(0xE0 | c >> 12)), word_.push_back((char)(0x80 | (c >> 6 & 63))), word_.push_back((char)(0x80 | (c & 63)));
        } else {
            word_.push_back((char)(0xF0 | c >> 18)), word_.push_back((char)(0x80 | (c >> 12 & 63)));
            word_.push_back((char)(0x80 | (c >> 6 & 63))), word_.push_back((char)(0x80 | (c & 63)));
        }
    }

    std::string blob_, word_;
    int count_ = 0;  // characters in word_
    std::vector<Slot> table_[2];  // entries that begin a word, and those that continue one
    uint64_t lengths_[2][256];    // bit n: some entry with this first byte has n bytes
    uint64_t prefix_[MAX_BYTES + 1];
    size_t mask_ = 0;
    uint8_t ascii_[128];
    char ascii_to_[128];
    std::unordered_map<uint32_t, Char> chars_;
    int32_t unk_ = -1, cls_ = -1, sep_ = -1, max_chars_ = 100;
};

// Rows of one text, or of two when `pair`, with [CLS] and [SEP] around them, one after the other in ids. A row that is
// for the original gets no tokens. types gets `second` for the second text and the [SEP] after it, and 0 for the rest.
// Returns the number of tokens, or -1 when `room` is too small.
inline int64_t wordpiece_rows(WordPiece& w, const char* text, const int64_t* offs, int32_t rows, bool pair, int32_t max_length,
                              int32_t second, int32_t* ids, int32_t* types, int64_t room, int32_t* counts, uint8_t* status) {
    std::vector<int32_t> a, b;
    int64_t used = 0;
    const int parts = pair ? 2 : 1;
    const int64_t most = max_length - 1 - parts;
    for (int32_t r = 0; r < rows; ++r) {
        a.clear(), b.clear(), counts[r] = 0;
        const int64_t* o = offs + (int64_t)r * parts;
        WordPiece::Status s = most < 1 ? WordPiece::ORIGINAL : WordPiece::DONE;
        if (s == WordPiece::DONE) s = w.text(text + o[0], o[1] - o[0], pair ? INT32_MAX : most, a);
        if (s == WordPiece::DONE && pair) s = w.text(text + o[1], o[2] - o[1], INT32_MAX, b);
        status[r] = s;
        if (s != WordPiece::DONE) continue;
        if (pair && (int64_t)(a.size() + b.size()) > most) {  // the longer one is cut first
            int64_t less = (int64_t)std::min(a.size(), b.size()), more;
            const bool swapped = a.size() > b.size();
            more = less > most ? less : std::max(less, most - less);
            if (less + more > most) less = most / 2, more = less + most % 2;
            a.resize((size_t)(swapped ? more : less)), b.resize((size_t)(swapped ? less : more));
        }
        const int64_t n = (int64_t)(a.size() + b.size()) + 1 + parts;
        if (used + n > room) return -1;
        int32_t* to = ids + used;
        *to++ = w.cls();
        to = std::copy(a.begin(), a.end(), to);
        *to++ = w.sep();
        if (pair) to = std::copy(b.begin(), b.end(), to), *to++ = w.sep();
        const int64_t first = pair ? (int64_t)a.size() + 2 : n;
        std::fill(types + used, types + used + first, 0), std::fill(types + used + first, types + used + n, second);
        counts[r] = (int32_t)n, used += n;
    }
    return used;
}

}  // namespace tfcommon

// The same through ctypes, for the library that includes this file with TF_WORDPIECE_API set to its export prefix.
#ifdef TF_WORDPIECE_API
extern "C" {
TF_WORDPIECE_API void* tf_wp_create(const char* blob, const int64_t* offs, int32_t n, int32_t unk, int32_t cls, int32_t sep, int32_t max_chars) {
    auto* w = new (std::nothrow) tfcommon::WordPiece();
    if (w && !w->load(blob, offs, n, unk, cls, sep, max_chars)) {
        delete w;
        w = nullptr;
    }
    return w;
}
TF_WORDPIECE_API void tf_wp_destroy(void* w) { delete static_cast<tfcommon::WordPiece*>(w); }
TF_WORDPIECE_API int32_t tf_wp_set_char(void* w, uint32_t c, const uint32_t* to, const uint8_t* kinds, int32_t count) {
    return static_cast<tfcommon::WordPiece*>(w)->set_char(c, to, kinds, count);
}
TF_WORDPIECE_API int64_t tf_wp_rows(void* w, const char* text, const int64_t* offs, int32_t rows, int32_t pair, int32_t max_length,
                                    int32_t second, int32_t* ids, int32_t* types, int64_t room, int32_t* counts, uint8_t* status) {
    return tfcommon::wordpiece_rows(*static_cast<tfcommon::WordPiece*>(w), text, offs, rows, pair != 0, max_length, second, ids, types, room, counts, status);
}
}  // extern "C"
#endif
