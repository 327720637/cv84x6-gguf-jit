#include "cv84x6/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <sstream>

namespace cv84x6 {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp <= 0x7Fu) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

// Decode one UTF-8 codepoint starting at s[pos]; advances pos.
uint32_t next_utf8_cp(const std::string& s, size_t& pos) {
    uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if (c0 < 0x80u) {
        pos += 1;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        pos += 2;
        return cp;
    }
    if ((c0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        uint32_t cp = ((c0 & 0x0Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        pos += 3;
        return cp;
    }
    if ((c0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        uint32_t cp = ((c0 & 0x07u) << 18) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        pos += 4;
        return cp;
    }
    pos += 1;
    return c0;
}

// Unicode character classification for Qwen2/Qwen3 pre-tokenizer:
//   \p{L} (letters + CJK), \p{N} (digits), \s (whitespace)
bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0u || cp == 0x3000u || (cp >= 0x2000u && cp <= 0x200Au);
}

bool is_unicode_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u);
}

bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    // Latin-1 Supplement letters, Latin Extended, Greek, Cyrillic, Arabic, Hebrew, etc.
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00F6u) ||
        (cp >= 0x00F8u && cp <= 0x02FFu) || (cp >= 0x0370u && cp <= 0x052Fu) ||
        (cp >= 0x0590u && cp <= 0x06FFu) || (cp >= 0x0900u && cp <= 0x109Fu) ||
        (cp >= 0x1E00u && cp <= 0x1FFFu)) {
        return true;
    }
    // CJK Unified Ideographs, Hiragana, Katakana, Hangul
    if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0xAC00u && cp <= 0xD7AFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x20000u && cp <= 0x2FA1Fu)) {
        return true;
    }
    return false;
}

bool is_crlf(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

// Match English contractions case-insensitively: 's|'t|'re|'ve|'m|'ll|'d
size_t match_contraction(const std::string& s, size_t pos) {
    if (pos + 1 >= s.size() || s[pos] != '\'') return 0;
    char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < s.size()) {
        char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

} // namespace

void BpeTokenizer::init_byte_tables() {
    unicode_to_byte_.clear();
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : extra++;
        byte_to_utf8_[b] = cp_to_utf8(cp);
        unicode_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

bool BpeTokenizer::load_from_gguf(const GgufFile& gguf, std::string* err_msg) {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<int32_t> ttypes;

    if (!gguf.read_tokenizer_tokens(tokens, err_msg)) {
        return false;
    }
    if (gguf.tokenizer_meta().has_merges) {
        if (!gguf.read_tokenizer_merges(merges, err_msg)) {
            return false;
        }
    }
    gguf.read_tokenizer_token_types(ttypes, nullptr); // optional

    const auto& tm = gguf.tokenizer_meta();
    return load_from_vocab(std::move(tokens), std::move(merges), std::move(ttypes),
                           tm.eos_token_id, tm.bos_token_id);
}

bool BpeTokenizer::load_from_vocab(std::vector<std::string> tokens,
                                   std::vector<std::string> merges,
                                   std::vector<int32_t> token_types,
                                   uint32_t eos_id,
                                   uint32_t bos_id) {
    init_byte_tables();
    id_to_token_ = std::move(tokens);
    token_types_ = std::move(token_types);
    if (token_types_.size() != id_to_token_.size()) {
        token_types_.assign(id_to_token_.size(), 1);
    }
    eos_id_ = eos_id;
    bos_id_ = bos_id;

    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size() * 2);
    special_tokens_.clear();
    special_id_set_.clear();
    eos_id_set_.clear();
    eos_id_set_.insert(eos_id_);
    std::fill(std::begin(special_first_char_), std::end(special_first_char_), false);

    for (uint32_t i = 0; i < id_to_token_.size(); ++i) {
        const std::string& tok = id_to_token_[i];
        token_to_id_[tok] = i;
        int32_t tt = token_types_[i];
        // Type 3 = CONTROL (<|im_start|>, <|im_end|>, <|endoftext|>), Type 4 = USER_DEFINED (<think>, </think>)
        if (tt == 3 || tt == 4) {
            if (!tok.empty()) {
                special_tokens_.emplace_back(tok, i);
                special_id_set_.insert(i);
                special_first_char_[static_cast<unsigned char>(tok[0])] = true;
            }
            if (tok == "<|im_end|>" || tok == "<|endoftext|>" || tok == "</s>") {
                eos_id_set_.insert(i);
            }
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size() * 2);
    for (uint32_t rank = 0; rank < merges.size(); ++rank) {
        merge_ranks_[merges[rank]] = rank;
    }
    return true;
}

bool BpeTokenizer::is_eos(uint32_t token_id) const {
    return eos_id_set_.count(token_id) > 0;
}

bool BpeTokenizer::find_token_id(const std::string& tok, uint32_t& out_id) const {
    auto it = token_to_id_.find(tok);
    if (it == token_to_id_.end()) return false;
    out_id = it->second;
    return true;
}

std::string BpeTokenizer::bytes_to_bpe_str(const std::string& raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char ch : raw) {
        out.append(byte_to_utf8_[ch]);
    }
    return out;
}

std::string BpeTokenizer::bpe_str_to_bytes(const std::string& bpe) const {
    std::string out;
    out.reserve(bpe.size());
    size_t pos = 0;
    while (pos < bpe.size()) {
        size_t start = pos;
        uint32_t cp = next_utf8_cp(bpe, pos);
        auto it = unicode_to_byte_.find(cp);
        if (it != unicode_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(bpe, start, pos - start);
        }
    }
    return out;
}

// Qwen2/Qwen3 pre-tokenizer pattern:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> BpeTokenizer::pretokenize_qwen2(const std::string& s) const {
    std::vector<std::string> chunks;
    const size_t n = s.size();
    size_t i = 0;

    while (i < n) {
        // 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (size_t clen = match_contraction(s, i); clen > 0) {
            chunks.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }

        size_t p = i;
        uint32_t cp0 = next_utf8_cp(s, p);

        // 2. Single digit \p{N}
        if (is_unicode_number(cp0)) {
            chunks.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // 3. [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_unicode_letter(cp0)) {
            size_t end = p;
            while (end < n) {
                size_t nxt = end;
                uint32_t cp = next_utf8_cp(s, nxt);
                if (!is_unicode_letter(cp)) break;
                end = nxt;
            }
            chunks.push_back(s.substr(i, end - i));
            i = end;
            continue;
        }
        if (!is_crlf(cp0) && p < n) {
            size_t p2 = p;
            uint32_t cp1 = next_utf8_cp(s, p2);
            if (is_unicode_letter(cp1)) {
                size_t end = p2;
                while (end < n) {
                    size_t nxt = end;
                    uint32_t cp = next_utf8_cp(s, nxt);
                    if (!is_unicode_letter(cp)) break;
                    end = nxt;
                }
                chunks.push_back(s.substr(i, end - i));
                i = end;
                continue;
            }
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        auto is_punct = [](uint32_t cp) {
            return !is_unicode_space(cp) && !is_unicode_letter(cp) && !is_unicode_number(cp);
        };
        if (is_punct(cp0) || (cp0 == ' ' && p < n)) {
            size_t start_p = i;
            size_t cur = p;
            bool ok = is_punct(cp0);
            if (!ok && cp0 == ' ') {
                size_t p2 = p;
                uint32_t cp1 = next_utf8_cp(s, p2);
                if (is_punct(cp1)) {
                    ok = true;
                    cur = p2;
                }
            }
            if (ok) {
                while (cur < n) {
                    size_t nxt = cur;
                    uint32_t cp = next_utf8_cp(s, nxt);
                    if (!is_punct(cp)) break;
                    cur = nxt;
                }
                while (cur < n) {
                    size_t nxt = cur;
                    uint32_t cp = next_utf8_cp(s, nxt);
                    if (!is_crlf(cp)) break;
                    cur = nxt;
                }
                chunks.push_back(s.substr(start_p, cur - start_p));
                i = cur;
                continue;
            }
        }

        // 5. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_space(cp0)) {
            size_t cur = p;
            size_t last_crlf_end = is_crlf(cp0) ? p : 0;
            while (cur < n) {
                size_t nxt = cur;
                uint32_t cp = next_utf8_cp(s, nxt);
                if (!is_unicode_space(cp)) break;
                if (is_crlf(cp)) last_crlf_end = nxt;
                cur = nxt;
            }
            if (last_crlf_end > 0) {
                chunks.push_back(s.substr(i, last_crlf_end - i));
                i = last_crlf_end;
                continue;
            }
            // \s+(?!\S): if followed by non-space and multiple spaces, leave last space for next token
            if (cur < n) {
                // Find start of last space character before cur
                size_t prev = i;
                size_t scan = i;
                while (scan < cur) {
                    prev = scan;
                    next_utf8_cp(s, scan);
                }
                if (prev > i) {
                    chunks.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            chunks.push_back(s.substr(i, cur - i));
            i = cur;
            continue;
        }

        // Fallback: single codepoint
        chunks.push_back(s.substr(i, p - i));
        i = p;
    }

    return chunks;
}

void BpeTokenizer::bpe_encode_chunk(const std::string& raw_chunk,
                                    std::vector<uint32_t>& out) const {
    if (raw_chunk.empty()) return;

    // Fast path: whole byte-encoded chunk is already a single vocabulary token
    std::string full_bpe = bytes_to_bpe_str(raw_chunk);
    if (auto it = token_to_id_.find(full_bpe); it != token_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    // Initialize symbols as individual GPT-2 byte-encoded UTF-8 strings
    std::vector<std::string> syms;
    syms.reserve(raw_chunk.size());
    for (unsigned char ch : raw_chunk) {
        syms.push_back(byte_to_utf8_[ch]);
    }

    std::string pair_key;
    while (syms.size() > 1) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = 0;
        for (size_t k = 0; k + 1 < syms.size(); ++k) {
            pair_key.clear();
            pair_key.append(syms[k]);
            pair_key.push_back(' ');
            pair_key.append(syms[k + 1]);
            auto it = merge_ranks_.find(pair_key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = k;
            }
        }
        if (best_rank == std::numeric_limits<uint32_t>::max()) break;
        syms[best_idx].append(syms[best_idx + 1]);
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    for (const auto& sym : syms) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else {
            // Byte fallback
            std::string raw = bpe_str_to_bytes(sym);
            for (unsigned char ch : raw) {
                auto bit = token_to_id_.find(byte_to_utf8_[ch]);
                if (bit != token_to_id_.end()) out.push_back(bit->second);
            }
        }
    }
}

std::vector<uint32_t> BpeTokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<uint32_t> out;
    if (text.empty() || !is_loaded()) return out;

    size_t pos = 0;
    size_t plain_start = 0;

    auto flush_plain = [&](size_t end_pos) {
        if (end_pos <= plain_start) return;
        std::string seg = text.substr(plain_start, end_pos - plain_start);
        auto chunks = pretokenize_qwen2(seg);
        for (const auto& ch : chunks) {
            bpe_encode_chunk(ch, out);
        }
    };

    if (!parse_special || special_tokens_.empty()) {
        flush_plain(text.size());
        return out;
    }

    while (pos < text.size()) {
        bool matched = false;
        if (special_first_char_[static_cast<unsigned char>(text[pos])]) {
            for (const auto& sp : special_tokens_) {
                const std::string& tok = sp.first;
                if (pos + tok.size() <= text.size() &&
                    text.compare(pos, tok.size(), tok) == 0) {
                    flush_plain(pos);
                    out.push_back(sp.second);
                    pos += tok.size();
                    plain_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            pos += 1;
        }
    }
    flush_plain(text.size());
    return out;
}

std::string BpeTokenizer::decode_token(uint32_t id, bool skip_special) const {
    if (id >= id_to_token_.size()) return "";
    if (skip_special && special_id_set_.count(id) > 0) return "";
    if (special_id_set_.count(id) > 0) return id_to_token_[id];
    return bpe_str_to_bytes(id_to_token_[id]);
}

std::string BpeTokenizer::decode(const std::vector<uint32_t>& ids, bool skip_special) const {
    std::string out;
    for (uint32_t id : ids) {
        out.append(decode_token(id, skip_special));
    }
    return out;
}

std::string BpeTokenizer::format_qwen3_chat(const std::vector<ChatMessage>& messages,
                                            bool add_generation_prompt,
                                            bool enable_thinking,
                                            bool prefill_think_tag) {
    std::string out;
    for (const auto& m : messages) {
        out += "<|im_start|>";
        out += m.role;
        out += "\n";
        out += m.content;
        out += "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (!enable_thinking) {
            out += "<think>\n\n</think>\n\n";
        } else if (prefill_think_tag) {
            out += "<think>\n";
        }
    }
    return out;
}

} // namespace cv84x6
