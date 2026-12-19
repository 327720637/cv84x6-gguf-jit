#pragma once

#include "cv84x6/gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cv84x6 {

struct ChatMessage {
    std::string role;    // "system", "user", "assistant"
    std::string content;
};

// Pure C++17 zero-dependency GPT-2 / Qwen2 / Qwen3 Byte-Level BPE Tokenizer
// loaded directly from GGUF metadata (tokens + merges + token_type).
class BpeTokenizer {
public:
    BpeTokenizer() = default;

    bool load_from_gguf(const GgufFile& gguf, std::string* err_msg = nullptr);

    // Load directly from vectors (useful for unit tests without a full GGUF)
    bool load_from_vocab(std::vector<std::string> tokens,
                         std::vector<std::string> merges,
                         std::vector<int32_t> token_types,
                         uint32_t eos_id,
                         uint32_t bos_id = 0);

    bool is_loaded() const { return !id_to_token_.empty(); }
    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_token_.size()); }
    uint32_t eos_token_id() const { return eos_id_; }
    uint32_t bos_token_id() const { return bos_id_; }
    bool is_eos(uint32_t token_id) const;
    bool find_token_id(const std::string& tok, uint32_t& out_id) const;

    // Encode UTF-8 text to token IDs (recognizes special tokens when parse_special == true)
    std::vector<uint32_t> encode(const std::string& text, bool parse_special = true) const;

    // Decode token IDs back to UTF-8 text (skip_special hides control tokens like <|im_end|>)
    std::string decode(const std::vector<uint32_t>& ids, bool skip_special = false) const;
    std::string decode_token(uint32_t id, bool skip_special = false) const;

    // Format multi-turn conversation using Qwen3/Qwen3.5 chat template (<|im_start|> / <|im_end|>)
    static std::string format_qwen3_chat(const std::vector<ChatMessage>& messages,
                                         bool add_generation_prompt = true,
                                         bool enable_thinking = false,
                                         bool prefill_think_tag = false);

private:
    void init_byte_tables();
    std::vector<std::string> pretokenize_qwen2(const std::string& segment) const;
    void bpe_encode_chunk(const std::string& raw_chunk, std::vector<uint32_t>& out) const;
    std::string bytes_to_bpe_str(const std::string& raw) const;
    std::string bpe_str_to_bytes(const std::string& bpe) const;

    std::vector<std::string> id_to_token_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;
    // Special tokens sorted by descending length for greedy longest-first matching
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;
    std::unordered_set<uint32_t> special_id_set_;
    std::unordered_set<uint32_t> eos_id_set_;
    uint32_t eos_id_ = 0;
    uint32_t bos_id_ = 0;

    // GPT-2 byte <-> unicode UTF-8 symbol tables
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;
    bool special_first_char_[256] = {};
};

} // namespace cv84x6
