#include "cv84x6/gguf.hpp"
#include "cv84x6/tokenizer.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <fstream>
#include <string>
#include <vector>

using namespace cv84x6;

namespace {

std::string cp_utf8(uint32_t cp) {
    std::string s;
    if (cp <= 0x7Fu) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

} // namespace

TEST_CASE(test_synthetic_bpe_bytes_merges_and_special_tokens) {
    // Build a full 256-byte GPT-2 base vocab + a few merges + special tokens
    std::vector<std::string> vocab;
    std::vector<int32_t> ttypes;
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra = 256;
    std::string b2u[256];
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
        b2u[b] = cp_utf8(cp);
        vocab.push_back(b2u[b]);
        ttypes.push_back(1);
    }

    // Add merged tokens: "he", "ll", "lo", "hello", "Ġworld"
    std::string sp = b2u[static_cast<unsigned char>(' ')];
    vocab.push_back("he"); ttypes.push_back(1);
    vocab.push_back("ll"); ttypes.push_back(1);
    vocab.push_back("hel"); ttypes.push_back(1);
    vocab.push_back("hell"); ttypes.push_back(1);
    vocab.push_back("hello"); ttypes.push_back(1);
    vocab.push_back(sp + "w"); ttypes.push_back(1);
    vocab.push_back(sp + "wo"); ttypes.push_back(1);
    vocab.push_back(sp + "world"); ttypes.push_back(1);

    uint32_t id_im_start = static_cast<uint32_t>(vocab.size());
    vocab.push_back("<|im_start|>"); ttypes.push_back(3);
    uint32_t id_im_end = static_cast<uint32_t>(vocab.size());
    vocab.push_back("<|im_end|>"); ttypes.push_back(3);
    uint32_t id_cls = static_cast<uint32_t>(vocab.size());
    vocab.push_back("[CLS]"); ttypes.push_back(4);

    std::vector<std::string> merges = {
        "h e", "he l", "hel l", "hell o",
        sp + " w", sp + "w o",
    };

    BpeTokenizer tok;
    ASSERT_TRUE(tok.load_from_vocab(vocab, merges, ttypes, id_im_end, id_im_start));
    ASSERT_TRUE(tok.is_loaded());
    ASSERT_TRUE(tok.is_eos(id_im_end));
    ASSERT_TRUE(!tok.is_eos(id_im_start));

    // Encode special + English + Chinese UTF-8 + newlines -> exact round-trip!
    std::string sample = "<|im_start|>hello world!\n你好世界[CLS]<|im_end|>";
    auto ids = tok.encode(sample, /*parse_special=*/true);
    ASSERT_EQ(ids.front(), id_im_start);
    ASSERT_EQ(ids.back(), id_im_end);
    ASSERT_TRUE(std::find(ids.begin(), ids.end(), id_cls) != ids.end());
    ASSERT_EQ(tok.decode(ids, /*skip_special=*/false), sample);
    ASSERT_EQ(tok.decode(ids, /*skip_special=*/true), "hello world!\n你好世界");

    // Chat template formatting
    auto chat_no_think = BpeTokenizer::format_qwen3_chat({{"user", "Hi"}}, true, false);
    ASSERT_EQ(chat_no_think, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    auto chat_think = BpeTokenizer::format_qwen3_chat({{"user", "Hi"}}, true, true);
    ASSERT_EQ(chat_think, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
}

TEST_CASE(test_real_qwen3_gguf_tokenizer) {
    const char* env_path = std::getenv("CV84X6_TEST_GGUF_PATH");
    const std::string gguf_path = env_path ? std::string(env_path) : std::string();
    std::ifstream probe(gguf_path);
    if (!probe.good()) return;

    GgufFile f;
    ASSERT_TRUE(f.open(gguf_path));

    BpeTokenizer tok;
    std::string err;
    ASSERT_TRUE(tok.load_from_gguf(f, &err));
    ASSERT_EQ(tok.vocab_size(), 151936u);
    ASSERT_EQ(tok.eos_token_id(), 151645u);
    ASSERT_TRUE(tok.is_eos(151645u));
    ASSERT_TRUE(tok.is_eos(151643u));

    // Special token IDs must match Qwen3 official IDs
    auto sp = tok.encode("<|im_start|><|im_end|><think></think>", true);
    ASSERT_EQ(sp.size(), 4u);
    ASSERT_EQ(sp[0], 151644u);
    ASSERT_EQ(sp[1], 151645u);
    ASSERT_EQ(sp[2], 151667u);
    ASSERT_EQ(sp[3], 151668u);

    // Round-trip Chinese + English + contractions + code + numbers
    const std::vector<std::string> texts = {
        "Hello! I'm Qwen3, and it's 2026.",
        "你好！今天天气真不错，请用一句话介绍量子计算。",
        "def fib(n):\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
        BpeTokenizer::format_qwen3_chat({{"system", "You are helpful."}, {"user", "17 * 23 + 9 = ?"}}, true, false),
    };
    for (const auto& s : texts) {
        auto ids = tok.encode(s, true);
        ASSERT_TRUE(ids.size() > 0u);
        ASSERT_EQ(tok.decode(ids, false), s);
    }
}

int main() {
    return test_fw::run_all("test_tokenizer");
}
