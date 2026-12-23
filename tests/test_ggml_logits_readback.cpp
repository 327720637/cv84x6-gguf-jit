// Verify the order and byte representation of logits across head launches.
// Use the upstream scheduler callback so the probes run before graph reuse.
#include "ggml-alloc.h"
#include "llama.h"
#include "test_framework.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <utility>

namespace {

struct Probe {
    int vocab;
    int rows = 0;
    bool slice_first = false;
    int checked = 0;
    std::string error;
    std::vector<float> values;
    std::vector<int32_t> override_ids;
    bool replaced = false;

    void verify(ggml_tensor* t) {
        if (rows == 0) {
            ASSERT_EQ(ggml_nbytes(t), 0u);
            ++checked;
            return;
        }
        ASSERT_TRUE(t->buffer && std::strcmp(ggml_backend_buffer_name(t->buffer), "CV84X6") == 0);
        ASSERT_TRUE(ggml_is_contiguous(t));
        const size_t size = ggml_nbytes(t);
        ASSERT_TRUE(size >= 33);
        std::vector<float> full(size / sizeof(float), -99.0f);
        std::vector<float> again(full.size(), -77.0f);
        std::array<uint8_t, 31> slice{};
        const auto* bytes = reinterpret_cast<const uint8_t*>(full.data());
        if (slice_first) ggml_backend_tensor_get(t, slice.data() + 1, 3, 29);
        ggml_backend_tensor_get(t, full.data(), 0, size);
        ASSERT_TRUE(std::all_of(full.begin(), full.end(), [](float v) { return std::isfinite(v); }));
        if (slice_first) ASSERT_EQ(std::memcmp(bytes + 3, slice.data() + 1, 29), 0);
        for (size_t off : {size_t(1), size - 33}) {
            ggml_backend_tensor_get(t, slice.data() + 1, off, 29);
            ASSERT_EQ(std::memcmp(bytes + off, slice.data() + 1, 29), 0);
        }
        ggml_backend_tensor_get(t, again.data(), 0, size);
        ASSERT_EQ(std::memcmp(full.data(), again.data(), size), 0);

        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{
            ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free};
        ASSERT_TRUE(ctx);
        auto* copy = ggml_dup_tensor(ctx.get(), t);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf{
            ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_buffer_get_type(t->buffer)),
            ggml_backend_buffer_free};
        ASSERT_TRUE(buf);
        ggml_backend_buffer_clear(buf.get(), 0xc5);
        ggml_backend_tensor_copy(t, copy);
        std::fill(again.begin(), again.end(), -77.0f);
        ggml_backend_tensor_get(copy, again.data(), 0, size);
        ASSERT_EQ(std::memcmp(full.data(), again.data(), size), 0);
        values = std::move(full);
        ++checked;
    }

    static bool evaluate(ggml_tensor* t, bool ask, void* user) {
        auto& probe = *static_cast<Probe*>(user);
        if (ask) {
            // llama_batch output flags can only request increasing unique
            // rows. Replace the copied graph input before the split runs to
            // exercise the other legal GET_ROWS orders on the same graph.
            if (!probe.override_ids.empty() && t->op == GGML_OP_GET_ROWS &&
                std::strstr(ggml_get_name(t->src[1]), "out_ids")) {
                auto* ids = t->src[1];
                if (ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) ||
                    ggml_nelements(ids) != probe.rows) {
                    probe.error = "unexpected output index layout";
                } else {
                    ggml_backend_tensor_set(ids, probe.override_ids.data(), 0, ggml_nbytes(ids));
                    probe.replaced = true;
                }
            }
            // Intermediate projections can have the same width as the vocabulary.
            return (t->flags & GGML_TENSOR_FLAG_OUTPUT) && t->type == GGML_TYPE_F32 &&
                   t->ne[0] == probe.vocab && t->ne[1] == probe.rows;
        }
        try {
            probe.verify(t);
        } catch (const std::exception& e) {
            probe.error = e.what();
        }
        return true;
    }
};

void test_model(const char* path) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{
        llama_model_load_from_file(path, mp), llama_model_free};
    ASSERT_TRUE(model);
    Probe probe{};
    probe.vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    ASSERT_TRUE(probe.vocab > 1);
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 1024;
    cp.n_seq_max = 2;
    cp.kv_unified = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = Probe::evaluate;
    cp.cb_eval_user_data = &probe;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{llama_init_from_model(model.get(), cp), llama_free};
    ASSERT_TRUE(ctx);
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free};
    ASSERT_TRUE(batch);
    using Rows = std::vector<int32_t>;
    auto run = [&](int tokens, int seqs, const Rows& rows, bool first) {
        probe.rows = static_cast<int>(rows.size());
        probe.slice_first = first;
        probe.values.clear();
        probe.replaced = false;
        const bool inject = !std::is_sorted(rows.begin(), rows.end()) ||
                            std::adjacent_find(rows.begin(), rows.end()) != rows.end();
        probe.override_ids = inject ? rows : Rows{};
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        llama_batch_ext_clear(batch.get());
        const int per_seq = tokens / seqs;
        for (int i = 0; i < tokens; ++i) {
            const int id = (1000 + i * 17 % 968) % probe.vocab;
            const int at = llama_batch_ext_add_token(batch.get(), i / per_seq, id);
            const bool output = inject ? i < probe.rows : std::binary_search(rows.begin(), rows.end(), i);
            llama_pos pos = i % per_seq;
            ASSERT_EQ(at, i);
            ASSERT_TRUE(llama_batch_ext_set_pos(batch.get(), at, &pos));
            ASSERT_TRUE(llama_batch_ext_set_output_logits(batch.get(), at, output));
        }
        const int before = probe.checked;
        ASSERT_EQ(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()), 0);
        if (!probe.error.empty()) throw test_fw::AssertionFailure(probe.error);
        ASSERT_EQ(probe.checked, before + 1);
        ASSERT_EQ(probe.replaced, inject);
        ASSERT_EQ(probe.values.size(), rows.size() * probe.vocab);
        if (!rows.empty()) {
            const auto* logits = llama_get_logits(ctx.get());
            ASSERT_TRUE(logits);
            ASSERT_EQ(std::memcmp(logits, probe.values.data(), probe.values.size() * sizeof(float)), 0);
            for (size_t i = 0; i < rows.size(); ++i) {
                const int at = inject ? static_cast<int>(i) : rows[i];
                const auto* row = llama_get_logits_ith(ctx.get(), at);
                ASSERT_TRUE(row);
                ASSERT_EQ(std::memcmp(row, logits + i * probe.vocab, probe.vocab * sizeof(float)), 0);
            }
        }
        return std::move(probe.values);
    };
    auto compare = [&](int tokens, int seqs, std::initializer_list<Rows> selections) {
        Rows all(tokens);
        std::iota(all.begin(), all.end(), 0);
        const auto full = run(tokens, seqs, all, false);
        for (const auto& rows : selections) {
            std::printf("tokens=%d sequences=%d rows=%zu slice_first=1\n", tokens, seqs, rows.size());
            const auto selected = run(tokens, seqs, rows, true);
            for (size_t i = 0; i < rows.size(); ++i) {
                ASSERT_EQ(std::memcmp(selected.data() + i * probe.vocab,
                                      full.data() + size_t(rows[i]) * probe.vocab,
                                      probe.vocab * sizeof(float)), 0);
            }
        }
    };
    compare(1, 1, {{0}});
    compare(8, 1, {{7}, {3, 7}, {1, 5}, {7, 3}, {3, 3}, {7, 6, 5, 4, 3, 2, 1, 0}, {}});
    compare(8, 2, {{3, 7}, {7, 3}});
    for (int n : {32, 288}) {
        Rows all(n);
        std::iota(all.begin(), all.end(), 0);
        compare(n, 1, {all});
    }
    compare(520, 1, {{0, 255, 256, 511, 512, 519}, {519, 512, 255, 255, 0}});
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    ggml_backend_load_all_from_path(argv[2]);
    llama_backend_init();
    int status = 0;
    try {
        test_model(argv[1]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "logits readback failed: %s\n", e.what());
        status = 1;
    }
    llama_backend_free();
    return status;
}
