// Optional EVB regression for model outputs that span multiple head launches.
// Use the upstream scheduler callback so the probes run before graph reuse.
#include "ggml-alloc.h"
#include "llama.h"
#include "test_framework.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>

namespace {

struct Probe {
    int vocab;
    int rows = 0;
    bool slice_first = false;
    int checked = 0;
    std::string error;

    void verify(ggml_tensor* t) {
        ASSERT_TRUE(t->buffer && std::strcmp(ggml_backend_buffer_name(t->buffer), "CV84X6") == 0);
        ASSERT_TRUE(ggml_is_contiguous(t));
        const size_t size = ggml_nbytes(t);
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
        ++checked;
    }

    static bool evaluate(ggml_tensor* t, bool ask, void* user) {
        auto& probe = *static_cast<Probe*>(user);
        if (ask) return t->type == GGML_TYPE_F32 && t->ne[0] == probe.vocab && t->ne[1] == probe.rows;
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
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = 512;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = Probe::evaluate;
    cp.cb_eval_user_data = &probe;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{llama_init_from_model(model.get(), cp), llama_free};
    ASSERT_TRUE(ctx);
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free};
    ASSERT_TRUE(batch);
    for (int rows : {32, 288}) { // Either side of the 256-row deferred head chunk.
        for (bool first : {false, true}) {
            std::printf("rows=%d slice_first=%d\n", rows, first);
            probe.rows = rows;
            probe.slice_first = first;
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            llama_batch_ext_clear(batch.get());
            for (llama_pos i = 0; i < rows; ++i) {
                const int id = (1000 + i * 17 % 968) % probe.vocab;
                const int at = llama_batch_ext_add_token(batch.get(), 0, id);
                ASSERT_TRUE(at >= 0);
                ASSERT_TRUE(llama_batch_ext_set_pos(batch.get(), at, &i));
                ASSERT_TRUE(llama_batch_ext_set_output_logits(batch.get(), at, true));
            }
            const int before = probe.checked;
            ASSERT_EQ(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()), 0);
            if (!probe.error.empty()) throw test_fw::AssertionFailure(probe.error);
            ASSERT_EQ(probe.checked, before + 1);
        }
    }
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
