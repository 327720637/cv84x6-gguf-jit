#include "sampler_rows.hpp"
#include "sampling.hpp"

namespace cv84x6::backend {

const uint16_t* HostSamplerRows::mapped_logits(BackendContext& ctx, const ggml_tensor* logits) {
    if (!logits->buffer || ggml_is_empty(logits) ||
        env_flag("CV84X6_NO_BIAS_SHORTLIST")) return nullptr;
    auto* buf = find_buffer(logits->buffer);
    if (!buf) return nullptr;
    const uint64_t off = buf->offset_of(logits);
    {
        std::lock_guard<std::mutex> lock(buf->mu);
        const auto it = buf->pending_logits.find(off);
        if (it == buf->pending_logits.end()) return nullptr;
        const auto& entry = it->second;
        if (entry.backend_ctx != &ctx || entry.gen != ctx.pending_logits_gen ||
            entry.kind != PendingLogitsKind::ReadyIon || entry.n_outputs != logits->ne[1] ||
            entry.vocab_size != logits->ne[0]) return nullptr;
    }
    const size_t n_elems = ggml_nelements(logits);
    if (ctx.opt_mmap_ion) {
        auto* base = static_cast<const uint16_t*>(ctx.logits_ion.map());
        if (base) {
            ctx.logits_ion.invalidate(0, n_elems * sizeof(uint16_t));
            return base;
        }
    }
    ctx.host_bf16_out.resize(n_elems);
    ctx.logits_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), 0);
    return ctx.host_bf16_out.data();
}

bool HostSamplerRows::prepare(BackendContext& ctx, ggml_cgraph* graph, int first, const ggml_tensor* logits) {
    plan = detail::SamplingPrefix::match(graph, first, logits);
    if (plan.rows.empty()) return false;
    const size_t width = logits->ne[0];
    const bool sparse = std::all_of(plan.rows.begin(), plan.rows.end(), [](const auto& row) {
        return ggml_nelements(row.ids) <= 64;
    });
    const auto* mapped = sparse ? mapped_logits(ctx, logits) : nullptr;
    std::vector<float> source, scores;
    if (!mapped && !ggml_is_empty(logits)) {
        source.resize(ggml_nelements(logits));
        if (!read_tensor_to_host(logits, source.data(), source.size() * sizeof(float))) return false;
    }
    std::vector<int32_t> order;
    std::vector<SampleCand> best;
    selected.reserve(plan.rows.size());
    for (const auto& row : plan.rows) {
        const size_t count = ggml_nelements(row.ids);
        const size_t k = row.top->ne[0];
        std::vector<float> bias(count);
        std::vector<int32_t> ids(count);
        if (!read_tensor_to_host(row.bias, bias.data(), count * sizeof(float)) ||
            !read_tensor_to_host(row.ids, ids.data(), count * sizeof(int32_t))) return false;
        const bool pad = row.index == static_cast<size_t>(logits->ne[1]);
        auto& out = selected.emplace_back();
        if (mapped || (sparse && pad)) {
            const size_t prefix = std::min(width, k + count);
            const auto* src = pad ? nullptr : mapped + row.index * width;
            order.resize(prefix);
            if (src) {
                if (!bf16_topk_neon<true>(src, width, prefix, best)) return false;
                for (size_t i = 0; i < prefix; ++i) order[i] = best[i].id;
            } else {
                std::iota(order.begin(), order.end(), 0);
            }
            auto read = [src](int32_t id) { return src ? bf16_to_f32(src[id]) : 0.0f; };
            if (!detail::SamplingPrefix::merge(width, k, order, bias.data(), ids.data(),
                                               count, read, out.ids, out.values)) return false;
            if (src) ++ctx.stats.bias_mapped_rows;
        } else {
            const float* src = pad ? nullptr : source.data() + row.index * width;
            if (!detail::SamplingPrefix::select(src, width, k, bias.data(), ids.data(),
                                                count, order, out.values, scores)) return false;
            out.ids.assign(order.begin(), order.end());
        }
    }
    return true;
}

} // namespace cv84x6::backend
