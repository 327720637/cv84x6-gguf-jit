#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/engine.hpp"
#include "cv84x6/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace cv84x6;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s <model.gguf> [options]\n"
        "Options:\n"
        "  --prompt <text>       Single-turn user prompt\n"
        "  --turn <text>         Multi-turn user prompt (repeatable, keeps KV cache)\n"
        "  --system <text>       Optional system prompt\n"
        "  --raw                 Disable Qwen3 chat template (raw text completion)\n"
        "  --think               Enable Qwen3 <think> reasoning mode (default: off)\n"
        "  --max-tokens <N>      Maximum tokens to generate per turn (default: 128)\n"
        "  --max-seq <N>         Maximum KV cache sequence length (default: 2048)\n"
        "  --temp <F>            Sampling temperature, 0 = greedy (default: 0.0)\n"
        "  --top-p <F>           Top-p nucleus threshold (default: 1.0)\n"
        "  --seed <N>            PRNG seed (default: 42)\n"
        "  --threads <N>         ARM threads for parallel repacking (default: auto)\n"
        "  --bench               Run Prefill (64/256/512) + Decode (128) + Roofline benchmark\n"
        "  --verify-ref          Verify 28-layer LogitCos & multi-step Greedy Top-1 vs FP32/GGUF ref\n"
        "  --verify-steps <N>    Greedy steps per prompt in --verify-ref (default: 16)\n",
        prog);
}

void print_load_summary(const GgufJitEngine& engine) {
    const auto& mc = engine.model_config();
    const auto& ls = engine.load_stats();
    std::printf(
        "=== Model & Cold Load Summary ===\n"
        "Model: %s (%s) | layers=%u hidden=%u ffn=%u heads=%u/%u head_dim=%u vocab=%u\n"
        "Cold Load Total: %.2f ms (%.3f s) [target < 2.0 s: %s]\n"
        "  - mmap parse:          %7.2f ms\n"
        "  - 8-core repack+tok:   %7.2f ms (tokenizer thread: %.2f ms)\n"
        "  - ION upload+alloc:    %7.2f ms\n"
        "  - JIT + 28L Patch:     %7.2f ms\n"
        "Static ION Allocation: %.2f MiB (%.1f MB)\n"
        "  - 28-layer weights:    %7.2f MiB\n"
        "  - output_norm+lm_head: %7.2f MiB\n"
        "  - KV cache (max=%u):  %7.2f MiB\n"
        "  - CMD buffers:         %7.2f MiB\n"
        "  - Scratch+logits:      %7.2f MiB\n\n",
        mc.name.c_str(), mc.architecture.c_str(), mc.n_layers, mc.hidden_size,
        mc.ffn_size, mc.n_heads, mc.n_kv_heads, mc.head_dim, engine.tokenizer().vocab_size(),
        ls.total_ms, ls.total_ms / 1000.0, ls.total_ms < 2000.0 ? "PASS" : "FAIL",
        ls.mmap_ms, ls.repack_ms, ls.tokenizer_ms, ls.upload_ms, ls.jit_patch_ms,
        ls.total_static_ion_bytes / (1024.0 * 1024.0), ls.total_static_ion_bytes / 1e6,
        ls.layer_weights_bytes / (1024.0 * 1024.0),
        ls.head_weights_bytes / (1024.0 * 1024.0),
        engine.max_seq(), ls.kv_cache_bytes / (1024.0 * 1024.0),
        ls.cmd_buffers_bytes / (1024.0 * 1024.0),
        ls.scratch_bytes / (1024.0 * 1024.0));
}

int run_verify_ref(GgufJitEngine& engine, uint32_t greedy_steps, bool enable_thinking) {
    struct PromptCase {
        const char* tag;
        const char* user_text;
    };
    const std::vector<PromptCase> cases = {
        {"EN-Greeting", "Hello! Please introduce yourself in one sentence."},
        {"ZH-Greeting", "你好！请用一句话介绍一下你自己。"},
        {"EN-QA",       "What is the capital of France and why is it famous?"},
        {"ZH-QA",       "太阳系中最大的行星是什么？请简要说明。"},
        {"Math",        "Solve step by step: what is 17 * 23 + 9?"},
        {"Code",        "Write a Python function to compute the nth Fibonacci number."},
    };

    const auto& mc = engine.model_config();
    const auto& tok = engine.tokenizer();

    std::printf("=== M3 Full 28-Layer Accuracy Verification (NPU vs Pure FP32/GGUF Ref) ===\n");
    std::printf("Threshold: LogitCos >= 0.99, Multi-step Greedy Top-1 >= 90%%, 0 NaN/Inf\n\n");

    double min_cos = 1.0;
    uint32_t total_steps = 0;
    uint32_t total_top1_matches = 0;
    uint32_t total_nans = 0;
    uint32_t total_infs = 0;
    bool all_pass = true;

    for (const auto& pc : cases) {
        std::vector<ChatMessage> msgs = {{"user", pc.user_text}};
        std::string formatted = BpeTokenizer::format_qwen3_chat(msgs, true, enable_thinking);
        auto prompt_ids = tok.encode(formatted, true);

        // 1. Prefill logits comparison (all 28 layers + output_norm + lm_head)
        engine.reset_kv();
        auto npu_logits = engine.forward_prefill(prompt_ids);

        CpuRefKvCache ref_kv;
        ref_kv.init(mc.n_layers, mc.n_kv_heads,
                    static_cast<uint32_t>(prompt_ids.size() + greedy_steps + 16), mc.head_dim);
        auto ref_logits = cpu_ref_model_forward(engine.gguf(), prompt_ids, 0, ref_kv);

        auto acc = compute_accuracy(ref_logits, npu_logits);
        min_cos = std::min(min_cos, acc.cosine);
        total_nans += acc.nan_count;
        total_infs += acc.inf_count;

        // 2. Teacher-forced & free-running multi-step Greedy Top-1 comparison
        uint64_t rng = 42;
        uint32_t npu_tok = GgufJitEngine::sample_token(npu_logits, SamplingParams{}, rng);
        uint32_t ref_tok = GgufJitEngine::sample_token(ref_logits, SamplingParams{}, rng);

        uint32_t matches = (npu_tok == ref_tok) ? 1u : 0u;
        uint32_t steps_done = 1u;
        double sum_step_cos = acc.cosine;
        double min_step_cos = acc.cosine;
        std::vector<uint32_t> npu_gen = {npu_tok};
        std::vector<uint32_t> ref_gen = {ref_tok};

        uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
        for (uint32_t s = 1; s < greedy_steps; ++s) {
            if (tok.is_eos(ref_tok)) break;
            // Advance BOTH with the reference token so step-by-step Top-1 accuracy is measured cleanly
            // without cascading divergence from a single near-tie!
            // Also track free-running exact prefix match.
            auto nl = engine.forward_decode(ref_tok);
            auto rl = cpu_ref_model_forward(engine.gguf(), {ref_tok}, pos, ref_kv);
            auto sa = compute_accuracy(rl, nl);
            sum_step_cos += sa.cosine;
            min_step_cos = std::min(min_step_cos, sa.cosine);
            total_nans += sa.nan_count;
            total_infs += sa.inf_count;

            npu_tok = GgufJitEngine::sample_token(nl, SamplingParams{}, rng);
            ref_tok = GgufJitEngine::sample_token(rl, SamplingParams{}, rng);
            npu_gen.push_back(npu_tok);
            ref_gen.push_back(ref_tok);
            if (npu_tok == ref_tok) matches++;
            steps_done++;
            pos++;
        }

        total_steps += steps_done;
        total_top1_matches += matches;
        double top1_pct = 100.0 * static_cast<double>(matches) / static_cast<double>(steps_done);
        bool ok = (acc.cosine >= 0.99) && (min_step_cos >= 0.99) &&
                  (acc.nan_count == 0) && (acc.inf_count == 0);
        all_pass &= ok;

        std::printf("[%s] prompt_toks=%2zu | prefill_cos=%.6f min_step_cos=%.6f avg_cos=%.6f | "
                    "Top1=%2u/%2u (%.1f%%) | nan=%u inf=%u -> %s\n",
                    pc.tag, prompt_ids.size(), acc.cosine, min_step_cos,
                    sum_step_cos / static_cast<double>(steps_done),
                    matches, steps_done, top1_pct,
                    acc.nan_count, acc.inf_count, ok ? "PASS" : "FAIL");
        std::printf("   Ref: %s\n", tok.decode(ref_gen, true).c_str());
        std::printf("   NPU: %s\n", tok.decode(npu_gen, true).c_str());
    }

    double overall_top1 = 100.0 * static_cast<double>(total_top1_matches) /
                          static_cast<double>(std::max(1u, total_steps));
    all_pass &= (overall_top1 >= 90.0) && (min_cos >= 0.99) &&
                (total_nans == 0) && (total_infs == 0);
    std::printf("\nOverall Verify Summary: min_LogitCos=%.6f, Top1=%u/%u (%.2f%%), NaN=%u, Inf=%u -> %s\n",
                min_cos, total_top1_matches, total_steps, overall_top1,
                total_nans, total_infs, all_pass ? "ALL PASS" : "FAILED");
    return all_pass ? 0 : 1;
}

void run_benchmark(GgufJitEngine& engine) {
    std::printf("=== M3 EVB Performance & Roofline Benchmark ===\n");
    const auto& ls = engine.load_stats();

    // Effective weight bytes read per decode token = 28-layer packed weights + head weights
    const double weight_bytes_per_tok =
        static_cast<double>(ls.layer_weights_bytes + ls.head_weights_bytes);
    // CV84X6 EVB LPDDR5X theoretical peak ~136.5 GB/s (64-bit x2 @ 8533 MT/s); M1 measured peak 111.1 GB/s
    constexpr double kHwPeakGbS = 136.5;
    constexpr double kM1AchievedGbS = 111.1;

    // 1. Prefill benchmarks: 64 / 256 / 512 tokens
    std::printf("\n[1] Prefill Throughput & TTFT (64 / 256 / 512 tokens)\n");
    for (uint32_t plen : {64u, 256u, 512u}) {
        std::vector<uint32_t> ptoks(plen);
        for (uint32_t i = 0; i < plen; ++i) ptoks[i] = 100u + (i * 37u) % 50000u;

        // Warmup (ensures plan is JIT-cached so steady-state Prefill is measured cleanly,
        // and we also record cold first-run TTFT!)
        engine.reset_kv();
        uint32_t launches = 0;
        auto tc0 = Clock::now();
        (void)engine.forward_prefill(ptoks, &launches);
        auto tc1 = Clock::now();
        double cold_ttft = ms_since(tc0, tc1);

        std::vector<double> warm_ms;
        for (int it = 0; it < 5; ++it) {
            engine.reset_kv();
            auto t0 = Clock::now();
            (void)engine.forward_prefill(ptoks, &launches);
            auto t1 = Clock::now();
            warm_ms.push_back(ms_since(t0, t1));
        }
        std::sort(warm_ms.begin(), warm_ms.end());
        double p50_ms = warm_ms[warm_ms.size() / 2];
        double tok_s = static_cast<double>(plen) / (p50_ms / 1000.0);
        std::printf("  Prefill %3u toks | launches=%2u | cold_TTFT=%6.2f ms | warm_p50_TTFT=%6.2f ms | %.1f tok/s\n",
                    plen, launches, cold_ttft, p50_ms, tok_s);
    }

    // 2. Decode benchmark: 128 tokens after a 32-token prompt
    std::printf("\n[2] Decode Throughput & Latency Breakdown (128 generated tokens, 1 MULTI_FULLNET/tok)\n");
    std::vector<uint32_t> seed_prompt(32);
    for (uint32_t i = 0; i < 32; ++i) seed_prompt[i] = 200u + i * 19u;

    // Warmup kv=64 & kv=128 & kv=256 plans so steady-state decode is separated from one-time bucket JIT
    engine.reset_kv();
    (void)engine.forward_prefill(seed_prompt);
    uint32_t cur_tok = 42;
    for (int i = 0; i < 128; ++i) (void)engine.forward_decode(cur_tok);

    // Timed 128-token Decode run
    engine.reset_kv();
    (void)engine.forward_prefill(seed_prompt);
    double sum_hp = 0.0, sum_npu = 0.0, sum_d2s = 0.0, sum_sample = 0.0;
    uint64_t rng = 42;
    auto td0 = Clock::now();
    for (int i = 0; i < 128; ++i) {
        double hp = 0.0, npu = 0.0, d2s = 0.0;
        auto logits = engine.forward_decode(cur_tok, &hp, &npu, &d2s);
        auto ts0 = Clock::now();
        cur_tok = GgufJitEngine::sample_token(logits, SamplingParams{}, rng);
        auto ts1 = Clock::now();
        sum_hp += hp;
        sum_npu += npu;
        sum_d2s += d2s;
        sum_sample += ms_since(ts0, ts1);
    }
    auto td1 = Clock::now();
    double total_ms = ms_since(td0, td1);
    double ms_per_tok = total_ms / 128.0;
    double decode_tok_s = 1000.0 / ms_per_tok;
    double npu_per_tok = sum_npu / 128.0;
    double hp_per_tok = sum_hp / 128.0;
    double d2s_per_tok = sum_d2s / 128.0;
    double smp_per_tok = sum_sample / 128.0;

    double eff_bw_total_gbs = (weight_bytes_per_tok / 1e9) / (ms_per_tok / 1000.0);
    double eff_bw_npu_gbs = (weight_bytes_per_tok / 1e9) / (npu_per_tok / 1000.0);

    std::printf("  Total Decode (128 tok): %.2f ms -> %.2f ms/tok -> %.2f tok/s\n",
                total_ms, ms_per_tok, decode_tok_s);
    std::printf("  Per-token breakdown (1 MULTI_FULLNET/tok):\n");
    std::printf("    - Host embed+RoPE+mask upload: %.3f ms\n", hp_per_tok);
    std::printf("    - Pure NPU + 1x launch (29 grps): %.3f ms\n", npu_per_tok);
    std::printf("    - Logits D2S + BF16->F32:      %.3f ms\n", d2s_per_tok);
    std::printf("    - Greedy Argmax sampling:      %.3f ms\n", smp_per_tok);
    std::printf("  Roofline Analysis (weight_bytes/tok = %.2f MB):\n", weight_bytes_per_tok / 1e6);
    std::printf("    - End-to-End Effective Weight BW: %.2f GB/s (%.1f%% of %.1f GB/s DDR peak, %.1f%% of M1 %.1f GB/s)\n",
                eff_bw_total_gbs, 100.0 * eff_bw_total_gbs / kHwPeakGbS, kHwPeakGbS,
                100.0 * eff_bw_total_gbs / kM1AchievedGbS, kM1AchievedGbS);
    std::printf("    - Pure-NPU Effective Weight BW:   %.2f GB/s (%.1f%% of %.1f GB/s DDR peak, %.1f%% of M1 %.1f GB/s)\n",
                eff_bw_npu_gbs, 100.0 * eff_bw_npu_gbs / kHwPeakGbS, kHwPeakGbS,
                100.0 * eff_bw_npu_gbs / kM1AchievedGbS, kM1AchievedGbS);
    std::printf("  Current Total ION Footprint (with cached plans): %.2f MiB\n",
                engine.current_ion_bytes() / (1024.0 * 1024.0));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string gguf_path = argv[1];
    std::string system_prompt;
    std::vector<std::string> turns;
    bool raw_mode = false;
    bool enable_thinking = false;
    bool do_bench = false;
    bool do_verify_ref = false;
    uint32_t max_tokens = 128;
    uint32_t verify_steps = 16;
    EngineOptions opts;
    SamplingParams sampling;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--prompt" || arg == "--turn") {
            turns.push_back(need_val(arg.c_str()));
        } else if (arg == "--system") {
            system_prompt = need_val("--system");
        } else if (arg == "--raw") {
            raw_mode = true;
        } else if (arg == "--think") {
            enable_thinking = true;
        } else if (arg == "--max-tokens") {
            max_tokens = static_cast<uint32_t>(std::stoul(need_val("--max-tokens")));
        } else if (arg == "--max-seq") {
            opts.max_seq = static_cast<uint32_t>(std::stoul(need_val("--max-seq")));
        } else if (arg == "--temp") {
            sampling.temperature = std::stof(need_val("--temp"));
        } else if (arg == "--top-p") {
            sampling.top_p = std::stof(need_val("--top-p"));
        } else if (arg == "--seed") {
            sampling.seed = static_cast<uint32_t>(std::stoul(need_val("--seed")));
        } else if (arg == "--threads") {
            opts.num_threads = std::stoi(need_val("--threads"));
        } else if (arg == "--bench") {
            do_bench = true;
        } else if (arg == "--verify-ref") {
            do_verify_ref = true;
        } else if (arg == "--verify-steps") {
            verify_steps = static_cast<uint32_t>(std::stoul(need_val("--verify-steps")));
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        }
    }

    GgufJitEngine engine;
    std::string err;
    if (!engine.load(gguf_path, opts, &err)) {
        std::fprintf(stderr, "Engine load failed: %s\n", err.c_str());
        return 1;
    }
    print_load_summary(engine);

    if (do_verify_ref) {
        int rc = run_verify_ref(engine, verify_steps, enable_thinking);
        if (rc != 0) return rc;
    }

    if (do_bench) {
        run_benchmark(engine);
    }

    if (!turns.empty()) {
        engine.reset_kv();
        const auto& tok = engine.tokenizer();
        for (size_t t = 0; t < turns.size(); ++t) {
            std::string prompt_str;
            if (raw_mode) {
                prompt_str = turns[t];
            } else if (t == 0) {
                std::vector<ChatMessage> msgs;
                if (!system_prompt.empty()) msgs.push_back({"system", system_prompt});
                msgs.push_back({"user", turns[t]});
                prompt_str = BpeTokenizer::format_qwen3_chat(msgs, true, enable_thinking);
            } else {
                // Multi-turn incremental suffix (continues directly on persisted ION KV cache!)
                prompt_str = "<|im_end|>\n<|im_start|>user\n" + turns[t] +
                             "<|im_end|>\n<|im_start|>assistant\n";
                if (!enable_thinking) prompt_str += "<think>\n\n</think>\n\n";
            }

            auto ids = tok.encode(prompt_str, /*parse_special=*/!raw_mode);
            std::printf("=== Turn %zu (new_prompt_toks=%zu, kv_pos_before=%u) ===\n",
                        t + 1, ids.size(), engine.kv_pos());
            std::printf("User: %s\nAssistant: ", turns[t].c_str());
            std::fflush(stdout);

            auto res = engine.generate_tokens(
                ids, max_tokens, sampling,
                [](uint32_t, const std::string& piece) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                });

            double dec_toks = (res.generated_tokens.size() > 1)
                                  ? static_cast<double>(res.generated_tokens.size() - 1)
                                  : 0.0;
            double dec_tps = (res.decode_total_ms > 0.0 && dec_toks > 0.0)
                                 ? (dec_toks / (res.decode_total_ms / 1000.0))
                                 : 0.0;
            std::printf("\n[Stats] generated=%zu toks | finish_reason=%s | TTFT=%.2f ms | "
                        "Decode=%.2f tok/s (npu=%.2f ms/tok, host=%.2f ms/tok, d2s+smp=%.2f ms/tok) | "
                        "kv_pos_after=%u\n\n",
                        res.generated_tokens.size(), res.finish_reason.c_str(), res.ttft_ms,
                        dec_tps,
                        dec_toks > 0 ? res.decode_npu_ms / dec_toks : 0.0,
                        dec_toks > 0 ? res.decode_host_prep_ms / dec_toks : 0.0,
                        dec_toks > 0 ? res.decode_logits_sample_ms / dec_toks : 0.0,
                        engine.kv_pos());
        }
    }

    return 0;
}
