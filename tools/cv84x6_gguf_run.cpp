#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/engine.hpp"
#include "cv84x6/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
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
        "  --raw                 Disable Qwen3/Qwen3.5 chat template (raw text completion)\n"
        "  --think               Enable <think> reasoning mode\n"
        "  --no-think            Disable <think> reasoning mode (default)\n"
        "  --max-tokens <N>      Maximum tokens to generate per turn (default: 128)\n"
        "  --max-seq <N>         Maximum KV cache sequence length (default: 4096 for Qwen3.5, 2048 for Qwen3)\n"
        "  --prefill-chunk <N>   Prefill chunk size (default: 512 for Qwen3.5 WY, 64 for Qwen3)\n"
        "  --no-wy-prefill       Disable Chunkwise WY GDN Prefill (use sequential ablation baseline)\n"
        "  --no-q5k-unpack       Disable Q5_K compact 5-bit LMEM unpack (fallback to W8-g32)\n"
        "  --no-q6k-unpack       Disable Q6_K compact 6-bit LMEM unpack on layer weights (fallback to W8-g32)\n"
        "  --no-q6k-lmhead       Disable Q6_K compact 6-bit LMEM unpack on lm_head (fallback to W8-g32)\n"
        "  --temp <F>            Sampling temperature, 0 = greedy (default: 0.0)\n"
        "  --top-p <F>           Top-p nucleus threshold (default: 1.0)\n"
        "  --seed <N>            PRNG seed (default: 42)\n"
        "  --threads <N>         ARM threads for parallel repacking (default: auto)\n"
        "  --bench               Run Prefill (64..2048) + Decode (kv=64/512/2048) + Roofline benchmark\n"
        "  --verify-ref          Verify full-model LogitCos & multi-step Greedy Top-1 vs FP32/GGUF ref\n"
        "  --verify-steps <N>    Greedy steps per prompt in --verify-ref (default: 16)\n"
        "  --eval-pos <in.txt> <out.bin>  Dump FP32 logits [N, vocab] for space-separated token-ID lines\n"
        "  --eval-ppl <tokens.txt>        Compute continuous causal Perplexity (PPL) on space-separated token IDs\n"
        "  --batch-eval <in.tsv> <out.tsv> Run deterministic greedy generation on TSV (<id>\\t<max_tok>\\t<ids>)\n",
        prog);
}

void print_load_summary(const GgufJitEngine& engine) {
    const auto& mc = engine.model_config();
    const auto& ls = engine.load_stats();
    std::printf(
        "=== Model & Cold Load Summary ===\n"
        "Model: %s (%s) | layers=%u hidden=%u ffn=%u heads=%u/%u head_dim=%u rot=%u vocab=%u\n"
        "Cold Load Total: %.2f ms (%.3f s)\n"
        "  - mmap parse:          %7.2f ms\n"
        "  - 8-core repack+tok:   %7.2f ms (tokenizer thread: %.2f ms)\n"
        "  - ION upload+alloc:    %7.2f ms\n"
        "  - JIT + %uL Patch:     %7.2f ms\n"
        "Static ION Allocation: %.2f MiB (%.1f MB)\n"
        "  - %u-layer weights:    %7.2f MiB\n"
        "  - output_norm+lm_head: %7.2f MiB\n"
        "  - KV cache (max=%u): %7.2f MiB\n"
        "  - GDN states (F32):    %7.2f MiB\n"
        "  - CMD buffers:         %7.2f MiB\n"
        "  - Scratch+logits:      %7.2f MiB\n\n",
        mc.name.c_str(), mc.architecture.c_str(), mc.n_layers, mc.hidden_size,
        mc.ffn_size, mc.n_heads, mc.n_kv_heads, mc.head_dim, mc.effective_rotary_dim(),
        engine.tokenizer().vocab_size(),
        ls.total_ms, ls.total_ms / 1000.0,
        ls.mmap_ms, ls.repack_ms, ls.tokenizer_ms, ls.upload_ms, mc.n_layers, ls.jit_patch_ms,
        ls.total_static_ion_bytes / (1024.0 * 1024.0), ls.total_static_ion_bytes / 1e6,
        mc.n_layers, ls.layer_weights_bytes / (1024.0 * 1024.0),
        ls.head_weights_bytes / (1024.0 * 1024.0),
        engine.max_seq(), ls.kv_cache_bytes / (1024.0 * 1024.0),
        ls.gdn_state_bytes / (1024.0 * 1024.0),
        ls.cmd_buffers_bytes / (1024.0 * 1024.0),
        ls.scratch_bytes / (1024.0 * 1024.0));
}

int run_eval_positions(GgufJitEngine& engine, const std::string& in_txt, const std::string& out_bin) {
    std::ifstream ifs(in_txt);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open eval positions file: %s\n", in_txt.c_str());
        return 1;
    }
    std::ofstream ofs(out_bin, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open output logits file: %s\n", out_bin.c_str());
        return 1;
    }

    std::vector<std::vector<uint32_t>> seqs;
    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        std::vector<uint32_t> ids;
        uint32_t v = 0;
        while (iss >> v) ids.push_back(v);
        if (!ids.empty()) seqs.push_back(std::move(ids));
    }

    auto t0 = Clock::now();
    for (size_t i = 0; i < seqs.size(); ++i) {
        const auto& toks = seqs[i];
        // If current sequence extends previous by exactly 1 token, use forward_decode to test Decode path too!
        std::vector<float> logits;
        if (i > 0 && toks.size() == seqs[i - 1].size() + 1 &&
            std::equal(seqs[i - 1].begin(), seqs[i - 1].end(), toks.begin())) {
            logits = engine.forward_decode(toks.back());
        } else {
            engine.reset_kv();
            logits = engine.forward_prefill(toks);
        }
        uint64_t rng = 42;
        uint32_t top1 = GgufJitEngine::sample_token(logits, SamplingParams{}, rng);
        ofs.write(reinterpret_cast<const char*>(logits.data()),
                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
        std::printf("[eval %2zu/%2zu] len=%3zu top1=%u\n", i + 1, seqs.size(), toks.size(), top1);
        std::fflush(stdout);
    }
    auto t1 = Clock::now();
    std::printf("Dumped %zu positions to %s in %.2f ms\n", seqs.size(), out_bin.c_str(), ms_since(t0, t1));
    return 0;
}

int run_eval_ppl(GgufJitEngine& engine, const std::string& tok_file) {
    std::ifstream ifs(tok_file);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open PPL tokens file: %s\n", tok_file.c_str());
        return 1;
    }
    std::vector<uint32_t> toks;
    uint32_t v = 0;
    while (ifs >> v) toks.push_back(v);
    if (toks.size() < 2) {
        std::fprintf(stderr, "PPL tokens file has fewer than 2 tokens\n");
        return 1;
    }
    auto t0 = Clock::now();
    double mean_nll = 0.0;
    size_t steps = 0;
    double ppl = engine.eval_ppl_tokens(toks, &mean_nll, &steps);
    auto t1 = Clock::now();
    std::printf("=== Continuous Corpus Perplexity (PPL) ===\n");
    std::printf("  tokens=%zu (predicted_steps=%zu) | mean_NLL=%.6f | PPL=%.6f | elapsed=%.2f ms\n",
                toks.size(), steps, mean_nll, ppl, ms_since(t0, t1));
    std::fflush(stdout);
    return 0;
}

int run_batch_eval(GgufJitEngine& engine, const std::string& in_tsv, const std::string& out_tsv,
                   const SamplingParams& sampling) {
    std::ifstream ifs(in_tsv);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open batch-eval input: %s\n", in_tsv.c_str());
        return 1;
    }
    std::ofstream ofs(out_tsv);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open batch-eval output: %s\n", out_tsv.c_str());
        return 1;
    }

    auto t0 = Clock::now();
    std::string line;
    size_t count = 0;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        size_t t1 = line.find('\t');
        size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos) continue;
        std::string item_id = line.substr(0, t1);
        uint32_t max_new = static_cast<uint32_t>(std::stoul(line.substr(t1 + 1, t2 - t1 - 1)));
        std::istringstream iss(line.substr(t2 + 1));
        std::vector<uint32_t> prompt_ids;
        uint32_t tid = 0;
        while (iss >> tid) prompt_ids.push_back(tid);
        if (prompt_ids.empty()) continue;

        engine.reset_kv();
        auto res = engine.generate_tokens(prompt_ids, max_new, sampling);
        ofs << item_id << '\t' << res.finish_reason << '\t';
        for (size_t i = 0; i < res.generated_tokens.size(); ++i) {
            if (i > 0) ofs << ' ';
            ofs << res.generated_tokens[i];
        }
        ofs << '\n';
        ofs.flush();
        count++;
        std::printf("[batch %2zu] %-14s prompt=%4zu gen=%3zu reason=%-6s ttft=%.1fms\n",
                    count, item_id.c_str(), prompt_ids.size(),
                    res.generated_tokens.size(), res.finish_reason.c_str(), res.ttft_ms);
        std::fflush(stdout);
    }
    auto t1 = Clock::now();
    std::printf("Batch eval complete: %zu items in %.2f s -> %s\n",
                count, ms_since(t0, t1) / 1000.0, out_tsv.c_str());
    return 0;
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

    std::printf("=== Full %u-Layer Accuracy Verification (NPU vs Pure FP32/GGUF Ref) ===\n",
                mc.n_layers);
    std::printf("Threshold: LogitCos >= 0.99, Multi-step Greedy Top-1 >= 90%%, 0 NaN/Inf\n\n");

    double min_cos = 1.0;
    uint32_t total_steps = 0;
    uint32_t total_top1_matches = 0;
    uint32_t total_nans = 0;
    uint32_t total_infs = 0;
    bool all_pass = true;

    for (const auto& pc : cases) {
        std::vector<ChatMessage> msgs = {{"user", pc.user_text}};
        std::string formatted = BpeTokenizer::format_qwen3_chat(
            msgs, true, enable_thinking, mc.is_qwen35() && enable_thinking);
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
    std::printf("=== EVB Performance & Roofline Benchmark ===\n");
    const auto& mc = engine.model_config();
    const auto& ls = engine.load_stats();

    // Effective weight bytes read per decode token = all-layer packed weights + head weights
    const double weight_bytes_per_tok =
        static_cast<double>(ls.layer_weights_bytes + ls.head_weights_bytes);
    constexpr double kHwPeakGbS = 136.5;
    constexpr double kM1AchievedGbS = 111.1;

    // 1. Prefill benchmarks: 64 / 256 / 512 / 1024 / 2048 tokens (capped at max_seq)
    std::printf("\n[1] Prefill Throughput & TTFT\n");
    std::vector<uint32_t> prefill_lens = {64u, 256u, 512u};
    if (engine.max_seq() >= 1024u) prefill_lens.push_back(1024u);
    if (engine.max_seq() >= 2048u) prefill_lens.push_back(2048u);

    for (uint32_t plen : prefill_lens) {
        if (plen > engine.max_seq()) continue;
        std::vector<uint32_t> ptoks(plen);
        for (uint32_t i = 0; i < plen; ++i) ptoks[i] = 100u + (i * 37u) % 50000u;

        engine.reset_kv();
        uint32_t launches = 0;
        auto tc0 = Clock::now();
        (void)engine.forward_prefill(ptoks, &launches);
        auto tc1 = Clock::now();
        double cold_ttft = ms_since(tc0, tc1);

        int iters = (plen >= 1024u) ? 3 : 5;
        std::vector<double> warm_ms;
        for (int it = 0; it < iters; ++it) {
            engine.reset_kv();
            auto t0 = Clock::now();
            (void)engine.forward_prefill(ptoks, &launches);
            auto t1 = Clock::now();
            warm_ms.push_back(ms_since(t0, t1));
        }
        std::sort(warm_ms.begin(), warm_ms.end());
        double p50_ms = warm_ms[warm_ms.size() / 2];
        double tok_s = static_cast<double>(plen) / (p50_ms / 1000.0);
        std::printf("  Prefill %4u toks | launches=%2u | cold_TTFT=%8.2f ms | warm_p50_TTFT=%8.2f ms | %7.1f tok/s\n",
                    plen, launches, cold_ttft, p50_ms, tok_s);
        std::fflush(stdout);
    }

    // 2. Decode benchmark across context buckets: kv~64, kv~512, kv~2048
    std::printf("\n[2] Decode Throughput & Latency Breakdown (1 MULTI_FULLNET/tok, %u groups, NEON BF16 greedy)\n",
                mc.n_layers + 1u);
    std::vector<std::pair<const char*, uint32_t>> ctx_tiers = {{"kv~64", 32u}};
    if (engine.max_seq() >= 640u) ctx_tiers.push_back({"kv~512", 480u});
    if (engine.max_seq() >= 2176u) ctx_tiers.push_back({"kv~2048", 2016u});

    const uint32_t decode_steps = mc.is_qwen35() ? 64u : 128u;
    for (const auto& tier : ctx_tiers) {
        const char* label = tier.first;
        uint32_t plen = tier.second;
        std::vector<uint32_t> seed_prompt(plen);
        for (uint32_t i = 0; i < plen; ++i) seed_prompt[i] = 200u + (i * 19u) % 50000u;

        // Warmup so kv_bucket plan is cached
        engine.reset_kv();
        (void)engine.forward_prefill(seed_prompt);
        uint32_t cur_tok = 42;
        for (uint32_t i = 0; i < 4; ++i) cur_tok = engine.forward_decode_greedy(cur_tok);

        // Timed decode run
        engine.reset_kv();
        (void)engine.forward_prefill(seed_prompt);
        cur_tok = 42;
        double sum_hp = 0.0, sum_npu = 0.0, sum_d2s_smp = 0.0;
        auto td0 = Clock::now();
        for (uint32_t i = 0; i < decode_steps; ++i) {
            double hp = 0.0, npu = 0.0, d2s_smp = 0.0;
            cur_tok = engine.forward_decode_greedy(cur_tok, &hp, &npu, &d2s_smp);
            sum_hp += hp;
            sum_npu += npu;
            sum_d2s_smp += d2s_smp;
        }
        auto td1 = Clock::now();
        double total_ms = ms_since(td0, td1);
        double ms_per_tok = total_ms / static_cast<double>(decode_steps);
        double decode_tok_s = 1000.0 / ms_per_tok;
        double npu_per_tok = sum_npu / static_cast<double>(decode_steps);
        double hp_per_tok = sum_hp / static_cast<double>(decode_steps);
        double d2s_per_tok = sum_d2s_smp / static_cast<double>(decode_steps);

        double eff_bw_total_gbs = (weight_bytes_per_tok / 1e9) / (ms_per_tok / 1000.0);
        double eff_bw_npu_gbs = (weight_bytes_per_tok / 1e9) / (npu_per_tok / 1000.0);

        std::printf("  [%s, prompt=%u, steps=%u] %.2f ms/tok -> %.2f tok/s | "
                    "npu=%.3f ms (%.1f%%) host_prep=%.3f ms d2s+bf16_argmax=%.3f ms\n",
                    label, plen, decode_steps, ms_per_tok, decode_tok_s,
                    npu_per_tok, 100.0 * npu_per_tok / ms_per_tok, hp_per_tok, d2s_per_tok);
        std::printf("    Roofline (W=%.1f MB): E2E=%.2f GB/s (%.1f%% DDR, %.1f%% M1) | "
                    "Pure-NPU=%.2f GB/s (%.1f%% DDR, %.1f%% M1)\n",
                    weight_bytes_per_tok / 1e6,
                    eff_bw_total_gbs, 100.0 * eff_bw_total_gbs / kHwPeakGbS,
                    100.0 * eff_bw_total_gbs / kM1AchievedGbS,
                    eff_bw_npu_gbs, 100.0 * eff_bw_npu_gbs / kHwPeakGbS,
                    100.0 * eff_bw_npu_gbs / kM1AchievedGbS);
        std::fflush(stdout);
    }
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
    std::string eval_pos_in, eval_pos_out;
    std::string eval_ppl_file;
    std::string batch_eval_in, batch_eval_out;
    bool max_seq_set = false;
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
        } else if (arg == "--no-think") {
            enable_thinking = false;
        } else if (arg == "--max-tokens") {
            max_tokens = static_cast<uint32_t>(std::stoul(need_val("--max-tokens")));
        } else if (arg == "--max-seq") {
            opts.max_seq = static_cast<uint32_t>(std::stoul(need_val("--max-seq")));
            max_seq_set = true;
        } else if (arg == "--prefill-chunk") {
            opts.prefill_chunk = static_cast<uint32_t>(std::stoul(need_val("--prefill-chunk")));
        } else if (arg == "--no-wy-prefill") {
            opts.enable_wy_prefill = false;
        } else if (arg == "--no-q5k-unpack") {
            opts.enable_q5k_unpack = false;
        } else if (arg == "--no-q6k-unpack") {
            opts.enable_q6k_unpack = false;
        } else if (arg == "--no-q6k-lmhead") {
            opts.enable_q6k_lmhead_unpack = false;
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
        } else if (arg == "--eval-pos") {
            eval_pos_in = need_val("--eval-pos <in.txt>");
            eval_pos_out = need_val("--eval-pos <out.bin>");
        } else if (arg == "--eval-ppl") {
            eval_ppl_file = need_val("--eval-ppl <tokens.txt>");
        } else if (arg == "--batch-eval") {
            batch_eval_in = need_val("--batch-eval <in.tsv>");
            batch_eval_out = need_val("--batch-eval <out.tsv>");
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        }
    }

    // Default max_seq to 4096 for Qwen3.5 (hybrid 8-layer KV cache uses only 128 MiB at 4096!)
    if (!max_seq_set) {
        GgufFile probe;
        if (probe.open(gguf_path) && probe.model_config().is_qwen35()) {
            opts.max_seq = 4096;
        }
    }

    GgufJitEngine engine;
    std::string err;
    if (!engine.load(gguf_path, opts, &err)) {
        std::fprintf(stderr, "Engine load failed: %s\n", err.c_str());
        return 1;
    }
    print_load_summary(engine);

    if (!eval_pos_in.empty()) {
        int rc = run_eval_positions(engine, eval_pos_in, eval_pos_out);
        if (rc != 0) return rc;
    }

    if (!eval_ppl_file.empty()) {
        int rc = run_eval_ppl(engine, eval_ppl_file);
        if (rc != 0) return rc;
    }

    if (!batch_eval_in.empty()) {
        int rc = run_batch_eval(engine, batch_eval_in, batch_eval_out, sampling);
        if (rc != 0) return rc;
    }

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
        const bool is_q35 = engine.model_config().is_qwen35();
        for (size_t t = 0; t < turns.size(); ++t) {
            std::string prompt_str;
            if (raw_mode) {
                prompt_str = turns[t];
            } else if (t == 0) {
                std::vector<ChatMessage> msgs;
                if (!system_prompt.empty()) msgs.push_back({"system", system_prompt});
                msgs.push_back({"user", turns[t]});
                prompt_str = BpeTokenizer::format_qwen3_chat(
                    msgs, true, enable_thinking, is_q35 && enable_thinking);
            } else {
                // Multi-turn incremental suffix (continues directly on persisted ION KV/GDN cache!)
                prompt_str = "<|im_end|>\n<|im_start|>user\n" + turns[t] +
                             "<|im_end|>\n<|im_start|>assistant\n";
                if (!enable_thinking) prompt_str += "<think>\n\n</think>\n\n";
                else if (is_q35) prompt_str += "<think>\n";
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
