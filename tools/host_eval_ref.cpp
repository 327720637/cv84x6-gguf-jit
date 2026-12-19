#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace cv84x6;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <positions_tokens.txt> <out_logits.bin> [threads]\n", argv[0]);
        return 1;
    }
    const std::string gguf_path = argv[1];
    const std::string in_txt = argv[2];
    const std::string out_bin = argv[3];
    int threads = (argc >= 5) ? std::stoi(argv[4]) : 16;

    GgufFile gguf;
    std::string err;
    if (!gguf.open(gguf_path, &err)) {
        std::fprintf(stderr, "Failed to open GGUF: %s\n", err.c_str());
        return 1;
    }
    const auto& mc = gguf.model_config();
    std::printf("Loaded %s (%s): layers=%u hidden=%u ffn=%u heads=%u/%u head_dim=%u rot=%u gdn_k=%u gdn_v=%u\n",
                mc.name.c_str(), mc.architecture.c_str(), mc.n_layers, mc.hidden_size,
                mc.ffn_size, mc.n_heads, mc.n_kv_heads, mc.head_dim,
                mc.effective_rotary_dim(), mc.ssm_group_count, mc.ssm_time_step_rank);

    std::ifstream ifs(in_txt);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open %s\n", in_txt.c_str());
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

    std::ofstream ofs(out_bin, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open %s\n", out_bin.c_str());
        return 1;
    }

    CpuRefKvCache kv;
    kv.init(mc.n_layers, mc.n_kv_heads, 512, mc.head_dim);

    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < seqs.size(); ++i) {
        const auto& toks = seqs[i];
        std::vector<float> logits;
        if (i > 0 && toks.size() == seqs[i - 1].size() + 1 &&
            std::equal(seqs[i - 1].begin(), seqs[i - 1].end(), toks.begin())) {
            logits = cpu_ref_model_forward(gguf, {toks.back()},
                                           static_cast<uint32_t>(seqs[i - 1].size()), kv, threads);
        } else {
            kv.clear();
            logits = cpu_ref_model_forward(gguf, toks, 0, kv, threads);
        }
        uint32_t top1 = static_cast<uint32_t>(
            std::max_element(logits.begin(), logits.end()) - logits.begin());
        ofs.write(reinterpret_cast<const char*>(logits.data()),
                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
        std::printf("[ref %2zu/%2zu] len=%3zu top1=%u\n", i + 1, seqs.size(), toks.size(), top1);
        std::fflush(stdout);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("Done: %zu positions -> %s in %.2fs\n", seqs.size(), out_bin.c_str(), sec);
    return 0;
}
