#include "cv84x6/gguf.hpp"
#include "bf16_neon.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <future>
#include <thread>
#include <unistd.h>

namespace cv84x6 {

namespace {

enum class GgufValType : uint32_t {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
};

size_t scalar_byte_size(uint32_t vtype) {
    switch (static_cast<GgufValType>(vtype)) {
        case GgufValType::Uint8:
        case GgufValType::Int8:
        case GgufValType::Bool:    return 1;
        case GgufValType::Uint16:
        case GgufValType::Int16:   return 2;
        case GgufValType::Uint32:
        case GgufValType::Int32:
        case GgufValType::Float32: return 4;
        case GgufValType::Uint64:
        case GgufValType::Int64:
        case GgufValType::Float64: return 8;
        default:                   return 0;
    }
}

class BufReader {
public:
    BufReader(const uint8_t* data, size_t size) : data_(data), size_(size), pos_(0) {}

    size_t pos() const { return pos_; }
    size_t remaining() const { return size_ - pos_; }

    bool check(size_t n) const { return n <= size_ - pos_; }

    template <typename T>
    bool read_pod(T& out) {
        if (!check(sizeof(T))) return false;
        std::memcpy(&out, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    bool read_bytes(void* dst, size_t n) {
        if (!check(n)) return false;
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }

    bool skip(size_t n) {
        if (!check(n)) return false;
        pos_ += n;
        return true;
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read_pod(len)) return false;
        if (!check(static_cast<size_t>(len))) return false;
        out.assign(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return true;
    }

    bool skip_value(uint32_t vtype) {
        if (vtype == static_cast<uint32_t>(GgufValType::String)) {
            uint64_t len = 0;
            if (!read_pod(len)) return false;
            return skip(static_cast<size_t>(len));
        }
        if (vtype == static_cast<uint32_t>(GgufValType::Array)) {
            uint32_t etype = 0;
            uint64_t cnt = 0;
            if (!read_pod(etype) || !read_pod(cnt)) return false;
            size_t esz = scalar_byte_size(etype);
            if (esz > 0) {
                if (cnt > (size_ - pos_) / esz) return false;
                return skip(static_cast<size_t>(cnt) * esz);
            }
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_value(etype)) return false;
            }
            return true;
        }
        size_t sz = scalar_byte_size(vtype);
        if (sz == 0) return false;
        return skip(sz);
    }

    bool read_u32_like(uint32_t vtype, uint32_t& out) {
        switch (static_cast<GgufValType>(vtype)) {
            case GgufValType::Uint8:  { uint8_t v;  if (!read_pod(v)) return false; out = v; return true; }
            case GgufValType::Int8:   { int8_t v;   if (!read_pod(v)) return false; out = static_cast<uint32_t>(v); return true; }
            case GgufValType::Uint16: { uint16_t v; if (!read_pod(v)) return false; out = v; return true; }
            case GgufValType::Int16:  { int16_t v;  if (!read_pod(v)) return false; out = static_cast<uint32_t>(v); return true; }
            case GgufValType::Uint32: { uint32_t v; if (!read_pod(v)) return false; out = v; return true; }
            case GgufValType::Int32:  { int32_t v;  if (!read_pod(v)) return false; out = static_cast<uint32_t>(v); return true; }
            case GgufValType::Uint64: { uint64_t v; if (!read_pod(v)) return false; out = static_cast<uint32_t>(v); return true; }
            case GgufValType::Int64:  { int64_t v;  if (!read_pod(v)) return false; out = static_cast<uint32_t>(v); return true; }
            default: return false;
        }
    }

    bool read_f32_like(uint32_t vtype, float& out) {
        if (vtype == static_cast<uint32_t>(GgufValType::Float32)) {
            return read_pod(out);
        }
        if (vtype == static_cast<uint32_t>(GgufValType::Float64)) {
            double d = 0.0;
            if (!read_pod(d)) return false;
            out = static_cast<float>(d);
            return true;
        }
        return false;
    }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_;
};

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline void unpack_q4k_scales_mins(const uint8_t* sc_raw, uint8_t sc[8], uint8_t m[8]) {
    for (int j = 0; j < 4; ++j) {
        sc[j] = sc_raw[j] & 63u;
        m[j] = sc_raw[j + 4] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = static_cast<uint8_t>((sc_raw[j + 4] & 0x0Fu) | ((sc_raw[j - 4] >> 6) << 4));
        m[j] = static_cast<uint8_t>((sc_raw[j + 4] >> 4) | ((sc_raw[j] >> 6) << 4));
    }
}

inline uint16_t read_u16_le(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

} // namespace

const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:    return "F32";
        case GgmlType::F16:    return "F16";
        case GgmlType::Q4_0:   return "Q4_0";
        case GgmlType::Q4_1:   return "Q4_1";
        case GgmlType::Q5_0:   return "Q5_0";
        case GgmlType::Q5_1:   return "Q5_1";
        case GgmlType::Q8_0:   return "Q8_0";
        case GgmlType::Q2_K:   return "Q2_K";
        case GgmlType::Q3_K:   return "Q3_K";
        case GgmlType::Q4_K:   return "Q4_K";
        case GgmlType::Q5_K:   return "Q5_K";
        case GgmlType::Q6_K:   return "Q6_K";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::IQ3_S:  return "IQ3_S";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::BF16:   return "BF16";
        case GgmlType::MXFP4:  return "MXFP4";
        case GgmlType::NVFP4:  return "NVFP4";
        default:               return "UNKNOWN";
    }
}

void ggml_type_block_info(GgmlType t, size_t& block_elems, size_t& block_bytes) {
    switch (t) {
        case GgmlType::F32:    block_elems = 1;   block_bytes = 4;   return;
        case GgmlType::F16:    block_elems = 1;   block_bytes = 2;   return;
        case GgmlType::BF16:   block_elems = 1;   block_bytes = 2;   return;
        case GgmlType::Q4_0:   block_elems = 32;  block_bytes = 18;  return;
        case GgmlType::Q4_1:   block_elems = 32;  block_bytes = 20;  return;
        case GgmlType::Q5_0:   block_elems = 32;  block_bytes = 22;  return;
        case GgmlType::Q5_1:   block_elems = 32;  block_bytes = 24;  return;
        case GgmlType::Q8_0:   block_elems = 32;  block_bytes = 34;  return;
        case GgmlType::Q2_K:   block_elems = 256; block_bytes = 84;  return;
        case GgmlType::Q3_K:   block_elems = 256; block_bytes = 110; return;
        case GgmlType::Q4_K:   block_elems = 256; block_bytes = 144; return;
        case GgmlType::Q5_K:   block_elems = 256; block_bytes = 176; return;
        case GgmlType::Q6_K:   block_elems = 256; block_bytes = 210; return;
        case GgmlType::IQ4_NL: block_elems = 32;  block_bytes = 18;  return;
        case GgmlType::IQ3_S:  block_elems = 256; block_bytes = 110; return;
        case GgmlType::IQ4_XS: block_elems = 256; block_bytes = 136; return;
        case GgmlType::MXFP4:  block_elems = 32;  block_bytes = 17;  return;
        case GgmlType::NVFP4:  block_elems = 64;  block_bytes = 36;  return;
        default:
            throw std::invalid_argument("Unsupported GGML tensor type");
    }
}

GgufFile::~GgufFile() {
    close();
}

GgufFile::GgufFile(GgufFile&& other) noexcept
    : fd_(other.fd_),
      is_mmap_(other.is_mmap_),
      owned_buf_(std::move(other.owned_buf_)),
      data_(other.data_),
      size_(other.size_),
      version_(other.version_),
      kv_count_(other.kv_count_),
      alignment_(other.alignment_),
      data_start_(other.data_start_),
      tokens_array_offset_(other.tokens_array_offset_),
      merges_array_offset_(other.merges_array_offset_),
      token_types_array_offset_(other.token_types_array_offset_),
      model_cfg_(std::move(other.model_cfg_)),
      vision_cfg_(std::move(other.vision_cfg_)),
      tok_meta_(std::move(other.tok_meta_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)) {
    other.fd_ = -1;
    other.is_mmap_ = false;
    other.data_ = nullptr;
    other.size_ = 0;
}

GgufFile& GgufFile::operator=(GgufFile&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        is_mmap_ = other.is_mmap_;
        owned_buf_ = std::move(other.owned_buf_);
        data_ = other.data_;
        size_ = other.size_;
        version_ = other.version_;
        kv_count_ = other.kv_count_;
        alignment_ = other.alignment_;
        data_start_ = other.data_start_;
        tokens_array_offset_ = other.tokens_array_offset_;
        merges_array_offset_ = other.merges_array_offset_;
        token_types_array_offset_ = other.token_types_array_offset_;
        model_cfg_ = std::move(other.model_cfg_);
        vision_cfg_ = std::move(other.vision_cfg_);
        tok_meta_ = std::move(other.tok_meta_);
        tensors_ = std::move(other.tensors_);
        tensor_index_ = std::move(other.tensor_index_);
        other.fd_ = -1;
        other.is_mmap_ = false;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void GgufFile::close() {
    if (is_mmap_ && data_ != nullptr) {
        ::munmap(const_cast<uint8_t*>(data_), size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    is_mmap_ = false;
    owned_buf_.clear();
    data_ = nullptr;
    size_ = 0;
    tensors_.clear();
    tensor_index_.clear();
    version_ = 0;
    kv_count_ = 0;
    alignment_ = 32;
    data_start_ = 0;
    tokens_array_offset_ = 0;
    merges_array_offset_ = 0;
    token_types_array_offset_ = 0;
    model_cfg_ = ModelConfig{};
    vision_cfg_ = VisionConfig{};
    tok_meta_ = TokenizerMeta{};
}

bool GgufFile::open(const std::string& path, std::string* err_msg) {
    close();
    GgufFile file;
    file.fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file.fd_ < 0) {
        if (err_msg) *err_msg = "Failed to open GGUF file: " + path;
        return false;
    }
    struct stat st{};
    if (::fstat(file.fd_, &st) != 0 || st.st_size < 24) {
        if (err_msg) *err_msg = "Invalid or too-small GGUF file: " + path;
        return false;
    }
    size_t fsz = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, file.fd_, 0);
    if (mapped == MAP_FAILED) {
        if (err_msg) *err_msg = "mmap failed for GGUF file: " + path;
        return false;
    }
    file.is_mmap_ = true;
    file.data_ = static_cast<const uint8_t*>(mapped);
    file.size_ = fsz;

    if (!file.parse_buffer(err_msg)) return false;
    *this = std::move(file);
    return true;
}

bool GgufFile::open_memory(std::vector<uint8_t> buffer, std::string* err_msg) {
    close();
    if (buffer.size() < 24) {
        if (err_msg) *err_msg = "Buffer too small for GGUF header";
        return false;
    }
    GgufFile file;
    file.owned_buf_ = std::move(buffer);
    file.data_ = file.owned_buf_.data();
    file.size_ = file.owned_buf_.size();
    if (!file.parse_buffer(err_msg)) return false;
    *this = std::move(file);
    return true;
}

bool GgufFile::parse_buffer(std::string* err_msg) {
    BufReader r(data_, size_);
    char magic[4] = {};
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        if (err_msg) *err_msg = "Invalid GGUF magic";
        return false;
    }
    uint64_t n_tensors = 0;
    if (!r.read_pod(version_) || !r.read_pod(n_tensors) || !r.read_pod(kv_count_)) {
        if (err_msg) *err_msg = "Truncated GGUF header";
        return false;
    }
    if (version_ < 2 || version_ > 3) {
        if (err_msg) *err_msg = "Unsupported GGUF version: " + std::to_string(version_);
        return false;
    }

    alignment_ = 32;
    for (uint64_t i = 0; i < kv_count_; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_string(key) || !r.read_pod(vtype)) {
            if (err_msg) *err_msg = "Truncated GGUF KV entry";
            return false;
        }
        bool handled = false;
        if (key == "general.alignment") {
            uint32_t al = 32;
            if (r.read_u32_like(vtype, al) && al > 0) {
                alignment_ = al;
                handled = true;
            }
        } else if (key == "general.architecture" && vtype == static_cast<uint32_t>(GgufValType::String)) {
            handled = r.read_string(model_cfg_.architecture);
        } else if (key == "general.name" && vtype == static_cast<uint32_t>(GgufValType::String)) {
            handled = r.read_string(model_cfg_.name);
        } else if (key == "clip.has_vision_encoder" && vtype == static_cast<uint32_t>(GgufValType::Bool)) {
            uint8_t b = 0;
            if (r.read_pod(b)) { vision_cfg_.has_vision_encoder = (b != 0); handled = true; }
        } else if (key == "clip.projector_type" && vtype == static_cast<uint32_t>(GgufValType::String)) {
            handled = r.read_string(vision_cfg_.projector_type);
        } else if (key == "clip.use_gelu" && vtype == static_cast<uint32_t>(GgufValType::Bool)) {
            uint8_t b = 0;
            if (r.read_pod(b)) { vision_cfg_.use_gelu = (b != 0); handled = true; }
        } else if (key == "clip.vision.block_count") {
            handled = r.read_u32_like(vtype, vision_cfg_.n_layers);
        } else if (key == "clip.vision.embedding_length") {
            handled = r.read_u32_like(vtype, vision_cfg_.hidden_size);
        } else if (key == "clip.vision.feed_forward_length") {
            handled = r.read_u32_like(vtype, vision_cfg_.ffn_size);
        } else if (key == "clip.vision.attention.head_count") {
            handled = r.read_u32_like(vtype, vision_cfg_.n_heads);
        } else if (key == "clip.vision.patch_size") {
            handled = r.read_u32_like(vtype, vision_cfg_.patch_size);
        } else if (key == "clip.vision.spatial_merge_size") {
            handled = r.read_u32_like(vtype, vision_cfg_.spatial_merge_size);
        } else if (key == "clip.vision.projection_dim") {
            handled = r.read_u32_like(vtype, vision_cfg_.projection_dim);
        } else if (key == "clip.vision.image_size") {
            handled = r.read_u32_like(vtype, vision_cfg_.image_size);
        } else if (key == "clip.vision.attention.layer_norm_epsilon") {
            handled = r.read_f32_like(vtype, vision_cfg_.ln_eps);
        } else if ((key == "clip.vision.image_mean" || key == "clip.vision.image_std") &&
                   vtype == static_cast<uint32_t>(GgufValType::Array)) {
            uint32_t etype = 0;
            uint64_t cnt = 0;
            if (!r.read_pod(etype) || !r.read_pod(cnt)) {
                if (err_msg) *err_msg = "Truncated vision mean/std array";
                return false;
            }
            float* dst = (key == "clip.vision.image_mean") ? vision_cfg_.image_mean : vision_cfg_.image_std;
            for (uint64_t k = 0; k < cnt; ++k) {
                float fv = 0.5f;
                if (!r.read_f32_like(etype, fv)) {
                    if (!r.skip_value(etype)) return false;
                } else if (k < 3) {
                    dst[k] = fv;
                }
            }
            handled = true;
        } else if (ends_with(key, ".rope.dimension_sections") &&
                   vtype == static_cast<uint32_t>(GgufValType::Array)) {
            uint32_t etype = 0;
            uint64_t cnt = 0;
            if (!r.read_pod(etype) || !r.read_pod(cnt)) {
                if (err_msg) *err_msg = "Truncated rope.dimension_sections array";
                return false;
            }
            for (uint64_t k = 0; k < cnt; ++k) {
                uint32_t sv = 0;
                if (!r.read_u32_like(etype, sv)) {
                    if (!r.skip_value(etype)) return false;
                } else if (k < 3) {
                    model_cfg_.mrope_section[k] = sv;
                }
            }
            model_cfg_.mrope_interleaved = true;
            handled = true;
        } else if (ends_with(key, ".block_count")) {
            handled = r.read_u32_like(vtype, model_cfg_.n_layers);
        } else if (ends_with(key, ".embedding_length")) {
            handled = r.read_u32_like(vtype, model_cfg_.hidden_size);
        } else if (ends_with(key, ".feed_forward_length")) {
            handled = r.read_u32_like(vtype, model_cfg_.ffn_size);
        } else if (ends_with(key, ".attention.head_count")) {
            handled = r.read_u32_like(vtype, model_cfg_.n_heads);
        } else if (ends_with(key, ".attention.head_count_kv")) {
            handled = r.read_u32_like(vtype, model_cfg_.n_kv_heads);
        } else if (ends_with(key, ".attention.key_length")) {
            handled = r.read_u32_like(vtype, model_cfg_.head_dim);
        } else if (ends_with(key, ".rope.dimension_count")) {
            handled = r.read_u32_like(vtype, model_cfg_.rotary_dim);
        } else if (ends_with(key, ".full_attention_interval")) {
            handled = r.read_u32_like(vtype, model_cfg_.full_attention_interval);
        } else if (ends_with(key, ".ssm.conv_kernel")) {
            handled = r.read_u32_like(vtype, model_cfg_.ssm_conv_kernel);
        } else if (ends_with(key, ".ssm.state_size")) {
            handled = r.read_u32_like(vtype, model_cfg_.ssm_state_size);
        } else if (ends_with(key, ".ssm.group_count")) {
            handled = r.read_u32_like(vtype, model_cfg_.ssm_group_count);
        } else if (ends_with(key, ".ssm.time_step_rank")) {
            handled = r.read_u32_like(vtype, model_cfg_.ssm_time_step_rank);
        } else if (ends_with(key, ".ssm.inner_size")) {
            handled = r.read_u32_like(vtype, model_cfg_.ssm_inner_size);
        } else if (ends_with(key, ".context_length")) {
            handled = r.read_u32_like(vtype, model_cfg_.context_length);
        } else if (ends_with(key, ".rope.freq_base")) {
            handled = r.read_f32_like(vtype, model_cfg_.rope_theta);
        } else if (ends_with(key, ".attention.layer_norm_rms_epsilon")) {
            handled = r.read_f32_like(vtype, model_cfg_.rms_eps);
        } else if (key == "tokenizer.ggml.model" && vtype == static_cast<uint32_t>(GgufValType::String)) {
            handled = r.read_string(tok_meta_.model);
        } else if (key == "tokenizer.ggml.pre" && vtype == static_cast<uint32_t>(GgufValType::String)) {
            handled = r.read_string(tok_meta_.pre);
        } else if (key == "tokenizer.chat_template" && vtype == static_cast<uint32_t>(GgufValType::String)) {
            handled = r.read_string(tok_meta_.chat_template);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            handled = r.read_u32_like(vtype, tok_meta_.eos_token_id);
        } else if (key == "tokenizer.ggml.bos_token_id") {
            handled = r.read_u32_like(vtype, tok_meta_.bos_token_id);
        } else if (key == "tokenizer.ggml.padding_token_id") {
            handled = r.read_u32_like(vtype, tok_meta_.pad_token_id);
        } else if (key == "tokenizer.ggml.add_bos_token" && vtype == static_cast<uint32_t>(GgufValType::Bool)) {
            uint8_t b = 0;
            if (r.read_pod(b)) {
                tok_meta_.add_bos_token = (b != 0);
                handled = true;
            }
        } else if (key == "tokenizer.ggml.tokens" && vtype == static_cast<uint32_t>(GgufValType::Array)) {
            tokens_array_offset_ = r.pos();
            uint32_t etype = 0;
            uint64_t cnt = 0;
            if (!r.read_pod(etype) || !r.read_pod(cnt)) {
                if (err_msg) *err_msg = "Truncated tokenizer.ggml.tokens header";
                return false;
            }
            tok_meta_.has_tokens = true;
            tok_meta_.tokens_count = cnt;
            tok_meta_.vocab_size = static_cast<uint32_t>(cnt);
            for (uint64_t k = 0; k < cnt; ++k) {
                if (!r.skip_value(etype)) {
                    if (err_msg) *err_msg = "Truncated tokenizer.ggml.tokens element";
                    return false;
                }
            }
            handled = true;
        } else if (key == "tokenizer.ggml.merges" && vtype == static_cast<uint32_t>(GgufValType::Array)) {
            merges_array_offset_ = r.pos();
            uint32_t etype = 0;
            uint64_t cnt = 0;
            if (!r.read_pod(etype) || !r.read_pod(cnt)) {
                if (err_msg) *err_msg = "Truncated tokenizer.ggml.merges header";
                return false;
            }
            tok_meta_.has_merges = true;
            tok_meta_.merges_count = cnt;
            for (uint64_t k = 0; k < cnt; ++k) {
                if (!r.skip_value(etype)) {
                    if (err_msg) *err_msg = "Truncated tokenizer.ggml.merges element";
                    return false;
                }
            }
            handled = true;
        } else if (key == "tokenizer.ggml.token_type" && vtype == static_cast<uint32_t>(GgufValType::Array)) {
            token_types_array_offset_ = r.pos();
            uint32_t etype = 0;
            uint64_t cnt = 0;
            if (!r.read_pod(etype) || !r.read_pod(cnt)) {
                if (err_msg) *err_msg = "Truncated tokenizer.ggml.token_type header";
                return false;
            }
            size_t esz = scalar_byte_size(etype);
            if (esz == 0 || cnt > r.remaining() / esz || !r.skip(static_cast<size_t>(cnt) * esz)) {
                if (err_msg) *err_msg = "Truncated tokenizer.ggml.token_type elements";
                return false;
            }
            handled = true;
        }

        if (!handled) {
            if (!r.skip_value(vtype)) {
                if (err_msg) *err_msg = "Failed skipping GGUF KV key: " + key;
                return false;
            }
        }
    }

    if (model_cfg_.head_dim == 0 && model_cfg_.n_heads > 0 && model_cfg_.hidden_size > 0) {
        model_cfg_.head_dim = model_cfg_.hidden_size / model_cfg_.n_heads;
    }
    if (vision_cfg_.head_dim == 0 && vision_cfg_.n_heads > 0 && vision_cfg_.hidden_size > 0) {
        vision_cfg_.head_dim = vision_cfg_.hidden_size / vision_cfg_.n_heads;
    }

    // Even an empty tensor name with zero dimensions needs length, rank,
    // type and offset. Reject impossible counts before reserving memory.
    if (n_tensors > r.remaining() / 24u) {
        if (err_msg) *err_msg = "Truncated GGUF tensor table";
        return false;
    }
    tensors_.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo info;
        if (!r.read_string(info.name) || !r.read_pod(info.ndim)) {
            if (err_msg) *err_msg = "Truncated GGUF tensor info";
            return false;
        }
        if (info.ndim > 8) {
            if (err_msg) *err_msg = "Invalid tensor ndim for: " + info.name;
            return false;
        }
        info.gguf_dims.resize(info.ndim);
        for (uint32_t d = 0; d < info.ndim; ++d) {
            if (!r.read_pod(info.gguf_dims[d])) {
                if (err_msg) *err_msg = "Truncated tensor dims for: " + info.name;
                return false;
            }
        }
        info.shape.assign(info.gguf_dims.rbegin(), info.gguf_dims.rend());
        uint32_t qtype_u32 = 0;
        if (!r.read_pod(qtype_u32) || !r.read_pod(info.data_offset)) {
            if (err_msg) *err_msg = "Truncated tensor type/offset for: " + info.name;
            return false;
        }
        info.type = static_cast<GgmlType>(qtype_u32);

        uint64_t numel = 1;
        for (uint64_t d : info.shape) {
            if (d && numel > std::numeric_limits<uint64_t>::max() / d) {
                if (err_msg) *err_msg = "Tensor element count overflow: " + info.name;
                return false;
            }
            numel *= d;
        }
        size_t bs = 0, ts = 0;
        try {
            ggml_type_block_info(info.type, bs, ts);
        } catch (const std::exception& e) {
            if (err_msg) *err_msg = std::string(e.what()) + " in tensor " + info.name;
            return false;
        }
        if (numel % bs != 0) {
            if (err_msg) *err_msg = "Tensor numel not divisible by block size: " + info.name;
            return false;
        }
        if (numel / bs > size_ / ts) {
            if (err_msg) *err_msg = "Tensor size exceeds file: " + info.name;
            return false;
        }
        info.nbytes = (numel / bs) * ts;
        tensor_index_[info.name] = tensors_.size();
        tensors_.push_back(std::move(info));
    }

    data_start_ = align_up_sz(r.pos(), alignment_);
    for (auto& info : tensors_) {
        if (data_start_ > size_ || info.data_offset > size_ - data_start_ ||
            info.nbytes > size_ - data_start_ - info.data_offset) {
            if (err_msg) *err_msg = "Tensor data out of file bounds: " + info.name;
            return false;
        }
        info.data = data_ + data_start_ + info.data_offset;
    }
    if (const auto* pe = find_tensor("v.position_embd.weight"); pe && !pe->shape.empty()) {
        vision_cfg_.num_position_embeddings = static_cast<uint32_t>(pe->shape[0]);
    }
    // Pure-topology fallback for hybrid GDN/SSM GGUFs with omitted ssm.inner_size KV.
    for (const auto& info : tensors_) {
        if (ends_with(info.name, ".ssm_conv1d.weight") ||
            ends_with(info.name, ".ssm_a") ||
            ends_with(info.name, ".ssm_out.weight")) {
            model_cfg_.has_gdn_tensors = true;
            if (model_cfg_.ssm_inner_size == 0 &&
                ends_with(info.name, ".ssm_out.weight") &&
                info.shape.size() == 2 && info.shape[1] > 0 &&
                info.shape[1] <= std::numeric_limits<uint32_t>::max()) {
                model_cfg_.ssm_inner_size = static_cast<uint32_t>(info.shape[1]);
            }
        }
    }
    if (model_cfg_.has_gdn_hybrid() && !model_cfg_.has_mrope() &&
        model_cfg_.effective_rotary_dim() == 64u) {
        model_cfg_.mrope_section[0] = 11;
        model_cfg_.mrope_section[1] = 11;
        model_cfg_.mrope_section[2] = 10;
        model_cfg_.mrope_interleaved = true;
    }
    return true;
}

const GgufTensorInfo* GgufFile::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

bool GgufFile::read_tokenizer_tokens(std::vector<std::string>& out_tokens,
                                     std::string* err_msg) const {
    if (!is_open() || !tok_meta_.has_tokens || tokens_array_offset_ == 0) {
        if (err_msg) *err_msg = "No tokenizer.ggml.tokens present";
        return false;
    }
    BufReader r(data_ + tokens_array_offset_, size_ - tokens_array_offset_);
    uint32_t etype = 0;
    uint64_t cnt = 0;
    if (!r.read_pod(etype) || !r.read_pod(cnt) ||
        etype != static_cast<uint32_t>(GgufValType::String)) {
        if (err_msg) *err_msg = "Invalid tokenizer.ggml.tokens array";
        return false;
    }
    out_tokens.clear();
    out_tokens.resize(static_cast<size_t>(cnt));
    for (uint64_t i = 0; i < cnt; ++i) {
        if (!r.read_string(out_tokens[static_cast<size_t>(i)])) {
            if (err_msg) *err_msg = "Truncated token string";
            return false;
        }
    }
    return true;
}

bool GgufFile::read_tokenizer_merges(std::vector<std::string>& out_merges,
                                     std::string* err_msg) const {
    if (!is_open() || !tok_meta_.has_merges || merges_array_offset_ == 0) {
        if (err_msg) *err_msg = "No tokenizer.ggml.merges present";
        return false;
    }
    BufReader r(data_ + merges_array_offset_, size_ - merges_array_offset_);
    uint32_t etype = 0;
    uint64_t cnt = 0;
    if (!r.read_pod(etype) || !r.read_pod(cnt) ||
        etype != static_cast<uint32_t>(GgufValType::String)) {
        if (err_msg) *err_msg = "Invalid tokenizer.ggml.merges array";
        return false;
    }
    out_merges.clear();
    out_merges.resize(static_cast<size_t>(cnt));
    for (uint64_t i = 0; i < cnt; ++i) {
        if (!r.read_string(out_merges[static_cast<size_t>(i)])) {
            if (err_msg) *err_msg = "Truncated merge string";
            return false;
        }
    }
    return true;
}

bool GgufFile::read_tokenizer_token_types(std::vector<int32_t>& out_types,
                                          std::string* err_msg) const {
    if (!is_open() || token_types_array_offset_ == 0) {
        if (err_msg) *err_msg = "No tokenizer.ggml.token_type present";
        return false;
    }
    BufReader r(data_ + token_types_array_offset_, size_ - token_types_array_offset_);
    uint32_t etype = 0;
    uint64_t cnt = 0;
    if (!r.read_pod(etype) || !r.read_pod(cnt) ||
        (etype != static_cast<uint32_t>(GgufValType::Int32) &&
         etype != static_cast<uint32_t>(GgufValType::Uint32))) {
        if (err_msg) *err_msg = "Invalid tokenizer.ggml.token_type array";
        return false;
    }
    out_types.resize(static_cast<size_t>(cnt));
    if (!r.read_bytes(out_types.data(), static_cast<size_t>(cnt) * sizeof(int32_t))) {
        if (err_msg) *err_msg = "Truncated token_type array";
        return false;
    }
    return true;
}

// ============================================================================
// Pure FP32 Dequantization Reference
// ============================================================================

std::vector<float> dequantize_tensor_to_f32(const GgufTensorInfo& info) {
    size_t numel = 1;
    for (uint64_t d : info.shape) numel *= static_cast<size_t>(d);
    return dequantize_raw_to_f32(info.data, numel, info.type);
}

std::vector<float> dequantize_raw_to_f32(const uint8_t* raw, size_t numel, GgmlType type) {
    std::vector<float> out(numel, 0.0f);
    switch (type) {
        case GgmlType::F32: {
            std::memcpy(out.data(), raw, numel * sizeof(float));
            return out;
        }
        case GgmlType::F16: {
            for (size_t i = 0; i < numel; ++i) {
                out[i] = f16_to_f32(read_u16_le(raw + i * 2));
            }
            return out;
        }
        case GgmlType::BF16: {
            for (size_t i = 0; i < numel; ++i) {
                out[i] = bf16_to_f32(read_u16_le(raw + i * 2));
            }
            return out;
        }
        case GgmlType::Q8_0: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 34;
                float d = f16_to_f32(read_u16_le(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (size_t i = 0; i < 32; ++i) {
                    out[b * 32 + i] = d * static_cast<float>(qs[i]);
                }
            }
            return out;
        }
        case GgmlType::Q4_0: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 18;
                float d = f16_to_f32(read_u16_le(blk));
                const uint8_t* qs = blk + 2;
                for (size_t i = 0; i < 16; ++i) {
                    int lo = static_cast<int>(qs[i] & 0x0Fu) - 8;
                    int hi = static_cast<int>((qs[i] >> 4) & 0x0Fu) - 8;
                    out[b * 32 + i] = d * static_cast<float>(lo);
                    out[b * 32 + 16 + i] = d * static_cast<float>(hi);
                }
            }
            return out;
        }
        case GgmlType::MXFP4: {
            static constexpr int8_t kMxfp4[16] = {
                0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
            };
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 17;
                const float d = e8m0_to_fp32_half(blk[0]);
                const uint8_t* qs = blk + 1;
                for (size_t i = 0; i < 16; ++i) {
                    out[b * 32 + i] = d * static_cast<float>(kMxfp4[qs[i] & 0x0Fu]);
                    out[b * 32 + 16 + i] = d * static_cast<float>(kMxfp4[(qs[i] >> 4) & 0x0Fu]);
                }
            }
            return out;
        }
        case GgmlType::NVFP4: {
            static constexpr int8_t kMxfp4[16] = {
                0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
            };
            const size_t nb = numel / 64;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 36;
                for (size_t s = 0; s < 4; ++s) {
                    const float d = ue4m3_to_fp32_half(blk[s]);
                    const uint8_t* qs = blk + 4 + s * 8;
                    float* dst = out.data() + b * 64 + s * 16;
                    for (size_t j = 0; j < 8; ++j) {
                        dst[j] = d * static_cast<float>(kMxfp4[qs[j] & 0x0Fu]);
                        dst[j + 8] = d * static_cast<float>(kMxfp4[(qs[j] >> 4) & 0x0Fu]);
                    }
                }
            }
            return out;
        }
        case GgmlType::Q4_1: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 20;
                float d = f16_to_f32(read_u16_le(blk));
                float m = f16_to_f32(read_u16_le(blk + 2));
                const uint8_t* qs = blk + 4;
                for (size_t i = 0; i < 16; ++i) {
                    int lo = static_cast<int>(qs[i] & 0x0Fu);
                    int hi = static_cast<int>((qs[i] >> 4) & 0x0Fu);
                    out[b * 32 + i] = d * static_cast<float>(lo) + m;
                    out[b * 32 + 16 + i] = d * static_cast<float>(hi) + m;
                }
            }
            return out;
        }
        case GgmlType::Q5_0: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 22;
                const float d = f16_to_f32(read_u16_le(blk));
                const uint32_t qh = read_u32_le(blk + 2);
                const uint8_t* qs = blk + 6;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t xh0 = static_cast<uint8_t>(((qh >> i) & 1u) << 4);
                    const uint8_t xh1 = static_cast<uint8_t>(((qh >> (i + 16u)) & 1u) << 4);
                    const int lo = static_cast<int>((qs[i] & 0x0Fu) | xh0) - 16;
                    const int hi = static_cast<int>(((qs[i] >> 4) & 0x0Fu) | xh1) - 16;
                    out[b * 32 + i] = d * static_cast<float>(lo);
                    out[b * 32 + 16 + i] = d * static_cast<float>(hi);
                }
            }
            return out;
        }
        case GgmlType::Q5_1: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 24;
                const float d = f16_to_f32(read_u16_le(blk));
                const float m = f16_to_f32(read_u16_le(blk + 2));
                const uint32_t qh = read_u32_le(blk + 4);
                const uint8_t* qs = blk + 8;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t xh0 = static_cast<uint8_t>(((qh >> i) & 1u) << 4);
                    const uint8_t xh1 = static_cast<uint8_t>(((qh >> (i + 16u)) & 1u) << 4);
                    const int lo = static_cast<int>((qs[i] & 0x0Fu) | xh0);
                    const int hi = static_cast<int>(((qs[i] >> 4) & 0x0Fu) | xh1);
                    out[b * 32 + i] = d * static_cast<float>(lo) + m;
                    out[b * 32 + 16 + i] = d * static_cast<float>(hi) + m;
                }
            }
            return out;
        }
        case GgmlType::Q4_K: {
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 144;
                float d = f16_to_f32(read_u16_le(blk));
                float dmin = f16_to_f32(read_u16_le(blk + 2));
                uint8_t sc[8], m[8];
                unpack_q4k_scales_mins(blk + 4, sc, m);
                const uint8_t* qs = blk + 16;
                for (int j = 0; j < 4; ++j) {
                    float d1 = d * static_cast<float>(sc[2 * j]);
                    float m1 = dmin * static_cast<float>(m[2 * j]);
                    float d2 = d * static_cast<float>(sc[2 * j + 1]);
                    float m2 = dmin * static_cast<float>(m[2 * j + 1]);
                    const uint8_t* q = qs + j * 32;
                    for (int l = 0; l < 32; ++l) {
                        out[b * 256 + j * 64 + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
                        out[b * 256 + j * 64 + 32 + l] = d2 * static_cast<float>((q[l] >> 4) & 0x0Fu) - m2;
                    }
                }
            }
            return out;
        }
        case GgmlType::Q5_K: {
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 176;
                float d = f16_to_f32(read_u16_le(blk));
                float dmin = f16_to_f32(read_u16_le(blk + 2));
                uint8_t sc[8], m[8];
                unpack_q4k_scales_mins(blk + 4, sc, m);
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                uint8_t u1 = 1u;
                uint8_t u2 = 2u;
                for (int j = 0; j < 4; ++j) {
                    float d1 = d * static_cast<float>(sc[2 * j]);
                    float m1 = dmin * static_cast<float>(m[2 * j]);
                    float d2 = d * static_cast<float>(sc[2 * j + 1]);
                    float m2 = dmin * static_cast<float>(m[2 * j + 1]);
                    const uint8_t* q = qs + j * 32;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t q_lo = static_cast<uint8_t>((q[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
                        uint8_t q_hi = static_cast<uint8_t>(((q[l] >> 4) & 0x0Fu) + ((qh[l] & u2) ? 16u : 0u));
                        out[b * 256 + j * 64 + l] = d1 * static_cast<float>(q_lo) - m1;
                        out[b * 256 + j * 64 + 32 + l] = d2 * static_cast<float>(q_hi) - m2;
                    }
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return out;
        }
        case GgmlType::Q6_K: {
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                float d = f16_to_f32(read_u16_le(blk + 208));
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql_c = ql + n * 64;
                    const uint8_t* qh_c = qh + n * 32;
                    const int8_t* sc_c = sc + n * 8;
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = static_cast<int>((ql_c[l] & 0x0Fu) | (((qh_c[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = static_cast<int>((ql_c[l + 32] & 0x0Fu) | (((qh_c[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = static_cast<int>((ql_c[l] >> 4) | (((qh_c[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = static_cast<int>((ql_c[l + 32] >> 4) | (((qh_c[l] >> 6) & 3u) << 4)) - 32;
                        out[b * 256 + n * 128 + l + 0]  = d * static_cast<float>(sc_c[is + 0]) * static_cast<float>(q1);
                        out[b * 256 + n * 128 + l + 32] = d * static_cast<float>(sc_c[is + 2]) * static_cast<float>(q2);
                        out[b * 256 + n * 128 + l + 64] = d * static_cast<float>(sc_c[is + 4]) * static_cast<float>(q3);
                        out[b * 256 + n * 128 + l + 96] = d * static_cast<float>(sc_c[is + 6]) * static_cast<float>(q4);
                    }
                }
            }
            return out;
        }
        case GgmlType::Q3_K: {
            constexpr uint32_t kmask1 = 0x03030303u;
            constexpr uint32_t kmask2 = 0x0f0f0f0fu;
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 110;
                const uint8_t* hm = blk;
                const uint8_t* q = blk + 32;
                uint32_t aux[4] = {0, 0, 0, 0};
                std::memcpy(aux, blk + 96, 12);
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const auto* scales = reinterpret_cast<const int8_t*>(aux);
                const float d_all = f16_to_f32(read_u16_le(blk + 108));
                uint8_t m = 1u;
                int is = 0;
                float* y = out.data() + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        const float dl0 = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                            *y++ = dl0 * static_cast<float>(qv);
                        }
                        const float dl1 = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            int qv = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                            *y++ = dl1 * static_cast<float>(qv);
                        }
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                    q += 32;
                }
            }
            return out;
        }
        case GgmlType::IQ4_NL: {
            static constexpr int8_t kIq4Nl[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
            };
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 18;
                const float d = f16_to_f32(read_u16_le(blk));
                const uint8_t* qs = blk + 2;
                for (size_t i = 0; i < 16; ++i) {
                    out[b * 32 + i] = d * static_cast<float>(kIq4Nl[qs[i] & 0x0Fu]);
                    out[b * 32 + 16 + i] = d * static_cast<float>(kIq4Nl[(qs[i] >> 4) & 0x0Fu]);
                }
            }
            return out;
        }
        case GgmlType::IQ4_XS: {
            static constexpr int8_t kIq4Nl[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
            };
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 136;
                const float d = f16_to_f32(read_u16_le(blk));
                const uint16_t scales_h = read_u16_le(blk + 2);
                const uint8_t* scales_l = blk + 4;
                const uint8_t* qs = blk + 8;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                                   (((scales_h >> (2 * ib)) & 3u) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* q = qs + ib * 16;
                    for (int j = 0; j < 16; ++j) {
                        out[b * 256 + ib * 32 + j] = dl * static_cast<float>(kIq4Nl[q[j] & 0x0Fu]);
                        out[b * 256 + ib * 32 + 16 + j] = dl * static_cast<float>(kIq4Nl[(q[j] >> 4) & 0x0Fu]);
                    }
                }
            }
            return out;
        }
        case GgmlType::IQ3_S: {
            static constexpr uint32_t kIq3sGrid[512] = {
                0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
                0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
                0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
                0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
                0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
                0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
                0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
                0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
                0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
                0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
                0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
                0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
                0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
                0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
                0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
                0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
                0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
                0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
                0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
                0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
                0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
                0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
                0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
                0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
                0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
                0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
                0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
                0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
                0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
                0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
                0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
                0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
                0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
                0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
                0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
                0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
                0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
                0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
                0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
                0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
                0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
                0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
                0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
                0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
                0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
                0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
                0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
                0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
                0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
                0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
                0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
                0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
                0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
                0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
                0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
                0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
                0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
                0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
                0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
                0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
                0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
                0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
                0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
                0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
            };
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 110;
                const float d = f16_to_f32(read_u16_le(blk));
                const uint8_t* qs = blk + 2;
                const uint8_t* qh = blk + 66;
                const uint8_t* signs = blk + 74;
                const uint8_t* scales = blk + 106;
                float* y = out.data() + b * 256;
                for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                    const float db1 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] & 0x0Fu));
                    const float db2 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] >> 4));
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = kIq3sGrid[qs[2 * l + 0] | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u)];
                        const uint32_t g2 = kIq3sGrid[qs[2 * l + 1] | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u)];
                        for (int j = 0; j < 4; ++j) {
                            const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                            y[j + 0] = db1 * v1 * ((signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f);
                            y[j + 4] = db1 * v2 * ((signs[l] & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                    signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = kIq3sGrid[qs[2 * l + 0] | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u)];
                        const uint32_t g2 = kIq3sGrid[qs[2 * l + 1] | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u)];
                        for (int j = 0; j < 4; ++j) {
                            const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                            y[j + 0] = db2 * v1 * ((signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f);
                            y[j + 4] = db2 * v2 * ((signs[l] & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qh += 2;
                    qs += 8;
                    signs += 4;
                }
            }
            return out;
        }
        default:
            throw std::invalid_argument("Unsupported GGML type for FP32 dequantization");
    }
}

void dequantize_raw_to_bf16(const uint8_t* raw, size_t numel, GgmlType type,
                            uint16_t* dst, float scale) {
    const bool has_scale = (scale != 1.0f);
    switch (type) {
        case GgmlType::F32: {
            const auto* src = reinterpret_cast<const float*>(raw);
            if (!has_scale) {
                for (size_t i = 0; i < numel; ++i) dst[i] = f32_to_bf16(src[i]);
            } else {
                for (size_t i = 0; i < numel; ++i) dst[i] = f32_to_bf16(src[i] * scale);
            }
            return;
        }
        case GgmlType::BF16: {
            if (!has_scale) {
                std::memcpy(dst, raw, numel * sizeof(uint16_t));
            } else {
                for (size_t i = 0; i < numel; ++i) {
                    dst[i] = f32_to_bf16(bf16_to_f32(read_u16_le(raw + i * 2)) * scale);
                }
            }
            return;
        }
        case GgmlType::F16: {
            for (size_t i = 0; i < numel; ++i) {
                float v = f16_to_f32(read_u16_le(raw + i * 2));
                dst[i] = f32_to_bf16(has_scale ? (v * scale) : v);
            }
            return;
        }
        case GgmlType::Q8_0: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 34;
                const float d = f16_to_f32(read_u16_le(blk)) * scale;
                const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                uint16_t* out = dst + b * 32;
#if defined(__aarch64__)
                detail::scaled_s8_to_bf16(out, vld1q_s8(qs), d);
                detail::scaled_s8_to_bf16(out + 16, vld1q_s8(qs + 16), d);
#else
                for (size_t i = 0; i < 32; ++i) {
                    out[i] = f32_to_bf16(d * static_cast<float>(qs[i]));
                }
#endif
            }
            return;
        }
        case GgmlType::Q4_0: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 18;
                const float d = f16_to_f32(read_u16_le(blk)) * scale;
                const uint8_t* qs = blk + 2;
                uint16_t* out = dst + b * 32;
#if defined(__aarch64__)
                const auto packed = vld1q_u8(qs);
                const auto lo = vandq_u8(packed, vdupq_n_u8(15));
                const auto hi = vshrq_n_u8(packed, 4);
                detail::scaled_s8_to_bf16(out, vsubq_s8(vreinterpretq_s8_u8(lo), vdupq_n_s8(8)), d);
                detail::scaled_s8_to_bf16(out + 16, vsubq_s8(vreinterpretq_s8_u8(hi), vdupq_n_s8(8)), d);
#else
                for (size_t i = 0; i < 16; ++i) {
                    int lo = static_cast<int>(qs[i] & 0x0Fu) - 8;
                    int hi = static_cast<int>((qs[i] >> 4) & 0x0Fu) - 8;
                    out[i] = f32_to_bf16(d * static_cast<float>(lo));
                    out[16 + i] = f32_to_bf16(d * static_cast<float>(hi));
                }
#endif
            }
            return;
        }
        case GgmlType::MXFP4: {
            static constexpr int8_t kMxfp4[16] = {
                0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
            };
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 17;
                const float d = e8m0_to_fp32_half(blk[0]) * scale;
                const uint8_t* qs = blk + 1;
                uint16_t* out = dst + b * 32;
                for (size_t i = 0; i < 16; ++i) {
                    out[i] = f32_to_bf16(d * static_cast<float>(kMxfp4[qs[i] & 0x0Fu]));
                    out[16 + i] = f32_to_bf16(d * static_cast<float>(kMxfp4[(qs[i] >> 4) & 0x0Fu]));
                }
            }
            return;
        }
        case GgmlType::NVFP4: {
            static constexpr int8_t kMxfp4[16] = {
                0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
            };
            const size_t nb = numel / 64;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 36;
                for (size_t s = 0; s < 4; ++s) {
                    const float d = ue4m3_to_fp32_half(blk[s]) * scale;
                    const uint8_t* qs = blk + 4 + s * 8;
                    uint16_t* out = dst + b * 64 + s * 16;
                    for (size_t j = 0; j < 8; ++j) {
                        out[j] = f32_to_bf16(d * static_cast<float>(kMxfp4[qs[j] & 0x0Fu]));
                        out[j + 8] = f32_to_bf16(d * static_cast<float>(kMxfp4[(qs[j] >> 4) & 0x0Fu]));
                    }
                }
            }
            return;
        }
        case GgmlType::Q4_1: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 20;
                const float d = f16_to_f32(read_u16_le(blk)) * scale;
                const float m = f16_to_f32(read_u16_le(blk + 2)) * scale;
                const uint8_t* qs = blk + 4;
                uint16_t* out = dst + b * 32;
                for (size_t i = 0; i < 16; ++i) {
                    out[i] = f32_to_bf16(d * static_cast<float>(qs[i] & 0x0Fu) + m);
                    out[16 + i] = f32_to_bf16(d * static_cast<float>((qs[i] >> 4) & 0x0Fu) + m);
                }
            }
            return;
        }
        case GgmlType::Q5_0: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 22;
                const float d = f16_to_f32(read_u16_le(blk)) * scale;
                const uint32_t qh = read_u32_le(blk + 2);
                const uint8_t* qs = blk + 6;
                uint16_t* out = dst + b * 32;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t xh0 = static_cast<uint8_t>(((qh >> i) & 1u) << 4);
                    const uint8_t xh1 = static_cast<uint8_t>(((qh >> (i + 16u)) & 1u) << 4);
                    const int lo = static_cast<int>((qs[i] & 0x0Fu) | xh0) - 16;
                    const int hi = static_cast<int>(((qs[i] >> 4) & 0x0Fu) | xh1) - 16;
                    out[i] = f32_to_bf16(d * static_cast<float>(lo));
                    out[16 + i] = f32_to_bf16(d * static_cast<float>(hi));
                }
            }
            return;
        }
        case GgmlType::Q5_1: {
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 24;
                const float d = f16_to_f32(read_u16_le(blk)) * scale;
                const float m = f16_to_f32(read_u16_le(blk + 2)) * scale;
                const uint32_t qh = read_u32_le(blk + 4);
                const uint8_t* qs = blk + 8;
                uint16_t* out = dst + b * 32;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t xh0 = static_cast<uint8_t>(((qh >> i) & 1u) << 4);
                    const uint8_t xh1 = static_cast<uint8_t>(((qh >> (i + 16u)) & 1u) << 4);
                    const int lo = static_cast<int>((qs[i] & 0x0Fu) | xh0);
                    const int hi = static_cast<int>(((qs[i] >> 4) & 0x0Fu) | xh1);
                    out[i] = f32_to_bf16(d * static_cast<float>(lo) + m);
                    out[16 + i] = f32_to_bf16(d * static_cast<float>(hi) + m);
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 144;
                const float d = f16_to_f32(read_u16_le(blk)) * scale;
                const float dmin = f16_to_f32(read_u16_le(blk + 2)) * scale;
                uint8_t sc[8], m[8];
                unpack_q4k_scales_mins(blk + 4, sc, m);
                const uint8_t* qs = blk + 16;
                uint16_t* out = dst + b * 256;
                for (int j = 0; j < 4; ++j) {
                    const float d1 = d * static_cast<float>(sc[2 * j]);
                    const float m1 = dmin * static_cast<float>(m[2 * j]);
                    const float d2 = d * static_cast<float>(sc[2 * j + 1]);
                    const float m2 = dmin * static_cast<float>(m[2 * j + 1]);
                    const uint8_t* q = qs + j * 32;
                    uint16_t* o1 = out + j * 64;
                    uint16_t* o2 = o1 + 32;
                    for (int l = 0; l < 32; ++l) {
                        o1[l] = f32_to_bf16(d1 * static_cast<float>(q[l] & 0x0Fu) - m1);
                        o2[l] = f32_to_bf16(d2 * static_cast<float>((q[l] >> 4) & 0x0Fu) - m2);
                    }
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 176;
                const float d = f16_to_f32(read_u16_le(blk)) * scale;
                const float dmin = f16_to_f32(read_u16_le(blk + 2)) * scale;
                uint8_t sc[8], m[8];
                unpack_q4k_scales_mins(blk + 4, sc, m);
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                uint8_t u1 = 1u, u2 = 2u;
                uint16_t* out = dst + b * 256;
                for (int j = 0; j < 4; ++j) {
                    const float d1 = d * static_cast<float>(sc[2 * j]);
                    const float m1 = dmin * static_cast<float>(m[2 * j]);
                    const float d2 = d * static_cast<float>(sc[2 * j + 1]);
                    const float m2 = dmin * static_cast<float>(m[2 * j + 1]);
                    const uint8_t* q = qs + j * 32;
                    uint16_t* o1 = out + j * 64;
                    uint16_t* o2 = o1 + 32;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t q_lo = static_cast<uint8_t>((q[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
                        uint8_t q_hi = static_cast<uint8_t>(((q[l] >> 4) & 0x0Fu) + ((qh[l] & u2) ? 16u : 0u));
                        o1[l] = f32_to_bf16(d1 * static_cast<float>(q_lo) - m1);
                        o2[l] = f32_to_bf16(d2 * static_cast<float>(q_hi) - m2);
                    }
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = f16_to_f32(read_u16_le(blk + 208)) * scale;
                uint16_t* out = dst + b * 256;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql_c = ql + n * 64;
                    const uint8_t* qh_c = qh + n * 32;
                    const int8_t* sc_c = sc + n * 8;
                    uint16_t* o = out + n * 128;
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        const float s0 = d * static_cast<float>(sc_c[is + 0]);
                        const float s2 = d * static_cast<float>(sc_c[is + 2]);
                        const float s4 = d * static_cast<float>(sc_c[is + 4]);
                        const float s6 = d * static_cast<float>(sc_c[is + 6]);
                        int q1 = static_cast<int>((ql_c[l] & 0x0Fu) | (((qh_c[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = static_cast<int>((ql_c[l + 32] & 0x0Fu) | (((qh_c[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = static_cast<int>((ql_c[l] >> 4) | (((qh_c[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = static_cast<int>((ql_c[l + 32] >> 4) | (((qh_c[l] >> 6) & 3u) << 4)) - 32;
                        o[l + 0]  = f32_to_bf16(s0 * static_cast<float>(q1));
                        o[l + 32] = f32_to_bf16(s2 * static_cast<float>(q2));
                        o[l + 64] = f32_to_bf16(s4 * static_cast<float>(q3));
                        o[l + 96] = f32_to_bf16(s6 * static_cast<float>(q4));
                    }
                }
            }
            return;
        }
        case GgmlType::Q3_K:
        case GgmlType::IQ3_S: {
            auto f = dequantize_raw_to_f32(raw, numel, type);
            if (!has_scale) {
                for (size_t i = 0; i < numel; ++i) dst[i] = f32_to_bf16(f[i]);
            } else {
                for (size_t i = 0; i < numel; ++i) dst[i] = f32_to_bf16(f[i] * scale);
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            static constexpr int8_t kIq4Nl[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10,
                1, 13, 25, 38, 53, 69, 89, 113
            };
            const size_t nb = numel / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 18;
                const float d = f16_to_f32(read_u16_le(blk)) * scale;
                const uint8_t* qs = blk + 2;
                uint16_t* o = dst + b * 32;
#if defined(__aarch64__)
                const auto packed = vld1q_u8(qs);
                const auto lut = vld1q_s8(kIq4Nl);
                const auto lo = vqtbl1q_s8(lut, vandq_u8(packed, vdupq_n_u8(15)));
                const auto hi = vqtbl1q_s8(lut, vshrq_n_u8(packed, 4));
                detail::scaled_s8_to_bf16(o, lo, d);
                detail::scaled_s8_to_bf16(o + 16, hi, d);
#else
                for (int j = 0; j < 16; ++j) {
                    o[j]      = f32_to_bf16(d * static_cast<float>(kIq4Nl[qs[j] & 0x0Fu]));
                    o[j + 16] = f32_to_bf16(d * static_cast<float>(kIq4Nl[qs[j] >> 4]));
                }
#endif
            }
            return;
        }
        case GgmlType::IQ4_XS: {
            static constexpr int8_t kIq4Nl[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10,
                1, 13, 25, 38, 53, 69, 89, 113
            };
            const size_t nb = numel / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 136;
                const float d = f16_to_f32(read_u16_le(blk)) * scale;
                const uint16_t scales_h = read_u16_le(blk + 2);
                const uint8_t* scales_l = blk + 4;
                const uint8_t* qs = blk + 8;
                uint16_t* out = dst + b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((scales_h >> (2 * ib)) & 0x03) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* q = qs + ib * 16;
                    uint16_t* o = out + ib * 32;
                    for (int j = 0; j < 16; ++j) {
                        o[j]      = f32_to_bf16(dl * static_cast<float>(kIq4Nl[q[j] & 0x0Fu]));
                        o[j + 16] = f32_to_bf16(dl * static_cast<float>(kIq4Nl[q[j] >> 4]));
                    }
                }
            }
            return;
        }
        default:
            throw std::invalid_argument("Unsupported GGML type for BF16 dequantization");
    }
}

// ============================================================================
// Zero-Requantization Repackers to CV84X6 dq2 (W4-g32 & W8-g32)
// ============================================================================

Dq2PackedWeight repack_q4k_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 256) != 0) {
        throw std::invalid_argument("Q4_K K must be a positive multiple of 256");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 4;
    out.weight_signed = false;
    out.weights.resize(static_cast<size_t>(N) * (K / 2), 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32), 0);

    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256;
    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 144;
        float d = f16_to_f32(read_u16_le(blk));
        float dmin = f16_to_f32(read_u16_le(blk + 2));
        uint8_t sc[8], m[8];
        unpack_q4k_scales_mins(blk + 4, sc, m);
        const uint8_t* qs = blk + 16;

        uint8_t* dst_w = out.weights.data() + b * 128;   // 256 elems -> 128 bytes
        uint32_t* dst_q = out.scale_zp.data() + b * 8;   // 8 groups of 32

        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = qs + j * 32;
            uint8_t sub_q[2][32];
            for (int l = 0; l < 32; ++l) {
                sub_q[0][l] = q[l] & 0x0Fu;
                sub_q[1][l] = (q[l] >> 4) & 0x0Fu;
            }
            for (int half = 0; half < 2; ++half) {
                int g = 2 * j + half;
                float eff_sc = d * static_cast<float>(sc[g]);
                float eff_min = dmin * static_cast<float>(m[g]);
                uint8_t* gw = dst_w + g * 16; // 32 uint4 -> 16 bytes

                if (eff_sc != 0.0f) {
                    // Zero secondary quantization: keep original 4-bit nibbles untouched!
                    uint16_t sc_bf16 = f32_to_bf16(eff_sc);
                    uint16_t zp_bf16 = f32_to_bf16(eff_min / eff_sc);
                    dst_q[g] = pack_dq2_scale_zp(sc_bf16, zp_bf16);
                    for (int p = 0; p < 16; ++p) {
                        gw[p] = static_cast<uint8_t>(sub_q[half][2 * p] |
                                                     (sub_q[half][2 * p + 1] << 4));
                    }
                } else if (eff_min != 0.0f) {
                    // Exact sc==0 && m!=0 protection: every element is constant (-eff_min).
                    // Set q=0, zp=1.0, scale=eff_min => (0 - 1.0) * eff_min = -eff_min exactly!
                    uint16_t sc_bf16 = f32_to_bf16(eff_min);
                    uint16_t zp_bf16 = f32_to_bf16(1.0f);
                    dst_q[g] = pack_dq2_scale_zp(sc_bf16, zp_bf16);
                    std::memset(gw, 0, 16);
                } else {
                    // Exact zero sub-block
                    dst_q[g] = 0;
                    std::memset(gw, 0, 16);
                }
            }
        }
    }
    return out;
}

Dq2PackedWeight repack_q5k_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 256) != 0) {
        throw std::invalid_argument("Q5_K K must be a positive multiple of 256");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 5;
    out.weight_signed = false;
    const size_t plane0_bytes = static_cast<size_t>(N) * (K / 2u);
    const size_t plane1_bytes = static_cast<size_t>(N) * (K / 8u);
    out.weights.resize(plane0_bytes + plane1_bytes, 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32u), 0);

    uint8_t* p0_base = out.weights.data();
    uint8_t* p1_base = out.weights.data() + plane0_bytes;
    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256u;

    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 176u;
        float d = f16_to_f32(read_u16_le(blk));
        float dmin = f16_to_f32(read_u16_le(blk + 2));
        uint8_t sc[8], m[8];
        unpack_q4k_scales_mins(blk + 4, sc, m);
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;

        uint8_t* dst_lo = p0_base + b * 128u;
        uint8_t* dst_hi = p1_base + b * 32u;
        uint32_t* dst_q = out.scale_zp.data() + b * 8u;

        // Native GGUF Q5_K qs[128] and qh[32] are ALREADY in 32-byte EU-aligned layout!
        std::memcpy(dst_lo, qs, 128u);
        std::memcpy(dst_hi, qh, 32u);

        uint8_t clear_hi_mask = 0u;
        for (int g = 0; g < 8; ++g) {
            float eff_sc = d * static_cast<float>(sc[g]);
            float eff_min = dmin * static_cast<float>(m[g]);
            if (eff_sc != 0.0f) {
                dst_q[g] = pack_dq2_scale_zp(f32_to_bf16(eff_sc), f32_to_bf16(eff_min / eff_sc));
            } else {
                // Exact sc==0 guard: zero the 32 nibbles in W_lo4 and clear bit g in W_hi1!
                int j = g >> 1;
                uint8_t* q_chunk = dst_lo + j * 32;
                uint8_t keep_mask = (g & 1) ? 0x0Fu : 0xF0u;
                for (int l = 0; l < 32; ++l) {
                    q_chunk[l] &= keep_mask;
                }
                clear_hi_mask |= static_cast<uint8_t>(1u << g);
                if (eff_min != 0.0f) {
                    dst_q[g] = pack_dq2_scale_zp(f32_to_bf16(eff_min), f32_to_bf16(1.0f));
                } else {
                    dst_q[g] = 0u;
                }
            }
        }
        if (clear_hi_mask != 0u) {
            uint8_t keep_hi = static_cast<uint8_t>(~clear_hi_mask);
            for (int l = 0; l < 32; ++l) {
                dst_hi[l] &= keep_hi;
            }
        }
    }
    return out;
}

Dq2PackedWeight repack_q5k_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 256) != 0) {
        throw std::invalid_argument("Q5_K K must be a positive multiple of 256");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 8;
    out.weight_signed = false;
    out.weights.resize(static_cast<size_t>(N) * K, 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32), 0);

    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256;
    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 176;
        float d = f16_to_f32(read_u16_le(blk));
        float dmin = f16_to_f32(read_u16_le(blk + 2));
        uint8_t sc[8], m[8];
        unpack_q4k_scales_mins(blk + 4, sc, m);
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;

        uint8_t* dst_w = out.weights.data() + b * 256;
        uint32_t* dst_q = out.scale_zp.data() + b * 8;

        uint8_t u1 = 1u;
        uint8_t u2 = 2u;
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = qs + j * 32;
            uint8_t sub_q[2][32];
            for (int l = 0; l < 32; ++l) {
                sub_q[0][l] = static_cast<uint8_t>((q[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
                sub_q[1][l] = static_cast<uint8_t>(((q[l] >> 4) & 0x0Fu) + ((qh[l] & u2) ? 16u : 0u));
            }
            for (int half = 0; half < 2; ++half) {
                int g = 2 * j + half;
                float eff_sc = d * static_cast<float>(sc[g]);
                float eff_min = dmin * static_cast<float>(m[g]);
                uint8_t* gw = dst_w + g * 32;

                if (eff_sc != 0.0f) {
                    // Zero secondary quantization: exact 5-bit [0..31] stored natively in uint8!
                    uint16_t sc_bf16 = f32_to_bf16(eff_sc);
                    uint16_t zp_bf16 = f32_to_bf16(eff_min / eff_sc);
                    dst_q[g] = pack_dq2_scale_zp(sc_bf16, zp_bf16);
                    std::memcpy(gw, sub_q[half], 32);
                } else if (eff_min != 0.0f) {
                    uint16_t sc_bf16 = f32_to_bf16(eff_min);
                    uint16_t zp_bf16 = f32_to_bf16(1.0f);
                    dst_q[g] = pack_dq2_scale_zp(sc_bf16, zp_bf16);
                    std::memset(gw, 0, 32);
                } else {
                    dst_q[g] = 0;
                    std::memset(gw, 0, 32);
                }
            }
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
    return out;
}

Dq2PackedWeight repack_q6k_to_dq2_w6_g16(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 256) != 0) {
        throw std::invalid_argument("Q6_K K must be a positive multiple of 256");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32; // Each u32 in scale_zp packs 2 consecutive g=16 BF16 scales
    out.weight_bits = 6;
    out.weight_signed = false;
    const size_t plane0_bytes = static_cast<size_t>(N) * (K / 2u);
    const size_t plane1_bytes = static_cast<size_t>(N) * (K / 4u);
    out.weights.resize(plane0_bytes + plane1_bytes, 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32u), 0);

    uint8_t* p0_base = out.weights.data();
    uint8_t* p1_base = out.weights.data() + plane0_bytes;
    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256u;

    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 210u;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        float d = f16_to_f32(read_u16_le(blk + 208));

        // Zero secondary quantization: copy raw ql[128] and qh[64] directly!
        std::memcpy(p0_base + b * 128u, ql, 128u);
        std::memcpy(p1_base + b * 64u, qh, 64u);

        // Pack 16 native g=16 BF16 scales into 8 uint32_t words (lo16 = even g16, hi16 = odd g16)
        uint32_t* dst_q = out.scale_zp.data() + b * 8u;
        for (int g = 0; g < 8; ++g) {
            uint16_t s0 = f32_to_bf16(d * static_cast<float>(sc[2 * g]));
            uint16_t s1 = f32_to_bf16(d * static_cast<float>(sc[2 * g + 1]));
            dst_q[g] = (static_cast<uint32_t>(s1) << 16) | static_cast<uint32_t>(s0);
        }
    }
    return out;
}

Dq2PackedWeight repack_q6k_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 256) != 0) {
        throw std::invalid_argument("Q6_K K must be a positive multiple of 256");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 8;
    out.weight_signed = false; // unsigned uint8 [0..255] with BF16 (scale, zp)
    out.weights.resize(static_cast<size_t>(N) * K, 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32), 0);

    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256;
    float vals[256];
    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        float d = f16_to_f32(read_u16_le(blk + 208));

        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql_c = ql + n * 64;
            const uint8_t* qh_c = qh + n * 32;
            const int8_t* sc_c = sc + n * 8;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = static_cast<int>((ql_c[l] & 0x0Fu) | (((qh_c[l] >> 0) & 3u) << 4)) - 32;
                int q2 = static_cast<int>((ql_c[l + 32] & 0x0Fu) | (((qh_c[l] >> 2) & 3u) << 4)) - 32;
                int q3 = static_cast<int>((ql_c[l] >> 4) | (((qh_c[l] >> 4) & 3u) << 4)) - 32;
                int q4 = static_cast<int>((ql_c[l + 32] >> 4) | (((qh_c[l] >> 6) & 3u) << 4)) - 32;
                vals[n * 128 + l + 0]  = d * static_cast<float>(sc_c[is + 0]) * static_cast<float>(q1);
                vals[n * 128 + l + 32] = d * static_cast<float>(sc_c[is + 2]) * static_cast<float>(q2);
                vals[n * 128 + l + 64] = d * static_cast<float>(sc_c[is + 4]) * static_cast<float>(q3);
                vals[n * 128 + l + 96] = d * static_cast<float>(sc_c[is + 6]) * static_cast<float>(q4);
            }
        }

        uint8_t* dst_w = out.weights.data() + b * 256;
        uint32_t* dst_q = out.scale_zp.data() + b * 8;

        // Pack each 32-element group (pair of 16-elem Q6_K sub-blocks) into full 8-bit uint8 [0..255]
        // Asymmetric BF16 (scale, zp) preserves 6-bit precision with > 2 bits of headroom!
        for (int g = 0; g < 8; ++g) {
            const float* gv = vals + g * 32;
            uint8_t* gw = dst_w + g * 32;
            float vmin = gv[0], vmax = gv[0];
            for (int i = 1; i < 32; ++i) {
                if (gv[i] < vmin) vmin = gv[i];
                if (gv[i] > vmax) vmax = gv[i];
            }
            float range = vmax - vmin;
            if (range > 0.0f) {
                float scale_f = range / 255.0f;
                uint16_t sc_bf16 = f32_to_bf16(scale_f);
                float sc_hw = bf16_to_f32(sc_bf16);
                if (sc_hw == 0.0f) {
                    dst_q[g] = 0;
                    std::memset(gw, 0, 32);
                } else {
                    float inv_sc = 1.0f / sc_hw;
                    float zp_f = -vmin * inv_sc;
                    uint16_t zp_bf16 = f32_to_bf16(zp_f);
                    float zp_hw = bf16_to_f32(zp_bf16);
                    dst_q[g] = pack_dq2_scale_zp(sc_bf16, zp_bf16);
                    for (int i = 0; i < 32; ++i) {
                        float xf = gv[i] * inv_sc + zp_hw;
                        int qi = static_cast<int>(xf + 0.5f);
                        if (qi < 0) qi = 0;
                        else if (qi > 255) qi = 255;
                        gw[i] = static_cast<uint8_t>(qi);
                    }
                }
            } else if (vmin != 0.0f) {
                // Constant non-zero group: (0 - (-1.0)) * vmin = vmin
                uint16_t sc_bf16 = f32_to_bf16(vmin);
                uint16_t zp_bf16 = f32_to_bf16(-1.0f);
                dst_q[g] = pack_dq2_scale_zp(sc_bf16, zp_bf16);
                std::memset(gw, 0, 32);
            } else {
                dst_q[g] = 0;
                std::memset(gw, 0, 32);
            }
        }
    }
    return out;
}

bool has_exact_g128_scales(GgmlType type, const uint8_t* raw, size_t bytes, uint32_t K) {
    if (!raw || !K || K % 128u || !bytes ||
        (type != GgmlType::Q4_0 && type != GgmlType::Q8_0)) return false;
    const size_t stride = type == GgmlType::Q4_0 ? 18u : 34u;
    if (bytes % ((K / 32u) * stride)) return false;
    for (size_t off = 0; off < bytes; off += 4 * stride) {
        const uint8_t* p = raw + off;
        const auto d = read_u16_le(p);
        if (read_u16_le(p + stride) != d || read_u16_le(p + 2 * stride) != d ||
            read_u16_le(p + 3 * stride) != d) return false;
    }
    return true;
}

void compact_g128_scales(uint16_t* scales, size_t groups) {
    if (!scales || groups % 4u) throw std::invalid_argument("invalid g128 scale plane");
    for (size_t i = 0; i < groups / 4; ++i) scales[i] = scales[4 * i];
}

Dq2PackedWeight repack_mxfp4_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 32) != 0) {
        throw std::invalid_argument("MXFP4 K must be a positive multiple of 32");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 4;
    out.weight_signed = false;
    out.sym_zp_bf16 = kSymZpMxfp4;
    const size_t nb = (static_cast<size_t>(N) * K) / 32;
    out.weights.resize(nb * 16);
    out.scale_bf16.resize(nb);
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 17;
        out.scale_bf16[b] = f32_to_bf16(e8m0_to_fp32_half(blk[0]));
        std::memcpy(out.weights.data() + b * 16, blk + 1, 16);
    }
    return out;
}

Dq2PackedWeight repack_nvfp4_to_dq2_w4_g16(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 64) != 0) {
        throw std::invalid_argument("NVFP4 K must be a positive multiple of 64");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 16;
    out.weight_bits = 4;
    out.weight_signed = false;
    out.sym_zp_bf16 = kSymZpMxfp4;
    const size_t nb = (static_cast<size_t>(N) * K) / 64;
    out.weights.resize(nb * 32);
    out.scale_bf16.resize(nb * 4);
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 36;
        for (size_t s = 0; s < 4; ++s) {
            out.scale_bf16[b * 4 + s] = f32_to_bf16(ue4m3_to_fp32_half(blk[s]));
        }
        std::memcpy(out.weights.data() + b * 32, blk + 4, 32);
    }
    return out;
}

Dq2PackedWeight repack_q4_0_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K,
                                          bool compact_sym_scale) {
    if (K == 0 || (K % 32) != 0) {
        throw std::invalid_argument("Q4_0 K must be a positive multiple of 32");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 4;
    out.weight_signed = false;
    out.weights.resize(static_cast<size_t>(N) * (K / 2), 0);
    const size_t nb = (static_cast<size_t>(N) * K) / 32;
    if (compact_sym_scale) {
        out.sym_zp_bf16 = kSymZpQ4_0;
        out.scale_bf16.resize(nb, 0);
    } else {
        out.scale_zp.resize(nb, 0);
    }

    const uint16_t zp8 = kSymZpQ4_0;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 18;
        float d = f16_to_f32(read_u16_le(blk));
        const uint16_t d_bf16 = f32_to_bf16(d);
        if (compact_sym_scale) {
            out.scale_bf16[b] = d_bf16;
        } else {
            out.scale_zp[b] = pack_dq2_scale_zp(d_bf16, zp8);
        }
        const uint8_t* qs = blk + 2;
        uint8_t q[32];
        for (int i = 0; i < 16; ++i) {
            q[i] = qs[i] & 0x0Fu;
            q[16 + i] = (qs[i] >> 4) & 0x0Fu;
        }
        uint8_t* dst_w = out.weights.data() + b * 16;
        for (int p = 0; p < 16; ++p) {
            dst_w[p] = static_cast<uint8_t>(q[2 * p] | (q[2 * p + 1] << 4));
        }
    }
    return out;
}

Dq2PackedWeight repack_q4_1_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 32) != 0) {
        throw std::invalid_argument("Q4_1 K must be a positive multiple of 32");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 4;
    out.weight_signed = false;
    out.weights.resize(static_cast<size_t>(N) * (K / 2), 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32), 0);

    const size_t nb = (static_cast<size_t>(N) * K) / 32;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 20;
        float d = f16_to_f32(read_u16_le(blk));
        float m = f16_to_f32(read_u16_le(blk + 2));
        const uint8_t* qs = blk + 4;
        uint8_t* dst_w = out.weights.data() + b * 16;
        if (d != 0.0f) {
            out.scale_zp[b] = pack_dq2_scale_zp(f32_to_bf16(d), f32_to_bf16(-m / d));
            uint8_t q[32];
            for (int i = 0; i < 16; ++i) {
                q[i] = qs[i] & 0x0Fu;
                q[16 + i] = (qs[i] >> 4) & 0x0Fu;
            }
            for (int p = 0; p < 16; ++p) {
                dst_w[p] = static_cast<uint8_t>(q[2 * p] | (q[2 * p + 1] << 4));
            }
        } else if (m != 0.0f) {
            out.scale_zp[b] = pack_dq2_scale_zp(f32_to_bf16(m), f32_to_bf16(-1.0f));
            std::memset(dst_w, 0, 16);
        } else {
            out.scale_zp[b] = 0;
            std::memset(dst_w, 0, 16);
        }
    }
    return out;
}

namespace {

inline void pack_q5_block32_hi(uint32_t qh, uint8_t dst_wh[4]) {
    for (uint32_t j = 0; j < 4u; ++j) {
        uint8_t byte = 0u;
        for (uint32_t k = 0; k < 8u; ++k) {
            byte |= static_cast<uint8_t>(((qh >> (k * 4u + j)) & 1u) << k);
        }
        dst_wh[j] = byte;
    }
}

inline void pack_q5_block_into_w5_full256(int g, const uint8_t* qs, uint32_t qh,
                                          uint8_t* dst_lo, uint8_t* dst_hi) {
    uint8_t lo[32];
    for (int j = 0; j < 16; ++j) {
        lo[j] = qs[j] & 0x0Fu;
        lo[j + 16] = (qs[j] >> 4) & 0x0Fu;
        if ((qh >> j) & 1u) {
            dst_hi[j] |= static_cast<uint8_t>(1u << g);
        }
        if ((qh >> (j + 16)) & 1u) {
            dst_hi[j + 16] |= static_cast<uint8_t>(1u << g);
        }
    }
    uint8_t* chunk = dst_lo + (g >> 1) * 32;
    if ((g & 1) == 0) {
        for (int l = 0; l < 32; ++l) {
            chunk[l] = lo[l];
        }
    } else {
        for (int l = 0; l < 32; ++l) {
            chunk[l] |= static_cast<uint8_t>(lo[l] << 4);
        }
    }
}

inline void pack_q5_block_into_w5_half128(int g, const uint8_t* qs, uint32_t qh,
                                          uint8_t* dst_lo, uint8_t* dst_hi) {
    uint8_t lo[32];
    for (int j = 0; j < 16; ++j) {
        lo[j] = qs[j] & 0x0Fu;
        lo[j + 16] = (qs[j] >> 4) & 0x0Fu;
        if ((qh >> j) & 1u) {
            dst_hi[j] |= static_cast<uint8_t>(1u << g);
        }
        if ((qh >> (j + 16)) & 1u) {
            dst_hi[j] |= static_cast<uint8_t>(1u << (g + 4));
        }
    }
    uint8_t* chunk = dst_lo + (g >> 1) * 32;
    if ((g & 1) == 0) {
        for (int l = 0; l < 32; ++l) {
            chunk[l] = lo[l];
        }
    } else {
        for (int l = 0; l < 32; ++l) {
            chunk[l] |= static_cast<uint8_t>(lo[l] << 4);
        }
    }
}

} // namespace

Dq2PackedWeight repack_q5_0_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K,
                                          bool compact_sym_scale) {
    if (K == 0 || (K % 32u) != 0) {
        throw std::invalid_argument("Q5_0 K must be a positive multiple of 32");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32u;
    out.weight_bits = 5u;
    out.weight_signed = false;
    const size_t plane0_bytes = static_cast<size_t>(N) * (K / 2u);
    const size_t plane1_bytes = static_cast<size_t>(N) * (K / 8u);
    out.weights.assign(plane0_bytes + plane1_bytes, 0u);
    const size_t nb = (static_cast<size_t>(N) * K) / 32u;
    if (compact_sym_scale) {
        out.sym_zp_bf16 = kSymZpQ5_0;
        out.scale_bf16.assign(nb, 0u);
    } else {
        out.scale_zp.assign(nb, 0u);
    }

    uint8_t* p0_base = out.weights.data();
    uint8_t* p1_base = out.weights.data() + plane0_bytes;
    auto write_scale = [&](size_t b, uint16_t d_bf16) {
        if (compact_sym_scale) {
            out.scale_bf16[b] = d_bf16;
        } else {
            out.scale_zp[b] = pack_dq2_scale_zp(d_bf16, kSymZpQ5_0);
        }
    };

    if ((K % 256u) == 0) {
        const size_t total_super = nb / 8u;
        for (size_t sb = 0; sb < total_super; ++sb) {
            uint8_t* dst_lo = p0_base + sb * 128u;
            uint8_t* dst_hi = p1_base + sb * 32u;
            for (int g = 0; g < 8; ++g) {
                const size_t b = sb * 8u + static_cast<size_t>(g);
                const uint8_t* blk = raw + b * 22u;
                write_scale(b, f32_to_bf16(f16_to_f32(read_u16_le(blk))));
                pack_q5_block_into_w5_full256(g, blk + 6u, read_u32_le(blk + 2u), dst_lo, dst_hi);
            }
        }
    } else if ((K % 128u) == 0) {
        const size_t total_half = nb / 4u;
        for (size_t hb = 0; hb < total_half; ++hb) {
            uint8_t* dst_lo = p0_base + hb * 64u;
            uint8_t* dst_hi = p1_base + hb * 16u;
            for (int g = 0; g < 4; ++g) {
                const size_t b = hb * 4u + static_cast<size_t>(g);
                const uint8_t* blk = raw + b * 22u;
                write_scale(b, f32_to_bf16(f16_to_f32(read_u16_le(blk))));
                pack_q5_block_into_w5_half128(g, blk + 6u, read_u32_le(blk + 2u), dst_lo, dst_hi);
            }
        }
    } else {
        // W5Layout::Block32 (e.g. K=704 = 22*32): verbatim 16B qs + 4B transposed hi bits per 32-elem block.
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw + b * 22u;
            write_scale(b, f32_to_bf16(f16_to_f32(read_u16_le(blk))));
            std::memcpy(p0_base + b * 16u, blk + 6u, 16u);
            pack_q5_block32_hi(read_u32_le(blk + 2u), p1_base + b * 4u);
        }
    }
    return out;
}

Dq2PackedWeight repack_q5_1_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 32u) != 0) {
        throw std::invalid_argument("Q5_1 K must be a positive multiple of 32");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32u;
    out.weight_bits = 5u;
    out.weight_signed = false;
    const size_t plane0_bytes = static_cast<size_t>(N) * (K / 2u);
    const size_t plane1_bytes = static_cast<size_t>(N) * (K / 8u);
    out.weights.assign(plane0_bytes + plane1_bytes, 0u);
    const size_t nb = (static_cast<size_t>(N) * K) / 32u;
    out.scale_zp.assign(nb, 0u);

    static constexpr uint8_t kZeroQs[16] = {0};
    uint8_t* p0_base = out.weights.data();
    uint8_t* p1_base = out.weights.data() + plane0_bytes;

    auto decode_q5_1_meta = [&](size_t b, const uint8_t*& out_qs, uint32_t& out_qh) {
        const uint8_t* blk = raw + b * 24u;
        const float d = f16_to_f32(read_u16_le(blk));
        const float m = f16_to_f32(read_u16_le(blk + 2u));
        if (d != 0.0f) {
            out.scale_zp[b] = pack_dq2_scale_zp(f32_to_bf16(d), f32_to_bf16(-m / d));
            out_qh = read_u32_le(blk + 4u);
            out_qs = blk + 8u;
        } else if (m != 0.0f) {
            out.scale_zp[b] = pack_dq2_scale_zp(f32_to_bf16(m), f32_to_bf16(-1.0f));
            out_qh = 0u;
            out_qs = kZeroQs;
        } else {
            out.scale_zp[b] = 0u;
            out_qh = 0u;
            out_qs = kZeroQs;
        }
    };

    if ((K % 256u) == 0) {
        const size_t total_super = nb / 8u;
        for (size_t sb = 0; sb < total_super; ++sb) {
            uint8_t* dst_lo = p0_base + sb * 128u;
            uint8_t* dst_hi = p1_base + sb * 32u;
            for (int g = 0; g < 8; ++g) {
                const uint8_t* qs = nullptr;
                uint32_t qh = 0u;
                decode_q5_1_meta(sb * 8u + static_cast<size_t>(g), qs, qh);
                pack_q5_block_into_w5_full256(g, qs, qh, dst_lo, dst_hi);
            }
        }
    } else if ((K % 128u) == 0) {
        const size_t total_half = nb / 4u;
        for (size_t hb = 0; hb < total_half; ++hb) {
            uint8_t* dst_lo = p0_base + hb * 64u;
            uint8_t* dst_hi = p1_base + hb * 16u;
            for (int g = 0; g < 4; ++g) {
                const uint8_t* qs = nullptr;
                uint32_t qh = 0u;
                decode_q5_1_meta(hb * 4u + static_cast<size_t>(g), qs, qh);
                pack_q5_block_into_w5_half128(g, qs, qh, dst_lo, dst_hi);
            }
        }
    } else {
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* qs = nullptr;
            uint32_t qh = 0u;
            decode_q5_1_meta(b, qs, qh);
            std::memcpy(p0_base + b * 16u, qs, 16u);
            pack_q5_block32_hi(qh, p1_base + b * 4u);
        }
    }
    return out;
}

Dq2PackedWeight repack_q8_0_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K,
                                          bool compact_sym_scale) {
    if (K == 0 || (K % 32) != 0) {
        throw std::invalid_argument("Q8_0 K must be a positive multiple of 32");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 8;
    out.weight_signed = false;
    out.weights.resize(static_cast<size_t>(N) * K, 0);
    const size_t nb = (static_cast<size_t>(N) * K) / 32;
    if (compact_sym_scale) {
        out.sym_zp_bf16 = kSymZpQ8_0;
        out.scale_bf16.resize(nb, 0);
    } else {
        out.scale_zp.resize(nb, 0);
    }

    const uint16_t zp128 = kSymZpQ8_0;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 34;
        float d = f16_to_f32(read_u16_le(blk));
        const uint16_t d_bf16 = f32_to_bf16(d);
        if (compact_sym_scale) {
            out.scale_bf16[b] = d_bf16;
        } else {
            out.scale_zp[b] = pack_dq2_scale_zp(d_bf16, zp128);
        }
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        uint8_t* dst_w = out.weights.data() + b * 32;
        for (int i = 0; i < 32; ++i) {
            dst_w[i] = static_cast<uint8_t>(static_cast<int>(qs[i]) + 128);
        }
    }
    return out;
}

Dq2PackedWeight repack_q3k_to_dq2_w6_g16(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 256u) != 0) {
        throw std::invalid_argument("Q3_K K must be a positive multiple of 256");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32; // Each u32 packs 2 consecutive g=16 BF16 scales (matches W6-g16 kernel!)
    out.weight_bits = 6;
    out.weight_signed = false;
    const size_t plane0_bytes = static_cast<size_t>(N) * (K / 2u);
    const size_t plane1_bytes = static_cast<size_t>(N) * (K / 4u);
    out.weights.resize(plane0_bytes + plane1_bytes, 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32u), 0);

    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    uint8_t* p0_base = out.weights.data();
    uint8_t* p1_base = out.weights.data() + plane0_bytes;
    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256u;

    uint8_t q6[256];
    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 110u;
        const uint8_t* hm = blk;
        const uint8_t* q = blk + 32u;
        uint32_t aux[4] = {0, 0, 0, 0};
        std::memcpy(aux, blk + 96u, 12u);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const auto* scales = reinterpret_cast<const int8_t*>(aux);
        const float d_all = f16_to_f32(read_u16_le(blk + 108u));

        // Unpack exact 3-bit signed integers [-4..+3] -> biased 6-bit [28..35] (zero requantization!)
        uint8_t m = 1u;
        size_t idx = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                for (int l = 0; l < 16; ++l) {
                    int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    q6[idx++] = static_cast<uint8_t>(qv + 32);
                }
                for (int l = 0; l < 16; ++l) {
                    int qv = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                    q6[idx++] = static_cast<uint8_t>(qv + 32);
                }
                shift += 2;
                m = static_cast<uint8_t>(m << 1);
            }
            q += 32u;
        }

        // Pack into Q6_K split-plane layout (ql[128] + qh[64]) expected by hardware W6 kernel
        uint8_t* ql_out = p0_base + b * 128u;
        uint8_t* qh_out = p1_base + b * 64u;
        for (int h = 0; h < 2; ++h) {
            uint8_t* ql = ql_out + h * 64;
            uint8_t* qh = qh_out + h * 32;
            const uint8_t* src = q6 + h * 128;
            for (int l = 0; l < 32; ++l) {
                const uint8_t a0 = src[l + 0];
                const uint8_t a1 = src[l + 32];
                const uint8_t a2 = src[l + 64];
                const uint8_t a3 = src[l + 96];
                ql[l]      = static_cast<uint8_t>((a0 & 0x0Fu) | ((a2 & 0x0Fu) << 4));
                ql[l + 32] = static_cast<uint8_t>((a1 & 0x0Fu) | ((a3 & 0x0Fu) << 4));
                qh[l]      = static_cast<uint8_t>(((a0 >> 4) & 3u) |
                                                  (((a1 >> 4) & 3u) << 2) |
                                                  (((a2 >> 4) & 3u) << 4) |
                                                  (((a3 >> 4) & 3u) << 6));
            }
        }

        // Pack 16 native g=16 BF16 scales into 8 uint32_t words
        uint32_t* dst_q = out.scale_zp.data() + b * 8u;
        for (int g = 0; g < 8; ++g) {
            const uint16_t s0 = f32_to_bf16(d_all * static_cast<float>(scales[2 * g] - 32));
            const uint16_t s1 = f32_to_bf16(d_all * static_cast<float>(scales[2 * g + 1] - 32));
            dst_q[g] = (static_cast<uint32_t>(s1) << 16) | static_cast<uint32_t>(s0);
        }
    }
    return out;
}

Dq2PackedWeight repack_iq3s_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 256u) != 0) {
        throw std::invalid_argument("IQ3_S K must be a positive multiple of 256");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 4;
    out.weight_signed = false;
    out.weights.resize(static_cast<size_t>(N) * (K / 2u), 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32u), 0);

    // Every IQ3_S 32-element sub-block has values db * sgn * odd, odd in {1,3,5,7,9,11,13,15}.
    // This is EXACTLY 16 uniform levels: 2 * db * (q - 7.5), q in [0..15]! (Zero requantization!)
    const auto vals = dequantize_raw_to_f32(raw, static_cast<size_t>(N) * K, GgmlType::IQ3_S);
    const uint16_t zp75 = f32_to_bf16(7.5f);
    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256u;
    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 110u;
        const float d = f16_to_f32(read_u16_le(blk));
        const uint8_t* scales = blk + 106u;
        for (int ib = 0; ib < 8; ++ib) {
            const int sc_nib = (ib & 1) ? (scales[ib / 2] >> 4) : (scales[ib / 2] & 0x0Fu);
            const float db = d * static_cast<float>(1 + 2 * sc_nib);
            const size_t g = b * 8u + static_cast<size_t>(ib);
            uint8_t* dst_w = out.weights.data() + g * 16u;
            if (db == 0.0f) {
                out.scale_zp[g] = 0;
                std::memset(dst_w, 0, 16u);
                continue;
            }
            out.scale_zp[g] = pack_dq2_scale_zp(f32_to_bf16(2.0f * db), zp75);
            const float inv_db = 1.0f / db;
            const float* gv = vals.data() + g * 32u;
            uint8_t q[32];
            for (int i = 0; i < 32; ++i) {
                int odd_signed = static_cast<int>(std::lround(gv[i] * inv_db));
                int qi = (odd_signed + 15) / 2;
                if (qi < 0) qi = 0;
                else if (qi > 15) qi = 15;
                q[i] = static_cast<uint8_t>(qi);
            }
            for (int p = 0; p < 16; ++p) {
                dst_w[p] = static_cast<uint8_t>(q[2 * p] | (q[2 * p + 1] << 4));
            }
        }
    }
    return out;
}

namespace {
void pack_iq4_group_w5(const uint8_t* q, float dl, uint32_t& dst_q, uint8_t dst_q5[32]) {
    static constexpr float kIq4NlF[16] = {
        -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
        1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
    };
    if (dl == 0.0f) {
        dst_q = 0;
        std::memset(dst_q5, 0, 32u);
        return;
    }
    if (!std::isfinite(dl)) {
        float gv[32];
        for (int j = 0; j < 16; ++j) {
            gv[j]      = dl * kIq4NlF[q[j] & 0x0Fu];
            gv[j + 16] = dl * kIq4NlF[(q[j] >> 4) & 0x0Fu];
        }
        float vmin = gv[0], vmax = gv[0];
        for (int i = 1; i < 32; ++i) {
            if (gv[i] < vmin) vmin = gv[i];
            if (gv[i] > vmax) vmax = gv[i];
        }
        const float range = vmax - vmin;
        if (range > 0.0f) {
            const uint16_t sc_bf16 = f32_to_bf16(range / 31.0f);
            const float sc_hw = bf16_to_f32(sc_bf16);
            if (sc_hw == 0.0f) {
                dst_q = 0;
                std::memset(dst_q5, 0, 32u);
            } else {
                const float inv_sc = 1.0f / sc_hw;
                const uint16_t zp_bf16 = f32_to_bf16(-vmin * inv_sc);
                const float zp_hw = bf16_to_f32(zp_bf16);
                dst_q = pack_dq2_scale_zp(sc_bf16, zp_bf16);
                for (int i = 0; i < 32; ++i) {
                    int qi = static_cast<int>(gv[i] * inv_sc + zp_hw + 0.5f);
                    if (qi < 0) qi = 0;
                    else if (qi > 31) qi = 31;
                    dst_q5[i] = static_cast<uint8_t>(qi);
                }
            }
        } else if (vmin != 0.0f) {
            dst_q = pack_dq2_scale_zp(f32_to_bf16(vmin), f32_to_bf16(-1.0f));
            std::memset(dst_q5, 0, 32u);
        } else {
            dst_q = 0;
            std::memset(dst_q5, 0, 32u);
        }
        return;
    }

    // kIq4NlF is strictly increasing: bitmask finds exact min/max nibble in O(1)
    // and builds an exact per-nibble LUT with zero intermediate float buffer.
    uint32_t mask = 0;
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = q[j];
        mask |= (1u << (b & 0x0Fu)) | (1u << (b >> 4));
    }
    const int lo_idx = __builtin_ctz(mask);
    const int hi_idx = 31 - __builtin_clz(mask);
    const float vmin = (dl > 0.0f) ? (dl * kIq4NlF[lo_idx]) : (dl * kIq4NlF[hi_idx]);
    const float vmax = (dl > 0.0f) ? (dl * kIq4NlF[hi_idx]) : (dl * kIq4NlF[lo_idx]);
    const float range = vmax - vmin;
    if (range > 0.0f) {
        const uint16_t sc_bf16 = f32_to_bf16(range / 31.0f);
        const float sc_hw = bf16_to_f32(sc_bf16);
        if (sc_hw == 0.0f) {
            dst_q = 0;
            std::memset(dst_q5, 0, 32u);
            return;
        }
        const float inv_sc = 1.0f / sc_hw;
        const uint16_t zp_bf16 = f32_to_bf16(-vmin * inv_sc);
        const float zp_hw = bf16_to_f32(zp_bf16);
        dst_q = pack_dq2_scale_zp(sc_bf16, zp_bf16);
        uint8_t lut[16];
        for (uint32_t m = mask; m; m &= m - 1u) {
            const int idx = __builtin_ctz(m);
            const float v = dl * kIq4NlF[idx];
            int qi = static_cast<int>(v * inv_sc + zp_hw + 0.5f);
            if (qi < 0) qi = 0;
            else if (qi > 31) qi = 31;
            lut[idx] = static_cast<uint8_t>(qi);
        }
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = q[j];
            dst_q5[j]      = lut[b & 0x0Fu];
            dst_q5[j + 16] = lut[b >> 4];
        }
    } else if (vmin != 0.0f) {
        dst_q = pack_dq2_scale_zp(f32_to_bf16(vmin), f32_to_bf16(-1.0f));
        std::memset(dst_q5, 0, 32u);
    } else {
        dst_q = 0;
        std::memset(dst_q5, 0, 32u);
    }
}

inline void pack_w5_block_planes(const uint8_t q5[8][32], uint8_t* dst_lo, uint8_t* dst_hi) {
    for (int l = 0; l < 32; ++l) {
        const uint8_t a0 = q5[0][l], c0 = q5[1][l];
        const uint8_t a1 = q5[2][l], c1 = q5[3][l];
        const uint8_t a2 = q5[4][l], c2 = q5[5][l];
        const uint8_t a3 = q5[6][l], c3 = q5[7][l];
        dst_lo[l]      = static_cast<uint8_t>((a0 & 0x0Fu) | ((c0 & 0x0Fu) << 4));
        dst_lo[32 + l] = static_cast<uint8_t>((a1 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
        dst_lo[64 + l] = static_cast<uint8_t>((a2 & 0x0Fu) | ((c2 & 0x0Fu) << 4));
        dst_lo[96 + l] = static_cast<uint8_t>((a3 & 0x0Fu) | ((c3 & 0x0Fu) << 4));
        dst_hi[l] = static_cast<uint8_t>(
            ((a0 >> 4) & 1u) | (((c0 >> 4) & 1u) << 1) |
            (((a1 >> 4) & 1u) << 2) | (((c1 >> 4) & 1u) << 3) |
            (((a2 >> 4) & 1u) << 4) | (((c2 >> 4) & 1u) << 5) |
            (((a3 >> 4) & 1u) << 6) | (((c3 >> 4) & 1u) << 7));
    }
}
} // namespace

Dq2PackedWeight repack_iq4nl_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 32u) != 0) {
        throw std::invalid_argument("IQ4_NL K must be a positive multiple of 32");
    }
    if ((K % 256u) != 0) {
        const auto vals = dequantize_raw_to_f32(raw, static_cast<size_t>(N) * K, GgmlType::IQ4_NL);
        return repack_float_to_dq2_w8_g32(vals.data(), N, K);
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 5;
    out.weight_signed = false;
    const size_t plane0_bytes = static_cast<size_t>(N) * (K / 2u);
    const size_t plane1_bytes = static_cast<size_t>(N) * (K / 8u);
    out.weights.resize(plane0_bytes + plane1_bytes);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32u));

    uint8_t* p0_base = out.weights.data();
    uint8_t* p1_base = out.weights.data() + plane0_bytes;
    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256u;
    uint8_t q5[8][32];
    for (size_t b = 0; b < total_blocks; ++b) {
        uint32_t* dst_q = out.scale_zp.data() + b * 8u;
        for (int g = 0; g < 8; ++g) {
            const uint8_t* blk = raw + (b * 8u + static_cast<size_t>(g)) * 18u;
            const float d = f16_to_f32(read_u16_le(blk));
            pack_iq4_group_w5(blk + 2u, d, dst_q[g], q5[g]);
        }
        pack_w5_block_planes(q5, p0_base + b * 128u, p1_base + b * 32u);
    }
    return out;
}

Dq2PackedWeight repack_iq4xs_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 256u) != 0) {
        throw std::invalid_argument("W5-g32 repack requires K to be a positive multiple of 256");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 5;
    out.weight_signed = false;
    const size_t plane0_bytes = static_cast<size_t>(N) * (K / 2u);
    const size_t plane1_bytes = static_cast<size_t>(N) * (K / 8u);
    out.weights.resize(plane0_bytes + plane1_bytes);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32u));

    uint8_t* p0_base = out.weights.data();
    uint8_t* p1_base = out.weights.data() + plane0_bytes;
    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256u;
    uint8_t q5[8][32];
    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 136u;
        const float d = f16_to_f32(read_u16_le(blk));
        const uint16_t scales_h = read_u16_le(blk + 2u);
        const uint8_t* scales_l = blk + 4u;
        const uint8_t* qs = blk + 8u;
        uint32_t* dst_q = out.scale_zp.data() + b * 8u;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                           (((scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            pack_iq4_group_w5(qs + ib * 16u, dl, dst_q[ib], q5[ib]);
        }
        pack_w5_block_planes(q5, p0_base + b * 128u, p1_base + b * 32u);
    }
    return out;
}

Dq2PackedWeight repack_iq4nl_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 32) != 0) {
        throw std::invalid_argument("IQ4_NL K must be a positive multiple of 32");
    }
    static constexpr uint8_t kIq4NlU8[16] = {
        0, 23, 44, 62, 78, 92, 105, 117,
        128, 140, 152, 165, 180, 196, 216, 240
    };
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 8;
    out.weight_signed = false;
    out.weights.resize(static_cast<size_t>(N) * K, 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32), 0);

    const uint16_t zp127 = f32_to_bf16(127.0f);
    const size_t total_blocks = (static_cast<size_t>(N) * K) / 32;
    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 18;
        const float d = f16_to_f32(read_u16_le(blk));
        const uint8_t* qs = blk + 2;
        uint8_t* dst_w = out.weights.data() + b * 32;
        if (d > 0.0f) {
            out.scale_zp[b] = pack_dq2_scale_zp(f32_to_bf16(d), zp127);
            for (int j = 0; j < 16; ++j) {
                dst_w[j]      = kIq4NlU8[qs[j] & 0x0Fu];
                dst_w[j + 16] = kIq4NlU8[qs[j] >> 4];
            }
        } else if (d < 0.0f) {
            out.scale_zp[b] = pack_dq2_scale_zp(f32_to_bf16(-d), zp127);
            for (int j = 0; j < 16; ++j) {
                dst_w[j]      = static_cast<uint8_t>(254u - kIq4NlU8[qs[j] & 0x0Fu]);
                dst_w[j + 16] = static_cast<uint8_t>(254u - kIq4NlU8[qs[j] >> 4]);
            }
        } else {
            out.scale_zp[b] = 0;
            std::memset(dst_w, 0, 32);
        }
    }
    return out;
}

Dq2PackedWeight repack_iq4xs_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 256) != 0) {
        throw std::invalid_argument("IQ4_XS K must be a positive multiple of 256");
    }
    static constexpr uint8_t kIq4NlU8[16] = {
        0, 23, 44, 62, 78, 92, 105, 117,
        128, 140, 152, 165, 180, 196, 216, 240
    };
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 8;
    out.weight_signed = false;
    out.weights.resize(static_cast<size_t>(N) * K, 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32), 0);

    const uint16_t zp127 = f32_to_bf16(127.0f);
    const size_t total_blocks = (static_cast<size_t>(N) * K) / 256;
    for (size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* blk = raw + b * 136;
        const float d = f16_to_f32(read_u16_le(blk));
        const uint16_t scales_h = read_u16_le(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        uint8_t* dst_b = out.weights.data() + b * 256;
        uint32_t* dst_q = out.scale_zp.data() + b * 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                           (((scales_h >> (2 * ib)) & 0x03) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* q = qs + ib * 16;
            uint8_t* gw = dst_b + ib * 32;
            if (dl > 0.0f) {
                dst_q[ib] = pack_dq2_scale_zp(f32_to_bf16(dl), zp127);
                for (int j = 0; j < 16; ++j) {
                    gw[j]      = kIq4NlU8[q[j] & 0x0Fu];
                    gw[j + 16] = kIq4NlU8[q[j] >> 4];
                }
            } else if (dl < 0.0f) {
                // Keep dq2 scale strictly positive: (-dl) * ((127 - k) - 127) == dl * k
                dst_q[ib] = pack_dq2_scale_zp(f32_to_bf16(-dl), zp127);
                for (int j = 0; j < 16; ++j) {
                    gw[j]      = static_cast<uint8_t>(254u - kIq4NlU8[q[j] & 0x0Fu]);
                    gw[j + 16] = static_cast<uint8_t>(254u - kIq4NlU8[q[j] >> 4]);
                }
            } else {
                dst_q[ib] = 0;
                std::memset(gw, 0, 32);
            }
        }
    }
    return out;
}

Dq2PackedWeight repack_float_to_dq2_w8_g32(const float* data, uint32_t N, uint32_t K) {
    if (K == 0 || (K % 32) != 0) {
        throw std::invalid_argument("Float->dq2 K must be a positive multiple of 32");
    }
    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = 8;
    out.weight_signed = false;
    out.weights.resize(static_cast<size_t>(N) * K, 0);
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32), 0);

    const size_t total_groups = (static_cast<size_t>(N) * K) / 32;
    for (size_t g = 0; g < total_groups; ++g) {
        const float* gv = data + g * 32;
        uint8_t* gw = out.weights.data() + g * 32;
        float vmin = gv[0], vmax = gv[0];
        for (int i = 1; i < 32; ++i) {
            if (gv[i] < vmin) vmin = gv[i];
            if (gv[i] > vmax) vmax = gv[i];
        }
        float range = vmax - vmin;
        if (range > 0.0f) {
            float scale_f = range / 255.0f;
            uint16_t sc_bf16 = f32_to_bf16(scale_f);
            float sc_hw = bf16_to_f32(sc_bf16);
            if (sc_hw == 0.0f) {
                out.scale_zp[g] = 0;
                std::memset(gw, 0, 32);
            } else {
                float inv_sc = 1.0f / sc_hw;
                uint16_t zp_bf16 = f32_to_bf16(-vmin * inv_sc);
                float zp_hw = bf16_to_f32(zp_bf16);
                out.scale_zp[g] = pack_dq2_scale_zp(sc_bf16, zp_bf16);
                for (int i = 0; i < 32; ++i) {
                    int qi = static_cast<int>(gv[i] * inv_sc + zp_hw + 0.5f);
                    if (qi < 0) qi = 0;
                    else if (qi > 255) qi = 255;
                    gw[i] = static_cast<uint8_t>(qi);
                }
            }
        } else if (vmin != 0.0f) {
            out.scale_zp[g] = pack_dq2_scale_zp(f32_to_bf16(vmin), f32_to_bf16(-1.0f));
            std::memset(gw, 0, 32);
        } else {
            out.scale_zp[g] = 0;
            std::memset(gw, 0, 32);
        }
    }
    return out;
}

Dq2PackedWeight repack_tensor_to_dq2(const GgufTensorInfo& info, const RepackOptions& opts) {
    if (info.ndim != 2) {
        throw std::invalid_argument("repack_tensor_to_dq2 requires a 2D weight tensor: " + info.name);
    }
    uint32_t N = static_cast<uint32_t>(info.shape[0]);
    uint32_t K = static_cast<uint32_t>(info.shape[1]);
    switch (info.type) {
        case GgmlType::Q4_K: return repack_q4k_to_dq2_w4_g32(info.data, N, K);
        case GgmlType::Q3_K: return repack_q3k_to_dq2_w6_g16(info.data, N, K);
        case GgmlType::IQ3_S: return repack_iq3s_to_dq2_w4_g32(info.data, N, K);
        case GgmlType::IQ4_NL: return repack_iq4nl_to_dq2_w5_g32(info.data, N, K);
        case GgmlType::IQ4_XS: return repack_iq4xs_to_dq2_w5_g32(info.data, N, K);
        case GgmlType::Q5_K:
            return opts.compact_q5k ? repack_q5k_to_dq2_w5_g32(info.data, N, K)
                                    : repack_q5k_to_dq2_w8_g32(info.data, N, K);
        case GgmlType::Q6_K:
            return opts.compact_q6k ? repack_q6k_to_dq2_w6_g16(info.data, N, K)
                                    : repack_q6k_to_dq2_w8_g32(info.data, N, K);
        case GgmlType::Q4_0: return repack_q4_0_to_dq2_w4_g32(info.data, N, K, opts.compact_sym_scale);
        case GgmlType::Q4_1: return repack_q4_1_to_dq2_w4_g32(info.data, N, K);
        case GgmlType::Q5_0: return repack_q5_0_to_dq2_w5_g32(info.data, N, K, opts.compact_sym_scale);
        case GgmlType::Q5_1: return repack_q5_1_to_dq2_w5_g32(info.data, N, K);
        case GgmlType::Q8_0: return repack_q8_0_to_dq2_w8_g32(info.data, N, K, opts.compact_sym_scale);
        case GgmlType::MXFP4: return repack_mxfp4_to_dq2_w4_g32(info.data, N, K);
        case GgmlType::NVFP4: return repack_nvfp4_to_dq2_w4_g16(info.data, N, K);
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16: {
            auto f = dequantize_tensor_to_f32(info);
            return repack_float_to_dq2_w8_g32(f.data(), N, K);
        }
        default:
            throw std::invalid_argument("Unsupported GGML type for dq2 repacking: " +
                                        std::string(ggml_type_name(info.type)));
    }
}

Dq2PackedWeight repack_tensor_to_dq2_parallel(const GgufTensorInfo& info, int num_threads,
                                              const RepackOptions& opts) {
    if (info.ndim != 2) {
        throw std::invalid_argument("repack_tensor_to_dq2_parallel requires a 2D weight tensor: " + info.name);
    }
    uint32_t N = static_cast<uint32_t>(info.shape[0]);
    uint32_t K = static_cast<uint32_t>(info.shape[1]);
    if (num_threads <= 0) {
        num_threads = static_cast<int>(std::thread::hardware_concurrency());
        if (num_threads <= 0) num_threads = 4;
    }
    if (num_threads == 1 || N < 1024) {
        return repack_tensor_to_dq2(info, opts);
    }

    size_t bs = 0, ts = 0;
    ggml_type_block_info(info.type, bs, ts);
    const size_t raw_row_bytes = (static_cast<size_t>(K) / bs) * ts;

    uint32_t wbits = 8u;
    if (info.type == GgmlType::Q4_K || info.type == GgmlType::Q4_0 ||
        info.type == GgmlType::Q4_1 || info.type == GgmlType::IQ3_S ||
        info.type == GgmlType::MXFP4 || info.type == GgmlType::NVFP4) {
        wbits = 4u;
    } else if ((info.type == GgmlType::Q5_K && opts.compact_q5k) ||
               info.type == GgmlType::Q5_0 || info.type == GgmlType::Q5_1 ||
               info.type == GgmlType::IQ4_XS ||
               (info.type == GgmlType::IQ4_NL && (K % 256u) == 0)) {
        wbits = 5u;
    } else if ((info.type == GgmlType::Q6_K && opts.compact_q6k) ||
               info.type == GgmlType::Q3_K) {
        wbits = 6u;
    }

    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = (info.type == GgmlType::NVFP4) ? 16u : 32u;
    out.weight_bits = wbits;
    out.weight_signed = false;
    const size_t p0_kb = out.plane0_k_bytes();
    const size_t p1_kb = out.plane1_k_bytes();
    const size_t p1_off = out.plane1_byte_offset();
    const size_t ng = out.num_groups();
    out.weights.resize(static_cast<size_t>(N) * (p0_kb + p1_kb));
    if (info.type == GgmlType::MXFP4 || info.type == GgmlType::NVFP4) {
        out.sym_zp_bf16 = kSymZpMxfp4;
        out.scale_bf16.resize(static_cast<size_t>(N) * ng);
    } else if (opts.compact_sym_scale && info.type == GgmlType::Q4_0) {
        out.sym_zp_bf16 = kSymZpQ4_0;
        out.scale_bf16.resize(static_cast<size_t>(N) * ng);
    } else if (opts.compact_sym_scale && info.type == GgmlType::Q5_0) {
        out.sym_zp_bf16 = kSymZpQ5_0;
        out.scale_bf16.resize(static_cast<size_t>(N) * ng);
    } else if (opts.compact_sym_scale && info.type == GgmlType::Q8_0) {
        out.sym_zp_bf16 = kSymZpQ8_0;
        out.scale_bf16.resize(static_cast<size_t>(N) * ng);
    } else {
        out.scale_zp.resize(static_cast<size_t>(N) * ng);
    }

    const uint32_t chunk = div_up(N, static_cast<uint32_t>(num_threads));
    std::vector<std::future<void>> threads;
    threads.reserve(static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        uint32_t r0 = static_cast<uint32_t>(t) * chunk;
        uint32_t r1 = std::min(N, r0 + chunk);
        if (r0 >= r1) continue;
        threads.emplace_back(std::async(std::launch::async, [&, r0, r1]() {
            GgufTensorInfo slice = info;
            slice.shape = {r1 - r0, K};
            slice.data = info.data + static_cast<size_t>(r0) * raw_row_bytes;
            auto part = repack_tensor_to_dq2(slice, opts);
            const size_t rows = static_cast<size_t>(r1 - r0);
            std::memcpy(out.weights.data() + static_cast<size_t>(r0) * p0_kb,
                        part.weights.data(), rows * p0_kb);
            if (p1_kb > 0) {
                std::memcpy(out.weights.data() + p1_off + static_cast<size_t>(r0) * p1_kb,
                            part.weights.data() + rows * p0_kb, rows * p1_kb);
            }
            if (out.has_sym_scale_2b()) {
                std::memcpy(out.scale_bf16.data() + static_cast<size_t>(r0) * ng,
                            part.scale_bf16.data(), part.scale_bf16.size() * sizeof(uint16_t));
            } else {
                std::memcpy(out.scale_zp.data() + static_cast<size_t>(r0) * ng,
                            part.scale_zp.data(), part.scale_zp.size() * sizeof(uint32_t));
            }
        }));
    }
    for (auto& job : threads) job.get();
    return out;
}

std::vector<float> simulate_dq2_to_f32(const Dq2PackedWeight& packed) {
    std::vector<float> out(static_cast<size_t>(packed.N) * packed.K, 0.0f);
    const uint32_t ng = packed.num_groups();

    if (packed.weight_bits == 5) {
        const size_t p0_kb = packed.plane0_k_bytes();
        const size_t p1_kb = packed.plane1_k_bytes();
        const uint8_t* p0_base = packed.weights.data();
        const uint8_t* p1_base = packed.weights.data() + packed.plane1_byte_offset();
        const bool sym2b = packed.has_sym_scale_2b();
        auto get_w5_sc_zp = [&](uint32_t n, uint32_t g, float& sc, float& zp) {
            if (sym2b) {
                sc = bf16_to_f32(packed.scale_bf16[static_cast<size_t>(n) * ng + g]);
                zp = bf16_to_f32(packed.sym_zp_bf16);
            } else {
                const uint32_t word = packed.scale_zp[static_cast<size_t>(n) * ng + g];
                zp = bf16_to_f32(static_cast<uint16_t>(word & 0xFFFFu));
                sc = bf16_to_f32(static_cast<uint16_t>((word >> 16) & 0xFFFFu));
            }
        };
        if ((packed.K % 256u) == 0) {
            const uint32_t nb = packed.K / 256u;
            for (uint32_t n = 0; n < packed.N; ++n) {
                const uint8_t* wlo = p0_base + static_cast<size_t>(n) * p0_kb;
                const uint8_t* whi = p1_base + static_cast<size_t>(n) * p1_kb;
                float* orow = out.data() + static_cast<size_t>(n) * packed.K;
                for (uint32_t bk = 0; bk < nb; ++bk) {
                    const uint8_t* qs = wlo + bk * 128u;
                    const uint8_t* qh = whi + bk * 32u;
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t g0 = bk * 8u + static_cast<uint32_t>(2 * j);
                        const uint32_t g1 = g0 + 1u;
                        float sc0 = 0.0f, zp0 = 0.0f, sc1 = 0.0f, zp1 = 0.0f;
                        get_w5_sc_zp(n, g0, sc0, zp0);
                        get_w5_sc_zp(n, g1, sc1, zp1);
                        for (int l = 0; l < 32; ++l) {
                            uint8_t q_lo = static_cast<uint8_t>((qs[j * 32 + l] & 0x0Fu) |
                                                                (((qh[l] >> (2 * j)) & 1u) << 4));
                            uint8_t q_hi = static_cast<uint8_t>(((qs[j * 32 + l] >> 4) & 0x0Fu) |
                                                                (((qh[l] >> (2 * j + 1)) & 1u) << 4));
                            float d0 = bf16_to_f32(f32_to_bf16(static_cast<float>(q_lo) - zp0));
                            float d1 = bf16_to_f32(f32_to_bf16(static_cast<float>(q_hi) - zp1));
                            orow[bk * 256u + j * 64u + l] = bf16_to_f32(f32_to_bf16(d0 * sc0));
                            orow[bk * 256u + j * 64u + 32u + l] = bf16_to_f32(f32_to_bf16(d1 * sc1));
                        }
                    }
                }
            }
        } else if ((packed.K % 128u) == 0) {
            // Sub-superblock W5-g32 layout (K % 256 == 128): 128-element half-blocks with
            // 64B qs + 16B nibble-packed qh (low nibble = l in 0..15, high nibble = l in 16..31).
            const uint32_t nh = packed.K / 128u;
            for (uint32_t n = 0; n < packed.N; ++n) {
                const uint8_t* wlo = p0_base + static_cast<size_t>(n) * p0_kb;
                const uint8_t* whi = p1_base + static_cast<size_t>(n) * p1_kb;
                float* orow = out.data() + static_cast<size_t>(n) * packed.K;
                for (uint32_t hb = 0; hb < nh; ++hb) {
                    const uint8_t* qs = wlo + hb * 64u;
                    const uint8_t* qh = whi + hb * 16u;
                    for (uint32_t j = 0; j < 2u; ++j) {
                        const uint32_t g0 = hb * 4u + 2u * j;
                        const uint32_t g1 = g0 + 1u;
                        float sc0 = 0.0f, zp0 = 0.0f, sc1 = 0.0f, zp1 = 0.0f;
                        get_w5_sc_zp(n, g0, sc0, zp0);
                        get_w5_sc_zp(n, g1, sc1, zp1);
                        for (uint32_t l = 0; l < 32u; ++l) {
                            const uint8_t hb_byte = qh[l & 15u];
                            const uint8_t hi_nib = (l < 16u) ? (hb_byte & 0x0Fu)
                                                             : static_cast<uint8_t>((hb_byte >> 4u) & 0x0Fu);
                            uint8_t q_lo = static_cast<uint8_t>((qs[j * 32u + l] & 0x0Fu) |
                                                                (((hi_nib >> (2u * j)) & 1u) << 4u));
                            uint8_t q_hi = static_cast<uint8_t>(((qs[j * 32u + l] >> 4u) & 0x0Fu) |
                                                                (((hi_nib >> (2u * j + 1u)) & 1u) << 4u));
                            float d0 = bf16_to_f32(f32_to_bf16(static_cast<float>(q_lo) - zp0));
                            float d1 = bf16_to_f32(f32_to_bf16(static_cast<float>(q_hi) - zp1));
                            orow[hb * 128u + j * 64u + l] = bf16_to_f32(f32_to_bf16(d0 * sc0));
                            orow[hb * 128u + j * 64u + 32u + l] = bf16_to_f32(f32_to_bf16(d1 * sc1));
                        }
                    }
                }
            }
        } else {
            // W5Layout::Block32 (K % 128 != 0, K % 32 == 0): 16B verbatim qs + 4B transposed hi bits per 32 elems.
            const uint32_t nb32 = packed.K / 32u;
            for (uint32_t n = 0; n < packed.N; ++n) {
                const uint8_t* wlo = p0_base + static_cast<size_t>(n) * p0_kb;
                const uint8_t* whi = p1_base + static_cast<size_t>(n) * p1_kb;
                float* orow = out.data() + static_cast<size_t>(n) * packed.K;
                for (uint32_t b = 0; b < nb32; ++b) {
                    float sc = 0.0f, zp = 0.0f;
                    get_w5_sc_zp(n, b, sc, zp);
                    const uint8_t* qs = wlo + b * 16u;
                    const uint8_t* wh = whi + b * 4u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t k0 = j;
                        const uint32_t k1 = j + 16u;
                        const uint8_t h0 = static_cast<uint8_t>(((wh[k0 & 3u] >> (k0 >> 2u)) & 1u) << 4u);
                        const uint8_t h1 = static_cast<uint8_t>(((wh[k1 & 3u] >> (k1 >> 2u)) & 1u) << 4u);
                        const uint8_t q0 = static_cast<uint8_t>((qs[j] & 0x0Fu) | h0);
                        const uint8_t q1 = static_cast<uint8_t>(((qs[j] >> 4u) & 0x0Fu) | h1);
                        float d0 = bf16_to_f32(f32_to_bf16(static_cast<float>(q0) - zp));
                        float d1 = bf16_to_f32(f32_to_bf16(static_cast<float>(q1) - zp));
                        orow[b * 32u + k0] = bf16_to_f32(f32_to_bf16(d0 * sc));
                        orow[b * 32u + k1] = bf16_to_f32(f32_to_bf16(d1 * sc));
                    }
                }
            }
        }
        return out;
    }

    if (packed.weight_bits == 6) {
        const size_t p0_kb = packed.plane0_k_bytes();
        const size_t p1_kb = packed.plane1_k_bytes();
        const uint8_t* p0_base = packed.weights.data();
        const uint8_t* p1_base = packed.weights.data() + packed.plane1_byte_offset();
        const uint32_t nh = packed.K / 128u;
        for (uint32_t n = 0; n < packed.N; ++n) {
            const uint8_t* wlo = p0_base + static_cast<size_t>(n) * p0_kb;
            const uint8_t* whi = p1_base + static_cast<size_t>(n) * p1_kb;
            const uint32_t* qrow = packed.scale_zp.data() + static_cast<size_t>(n) * ng;
            float* orow = out.data() + static_cast<size_t>(n) * packed.K;
            auto get_sc16 = [&](uint32_t g16) -> float {
                uint32_t word = qrow[g16 >> 1];
                uint16_t b = static_cast<uint16_t>((g16 & 1u) ? (word >> 16) : (word & 0xFFFFu));
                return bf16_to_f32(b);
            };
            for (uint32_t hb = 0; hb < nh; ++hb) {
                const uint8_t* ql = wlo + hb * 64u;
                const uint8_t* qh = whi + hb * 32u;
                const uint32_t base_k = hb * 128u;
                for (uint32_t l = 0; l < 32u; ++l) {
                    int q0 = static_cast<int>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q1 = static_cast<int>((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q2 = static_cast<int>(((ql[l] >> 4) & 0x0Fu) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q3 = static_cast<int>(((ql[l + 32u] >> 4) & 0x0Fu) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    auto apply = [&](uint32_t k, int q) {
                        float qf = bf16_to_f32(f32_to_bf16(static_cast<float>(q)));
                        orow[k] = bf16_to_f32(f32_to_bf16(qf * get_sc16(k / 16u)));
                    };
                    apply(base_k + l, q0);
                    apply(base_k + 32u + l, q1);
                    apply(base_k + 64u + l, q2);
                    apply(base_k + 96u + l, q3);
                }
            }
        }
        return out;
    }

    const uint32_t kb = packed.plane0_k_bytes();
    const bool sym2b = packed.has_sym_scale_2b();
    if (is_nvfp4_weight(packed.weight_bits, packed.sym_zp_bf16, packed.group_size)) {
        static constexpr int8_t kMxfp4[16] = {
            0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
        };
        for (uint32_t n = 0; n < packed.N; ++n) {
            const uint8_t* wrow = packed.weights.data() + static_cast<size_t>(n) * kb;
            const uint16_t* srow = packed.scale_bf16.data() + static_cast<size_t>(n) * ng;
            float* orow = out.data() + static_cast<size_t>(n) * packed.K;
            for (uint32_t g = 0; g < ng; ++g) {
                const float sc = bf16_to_f32(srow[g]);
                const uint8_t* qs = wrow + g * 8u;
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float dlo = bf16_to_f32(f32_to_bf16(static_cast<float>(kMxfp4[qs[i] & 0x0Fu])));
                    const float dhi = bf16_to_f32(f32_to_bf16(static_cast<float>(kMxfp4[(qs[i] >> 4) & 0x0Fu])));
                    orow[g * 16u + i] = bf16_to_f32(f32_to_bf16(dlo * sc));
                    orow[g * 16u + 8u + i] = bf16_to_f32(f32_to_bf16(dhi * sc));
                }
            }
        }
        return out;
    }
    if (is_mxfp4_weight(packed.weight_bits, packed.sym_zp_bf16)) {
        static constexpr int8_t kMxfp4[16] = {
            0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
        };
        const float zp = bf16_to_f32(kSymZpMxfp4);
        for (uint32_t n = 0; n < packed.N; ++n) {
            const uint8_t* wrow = packed.weights.data() + static_cast<size_t>(n) * kb;
            const uint16_t* srow = packed.scale_bf16.data() + static_cast<size_t>(n) * ng;
            float* orow = out.data() + static_cast<size_t>(n) * packed.K;
            for (uint32_t g = 0; g < ng; ++g) {
                const float sc = bf16_to_f32(srow[g]);
                const uint8_t* qs = wrow + g * 16u;
                for (uint32_t i = 0; i < 16u; ++i) {
                    const uint8_t qlo = static_cast<uint8_t>(static_cast<int>(kMxfp4[qs[i] & 0x0Fu]) + 12);
                    const uint8_t qhi = static_cast<uint8_t>(static_cast<int>(kMxfp4[(qs[i] >> 4) & 0x0Fu]) + 12);
                    const float dlo = bf16_to_f32(f32_to_bf16(static_cast<float>(qlo) - zp));
                    const float dhi = bf16_to_f32(f32_to_bf16(static_cast<float>(qhi) - zp));
                    orow[g * 32u + i] = bf16_to_f32(f32_to_bf16(dlo * sc));
                    orow[g * 32u + 16u + i] = bf16_to_f32(f32_to_bf16(dhi * sc));
                }
            }
        }
        return out;
    }
    for (uint32_t n = 0; n < packed.N; ++n) {
        const uint8_t* wrow = packed.weights.data() + static_cast<size_t>(n) * kb;
        const uint32_t* qrow = sym2b ? nullptr : (packed.scale_zp.data() + static_cast<size_t>(n) * ng);
        const uint16_t* srow = sym2b ? (packed.scale_bf16.data() + static_cast<size_t>(n) * ng) : nullptr;
        float* orow = out.data() + static_cast<size_t>(n) * packed.K;
        for (uint32_t g = 0; g < ng; ++g) {
            uint16_t zp_bf16 = sym2b ? packed.sym_zp_bf16 : static_cast<uint16_t>(qrow[g] & 0xFFFFu);
            uint16_t sc_bf16 = sym2b ? srow[g] : static_cast<uint16_t>((qrow[g] >> 16) & 0xFFFFu);
            float zp = bf16_to_f32(zp_bf16);
            float sc = bf16_to_f32(sc_bf16);
            for (uint32_t i = 0; i < packed.group_size; ++i) {
                uint32_t k = g * packed.group_size + i;
                float qval = 0.0f;
                if (packed.weight_bits == 4) {
                    uint8_t byte = wrow[k / 2];
                    uint8_t nib = (k & 1u) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
                    if (packed.weight_signed && (nib & 0x08u)) {
                        qval = static_cast<float>(static_cast<int>(nib) - 16);
                    } else {
                        qval = static_cast<float>(nib);
                    }
                } else {
                    uint8_t byte = wrow[k];
                    qval = packed.weight_signed
                               ? static_cast<float>(static_cast<int8_t>(byte))
                               : static_cast<float>(byte);
                }
                float diff = bf16_to_f32(f32_to_bf16(qval - zp));
                orow[k] = bf16_to_f32(f32_to_bf16(diff * sc));
            }
        }
    }
    return out;
}

} // namespace cv84x6
