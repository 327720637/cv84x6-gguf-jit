#include "cv84x6/gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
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
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::BF16:   return "BF16";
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
        case GgmlType::IQ4_XS: block_elems = 256; block_bytes = 136; return;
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
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_msg) *err_msg = "Failed to open GGUF file: " + path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 24) {
        ::close(fd);
        if (err_msg) *err_msg = "Invalid or too-small GGUF file: " + path;
        return false;
    }
    size_t fsz = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        ::close(fd);
        if (err_msg) *err_msg = "mmap failed for GGUF file: " + path;
        return false;
    }
    fd_ = fd;
    is_mmap_ = true;
    data_ = static_cast<const uint8_t*>(mapped);
    size_ = fsz;

    if (!parse_buffer(err_msg)) {
        close();
        return false;
    }
    return true;
}

bool GgufFile::open_memory(std::vector<uint8_t> buffer, std::string* err_msg) {
    close();
    if (buffer.size() < 24) {
        if (err_msg) *err_msg = "Buffer too small for GGUF header";
        return false;
    }
    owned_buf_ = std::move(buffer);
    is_mmap_ = false;
    data_ = owned_buf_.data();
    size_ = owned_buf_.size();
    if (!parse_buffer(err_msg)) {
        close();
        return false;
    }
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
    if (model_cfg_.is_qwen35() && !model_cfg_.has_mrope()) {
        model_cfg_.mrope_section[0] = 11;
        model_cfg_.mrope_section[1] = 11;
        model_cfg_.mrope_section[2] = 10;
        model_cfg_.mrope_interleaved = true;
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
        for (uint64_t d : info.shape) numel *= d;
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
        info.nbytes = (numel / bs) * ts;
        tensor_index_[info.name] = tensors_.size();
        tensors_.push_back(std::move(info));
    }

    data_start_ = align_up_sz(r.pos(), alignment_);
    for (auto& info : tensors_) {
        if (data_start_ + info.data_offset + info.nbytes > size_) {
            if (err_msg) *err_msg = "Tensor data out of file bounds: " + info.name;
            return false;
        }
        info.data = data_ + data_start_ + info.data_offset;
    }
    if (const auto* pe = find_tensor("v.position_embd.weight"); pe && !pe->shape.empty()) {
        vision_cfg_.num_position_embeddings = static_cast<uint32_t>(pe->shape[0]);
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
                for (size_t i = 0; i < 32; ++i) {
                    out[i] = f32_to_bf16(d * static_cast<float>(qs[i]));
                }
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
                for (size_t i = 0; i < 16; ++i) {
                    int lo = static_cast<int>(qs[i] & 0x0Fu) - 8;
                    int hi = static_cast<int>((qs[i] >> 4) & 0x0Fu) - 8;
                    out[i] = f32_to_bf16(d * static_cast<float>(lo));
                    out[16 + i] = f32_to_bf16(d * static_cast<float>(hi));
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

Dq2PackedWeight repack_q4_0_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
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
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32), 0);

    const uint16_t zp8 = f32_to_bf16(8.0f);
    const size_t nb = (static_cast<size_t>(N) * K) / 32;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 18;
        float d = f16_to_f32(read_u16_le(blk));
        out.scale_zp[b] = pack_dq2_scale_zp(f32_to_bf16(d), zp8);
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

Dq2PackedWeight repack_q8_0_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K) {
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
    out.scale_zp.resize(static_cast<size_t>(N) * (K / 32), 0);

    const uint16_t zp128 = f32_to_bf16(128.0f);
    const size_t nb = (static_cast<size_t>(N) * K) / 32;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 34;
        float d = f16_to_f32(read_u16_le(blk));
        out.scale_zp[b] = pack_dq2_scale_zp(f32_to_bf16(d), zp128);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        uint8_t* dst_w = out.weights.data() + b * 32;
        for (int i = 0; i < 32; ++i) {
            dst_w[i] = static_cast<uint8_t>(static_cast<int>(qs[i]) + 128);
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
        case GgmlType::Q5_K:
            return opts.compact_q5k ? repack_q5k_to_dq2_w5_g32(info.data, N, K)
                                    : repack_q5k_to_dq2_w8_g32(info.data, N, K);
        case GgmlType::Q6_K:
            return opts.compact_q6k ? repack_q6k_to_dq2_w6_g16(info.data, N, K)
                                    : repack_q6k_to_dq2_w8_g32(info.data, N, K);
        case GgmlType::Q4_0: return repack_q4_0_to_dq2_w4_g32(info.data, N, K);
        case GgmlType::Q4_1: return repack_q4_1_to_dq2_w4_g32(info.data, N, K);
        case GgmlType::Q8_0: return repack_q8_0_to_dq2_w8_g32(info.data, N, K);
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
    if (info.type == GgmlType::Q4_K || info.type == GgmlType::Q4_0 || info.type == GgmlType::Q4_1) {
        wbits = 4u;
    } else if (info.type == GgmlType::Q5_K && opts.compact_q5k) {
        wbits = 5u;
    } else if (info.type == GgmlType::Q6_K && opts.compact_q6k) {
        wbits = 6u;
    }

    Dq2PackedWeight out;
    out.N = N;
    out.K = K;
    out.group_size = 32;
    out.weight_bits = wbits;
    out.weight_signed = false;
    const size_t p0_kb = out.plane0_k_bytes();
    const size_t p1_kb = out.plane1_k_bytes();
    const size_t p1_off = out.plane1_byte_offset();
    const size_t ng = out.num_groups();
    out.weights.resize(static_cast<size_t>(N) * (p0_kb + p1_kb));
    out.scale_zp.resize(static_cast<size_t>(N) * ng);

    const uint32_t chunk = div_up(N, static_cast<uint32_t>(num_threads));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        uint32_t r0 = static_cast<uint32_t>(t) * chunk;
        uint32_t r1 = std::min(N, r0 + chunk);
        if (r0 >= r1) continue;
        threads.emplace_back([&, r0, r1]() {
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
            std::memcpy(out.scale_zp.data() + static_cast<size_t>(r0) * ng,
                        part.scale_zp.data(), part.scale_zp.size() * sizeof(uint32_t));
        });
    }
    for (auto& th : threads) th.join();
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
        const uint32_t nb = packed.K / 256u;
        for (uint32_t n = 0; n < packed.N; ++n) {
            const uint8_t* wlo = p0_base + static_cast<size_t>(n) * p0_kb;
            const uint8_t* whi = p1_base + static_cast<size_t>(n) * p1_kb;
            const uint32_t* qrow = packed.scale_zp.data() + static_cast<size_t>(n) * ng;
            float* orow = out.data() + static_cast<size_t>(n) * packed.K;
            for (uint32_t bk = 0; bk < nb; ++bk) {
                const uint8_t* qs = wlo + bk * 128u;
                const uint8_t* qh = whi + bk * 32u;
                for (int j = 0; j < 4; ++j) {
                    const uint32_t g0 = bk * 8u + static_cast<uint32_t>(2 * j);
                    const uint32_t g1 = g0 + 1u;
                    float zp0 = bf16_to_f32(static_cast<uint16_t>(qrow[g0] & 0xFFFFu));
                    float sc0 = bf16_to_f32(static_cast<uint16_t>((qrow[g0] >> 16) & 0xFFFFu));
                    float zp1 = bf16_to_f32(static_cast<uint16_t>(qrow[g1] & 0xFFFFu));
                    float sc1 = bf16_to_f32(static_cast<uint16_t>((qrow[g1] >> 16) & 0xFFFFu));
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
        return out;
    }

    if (packed.weight_bits == 6) {
        const size_t p0_kb = packed.plane0_k_bytes();
        const size_t p1_kb = packed.plane1_k_bytes();
        const uint8_t* p0_base = packed.weights.data();
        const uint8_t* p1_base = packed.weights.data() + packed.plane1_byte_offset();
        const uint32_t nb = packed.K / 256u;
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
            for (uint32_t bk = 0; bk < nb; ++bk) {
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint8_t* ql = wlo + bk * 128u + h * 64u;
                    const uint8_t* qh = whi + bk * 64u + h * 32u;
                    const uint32_t base_k = bk * 256u + h * 128u;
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
        }
        return out;
    }

    const uint32_t kb = packed.plane0_k_bytes();
    for (uint32_t n = 0; n < packed.N; ++n) {
        const uint8_t* wrow = packed.weights.data() + static_cast<size_t>(n) * kb;
        const uint32_t* qrow = packed.scale_zp.data() + static_cast<size_t>(n) * ng;
        float* orow = out.data() + static_cast<size_t>(n) * packed.K;
        for (uint32_t g = 0; g < ng; ++g) {
            uint16_t zp_bf16 = static_cast<uint16_t>(qrow[g] & 0xFFFFu);
            uint16_t sc_bf16 = static_cast<uint16_t>((qrow[g] >> 16) & 0xFFFFu);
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
