#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace cv84x6 {

// Endian-safe, zero-UB little-endian bitfield writer/reader for CV84X6 hardware descriptors.
// Unlike C/C++ bitfield structs (and Python ctypes), this handles arbitrary bit widths
// straddling 32/64-bit boundaries identically on x86_64 and aarch64.
template <size_t NBytes>
class BitWriter {
public:
    static constexpr size_t kBytes = NBytes;
    static constexpr size_t kBits = NBytes * 8;

    BitWriter() { bytes_.fill(0); }

    template <size_t BitOffset, size_t BitWidth>
    void set(uint64_t value) {
        static_assert(BitWidth >= 1 && BitWidth <= 64, "Invalid bit width");
        static_assert(BitOffset + BitWidth <= kBits, "Bitfield exceeds descriptor size");
        set_runtime(BitOffset, BitWidth, value);
    }

    void set_runtime(size_t bit_offset, size_t bit_width, uint64_t value) {
        assert(bit_width >= 1 && bit_width <= 64);
        assert(bit_offset + bit_width <= kBits);
        if (bit_width < 64) {
            value &= (uint64_t{1} << bit_width) - 1;
        }
        size_t remaining = bit_width;
        size_t pos = bit_offset;
        while (remaining > 0) {
            size_t byte_idx = pos / 8;
            size_t bit_in_byte = pos % 8;
            size_t chunk = 8 - bit_in_byte;
            if (chunk > remaining) chunk = remaining;
            uint8_t mask = static_cast<uint8_t>(((1u << chunk) - 1u) << bit_in_byte);
            uint8_t bits = static_cast<uint8_t>((value & ((1u << chunk) - 1u)) << bit_in_byte);
            bytes_[byte_idx] = static_cast<uint8_t>((bytes_[byte_idx] & ~mask) | bits);
            value >>= chunk;
            pos += chunk;
            remaining -= chunk;
        }
    }

    const std::array<uint8_t, NBytes>& bytes() const { return bytes_; }
    std::array<uint8_t, NBytes>& bytes() { return bytes_; }
    const uint8_t* data() const { return bytes_.data(); }

private:
    std::array<uint8_t, NBytes> bytes_;
};

inline uint64_t read_bits(const uint8_t* buf, size_t buf_bytes, size_t bit_offset, size_t bit_width) {
    assert(bit_width >= 1 && bit_width <= 64);
    assert(bit_offset + bit_width <= buf_bytes * 8);
    (void)buf_bytes;
    uint64_t result = 0;
    size_t written = 0;
    size_t pos = bit_offset;
    size_t remaining = bit_width;
    while (remaining > 0) {
        size_t byte_idx = pos / 8;
        size_t bit_in_byte = pos % 8;
        size_t chunk = 8 - bit_in_byte;
        if (chunk > remaining) chunk = remaining;
        uint8_t mask = static_cast<uint8_t>((1u << chunk) - 1u);
        uint64_t bits = static_cast<uint64_t>((buf[byte_idx] >> bit_in_byte) & mask);
        result |= (bits << written);
        pos += chunk;
        written += chunk;
        remaining -= chunk;
    }
    return result;
}

inline void write_bits(uint8_t* buf, size_t buf_bytes, size_t bit_offset, size_t bit_width, uint64_t value) {
    assert(bit_width >= 1 && bit_width <= 64);
    assert(bit_offset + bit_width <= buf_bytes * 8);
    (void)buf_bytes;
    if (bit_width < 64) {
        value &= (uint64_t{1} << bit_width) - 1;
    }
    size_t remaining = bit_width;
    size_t pos = bit_offset;
    while (remaining > 0) {
        size_t byte_idx = pos / 8;
        size_t bit_in_byte = pos % 8;
        size_t chunk = 8 - bit_in_byte;
        if (chunk > remaining) chunk = remaining;
        uint8_t mask = static_cast<uint8_t>(((1u << chunk) - 1u) << bit_in_byte);
        uint8_t bits = static_cast<uint8_t>((value & ((1u << chunk) - 1u)) << bit_in_byte);
        buf[byte_idx] = static_cast<uint8_t>((buf[byte_idx] & ~mask) | bits);
        value >>= chunk;
        pos += chunk;
        remaining -= chunk;
    }
}

} // namespace cv84x6
