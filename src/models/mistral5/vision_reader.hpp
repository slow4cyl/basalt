// src/models/mistral5/vision_reader.hpp - bounded reads from the open model during an image encode.
#pragma once

#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace basalt::models::mistral5 {

// Keep the file cache available to experts. A file system that declines direct I/O, or a short
// aligned read at the end of the pack, can use the original descriptor for the remaining bytes.
class VisionReader {
public:
    explicit VisionReader(int fd) : fd_(fd), direct_(platform::open_unbuffered(fd)) {
        if (direct_ >= 0) scratch_ = (uint8_t*) platform::alloc_aligned(kChunk, kAlign);
    }
    ~VisionReader() {
        if (direct_ >= 0) platform::close_fd(direct_);
        platform::free_aligned(scratch_);
    }
    VisionReader(const VisionReader&) = delete;
    VisionReader& operator=(const VisionReader&) = delete;

    bool read(uint8_t* dst, uint64_t bytes, uint64_t off) {
        if (bytes > std::numeric_limits<uint64_t>::max() - off) return false;
        // Aligned tensors can go straight into the reusable upload bank. Never round a read
        // into adjacent live data. On a rejected or short direct read, retry that same range
        // via scratch, even if the kernel already filled part of the destination.
        if (direct_ >= 0 && off % kAlign == 0 && reinterpret_cast<uintptr_t>(dst) % kAlign == 0) {
            while (bytes >= kAlign) {
                const uint64_t n = std::min(bytes - bytes % kAlign, kDirect);
                if (platform::pread(direct_, dst, n, off) != (int64_t) n) break;
                dst += n;
                off += n;
                bytes -= n;
            }
        }
        while (scratch_ && bytes > 0) {
            const uint64_t skip = off % kAlign;
            const uint64_t n = std::min(bytes, kChunk - skip);
            const uint64_t aligned = (skip + n + kAlign - 1) / kAlign * kAlign;
            if (platform::pread(direct_, scratch_, aligned, off - skip) < (int64_t) (skip + n)) break;
            std::memcpy(dst, scratch_ + skip, n);
            dst += n;
            off += n;
            bytes -= n;
        }
        return bytes == 0 || platform::pread_all(fd_, dst, bytes, off);
    }

private:
    static constexpr uint64_t kAlign = 4096, kChunk = 4ull << 20, kDirect = 128ull << 20;
    int fd_, direct_;
    uint8_t* scratch_ = nullptr;
};

}  // namespace basalt::models::mistral5
