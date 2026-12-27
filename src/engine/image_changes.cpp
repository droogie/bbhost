#include "engine/image_changes.h"

#include "core/elf.h"
#include "core/legacy_cpu.h"
#include "core/memory.h"
#include "engine/addr.h"
#include "log.h"

#include <algorithm>
#include <cstring>

void ImageChanges::note(const ElfImage& image, std::uint64_t at, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(guest_ptr(image.mem, at));
    places_.push_back({at, std::vector<std::uint8_t>(p, p + n)});
}

std::size_t ImageChanges::undo(ElfImage* image) {
    GuestMemory& mem = image->mem;
    const std::size_t count = places_.size();
    for (; !places_.empty(); places_.pop_back()) {
        const std::uint64_t at = places_.back().at;
        const std::vector<std::uint8_t>& bytes = places_.back().bytes;
        const std::uint64_t lo = at & ~0xfffull, hi = (at + bytes.size() + 0xfff) & ~0xfffull;
        const bool code = std::any_of(image->segments.begin(), image->segments.end(), [&](const ElfSegment& s) {
            return (s.flags & 1) && at < mem.slide + s.va + s.memsz && at + bytes.size() > mem.slide + s.va;
        });
        if (!(code ? guest_protect_rwx(&mem, lo, hi - lo) : guest_protect_rw(&mem, lo, hi - lo))) {
            host_log("image: 0x%llx cannot be written; it stays changed", static_cast<unsigned long long>(at - mem.slide + kPreferredGuestSlide));
            continue;
        }
        std::memcpy(guest_ptr(mem, at), bytes.data(), bytes.size());
        if (code) {
            guest_protect_rx(&mem, lo, hi - lo);
            legacy_cpu_back(at, bytes.size());
        }
    }
    return count;
}
