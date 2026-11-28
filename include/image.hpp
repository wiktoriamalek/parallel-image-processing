#pragma once

#include <cstdlib>
#include <limits>
#include <new>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef __APPLE__
#include <mach/mach.h>
#include <unistd.h>
#endif

inline std::size_t imagePageSize() {
#ifdef __APPLE__
    static const auto size = static_cast<std::size_t>(getpagesize());
    return size;
#else
    return 4096;
#endif
}

inline std::size_t imageAllocationSize(std::size_t bytes) {
    const auto page = imagePageSize();
    if (bytes > std::numeric_limits<std::size_t>::max() - page + 1) throw std::bad_alloc();
    return (bytes + page - 1) / page * page;
}

struct ImageAllocation {
    void* address = nullptr;
    std::size_t bytes;

    explicit ImageAllocation(std::size_t bytes) : bytes(bytes) {
#ifdef __APPLE__
        vm_address_t value = 0;
        if (vm_allocate(mach_task_self(), &value, bytes, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) throw std::bad_alloc();
        address = reinterpret_cast<void*>(value);
#else
        if (posix_memalign(&address, imagePageSize(), bytes) != 0) throw std::bad_alloc();
#endif
    }

    ~ImageAllocation() {
#ifdef __APPLE__
        vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(address), bytes);
#else
        std::free(address);
#endif
    }

    ImageAllocation(const ImageAllocation&) = delete;
    ImageAllocation& operator=(const ImageAllocation&) = delete;
};

struct ImageAllocations {
    std::mutex mutex;
    std::map<const void*, std::shared_ptr<ImageAllocation>> values;
    std::multimap<std::size_t, std::shared_ptr<ImageAllocation>> unused;
    std::size_t unusedBytes = 0;
};

inline constexpr std::size_t imageUnusedLimit = std::size_t(512) << 20;

inline ImageAllocations& imageAllocations() {
    static ImageAllocations allocations;
    return allocations;
}

inline std::shared_ptr<ImageAllocation> imageMemoryOwner(const void* address) {
    auto& allocations = imageAllocations();
    std::lock_guard<std::mutex> guard(allocations.mutex);
    return allocations.values.at(address);
}

template<class T>
struct ImageAllocator {
    using value_type = T;
    using is_always_equal = std::true_type;

    ImageAllocator() = default;
    template<class U> ImageAllocator(const ImageAllocator<U>&) noexcept {}

    T* allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_alloc();
        const auto bytes = imageAllocationSize(count * sizeof(T));
        if (bytes == 0) return nullptr;
        auto& allocations = imageAllocations();
        std::shared_ptr<ImageAllocation> owner;
        {
            std::lock_guard<std::mutex> guard(allocations.mutex);
            auto unused = allocations.unused.find(bytes);
            if (unused != allocations.unused.end()) {
                owner = std::move(unused->second);
                allocations.unused.erase(unused);
                allocations.unusedBytes -= bytes;
            }
        }
        if (!owner) owner = std::make_shared<ImageAllocation>(bytes);
        auto* address = static_cast<T*>(owner->address);
        std::lock_guard<std::mutex> guard(allocations.mutex);
        allocations.values.emplace(address, std::move(owner));
        return address;
    }

    void deallocate(T* address, std::size_t) noexcept {
        auto& allocations = imageAllocations();
        std::shared_ptr<ImageAllocation> owner;
        std::lock_guard<std::mutex> guard(allocations.mutex);
        auto found = allocations.values.find(address);
        if (found == allocations.values.end()) return;
        owner = std::move(found->second);
        allocations.values.erase(found);
        const auto bytes = owner->bytes;
        if (owner.use_count() != 1 || allocations.unusedBytes + bytes > imageUnusedLimit) return;
        try {
            allocations.unused.emplace(bytes, owner);
            allocations.unusedBytes += bytes;
        } catch (...) {
        }
    }
};

template<class T, class U>
bool operator==(const ImageAllocator<T>&, const ImageAllocator<U>&) noexcept { return true; }

template<class T, class U>
bool operator!=(const ImageAllocator<T>&, const ImageAllocator<U>&) noexcept { return false; }

using ImagePixels = std::vector<unsigned char, ImageAllocator<unsigned char>>;

struct Image {
    int width = 0;
    int height = 0;
    ImagePixels pixels;

    Image() = default;
    Image(int width, int height, ImagePixels pixels) : width(width), height(height), pixels(std::move(pixels)) {}
    template<class Allocator>
    Image(int width, int height, const std::vector<unsigned char, Allocator>& pixels)
        : width(width), height(height), pixels(pixels.begin(), pixels.end()) {}
};


