#include "allocation_fault.hpp"

#include <cstdlib>

thread_local std::size_t test_fw::fail_after = 0;

void* operator new(std::size_t size) {
    if (test_fw::fail_after && --test_fw::fail_after == 0) throw std::bad_alloc();
    if (void* ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc();
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
