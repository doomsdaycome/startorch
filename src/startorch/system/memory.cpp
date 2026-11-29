#include "startorch/system/memory.hpp"

#include <new>

#include "startorch/memory/allocator.hpp"
#include "startorch/memory/types.hpp"
#include "startorch/scalar/types.hpp"
#include "startorch/system/types.hpp"

namespace startorch {

Memory::Memory()
    : default_allocator_data_(nullptr),
#if STARTORCH_ENABLE_CUDA_TOOLKIT
      virtual_allocator_data_(nullptr),
#endif
      system_type_(SystemType::kUndefined) {
}

Memory::Memory(UnsignedInt64 default_bytes
#if STARTORCH_ENABLE_CUDA_TOOLKIT
               ,
               UnsignedInt64 virtual_bytes
#endif
               ,
               SystemType system_type)

    : Memory() {
  if ((default_bytes == 0
#if STARTORCH_ENABLE_CUDA_TOOLKIT
       && virtual_bytes == 0
#endif
       ) ||
      system_type == SystemType::kUndefined ||
      system_type == SystemType::kOptionCount) {
    return;
  }

  if (default_bytes != 0) {
    switch (system_type) {
      case SystemType::kHost:
        default_allocator_data_ =
            new (std::nothrow) Allocator(default_bytes, MemoryType::kHost);
        break;

#if STARTORCH_ENABLE_CUDA_TOOLKIT
      case SystemType::kDevice:
        default_allocator_data_ =
            new (std::nothrow) Allocator(default_bytes, MemoryType::kDevice);
        break;
#endif

      default:
        break;
    }
  }

#if STARTORCH_ENABLE_CUDA_TOOLKIT
  if (virtual_bytes != 0) {
    switch (system_type) {
      case SystemType::kHost:
        virtual_allocator_data_ =
            new (std::nothrow) Allocator(virtual_bytes, MemoryType::kPinned);
        break;

      case SystemType::kDevice:
        virtual_allocator_data_ =
            new (std::nothrow) Allocator(virtual_bytes, MemoryType::kUnified);
        break;

      default:
        break;
    }
  }
#endif

  if (default_allocator_data_ == nullptr
#if STARTORCH_ENABLE_CUDA_TOOLKIT
      || virtual_allocator_data_ == nullptr
#endif
  ) {
    return;
  }

  system_type_ = system_type;
}

Memory::~Memory() {
  if (default_allocator_data_ != nullptr) {
    delete default_allocator_data_;
  }

#if STARTORCH_ENABLE_CUDA_TOOLKIT
  if (virtual_allocator_data_ != nullptr) {
    delete virtual_allocator_data_;
  }
#endif
}

Memory::operator bool() const {
  return ((default_allocator_data_ != nullptr &&
           !default_allocator_data_->IsUndefined())
#if STARTORCH_ENABLE_CUDA_TOOLKIT
          || (virtual_allocator_data_ != nullptr &&
              !virtual_allocator_data_->IsUndefined())
#endif
              ) &&
         system_type_ != SystemType::kUndefined &&
         system_type_ != SystemType::kOptionCount;
}

Allocator& Memory::GetDefaultAllocator() {
  if (default_allocator_data_ == nullptr) {
    return Allocator::GetUndefined();
  }

  return *default_allocator_data_;
}

const Allocator& Memory::GetDefaultAllocator() const {
  if (default_allocator_data_ == nullptr) {
    return Allocator::GetUndefined();
  }

  return *default_allocator_data_;
}

#if STARTORCH_ENABLE_CUDA_TOOLKIT
Allocator& Memory::GetVirtualAllocator() {
  if (virtual_allocator_data_ == nullptr) {
    return Allocator::GetUndefined();
  }

  return *virtual_allocator_data_;
}

const Allocator& Memory::GetVirtualAllocator() const {
  if (virtual_allocator_data_ == nullptr) {
    return Allocator::GetUndefined();
  }

  return *virtual_allocator_data_;
}
#endif

SystemType Memory::GetSystemType() const { return system_type_; }

bool Memory::IsUndefined() const { return !(*this); }

Memory& Memory::GetUndefined() {
  static Memory undefined_memory;
  return undefined_memory;
}

}  // namespace startorch
