#ifndef STARTORCH_SYSTEM_MEMORY_HPP_
#define STARTORCH_SYSTEM_MEMORY_HPP_

#include "startorch/memory/allocator.hpp"
#include "startorch/scalar/types.hpp"
#include "startorch/system/types.hpp"

namespace startorch {

class Memory {
 public:
  Memory();
  Memory(Memory&& other) noexcept = delete;
  Memory(const Memory& other) = delete;
  Memory(UnsignedInt64 default_bytes
#if STARTORCH_ENABLE_CUDA_TOOLKIT
         ,
         UnsignedInt64 virtual_bytes
#endif
         ,
         SystemType system_type);

  ~Memory();

  Memory& operator=(Memory&& other) noexcept = delete;
  Memory& operator=(const Memory& other) = delete;

  explicit operator bool() const;

  Allocator& GetDefaultAllocator();
  const Allocator& GetDefaultAllocator() const;
#if STARTORCH_ENABLE_CUDA_TOOLKIT
  Allocator& GetVirtualAllocator();
  const Allocator& GetVirtualAllocator() const;
#endif
  SystemType GetSystemType() const;

  bool IsUndefined() const;

  static Memory& GetUndefined();

 private:
  Allocator* default_allocator_data_;
#if STARTORCH_ENABLE_CUDA_TOOLKIT
  Allocator* virtual_allocator_data_;
#endif
  SystemType system_type_;
};

}  // namespace startorch

#endif  // !STARTORCH_SYSTEM_MEMORY_HPP_
