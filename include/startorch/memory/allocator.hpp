#ifndef STARTORCH_MEMORY_ALLOCATOR_HPP_
#define STARTORCH_MEMORY_ALLOCATOR_HPP_

#include "startorch/memory/buffer.hpp"
#include "startorch/scalar/types.hpp"

namespace startorch {

class Allocator {
 public:
  Allocator();
  Allocator(Allocator&& other) noexcept = delete;
  Allocator(const Allocator& other) = delete;
  Allocator(UnsignedInt64 bytes, MemoryType memory_type);

  ~Allocator();

  Allocator& operator=(Allocator&& other) noexcept = delete;
  Allocator& operator=(const Allocator& other) = delete;

  explicit operator bool() const;

  Buffer& GetBuffer();
  const Buffer& GetBuffer() const;
  UnsignedInt64 GetOffset() const;
  UnsignedInt64 GetAlignedSize() const;
  MemoryType GetMemoryType() const;

  bool IsUndefined() const;

  Buffer NewBuffer(std::uint64_t bytes);
  void DeleteBuffer(Buffer& buffer);

  static Allocator& GetUndefined();

 private:
  Buffer buffer_;
  UnsignedInt64 offset_;
  UnsignedInt64 aligned_size_;
};

}  // namespace startorch

#endif  // !STARTORCH_MEMORY_ALLOCATOR_HPP_
