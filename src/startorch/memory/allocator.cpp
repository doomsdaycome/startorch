#include "startorch/memory/allocator.hpp"

#if STARTORCH_ENABLE_CUDA_TOOLKIT
#include <cuda_runtime_api.h>
#include <driver_types.h>
#endif

#include <new>

#include "startorch/memory/buffer.hpp"
#include "startorch/memory/types.hpp"
#include "startorch/scalar/types.hpp"

namespace startorch {

Allocator::Allocator()
    : buffer_(Buffer::GetUndefined()), offset_(0), aligned_size_(0) {}

Allocator::Allocator(UnsignedInt64 bytes, MemoryType memory_type)
    : Allocator() {
  if (bytes == 0 || memory_type == MemoryType::kUndefined ||
      memory_type == MemoryType::kOptionCount) {
    return;
  }

  Data data = nullptr;

  switch (memory_type) {
    case MemoryType::kHost:
      data = static_cast<Data>(new (std::nothrow) UnsignedInt8[bytes]);
      aligned_size_ = 64;
      break;

#if STARTORCH_ENABLE_CUDA_TOOLKIT
    case MemoryType::kDevice:
      if (cudaMalloc(&data, bytes) != cudaSuccess) data = nullptr;
      aligned_size_ = 256;
      break;

    case MemoryType::kPinned:
      if (cudaMallocHost(&data, bytes) != cudaSuccess) data = nullptr;
      aligned_size_ = 4096;
      break;

    case MemoryType::kUnified:
      if (cudaMallocManaged(&data, bytes) != cudaSuccess) data = nullptr;
      aligned_size_ = 256;
      break;
#endif

    default:
      break;
  }

  if (data == nullptr) {
    aligned_size_ = 0;

    return;
  }

  buffer_ = Buffer(data, bytes, memory_type);
}

Allocator::~Allocator() {
  if (!buffer_.IsUndefined()) {
    Data data = buffer_.GetData();

    switch (buffer_.GetMemoryType()) {
      case MemoryType::kHost:
        delete[] static_cast<UnsignedInt8*>(data);
        break;

#if STARTORCH_ENABLE_CUDA_TOOLKIT
      case MemoryType::kPinned:
        cudaFreeHost(data);
        break;

      case MemoryType::kDevice:
      case MemoryType::kUnified:
        cudaFree(data);
        break;
#endif

      default:
        break;
    }
  }
}

Allocator::operator bool() const {
  return !buffer_.IsUndefined() && aligned_size_ != 0;
}

Buffer& Allocator::GetBuffer() { return buffer_; }
const Buffer& Allocator::GetBuffer() const { return buffer_; }
std::uint64_t Allocator::GetOffset() const { return offset_; }
std::uint64_t Allocator::GetAlignedSize() const { return aligned_size_; }
MemoryType Allocator::GetMemoryType() const { return buffer_.GetMemoryType(); }

bool Allocator::IsUndefined() const { return !(*this); }

Buffer Allocator::NewBuffer(UnsignedInt64 bytes) {
  if (bytes == 0 || buffer_.IsUndefined()) {
    return Buffer::GetUndefined();
  }

  UnsignedInt64 aligned_bytes =
      (bytes + aligned_size_ - 1ul) & ~(aligned_size_ - 1ul);

  if (offset_ + aligned_bytes > buffer_.GetBytes()) {
    return Buffer::GetUndefined();
  }

  UnsignedInt8* data = static_cast<UnsignedInt8*>(buffer_.GetData());
  Data new_data = static_cast<Data>(data + offset_);

  offset_ += aligned_bytes;

  return Buffer(new_data, bytes, buffer_.GetMemoryType());
}

void Allocator::DeleteBuffer(Buffer& buffer) {
  if (buffer.IsUndefined() || buffer_.IsUndefined()) {
    return;
  }

  const UnsignedInt8* data =
      static_cast<const UnsignedInt8*>(buffer_.GetData());
  const UnsignedInt8* old_data =
      static_cast<const UnsignedInt8*>(buffer.GetData());

  if (old_data < data || old_data >= data + buffer_.GetBytes()) {
    return;
  }

  UnsignedInt64 current_offset = static_cast<UnsignedInt64>(old_data - data);
  UnsignedInt64 aligned_bytes =
      (buffer.GetBytes() + aligned_size_ - 1ul) & ~(aligned_size_ - 1ul);

  if (current_offset + aligned_bytes == offset_) {
    offset_ = current_offset;
  }
}

Allocator& Allocator::GetUndefined() {
  static Allocator undefined_allocator;
  return undefined_allocator;
}

}  // namespace startorch
