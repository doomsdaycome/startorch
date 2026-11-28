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

Allocator::Allocator(UnsignedInt64 bytes, MallocType type) : Allocator() {
  if (bytes == 0 || type == MallocType::kUndefined ||
      type == MallocType::kOptionCount) {
    return;
  }

  Data data = nullptr;

  switch (type) {
    case MallocType::kHost:
      data = static_cast<Data>(new (std::nothrow) UnsignedInt8[bytes]);
      aligned_size_ = 64;
      break;

#if STARTORCH_ENABLE_CUDA_TOOLKIT
    case MallocType::kDevice:
      if (cudaMalloc(&data, bytes) != cudaSuccess) data = nullptr;
      aligned_size_ = 256;
      break;

    case MallocType::kPinned:
      if (cudaMallocHost(&data, bytes) != cudaSuccess) data = nullptr;
      aligned_size_ = 4096;
      break;

    case MallocType::kUnified:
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

  buffer_ = Buffer(data, bytes, type);
}

Allocator::~Allocator() {
  if (buffer_.IsUndefined()) {
    return;
  }

  Data data = buffer_.GetData();

  switch (buffer_.GetMallocType()) {
    case MallocType::kHost:
      delete[] static_cast<UnsignedInt8*>(data);
      break;

#if STARTORCH_ENABLE_CUDA_TOOLKIT
    case MallocType::kPinned:
      cudaFreeHost(data);
      break;

    case MallocType::kDevice:
    case MallocType::kUnified:
      cudaFree(data);
      break;
#endif

    default:
      break;
  }
}

Allocator::operator bool() const {
  return !buffer_.IsUndefined() && aligned_size_ != 0;
}

Buffer& Allocator::GetBuffer() { return buffer_; }
const Buffer& Allocator::GetBuffer() const { return buffer_; }
std::uint64_t Allocator::GetOffset() const { return offset_; }
std::uint64_t Allocator::GetAlignedSize() const { return aligned_size_; }
MallocType Allocator::GetType() const { return buffer_.GetMallocType(); }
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

  return Buffer(new_data, bytes, buffer_.GetMallocType());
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
  static Allocator null_instance;
  return null_instance;
}

}  // namespace startorch
