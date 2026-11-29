#include "startorch/memory/buffer.hpp"

#include "startorch/macros/scalar_dispatch.hpp"
#include "startorch/memory/types.hpp"
#include "startorch/scalar/types.hpp"

#define STARTORCH_DEF_BUFFER_GET_DATA(C) \
  template C* Buffer::GetData<C>();      \
  template const C* Buffer::GetData<C>() const;

namespace startorch {

Buffer::Buffer()
    : data_(nullptr), bytes_(0), memory_type_(MemoryType::kUndefined) {}

Buffer::Buffer(Data data, UnsignedInt64 bytes, MemoryType memory_type)
    : Buffer() {
  if (data == nullptr || bytes == 0 || memory_type == MemoryType::kUndefined ||
      memory_type == MemoryType::kOptionCount) {
    return;
  }

  data_ = data;
  bytes_ = bytes;
  memory_type_ = memory_type;
}

Buffer::operator bool() const {
  return data_ != nullptr && bytes_ != 0 &&
         memory_type_ != MemoryType::kUndefined &&
         memory_type_ != MemoryType::kOptionCount;
}

template <typename C>
C* Buffer::GetData() {
  return static_cast<C*>(data_);
}

template <typename C>
const C* Buffer::GetData() const {
  return static_cast<const C*>(data_);
}

STARTORCH_FORALL_CPP_TYPE(STARTORCH_DEF_BUFFER_GET_DATA)

void* Buffer::GetData() { return data_; }
const Data Buffer::GetData() const { return data_; }
std::uint64_t Buffer::GetBytes() const { return bytes_; }
MemoryType Buffer::GetMemoryType() const { return memory_type_; }

bool Buffer::IsUndefined() const { return !(*this); }

Buffer& Buffer::GetUndefined() {
  static Buffer undefined_buffer;
  return undefined_buffer;
}

}  // namespace startorch
