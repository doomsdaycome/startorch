#include "startorch/memory/buffer.hpp"

#include "startorch/macros/scalar_dispatch.hpp"
#include "startorch/memory/types.hpp"
#include "startorch/scalar/types.hpp"

#define STARTORCH_DEF_BUFFER_GET_DATA(C) \
  template C* Buffer::GetData<C>();      \
  template const C* Buffer::GetData<C>() const;

namespace startorch {

Buffer::Buffer()
    : data_(nullptr), bytes_(0), malloc_type_(MallocType::kUndefined) {}

Buffer::Buffer(Data data, UnsignedInt64 bytes, MallocType malloc_type)
    : Buffer() {
  if (data == nullptr || bytes == 0 || malloc_type == MallocType::kUndefined ||
      malloc_type == MallocType::kOptionCount) {
    return;
  }

  data_ = data;
  bytes_ = bytes;
  malloc_type_ = malloc_type;
}

Buffer::operator bool() const {
  return data_ != nullptr && bytes_ != 0 &&
         malloc_type_ != MallocType::kUndefined &&
         malloc_type_ != MallocType::kOptionCount;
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
MallocType Buffer::GetMallocType() const { return malloc_type_; }
bool Buffer::IsUndefined() const { return !(*this); }

Buffer& Buffer::GetUndefined() {
  static Buffer undefined_buffer;
  return undefined_buffer;
}

}  // namespace startorch
