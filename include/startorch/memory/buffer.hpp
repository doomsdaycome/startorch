#ifndef STARTORCH_MEMORY_BUFFER_HPP_
#define STARTORCH_MEMORY_BUFFER_HPP_

#include "startorch/memory/types.hpp"
#include "startorch/scalar/types.hpp"

namespace startorch {

class Buffer {
 public:
  Buffer();
  Buffer(Buffer&& other) = default;
  Buffer(const Buffer& other) = default;
  Buffer(Data data, UnsignedInt64 bytes, MallocType malloc_type);

  ~Buffer() = default;

  Buffer& operator=(Buffer&& other) = default;
  Buffer& operator=(const Buffer& other) = default;

  explicit operator bool() const;

  template <typename C>
  C* GetData();
  template <typename C>
  const C* GetData() const;

  Data GetData();
  const Data GetData() const;
  UnsignedInt64 GetBytes() const;
  MallocType GetMallocType() const;

  bool IsUndefined() const;

  static Buffer& GetUndefined();

 private:
  Data data_;
  UnsignedInt64 bytes_;
  MallocType malloc_type_;
};

}  // namespace startorch

#endif  // !STARTORCH_MEMORY_BUFFER_HPP_
