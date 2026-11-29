#ifndef STARTORCH_SYSTEM_DEVICE_HPP_
#define STARTORCH_SYSTEM_DEVICE_HPP_

#include "startorch/scalar/types.hpp"
#include "startorch/system/memory.hpp"
#include "startorch/system/types.hpp"

namespace startorch {

class Device {
 public:
  Device();
  Device(Device&& other) noexcept = delete;
  Device(const Device& other) = delete;
  Device(UnsignedInt64 index, UnsignedInt64 default_bytes
#if STARTORCH_ENABLE_CUDA_TOOLKIT
         ,
         UnsignedInt64 virtual_bytes
#endif
         ,
         SystemType system_type);

  ~Device();

  Device& operator=(Device&& other) noexcept = delete;
  Device& operator=(const Device& other) = delete;

  explicit operator bool() const;

  Int64 GetIndex() const;
  Memory& GetMemory();
  const Memory& GetMemory() const;
  SystemType GetSystemType() const;

  bool IsUndefined() const;

  static Device& GetUndefined();

 private:
  Int64 index_;
  Memory* memory_data_;
};

}  // namespace startorch

#endif  // !STARTORCH_SYSTEM_DEVICE_HPP_
