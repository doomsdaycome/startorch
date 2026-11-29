#include "startorch/system/device.hpp"

#include <new>

#include "startorch/scalar/types.hpp"
#include "startorch/system/memory.hpp"
#include "startorch/system/types.hpp"

namespace startorch {

Device::Device() : index_(-1), memory_data_(nullptr) {}

Device::Device(UnsignedInt64 index, UnsignedInt64 default_bytes
#if STARTORCH_ENABLE_CUDA_TOOLKIT
               ,
               UnsignedInt64 virtual_bytes
#endif
               ,
               SystemType system_type)
    : Device() {
  if (index == -1 ||
      (default_bytes == 0
#if STARTORCH_ENABLE_CUDA_TOOLKIT
       && virtual_bytes == 0
#endif
       ) ||
      system_type == SystemType::kUndefined ||
      system_type == SystemType::kOptionCount) {
    return;
  }

  memory_data_ = new (std::nothrow) Memory(default_bytes
#if STARTORCH_ENABLE_CUDA_TOOLKIT
                                           ,
                                           virtual_bytes
#endif
                                           ,
                                           system_type);

  if (memory_data_ == nullptr) {
    return;
  }

  index_ = index;
}

Device::~Device() {
  if (memory_data_ != nullptr) {
    delete memory_data_;
  }
}

Device::operator bool() const {
  return memory_data_ != nullptr && !memory_data_->IsUndefined();
}

Int64 Device::GetIndex() const { return index_; }

Memory& Device::GetMemory() {
  if (memory_data_ == nullptr) {
    return Memory::GetUndefined();
  }

  return *memory_data_;
}

const Memory& Device::GetMemory() const {
  if (memory_data_ == nullptr) {
    return Memory::GetUndefined();
  }

  return *memory_data_;
}

SystemType Device::GetSystemType() const {
  if (memory_data_ == nullptr) {
    return SystemType::kUndefined;
  }

  return memory_data_->GetSystemType();
}

bool Device::IsUndefined() const { return !(*this); }

Device& Device::GetUndefined() {
  static Device undefined_device;
  return undefined_device;
}

}  // namespace startorch
