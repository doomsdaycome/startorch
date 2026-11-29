#ifndef STARTORCH_DEVICE_TYPES_HPP_
#define STARTORCH_DEVICE_TYPES_HPP_

#include "startorch/scalar/types.hpp"

namespace startorch {

enum class SystemType : UnsignedInt8 {
  kUndefined = 0,

  kHost,
#if STARTORCH_ENABLE_CUDA_TOOLKIT
  kDevice,
#endif

  kOptionCount
};

enum class BridgeType : UnsignedInt8 {
  kUndefined = 0,

  kHostToHost,
#if STARTORCH_ENABLE_CUDA_TOOLKIT
  kHostToDevice,
  kDeviceToHost,
  kDeviceToDevice,
#endif

  kOptionCount
};

}  // namespace startorch

#endif  // !STARTORCH_DEVICE_TYPES_HPP_
