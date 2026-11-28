#ifndef STARTORCH_MEMORY_TYPES_HPP_
#define STARTORCH_MEMORY_TYPES_HPP_

#include "startorch/scalar/types.hpp"

namespace startorch {

using Data = void*;

enum class MemoryType : UnsignedInt8 {
  kUndefined = 0,

  kHost,

#if STARTORCH_ENABLE_CUDA_TOOLKIT
  kDevice,
  kPinned,
  kUnified,
#endif

  kOptionCount
};

}  // namespace startorch

#endif  // !STARTORCH_MEMORY_TYPES_HPP_
