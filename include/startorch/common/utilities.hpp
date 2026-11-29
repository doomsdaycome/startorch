#ifndef STARTORCH_COMMON_UTILITIES_HPP_
#define STARTORCH_COMMON_UTILITIES_HPP_

#include "startorch/memory/buffer.hpp"
#include "startorch/memory/types.hpp"
#include "startorch/scalar/types.hpp"
#include "startorch/system/device.hpp"

#define SizeOfCPPType(C) sizeof(C)

namespace startorch {

UnsignedInt64 SizeOfScalarType(ScalarType scalar_type);
Buffer NewBuffer(UnsignedInt64 bytes, MemoryType memory_type, Device& device);
void DeleteBuffer(Buffer& buffer, Device& device);

}  // namespace startorch

#endif  // !STARTORCH_COMMON_UTILITIES_HPP_
