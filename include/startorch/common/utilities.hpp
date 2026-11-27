#ifndef STARTORCH_COMMON_UTILITIES_HPP_
#define STARTORCH_COMMON_UTILITIES_HPP_

#include "startorch/scalar/types.hpp"

#define SizeOfCPPType(C) sizeof(C)

namespace startorch {

UnsignedInt64 SizeOfScalarType(ScalarType scalar_type);

}

#endif  // !STARTORCH_COMMON_UTILITIES_HPP_
