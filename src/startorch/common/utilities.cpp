#include "startorch/common/utilities.hpp"

#include <type_traits>

#include "startorch/scalar/dispatch.hpp"
#include "startorch/scalar/types.hpp"

namespace startorch {

UnsignedInt64 SizeOfScalarType(ScalarType scalar_type) {
  return STARTORCH_DISPATCH_SCALAR_TYPE(scalar_type, C, {
    if constexpr (std::is_same_v<C, Undefined>)
      return static_cast<UnsignedInt64>(0ul);
    else
      return SizeOfCPPType(C);
  });
}

}  // namespace startorch
