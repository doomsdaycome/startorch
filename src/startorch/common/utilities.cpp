#include "startorch/common/utilities.hpp"

#include <type_traits>

#include "startorch/memory/buffer.hpp"
#include "startorch/memory/types.hpp"
#include "startorch/scalar/dispatch.hpp"
#include "startorch/scalar/types.hpp"

namespace startorch {

UnsignedInt64 SizeOfScalarType(ScalarType scalar_type) {
  return STARTORCH_DISPATCH_SCALAR_TYPE(scalar_type, C, {
    if constexpr (std::is_same_v<C, Undefined>) {
      return static_cast<UnsignedInt64>(0ul);
    } else {
      return SizeOfCPPType(C);
    }
  });
}

Buffer NewBuffer(UnsignedInt64 bytes, MemoryType memory_type, Device& device) {
  if (bytes == 0 || memory_type == MemoryType::kUndefined ||
      device.IsUndefined()) {
    return Buffer::GetUndefined();
  }

  switch (memory_type) {}
}

void DeleteBuffer(Buffer& buffer, Device& device);

}  // namespace startorch
