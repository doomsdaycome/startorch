#include <gtest/gtest.h>

#include <array>

#include "startorch/common/literals.hpp"
#include "startorch/common/utilities.hpp"
#include "startorch/memory/allocator.hpp"
#include "startorch/memory/buffer.hpp"
#include "startorch/memory/types.hpp"
#include "startorch/scalar/types.hpp"

namespace startorch {
namespace {

struct MallocCase {
  MemoryType type;
  UnsignedInt64 alignment;
};

constexpr auto kMallocCases = [] {
#if STARTORCH_ENABLE_CUDA_TOOLKIT
  return std::array{
      MallocCase{MemoryType::kHost, 64},
      MallocCase{MemoryType::kPinned, 4096},
      MallocCase{MemoryType::kDevice, 256},
      MallocCase{MemoryType::kUnified, 256},
  };
#else
  return std::array{
      MallocCase{MemoryType::kHost, 64},
  };
#endif
}();

constexpr UnsignedInt64 AlignUp(UnsignedInt64 size, UnsignedInt64 alignment) {
  return (size + alignment - 1) / alignment * alignment;
}

// Buffer tests

template <typename T>
void TestBufferConstructor() {
  T value{};

  Buffer b0;
  EXPECT_EQ(b0.GetData(), nullptr);
  EXPECT_EQ(b0.GetBytes(), 0);
  EXPECT_EQ(b0.GetMemoryType(), MemoryType::kUndefined);

  for (const auto& test : kMallocCases) {
    Buffer b(&value, SizeOfCPPType(T), test.type);

    EXPECT_EQ(b.GetData(), &value);
    EXPECT_EQ(b.GetBytes(), SizeOfCPPType(T));
    EXPECT_EQ(b.GetMemoryType(), test.type);

    Buffer b_null(nullptr, SizeOfCPPType(T), test.type);
    EXPECT_EQ(b_null.GetData(), nullptr);
    EXPECT_EQ(b_null.GetBytes(), 0);
    EXPECT_EQ(b_null.GetMemoryType(), MemoryType::kUndefined);

    Buffer b_zero(&value, 0, test.type);
    EXPECT_EQ(b_zero.GetData(), nullptr);
    EXPECT_EQ(b_zero.GetBytes(), 0);
    EXPECT_EQ(b_zero.GetMemoryType(), MemoryType::kUndefined);
  }

  Buffer b_undefined(&value, SizeOfCPPType(T), MemoryType::kUndefined);
  Buffer b_invalid(&value, SizeOfCPPType(T), MemoryType::kOptionCount);

  EXPECT_TRUE(b_undefined.IsUndefined());
  EXPECT_TRUE(b_invalid.IsUndefined());
}

template <typename T>
void TestBufferOperatorBool() {
  T value{};

  Buffer b0;

  EXPECT_FALSE(static_cast<bool>(b0));
  EXPECT_TRUE(!b0);

  for (const auto& test : kMallocCases) {
    Buffer b(&value, SizeOfCPPType(T), test.type);

    EXPECT_TRUE(static_cast<bool>(b));
    EXPECT_FALSE(!b);

    Buffer b_null(nullptr, SizeOfCPPType(T), test.type);
    Buffer b_zero(&value, 0, test.type);

    EXPECT_FALSE(static_cast<bool>(b_null));
    EXPECT_FALSE(static_cast<bool>(b_zero));
  }
}

template <typename T>
void TestBufferGetData() {
  T v0 = static_cast<T>(7);
  T v1 = static_cast<T>(9);

  for (const auto& test : kMallocCases) {
    Buffer b0(&v0, SizeOfCPPType(T), test.type);
    const Buffer b1(&v1, SizeOfCPPType(T), test.type);

    EXPECT_EQ(*b0.GetData<T>(), v0);
    EXPECT_EQ(*b1.GetData<T>(), v1);
  }
}

template <typename T>
void TestBufferGetBytes() {
  T value{};

  for (const auto& test : kMallocCases) {
    Buffer b(&value, SizeOfCPPType(T), test.type);

    EXPECT_EQ(b.GetBytes(), SizeOfCPPType(T));
  }
}

template <typename T>
void TestBufferGetMemoryType() {
  T value{};

  for (const auto& test : kMallocCases) {
    Buffer b(&value, SizeOfCPPType(T), test.type);

    EXPECT_EQ(b.GetMemoryType(), test.type);
  }
}

template <typename T>
void TestBufferIsUndefined() {
  T value{};

  Buffer b0;
  EXPECT_TRUE(b0.IsUndefined());

  for (const auto& test : kMallocCases) {
    Buffer b(&value, SizeOfCPPType(T), test.type);
    Buffer b_null(nullptr, SizeOfCPPType(T), test.type);
    Buffer b_zero(&value, 0, test.type);

    EXPECT_FALSE(b.IsUndefined());
    EXPECT_TRUE(b_null.IsUndefined());
    EXPECT_TRUE(b_zero.IsUndefined());
  }

  Buffer b_undefined(&value, SizeOfCPPType(T), MemoryType::kUndefined);
  Buffer b_invalid(&value, SizeOfCPPType(T), MemoryType::kOptionCount);

  EXPECT_TRUE(b_undefined.IsUndefined());
  EXPECT_TRUE(b_invalid.IsUndefined());
}

// Allocator tests

template <typename T>
void TestAllocatorConstructor() {
  Allocator a0;

  EXPECT_EQ(a0.GetAlignedSize(), 0);
  EXPECT_EQ(a0.GetMemoryType(), MemoryType::kUndefined);
  EXPECT_TRUE(a0.IsUndefined());

  for (const auto& test : kMallocCases) {
    Allocator a(1_MB, test.type);

    EXPECT_GT(a.GetAlignedSize(), 0);
    EXPECT_EQ(a.GetMemoryType(), test.type);
    EXPECT_FALSE(a.IsUndefined());
  }

  Allocator a_zero(0_MB, MemoryType::kHost);
  Allocator a_undefined(1_MB, MemoryType::kUndefined);
  Allocator a_invalid(1_MB, MemoryType::kOptionCount);

  EXPECT_EQ(a_zero.GetAlignedSize(), 0);
  EXPECT_TRUE(a_zero.IsUndefined());

  EXPECT_EQ(a_undefined.GetMemoryType(), MemoryType::kUndefined);
  EXPECT_EQ(a_invalid.GetMemoryType(), MemoryType::kUndefined);
}

template <typename T>
void TestAllocatorOperatorBool() {
  Allocator a0;

  EXPECT_FALSE(static_cast<bool>(a0));
  EXPECT_TRUE(!a0);

  for (const auto& test : kMallocCases) {
    Allocator a(1_MB, test.type);

    EXPECT_TRUE(static_cast<bool>(a));
    EXPECT_FALSE(!a);
  }
}

template <typename T>
void TestAllocatorGetBuffer() {
  Allocator a0;
  Allocator a_invalid(1_MB, MemoryType::kOptionCount);

  EXPECT_TRUE(a0.GetBuffer().IsUndefined());
  EXPECT_TRUE(a_invalid.GetBuffer().IsUndefined());

  EXPECT_EQ(a0.GetBuffer().GetData(), nullptr);
  EXPECT_EQ(a_invalid.GetBuffer().GetData(), nullptr);

  for (const auto& test : kMallocCases) {
    Allocator a(1_MB, test.type);
    const Allocator a_const(1_MB, test.type);

    EXPECT_NE(a.GetBuffer().GetData(), nullptr);
    EXPECT_NE(a_const.GetBuffer().GetData(), nullptr);

    EXPECT_EQ(a.GetBuffer().GetBytes(), 1_MB);
    EXPECT_EQ(a_const.GetBuffer().GetBytes(), 1_MB);

    EXPECT_EQ(a.GetBuffer().GetMemoryType(), test.type);
    EXPECT_EQ(a_const.GetBuffer().GetMemoryType(), test.type);
  }
}

template <typename T>
void TestAllocatorGetOffset() {
  for (const auto& test : kMallocCases) {
    Allocator a(1_MB, test.type);

    EXPECT_EQ(a.GetOffset(), 0);

    Buffer b = a.NewBuffer(1_KB);

    EXPECT_NE(b.GetData(), nullptr);
    EXPECT_EQ(b.GetBytes(), 1_KB);
    EXPECT_EQ(a.GetOffset(), AlignUp(1_KB, test.alignment));
  }
}

template <typename T>
void TestAllocatorGetAlignedSize() {
  for (const auto& test : kMallocCases) {
    Allocator a(1_MB, test.type);

    EXPECT_EQ(a.GetAlignedSize(), test.alignment);
  }
}

template <typename T>
void TestAllocatorGetMemoryType() {
  for (const auto& test : kMallocCases) {
    Allocator a(1_MB, test.type);

    EXPECT_EQ(a.GetMemoryType(), test.type);
  }
}

template <typename T>
void TestAllocatorIsUndefined() {
  Allocator a0;
  Allocator a_zero(0_MB, MemoryType::kHost);

  EXPECT_TRUE(a0.IsUndefined());
  EXPECT_TRUE(a_zero.IsUndefined());

  for (const auto& test : kMallocCases) {
    Allocator a(1_MB, test.type);

    EXPECT_FALSE(a.IsUndefined());
  }
}

template <typename T>
void TestAllocatorNewBuffer() {
  for (const auto& test : kMallocCases) {
    Allocator a(1_MB, test.type);

    const std::size_t alignment = test.alignment;

    EXPECT_EQ(a.GetOffset(), 0);

    Buffer b0 = a.NewBuffer(SizeOfCPPType(T));

    EXPECT_NE(b0.GetData(), nullptr);
    EXPECT_EQ(b0.GetBytes(), SizeOfCPPType(T));
    EXPECT_EQ(b0.GetMemoryType(), test.type);
    EXPECT_EQ(a.GetOffset(), AlignUp(SizeOfCPPType(T), alignment));

    Buffer b1 = a.NewBuffer(100);

    EXPECT_NE(b1.GetData(), nullptr);
    EXPECT_EQ(b1.GetBytes(), 100);
    EXPECT_EQ(b1.GetMemoryType(), test.type);

    const std::size_t expected_offset =
        AlignUp(SizeOfCPPType(T), alignment) + AlignUp(100, alignment);

    EXPECT_EQ(a.GetOffset(), expected_offset);

    Buffer b2 = a.NewBuffer(0);

    EXPECT_TRUE(b2.IsUndefined());
    EXPECT_EQ(a.GetOffset(), expected_offset);
  }
}

template <typename T>
void TestAllocatorDeleteBuffer() {
  for (const auto& test : kMallocCases) {
    Allocator a(1_MB, test.type);

    const std::size_t alignment = test.alignment;

    Buffer b0 = a.NewBuffer(SizeOfCPPType(T));
    Buffer b1 = a.NewBuffer(100);
    Buffer b2 = a.NewBuffer(50);

    const std::size_t size0 = AlignUp(SizeOfCPPType(T), alignment);
    const std::size_t size1 = AlignUp(100, alignment);
    const std::size_t size2 = AlignUp(50, alignment);

    EXPECT_EQ(a.GetOffset(), size0 + size1 + size2);

    // Non-last allocation must not change the offset.
    a.DeleteBuffer(b1);
    EXPECT_EQ(a.GetOffset(), size0 + size1 + size2);

    // Last allocation can be released.
    a.DeleteBuffer(b2);
    EXPECT_EQ(a.GetOffset(), size0 + size1);

    // Release the previous allocation.
    a.DeleteBuffer(b1);
    EXPECT_EQ(a.GetOffset(), size0);

    a.DeleteBuffer(b0);
    EXPECT_EQ(a.GetOffset(), 0);
  }
}

template <typename T>
void TestAllocatorGetUndefined() {
  Allocator& a = Allocator::GetUndefined();

  EXPECT_TRUE(a.IsUndefined());
  EXPECT_EQ(a.GetAlignedSize(), 0);
  EXPECT_EQ(a.GetMemoryType(), MemoryType::kUndefined);
}

}  // namespace

// Buffer tests

TEST(BufferTest, ConstructorTest) {
  TestBufferConstructor<Float32>();
  TestBufferConstructor<Float64>();
}

TEST(BufferTest, OperatorBoolTest) {
  TestBufferOperatorBool<Float32>();
  TestBufferOperatorBool<Float64>();
}

TEST(BufferTest, GetDataTest) {
  TestBufferGetData<Float32>();
  TestBufferGetData<Float64>();
}

TEST(BufferTest, GetBytesTest) {
  TestBufferGetBytes<Float32>();
  TestBufferGetBytes<Float64>();
}

TEST(BufferTest, GetMemoryTypeTest) {
  TestBufferGetMemoryType<Float32>();
  TestBufferGetMemoryType<Float64>();
}

TEST(BufferTest, IsUndefinedTest) {
  TestBufferIsUndefined<Float32>();
  TestBufferIsUndefined<Float64>();
}

// Allocator tests

TEST(AllocatorTest, ConstructorTest) {
  TestAllocatorConstructor<Float32>();
  TestAllocatorConstructor<Float64>();
}

TEST(AllocatorTest, OperatorBoolTest) {
  TestAllocatorOperatorBool<Float32>();
  TestAllocatorOperatorBool<Float64>();
}

TEST(AllocatorTest, GetBufferTest) {
  TestAllocatorGetBuffer<Float32>();
  TestAllocatorGetBuffer<Float64>();
}

TEST(AllocatorTest, GetOffsetTest) {
  TestAllocatorGetOffset<Float32>();
  TestAllocatorGetOffset<Float64>();
}

TEST(AllocatorTest, GetAlignedSizeTest) {
  TestAllocatorGetAlignedSize<Float32>();
  TestAllocatorGetAlignedSize<Float64>();
}

TEST(AllocatorTest, GetMemoryTypeTest) {
  TestAllocatorGetMemoryType<Float32>();
  TestAllocatorGetMemoryType<Float64>();
}

TEST(AllocatorTest, IsUndefinedTest) {
  TestAllocatorIsUndefined<Float32>();
  TestAllocatorIsUndefined<Float64>();
}

TEST(AllocatorTest, NewBufferTest) {
  TestAllocatorNewBuffer<Float32>();
  TestAllocatorNewBuffer<Float64>();
}

TEST(AllocatorTest, DeleteBufferTest) {
  TestAllocatorDeleteBuffer<Float32>();
  TestAllocatorDeleteBuffer<Float64>();
}

TEST(AllocatorTest, GetUndefinedTest) {
  TestAllocatorGetUndefined<Float32>();
  TestAllocatorGetUndefined<Float64>();
}

}  // namespace startorch
