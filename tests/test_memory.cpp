#ifndef STARTORCH_MEMORY_TEST_HPP_
#define STARTORCH_MEMORY_TEST_HPP_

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

constexpr UnsignedInt64 AlignUp(UnsignedInt64 s0, UnsignedInt64 a0) {
  return (s0 + a0 - 1) / a0 * a0;
}

// Buffer tests

template <typename T>
void TestBufferConstructor() {
  T v0{};

  Buffer b0;
  EXPECT_EQ(b0.GetData(), nullptr);
  EXPECT_EQ(b0.GetBytes(), 0);
  EXPECT_EQ(b0.GetMemoryType(), MemoryType::kUndefined);

  for (const auto& t0 : kMallocCases) {
    Buffer b1(&v0, SizeOfCPPType(T), t0.type);

    EXPECT_EQ(b1.GetData(), &v0);
    EXPECT_EQ(b1.GetBytes(), SizeOfCPPType(T));
    EXPECT_EQ(b1.GetMemoryType(), t0.type);

    Buffer b2(nullptr, SizeOfCPPType(T), t0.type);
    EXPECT_EQ(b2.GetData(), nullptr);
    EXPECT_EQ(b2.GetBytes(), 0);
    EXPECT_EQ(b2.GetMemoryType(), MemoryType::kUndefined);

    Buffer b3(&v0, 0, t0.type);
    EXPECT_EQ(b3.GetData(), nullptr);
    EXPECT_EQ(b3.GetBytes(), 0);
    EXPECT_EQ(b3.GetMemoryType(), MemoryType::kUndefined);
  }

  Buffer b4(&v0, SizeOfCPPType(T), MemoryType::kUndefined);
  Buffer b5(&v0, SizeOfCPPType(T), MemoryType::kOptionCount);

  EXPECT_TRUE(b4.IsUndefined());
  EXPECT_TRUE(b5.IsUndefined());
}

template <typename T>
void TestBufferOperatorBool() {
  T v0{};

  Buffer b0;

  EXPECT_FALSE(static_cast<bool>(b0));
  EXPECT_TRUE(!b0);

  for (const auto& t0 : kMallocCases) {
    Buffer b1(&v0, SizeOfCPPType(T), t0.type);

    EXPECT_TRUE(static_cast<bool>(b1));
    EXPECT_FALSE(!b1);

    Buffer b2(nullptr, SizeOfCPPType(T), t0.type);
    Buffer b3(&v0, 0, t0.type);

    EXPECT_FALSE(static_cast<bool>(b2));
    EXPECT_FALSE(static_cast<bool>(b3));
  }
}

template <typename T>
void TestBufferGetData() {
  T v0 = static_cast<T>(7);
  T v1 = static_cast<T>(9);

  for (const auto& t0 : kMallocCases) {
    Buffer b0(&v0, SizeOfCPPType(T), t0.type);
    const Buffer b1(&v1, SizeOfCPPType(T), t0.type);

    EXPECT_EQ(*b0.GetData<T>(), v0);
    EXPECT_EQ(*b1.GetData<T>(), v1);
  }
}

template <typename T>
void TestBufferGetBytes() {
  T v0{};

  for (const auto& t0 : kMallocCases) {
    Buffer b0(&v0, SizeOfCPPType(T), t0.type);

    EXPECT_EQ(b0.GetBytes(), SizeOfCPPType(T));
  }
}

template <typename T>
void TestBufferGetMemoryType() {
  T v0{};

  for (const auto& t0 : kMallocCases) {
    Buffer b0(&v0, SizeOfCPPType(T), t0.type);

    EXPECT_EQ(b0.GetMemoryType(), t0.type);
  }
}

template <typename T>
void TestBufferIsUndefined() {
  T v0{};

  Buffer b0;
  EXPECT_TRUE(b0.IsUndefined());

  for (const auto& t0 : kMallocCases) {
    Buffer b1(&v0, SizeOfCPPType(T), t0.type);
    Buffer b2(nullptr, SizeOfCPPType(T), t0.type);
    Buffer b3(&v0, 0, t0.type);

    EXPECT_FALSE(b1.IsUndefined());
    EXPECT_TRUE(b2.IsUndefined());
    EXPECT_TRUE(b3.IsUndefined());
  }

  Buffer b4(&v0, SizeOfCPPType(T), MemoryType::kUndefined);
  Buffer b5(&v0, SizeOfCPPType(T), MemoryType::kOptionCount);

  EXPECT_TRUE(b4.IsUndefined());
  EXPECT_TRUE(b5.IsUndefined());
}

// Allocator tests

template <typename T>
void TestAllocatorConstructor() {
  Allocator a0;

  EXPECT_EQ(a0.GetAlignedSize(), 0);
  EXPECT_EQ(a0.GetMemoryType(), MemoryType::kUndefined);
  EXPECT_TRUE(a0.IsUndefined());

  for (const auto& t0 : kMallocCases) {
    Allocator a1(1_MB, t0.type);

    EXPECT_GT(a1.GetAlignedSize(), 0);
    EXPECT_EQ(a1.GetMemoryType(), t0.type);
    EXPECT_FALSE(a1.IsUndefined());
  }

  Allocator a2(0_MB, MemoryType::kHost);
  Allocator a3(1_MB, MemoryType::kUndefined);
  Allocator a4(1_MB, MemoryType::kOptionCount);

  EXPECT_EQ(a2.GetAlignedSize(), 0);
  EXPECT_TRUE(a2.IsUndefined());

  EXPECT_EQ(a3.GetMemoryType(), MemoryType::kUndefined);
  EXPECT_EQ(a4.GetMemoryType(), MemoryType::kUndefined);
}

template <typename T>
void TestAllocatorOperatorBool() {
  Allocator a0;

  EXPECT_FALSE(static_cast<bool>(a0));
  EXPECT_TRUE(!a0);

  for (const auto& t0 : kMallocCases) {
    Allocator a1(1_MB, t0.type);

    EXPECT_TRUE(static_cast<bool>(a1));
    EXPECT_FALSE(!a1);
  }
}

template <typename T>
void TestAllocatorGetBuffer() {
  Allocator a0;
  Allocator a1(1_MB, MemoryType::kOptionCount);

  EXPECT_TRUE(a0.GetBuffer().IsUndefined());
  EXPECT_TRUE(a1.GetBuffer().IsUndefined());

  EXPECT_EQ(a0.GetBuffer().GetData(), nullptr);
  EXPECT_EQ(a1.GetBuffer().GetData(), nullptr);

  for (const auto& t0 : kMallocCases) {
    Allocator a2(1_MB, t0.type);
    const Allocator a3(1_MB, t0.type);

    EXPECT_NE(a2.GetBuffer().GetData(), nullptr);
    EXPECT_NE(a3.GetBuffer().GetData(), nullptr);

    EXPECT_EQ(a2.GetBuffer().GetBytes(), 1_MB);
    EXPECT_EQ(a3.GetBuffer().GetBytes(), 1_MB);

    EXPECT_EQ(a2.GetBuffer().GetMemoryType(), t0.type);
    EXPECT_EQ(a3.GetBuffer().GetMemoryType(), t0.type);
  }
}

template <typename T>
void TestAllocatorGetOffset() {
  for (const auto& t0 : kMallocCases) {
    Allocator a0(1_MB, t0.type);

    EXPECT_EQ(a0.GetOffset(), 0);

    Buffer b0 = a0.NewBuffer(1_KB);

    EXPECT_NE(b0.GetData(), nullptr);
    EXPECT_EQ(b0.GetBytes(), 1_KB);
    EXPECT_EQ(a0.GetOffset(), AlignUp(1_KB, t0.alignment));
  }
}

template <typename T>
void TestAllocatorGetAlignedSize() {
  for (const auto& t0 : kMallocCases) {
    Allocator a0(1_MB, t0.type);

    EXPECT_EQ(a0.GetAlignedSize(), t0.alignment);
  }
}

template <typename T>
void TestAllocatorGetMemoryType() {
  for (const auto& t0 : kMallocCases) {
    Allocator a0(1_MB, t0.type);

    EXPECT_EQ(a0.GetMemoryType(), t0.type);
  }
}

template <typename T>
void TestAllocatorIsUndefined() {
  Allocator a0;
  Allocator a1(0_MB, MemoryType::kHost);

  EXPECT_TRUE(a0.IsUndefined());
  EXPECT_TRUE(a1.IsUndefined());

  for (const auto& t0 : kMallocCases) {
    Allocator a2(1_MB, t0.type);

    EXPECT_FALSE(a2.IsUndefined());
  }
}

template <typename T>
void TestAllocatorNewBuffer() {
  for (const auto& t0 : kMallocCases) {
    Allocator a0(1_MB, t0.type);

    const UnsignedInt64 a1 = t0.alignment;

    EXPECT_EQ(a0.GetOffset(), 0);

    Buffer b0 = a0.NewBuffer(SizeOfCPPType(T));

    EXPECT_NE(b0.GetData(), nullptr);
    EXPECT_EQ(b0.GetBytes(), SizeOfCPPType(T));
    EXPECT_EQ(b0.GetMemoryType(), t0.type);
    EXPECT_EQ(a0.GetOffset(), AlignUp(SizeOfCPPType(T), a1));

    Buffer b1 = a0.NewBuffer(100);

    EXPECT_NE(b1.GetData(), nullptr);
    EXPECT_EQ(b1.GetBytes(), 100);
    EXPECT_EQ(b1.GetMemoryType(), t0.type);

    const UnsignedInt64 a2 = AlignUp(SizeOfCPPType(T), a1) + AlignUp(100, a1);

    EXPECT_EQ(a0.GetOffset(), a2);

    Buffer b2 = a0.NewBuffer(0);

    EXPECT_TRUE(b2.IsUndefined());
    EXPECT_EQ(a0.GetOffset(), a2);
  }
}

template <typename T>
void TestAllocatorDeleteBuffer() {
  for (const auto& t0 : kMallocCases) {
    Allocator a0(1_MB, t0.type);

    const UnsignedInt64 a1 = t0.alignment;

    Buffer b0 = a0.NewBuffer(SizeOfCPPType(T));
    Buffer b1 = a0.NewBuffer(100);
    Buffer b2 = a0.NewBuffer(50);

    const UnsignedInt64 a2 = AlignUp(SizeOfCPPType(T), a1);
    const UnsignedInt64 a3 = AlignUp(100, a1);
    const UnsignedInt64 a4 = AlignUp(50, a1);

    EXPECT_EQ(a0.GetOffset(), a2 + a3 + a4);

    // Non-last allocation must not change the offset.
    a0.DeleteBuffer(b1);
    EXPECT_EQ(a0.GetOffset(), a2 + a3 + a4);

    // Last allocation can be released.
    a0.DeleteBuffer(b2);
    EXPECT_EQ(a0.GetOffset(), a2 + a3);

    // Release the previous allocation.
    a0.DeleteBuffer(b1);
    EXPECT_EQ(a0.GetOffset(), a2);

    a0.DeleteBuffer(b0);
    EXPECT_EQ(a0.GetOffset(), 0);
  }
}

template <typename T>
void TestAllocatorGetUndefined() {
  Allocator& a0 = Allocator::GetUndefined();

  EXPECT_TRUE(a0.IsUndefined());
  EXPECT_EQ(a0.GetAlignedSize(), 0);
  EXPECT_EQ(a0.GetMemoryType(), MemoryType::kUndefined);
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

#endif  // !STARTORCH_MEMORY_TEST_HPP_
