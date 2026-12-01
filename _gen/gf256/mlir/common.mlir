// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// Names the kernels share.

!p = !ptr.ptr<#llvm.address_space<0>>

// at returns p + o.
func.func private @at(%p: !p, %o: index) -> !p {
  %i = arith.index_cast %o : index to i64
  %r = ptr.ptr_add %p, %i : !p, i64
  return %r : !p
}

// at8 returns p + 8·i, the address of 64-bit word i at p.
func.func private @at8(%p: !p, %i: index) -> !p {
  %c8 = arith.constant 8 : index
  %o = arith.muli %i, %c8 : index
  %r = func.call @at(%p, %o) : (!p, index) -> !p
  return %r : !p
}

// roargp returns word i of the kernel arguments a as a pointer, for a word the kernel only ever
// reads. The load is invariant: no store of the kernel, and no store through a pointer it takes
// from a, reaches that word, so LLVM may read the word once and keep it in a register through the
// loops.
func.func private @roargp(%a: !p, %i: index) -> !p {
  %q = func.call @at8(%a, %i) : (!p, index) -> !p
  %r = ptr.load %q invariant alignment = 8 : !p -> !p
  return %r : !p
}

// slice returns the data pointer of slice k of the slice header array h. A Go slice header is 24
// bytes: the data pointer, the length and the capacity, so that pointer sits at word 3k of the
// array. The load is one of the kernel arguments a kernel only ever reads, so LLVM may read each
// header once and keep the pointers taken from it in registers through the loops.
func.func private @slice(%h: !p, %k: index) -> !p {
  %c3 = arith.constant 3 : index
  %w = arith.muli %k, %c3 : index
  %r = func.call @roargp(%h, %w) : (!p, index) -> !p
  return %r : !p
}
