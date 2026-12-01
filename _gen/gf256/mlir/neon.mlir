// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The NEON target of the kernel body: a data vector holds 16 bytes and one coefficient is the pair
// of nibble tables of the multiply, so one multiply of a data vector by a coefficient is two table
// lookups and an XOR.
//
// The body of body.mlir names the hooks of a target, @loadv, @storev, @coef and @mul, the type of
// one data vector, which for this target is vector<16xi8>, and the type of one coefficient, which
// is the pair of tables, vector<2 x 16 x i8>. The coefficient-bit kernels name @mul2, which needs
// no table: they only ever multiply by 2.
//
// genCodeGenMatrix writes the tables of one coefficient as a block of 64 bytes, because the vector
// length of the NEON kernels is 32: the low-nibble table twice and then the high-nibble table
// twice, each copy 16 bytes. The kernels of the package read a copy per data vector of an
// iteration. One lookup here reads one table, so it uses the first 16 bytes of each: the low table
// at the head of the block and the high table 32 bytes into it. The block of input j and output i
// is the one of word j*O+i, as genCodeGenMatrix fills it.

// loadv returns the 16 bytes of the data vector at p + o.
func.func private @loadv(%p: !p, %o: index) -> vector<16xi8> {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %v = ptr.load %q alignment = 1 : !p -> vector<16xi8>
  return %v : vector<16xi8>
}

// storev writes the 16 bytes of the data vector v at p + o.
func.func private @storev(%p: !p, %o: index, %v: vector<16xi8>) {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  ptr.store %v, %q alignment = 1 : vector<16xi8>, !p
  return
}

// coef returns the two 16-byte nibble tables of coefficient w as one pair: the low-nibble table at
// the head of its block and the high-nibble table 32 bytes into it.
//
// The loads of the tables are plain ones and not invariant ones: the bytes the kernel writes to the
// outputs may alias the matrix as far as LLVM knows, so a table read inside the block loop stays in
// the loop instead of being hoisted to its preheader.
func.func private @coef(%a: !p, %w: index) -> vector<2 x 16 x i8> {
  %c64 = arith.constant 64 : index
  %c32 = arith.constant 32 : index
  %o0 = arith.muli %w, %c64 : index
  %o1 = arith.addi %o0, %c32 : index
  %q0 = func.call @at(%a, %o0) : (!p, index) -> !p
  %q1 = func.call @at(%a, %o1) : (!p, index) -> !p
  %lo = ptr.load %q0 alignment = 1 : !p -> vector<16xi8>
  %hi = ptr.load %q1 alignment = 1 : !p -> vector<16xi8>
  %none = arith.constant dense<0> : vector<2 x 16 x i8>
  %t0 = vector.insert %lo, %none [0] : vector<16xi8> into vector<2 x 16 x i8>
  %t1 = vector.insert %hi, %t0 [1] : vector<16xi8> into vector<2 x 16 x i8>
  return %t1 : vector<2 x 16 x i8>
}

// mul looks both nibbles of every byte of d up in the tables of the coefficient c and joins the two
// results with an XOR. The high nibble reaches its table by a shift right by four, which clears the
// top bits by itself, and the low nibble by a mask of 0x0F. Each lookup is one tbl of the 16 bytes
// of its table, and the split of d is the same for every output of the input, so the common
// subexpressions of it hold across the outputs of one kernel.
func.func private @mul(%d: vector<16xi8>, %c: vector<2 x 16 x i8>) -> vector<16xi8> {
  %lo = vector.extract %c[0] : vector<16xi8> from vector<2 x 16 x i8>
  %hi = vector.extract %c[1] : vector<16xi8> from vector<2 x 16 x i8>
  %c4 = arith.constant dense<4> : vector<16 x i8>
  %c15 = arith.constant dense<15> : vector<16 x i8>
  %high = arith.shrui %d, %c4 : vector<16 x i8>
  %low = arith.andi %d, %c15 : vector<16 x i8>
  %tl = llvm.call_intrinsic "llvm.aarch64.neon.tbl1.v16i8"(%lo, %low)
     : (vector<16xi8>, vector<16xi8>) -> vector<16xi8>
  %th = llvm.call_intrinsic "llvm.aarch64.neon.tbl1.v16i8"(%hi, %high)
     : (vector<16xi8>, vector<16xi8>) -> vector<16xi8>
  %r = arith.xori %tl, %th : vector<16xi8>
  return %r : vector<16xi8>
}

// mul2 returns twice every byte of d in GF(2^8) with the reduction polynomial
// x^8 + x^4 + x^3 + x^2 + 1 = 0x11D of the package, which is the byte the top bit of a doubling
// carries out of it. Doubling a byte is its add to itself, which drops that top bit with the rest
// of the ninth, and the reduction is there for exactly the bytes that had it: the arithmetic shift
// right by seven turns the top bit of every byte into a byte of 0xFF, and the mask of 0x1D keeps
// the reduction polynomial in the bytes that are set. The four operations are the whole multiply,
// and the last XOR is the XOR of Horner's rule that folds the step into the level above it, which
// LLVM joins into one eor3.
func.func private @mul2(%d: vector<16xi8>) -> vector<16xi8> {
  %c7 = arith.constant dense<7> : vector<16 x i8>
  %c29 = arith.constant dense<29> : vector<16 x i8>
  %top = arith.shrsi %d, %c7 : vector<16 x i8>
  %red = arith.andi %top, %c29 : vector<16 x i8>
  %dbl = arith.addi %d, %d : vector<16 x i8>
  %r = arith.xori %dbl, %red : vector<16xi8>
  return %r : vector<16xi8>
}
