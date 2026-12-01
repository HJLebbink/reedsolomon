// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The AVX-512 GFNI target of the kernel body: a data vector holds 64 bytes and one coefficient
// is one affine transform, so one multiply of a data vector by a coefficient is one instruction.
//
// The body of body.mlir names the hooks of a target, @loadv, @storev, @coef and @mul, and the type
// of one data vector, which for this target is vector<64xi8>. The affine transform of a byte by the
// 8x8 bit matrix of a coefficient is the GF(2^8) multiply by that coefficient.

// loadv returns the 64 bytes of the data vector at p + o.
func.func private @loadv(%p: !p, %o: index) -> vector<64xi8> {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %v = ptr.load %q alignment = 1 : !p -> vector<64xi8>
  return %v : vector<64xi8>
}

// storev writes the 64 bytes of the data vector v at p + o.
func.func private @storev(%p: !p, %o: index, %v: vector<64xi8>) {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  ptr.store %v, %q alignment = 1 : vector<64xi8>, !p
  return
}

// coef returns word w of the matrix a as a vector that holds the 8x8 bit matrix in each of the
// eight 64-bit elements the affine transform reads. The matrix of input j and output i is word
// j*O+i of the array, as genGFNIMatrix fills it.
//
// The load of the word is a plain one and not an invariant one: the bytes the kernel writes to
// the outputs may alias the matrix as far as LLVM knows, so a coefficient read inside the block
// loop stays in the loop instead of being hoisted to its preheader.
func.func private @coef(%a: !p, %w: index) -> vector<64xi8> {
  %q = func.call @at8(%a, %w) : (!p, index) -> !p
  %x = ptr.load %q alignment = 8 : !p -> i64
  %v = vector.broadcast %x : i64 to vector<8xi64>
  %r = vector.bitcast %v : vector<8xi64> to vector<64xi8>
  return %r : vector<64xi8>
}

// maskv returns the mask of the bytes of a data vector that a call of n bytes reaches from the
// offset o: the bytes below n - o, with none of them set when n - o reaches nothing and all of them
// set when it reaches the whole vector. The mask is the low bits of a 64-bit word, one bit per byte
// of the vector, which is the form a masked access of a data vector takes on this target; the word
// is built from the count with a shift and no constant, so the kernel reads no vector constant.
func.func private @maskv(%n: index, %o: index) -> vector<64xi1> {
  %c0 = arith.constant 0 : index
  %c63 = arith.constant 63 : index
  %c64 = arith.constant 64 : index
  %r = arith.subi %n, %o : index
  %over = arith.cmpi sge, %r, %c64 : index
  %under = arith.cmpi slt, %r, %c0 : index
  %hi = arith.select %over, %c63, %r : index
  %cnt = arith.select %under, %c0, %hi : index
  %shift = arith.index_cast %cnt : index to i64
  %one = arith.constant 1 : i64
  %low = arith.shli %one, %shift : i64
  %bits = arith.subi %low, %one : i64
  %all = arith.constant -1 : i64
  %full = arith.select %over, %all, %bits : i64
  %m = llvm.bitcast %full : i64 to vector<64xi1>
  return %m : vector<64xi1>
}

// loadvm returns the data vector at p + o of the call of n bytes, whose first n - o bytes are the
// bytes of the vector that belong to the call. The load is masked by those bytes: no byte at or
// above the end of the call is read, and every byte the mask leaves off reads as zero.
func.func private @loadvm(%p: !p, %o: index, %n: index) -> vector<64xi8> {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %m = func.call @maskv(%n, %o) : (index, index) -> vector<64xi1>
  %z = arith.constant dense<0> : vector<64xi8>
  %v = llvm.call_intrinsic "llvm.masked.load"(%q, %m, %z)
     : (!p, vector<64xi1>, vector<64xi8>) -> vector<64xi8>
  return %v : vector<64xi8>
}

// storevm writes to p + o the bytes of the data vector v of which the first n - o belong to the
// call of n bytes, and leaves every other byte of memory as it was, so no byte at or above the end
// of the call is written.
func.func private @storevm(%p: !p, %o: index, %v: vector<64xi8>, %n: index) {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %m = func.call @maskv(%n, %o) : (index, index) -> vector<64xi1>
  llvm.call_intrinsic "llvm.masked.store"(%v, %q, %m)
     : (vector<64xi8>, !p, vector<64xi1>) -> ()
  return
}

// tailblocks returns the data vectors a call of n bytes needs when each of them holds w bytes and
// the last of them holds only the bytes the call leaves. With n at zero it returns zero, so a call
// of no bytes runs no iteration.
func.func private @tailblocks(%n: index, %w: index) -> index {
  %c1 = arith.constant 1 : index
  %last = arith.subi %w, %c1 : index
  %up = arith.addi %n, %last : index
  %b = arith.divui %up, %w : index
  return %b : index
}

// affine applies the 8x8 bit matrix m to every byte of d, which is the multiply by the
// coefficient m stands for.
func.func private @mul(%d: vector<64xi8>, %m: vector<64xi8>) -> vector<64xi8> {
  %zero = llvm.mlir.constant(0 : i8) : i8
  %r = llvm.call_intrinsic "llvm.x86.vgf2p8affineqb.512"(%d, %m, %zero)
     : (vector<64xi8>, vector<64xi8>, i8) -> vector<64xi8>
  return %r : vector<64xi8>
}
