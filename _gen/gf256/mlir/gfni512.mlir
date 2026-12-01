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

// affine applies the 8x8 bit matrix m to every byte of d, which is the multiply by the
// coefficient m stands for.
func.func private @mul(%d: vector<64xi8>, %m: vector<64xi8>) -> vector<64xi8> {
  %zero = llvm.mlir.constant(0 : i8) : i8
  %r = llvm.call_intrinsic "llvm.x86.vgf2p8affineqb.512"(%d, %m, %zero)
     : (vector<64xi8>, vector<64xi8>, i8) -> vector<64xi8>
  return %r : vector<64xi8>
}
