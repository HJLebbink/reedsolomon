// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The 256-bit GFNI target of the kernel body: a data vector holds 32 bytes and one coefficient is
// one affine transform, so one multiply of a data vector by a coefficient is one instruction. The
// CPUs of this target have GFNI with 256-bit AVX and no AVX-512, which is Alder Lake, Raptor Lake
// and Sierra Forest. The AVX-512 target of the same body needs the mask and broadcast registers of
// AVX-512 and cannot run on them.
//
// The body of body.mlir names the hooks of a target, @loadv, @storev, @coef and @mul, and the type
// of one data vector, which for this target is vector<32xi8>. The affine transform of a byte by the
// 8x8 bit matrix of a coefficient is the GF(2^8) multiply by that coefficient.

// loadv returns the 32 bytes of the data vector at p + o.
func.func private @loadv(%p: !p, %o: index) -> vector<32xi8> {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %v = ptr.load %q alignment = 1 : !p -> vector<32xi8>
  return %v : vector<32xi8>
}

// storev writes the 32 bytes of the data vector v at p + o.
func.func private @storev(%p: !p, %o: index, %v: vector<32xi8>) {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  ptr.store %v, %q alignment = 1 : vector<32xi8>, !p
  return
}

// coef returns word w of the matrix a as a vector that holds the 8x8 bit matrix in each of the
// four 64-bit elements the affine transform of one data vector reads. The matrix of input j and
// output i is word j*O+i of the array, as genGFNIMatrix fills it.
//
// The load of the word is a plain one and not an invariant one: the bytes the kernel writes to
// the outputs may alias the matrix as far as LLVM knows, so a coefficient read inside the block
// loop stays in the loop instead of being hoisted to its preheader.
func.func private @coef(%a: !p, %w: index) -> vector<32xi8> {
  %q = func.call @at8(%a, %w) : (!p, index) -> !p
  %x = ptr.load %q alignment = 8 : !p -> i64
  %v = vector.broadcast %x : i64 to vector<4xi64>
  %r = vector.bitcast %v : vector<4xi64> to vector<32xi8>
  return %r : vector<32xi8>
}

// affine applies the 8x8 bit matrix m to every byte of d, which is the multiply by the
// coefficient m stands for. The registers are the 256-bit ones, so the kernel runs on a machine
// with GFNI and no AVX-512.
func.func private @mul(%d: vector<32xi8>, %m: vector<32xi8>) -> vector<32xi8> {
  %zero = llvm.mlir.constant(0 : i8) : i8
  %r = llvm.call_intrinsic "llvm.x86.vgf2p8affineqb.256"(%d, %m, %zero)
     : (vector<32xi8>, vector<32xi8>, i8) -> vector<32xi8>
  return %r : vector<32xi8>
}
