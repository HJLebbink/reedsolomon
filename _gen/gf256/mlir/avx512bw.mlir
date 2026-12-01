// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The AVX-512BW target of the kernel body: a data vector holds 64 bytes and the only multiply the
// coefficient-bit family needs on this target is that by 2, which is arithmetic and needs no
// table. The target is written for the servers that have AVX-512F, BW and VL and no GFNI, where
// the affine transform of the GFNI target is no instruction.
//
// The body of body.mlir names the hooks of a target, @loadv, @storev and @mul2, and the type of one
// data vector, which for this target is vector<64xi8>. A target whose family also holds table
// kernels would name @coef and @mul too and say what one coefficient is; on this target a
// coefficient of any other value is a table lookup of two nibbles, which runs on vpshufb, so no
// kernel of the package does it here.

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

// mul2 returns twice every byte of d in GF(2^8) with the reduction polynomial
// x^8 + x^4 + x^3 + x^2 + 1 = 0x11D of the package, which is the byte the top bit of a doubling
// carries out of it. Doubling a byte is its add to itself, which drops that top bit with the rest
// of the ninth, and the reduction is there for exactly the bytes that had it: the arithmetic shift
// right by seven turns the top bit of every byte into a byte of 0xFF, and the mask of 0x1D keeps
// the reduction polynomial in the bytes that are set. llc reads that pair as the sign bits of the
// bytes, so the four operations become a vpaddb of the vector with itself, a vpmovb2m of those
// bits into a mask register, a vpxorq with the 0x1d and a move of it under the mask, which is the
// whole multiply. The last XOR is the XOR of Horner's rule that folds the step into the level
// above it, which the target of the GFNI family folds into its affine transform instead.
func.func private @mul2(%d: vector<64xi8>) -> vector<64xi8> {
  %c7 = arith.constant dense<7> : vector<64 x i8>
  %c29 = arith.constant dense<29> : vector<64 x i8>
  %top = arith.shrsi %d, %c7 : vector<64 x i8>
  %red = arith.andi %top, %c29 : vector<64 x i8>
  %dbl = arith.addi %d, %d : vector<64 x i8>
  %r = arith.xori %dbl, %red : vector<64xi8>
  return %r : vector<64xi8>
}
