//go:build !appengine && !noasm && !nogen && !nopshufb && gc

// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package reedsolomon

// cbitKernelCalls are the kernels of the coefficient-bit family on arm64, named by the count of
// 16-byte data vectors one iteration of each holds.
var cbitKernelCalls = []call{
	cbitCall("cbit_u1", 16, mulNeon_12x4_cbit_u1),
	cbitCall("cbit_u2", 32, mulNeon_12x4_cbit_u2),
	cbitCall("cbit_u4", 64, mulNeon_12x4_cbit_u4),
}

// cbitShape is the 12x4 encode multiply of the default matrix on arm64: the two kernels of the
// package that do it today, the narrowest and the widest kernel of the MLIR table, and the kernels of
// the coefficient-bit family, all of which write the same bytes of the same outputs.
var cbitShape = shape{
	name:    "12x4",
	inputs:  cbitIn,
	outputs: cbitOut,
	calls: append([]call{
		callParts("neon10x4", neonVectorLength, neon12x4Parts()...),
		codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_12x4_mlir_u1l, 12, 0, 4),
		codeGenCall("mlir_u4l", 64, neonVectorLength, mulNeon_12x4_mlir_u4l, 12, 0, 4),
	}, cbitKernelCalls...),
}
