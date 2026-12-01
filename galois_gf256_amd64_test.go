//go:build !appengine && !noasm && !nogen && !nopshufb && gc

// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package reedsolomon

import "testing"

// kernel is one kernel of the GF(2^8) matrix multiply, called on the same arguments.
type kernel func(matrix []uint64, in [][]byte, out [][]byte, start int, n int)

// gfniCall returns the call of the kernel fn of inputs by outputs, over the inputs of the shape from
// inIdx on. bytes is what one iteration of the kernel covers, so that the length it writes is n with
// the low bits of that dropped. prep builds the matrix genGFNIMatrix fills.
func gfniCall(name string, bytes int, fn kernel, inputs, inIdx, outputs int) call {
	return call{
		name:  name,
		bytes: bytes,
		prep: func(coef [][]byte) func(in, out [][]byte, start, n int) {
			matrix := genGFNIMatrix(coef, inputs, inIdx, outputs, make([]uint64, inputs*outputs))
			return func(in, out [][]byte, start, n int) {
				fn(matrix, in[inIdx:inIdx+inputs], out, start, n)
			}
		},
	}
}

// testShapes returns the shapes of the table: every generated kernel of the table of the lower
// command, with both settings of the U knob, the data vectors of one input per iteration, and both
// of the H knob, which is h for the coefficients read before the block loop and l for the reads
// inside it. Next to them is the avo kernel of the package that does the same multiply.
func testShapes() []shape {
	return []shape{
		{
			name:    "4x4",
			inputs:  4,
			outputs: 4,
			calls: []call{
				gfniCall("avo", 64, mulGFNI_4x4_64, 4, 0, 4),
				gfniCall("mlir_u1h", 64, mulGFNI_4x4_64_mlir_u1h, 4, 0, 4),
				gfniCall("mlir_u1l", 64, mulGFNI_4x4_64_mlir_u1l, 4, 0, 4),
				gfniCall("mlir_u2h", 128, mulGFNI_4x4_64_mlir_u2h, 4, 0, 4),
				gfniCall("mlir_u2l", 128, mulGFNI_4x4_64_mlir_u2l, 4, 0, 4),
			},
		},
		{
			name:    "5x4",
			inputs:  5,
			outputs: 4,
			calls: []call{
				gfniCall("avo", 64, mulGFNI_5x4_64, 5, 0, 4),
				gfniCall("mlir_u1h", 64, mulGFNI_5x4_64_mlir_u1h, 5, 0, 4),
				gfniCall("mlir_u1l", 64, mulGFNI_5x4_64_mlir_u1l, 5, 0, 4),
				gfniCall("mlir_u2h", 128, mulGFNI_5x4_64_mlir_u2h, 5, 0, 4),
				gfniCall("mlir_u2l", 128, mulGFNI_5x4_64_mlir_u2l, 5, 0, 4),
			},
		},
		{
			name:    "6x4",
			inputs:  6,
			outputs: 4,
			calls: []call{
				gfniCall("avo", 64, mulGFNI_6x4_64, 6, 0, 4),
				gfniCall("mlir_u1h", 64, mulGFNI_6x4_64_mlir_u1h, 6, 0, 4),
				gfniCall("mlir_u1l", 64, mulGFNI_6x4_64_mlir_u1l, 6, 0, 4),
				gfniCall("mlir_u2h", 128, mulGFNI_6x4_64_mlir_u2h, 6, 0, 4),
				gfniCall("mlir_u2l", 128, mulGFNI_6x4_64_mlir_u2l, 6, 0, 4),
			},
		},
		{
			name:    "7x4",
			inputs:  7,
			outputs: 4,
			calls: []call{
				gfniCall("avo", 64, mulGFNI_7x4_64, 7, 0, 4),
				gfniCall("mlir_u1h", 64, mulGFNI_7x4_64_mlir_u1h, 7, 0, 4),
				gfniCall("mlir_u1l", 64, mulGFNI_7x4_64_mlir_u1l, 7, 0, 4),
				gfniCall("mlir_u2h", 128, mulGFNI_7x4_64_mlir_u2h, 7, 0, 4),
				gfniCall("mlir_u2l", 128, mulGFNI_7x4_64_mlir_u2l, 7, 0, 4),
			},
		},
		{
			name:    "8x4",
			inputs:  8,
			outputs: 4,
			calls: []call{
				gfniCall("avo", 64, mulGFNI_8x4_64, 8, 0, 4),
				gfniCall("mlir_u1h", 64, mulGFNI_8x4_64_mlir_u1h, 8, 0, 4),
				gfniCall("mlir_u1l", 64, mulGFNI_8x4_64_mlir_u1l, 8, 0, 4),
				gfniCall("mlir_u2h", 128, mulGFNI_8x4_64_mlir_u2h, 8, 0, 4),
				gfniCall("mlir_u2l", 128, mulGFNI_8x4_64_mlir_u2l, 8, 0, 4),
			},
		},
		{
			name:    "9x4",
			inputs:  9,
			outputs: 4,
			calls: []call{
				gfniCall("avo", 64, mulGFNI_9x4_64, 9, 0, 4),
				gfniCall("mlir_u1h", 64, mulGFNI_9x4_64_mlir_u1h, 9, 0, 4),
				gfniCall("mlir_u1l", 64, mulGFNI_9x4_64_mlir_u1l, 9, 0, 4),
				gfniCall("mlir_u2h", 128, mulGFNI_9x4_64_mlir_u2h, 9, 0, 4),
				gfniCall("mlir_u2l", 128, mulGFNI_9x4_64_mlir_u2l, 9, 0, 4),
			},
		},
		{
			name:    "10x4",
			inputs:  10,
			outputs: 4,
			calls: []call{
				gfniCall("avo", 64, mulGFNI_10x4_64, 10, 0, 4),
				gfniCall("mlir_u1h", 64, mulGFNI_10x4_64_mlir_u1h, 10, 0, 4),
				gfniCall("mlir_u1l", 64, mulGFNI_10x4_64_mlir_u1l, 10, 0, 4),
				gfniCall("mlir_u2h", 128, mulGFNI_10x4_64_mlir_u2h, 10, 0, 4),
				gfniCall("mlir_u2l", 128, mulGFNI_10x4_64_mlir_u2l, 10, 0, 4),
			},
		},
		{
			name:    "11x4",
			inputs:  11,
			outputs: 4,
			calls: []call{
				// The package has no kernel wider than 10 inputs, so 11 inputs run the 10x4 kernel
				// on the first ten and the 1x4 kernel that XORs into the outputs on the last one.
				callParts("avo", 64,
					gfniCall("", 64, mulGFNI_10x4_64, 10, 0, 4),
					gfniCall("", 64, mulGFNI_1x4_64Xor, 1, 10, 4)),
				gfniCall("mlir_u1h", 64, mulGFNI_11x4_64_mlir_u1h, 11, 0, 4),
				gfniCall("mlir_u1l", 64, mulGFNI_11x4_64_mlir_u1l, 11, 0, 4),
				gfniCall("mlir_u2h", 128, mulGFNI_11x4_64_mlir_u2h, 11, 0, 4),
				gfniCall("mlir_u2l", 128, mulGFNI_11x4_64_mlir_u2l, 11, 0, 4),
			},
		},
		{
			name:    "12x4",
			inputs:  12,
			outputs: 4,
			calls: []call{
				avo12x4,
				gfniCall("mlir_u1h", 64, mulGFNI_12x4_64_mlir_u1h, 12, 0, 4),
				gfniCall("mlir_u1l", 64, mulGFNI_12x4_64_mlir_u1l, 12, 0, 4),
				gfniCall("mlir_u2h", 128, mulGFNI_12x4_64_mlir_u2h, 12, 0, 4),
				gfniCall("mlir_u2l", 128, mulGFNI_12x4_64_mlir_u2l, 12, 0, 4),
			},
		},
		{
			name:    "12x1",
			inputs:  12,
			outputs: 1,
			calls: []call{
				callParts("avo", 64,
					gfniCall("", 64, mulGFNI_10x1_64, 10, 0, 1),
					gfniCall("", 64, mulGFNI_2x1_64Xor, 2, 10, 1)),
				gfniCall("mlir_u1h", 64, mulGFNI_12x1_64_mlir_u1h, 12, 0, 1),
				gfniCall("mlir_u1l", 64, mulGFNI_12x1_64_mlir_u1l, 12, 0, 1),
				gfniCall("mlir_u2h", 128, mulGFNI_12x1_64_mlir_u2h, 12, 0, 1),
				gfniCall("mlir_u2l", 128, mulGFNI_12x1_64_mlir_u2l, 12, 0, 1),
			},
		},
		{
			name:    "12x2",
			inputs:  12,
			outputs: 2,
			calls: []call{
				callParts("avo", 64,
					gfniCall("", 64, mulGFNI_10x2_64, 10, 0, 2),
					gfniCall("", 64, mulGFNI_2x2_64Xor, 2, 10, 2)),
				gfniCall("mlir_u1h", 64, mulGFNI_12x2_64_mlir_u1h, 12, 0, 2),
				gfniCall("mlir_u1l", 64, mulGFNI_12x2_64_mlir_u1l, 12, 0, 2),
				gfniCall("mlir_u2h", 128, mulGFNI_12x2_64_mlir_u2h, 12, 0, 2),
				gfniCall("mlir_u2l", 128, mulGFNI_12x2_64_mlir_u2l, 12, 0, 2),
			},
		},
		{
			name:    "12x3",
			inputs:  12,
			outputs: 3,
			calls: []call{
				callParts("avo", 64,
					gfniCall("", 64, mulGFNI_10x3_64, 10, 0, 3),
					gfniCall("", 64, mulGFNI_2x3_64Xor, 2, 10, 3)),
				gfniCall("mlir_u1h", 64, mulGFNI_12x3_64_mlir_u1h, 12, 0, 3),
				gfniCall("mlir_u1l", 64, mulGFNI_12x3_64_mlir_u1l, 12, 0, 3),
				gfniCall("mlir_u2h", 128, mulGFNI_12x3_64_mlir_u2h, 12, 0, 3),
				gfniCall("mlir_u2l", 128, mulGFNI_12x3_64_mlir_u2l, 12, 0, 3),
			},
		},
	}
}

// avo12x4 is what the package runs for 12 inputs and 4 outputs. It has no 12 input kernel: it runs
// the 10x4 one on the first ten inputs and the 2x4 one that XORs into the outputs on the last two,
// each with the matrix genGFNIMatrix builds for its inputs.
var avo12x4 = callParts("avo", 64,
	gfniCall("", 64, mulGFNI_10x4_64, 10, 0, 4),
	gfniCall("", 64, mulGFNI_2x4_64Xor, 2, 10, 4))

// skipUnlessKernels skips a test or benchmark of the AVX-512 GFNI kernels on a CPU that has no path
// for them.
func skipUnlessKernels(t testing.TB) {
	if !defaultOptions.useAvx512GFNI {
		t.Skip("AVX-512 GFNI not supported")
	}
	if !codeGen {
		t.Skip("generated kernels not built")
	}
}
