//go:build !appengine && !noasm && !nogen && !nopshufb && gc

// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package reedsolomon

import "testing"

// kernel is one kernel of the GF(2^8) matrix multiply, called on the same arguments. The matrix is
// the bytes genCodeGenMatrix fills, one block of two nibble tables per input and output.
type kernel func(matrix []byte, in [][]byte, out [][]byte, start int, n int)

// neonVectorLength is the vector length genCodeGenMatrix builds its blocks with for a NEON kernel:
// the block of one input and output holds the 16-byte table of the low nibble twice and that of the
// high nibble twice after it.
const neonVectorLength = 32

// codeGenCall returns the call of the kernel fn of inputs by outputs, over the inputs of the shape
// from inIdx on. bytes is what one iteration of the kernel covers, so that the length it writes is n
// with the low bits of that dropped, and vectorLength is the one its matrix is built with. prep
// builds that matrix and the input headers the kernel reads, the way the package does for a kernel
// of the arm64 code generation.
func codeGenCall(name string, bytes, vectorLength int, fn kernel, inputs, inIdx, outputs int) call {
	return call{
		name:  name,
		bytes: bytes,
		prep: func(coef [][]byte) func(in, out [][]byte, start, n int) {
			matrix := genCodeGenMatrix(coef, inputs, inIdx, outputs, vectorLength, nil)
			pad := make([][]byte, codeGenPadInputs)
			return func(in, out [][]byte, start, n int) {
				fn(matrix, padInputs(in[inIdx:inIdx+inputs], pad), out, start, n)
			}
		},
	}
}

// padInputs returns the input headers a kernel of the arm64 code generation reads: in itself when
// it holds codeGenPadInputs headers or more, else pad filled with them and with the headers up to
// codeGenPadInputs pointing at the first, as galMulSlicesNeon pads them. genCodeGenMatrix leaves
// the coefficients of the padding zero, so the extra headers add nothing.
func padInputs(in, pad [][]byte) [][]byte {
	if len(in) >= codeGenPadInputs {
		return in
	}
	copy(pad, in)
	for i := len(in); i < codeGenPadInputs; i++ {
		pad[i] = in[0]
	}
	return pad
}

// testShapes returns the shapes of the table: every generated kernel of the table of the lower
// command, with the settings of the U knob, the data vectors of one input per iteration, and of the
// H knob, which is h for the coefficients read before the block loop and l for the reads inside it.
// A shape whose coefficient tables fill more than twice the vector registers of the target has no h
// variant. Next to them are the kernels of the package that do the same multiply: mulNeon_10x4 on
// the inputs of the shape, whose headers the package pads to codeGenPadInputs, the pair of them for
// a shape wider than one kernel takes, and where the CPU has it, the SVE kernels of the same shape
// with the matrix built at the vector length of the CPU.
//
// The table is built when a test or a benchmark asks for it and not at the start of the program,
// because the vector length of the SVE kernels is only known once the init function of the package
// has read it from the CPU.
func testShapes() []shape {
	shapes := []shape{
		{
			name:    "4x4",
			inputs:  4,
			outputs: 4,
			calls: []call{
				codeGenCall("neon10x4", neonVectorLength, neonVectorLength, mulNeon_10x4, 4, 0, 4),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_4x4_mlir_u1h, 4, 0, 4),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_4x4_mlir_u1l, 4, 0, 4),
				codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_4x4_mlir_u2h, 4, 0, 4),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_4x4_mlir_u2l, 4, 0, 4),
				codeGenCall("mlir_u4h", 64, neonVectorLength, mulNeon_4x4_mlir_u4h, 4, 0, 4),
				codeGenCall("mlir_u4l", 64, neonVectorLength, mulNeon_4x4_mlir_u4l, 4, 0, 4),
			},
		},
		{
			name:    "5x4",
			inputs:  5,
			outputs: 4,
			calls: []call{
				codeGenCall("neon10x4", neonVectorLength, neonVectorLength, mulNeon_10x4, 5, 0, 4),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_5x4_mlir_u1h, 5, 0, 4),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_5x4_mlir_u1l, 5, 0, 4),
				codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_5x4_mlir_u2h, 5, 0, 4),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_5x4_mlir_u2l, 5, 0, 4),
				codeGenCall("mlir_u4h", 64, neonVectorLength, mulNeon_5x4_mlir_u4h, 5, 0, 4),
				codeGenCall("mlir_u4l", 64, neonVectorLength, mulNeon_5x4_mlir_u4l, 5, 0, 4),
			},
		},
		{
			name:    "6x4",
			inputs:  6,
			outputs: 4,
			calls: []call{
				codeGenCall("neon10x4", neonVectorLength, neonVectorLength, mulNeon_10x4, 6, 0, 4),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_6x4_mlir_u1h, 6, 0, 4),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_6x4_mlir_u1l, 6, 0, 4),
				codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_6x4_mlir_u2h, 6, 0, 4),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_6x4_mlir_u2l, 6, 0, 4),
				codeGenCall("mlir_u4h", 64, neonVectorLength, mulNeon_6x4_mlir_u4h, 6, 0, 4),
				codeGenCall("mlir_u4l", 64, neonVectorLength, mulNeon_6x4_mlir_u4l, 6, 0, 4),
			},
		},
		{
			name:    "7x4",
			inputs:  7,
			outputs: 4,
			calls: []call{
				codeGenCall("neon10x4", neonVectorLength, neonVectorLength, mulNeon_10x4, 7, 0, 4),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_7x4_mlir_u1h, 7, 0, 4),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_7x4_mlir_u1l, 7, 0, 4),
				codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_7x4_mlir_u2h, 7, 0, 4),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_7x4_mlir_u2l, 7, 0, 4),
				codeGenCall("mlir_u4h", 64, neonVectorLength, mulNeon_7x4_mlir_u4h, 7, 0, 4),
				codeGenCall("mlir_u4l", 64, neonVectorLength, mulNeon_7x4_mlir_u4l, 7, 0, 4),
			},
		},
		{
			name:    "8x4",
			inputs:  8,
			outputs: 4,
			calls: []call{
				codeGenCall("neon10x4", neonVectorLength, neonVectorLength, mulNeon_10x4, 8, 0, 4),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_8x4_mlir_u1h, 8, 0, 4),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_8x4_mlir_u1l, 8, 0, 4),
				codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_8x4_mlir_u2h, 8, 0, 4),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_8x4_mlir_u2l, 8, 0, 4),
				codeGenCall("mlir_u4h", 64, neonVectorLength, mulNeon_8x4_mlir_u4h, 8, 0, 4),
				codeGenCall("mlir_u4l", 64, neonVectorLength, mulNeon_8x4_mlir_u4l, 8, 0, 4),
			},
		},
		{
			// The 9 and 11 input kernels have no hoisted reads: the tables of those shapes do
			// not fit in 32 vector registers.
			name:    "9x4",
			inputs:  9,
			outputs: 4,
			calls: []call{
				codeGenCall("neon10x4", neonVectorLength, neonVectorLength, mulNeon_10x4, 9, 0, 4),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_9x4_mlir_u1l, 9, 0, 4),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_9x4_mlir_u2l, 9, 0, 4),
				codeGenCall("mlir_u4l", 64, neonVectorLength, mulNeon_9x4_mlir_u4l, 9, 0, 4),
			},
		},
		{
			name:    "11x4",
			inputs:  11,
			outputs: 4,
			calls: []call{
				callParts("avo", neonVectorLength, wideParts(mulNeon_10x4, mulNeon_10x4Xor, 11, neonVectorLength, neonVectorLength)...),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_11x4_mlir_u1l, 11, 0, 4),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_11x4_mlir_u2l, 11, 0, 4),
				codeGenCall("mlir_u4l", 64, neonVectorLength, mulNeon_11x4_mlir_u4l, 11, 0, 4),
			},
		},
		{
			name:    "12x4",
			inputs:  12,
			outputs: 4,
			calls: []call{
				callParts("avo", neonVectorLength, neon12x4Parts()...),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_12x4_mlir_u1l, 12, 0, 4),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_12x4_mlir_u2l, 12, 0, 4),
				codeGenCall("mlir_u4l", 64, neonVectorLength, mulNeon_12x4_mlir_u4l, 12, 0, 4),
			},
		},
		{
			name:    "12x1",
			inputs:  12,
			outputs: 1,
			calls: []call{
				callParts("avo", 64,
					codeGenCall("", 64, neonVectorLength, mulNeon_10x1_64, 10, 0, 1),
					codeGenCall("", 64, neonVectorLength, mulNeon_10x1_64Xor, 2, 10, 1)),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_12x1_mlir_u1h, 12, 0, 1),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_12x1_mlir_u1l, 12, 0, 1),
				codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_12x1_mlir_u2h, 12, 0, 1),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_12x1_mlir_u2l, 12, 0, 1),
			},
		},
		{
			name:    "12x2",
			inputs:  12,
			outputs: 2,
			calls: []call{
				callParts("avo", 64,
					codeGenCall("", 64, neonVectorLength, mulNeon_10x2_64, 10, 0, 2),
					codeGenCall("", 64, neonVectorLength, mulNeon_10x2_64Xor, 2, 10, 2)),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_12x2_mlir_u1h, 12, 0, 2),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_12x2_mlir_u1l, 12, 0, 2),
				codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_12x2_mlir_u2h, 12, 0, 2),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_12x2_mlir_u2l, 12, 0, 2),
			},
		},
		{
			name:    "12x3",
			inputs:  12,
			outputs: 3,
			calls: []call{
				callParts("avo", 64,
					codeGenCall("", 64, neonVectorLength, mulNeon_10x3_64, 10, 0, 3),
					codeGenCall("", 64, neonVectorLength, mulNeon_10x3_64Xor, 2, 10, 3)),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_12x3_mlir_u1l, 12, 0, 3),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_12x3_mlir_u2l, 12, 0, 3),
			},
		},
	}
	if defaultOptions.useSVE {
		// The SVE kernels of the package read the vector length of the CPU, which the init
		// function of the package read into the options, and one iteration covers two of them.
		// They exist for 4 outputs only.
		vl := defaultOptions.vectorLength
		for i := range shapes {
			sh := &shapes[i]
			if sh.outputs != 4 {
				continue
			}
			if sh.inputs <= codeGenMaxInputs {
				sh.calls = append(sh.calls, codeGenCall("sve10x4", 2*vl, vl, mulSve_10x4, sh.inputs, 0, 4))
				continue
			}
			sh.calls = append(sh.calls,
				callParts("sve", 2*vl, wideParts(mulSve_10x4, mulSve_10x4Xor, sh.inputs, 2*vl, vl)...))
		}
	}
	return shapes
}

// wideParts returns the calls the package makes for a shape of inputs inputs and 4 outputs, wider
// than the widest kernel of the code generation: fn on the first codeGenMaxInputs inputs and fnXor,
// which XORs into the outputs, on the rest, each with the matrix genCodeGenMatrix builds for its
// inputs. bytes is what one iteration of the pair covers and vectorLength is the one its matrix is
// built with.
func wideParts(fn, fnXor kernel, inputs, bytes, vectorLength int) []call {
	first := min(inputs, codeGenMaxInputs)
	return []call{
		codeGenCall("", bytes, vectorLength, fn, first, 0, 4),
		codeGenCall("", bytes, vectorLength, fnXor, inputs-first, first, 4),
	}
}

// neon12x4Parts are the parts of what the package runs for 12 inputs and 4 outputs, the pair of the
// 10x4 kernels of the code generation.
func neon12x4Parts() []call {
	return wideParts(mulNeon_10x4, mulNeon_10x4Xor, 12, neonVectorLength, neonVectorLength)
}

// skipUnlessKernels skips a test or benchmark of the NEON kernels on a CPU that has no path for
// them.
func skipUnlessKernels(t testing.TB) {
	if !defaultOptions.useNEON {
		t.Skip("NEON not supported")
	}
	if !codeGen {
		t.Skip("generated kernels not built")
	}
}
