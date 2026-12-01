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

// codeGenAddCall returns the call of the kernel fn of the add form: the kernel reads each of its
// outputs where it writes it and XORs its result into the bytes that stood there, which is what
// checkXorWritten of the test compares against.
func codeGenAddCall(name string, bytes, vectorLength int, fn kernel, inputs, inIdx, outputs int) call {
	c := codeGenCall(name, bytes, vectorLength, fn, inputs, inIdx, outputs)
	c.add = true
	return c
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
			// EncodeIdx of an encoder of four parity shards adds the parity of one data shard
			// at a time, which is a multiply of one input by four outputs that XORs into the
			// parity. The package runs galMulSliceXor of each output over the shard in turn.
			name:    "1x4",
			inputs:  1,
			outputs: 4,
			calls: []call{
				codeGenAddCall("mlir_u1h_xor", 16, neonVectorLength, mulNeon_1x4_mlir_u1h_xor, 1, 0, 4),
				codeGenAddCall("mlir_u1l_xor", 16, neonVectorLength, mulNeon_1x4_mlir_u1l_xor, 1, 0, 4),
				codeGenAddCall("mlir_u2h_xor", 32, neonVectorLength, mulNeon_1x4_mlir_u2h_xor, 1, 0, 4),
				codeGenAddCall("mlir_u2l_xor", 32, neonVectorLength, mulNeon_1x4_mlir_u2l_xor, 1, 0, 4),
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
				codeGenAddCall("mlir_u1h_xor", 16, neonVectorLength, mulNeon_12x1_mlir_u1h_xor, 12, 0, 1),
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
				codeGenAddCall("mlir_u1h_xor", 16, neonVectorLength, mulNeon_12x2_mlir_u1h_xor, 12, 0, 2),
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
				codeGenAddCall("mlir_u1l_xor", 16, neonVectorLength, mulNeon_12x3_mlir_u1l_xor, 12, 0, 3),
			},
		},
		{
			name:    "2x2",
			inputs:  2,
			outputs: 2,
			calls: []call{
				codeGenCall("neon10x2", 64, neonVectorLength, mulNeon_10x2_64, 2, 0, 2),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_2x2_mlir_u1h, 2, 0, 2),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_2x2_mlir_u2l, 2, 0, 2),
			},
		},
		{
			name:    "3x2",
			inputs:  3,
			outputs: 2,
			calls: []call{
				codeGenCall("neon10x2", 64, neonVectorLength, mulNeon_10x2_64, 3, 0, 2),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_3x2_mlir_u1h, 3, 0, 2),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_3x2_mlir_u2l, 3, 0, 2),
			},
		},
		{
			name:    "11x2",
			inputs:  11,
			outputs: 2,
			calls: []call{
				callParts("neon", 64,
					codeGenCall("", 64, neonVectorLength, mulNeon_10x2_64, 10, 0, 2),
					codeGenCall("", 64, neonVectorLength, mulNeon_10x2_64Xor, 1, 10, 2)),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_11x2_mlir_u1h, 11, 0, 2),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_11x2_mlir_u2l, 11, 0, 2),
			},
		},
		{
			name:    "13x2",
			inputs:  13,
			outputs: 2,
			calls: []call{
				callParts("neon", 64,
					codeGenCall("", 64, neonVectorLength, mulNeon_10x2_64, 10, 0, 2),
					codeGenCall("", 64, neonVectorLength, mulNeon_10x2_64Xor, 3, 10, 2)),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_13x2_mlir_u1h, 13, 0, 2),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_13x2_mlir_u2l, 13, 0, 2),
			},
		},
		{
			name:    "14x2",
			inputs:  14,
			outputs: 2,
			calls: []call{
				callParts("neon", 64,
					codeGenCall("", 64, neonVectorLength, mulNeon_10x2_64, 10, 0, 2),
					codeGenCall("", 64, neonVectorLength, mulNeon_10x2_64Xor, 4, 10, 2)),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_14x2_mlir_u1h, 14, 0, 2),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_14x2_mlir_u2l, 14, 0, 2),
			},
		},
		{
			name:    "2x3",
			inputs:  2,
			outputs: 3,
			calls: []call{
				codeGenCall("neon10x3", 64, neonVectorLength, mulNeon_10x3_64, 2, 0, 3),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_2x3_mlir_u1h, 2, 0, 3),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_2x3_mlir_u2l, 2, 0, 3),
			},
		},
		{
			name:    "3x3",
			inputs:  3,
			outputs: 3,
			calls: []call{
				codeGenCall("neon10x3", 64, neonVectorLength, mulNeon_10x3_64, 3, 0, 3),
				codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_3x3_mlir_u1h, 3, 0, 3),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_3x3_mlir_u2l, 3, 0, 3),
			},
		},
		{
			name:    "11x3",
			inputs:  11,
			outputs: 3,
			calls: []call{
				callParts("neon", 64,
					codeGenCall("", 64, neonVectorLength, mulNeon_10x3_64, 10, 0, 3),
					codeGenCall("", 64, neonVectorLength, mulNeon_10x3_64Xor, 1, 10, 3)),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_11x3_mlir_u1l, 11, 0, 3),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_11x3_mlir_u2l, 11, 0, 3),
			},
		},
		{
			name:    "13x3",
			inputs:  13,
			outputs: 3,
			calls: []call{
				callParts("neon", 64,
					codeGenCall("", 64, neonVectorLength, mulNeon_10x3_64, 10, 0, 3),
					codeGenCall("", 64, neonVectorLength, mulNeon_10x3_64Xor, 3, 10, 3)),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_13x3_mlir_u1l, 13, 0, 3),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_13x3_mlir_u2l, 13, 0, 3),
			},
		},
		{
			name:    "14x3",
			inputs:  14,
			outputs: 3,
			calls: []call{
				callParts("neon", 64,
					codeGenCall("", 64, neonVectorLength, mulNeon_10x3_64, 10, 0, 3),
					codeGenCall("", 64, neonVectorLength, mulNeon_10x3_64Xor, 4, 10, 3)),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_14x3_mlir_u1l, 14, 0, 3),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_14x3_mlir_u2l, 14, 0, 3),
			},
		},
		{
			name:    "8x8",
			inputs:  8,
			outputs: 8,
			calls: []call{
				codeGenCall("neon10x8", neonVectorLength, neonVectorLength, mulNeon_10x8, 8, 0, 8),
				codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_8x8_mlir_u1l, 8, 0, 8),
				codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_8x8_mlir_u2l, 8, 0, 8),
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
	shapes = append(shapes, neonReconShapes()...)
	return shapes
}

// armReconCase is the rebuild of lost shards of one server layout: the multiply of the inputs data
// surviving shards by one row of the decode matrix per outputs lost shard, the kernels of the
// package that do it, and the kernel of the table that the dispatch runs for the shape. The 64 byte
// kernels of the code generation take 10 input headers whatever the width of the shape, so a single
// kernel of them serves a shape of up to 10 inputs, and a wider shape runs the pair of the kernel
// and its form that XORs into the outputs.
type armReconCase struct {
	name            string
	inputs, outputs int
	neon, sve       kernel
	xor, sveXor     kernel
	mlir            call
}

// reconCases are the rebuilds of the servers of 4 to 11 data shards and 4 parity shards that lost
// one to three shards. Every shape of 11 inputs takes the pair of kernels. The call of the table is
// named as its row of gf256Table is named, so that the table and this test of it move together.
var reconCases = []armReconCase{
	{
		name: "4x1", inputs: 4, outputs: 1,
		neon: mulNeon_10x1_64, sve: mulSve_10x1_64, xor: mulNeon_10x1_64Xor,
		mlir: codeGenCall("mlir_u2l", 32, neonVectorLength, mulNeon_4x1_mlir_u2l, 4, 0, 1),
	},
	{
		name: "4x2", inputs: 4, outputs: 2,
		neon: mulNeon_10x2_64, sve: mulSve_10x2_64, xor: mulNeon_10x2_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_4x2_mlir_u2h, 4, 0, 2),
	},
	{
		name: "4x3", inputs: 4, outputs: 3,
		neon: mulNeon_10x3_64, sve: mulSve_10x3_64, xor: mulNeon_10x3_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_4x3_mlir_u2h, 4, 0, 3),
	},
	{
		name: "5x1", inputs: 5, outputs: 1,
		neon: mulNeon_10x1_64, sve: mulSve_10x1_64, xor: mulNeon_10x1_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_5x1_mlir_u2h, 5, 0, 1),
	},
	{
		name: "5x2", inputs: 5, outputs: 2,
		neon: mulNeon_10x2_64, sve: mulSve_10x2_64, xor: mulNeon_10x2_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_5x2_mlir_u2h, 5, 0, 2),
	},
	{
		name: "5x3", inputs: 5, outputs: 3,
		neon: mulNeon_10x3_64, sve: mulSve_10x3_64, xor: mulNeon_10x3_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_5x3_mlir_u2h, 5, 0, 3),
	},
	{
		name: "6x1", inputs: 6, outputs: 1,
		neon: mulNeon_10x1_64, sve: mulSve_10x1_64, xor: mulNeon_10x1_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_6x1_mlir_u2h, 6, 0, 1),
	},
	{
		name: "6x2", inputs: 6, outputs: 2,
		neon: mulNeon_10x2_64, sve: mulSve_10x2_64, xor: mulNeon_10x2_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_6x2_mlir_u2h, 6, 0, 2),
	},
	{
		name: "6x3", inputs: 6, outputs: 3,
		neon: mulNeon_10x3_64, sve: mulSve_10x3_64, xor: mulNeon_10x3_64Xor,
		mlir: codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_6x3_mlir_u1h, 6, 0, 3),
	},
	{
		name: "7x1", inputs: 7, outputs: 1,
		neon: mulNeon_10x1_64, sve: mulSve_10x1_64, xor: mulNeon_10x1_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_7x1_mlir_u2h, 7, 0, 1),
	},
	{
		name: "7x2", inputs: 7, outputs: 2,
		neon: mulNeon_10x2_64, sve: mulSve_10x2_64, xor: mulNeon_10x2_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_7x2_mlir_u2h, 7, 0, 2),
	},
	{
		name: "7x3", inputs: 7, outputs: 3,
		neon: mulNeon_10x3_64, sve: mulSve_10x3_64, xor: mulNeon_10x3_64Xor,
		mlir: codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_7x3_mlir_u1h, 7, 0, 3),
	},
	{
		name: "8x1", inputs: 8, outputs: 1,
		neon: mulNeon_10x1_64, sve: mulSve_10x1_64, xor: mulNeon_10x1_64Xor,
		mlir: codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_8x1_mlir_u1h, 8, 0, 1),
	},
	{
		name: "8x2", inputs: 8, outputs: 2,
		neon: mulNeon_10x2_64, sve: mulSve_10x2_64, xor: mulNeon_10x2_64Xor,
		mlir: codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_8x2_mlir_u1h, 8, 0, 2),
	},
	{
		name: "8x3", inputs: 8, outputs: 3,
		neon: mulNeon_10x3_64, sve: mulSve_10x3_64, xor: mulNeon_10x3_64Xor,
		mlir: codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_8x3_mlir_u1h, 8, 0, 3),
	},
	{
		name: "9x1", inputs: 9, outputs: 1,
		neon: mulNeon_10x1_64, sve: mulSve_10x1_64, xor: mulNeon_10x1_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_9x1_mlir_u2h, 9, 0, 1),
	},
	{
		name: "9x2", inputs: 9, outputs: 2,
		neon: mulNeon_10x2_64, sve: mulSve_10x2_64, xor: mulNeon_10x2_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_9x2_mlir_u2h, 9, 0, 2),
	},
	{
		name: "9x3", inputs: 9, outputs: 3,
		neon: mulNeon_10x3_64, sve: mulSve_10x3_64, xor: mulNeon_10x3_64Xor,
		mlir: codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_9x3_mlir_u1h, 9, 0, 3),
	},
	{
		name: "10x1", inputs: 10, outputs: 1,
		neon: mulNeon_10x1_64, sve: mulSve_10x1_64, xor: mulNeon_10x1_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_10x1_mlir_u2h, 10, 0, 1),
	},
	{
		name: "10x2", inputs: 10, outputs: 2,
		neon: mulNeon_10x2_64, sve: mulSve_10x2_64, xor: mulNeon_10x2_64Xor,
		mlir: codeGenCall("mlir_u2h", 32, neonVectorLength, mulNeon_10x2_mlir_u2h, 10, 0, 2),
	},
	{
		name: "10x3", inputs: 10, outputs: 3,
		neon: mulNeon_10x3_64, sve: mulSve_10x3_64, xor: mulNeon_10x3_64Xor,
		mlir: codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_10x3_mlir_u1h, 10, 0, 3),
	},
	{
		name: "11x1", inputs: 11, outputs: 1,
		neon: mulNeon_10x1_64, sve: mulSve_10x1_64,
		xor: mulNeon_10x1_64Xor, sveXor: mulSve_10x1_64Xor,
		mlir: codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_11x1_mlir_u1h, 11, 0, 1),
	},
	{
		name: "11x2", inputs: 11, outputs: 2,
		neon: mulNeon_10x2_64, sve: mulSve_10x2_64,
		xor: mulNeon_10x2_64Xor, sveXor: mulSve_10x2_64Xor,
		mlir: codeGenCall("mlir_u1h", 16, neonVectorLength, mulNeon_11x2_mlir_u1h, 11, 0, 2),
	},
	{
		// The shape has no hoisted kernel: the 66 coefficient tables of it do not fit in 32
		// vector registers, so the knob search offers the reads inside the loop only.
		name: "11x3", inputs: 11, outputs: 3,
		neon: mulNeon_10x3_64, sve: mulSve_10x3_64,
		xor: mulNeon_10x3_64Xor, sveXor: mulSve_10x3_64Xor,
		mlir: codeGenCall("mlir_u1l", 16, neonVectorLength, mulNeon_11x3_mlir_u1l, 11, 0, 3),
	},
}

// neonReconShapes returns the shape of every rebuild case: the call of the package that does the
// multiply, its SVE pair where the CPU has SVE, and the kernel of the table that runs for it.
func neonReconShapes() []shape {
	shapes := make([]shape, 0, len(reconCases))
	for _, rc := range reconCases {
		sh := shape{name: rc.name, inputs: rc.inputs, outputs: rc.outputs}
		if rc.inputs <= codeGenMaxInputs {
			sh.calls = append(sh.calls,
				codeGenCall("avo", 64, neonVectorLength, rc.neon, rc.inputs, 0, rc.outputs))
			if defaultOptions.useSVE {
				sh.calls = append(sh.calls,
					codeGenCall("sve", 64, defaultOptions.vectorLength, rc.sve, rc.inputs, 0, rc.outputs))
			}
		} else {
			// The package runs the kernel of 10 inputs on the first ten and the form of it
			// that XORs into the outputs on the rest.
			sh.calls = append(sh.calls,
				callParts("avo", 64,
					codeGenCall("", 64, neonVectorLength, rc.neon, codeGenMaxInputs, 0, rc.outputs),
					codeGenCall("", 64, neonVectorLength, rc.xor, rc.inputs-codeGenMaxInputs, codeGenMaxInputs, rc.outputs)))
			if defaultOptions.useSVE {
				sh.calls = append(sh.calls,
					callParts("sve", 64,
						codeGenCall("", 64, defaultOptions.vectorLength, rc.sve, codeGenMaxInputs, 0, rc.outputs),
						codeGenCall("", 64, defaultOptions.vectorLength, rc.sveXor, rc.inputs-codeGenMaxInputs, codeGenMaxInputs, rc.outputs)))
			}
		}
		sh.calls = append(sh.calls, rc.mlir)
		shapes = append(shapes, sh)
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
