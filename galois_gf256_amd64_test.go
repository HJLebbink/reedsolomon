//go:build !appengine && !noasm && !nogen && !nopshufb && gc

// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package reedsolomon

import (
	"bytes"
	"math/rand/v2"
	"testing"
)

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

// gfniAddCall returns the call of the kernel fn of the add form: the kernel reads each of its
// outputs where it writes it and XORs its result into the bytes that stood there, which is what
// checkWritten of the test compares against.
func gfniAddCall(name string, bytes int, fn kernel, inputs, inIdx, outputs int) call {
	c := gfniCall(name, bytes, fn, inputs, inIdx, outputs)
	c.add = true
	return c
}

// testShapes returns the shapes of the table: every generated kernel of the table of the lower
// command, with both settings of the U knob, the data vectors of one input per iteration, and both
// of the H knob, which is h for the coefficients read before the block loop and l for the reads
// inside it. Next to them is the avo kernel of the package that does the same multiply, and, on a
// CPU that has GFNI on the 256-bit registers, the kernels of that target of the shape.
func testShapes() []shape {
	shapes := []shape{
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
				// The masked kernel of the row, which the dispatch hands the bytes the kernels
				// above leave below their last whole iteration. Its iteration is one data vector,
				// so it is checked over the whole range like a kernel of U=1.
				gfniCall("mlir_tail_h", 1, mulGFNI_4x4_64_tail_h, 4, 0, 4),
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
				// The masked kernel of the row, which takes the bytes below the last whole
				// iteration of the kernels above.
				gfniCall("mlir_tail_l", 1, mulGFNI_11x4_64_tail_l, 11, 0, 4),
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
				// The masked kernel of the row, which takes the bytes below the last whole
				// iteration of the kernels above.
				gfniCall("mlir_tail_l", 1, mulGFNI_12x4_64_tail_l, 12, 0, 4),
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
				gfniAddCall("mlir_u1h_xor", 64, mulGFNI_1x4_64_mlir_u1h_xor, 1, 0, 4),
				gfniAddCall("mlir_u1l_xor", 64, mulGFNI_1x4_64_mlir_u1l_xor, 1, 0, 4),
				gfniAddCall("mlir_u2h_xor", 128, mulGFNI_1x4_64_mlir_u2h_xor, 1, 0, 4),
				gfniAddCall("mlir_u2l_xor", 128, mulGFNI_1x4_64_mlir_u2l_xor, 1, 0, 4),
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
				gfniAddCall("mlir_u2h_xor", 128, mulGFNI_12x1_64_mlir_u2h_xor, 12, 0, 1),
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
				gfniAddCall("mlir_u2h_xor", 128, mulGFNI_12x2_64_mlir_u2h_xor, 12, 0, 2),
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
				gfniAddCall("mlir_u2l_xor", 128, mulGFNI_12x3_64_mlir_u2l_xor, 12, 0, 3),
			},
		},
		{
			name:    "11x2",
			inputs:  11,
			outputs: 2,
			calls: []call{
				callParts("avo", 64,
					gfniCall("", 64, mulGFNI_10x2_64, 10, 0, 2),
					gfniCall("", 64, mulGFNI_1x2_64Xor, 1, 10, 2)),
				gfniCall("mlir_u2h", 128, mulGFNI_11x2_64_mlir_u2h, 11, 0, 2),
				gfniCall("mlir_u2l", 128, mulGFNI_11x2_64_mlir_u2l, 11, 0, 2),
			},
		},
		{
			name:    "13x2",
			inputs:  13,
			outputs: 2,
			calls: []call{
				callParts("avo", 64,
					gfniCall("", 64, mulGFNI_10x2_64, 10, 0, 2),
					gfniCall("", 64, mulGFNI_3x2_64Xor, 3, 10, 2)),
				gfniCall("mlir_u2h", 128, mulGFNI_13x2_64_mlir_u2h, 13, 0, 2),
				gfniCall("mlir_u2l", 128, mulGFNI_13x2_64_mlir_u2l, 13, 0, 2),
			},
		},
		{
			name:    "14x2",
			inputs:  14,
			outputs: 2,
			calls: []call{
				callParts("avo", 64,
					gfniCall("", 64, mulGFNI_10x2_64, 10, 0, 2),
					gfniCall("", 64, mulGFNI_4x2_64Xor, 4, 10, 2)),
				gfniCall("mlir_u2h", 128, mulGFNI_14x2_64_mlir_u2h, 14, 0, 2),
				gfniCall("mlir_u2l", 128, mulGFNI_14x2_64_mlir_u2l, 14, 0, 2),
			},
		},
		{
			name:    "11x3",
			inputs:  11,
			outputs: 3,
			calls: []call{
				callParts("avo", 64,
					gfniCall("", 64, mulGFNI_10x3_64, 10, 0, 3),
					gfniCall("", 64, mulGFNI_1x3_64Xor, 1, 10, 3)),
				gfniCall("mlir_u2h", 128, mulGFNI_11x3_64_mlir_u2h, 11, 0, 3),
				gfniCall("mlir_u2l", 128, mulGFNI_11x3_64_mlir_u2l, 11, 0, 3),
			},
		},
		{
			name:    "13x3",
			inputs:  13,
			outputs: 3,
			calls: []call{
				callParts("avo", 64,
					gfniCall("", 64, mulGFNI_10x3_64, 10, 0, 3),
					gfniCall("", 64, mulGFNI_3x3_64Xor, 3, 10, 3)),
				gfniCall("mlir_u2h", 128, mulGFNI_13x3_64_mlir_u2h, 13, 0, 3),
				gfniCall("mlir_u2l", 128, mulGFNI_13x3_64_mlir_u2l, 13, 0, 3),
			},
		},
	}
	shapes = append(shapes, gfniReconShapes()...)
	for i := range shapes {
		shapes[i].calls = append(shapes[i].calls, gfni256TableCalls[shapes[i].name]...)
	}
	return shapes
}

// reconCase is the rebuild of lost shards of one server layout: the multiply of the inputs data
// surviving shards by one row of the decode matrix per outputs lost shard, the call of the package
// that does it, and the kernel of the table that the dispatch runs for the shape. The name of that
// kernel is the name of its row of gf256Table, so that the table and this test of it move together.
type reconCase struct {
	name            string
	inputs, outputs int
	avo             call
	mlir            call
}

// reconCases are the rebuilds that have a row of the table: those of a server of 11 data shards and
// 4 parity shards that lost one to three shards. The package has no kernel wider than 10 inputs and
// runs the 10x<outputs> kernel on the first ten inputs and the 1x<outputs> kernel that XORs into the
// outputs on the last one, which is the call the generated kernel of the shape is timed against and
// beats; for 4 to 10 inputs it has a kernel of exactly that width and the generated one runs no
// faster with it, so those shapes have neither a row nor a case here.
var reconCases = []reconCase{
	{
		// The package runs the 10x<outputs> kernel on the first ten inputs and the
		// 1x<outputs> kernel that XORs into the outputs on the last one.
		name: "11x1", inputs: 11, outputs: 1,
		avo: callParts("avo", 64,
			gfniCall("", 64, mulGFNI_10x1_64, 10, 0, 1),
			gfniCall("", 64, mulGFNI_1x1_64Xor, 1, 10, 1)),
		mlir: gfniCall("mlir_u2h", 128, mulGFNI_11x1_64_mlir_u2h, 11, 0, 1),
	},
	{
		name: "11x2", inputs: 11, outputs: 2,
		avo: callParts("avo", 64,
			gfniCall("", 64, mulGFNI_10x2_64, 10, 0, 2),
			gfniCall("", 64, mulGFNI_1x2_64Xor, 1, 10, 2)),
		mlir: gfniCall("mlir_u2h", 128, mulGFNI_11x2_64_mlir_u2h, 11, 0, 2),
	},
	{
		name: "11x3", inputs: 11, outputs: 3,
		avo: callParts("avo", 64,
			gfniCall("", 64, mulGFNI_10x3_64, 10, 0, 3),
			gfniCall("", 64, mulGFNI_1x3_64Xor, 1, 10, 3)),
		mlir: gfniCall("mlir_u2h", 128, mulGFNI_11x3_64_mlir_u2h, 11, 0, 3),
	},
}

// gfniReconShapes returns the shape of every rebuild case: the call of the package that does the
// multiply and the kernel of the table that runs for it.
func gfniReconShapes() []shape {
	shapes := make([]shape, 0, len(reconCases))
	for _, rc := range reconCases {
		shapes = append(shapes, shape{
			name:    rc.name,
			inputs:  rc.inputs,
			outputs: rc.outputs,
			calls:   []call{rc.avo, rc.mlir},
		})
	}
	return shapes
}

// gfni256TableCalls are the kernels of the 256-bit GFNI target of the shapes its table covers, by
// shape name. The kernels hold 32-byte vectors and reach for GFNI, so the shapes of the table hold
// no call of them on a CPU that has neither.
var gfni256TableCalls = map[string][]call{}

func init() {
	if !gf256Gfni256CPU {
		return
	}
	gfni256TableCalls["4x4"] = []call{
		gfniCall("gfni256_u1h", 32, mulGFNI256_4x4_32_mlir_u1h, 4, 0, 4),
		gfniCall("gfni256_u1l", 32, mulGFNI256_4x4_32_mlir_u1l, 4, 0, 4),
		gfniCall("gfni256_u2l", 64, mulGFNI256_4x4_32_mlir_u2l, 4, 0, 4),
	}
	gfni256TableCalls["10x4"] = []call{
		gfniCall("gfni256_u2l", 64, mulGFNI256_10x4_32_mlir_u2l, 10, 0, 4),
		gfniCall("gfni256_u4l", 128, mulGFNI256_10x4_32_mlir_u4l, 10, 0, 4),
	}
	gfni256TableCalls["12x4"] = []call{
		gfniCall("gfni256_u2l", 64, mulGFNI256_12x4_32_mlir_u2l, 12, 0, 4),
		gfniCall("gfni256_u4l", 128, mulGFNI256_12x4_32_mlir_u4l, 12, 0, 4),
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

// tailRows are the masked kernels of the dispatch table: the kernel of the bytes a call leaves below
// its last whole iteration. iteration is the bytes one iteration of the kernel the masked one stands
// in for covers, so the remainders the dispatch can hand the masked kernel are those below it, and
// cbit tells the kernels that hold the coefficients of the default matrix of the shape and read no
// matrix of their own.
var tailRows = []struct {
	name      string
	inputs    int
	iteration int
	cbit      bool
	fn        kernel
}{
	{name: "4x4/tail_h", inputs: 4, iteration: 64, fn: mulGFNI_4x4_64_tail_h},
	{name: "11x4/tail_l", inputs: 11, iteration: 128, fn: mulGFNI_11x4_64_tail_l},
	{name: "12x4/tail_l", inputs: 12, iteration: 128, fn: mulGFNI_12x4_64_tail_l},
	{name: "11x4/cbit_tail", inputs: 11, iteration: 128, cbit: true, fn: mulGFNI_11x4_64_cbit_tail},
	{name: "12x4/cbit145_tail", inputs: 12, iteration: 128, cbit: true, fn: mulGFNI_12x4_64_cbit145_tail},
}

// tailBeyond is the count of bytes written past the end of a masked call to find out whether the
// call reached them: more than the widest data vector of an iteration, so that a masked access that
// let a whole vector through is caught.
const tailBeyond = 128

// TestGF256TailBytes runs every masked kernel over every remainder the dispatch hands it, from one
// byte to the last one below a whole iteration of the kernel it stands in for and the first two
// above it, and checks three things at each. The bytes it wrote are those galMultiply gives. No
// byte at or above start+n of an output holds anything but the pattern of gf256FillPattern, which is
// what checkWritten of the shared harness says. And the bytes of the range at or above start+n of
// the inputs are of no consequence, which is shown by running every call twice over the same bytes
// with the range past the end filled with two different values: a kernel that read a byte beyond the
// end of the call would answer the two runs differently, and one of the two would miss the reference.
func TestGF256TailBytes(t *testing.T) {
	skipUnlessKernels(t)
	for _, row := range tailRows {
		t.Run(row.name, func(t *testing.T) {
			r := rand.New(rand.NewPCG(uint64(row.inputs)*0x9e3779b1, 0x5eed))
			coef := gf256CbitTable(row.inputs, cbitOut)
			var matrix []uint64
			if !row.cbit {
				coef = randomCoef(r, shape{inputs: row.inputs, outputs: cbitOut})
				matrix = genGFNIMatrix(coef, row.inputs, 0, cbitOut, make([]uint64, row.inputs*cbitOut))
			}
			for _, start := range kernelTestStarts {
				seed := randomInputs(r, row.inputs, start+row.iteration+tailBeyond+1)
				for n := 1; n <= row.iteration+1; n++ {
					for _, beyond := range []byte{0x00, 0xff} {
						in := make([][]byte, row.inputs)
						for j := range in {
							in[j] = bytes.Clone(seed[j])
							for k := range in[j][start+n:] {
								in[j][start+n+k] = beyond
							}
						}
						out := make([][]byte, cbitOut)
						for i := range out {
							out[i] = make([]byte, start+n+tailBeyond)
							gf256FillPattern(out[i], i)
						}
						row.fn(matrix, in, out, start, n)
						want := gf256Reference(coef, in, start, n)
						for i := range out {
							if got := out[i][start : start+n]; !bytes.Equal(got, want[i]) {
								t.Errorf("%d bytes at %d with %02x beyond: output %d: got %x, want %x",
									n, start, beyond, i, firstDiff(got, want[i]), want[i][:min(64, len(want[i]))])
							}
							for k, b := range out[i] {
								if k >= start && k < start+n {
									continue
								}
								if pattern := byte(k*7 + i + 1); b != pattern {
									t.Fatalf("%d bytes at %d: output %d: byte %d outside the written range changed: got %02x, want %02x",
										n, start, i, k, b, pattern)
								}
							}
						}
						for j := range in {
							for k := range in[j][start+n:] {
								if in[j][start+n+k] != beyond {
									t.Errorf("%d bytes at %d: input %d: byte %d above the end of the call was written: got %02x, want %02x",
										n, start, j, start+n+k, in[j][start+n+k], beyond)
								}
							}
						}
					}
				}
			}
		})
	}
}
