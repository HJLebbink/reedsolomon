// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "github.com/klauspost/cpuid/v2"

// The dispatch tables of the GF(2^8) matrix kernels that the MLIR lowering writes for NEON. The
// kernels of gf256Table are built for the Cortex-X925 with SHA3 on, so they hold the three-way XOR
// eor3. The kernels of gf256NoSHA3Table are the same kernels built for the Neoverse N1 with SHA3
// off, so they hold plain XORs. Both tables are preferred over the SVE kernels of the same shape:
// where SVE is present it runs at 128 bits here, which measures the same as NEON.

// gf256Matrix is the element of the matrix a kernel of the table reads: the two 16-byte nibble
// tables of input j by output i in the block of 64 bytes at matrix[64*(j*outputs+i):], the way
// genCodeGenMatrix fills it at gf256NeonTableVector.
type gf256Matrix = byte

// gf256NeonTableVector is the vector length the kernels of the table read their coefficient
// tables at: the block of one input and one output holds the 16-byte table of the low nibble
// twice and that of the high nibble twice after it. The SVE kernels of the package read a
// block per vector length of the CPU, which is 16 bytes where SVE runs at 128 bits, so the
// tables of a kernel call are never built with r.o.vectorLength.
const gf256NeonTableVector = 32

// gf256CPU tells whether the CPU has the features the kernels of gf256Table are built with.
// They hold eor3, so they need SHA3 beside Advanced SIMD.
var gf256CPU = cpuid.CPU.Supports(cpuid.ASIMD, cpuid.SHA3)

// gf256NoSHA3CPU tells whether the CPU can run the kernels of gf256NoSHA3Table, which need
// Advanced SIMD only. A CPU with SHA3 passes too, but gf256Rows gives it gf256Table.
var gf256NoSHA3CPU = cpuid.CPU.Supports(cpuid.ASIMD)

// gf256Table is the dispatch table of a CPU with SHA3: the fastest kernel of each shape the
// lowering covers, measured at the shard sizes a storage server runs. The rows of a shape stand in
// the order they are preferred, so a row whose cbit field is set comes before the generic row of
// the same shape and serves the calls it is allowed to serve first.
var gf256Table = []gf256KernelEntry{
	{name: "mulNeon_12x4_cbit_u1", inputs: 12, outputs: 4, bytes: 16, cbit: true, kernel: mulNeon_12x4_cbit_u1},
	{name: "mulNeon_12x4_mlir_u1l", inputs: 12, outputs: 4, bytes: 16, kernel: mulNeon_12x4_mlir_u1l},
	{name: "mulNeon_12x3_mlir_u1l", inputs: 12, outputs: 3, bytes: 16, kernel: mulNeon_12x3_mlir_u1l},
	{name: "mulNeon_12x2_mlir_u1h", inputs: 12, outputs: 2, bytes: 16, kernel: mulNeon_12x2_mlir_u1h},
	{name: "mulNeon_12x1_mlir_u1h", inputs: 12, outputs: 1, bytes: 16, kernel: mulNeon_12x1_mlir_u1h},
	{name: "mulNeon_4x4_mlir_u2h", inputs: 4, outputs: 4, bytes: 32, kernel: mulNeon_4x4_mlir_u2h},
	{name: "mulNeon_5x4_mlir_u1h", inputs: 5, outputs: 4, bytes: 16, kernel: mulNeon_5x4_mlir_u1h},
	{name: "mulNeon_6x4_mlir_u1h", inputs: 6, outputs: 4, bytes: 16, kernel: mulNeon_6x4_mlir_u1h},
	{name: "mulNeon_7x4_mlir_u1h", inputs: 7, outputs: 4, bytes: 16, kernel: mulNeon_7x4_mlir_u1h},
	{name: "mulNeon_8x4_mlir_u1h", inputs: 8, outputs: 4, bytes: 16, kernel: mulNeon_8x4_mlir_u1h},
	{name: "mulNeon_9x4_mlir_u1l", inputs: 9, outputs: 4, bytes: 16, kernel: mulNeon_9x4_mlir_u1l},
	{name: "mulNeon_11x4_mlir_u2l", inputs: 11, outputs: 4, bytes: 32, kernel: mulNeon_11x4_mlir_u2l},
	// The kernels of the code generation these rows replace always read codeGenPadInputs input
	// headers, so a set with two parity shards and two data shards does the work of twenty
	// coefficients today where it needs four. The rows of the sets above ten data shards replace
	// the pair of kernels of ten inputs that the wide shapes run today.
	{name: "mulNeon_2x2_mlir_u2l", inputs: 2, outputs: 2, bytes: 32, kernel: mulNeon_2x2_mlir_u2l},
	{name: "mulNeon_3x2_mlir_u2l", inputs: 3, outputs: 2, bytes: 32, kernel: mulNeon_3x2_mlir_u2l},
	{name: "mulNeon_11x2_mlir_u1h", inputs: 11, outputs: 2, bytes: 16, kernel: mulNeon_11x2_mlir_u1h},
	{name: "mulNeon_13x2_mlir_u2l", inputs: 13, outputs: 2, bytes: 32, kernel: mulNeon_13x2_mlir_u2l},
	{name: "mulNeon_14x2_mlir_u2l", inputs: 14, outputs: 2, bytes: 32, kernel: mulNeon_14x2_mlir_u2l},
	{name: "mulNeon_2x3_mlir_u1h", inputs: 2, outputs: 3, bytes: 16, kernel: mulNeon_2x3_mlir_u1h},
	{name: "mulNeon_3x3_mlir_u1h", inputs: 3, outputs: 3, bytes: 16, kernel: mulNeon_3x3_mlir_u1h},
	{name: "mulNeon_11x3_mlir_u1l", inputs: 11, outputs: 3, bytes: 16, kernel: mulNeon_11x3_mlir_u1l},
	{name: "mulNeon_13x3_mlir_u1l", inputs: 13, outputs: 3, bytes: 16, kernel: mulNeon_13x3_mlir_u1l},
	{name: "mulNeon_14x3_mlir_u2l", inputs: 14, outputs: 3, bytes: 32, kernel: mulNeon_14x3_mlir_u2l},
	{name: "mulNeon_8x8_mlir_u1l", inputs: 8, outputs: 8, bytes: 16, kernel: mulNeon_8x8_mlir_u1l},
	// The rebuild of a server of 4 to 11 data shards that lost one to three shards, timed at the
	// shard size a 1 MiB block gives the server. The variant of a shape is the one that ran fastest
	// over a shard of that size on the Cortex X925, the core the kernels of this table are built
	// for. The 66 coefficient tables of 11x3 do not fit in 32 vector registers, so that shape has
	// no kernel with the coefficients read before the block loop.
	{name: "mulNeon_4x1_mlir_u2l", inputs: 4, outputs: 1, bytes: 32, kernel: mulNeon_4x1_mlir_u2l},
	{name: "mulNeon_4x2_mlir_u2h", inputs: 4, outputs: 2, bytes: 32, kernel: mulNeon_4x2_mlir_u2h},
	{name: "mulNeon_4x3_mlir_u2h", inputs: 4, outputs: 3, bytes: 32, kernel: mulNeon_4x3_mlir_u2h},
	{name: "mulNeon_5x1_mlir_u2h", inputs: 5, outputs: 1, bytes: 32, kernel: mulNeon_5x1_mlir_u2h},
	{name: "mulNeon_5x2_mlir_u2h", inputs: 5, outputs: 2, bytes: 32, kernel: mulNeon_5x2_mlir_u2h},
	{name: "mulNeon_5x3_mlir_u2h", inputs: 5, outputs: 3, bytes: 32, kernel: mulNeon_5x3_mlir_u2h},
	{name: "mulNeon_6x1_mlir_u2h", inputs: 6, outputs: 1, bytes: 32, kernel: mulNeon_6x1_mlir_u2h},
	{name: "mulNeon_6x2_mlir_u2h", inputs: 6, outputs: 2, bytes: 32, kernel: mulNeon_6x2_mlir_u2h},
	{name: "mulNeon_6x3_mlir_u1h", inputs: 6, outputs: 3, bytes: 16, kernel: mulNeon_6x3_mlir_u1h},
	{name: "mulNeon_7x1_mlir_u2h", inputs: 7, outputs: 1, bytes: 32, kernel: mulNeon_7x1_mlir_u2h},
	{name: "mulNeon_7x2_mlir_u2h", inputs: 7, outputs: 2, bytes: 32, kernel: mulNeon_7x2_mlir_u2h},
	{name: "mulNeon_7x3_mlir_u1h", inputs: 7, outputs: 3, bytes: 16, kernel: mulNeon_7x3_mlir_u1h},
	{name: "mulNeon_8x1_mlir_u1h", inputs: 8, outputs: 1, bytes: 16, kernel: mulNeon_8x1_mlir_u1h},
	{name: "mulNeon_8x2_mlir_u1h", inputs: 8, outputs: 2, bytes: 16, kernel: mulNeon_8x2_mlir_u1h},
	{name: "mulNeon_8x3_mlir_u1h", inputs: 8, outputs: 3, bytes: 16, kernel: mulNeon_8x3_mlir_u1h},
	{name: "mulNeon_9x1_mlir_u2h", inputs: 9, outputs: 1, bytes: 32, kernel: mulNeon_9x1_mlir_u2h},
	{name: "mulNeon_9x2_mlir_u2h", inputs: 9, outputs: 2, bytes: 32, kernel: mulNeon_9x2_mlir_u2h},
	{name: "mulNeon_9x3_mlir_u1h", inputs: 9, outputs: 3, bytes: 16, kernel: mulNeon_9x3_mlir_u1h},
	{name: "mulNeon_10x1_mlir_u2h", inputs: 10, outputs: 1, bytes: 32, kernel: mulNeon_10x1_mlir_u2h},
	{name: "mulNeon_10x2_mlir_u2h", inputs: 10, outputs: 2, bytes: 32, kernel: mulNeon_10x2_mlir_u2h},
	{name: "mulNeon_10x3_mlir_u1h", inputs: 10, outputs: 3, bytes: 16, kernel: mulNeon_10x3_mlir_u1h},
	{name: "mulNeon_11x1_mlir_u1h", inputs: 11, outputs: 1, bytes: 16, kernel: mulNeon_11x1_mlir_u1h},
	// The calls that accumulate into their outputs instead of clearing them: EncodeIdx, which adds
	// the parity of one data shard at a time, and DecodeIdx, which rebuilds one to three shards of
	// a server of 12 data shards from the twelve that survived. Both reach the kernels of the code
	// generation, which take ten inputs at the most, so the twelve of a rebuild run two of them and
	// each of those XORs into every output, where one kernel of the add form reads an output once.
	{name: "mulNeon_1x4_mlir_u1h_xor", inputs: 1, outputs: 4, bytes: 16, add: true, kernel: mulNeon_1x4_mlir_u1h_xor},
	{name: "mulNeon_12x1_mlir_u1h_xor", inputs: 12, outputs: 1, bytes: 16, add: true, kernel: mulNeon_12x1_mlir_u1h_xor},
	{name: "mulNeon_12x2_mlir_u1h_xor", inputs: 12, outputs: 2, bytes: 16, add: true, kernel: mulNeon_12x2_mlir_u1h_xor},
	{name: "mulNeon_12x3_mlir_u1l_xor", inputs: 12, outputs: 3, bytes: 16, add: true, kernel: mulNeon_12x3_mlir_u1l_xor},
}

// gf256NoSHA3Table is the dispatch table of a CPU with Advanced SIMD and no SHA3. Row i names the
// kernel of the same shape and knobs as row i of gf256Table, built without eor3.
var gf256NoSHA3Table = []gf256KernelEntry{
	{name: "mulNeonNoSHA3_12x4_cbit_u1", inputs: 12, outputs: 4, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_12x4_cbit_u1},
	{name: "mulNeonNoSHA3_12x4_mlir_u1l", inputs: 12, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_12x4_mlir_u1l},
	{name: "mulNeonNoSHA3_12x3_mlir_u1l", inputs: 12, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_12x3_mlir_u1l},
	{name: "mulNeonNoSHA3_12x2_mlir_u1h", inputs: 12, outputs: 2, bytes: 16, kernel: mulNeonNoSHA3_12x2_mlir_u1h},
	{name: "mulNeonNoSHA3_12x1_mlir_u1h", inputs: 12, outputs: 1, bytes: 16, kernel: mulNeonNoSHA3_12x1_mlir_u1h},
	{name: "mulNeonNoSHA3_4x4_mlir_u2h", inputs: 4, outputs: 4, bytes: 32, kernel: mulNeonNoSHA3_4x4_mlir_u2h},
	{name: "mulNeonNoSHA3_5x4_mlir_u1h", inputs: 5, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_5x4_mlir_u1h},
	{name: "mulNeonNoSHA3_6x4_mlir_u1h", inputs: 6, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_6x4_mlir_u1h},
	{name: "mulNeonNoSHA3_7x4_mlir_u1h", inputs: 7, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_7x4_mlir_u1h},
	{name: "mulNeonNoSHA3_8x4_mlir_u1h", inputs: 8, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_8x4_mlir_u1h},
	{name: "mulNeonNoSHA3_9x4_mlir_u1l", inputs: 9, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_9x4_mlir_u1l},
	{name: "mulNeonNoSHA3_11x4_mlir_u2l", inputs: 11, outputs: 4, bytes: 32, kernel: mulNeonNoSHA3_11x4_mlir_u2l},
	{name: "mulNeonNoSHA3_2x2_mlir_u2l", inputs: 2, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_2x2_mlir_u2l},
	{name: "mulNeonNoSHA3_3x2_mlir_u2l", inputs: 3, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_3x2_mlir_u2l},
	{name: "mulNeonNoSHA3_11x2_mlir_u1h", inputs: 11, outputs: 2, bytes: 16, kernel: mulNeonNoSHA3_11x2_mlir_u1h},
	{name: "mulNeonNoSHA3_13x2_mlir_u2l", inputs: 13, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_13x2_mlir_u2l},
	{name: "mulNeonNoSHA3_14x2_mlir_u2l", inputs: 14, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_14x2_mlir_u2l},
	{name: "mulNeonNoSHA3_2x3_mlir_u1h", inputs: 2, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_2x3_mlir_u1h},
	{name: "mulNeonNoSHA3_3x3_mlir_u1h", inputs: 3, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_3x3_mlir_u1h},
	{name: "mulNeonNoSHA3_11x3_mlir_u1l", inputs: 11, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_11x3_mlir_u1l},
	{name: "mulNeonNoSHA3_13x3_mlir_u1l", inputs: 13, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_13x3_mlir_u1l},
	{name: "mulNeonNoSHA3_14x3_mlir_u2l", inputs: 14, outputs: 3, bytes: 32, kernel: mulNeonNoSHA3_14x3_mlir_u2l},
	{name: "mulNeonNoSHA3_8x8_mlir_u1l", inputs: 8, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_8x8_mlir_u1l},
	{name: "mulNeonNoSHA3_4x1_mlir_u2l", inputs: 4, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_4x1_mlir_u2l},
	{name: "mulNeonNoSHA3_4x2_mlir_u2h", inputs: 4, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_4x2_mlir_u2h},
	{name: "mulNeonNoSHA3_4x3_mlir_u2h", inputs: 4, outputs: 3, bytes: 32, kernel: mulNeonNoSHA3_4x3_mlir_u2h},
	{name: "mulNeonNoSHA3_5x1_mlir_u2h", inputs: 5, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_5x1_mlir_u2h},
	{name: "mulNeonNoSHA3_5x2_mlir_u2h", inputs: 5, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_5x2_mlir_u2h},
	{name: "mulNeonNoSHA3_5x3_mlir_u2h", inputs: 5, outputs: 3, bytes: 32, kernel: mulNeonNoSHA3_5x3_mlir_u2h},
	{name: "mulNeonNoSHA3_6x1_mlir_u2h", inputs: 6, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_6x1_mlir_u2h},
	{name: "mulNeonNoSHA3_6x2_mlir_u2h", inputs: 6, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_6x2_mlir_u2h},
	{name: "mulNeonNoSHA3_6x3_mlir_u1h", inputs: 6, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_6x3_mlir_u1h},
	{name: "mulNeonNoSHA3_7x1_mlir_u2h", inputs: 7, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_7x1_mlir_u2h},
	{name: "mulNeonNoSHA3_7x2_mlir_u2h", inputs: 7, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_7x2_mlir_u2h},
	{name: "mulNeonNoSHA3_7x3_mlir_u1h", inputs: 7, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_7x3_mlir_u1h},
	{name: "mulNeonNoSHA3_8x1_mlir_u1h", inputs: 8, outputs: 1, bytes: 16, kernel: mulNeonNoSHA3_8x1_mlir_u1h},
	{name: "mulNeonNoSHA3_8x2_mlir_u1h", inputs: 8, outputs: 2, bytes: 16, kernel: mulNeonNoSHA3_8x2_mlir_u1h},
	{name: "mulNeonNoSHA3_8x3_mlir_u1h", inputs: 8, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_8x3_mlir_u1h},
	{name: "mulNeonNoSHA3_9x1_mlir_u2h", inputs: 9, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_9x1_mlir_u2h},
	{name: "mulNeonNoSHA3_9x2_mlir_u2h", inputs: 9, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_9x2_mlir_u2h},
	{name: "mulNeonNoSHA3_9x3_mlir_u1h", inputs: 9, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_9x3_mlir_u1h},
	{name: "mulNeonNoSHA3_10x1_mlir_u2h", inputs: 10, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_10x1_mlir_u2h},
	{name: "mulNeonNoSHA3_10x2_mlir_u2h", inputs: 10, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_10x2_mlir_u2h},
	{name: "mulNeonNoSHA3_10x3_mlir_u1h", inputs: 10, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_10x3_mlir_u1h},
	{name: "mulNeonNoSHA3_11x1_mlir_u1h", inputs: 11, outputs: 1, bytes: 16, kernel: mulNeonNoSHA3_11x1_mlir_u1h},
	{name: "mulNeonNoSHA3_1x4_mlir_u1h_xor", inputs: 1, outputs: 4, bytes: 16, add: true, kernel: mulNeonNoSHA3_1x4_mlir_u1h_xor},
	{name: "mulNeonNoSHA3_12x1_mlir_u1h_xor", inputs: 12, outputs: 1, bytes: 16, add: true, kernel: mulNeonNoSHA3_12x1_mlir_u1h_xor},
	{name: "mulNeonNoSHA3_12x2_mlir_u1h_xor", inputs: 12, outputs: 2, bytes: 16, add: true, kernel: mulNeonNoSHA3_12x2_mlir_u1h_xor},
	{name: "mulNeonNoSHA3_12x3_mlir_u1l_xor", inputs: 12, outputs: 3, bytes: 16, add: true, kernel: mulNeonNoSHA3_12x3_mlir_u1l_xor},
}

// gf256PadInputs returns the input headers a kernel of the arm64 code generation reads: the
// given ones, with the headers up to codeGenPadInputs pointing at the first. genCodeGenMatrix
// leaves the coefficients of those padding entries zero, so they add nothing to the sums.
func gf256PadInputs(in [][]byte) [][]byte {
	if len(in) >= codeGenPadInputs {
		return in
	}
	var padded [codeGenPadInputs][]byte
	copy(padded[:], in)
	for i := len(in); i < codeGenPadInputs; i++ {
		padded[i] = in[0]
	}
	return padded[:]
}

// gf256Call runs kernel k over n bytes from start. Every kernel of the arm64 code generation
// reads codeGenPadInputs input headers whatever its shape, so the inputs are padded to that
// count. A cbit kernel holds its coefficients inside itself, so it reads no matrix and takes
// nothing from the pool.
func (r *reedSolomon) gf256Call(k *gf256KernelEntry, matrixRows, inputs, outputs [][]byte, start, n int) {
	var matrix []byte
	if !k.cbit {
		// The pool is sized for the shard counts of the encoder, which always cover the
		// padded inputs by outputs blocks a kernel call reads.
		tmp := r.getTmpSlice()
		defer r.putTmpSlice(tmp)
		matrix = genCodeGenMatrix(matrixRows, len(inputs), 0, len(outputs), gf256NeonTableVector, tmp)
	}
	k.kernel(matrix, gf256PadInputs(inputs), outputs, start, n)
}

// gf256Rows returns the table the encoder runs, or nil when the CPU lacks the features the kernels
// are built with or the options of the encoder turn them off. A CPU with SHA3 runs gf256Table. A
// CPU with Advanced SIMD and no SHA3 runs gf256NoSHA3Table.
func (r *reedSolomon) gf256Rows() []gf256KernelEntry {
	switch {
	case !r.o.useNEON:
		return nil
	case gf256CPU:
		return gf256Table
	case gf256NoSHA3CPU:
		return gf256NoSHA3Table
	}
	return nil
}
