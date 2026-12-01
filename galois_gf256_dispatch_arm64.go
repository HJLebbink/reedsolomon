// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "github.com/klauspost/cpuid/v2"

// The dispatch table of the GF(2^8) matrix kernels that the MLIR lowering writes for NEON.
// The kernels are built for the Cortex-X925 with SHA3 on, so they hold a three-way XOR. They
// are preferred over the SVE kernels of the same shape: where SVE is present it runs at 128
// bits here, which measures the same as NEON.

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

// gf256CPU tells whether the CPU has the features the kernels of the table are built with.
// They hold eor3, so they need SHA3 beside Advanced SIMD.
var gf256CPU = cpuid.CPU.Supports(cpuid.ASIMD, cpuid.SHA3)

// gf256Table is the dispatch table: the fastest kernel of each shape the lowering covers,
// measured at the shard sizes a storage server runs. The rows of a shape stand in the order
// they are preferred, so a row whose cbit field is set comes before the generic row of the
// same shape and serves the calls it is allowed to serve first.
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
}

// gf256Usable reports whether the CPU has the features the kernels of the table are built
// with, and the options of the encoder leave them enabled.
func (r *reedSolomon) gf256Usable() bool {
	return gf256CPU && r.o.useNEON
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

// gf256Rows returns the table the encoder runs.
func (r *reedSolomon) gf256Rows() []gf256KernelEntry {
	return gf256Table
}

// gf256CbitTable returns the parity rows of the default encode matrix of inputs data shards and
// outputs parity shards, which the coefficient-bit kernels of that shape hold, or nil for a shape
// without such kernels.
func gf256CbitTable(inputs, outputs int) [][]byte {
	if inputs != 12 || outputs != 4 {
		return nil
	}
	return [][]byte{cbitMatrix12x4[0][:], cbitMatrix12x4[1][:], cbitMatrix12x4[2][:], cbitMatrix12x4[3][:]}
}
