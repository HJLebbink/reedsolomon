// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "github.com/klauspost/cpuid/v2"

// The dispatch tables of the GF(2^8) matrix kernels that the MLIR lowering writes for amd64: one
// for AVX-512 with GFNI, one for AVX-512 without any GFNI and one for AVX2.

// gf256Matrix is the element of the matrix a kernel of the table reads: the 8x8 bit matrix of
// input j by output i at matrix[j*outputs+i], the way genGFNIMatrix fills it.
type gf256Matrix = uint64

// gf256CPU tells whether the CPU has the features the kernels of gf256Table are built with.
// llc builds them for Sapphire Rapids, which lets it use any of these AVX-512 subsets.
var gf256CPU = cpuid.CPU.Supports(cpuid.AVX512F, cpuid.AVX512BW, cpuid.AVX512DQ, cpuid.AVX512VL, cpuid.GFNI)

// gf256Avx2CPU tells whether the CPU has the features the kernels of gf256Avx2Table are built
// with. llc builds them for Haswell, the oldest CPU that has all of their instructions.
var gf256Avx2CPU = cpuid.CPU.Supports(cpuid.AVX2)

// gf256Gfni256CPU tells whether the CPU has the features the kernels of gf256Gfni256Table are
// built with. llc builds them for Alder Lake, the x86 CPU with the widest instruction set of that
// family: GFNI on 256-bit registers, with no AVX-512 anywhere in the model.
var gf256Gfni256CPU = cpuid.CPU.Supports(cpuid.AVX2, cpuid.GFNI)

// gf256Avx512BWCPU tells whether the CPU has the features the kernels of gf256Avx512BWTable are
// built with. llc builds them for Skylake-AVX512 with AVX-512F, BW and VL and with neither DQ nor
// GFNI named, which is the set the gate of the target promises and no more, so that the servers
// of Skylake-SP and Cascade Lake, that have AVX-512 and no GFNI, run them.
var gf256Avx512BWCPU = cpuid.CPU.Supports(cpuid.AVX512F, cpuid.AVX512BW, cpuid.AVX512VL)

// gf256Table is the dispatch table: the fastest kernel of each shape the lowering covers,
// measured at the shard sizes a storage server uses. The rows of a shape stand in the order
// they are preferred, so a row whose cbit field is set comes before the generic row of the
// same shape and serves the calls it is allowed to serve first.
var gf256Table = []gf256KernelEntry{
	{name: "mulGFNI_4x4_64_mlir_u1h", inputs: 4, outputs: 4, bytes: 64, kernel: mulGFNI_4x4_64_mlir_u1h,
		tail: mulGFNI_4x4_64_tail_h},
	{name: "mulGFNI_7x4_64_cbit_u2", inputs: 7, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_7x4_64_cbit_u2},
	{name: "mulGFNI_9x4_64_cbit_u2", inputs: 9, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_9x4_64_cbit_u2},
	{name: "mulGFNI_10x4_64_cbit_u2", inputs: 10, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_10x4_64_cbit_u2},
	{name: "mulGFNI_10x4_64_mlir_u2l", inputs: 10, outputs: 4, bytes: 128, kernel: mulGFNI_10x4_64_mlir_u2l},
	{name: "mulGFNI_11x4_64_cbit_u2", inputs: 11, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_11x4_64_cbit_u2,
		tail: mulGFNI_11x4_64_cbit_tail},
	{name: "mulGFNI_11x4_64_mlir_u2l", inputs: 11, outputs: 4, bytes: 128, kernel: mulGFNI_11x4_64_mlir_u2l,
		tail: mulGFNI_11x4_64_tail_l},
	{name: "mulGFNI_12x4_64_cbit145_u2", inputs: 12, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_12x4_64_cbit145_u2,
		tail: mulGFNI_12x4_64_cbit145_tail},
	{name: "mulGFNI_12x4_64_mlir_u2l", inputs: 12, outputs: 4, bytes: 128, kernel: mulGFNI_12x4_64_mlir_u2l,
		tail: mulGFNI_12x4_64_tail_l},
	{name: "mulGFNI_12x3_64_mlir_u2l", inputs: 12, outputs: 3, bytes: 128, kernel: mulGFNI_12x3_64_mlir_u2l},
	{name: "mulGFNI_12x2_64_mlir_u2h", inputs: 12, outputs: 2, bytes: 128, kernel: mulGFNI_12x2_64_mlir_u2h},
	{name: "mulGFNI_12x1_64_mlir_u2h", inputs: 12, outputs: 1, bytes: 128, kernel: mulGFNI_12x1_64_mlir_u2h},
	// The sets with two and three parity shards above ten data shards run two kernels of the code
	// generation and build their matrix per group today, so they pay for twenty inputs. The widest
	// iteration of the generated kernel of the shape covers them in one call. The kernels of 13x2
	// and 14x2 are generated and measure 1.19 and 1.14 at the kernel level, but their encode is not
	// more than a tenth faster on the Xeon, so those shapes have no row.
	{name: "mulGFNI_11x2_64_mlir_u2h", inputs: 11, outputs: 2, bytes: 128, kernel: mulGFNI_11x2_64_mlir_u2h},
	{name: "mulGFNI_11x3_64_mlir_u2l", inputs: 11, outputs: 3, bytes: 128, kernel: mulGFNI_11x3_64_mlir_u2l},
	{name: "mulGFNI_13x3_64_mlir_u2h", inputs: 13, outputs: 3, bytes: 128, kernel: mulGFNI_13x3_64_mlir_u2h},
	{name: "mulGFNI_11x1_64_mlir_u2h", inputs: 11, outputs: 1, bytes: 128, kernel: mulGFNI_11x1_64_mlir_u2h},
	// The calls that accumulate into their outputs instead of clearing them: EncodeIdx, which adds
	// the parity of one data shard at a time, and DecodeIdx, which rebuilds one to three shards of
	// a server of 12 data shards from the twelve that survived. Both reach the kernels of the code
	// generation, which take ten inputs at the most, so the twelve of a rebuild run two of them and
	// each of those XORs into every output, where one kernel of the add form reads an output once.
	{name: "mulGFNI_1x4_64_mlir_u1h_xor", inputs: 1, outputs: 4, bytes: 64, add: true, kernel: mulGFNI_1x4_64_mlir_u1h_xor},
	{name: "mulGFNI_12x1_64_mlir_u2h_xor", inputs: 12, outputs: 1, bytes: 128, add: true, kernel: mulGFNI_12x1_64_mlir_u2h_xor},
	{name: "mulGFNI_12x2_64_mlir_u2h_xor", inputs: 12, outputs: 2, bytes: 128, add: true, kernel: mulGFNI_12x2_64_mlir_u2h_xor},
	{name: "mulGFNI_12x3_64_mlir_u2l_xor", inputs: 12, outputs: 3, bytes: 128, add: true, kernel: mulGFNI_12x3_64_mlir_u2l_xor},
}

// gf256Avx512BWTable is the table of the encoders whose widest instruction set is AVX-512 without
// any GFNI, the servers of Skylake-SP and Cascade Lake. Its kernels compute the fixed 12x4 matrix
// only, so a call with other coefficients finds no row and goes the way the package otherwise goes.
//
// The row holds the kernel of two data vectors per input. The kernels of one and of four vectors are
// generated too and measure within 2% of it over a shard, so the choice rests on the stack, where
// the kernel of two uses 96 bytes and the kernel of four 192.
var gf256Avx512BWTable = []gf256KernelEntry{
	{name: "mulAvx512BW_12x4_cbit_u2", inputs: 12, outputs: 4, bytes: 128, cbit: true, kernel: mulAvx512BW_12x4_cbit_u2},
}

// gf256Avx2Table is the table of the encoders whose widest instruction set is AVX2. Its kernels
// compute the fixed 12x4 matrix only, so a call with other coefficients finds no row and goes
// the way the package otherwise goes.
var gf256Avx2Table = []gf256KernelEntry{
	{name: "mulAvx2_12x4_cbit_u4", inputs: 12, outputs: 4, bytes: 128, cbit: true, kernel: mulAvx2_12x4_cbit_u4},
}

// gf256Gfni256Table is the table of the encoders that have GFNI on 256-bit registers and no
// AVX-512 GFNI, which is what Alder Lake, Raptor Lake and Sierra Forest are. The kernels of the
// table do the encode multiply of their shape on those registers, where the multiply by 2 of the
// coefficient-bit family is one affine transform instead of the four instructions the AVX2 family
// spends on it.
//
// The generic row of 10 and 12 inputs holds two data vectors, not the four of the widest kernel the
// lowering has: with four, the kernel of 10 inputs wants 40 matrix operands and 40 data vectors in
// the 16 vector registers of the target, and it measures a tenth below the one of two, which the
// search of the lowering says again and the kernel benchmark confirms.
var gf256Gfni256Table = []gf256KernelEntry{
	{name: "mulGFNI256_4x4_32_mlir_u1l", inputs: 4, outputs: 4, bytes: 32, kernel: mulGFNI256_4x4_32_mlir_u1l},
	{name: "mulGFNI256_10x4_32_cbit_u2", inputs: 10, outputs: 4, bytes: 64, cbit: true, kernel: mulGFNI256_10x4_32_cbit_u2},
	{name: "mulGFNI256_10x4_32_mlir_u2l", inputs: 10, outputs: 4, bytes: 64, kernel: mulGFNI256_10x4_32_mlir_u2l},
	{name: "mulGFNI256_12x4_32_cbit_u2", inputs: 12, outputs: 4, bytes: 64, cbit: true, kernel: mulGFNI256_12x4_32_cbit_u2},
	{name: "mulGFNI256_12x4_32_mlir_u2l", inputs: 12, outputs: 4, bytes: 64, kernel: mulGFNI256_12x4_32_mlir_u2l},
}

// gf256CbitTable returns the parity rows of the default encode matrix of inputs data shards and
// outputs parity shards, which the coefficient-bit kernels of that shape hold, or nil for a shape
// without such kernels.
func gf256CbitTable(inputs, outputs int) [][]byte {
	if outputs != 4 {
		return nil
	}
	switch inputs {
	case 5:
		return gf256Rows4(cbitMatrix5x4[0][:], cbitMatrix5x4[1][:], cbitMatrix5x4[2][:], cbitMatrix5x4[3][:])
	case 6:
		return gf256Rows4(cbitMatrix6x4[0][:], cbitMatrix6x4[1][:], cbitMatrix6x4[2][:], cbitMatrix6x4[3][:])
	case 7:
		return gf256Rows4(cbitMatrix7x4[0][:], cbitMatrix7x4[1][:], cbitMatrix7x4[2][:], cbitMatrix7x4[3][:])
	case 8:
		return gf256Rows4(cbitMatrix8x4[0][:], cbitMatrix8x4[1][:], cbitMatrix8x4[2][:], cbitMatrix8x4[3][:])
	case 9:
		return gf256Rows4(cbitMatrix9x4[0][:], cbitMatrix9x4[1][:], cbitMatrix9x4[2][:], cbitMatrix9x4[3][:])
	case 10:
		return gf256Rows4(cbitMatrix10x4[0][:], cbitMatrix10x4[1][:], cbitMatrix10x4[2][:], cbitMatrix10x4[3][:])
	case 11:
		return gf256Rows4(cbitMatrix11x4[0][:], cbitMatrix11x4[1][:], cbitMatrix11x4[2][:], cbitMatrix11x4[3][:])
	case 12:
		return gf256Rows4(cbitMatrix12x4[0][:], cbitMatrix12x4[1][:], cbitMatrix12x4[2][:], cbitMatrix12x4[3][:])
	}
	return nil
}

// gf256Gfni reports whether the encoder runs the kernels of gf256Table: the CPU has the features
// they are built with, and the options of the encoder leave them enabled.
func (r *reedSolomon) gf256Gfni() bool {
	return gf256CPU && r.o.useAvx512GFNI
}

// gf256Gfni256 reports whether the encoder runs the kernels of gf256Gfni256Table: the CPU has
// GFNI on the 256-bit registers, the options leave them and AVX2 enabled, and no GFNI kernel of
// gf256Table runs, since a kernel of that table does the same multiply on wider registers.
func (r *reedSolomon) gf256Gfni256() bool {
	return gf256Gfni256CPU && r.o.useAvxGNFI && r.o.useAVX2 && !r.o.useAvx512GFNI
}

// gf256Avx512BW reports whether the encoder runs the kernels of gf256Avx512BWTable: the CPU has the
// features they are built with and the options leave AVX-512 enabled, and neither form of GFNI is
// on, since the affine transform of a GFNI kernel is one instruction where these kernels need an
// add, a mask and a masked XOR.
func (r *reedSolomon) gf256Avx512BW() bool {
	return gf256Avx512BWCPU && r.o.useAVX512 && !r.o.useAvx512GFNI && !r.o.useAvxGNFI
}

// gf256Avx2 reports whether the encoder runs the kernels of gf256Avx2Table: the CPU has AVX2 and
// the options leave it enabled, and neither GFNI instruction set is on, since the kernels of
// gf256Table are faster where they run.
func (r *reedSolomon) gf256Avx2() bool {
	return gf256Avx2CPU && r.o.useAVX2 && codeGen && pshufb && !r.o.useAvx512GFNI && !r.o.useAvxGNFI
}

// gf256Usable reports whether the encoder runs the kernels of one of the tables.
func (r *reedSolomon) gf256Usable() bool {
	return r.gf256Gfni() || r.gf256Gfni256() || r.gf256Avx512BW() || r.gf256Avx2()
}

// gf256Rows returns the table the encoder runs.
func (r *reedSolomon) gf256Rows() []gf256KernelEntry {
	switch {
	case r.gf256Gfni():
		return gf256Table
	case r.gf256Gfni256():
		return gf256Gfni256Table
	case r.gf256Avx512BW():
		return gf256Avx512BWTable
	}
	return gf256Avx2Table
}

// gf256Call runs kernel k over n bytes from start. A kernel that is not tied to a matrix takes
// the coefficients the same way galMulSlicesGFNI does, so any rows of the shape serve it. The
// kernel reads the blocks of its own iteration count out of n and leaves the rest of the range to
// the masked kernel of the row, which is handed the bytes that are left below the last whole
// iteration. The matrix is built once for both.
func (r *reedSolomon) gf256Call(k *gf256KernelEntry, matrixRows, inputs, outputs [][]byte, start, n int) {
	var matrix []uint64
	if !k.cbit {
		var tmp [codeGenMaxInputs * codeGenMaxOutputs]uint64
		matrix = genGFNIMatrix(matrixRows, len(inputs), 0, len(outputs), tmp[:])
	}
	k.kernel(matrix, inputs, outputs, start, n)
	if k.tail != nil {
		if whole := n & (maxInt - (k.bytes - 1)); whole != n {
			k.tail(matrix, inputs, outputs, start+whole, n-whole)
		}
	}
}

// gf256Rows4 returns the four rows as the parity rows of a matrix.
func gf256Rows4(a, b, c, d []byte) [][]byte {
	return [][]byte{a, b, c, d}
}
