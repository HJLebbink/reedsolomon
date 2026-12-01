// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "testing"

// dispatchShapes are the shapes of the dispatch table.
var dispatchShapes = []struct{ data, parity int }{
	{data: 4, parity: 4},
	{data: 5, parity: 4},
	{data: 6, parity: 4},
	{data: 7, parity: 4},
	{data: 8, parity: 4},
	{data: 9, parity: 4},
	{data: 11, parity: 4},
	{data: 12, parity: 4},
	{data: 2, parity: 2},
	{data: 3, parity: 2},
	{data: 11, parity: 2},
	{data: 13, parity: 2},
	{data: 14, parity: 2},
	{data: 2, parity: 3},
	{data: 3, parity: 3},
	{data: 11, parity: 3},
	{data: 13, parity: 3},
	{data: 14, parity: 3},
	{data: 8, parity: 8},
}

// dispatchSizes are the shard sizes the parity of every shape is checked at: one whole
// iteration of the narrowest kernel of the table and one byte around it, the same around the
// iteration of the widest one, the size a storage server runs for a 1 MiB block, and the sizes
// of the brief of the sets with 2 and 3 parity shards.
var dispatchSizes = []int{16, 63, 64, 65, 1024, 4096, 4095, serverShardSize, serverShardSize + 1, storageShardSize, 1 << 20}

// dispatchCauchySizes are the shard sizes TestGF256DispatchCauchyMatrix encodes: sizes around
// one iteration of the 4x4 kernel, a size of several iterations of the 12x4 kernels, and the size
// a storage server runs.
var dispatchCauchySizes = []int{32, 33, 128, serverShardSize}

// skipUnlessDispatch skips a test of the dispatch table on a CPU that cannot run the kernels it
// holds.
func skipUnlessDispatch(t testing.TB) {
	skipUnlessKernels(t)
	if !gf256CPU {
		t.Skip("CPU cannot run the kernels of the dispatch table")
	}
}

// TestGF256DispatchChosen shows on a CPU that has the features which kernel of the table an
// Encode reaches: the one tied to the matrix of cbitMatrix12x4 for the default matrix of
// 12x4, the generic kernel of the shape for every other shape and for the rows of
// WithCauchyMatrix, the NEON kernel of the table even where the CPU has SVE, and none of
// them with NEON off or with a range narrower than one iteration of the kernel.
func TestGF256DispatchChosen(t *testing.T) {
	skipUnlessDispatch(t)
	const size = serverShardSize
	testGF256Chosen(t, []gf256ChosenCase{
		{name: "12x4-default", data: 12, size: size, fixed: true, kernel: "mulNeon_12x4_cbit_u1"},
		{name: "12x4-cauchy", data: 12, size: size, opts: []Option{WithCauchyMatrix()}, kernel: "mulNeon_12x4_mlir_u1l"},
		{name: "12x4-sve", data: 12, size: size, opts: []Option{WithSVE(true)}, fixed: true, kernel: "mulNeon_12x4_cbit_u1"},
		{name: "4x4-default", data: 4, size: size, kernel: "mulNeon_4x4_mlir_u2h"},
		{name: "5x4-default", data: 5, size: size, kernel: "mulNeon_5x4_mlir_u1h"},
		{name: "6x4-default", data: 6, size: size, kernel: "mulNeon_6x4_mlir_u1h"},
		{name: "7x4-default", data: 7, size: size, kernel: "mulNeon_7x4_mlir_u1h"},
		{name: "8x4-default", data: 8, size: size, kernel: "mulNeon_8x4_mlir_u1h"},
		{name: "9x4-default", data: 9, size: size, kernel: "mulNeon_9x4_mlir_u1l"},
		{name: "11x4-default", data: 11, size: size, kernel: "mulNeon_11x4_mlir_u2l"},
		{name: "11x4-cauchy", data: 11, size: size, opts: []Option{WithCauchyMatrix()}, kernel: "mulNeon_11x4_mlir_u2l"},
		// One iteration of the 4x4 kernel covers 32 bytes, so a shard of 16 goes the way the
		// package otherwise goes and no kernel of the table runs.
		{name: "4x4-below-one-iteration", data: 4, size: 16, kernel: ""},
	}, "neon-off", WithNEON(false))
}
