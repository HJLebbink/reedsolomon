// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import (
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// gf256RowGate is the arm64 dispatch table a test makes the encoders run.
type gf256RowGate int

const (
	// gf256RowsCPU leaves the choice to the CPU, as the package does.
	gf256RowsCPU gf256RowGate = iota
	// gf256RowsNoSHA3 makes the encoders run gf256NoSHA3Table, also on a core that has SHA3. Both
	// core types of the GB10 have SHA3, so this is how the tests run that table there.
	gf256RowsNoSHA3
	// gf256RowsPackage makes the encoders run neither table, so that every call runs the kernels
	// that the package has without the MLIR lowering.
	gf256RowsPackage
)

// forceGF256Rows makes the encoders of the test run the table that gate names, whatever the CPU
// has, and restores the CPU gates when the test ends. Only tests write these gates, so a build of
// the package cannot switch a table. A test that calls it must not run in parallel.
func forceGF256Rows(t testing.TB, gate gf256RowGate) {
	t.Helper()
	cpu, plain := gf256CPU, gf256NoSHA3CPU
	t.Cleanup(func() { gf256CPU, gf256NoSHA3CPU = cpu, plain })
	switch gate {
	case gf256RowsNoSHA3:
		gf256CPU, gf256NoSHA3CPU = false, true
	case gf256RowsPackage:
		gf256CPU, gf256NoSHA3CPU = false, false
	}
}

// skipUnlessNoSHA3Dispatch skips a test of gf256NoSHA3Table on a CPU that cannot run its kernels.
func skipUnlessNoSHA3Dispatch(t testing.TB) {
	skipUnlessKernels(t)
	if !gf256NoSHA3CPU {
		t.Skip("CPU cannot run the kernels of the table of the cores without SHA3")
	}
}

// TestGF256NoSHA3TableMirrors checks that row i of gf256NoSHA3Table is row i of gf256Table built
// without SHA3: the same shape, form and iteration, and a kernel of the other family whose name the
// row holds. The tests of gf256Table then speak for the choice of rows of both tables.
func TestGF256NoSHA3TableMirrors(t *testing.T) {
	if len(gf256NoSHA3Table) != len(gf256Table) {
		t.Fatalf("gf256NoSHA3Table holds %d rows, gf256Table %d", len(gf256NoSHA3Table), len(gf256Table))
	}
	for i, row := range gf256NoSHA3Table {
		fn := runtime.FuncForPC(reflect.ValueOf(row.kernel).Pointer()).Name()
		if !strings.HasSuffix(fn, "."+row.name) {
			t.Errorf("row %d is named %s but runs %s", i, row.name, fn)
		}
		want := gf256Table[i]
		want.name = strings.Replace(want.name, "mulNeon_", "mulNeonNoSHA3_", 1)
		row.kernel, want.kernel = nil, nil
		if !reflect.DeepEqual(row, want) {
			t.Errorf("row %d: got %+v, want %+v", i, row, want)
		}
	}
}

// TestGF256NoSHA3EncodeRuns encodes the shape of every overwrite row of gf256NoSHA3Table with that
// table forced. The parity must equal gf256DiffProduct, which uses no kernel and no table of the
// package. The row must be the only kernel that runs. A shape that also has a coefficient-bit row
// encodes with a Cauchy matrix to reach its generic row, because the coefficient-bit row computes
// the default matrix only.
func TestGF256NoSHA3EncodeRuns(t *testing.T) {
	skipUnlessNoSHA3Dispatch(t)
	forceGF256Rows(t, gf256RowsNoSHA3)
	counts := gf256DiffCount(t)
	const size = storageShardSize
	for _, row := range gf256NoSHA3Table {
		if row.add {
			// TestGF256NoSHA3Add runs the rows of the add form.
			continue
		}
		t.Run(row.name, func(t *testing.T) {
			opts := []Option{WithMaxGoroutines(1)}
			if !row.cbit && gf256CbitTable(row.inputs, row.outputs) != nil {
				opts = append(opts, WithCauchyMatrix())
			}
			e, err := New(row.inputs, row.outputs, opts...)
			if err != nil {
				t.Fatal(err)
			}
			r := e.(*reedSolomon)
			if r.gf256Fixed != row.cbit {
				t.Errorf("New recorded the parity rows as fixed = %v, want %v", r.gf256Fixed, row.cbit)
			}
			shards := gf256RandomShards(t, row.inputs, row.outputs, size, uint64(row.inputs)*31+uint64(row.outputs))
			want := gf256DiffProduct(r.parity, shards[:row.inputs], 0, size)
			before := gf256CountSnapshot(counts)
			if err := e.Encode(shards); err != nil {
				t.Fatal(err)
			}
			gf256CheckShards(t, row.name, shards[row.inputs:], want)
			if ran := gf256RanKernels(counts, before); !slices.Equal(ran, []string{row.name}) {
				t.Errorf("Encode ran the kernels %v, want only %s", ran, row.name)
			}
		})
	}
}

// TestGF256NoSHA3Add runs the tests of EncodeIdx and DecodeIdx with gf256NoSHA3Table forced. Every
// row of the add form of that table must run, and no row of gf256Table may.
func TestGF256NoSHA3Add(t *testing.T) {
	skipUnlessNoSHA3Dispatch(t)
	forceGF256Rows(t, gf256RowsNoSHA3)
	counts := gf256DiffCount(t)
	t.Run("EncodeIdx", TestGF256AddEncodeIdx)
	t.Run("DecodeIdx", TestGF256AddDecodeIdx)
	ran := gf256RanKernels(counts, nil)
	for _, row := range gf256NoSHA3Table {
		if row.add && !slices.Contains(ran, row.name) {
			t.Errorf("the row %s never ran", row.name)
		}
	}
	for _, name := range gf256DiffNamesOf(gf256Table) {
		if slices.Contains(ran, name) {
			t.Errorf("the row %s of gf256Table ran", name)
		}
	}
}

// gf256GateCases are the calls BenchmarkGF256Gate times: the parity of 12+4 and of 4+4, and the
// rebuild of three lost data shards of 12+4. Each runs at the shard size of a 1 MiB block on one
// goroutine, which is what a storage server asks of these calls.
var gf256GateCases = []struct {
	name  string
	shape gf256Shape
}{
	{"encode/12x4", gf256Shape{op: opEncode, name: "12x4", data: 12, parity: 4, size: storageShardSize}},
	{"encode/4x4", gf256Shape{op: opEncode, name: "4x4", data: 4, parity: 4, size: 256 << 10}},
	{
		"reconstruct/12x4lost3",
		gf256Shape{op: opReconstruct, name: "12x4lost3", data: 12, parity: 4, size: storageShardSize, lost: 3},
	},
}

// gf256GateRuns are the settings BenchmarkGF256Gate times each case under. The first three runs
// turn SVE off, so that they differ only in the table: the one the CPU picks, gf256NoSHA3Table, or
// neither. The last run leaves SVE on and runs neither table.
var gf256GateRuns = []struct {
	name string
	gate gf256RowGate
	opts []Option
}{
	{"mlir", gf256RowsCPU, []Option{WithSVE(false)}},
	{"nosha3", gf256RowsNoSHA3, []Option{WithSVE(false)}},
	{"neon", gf256RowsPackage, []Option{WithSVE(false)}},
	{"sve", gf256RowsPackage, nil},
}

// BenchmarkGF256Gate times each case of gf256GateCases under each run of gf256GateRuns. On a core
// without SHA3, such as the Neoverse N1, the nosha3 run against the neon run shows what the
// kernels without eor3 gain there. On a core with SHA3, the mlir run against the nosha3 run shows
// what eor3 is worth.
func BenchmarkGF256Gate(b *testing.B) {
	skipUnlessKernels(b)
	for _, c := range gf256GateCases {
		for _, r := range gf256GateRuns {
			b.Run(c.name+"/"+r.name, func(b *testing.B) {
				forceGF256Rows(b, r.gate)
				opts := append([]Option{WithMaxGoroutines(1)}, r.opts...)
				enc, err := New(c.shape.data, c.shape.parity, opts...)
				if err != nil {
					b.Fatal(err)
				}
				if c.shape.op == opEncode {
					benchmarkGF256Encode(b, enc, c.shape)
					return
				}
				benchmarkGF256Reconstruct(b, enc, c.shape)
			})
		}
	}
}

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
