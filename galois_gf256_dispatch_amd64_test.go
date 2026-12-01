// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
)

// dispatchShapes are the shapes of the dispatch table.
var dispatchShapes = []struct{ data, parity int }{
	{data: 4, parity: 4},
	{data: 5, parity: 4},
	{data: 6, parity: 4},
	{data: 7, parity: 4},
	{data: 8, parity: 4},
	{data: 9, parity: 4},
	{data: 10, parity: 4},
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
// iteration of the widest kernel of the table and one byte around it, the same around the
// iteration of the narrowest one, the size a storage server runs for a 1 MiB block, and the
// sizes of the brief of the sets with 2 and 3 parity shards.
var dispatchSizes = []int{64, 127, 128, 129, 1024, 4096, 4095, 87360, 87361, 87382, 1 << 20}

// dispatchCauchySizes are the shard sizes TestGF256DispatchCauchyMatrix encodes: one iteration of
// the 12x4 kernels, one byte more, and the size a storage server runs.
var dispatchCauchySizes = []int{128, 129, 87360}

// skipUnlessDispatch skips a test of the dispatch table on a CPU that cannot run the kernels it
// holds.
func skipUnlessDispatch(t testing.TB) {
	skipUnlessKernels(t)
	if !gf256CPU {
		t.Skip("CPU cannot run the kernels of the dispatch table")
	}
}

// TestGF256DispatchChosen shows on a CPU that has the features which kernel of the table an
// Encode reaches: the one tied to the default matrix of the shape for 7 and 9 to 12 data shards,
// the generic kernel of the shape for the rows of WithCauchyMatrix where the table holds one, and
// none of them where it holds no row, and none of them with GFNI off. An encoder of a shape that
// has a coefficient table records its parity as fixed whether or not the table holds a row of it.
func TestGF256DispatchChosen(t *testing.T) {
	skipUnlessDispatch(t)
	const size = 87360
	cauchy := []Option{WithCauchyMatrix()}
	testGF256Chosen(t, []gf256ChosenCase{
		{name: "12x4-default", data: 12, size: size, fixed: true, kernel: "mulGFNI_12x4_64_cbit145_u2"},
		{name: "12x4-cauchy", data: 12, size: size, opts: cauchy, kernel: "mulGFNI_12x4_64_mlir_u2l"},
		{name: "11x4-default", data: 11, size: size, fixed: true, kernel: "mulGFNI_11x4_64_cbit_u2"},
		{name: "11x4-cauchy", data: 11, size: size, opts: cauchy, kernel: "mulGFNI_11x4_64_mlir_u2l"},
		{name: "10x4-default", data: 10, size: size, fixed: true, kernel: "mulGFNI_10x4_64_cbit_u2"},
		{name: "10x4-cauchy", data: 10, size: size, opts: cauchy, kernel: "mulGFNI_10x4_64_mlir_u2l"},
		{name: "9x4-default", data: 9, size: size, fixed: true, kernel: "mulGFNI_9x4_64_cbit_u2"},
		{name: "9x4-cauchy", data: 9, size: size, opts: cauchy, kernel: ""},
		{name: "7x4-default", data: 7, size: size, fixed: true, kernel: "mulGFNI_7x4_64_cbit_u2"},
		{name: "7x4-cauchy", data: 7, size: size, opts: cauchy, kernel: ""},
		{name: "4x4-default", data: 4, size: size, kernel: "mulGFNI_4x4_64_mlir_u1h"},
		// The kernels of the package are as fast as the generated ones for 5, 6 and 8 data
		// shards, and the table holds no row of them.
		{name: "5x4-default", data: 5, size: size, fixed: true, kernel: ""},
		{name: "6x4-default", data: 6, size: size, fixed: true, kernel: ""},
		{name: "8x4-default", data: 8, size: size, fixed: true, kernel: ""},
	}, "gfni-off", WithGFNI(false))
}

// TestGF256DispatchShapeGuard shows that the kernel of the default matrix of one shape does not
// serve a call of fewer inputs over the parity rows of an encoder of a wider shape: the 11 input
// kernel computes the default matrix of 11 data shards, which is not the first 11 columns of the
// rows of the 12 data shard encoder.
func TestGF256DispatchShapeGuard(t *testing.T) {
	skipUnlessDispatch(t)
	const data, parity, size = 12, 4, 87360
	e, err := New(data, parity, WithMaxGoroutines(1))
	if err != nil {
		t.Fatal(err)
	}
	r := e.(*reedSolomon)
	if !r.gf256Fixed {
		t.Fatal("New did not record the 12x4 parity rows as fixed")
	}
	counts := gf256CountKernels(t)
	shards := gf256RandomShards(t, data, parity, size, 5)
	out := make([][]byte, parity)
	for i := range out {
		out[i] = make([]byte, size)
	}
	// 11 inputs over the parity rows of the 12 data shard encoder.
	next, ok := r.gf256Run(r.parity, shards[:11], out, 0, size, true)
	if !ok {
		t.Fatal("the generic kernel of 11x4 did not run")
	}
	if got := gf256RanKernels(counts); !slices.Equal(got, []string{"mulGFNI_11x4_64_mlir_u2l"}) {
		t.Errorf("kernels that ran: got %v, want only the generic 11x4 kernel", got)
	}
	for i := range out {
		out[i] = out[i][:next]
	}
	want := gf256Reference(r.parity, shards[:11], 0, next)
	gf256CheckShards(t, "11 inputs", out, want)
}

// avx2Options are the options of the benchmarks' avx2 family: they leave AVX2 as the widest
// instruction set of the encoder, which is what the dispatch of the table answers to with a
// kernel of the AVX2 family.
var avx2Options = []Option{WithGFNI(false), WithAVX512(false), WithAVXGFNI(false)}

// avx512BWOptions are the options of the benchmarks' avx512bw family: they leave AVX-512 without
// any GFNI as the widest instruction set of the encoder, which is what the dispatch of the table
// answers to with a kernel of the AVX-512BW family.
var avx512BWOptions = []Option{WithGFNI(false), WithAVXGFNI(false)}

// skipUnlessAvx2Dispatch skips a test of the AVX2 rows of the dispatch table where the kernels of
// that family are not built or the CPU cannot run them.
func skipUnlessAvx2Dispatch(t testing.TB) {
	if !gf256Avx2CPU || !codeGen || !pshufb || !defaultOptions.useAVX2 {
		t.Skip("CPU cannot run the kernels of the AVX2 family")
	}
}

// gf256CountAvx2Kernels wraps every kernel of the AVX2 table with a counter and returns the
// counters by kernel name, so that a test sees which kernel of that family a call reached. The
// table is restored when the test ends.
func gf256CountAvx2Kernels(t *testing.T) map[string]*atomic.Int32 {
	t.Helper()
	counts := make(map[string]*atomic.Int32, len(gf256Avx2Table))
	for i := range gf256Avx2Table {
		var calls atomic.Int32
		inner := gf256Avx2Table[i].kernel
		gf256Avx2Table[i].kernel = func(matrix []gf256Matrix, in, out [][]byte, start, n int) {
			calls.Add(1)
			inner(matrix, in, out, start, n)
		}
		counts[gf256Avx2Table[i].name] = &calls
		t.Cleanup(func() { gf256Avx2Table[i].kernel = inner })
	}
	return counts
}

// gf256Avx2RowName returns the name of the row of the AVX2 table of a shape, or the empty string
// when that table holds no row of it.
func gf256Avx2RowName(inputs, outputs int) string {
	for _, k := range gf256Avx2Table {
		if k.inputs == inputs && k.outputs == outputs {
			return k.name
		}
	}
	return ""
}

// gf256RanKernels returns the names of the kernels whose counter counts at least one call.
func gf256RanKernels(counts map[string]*atomic.Int32) []string {
	ran := make([]string, 0, len(counts))
	for name, calls := range counts {
		if calls.Load() != 0 {
			ran = append(ran, name)
		}
	}
	slices.Sort(ran)
	return ran
}

// gf256CountTails wraps the masked kernel of every row of the table that has one with a counter
// keyed by the name of the row, so that a test sees whether the bytes below the last whole iteration
// of a call went to the masked kernel of its row or to the byte loop the package otherwise runs.
func gf256CountTails(t *testing.T) map[string]*atomic.Int32 {
	t.Helper()
	counts := make(map[string]*atomic.Int32, len(gf256Table))
	for i := range gf256Table {
		if gf256Table[i].tail == nil {
			continue
		}
		var calls atomic.Int32
		inner := gf256Table[i].tail
		gf256Table[i].tail = func(matrix []gf256Matrix, in, out [][]byte, start, n int) {
			calls.Add(1)
			inner(matrix, in, out, start, n)
		}
		counts[gf256Table[i].name] = &calls
		// The row goes back on the table by index, which the counters do not change.
		t.Cleanup(func() { gf256Table[i].tail = inner })
	}
	return counts
}

// dispatchTailBase is a shard size that is a whole number of the 128 byte iterations of the widest
// kernels of the table, 682 of them, and dispatchTails are the bytes a call can leave below its last
// whole iteration: every one of them, and none.
const dispatchTailBase = 87296

var dispatchTails = func() []int {
	tails := make([]int, 128)
	for i := range tails {
		tails[i] = i
	}
	return tails
}()

// TestGF256DispatchTails encodes the shapes of the rows that have a masked kernel at every remainder
// below one whole iteration of them, and compares every parity with gf256Reference over the rows of
// the call, which is what galMultiply gives. The counters say that the remainder of a call that
// leaves one reached the masked kernel of its row and that a call leaving none did not.
func TestGF256DispatchTails(t *testing.T) {
	skipUnlessDispatch(t)
	const parity = 4
	for _, sh := range []struct {
		data  int
		row   string
		bytes int
	}{
		{data: 12, row: "mulGFNI_12x4_64_cbit145_u2", bytes: 128},
		{data: 11, row: "mulGFNI_11x4_64_cbit_u2", bytes: 128},
		{data: 4, row: "mulGFNI_4x4_64_mlir_u1h", bytes: 64},
	} {
		t.Run(fmt.Sprintf("%dx%d", sh.data, parity), func(t *testing.T) {
			base, err := New(sh.data, parity)
			if err != nil {
				t.Fatal(err)
			}
			r := base.(*reedSolomon)
			for _, tail := range dispatchTails {
				size := dispatchTailBase + tail
				t.Run(strconv.Itoa(tail), func(t *testing.T) {
					shards := gf256RandomShards(t, sh.data, parity, size, uint64(size)*31+uint64(sh.data))
					want := gf256Reference(r.parity, shards[:sh.data], 0, size)
					counts := gf256CountKernels(t)
					tails := gf256CountTails(t)
					e, err := New(sh.data, parity, WithMaxGoroutines(1))
					if err != nil {
						t.Fatal(err)
					}
					if err := e.Encode(shards); err != nil {
						t.Fatal(err)
					}
					gf256CheckShards(t, "encode", shards[sh.data:], want)
					if ran := gf256RanKernels(counts); !slices.Equal(ran, []string{sh.row}) {
						t.Fatalf("encode at %d bytes ran %v, want %v", size, ran, []string{sh.row})
					}
					if got := gf256RanKernels(tails); tail%sh.bytes == 0 {
						if len(got) != 0 {
							t.Errorf("encode at %d bytes, which leaves nothing below its last whole"+
								" iteration, ran the masked kernels %v", size, got)
						}
					} else if !slices.Equal(got, []string{sh.row}) {
						t.Errorf("encode at %d bytes left %d below its last whole iteration and ran the"+
							" masked kernels %v, want the one of %s", size, tail%sh.bytes, got, sh.row)
					}
				})
			}
		})
	}
}

// TestGF256DispatchTailReconstruct rebuilds 12x4 shards at the remainders of the test above. The rows
// of a rebuild are those of the solve and not the parity rows of the encoder, so the calls reach the
// generic kernel of the shape and the masked kernel beside it, and the rebuilt shards must still equal
// those the encoder wrote.
func TestGF256DispatchTailReconstruct(t *testing.T) {
	skipUnlessDispatch(t)
	const data, parity = 12, 4
	base, err := New(data, parity)
	if err != nil {
		t.Fatal(err)
	}
	for _, tail := range []int{0, 1, 63, 64, 65, 127} {
		size := dispatchTailBase + tail
		t.Run(strconv.Itoa(tail), func(t *testing.T) {
			shards := gf256RandomShards(t, data, parity, size, uint64(size)+7)
			if err := base.Encode(shards); err != nil {
				t.Fatal(err)
			}
			want := make([][]byte, len(shards))
			for i := range shards {
				want[i] = bytes.Clone(shards[i])
			}
			got := make([][]byte, len(shards))
			for i := range shards {
				got[i] = bytes.Clone(shards[i])
			}
			for _, l := range []int{0, 3, 11} {
				got[l] = nil
			}
			e, err := New(data, parity, WithMaxGoroutines(1))
			if err != nil {
				t.Fatal(err)
			}
			if err := e.Reconstruct(got); err != nil {
				t.Fatal(err)
			}
			gf256CheckShards(t, "reconstruct", got, want)
		})
	}
}

// TestGF256DispatchAVX2Chosen shows that an encoder that stops at AVX2 reaches the kernel of the
// AVX2 table for the default matrix of 12x4, and none of the AVX-512 GFNI rows, that a call whose
// rows are not those of the fixed matrix reaches neither, and that an encoder which still has the
// kernels of GFNI with AVX reaches no kernel of the AVX2 family at all.
func TestGF256DispatchAVX2Chosen(t *testing.T) {
	skipUnlessAvx2Dispatch(t)
	const size = 87360
	for _, tt := range []struct {
		name string
		data int
		// kernels are the options that pick the instruction set of the encoder, the AVX2 set of
		// the benchmarks when the case names none.
		kernels []Option
		opts    []Option
		fixed   bool
		row     bool
		present func() bool
	}{
		{name: "12x4-default", data: 12, fixed: true, row: true},
		{name: "12x4-cauchy", data: 12, opts: []Option{WithCauchyMatrix()}},
		{name: "10x4-default", data: 10, fixed: true},
		{name: "4x4-default", data: 4},
		{
			// The kernels of GFNI with AVX are the ones the package prefers over its AVX2
			// code generation, so the kernel of the AVX2 family must not take their shape
			// away. The encoder of the case does reach the fixed matrix of the shape, which
			// the family of the 256-bit GFNI kernels serves.
			name:    "12x4-avxgfni",
			data:    12,
			kernels: []Option{WithGFNI(false), WithAVX512(false)},
			fixed:   true,
			present: func() bool { return defaultOptions.useAvxGNFI && gf256Gfni256CPU && defaultOptions.useAVX2 },
		},
	} {
		for _, w := range gf256Workers {
			t.Run(tt.name+"/"+w.name, func(t *testing.T) {
				if tt.present != nil && !tt.present() {
					t.Skip("the CPU has no kernels of that instruction set")
				}
				kernels := tt.kernels
				if kernels == nil {
					kernels = avx2Options
				}
				opts := append([]Option{w.option(size)}, kernels...)
				opts = append(opts, tt.opts...)
				e, err := New(tt.data, 4, opts...)
				if err != nil {
					t.Fatal(err)
				}
				if got := e.(*reedSolomon).gf256Fixed; got != tt.fixed {
					t.Errorf("New recorded the parity rows as fixed = %v, want %v", got, tt.fixed)
				}
				counts := gf256CountAvx2Kernels(t)
				table := gf256CountKernels(t)
				shards := gf256RandomShards(t, tt.data, 4, size, uint64(len(tt.name))*31+uint64(len(w.name)))
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				want := []string(nil)
				if name := gf256Avx2RowName(tt.data, 4); tt.row {
					if name == "" {
						t.Fatalf("the AVX2 table holds no %dx%d row", tt.data, 4)
					}
					want = []string{name}
				}
				if got := gf256RanKernels(counts); !slices.Equal(got, want) {
					t.Errorf("the kernels of the AVX2 table that ran for %dx%d encode of %d bytes: got %v, want %v",
						tt.data, 4, size, got, want)
				}
				if got := gf256RanKernels(table); len(got) != 0 {
					t.Errorf("the kernels of the AVX-512 GFNI table that ran for %dx%d: got %v, want none",
						tt.data, 4, got)
				}
			})
		}
	}
}

// TestGF256DispatchAVX2Encode encodes every shape of the dispatch table at every size of it with
// the options that leave AVX2 as the widest instruction set, and compares the parity with
// galMultiply over the parity rows of the encoder. The shapes the AVX2 table holds no kernel of
// go the code generation kernels of the package, which the table otherwise hands to a kernel of
// the AVX-512 GFNI family.
func TestGF256DispatchAVX2Encode(t *testing.T) {
	skipUnlessAvx2Dispatch(t)
	for _, sh := range dispatchShapes {
		for _, size := range dispatchSizes {
			t.Run(fmt.Sprintf("%dx%d/%d", sh.data, sh.parity, size), func(t *testing.T) {
				base, err := New(sh.data, sh.parity, avx2Options...)
				if err != nil {
					t.Fatal(err)
				}
				shards := gf256RandomShards(t, sh.data, sh.parity, size, uint64(size)*8+uint64(sh.data))
				want := gf256Reference(base.(*reedSolomon).parity, shards[:sh.data], 0, size)
				for _, w := range gf256Workers {
					t.Run(w.name, func(t *testing.T) {
						for i := sh.data; i < len(shards); i++ {
							gf256FillPattern(shards[i], i)
						}
						opts := append([]Option{w.option(size)}, avx2Options...)
						e, err := New(sh.data, sh.parity, opts...)
						if err != nil {
							t.Fatal(err)
						}
						if err := e.Encode(shards); err != nil {
							t.Fatal(err)
						}
						gf256CheckShards(t, w.name, shards[sh.data:], want)
					})
				}
			})
		}
	}
}

// TestGF256DispatchAVX2Reconstruct reconstructs 12x4 shards with the options that leave AVX2 as
// the widest instruction set. The rows those calls hand codeSomeShards are not the parity rows of
// the encoder, so the kernel of the fixed matrix must not serve them and the parity of the shape
// must still come out right.
func TestGF256DispatchAVX2Reconstruct(t *testing.T) {
	skipUnlessAvx2Dispatch(t)
	const data, parity, size = 12, 4, 87360
	shards := gf256RandomShards(t, data, parity, size, 11)
	base, err := New(data, parity, avx2Options...)
	if err != nil {
		t.Fatal(err)
	}
	if err := base.Encode(shards); err != nil {
		t.Fatal(err)
	}
	want := make([][]byte, len(shards))
	for i := range shards {
		want[i] = bytes.Clone(shards[i])
	}
	for _, ls := range []struct {
		name string
		lost []int
	}{
		{name: "parity", lost: []int{data, data + 1, data + 2, data + 3}},
		{name: "mixed", lost: []int{0, 1, data, data + 1}},
		{name: "data1", lost: []int{3}},
		{name: "data3", lost: []int{0, 5, 11}},
		{name: "parity2", lost: []int{data, data + 3}},
	} {
		for _, w := range gf256Workers {
			t.Run(ls.name+"/"+w.name, func(t *testing.T) {
				got := make([][]byte, len(shards))
				for i := range shards {
					got[i] = bytes.Clone(shards[i])
				}
				for _, l := range ls.lost {
					got[l] = nil
				}
				opts := append([]Option{w.option(size)}, avx2Options...)
				e, err := New(data, parity, opts...)
				if err != nil {
					t.Fatal(err)
				}
				counts := gf256CountAvx2Kernels(t)
				if err := e.Reconstruct(got); err != nil {
					t.Fatal(err)
				}
				if ran := gf256RanKernels(counts); len(ran) != 0 {
					t.Errorf("the kernels of the AVX2 table ran for the rows of a reconstruction: got %v, want none", ran)
				}
				gf256CheckShards(t, ls.name+"/"+w.name, got, want)
			})
		}
	}
}

// gfni256Options are the options of the benchmarks' avxgfni family: GFNI with AVX left on and the
// AVX-512 GFNI path turned off, which is the widest instruction set of the CPUs the 256-bit GFNI
// family is built for.
var gfni256Options = []Option{WithGFNI(false), WithAVX512(false)}

// skipUnlessGfni256Dispatch skips a test of the 256-bit rows of the dispatch where the CPU cannot
// run them.
func skipUnlessGfni256Dispatch(t testing.TB) {
	if !gf256Gfni256CPU || !defaultOptions.useAvxGNFI || !defaultOptions.useAVX2 {
		t.Skip("CPU cannot run the kernels of the 256-bit GFNI family")
	}
}

// gf256CountGfni256Kernels wraps every kernel of the 256-bit GFNI table with a counter and returns
// the counters by kernel name, so that a test sees which kernel of that family a call reached. The
// table is restored when the test ends.
func gf256CountGfni256Kernels(t *testing.T) map[string]*atomic.Int32 {
	t.Helper()
	counts := make(map[string]*atomic.Int32, len(gf256Gfni256Table))
	for i := range gf256Gfni256Table {
		var calls atomic.Int32
		inner := gf256Gfni256Table[i].kernel
		gf256Gfni256Table[i].kernel = func(matrix []gf256Matrix, in, out [][]byte, start, n int) {
			calls.Add(1)
			inner(matrix, in, out, start, n)
		}
		counts[gf256Gfni256Table[i].name] = &calls
		t.Cleanup(func() { gf256Gfni256Table[i].kernel = inner })
	}
	return counts
}

// skipUnlessAvx512BWDispatch skips a test of the AVX-512BW rows of the dispatch table where the CPU
// cannot run the kernels of that family.
func skipUnlessAvx512BWDispatch(t testing.TB) {
	if !gf256Avx512BWCPU {
		t.Skip("CPU cannot run the kernels of the AVX-512BW family")
	}
}

// gf256CountAvx512BWkernels wraps every kernel of the AVX-512BW table with a counter and returns the
// counters by kernel name, so that a test sees which kernel of that family a call reached. The table
// is restored when the test ends.
func gf256CountAvx512BWkernels(t *testing.T) map[string]*atomic.Int32 {
	t.Helper()
	counts := make(map[string]*atomic.Int32, len(gf256Avx512BWTable))
	for i := range gf256Avx512BWTable {
		var calls atomic.Int32
		inner := gf256Avx512BWTable[i].kernel
		gf256Avx512BWTable[i].kernel = func(matrix []gf256Matrix, in, out [][]byte, start, n int) {
			calls.Add(1)
			inner(matrix, in, out, start, n)
		}
		counts[gf256Avx512BWTable[i].name] = &calls
		t.Cleanup(func() { gf256Avx512BWTable[i].kernel = inner })
	}
	return counts
}

// gf256Gfni256RowName returns the name of the row of the 256-bit GFNI table of a shape whose cbit
// field is cbit, and fails t when that table holds no such row.
func gf256Gfni256RowName(t *testing.T, inputs, outputs int, cbit bool) string {
	t.Helper()
	for _, k := range gf256Gfni256Table {
		if k.inputs == inputs && k.outputs == outputs && k.cbit == cbit {
			return k.name
		}
	}
	t.Fatalf("the 256-bit GFNI table holds no %dx%d row with cbit %v", inputs, outputs, cbit)
	return ""
}

// TestGF256DispatchGFNI256Chosen shows that the encoder of the avxgfni family reaches the kernel of
// the 256-bit GFNI family of its shape: the one of the coefficient-bit family where the rows are
// those of the fixed matrix and the generic one where they are those of WithCauchyMatrix. Neither
// runs when the AVX-512 GFNI path is on, since the wider kernel of the same family serves the
// shape, nor when GFNI with AVX is turned off, where the AVX2 family has the encoder instead.
func TestGF256DispatchGFNI256Chosen(t *testing.T) {
	skipUnlessGfni256Dispatch(t)
	const size = 87360
	cauchy := []Option{WithCauchyMatrix()}
	for _, tt := range []struct {
		name string
		data int
		// kernels are the options that pick the instruction set, the 256-bit GFNI set of the
		// benchmarks when the case names none.
		kernels []Option
		opts    []Option
		// kernel is the kernel of the 256-bit GFNI family the call must reach, empty for none.
		kernel string
		// usable tells whether gf256Gfni256 must report the family of the encoder on.
		usable  bool
		present func() bool
	}{
		{name: "12x4-default", data: 12, usable: true},
		{name: "12x4-cauchy", data: 12, opts: cauchy, usable: true},
		{name: "10x4-default", data: 10, usable: true},
		{name: "10x4-cauchy", data: 10, opts: cauchy, usable: true},
		{name: "4x4-default", data: 4, usable: true},
		{
			// The kernels of the table of AVX-512 GFNI do the same multiply on wider
			// registers, so the family of the 256-bit registers must stay out of the way.
			name:    "12x4-avx512gfni",
			data:    12,
			kernels: []Option{},
			present: func() bool { return gf256CPU && defaultOptions.useAvx512GFNI },
		},
		{
			// Without GFNI the encoder stops at AVX2 and its family has the shape.
			name:    "12x4-avx2",
			data:    12,
			kernels: avx2Options,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if tt.present != nil && !tt.present() {
				t.Skip("the CPU has no kernels of that instruction set")
			}
			kernels := tt.kernels
			if kernels == nil {
				kernels = gfni256Options
			}
			e, err := New(tt.data, 4, append([]Option{WithMaxGoroutines(1)}, append(kernels, tt.opts...)...)...)
			if err != nil {
				t.Fatal(err)
			}
			r := e.(*reedSolomon)
			if got := r.gf256Gfni256(); got != tt.usable {
				t.Errorf("gf256Gfni256 = %v, want %v", got, tt.usable)
			}
			if !tt.usable {
				if k := gf256KernelFor(r.gf256Rows(), tt.data, 4, r.parity, r.gf256Fixed, true); k != nil &&
					strings.HasPrefix(k.name, "mulGFNI256_") {
					t.Errorf("the gate offered the 256-bit GFNI kernel %s of a family it turned off", k.name)
				}
			}
			// The kernel the call must reach is the coefficient-bit one of the shape where the
			// rows are those of the fixed matrix, and the generic one where they are not.
			want := ""
			if tt.kernel == "" && tt.usable {
				want = gf256Gfni256RowName(t, tt.data, 4, r.gf256Fixed)
			} else if tt.kernel != "" {
				want = tt.kernel
			}
			counts := gf256CountGfni256Kernels(t)
			shards := gf256RandomShards(t, tt.data, 4, size, uint64(len(tt.name))*31+uint64(len(want)))
			if err := e.Encode(shards); err != nil {
				t.Fatal(err)
			}
			if got := gf256RanKernels(counts); !slices.Equal(got, oneName(want)) {
				t.Errorf("the kernels of the 256-bit GFNI table that ran for %dx%d encode of %d bytes: got %v, want %v",
					tt.data, 4, size, got, oneName(want))
			}
		})
	}
}

// oneName returns the name in a slice, and nil for the empty name, which stands for no kernel.
func oneName(name string) []string {
	if name == "" {
		return nil
	}
	return []string{name}
}

// gf256Avx512BWRowName returns the name of the row of the AVX-512BW table of a shape, or the empty
// string when that table holds no row of it.
func gf256Avx512BWRowName(inputs, outputs int) string {
	for _, k := range gf256Avx512BWTable {
		if k.inputs == inputs && k.outputs == outputs {
			return k.name
		}
	}
	return ""
}

// TestGF256DispatchAVX512BWChosen shows that an encoder that stops at AVX-512 without GFNI reaches
// the kernel of the AVX-512BW table for the default matrix of 12x4 and none of the AVX-512 GFNI
// rows, that a call whose rows are not those of the fixed matrix reaches neither, and that an
// encoder that still has the kernels of GFNI reaches no kernel of the AVX-512BW family at all.
func TestGF256DispatchAVX512BWChosen(t *testing.T) {
	skipUnlessAvx512BWDispatch(t)
	const size = 87360
	for _, tt := range []struct {
		name string
		data int
		// kernels are the options that pick the instruction set of the encoder, the AVX-512 set of
		// the benchmarks when the case names none.
		kernels []Option
		opts    []Option
		fixed   bool
		row     bool
		present func() bool
	}{
		{name: "12x4-default", data: 12, fixed: true, row: true},
		{name: "12x4-cauchy", data: 12, opts: []Option{WithCauchyMatrix()}},
		{name: "10x4-default", data: 10, fixed: true},
		{name: "4x4-default", data: 4},
		{
			// The kernels of GFNI are the ones the package prefers wherever it has them, so the
			// kernel of the AVX-512BW family must not take their shape away.
			name:    "12x4-gfni",
			data:    12,
			kernels: []Option{},
			fixed:   true,
			present: func() bool { return gf256CPU && defaultOptions.useAvx512GFNI },
		},
		{
			// The kernels of GFNI with AVX are the ones the package prefers over its AVX2 code
			// generation, and they beat the arithmetic doubling of this family too.
			name:    "12x4-avxgfni",
			data:    12,
			fixed:   true,
			kernels: []Option{WithGFNI(false), WithAVX512(false)},
			present: func() bool { return defaultOptions.useAvxGNFI },
		},
		{
			// GFNI with AVX alone, on a CPU that also has AVX-512: the gate of the family must
			// refuse the shape here too, since the affine transform of GFNI beats arithmetic
			// doubling wherever the CPU has it.
			name:    "12x4-avx512-avxgfni",
			data:    12,
			fixed:   true,
			kernels: []Option{WithGFNI(false)},
			present: func() bool { return defaultOptions.useAvxGNFI && gf256Avx512BWCPU && defaultOptions.useAVX512 },
		},
	} {
		for _, w := range gf256Workers {
			t.Run(tt.name+"/"+w.name, func(t *testing.T) {
				if tt.present != nil && !tt.present() {
					t.Skip("the CPU has no kernels of that instruction set")
				}
				kernels := tt.kernels
				if kernels == nil {
					kernels = avx512BWOptions
				}
				opts := append([]Option{w.option(size)}, kernels...)
				opts = append(opts, tt.opts...)
				e, err := New(tt.data, 4, opts...)
				if err != nil {
					t.Fatal(err)
				}
				if got := e.(*reedSolomon).gf256Fixed; got != tt.fixed {
					t.Errorf("New recorded the parity rows as fixed = %v, want %v", got, tt.fixed)
				}
				counts := gf256CountAvx512BWkernels(t)
				table := gf256CountKernels(t)
				shards := gf256RandomShards(t, tt.data, 4, size, uint64(len(tt.name))*31+uint64(len(w.name)))
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				want := []string(nil)
				if name := gf256Avx512BWRowName(tt.data, 4); tt.row {
					if name == "" {
						t.Fatalf("the AVX-512BW table holds no %dx%d row", tt.data, 4)
					}
					want = []string{name}
				}
				if got := gf256RanKernels(counts); !slices.Equal(got, want) {
					t.Errorf("the kernels of the AVX-512BW table that ran for %dx%d encode of %d bytes: got %v, want %v",
						tt.data, 4, size, got, want)
				}
				if tt.row {
					if got := gf256RanKernels(table); len(got) != 0 {
						t.Errorf("the kernels of the AVX-512 GFNI table that ran for %dx%d: got %v, want none",
							tt.data, 4, got)
					}
				}
			})
		}
	}
}

// TestGF256DispatchAVX512BWEncode encodes every shape of the dispatch table at every size of it
// with the options that leave AVX-512 without GFNI as the widest instruction set, and compares the
// parity with galMultiply over the parity rows of the encoder. The shapes the AVX-512BW table holds
// no kernel of go the kernels of the package.
func TestGF256DispatchAVX512BWEncode(t *testing.T) {
	skipUnlessAvx512BWDispatch(t)
	for _, sh := range dispatchShapes {
		for _, size := range dispatchSizes {
			t.Run(fmt.Sprintf("%dx%d/%d", sh.data, sh.parity, size), func(t *testing.T) {
				base, err := New(sh.data, sh.parity, avx512BWOptions...)
				if err != nil {
					t.Fatal(err)
				}
				shards := gf256RandomShards(t, sh.data, sh.parity, size, uint64(size)*8+uint64(sh.data))
				want := gf256Reference(base.(*reedSolomon).parity, shards[:sh.data], 0, size)
				for _, w := range gf256Workers {
					t.Run(w.name, func(t *testing.T) {
						for i := sh.data; i < len(shards); i++ {
							gf256FillPattern(shards[i], i)
						}
						opts := append([]Option{w.option(size)}, avx512BWOptions...)
						e, err := New(sh.data, sh.parity, opts...)
						if err != nil {
							t.Fatal(err)
						}
						if err := e.Encode(shards); err != nil {
							t.Fatal(err)
						}
						gf256CheckShards(t, w.name, shards[sh.data:], want)
					})
				}
			})
		}
	}
}

// TestGF256DispatchAVX512BWReconstruct reconstructs 12x4 shards with the options that leave
// AVX-512 without GFNI as the widest instruction set. The rows those calls hand codeSomeShards are
// not the parity rows of the encoder, so the kernel of the fixed matrix must not serve them and the
// parity of the shape must still come out right.
func TestGF256DispatchAVX512BWReconstruct(t *testing.T) {
	skipUnlessAvx512BWDispatch(t)
	const data, parity, size = 12, 4, 87360
	shards := gf256RandomShards(t, data, parity, size, 11)
	base, err := New(data, parity, avx512BWOptions...)
	if err != nil {
		t.Fatal(err)
	}
	if err := base.Encode(shards); err != nil {
		t.Fatal(err)
	}
	want := make([][]byte, len(shards))
	for i := range shards {
		want[i] = bytes.Clone(shards[i])
	}
	for _, ls := range []struct {
		name string
		lost []int
	}{
		{name: "parity", lost: []int{data, data + 1, data + 2, data + 3}},
		{name: "mixed", lost: []int{0, 1, data, data + 1}},
		{name: "data1", lost: []int{3}},
		{name: "data3", lost: []int{0, 5, 11}},
		{name: "parity2", lost: []int{data, data + 3}},
	} {
		for _, w := range gf256Workers {
			t.Run(ls.name+"/"+w.name, func(t *testing.T) {
				got := make([][]byte, len(shards))
				for i := range shards {
					got[i] = bytes.Clone(shards[i])
				}
				for _, l := range ls.lost {
					got[l] = nil
				}
				opts := append([]Option{w.option(size)}, avx512BWOptions...)
				e, err := New(data, parity, opts...)
				if err != nil {
					t.Fatal(err)
				}
				counts := gf256CountAvx512BWkernels(t)
				if err := e.Reconstruct(got); err != nil {
					t.Fatal(err)
				}
				if ran := gf256RanKernels(counts); len(ran) != 0 {
					t.Errorf("the kernels of the AVX-512BW table ran for the rows of a reconstruction: got %v, want none", ran)
				}
				gf256CheckShards(t, ls.name+"/"+w.name, got, want)
			})
		}
	}
}
