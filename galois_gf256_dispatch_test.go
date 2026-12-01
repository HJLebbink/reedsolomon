// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"strconv"
	"sync/atomic"
	"testing"
)

// The tests of the dispatch table that both architectures share. The test file of each
// architecture supplies dispatchShapes, dispatchSizes, dispatchCauchySizes, skipUnlessDispatch and
// the cases of TestGF256DispatchChosen.

// TestGF256DispatchEncode encodes every shape of the dispatch table at every size of the table,
// with one goroutine and with the goroutines a storage server asks for, and compares the parity
// with galMultiply over the parity rows of the encoder. The sizes below the bytes one iteration of
// a kernel covers are part of the test too: they must go the way the package otherwise goes.
func TestGF256DispatchEncode(t *testing.T) {
	testGF256Encode(t)
}

// testGF256Encode is the body of the encode tests of the dispatch. It encodes every shape of the
// table at every size of the table with the options opts, with one goroutine and with the
// goroutines a storage server asks for, and compares the parity with galMultiply over the parity
// rows of the encoder.
func testGF256Encode(t *testing.T, opts ...Option) {
	for _, sh := range dispatchShapes {
		for _, size := range dispatchSizes {
			t.Run(fmt.Sprintf("%dx%d/%d", sh.data, sh.parity, size), func(t *testing.T) {
				// The rows and the data shards are the same for both goroutine settings, so the
				// reference of the shape is built once.
				base, err := New(sh.data, sh.parity, opts...)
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
						e, err := New(sh.data, sh.parity, append([]Option{w.option(size)}, opts...)...)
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

// gf256CheckShards fails t for every shard of got that differs from the shard of want.
func gf256CheckShards(t *testing.T, label string, got, want [][]byte) {
	t.Helper()
	for i := range want {
		if !bytes.Equal(got[i], want[i]) {
			t.Errorf("%s: shard %d: got %x, want %x", label, i, firstDiff(got[i], want[i]),
				want[i][:min(64, len(want[i]))])
		}
	}
}

// gf256CountTable wraps every kernel of table with a counter and returns the counters by kernel
// name, so that a test sees which kernel of the table a call reached. The wrapper replaces the
// kernel in the backing array of table, and the kernel goes back when the test ends.
func gf256CountTable(t *testing.T, table []gf256KernelEntry) map[string]*atomic.Int32 {
	t.Helper()
	counts := make(map[string]*atomic.Int32, len(table))
	for i := range table {
		var calls atomic.Int32
		inner := table[i].kernel
		table[i].kernel = func(matrix []gf256Matrix, in, out [][]byte, start, n int) {
			calls.Add(1)
			inner(matrix, in, out, start, n)
		}
		counts[table[i].name] = &calls
		// The row goes back on the table by index, which the counters do not change.
		t.Cleanup(func() { table[i].kernel = inner })
	}
	return counts
}

// gf256CountSnapshot returns the calls every counter holds now, which gf256RanKernels takes as the
// point to count from.
func gf256CountSnapshot(counts map[string]*atomic.Int32) map[string]int32 {
	snapshot := make(map[string]int32, len(counts))
	for name, calls := range counts {
		snapshot[name] = calls.Load()
	}
	return snapshot
}

// gf256RanKernels returns the sorted names of the kernels whose counter moved since before, a
// result of gf256CountSnapshot. A nil before counts from zero. This is how the test of one call
// ignores what the calls before it counted.
func gf256RanKernels(counts map[string]*atomic.Int32, before map[string]int32) []string {
	var ran []string
	for name, calls := range counts {
		if calls.Load() != before[name] {
			ran = append(ran, name)
		}
	}
	slices.Sort(ran)
	return ran
}

// gf256ChosenCase is one encoder of TestGF256DispatchChosen: the data shards of an encoder of the
// parity it names (4 when it names none), its shard size and options, whether New must find its
// parity rows fixed, and the kernel of the table its Encode must reach, empty for none.
type gf256ChosenCase struct {
	name   string
	data   int
	parity int
	size   int
	opts   []Option
	fixed  bool
	kernel string
}

// gf256Parity is the parity of the case, 4 when the case names none.
func (tt gf256ChosenCase) gf256Parity() int {
	if tt.parity == 0 {
		return 4
	}
	return tt.parity
}

// testGF256Chosen encodes with each case, with one goroutine and with the goroutines a storage
// server asks for, and checks which kernels of the table ran. It then encodes 12x4 with the option
// off, which turns the instruction set of the table off, and checks that no kernel of it ran.
func testGF256Chosen(t *testing.T, cases []gf256ChosenCase, offName string, off Option) {
	for _, tt := range cases {
		parity := tt.gf256Parity()
		for _, w := range gf256Workers {
			t.Run(tt.name+"/"+w.name, func(t *testing.T) {
				opts := append([]Option{w.option(tt.size)}, tt.opts...)
				e, err := New(tt.data, parity, opts...)
				if err != nil {
					t.Fatal(err)
				}
				if got := e.(*reedSolomon).gf256Fixed; got != tt.fixed {
					t.Errorf("New recorded the parity rows as fixed = %v, want %v", got, tt.fixed)
				}
				counts := gf256CountTable(t, gf256Table)
				shards := gf256RandomShards(t, tt.data, parity, tt.size, uint64(len(tt.name))*31+uint64(len(w.name)))
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				// The parallel path splits the shard into a range per goroutine and every range
				// that is wide enough runs the kernel once, so the kernel of the shape counting at
				// least one call means the dispatch reached it. The other rows of the table must
				// stay untouched.
				if tt.kernel != "" && counts[tt.kernel].Load() == 0 {
					t.Errorf("kernel %s never ran for %dx%d encode of %d bytes", tt.kernel, tt.data, parity, tt.size)
				}
				for name, calls := range counts {
					if name == tt.kernel || calls.Load() == 0 {
						continue
					}
					t.Errorf("kernel %s ran %d times for %dx%d encode of %d bytes, want 0",
						name, calls.Load(), tt.data, parity, tt.size)
				}
			})
		}
	}

	t.Run(offName, func(t *testing.T) {
		counts := gf256CountTable(t, gf256Table)
		e, err := New(12, 4, WithMaxGoroutines(1), off)
		if err != nil {
			t.Fatal(err)
		}
		shards := gf256RandomShards(t, 12, 4, serverShardSize, 7)
		if err := e.Encode(shards); err != nil {
			t.Fatal(err)
		}
		for name, calls := range counts {
			if calls.Load() != 0 {
				t.Errorf("kernel %s ran %d times with %s, want 0", name, calls.Load(), offName)
			}
		}
	})
}

// gf256MatchingRows returns the rows of table for inputs by outputs whose cbit field is cbit and
// whose add field is add, in the order of the table.
func gf256MatchingRows(table []gf256KernelEntry, inputs, outputs int, cbit, add bool) []*gf256KernelEntry {
	var rows []*gf256KernelEntry
	for i := range table {
		k := &table[i]
		if k.inputs == inputs && k.outputs == outputs && k.cbit == cbit && k.add == add {
			rows = append(rows, k)
		}
	}
	return rows
}

// gf256FindRow returns the first row of table for inputs by outputs whose cbit field is cbit and
// whose add field is add, or nil when the table holds none.
func gf256FindRow(table []gf256KernelEntry, inputs, outputs int, cbit, add bool) *gf256KernelEntry {
	if rows := gf256MatchingRows(table, inputs, outputs, cbit, add); len(rows) > 0 {
		return rows[0]
	}
	return nil
}

// gf256MustRow returns the row of table for inputs by outputs whose cbit field is cbit and whose
// add field is add, and fails t when the table has no such row or holds two of them.
func gf256MustRow(t testing.TB, table []gf256KernelEntry, inputs, outputs int, cbit, add bool) *gf256KernelEntry {
	t.Helper()
	rows := gf256MatchingRows(table, inputs, outputs, cbit, add)
	if len(rows) == 0 {
		t.Fatalf("the table holds no %dx%d row with cbit %v and add %v", inputs, outputs, cbit, add)
	}
	if len(rows) > 1 {
		t.Fatalf("the table holds two %dx%d rows with cbit %v and add %v", inputs, outputs, cbit, add)
	}
	return rows[0]
}

// gf256RowNames returns the name of row in a slice, and nil for no row. It is the list of kernels
// a call must reach when the table may hold a row for it.
func gf256RowNames(row *gf256KernelEntry) []string {
	if row == nil {
		return nil
	}
	return []string{row.name}
}

// TestGF256DispatchCauchyMatrix encodes 12x4 built with WithCauchyMatrix, whose rows are not those
// of cbitMatrix12x4, and compares the parity with galMultiply over the rows of the encoder, which
// proves that the kernel tied to one matrix does not serve them.
func TestGF256DispatchCauchyMatrix(t *testing.T) {
	skipUnlessDispatch(t)
	cbitKernel := gf256MustRow(t, gf256Table, 12, 4, true, false).name
	genericKernel := gf256MustRow(t, gf256Table, 12, 4, false, false).name
	for _, size := range dispatchCauchySizes {
		for _, w := range gf256Workers {
			t.Run(strconv.Itoa(size)+"/"+w.name, func(t *testing.T) {
				base, err := New(12, 4, WithCauchyMatrix())
				if err != nil {
					t.Fatal(err)
				}
				shards := gf256RandomShards(t, 12, 4, size, uint64(size)*3+1)
				want := gf256Reference(base.(*reedSolomon).parity, shards[:12], 0, size)
				counts := gf256CountTable(t, gf256Table)
				e, err := New(12, 4, w.option(size), WithCauchyMatrix())
				if err != nil {
					t.Fatal(err)
				}
				if got := e.(*reedSolomon).gf256Fixed; got {
					t.Error("New recorded the parity rows of a Cauchy matrix as fixed")
				}
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				if got := counts[cbitKernel].Load(); got != 0 {
					t.Errorf("the kernel tied to cbitMatrix12x4 ran %d times for a Cauchy matrix, want 0", got)
				}
				if got := counts[genericKernel].Load(); got == 0 {
					t.Errorf("the generic 12x4 kernel never ran for a Cauchy matrix")
				}
				gf256CheckShards(t, w.name, shards[12:], want)
			})
		}
	}
}

// dispatchParitySizes are the shard sizes of the rows of the sets with 2 and 3 parity shards and of
// the row of 8x8: the 1 KiB shard and the one a storage server runs.
var dispatchParitySizes = []int{1024, storageShardSize}

// TestGF256DispatchParityRows encodes every shape of the dispatch table whose parity is not the 4
// of the shapes the table started with, at both sizes of dispatchParitySizes, once with the default
// matrix and once with WithCauchyMatrix, and compares the parity with galMultiply over the rows of
// the encoder. The rows of these shapes are generic ones: they read the coefficients of the call, so
// the kernel of the row must run for both matrices and the parity of the Cauchy encoder must still
// be the one of its own rows, which is what proves that none of them is tied to one matrix.
func TestGF256DispatchParityRows(t *testing.T) {
	skipUnlessDispatch(t)
	for _, sh := range dispatchShapes {
		if sh.parity == 4 {
			continue
		}
		// A generic row serves any coefficients, so it is the one kernel that must run, where
		// the table of the architecture holds a row of the shape.
		want := gf256RowNames(gf256FindRow(gf256Table, sh.data, sh.parity, false, false))
		for _, size := range dispatchParitySizes {
			for _, m := range []struct {
				name string
				opts []Option
			}{
				{name: "default"},
				{name: "cauchy", opts: []Option{WithCauchyMatrix()}},
			} {
				// The rows of the encoder of the matrix are the ones the parity is
				// compared with, so the reference belongs to the matrix.
				base, err := New(sh.data, sh.parity, m.opts...)
				if err != nil {
					t.Fatal(err)
				}
				r := base.(*reedSolomon)
				for _, w := range gf256Workers {
					t.Run(fmt.Sprintf("%dx%d/%d/%s/%s", sh.data, sh.parity, size, m.name, w.name), func(t *testing.T) {
						shards := gf256RandomShards(t, sh.data, sh.parity, size, uint64(size)*8+uint64(sh.data))
						counts := gf256CountTable(t, gf256Table)
						e, err := New(sh.data, sh.parity, append([]Option{w.option(size)}, m.opts...)...)
						if err != nil {
							t.Fatal(err)
						}
						// The table of fixed rows only covers the shapes of four parity
						// shards, so New records neither of these encoders as fixed and
						// the generic row has to serve a call that is not fixed.
						if fixed := e.(*reedSolomon).gf256Fixed; fixed {
							t.Errorf("New recorded the parity rows of the %s matrix of %dx%d as fixed",
								m.name, sh.data, sh.parity)
						}
						if err := e.Encode(shards); err != nil {
							t.Fatal(err)
						}
						if ran := gf256RanKernels(counts, nil); !slices.Equal(ran, want) {
							t.Errorf("kernels that ran for %dx%d encode of %d bytes with the %s matrix: got %v, want %v",
								sh.data, sh.parity, size, m.name, ran, want)
						}
						gf256CheckShards(t, fmt.Sprintf("%dx%d/%d/%s/%s", sh.data, sh.parity, size, m.name, w.name),
							shards[sh.data:], gf256Reference(r.parity, shards[:sh.data], 0, size))
					})
				}
			}
		}
	}
}

// TestGF256DispatchUpdateReconstruct updates and reconstructs 12x4 shards, the calls that hand
// codeSomeShards rows other than the parity rows, and checks the shards against galMultiply over
// the rows of the encoder.
func TestGF256DispatchUpdateReconstruct(t *testing.T) {
	const (
		data, parity, size = 12, 4, serverShardSize
	)
	base, err := New(data, parity)
	if err != nil {
		t.Fatal(err)
	}
	r := base.(*reedSolomon)

	t.Run("update", func(t *testing.T) {
		for _, w := range gf256Workers {
			t.Run(w.name, func(t *testing.T) {
				shards := gf256RandomShards(t, data, parity, size, uint64(len(w.name))+2)
				fresh := gf256RandomShards(t, data, 0, size, uint64(len(w.name))+5)
				e, err := New(data, parity, w.option(size))
				if err != nil {
					t.Fatal(err)
				}
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				if err := e.Update(shards, fresh); err != nil {
					t.Fatal(err)
				}
				// Update brings the parity shards to the parity of the new data shards.
				gf256CheckShards(t, w.name, shards[data:], gf256Reference(r.parity, fresh, 0, size))
			})
		}
	})

	// The lost sets say which shards Reconstruct rebuilds: data shards, parity shards, and a mix
	// of both. Each leaves the shard set as it was, which is what the shards are compared with
	// here.
	for _, ls := range []struct {
		name string
		lost []int
	}{
		{name: "data", lost: []int{0, 1, 2, 3}},
		{name: "parity", lost: []int{data, data + 1, data + 2, data + 3}},
		{name: "mixed", lost: []int{0, 1, data, data + 1}},
	} {
		t.Run("reconstruct-"+ls.name, func(t *testing.T) {
			for _, w := range gf256Workers {
				t.Run(w.name, func(t *testing.T) {
					shards := gf256RandomShards(t, data, parity, size, uint64(ls.lost[0])*17+uint64(len(w.name)))
					e, err := New(data, parity, w.option(size))
					if err != nil {
						t.Fatal(err)
					}
					if err := e.Encode(shards); err != nil {
						t.Fatal(err)
					}
					// The encoded set is the one Reconstruct has to give back.
					want := cloneShards(shards)
					for _, l := range ls.lost {
						shards[l] = nil
					}
					if err := e.Reconstruct(shards); err != nil {
						t.Fatal(err)
					}
					for i := range shards {
						if len(shards[i]) != size {
							t.Fatalf("shard %d has %d bytes after Reconstruct, want %d", i, len(shards[i]), size)
						}
					}
					gf256CheckShards(t, w.name, shards, want)
				})
			}
		})
	}
}

// gf256ReconCase is one rebuild of TestGF256DispatchReconstructChosen: the data shard count of the
// encoder, the shards the test loses, and the output counts of the multiply the rebuild makes.
type gf256ReconCase struct {
	name string
	data int
	lost []int
	// outputs are the output counts of the multiplies the rebuild makes. Lost data and lost
	// parity shards come out of one multiply, so a mixed loss is one multiply over all of them.
	outputs []int
}

// TestGF256DispatchReconstructChosen rebuilds lost shards and shows which row of the table the
// rebuild reaches. A rebuild multiplies the surviving shards by one row of the decode matrix for
// each lost data shard, and by the parity row of the encoder multiplied by that matrix for each
// lost parity shard, so losing one to three shards is a multiply of the data shard count by one to
// three with rows that are not all parity rows, whatever kind of shard was lost. Every row of the
// table of a shape that narrow is checked with the three kinds of loss. The rebuilt shards must
// equal the originals.
func TestGF256DispatchReconstructChosen(t *testing.T) {
	skipUnlessDispatch(t)
	const parity, size, data = 4, serverShardSize, 12
	cases := []gf256ReconCase{
		{name: "data1", data: data, lost: []int{3}, outputs: []int{1}},
		{name: "data2", data: data, lost: []int{3, 7}, outputs: []int{2}},
		{name: "data3", data: data, lost: []int{0, 5, 11}, outputs: []int{3}},
		{name: "parity1", data: data, lost: []int{data + 2}, outputs: []int{1}},
		{name: "parity2", data: data, lost: []int{data, data + 3}, outputs: []int{2}},
		{name: "parity3", data: data, lost: []int{data, data + 1, data + 2}, outputs: []int{3}},
		{name: "mixed", data: data, lost: []int{2, data + 1}, outputs: []int{2}},
		{name: "data1-parity2", data: data, lost: []int{9, data, data + 2}, outputs: []int{3}},
	}
	cases = append(cases, gf256TableReconCases()...)
	for _, tt := range cases {
		for _, w := range gf256Workers {
			t.Run(tt.name+"/"+w.name, func(t *testing.T) {
				e, err := New(tt.data, parity, w.option(size))
				if err != nil {
					t.Fatal(err)
				}
				shards := gf256RandomShards(t, tt.data, parity, size, uint64(len(tt.name))*13+uint64(len(w.name)))
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				want := cloneShards(shards)
				for _, l := range tt.lost {
					shards[l] = nil
				}
				expect := make(map[string]bool)
				for _, o := range tt.outputs {
					expect[gf256MustRow(t, gf256Table, tt.data, o, false, false).name] = true
				}
				counts := gf256CountTable(t, gf256Table)
				if err := e.Reconstruct(shards); err != nil {
					t.Fatal(err)
				}
				for name, calls := range counts {
					switch ran := calls.Load() > 0; {
					case expect[name] && !ran:
						t.Errorf("kernel %s never ran for the rebuild of shards %v", name, tt.lost)
					case !expect[name] && ran:
						t.Errorf("kernel %s ran %d times for the rebuild of shards %v, want 0", name, calls.Load(), tt.lost)
					}
				}
				gf256CheckShards(t, tt.name+"/"+w.name, shards, want)
			})
		}
	}
}

// gf256TableReconCases returns the rebuild case of every row of the table of a multiply narrower
// than the parity of an encoder: the server of that many data shards and 4 parity shards that lost
// as many shards as the row has outputs runs that row. Losing data shards, losing parity shards and
// losing a mix of both are all a multiply of that shape, so every kind is a case of its own. The
// rows of 12 inputs are covered here as well as by the cases the test names itself.
func gf256TableReconCases() []gf256ReconCase {
	var cases []gf256ReconCase
	done := map[[2]int]bool{}
	for _, row := range gf256Table {
		// A rebuild clears the shards it writes, so the rows of the add form never serve one and
		// ask for no case here.
		if row.add || row.outputs >= 4 || done[[2]int{row.inputs, row.outputs}] {
			continue
		}
		done[[2]int{row.inputs, row.outputs}] = true
		data, lost := row.inputs, row.outputs
		kinds := []struct {
			name string
			lost []int
		}{
			{name: "data", lost: shardRange(0, lost)},
			{name: "parity", lost: shardRange(data, data+lost)},
		}
		if lost > 1 {
			// One data shard and the rest parity shards, which is one multiply over both.
			mixed := append(shardRange(0, 1), shardRange(data, data+lost-1)...)
			kinds = append(kinds, struct {
				name string
				lost []int
			}{name: "mixed", lost: mixed})
		}
		for _, kind := range kinds {
			cases = append(cases, gf256ReconCase{
				name:    fmt.Sprintf("%dx%d-%s", data, lost, kind.name),
				data:    data,
				lost:    kind.lost,
				outputs: []int{lost},
			})
		}
	}
	return cases
}

// shardRange returns the shard indices from low up to but not including high.
func shardRange(low, high int) []int {
	indices := make([]int, 0, high-low)
	for i := low; i < high; i++ {
		indices = append(indices, i)
	}
	return indices
}
