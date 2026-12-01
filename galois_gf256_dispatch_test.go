// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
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
	for _, sh := range dispatchShapes {
		for _, size := range dispatchSizes {
			t.Run(fmt.Sprintf("%dx%d/%d", sh.data, sh.parity, size), func(t *testing.T) {
				// The rows and the data shards are the same for both goroutine settings, so the
				// reference of the shape is built once.
				base, err := New(sh.data, sh.parity)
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
						e, err := New(sh.data, sh.parity, w.option(size))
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

// gf256CountKernels wraps every kernel of the dispatch table with a counter and returns the
// counters by kernel name, so that a test sees which kernel of the table a call reached. The
// table is restored when the test ends.
func gf256CountKernels(t *testing.T) map[string]*atomic.Int32 {
	t.Helper()
	counts := make(map[string]*atomic.Int32, len(gf256Table))
	for i := range gf256Table {
		var calls atomic.Int32
		inner := gf256Table[i].kernel
		gf256Table[i].kernel = func(matrix []gf256Matrix, in, out [][]byte, start, n int) {
			calls.Add(1)
			inner(matrix, in, out, start, n)
		}
		counts[gf256Table[i].name] = &calls
		// The row goes back on the table by index, which the counters do not change.
		t.Cleanup(func() { gf256Table[i].kernel = inner })
	}
	return counts
}

// gf256ChosenCase is one encoder of TestGF256DispatchChosen: the data shards of a 4 parity shard
// encoder, its shard size and options, whether New must find its parity rows fixed, and the kernel
// of the table its Encode must reach, empty for none.
type gf256ChosenCase struct {
	name   string
	data   int
	size   int
	opts   []Option
	fixed  bool
	kernel string
}

// testGF256Chosen encodes with each case, with one goroutine and with the goroutines a storage
// server asks for, and checks which kernels of the table ran. It then encodes 12x4 with the option
// off, which turns the instruction set of the table off, and checks that no kernel of it ran.
func testGF256Chosen(t *testing.T, cases []gf256ChosenCase, offName string, off Option) {
	for _, tt := range cases {
		for _, w := range gf256Workers {
			t.Run(tt.name+"/"+w.name, func(t *testing.T) {
				opts := append([]Option{w.option(tt.size)}, tt.opts...)
				e, err := New(tt.data, 4, opts...)
				if err != nil {
					t.Fatal(err)
				}
				if got := e.(*reedSolomon).gf256Fixed; got != tt.fixed {
					t.Errorf("New recorded the parity rows as fixed = %v, want %v", got, tt.fixed)
				}
				counts := gf256CountKernels(t)
				shards := gf256RandomShards(t, tt.data, 4, tt.size, uint64(len(tt.name))*31+uint64(len(w.name)))
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				// The parallel path splits the shard into a range per goroutine and every range
				// that is wide enough runs the kernel once, so the kernel of the shape counting at
				// least one call means the dispatch reached it. The other rows of the table must
				// stay untouched.
				if tt.kernel != "" && counts[tt.kernel].Load() == 0 {
					t.Errorf("kernel %s never ran for %dx%d encode of %d bytes", tt.kernel, tt.data, 4, tt.size)
				}
				for name, calls := range counts {
					if name == tt.kernel || calls.Load() == 0 {
						continue
					}
					t.Errorf("kernel %s ran %d times for %dx%d encode of %d bytes, want 0",
						name, calls.Load(), tt.data, 4, tt.size)
				}
			})
		}
	}

	t.Run(offName, func(t *testing.T) {
		counts := gf256CountKernels(t)
		e, err := New(12, 4, WithMaxGoroutines(1), off)
		if err != nil {
			t.Fatal(err)
		}
		shards := gf256RandomShards(t, 12, 4, 87360, 7)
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

// gf256RowName returns the name of the row of the table for inputs by outputs whose cbit field is
// cbit, and fails t when the table has no such row.
func gf256RowName(t *testing.T, inputs, outputs int, cbit bool) string {
	t.Helper()
	for _, k := range gf256Table {
		if k.inputs == inputs && k.outputs == outputs && k.cbit == cbit {
			return k.name
		}
	}
	t.Fatalf("the table holds no %dx%d row with cbit %v", inputs, outputs, cbit)
	return ""
}

// TestGF256DispatchCauchyMatrix encodes 12x4 built with WithCauchyMatrix, whose rows are not those
// of cbitMatrix12x4, and compares the parity with galMultiply over the rows of the encoder, which
// proves that the kernel tied to one matrix does not serve them.
func TestGF256DispatchCauchyMatrix(t *testing.T) {
	skipUnlessDispatch(t)
	cbitKernel := gf256RowName(t, 12, 4, true)
	genericKernel := gf256RowName(t, 12, 4, false)
	for _, size := range dispatchCauchySizes {
		for _, w := range gf256Workers {
			t.Run(strconv.Itoa(size)+"/"+w.name, func(t *testing.T) {
				base, err := New(12, 4, WithCauchyMatrix())
				if err != nil {
					t.Fatal(err)
				}
				shards := gf256RandomShards(t, 12, 4, size, uint64(size)*3+1)
				want := gf256Reference(base.(*reedSolomon).parity, shards[:12], 0, size)
				counts := gf256CountKernels(t)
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

// TestGF256DispatchUpdateReconstruct updates and reconstructs 12x4 shards, the calls that hand
// codeSomeShards rows other than the parity rows, and checks the shards against galMultiply over
// the rows of the encoder.
func TestGF256DispatchUpdateReconstruct(t *testing.T) {
	const (
		data, parity, size = 12, 4, 87360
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
					want := make([][]byte, len(shards))
					for i := range shards {
						want[i] = bytes.Clone(shards[i])
					}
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

// TestGF256DispatchReconstructChosen rebuilds lost shards of a 12+4 encoder and shows which row
// of the table the rebuild reaches. A rebuild multiplies the 12 surviving shards by one row of the
// decode matrix for each lost data shard, and the parity rows of the encoder for each lost parity
// shard, so losing one to three shards of one kind is a 12x1 to 12x3 multiply with rows that are
// not all the parity rows. The rebuilt shards must equal the originals.
func TestGF256DispatchReconstructChosen(t *testing.T) {
	skipUnlessDispatch(t)
	const data, parity, size = 12, 4, 87360
	for _, tt := range []struct {
		name string
		lost []int
		// outputs are the output counts of the multiplies the rebuild makes. Lost data and lost
		// parity shards come out of one multiply, so a mixed loss is one multiply over all of them.
		outputs []int
	}{
		{name: "data1", lost: []int{3}, outputs: []int{1}},
		{name: "data2", lost: []int{3, 7}, outputs: []int{2}},
		{name: "data3", lost: []int{0, 5, 11}, outputs: []int{3}},
		{name: "parity1", lost: []int{data + 2}, outputs: []int{1}},
		{name: "parity2", lost: []int{data, data + 3}, outputs: []int{2}},
		{name: "parity3", lost: []int{data, data + 1, data + 2}, outputs: []int{3}},
		{name: "mixed", lost: []int{2, data + 1}, outputs: []int{2}},
		{name: "data1-parity2", lost: []int{9, data, data + 2}, outputs: []int{3}},
	} {
		for _, w := range gf256Workers {
			t.Run(tt.name+"/"+w.name, func(t *testing.T) {
				e, err := New(data, parity, w.option(size))
				if err != nil {
					t.Fatal(err)
				}
				shards := gf256RandomShards(t, data, parity, size, uint64(len(tt.name))*13+uint64(len(w.name)))
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				want := make([][]byte, len(shards))
				for i := range shards {
					want[i] = bytes.Clone(shards[i])
				}
				for _, l := range tt.lost {
					shards[l] = nil
				}
				expect := make(map[string]bool)
				for _, o := range tt.outputs {
					expect[gf256RowName(t, data, o, false)] = true
				}
				counts := gf256CountKernels(t)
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
