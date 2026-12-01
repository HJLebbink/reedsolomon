// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"sync/atomic"
	"testing"
)

// The tests of the calls that accumulate into their outputs instead of clearing them: EncodeIdx,
// which adds the parity of one data shard at a time, and DecodeIdx, which adds the multiply of the
// shards it was given into the shards it rebuilds. Both hand codeSomeShards a call that does not
// clear its outputs, which is the call the rows of the add form of the dispatch table serve.

// gf256AddSizes are the shard sizes of these calls: the 1 KiB shard and the one a 1 MiB block gives
// a server of 12 data shards.
var gf256AddSizes = []int{1024, storageShardSize}

// TestGF256AddEncodeIdx encodes the data shards of a server of 12+4 with Encode and, from the same
// data shards, with EncodeIdx of every data shard in turn. The parity the EncodeIdx calls add into
// starts filled with the pattern of gf256FillPattern, and the parity that comes out of them must be
// that pattern with the parity of Encode XORed into it: the calls keep what the caller left there.
func TestGF256AddEncodeIdx(t *testing.T) {
	const data, parity = 12, 4
	for _, size := range gf256AddSizes {
		for _, w := range gf256Workers {
			t.Run(fmt.Sprintf("%d/%s", size, w.name), func(t *testing.T) {
				e, err := New(data, parity, w.option(size))
				if err != nil {
					t.Fatal(err)
				}
				shards := gf256RandomShards(t, data, parity, size, uint64(size)*3+uint64(len(w.name)))
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				encoded := make([][]byte, parity)
				for i := range encoded {
					encoded[i] = bytes.Clone(shards[data+i])
				}

				added := make([][]byte, parity)
				// The bytes the calls find where they write, kept aside to build what must come out.
				was := make([][]byte, parity)
				for i := range added {
					added[i] = make([]byte, size)
					gf256FillPattern(added[i], i)
					was[i] = bytes.Clone(added[i])
				}
				for j := range data {
					if err := e.EncodeIdx(shards[j], j, added); err != nil {
						t.Fatal(err)
					}
				}
				for i := range added {
					want := gf256AddWant(was[i], encoded[i])
					if !bytes.Equal(added[i], want) {
						t.Errorf("%d bytes, %s: parity %d of EncodeIdx: got %x, want %x",
							size, w.name, i, firstDiff(added[i], want), want[:min(64, len(want))])
					}
				}
			})
		}
	}
}

// TestGF256AddDecodeIdx rebuilds one, two and three shards of a server of 12+4 that lost four, from
// the twelve that survived. The shards it rebuilds start filled with the pattern of
// gf256FillPattern, and each must come out as that pattern with the shard Reconstruct gives back
// for the same loss XORed into it. The half case hands the twelve shards over in two calls of six
// each, the progressive use of the call, where the second call adds to what the first left.
func TestGF256AddDecodeIdx(t *testing.T) {
	const data, parity = 12, 4
	for _, size := range gf256AddSizes {
		for _, rebuild := range []int{1, 2, 3} {
			for _, whole := range []bool{true, false} {
				mode := "half"
				if whole {
					mode = "whole"
				}
				t.Run(fmt.Sprintf("%d/rebuild%d/%s", size, rebuild, mode), func(t *testing.T) {
					for _, w := range gf256Workers {
						e, err := New(data, parity, w.option(size))
						if err != nil {
							t.Fatal(err)
						}
						seed := uint64(size)*5 + uint64(rebuild)*29 + uint64(len(w.name))
						shards := gf256RandomShards(t, data, parity, size, seed)
						if err := e.Encode(shards); err != nil {
							t.Fatal(err)
						}
						// Reconstruct of the same loss is the reference of the call.
						want := make([][]byte, len(shards))
						for i := range shards {
							want[i] = bytes.Clone(shards[i])
						}
						for _, l := range gf256AddLost {
							want[l] = nil
						}
						if err := e.Reconstruct(want); err != nil {
							t.Fatal(err)
						}

						expectInput := make([]bool, len(shards))
						input := make([][]byte, len(shards))
						var given []int
						for i := range expectInput {
							if slices.Contains(gf256AddLost, i) {
								continue
							}
							expectInput[i] = true
							input[i] = shards[i]
							given = append(given, i)
						}
						dst := make([][]byte, len(shards))
						// The bytes the call finds where it writes, kept aside to build what must
						// come out.
						was := make([][]byte, len(shards))
						for _, l := range gf256AddLost[:rebuild] {
							dst[l] = make([]byte, size)
							gf256FillPattern(dst[l], l)
							was[l] = bytes.Clone(dst[l])
						}
						ext := e.(Extensions)
						if whole {
							if err := ext.DecodeIdx(dst, expectInput, input); err != nil {
								t.Fatal(err)
							}
						} else {
							half := len(given) / 2
							first := make([][]byte, len(shards))
							second := make([][]byte, len(shards))
							copy(first[:half], input[:half])
							copy(second[half:], input[half:])
							if err := ext.DecodeIdx(dst, expectInput, first); err != nil {
								t.Fatal(err)
							}
							if err := ext.DecodeIdx(dst, expectInput, second); err != nil {
								t.Fatal(err)
							}
						}
						for _, l := range gf256AddLost[:rebuild] {
							expect := gf256AddWant(was[l], want[l])
							if !bytes.Equal(dst[l], expect) {
								t.Errorf("%d bytes, %s, rebuild %d: shard %d of DecodeIdx: got %x, want %x",
									size, w.name, rebuild, l, firstDiff(dst[l], expect), expect[:min(64, len(expect))])
							}
						}
					}
				})
			}
		}
	}
}

// TestGF256AddChosen shows which row of the dispatch table the two accumulate calls reach: the row
// of the add form of their shape, where the table holds one, and no kernel of the table at all
// where it holds none.
func TestGF256AddChosen(t *testing.T) {
	skipUnlessDispatch(t)
	const data, parity = 12, 4
	for _, size := range gf256AddSizes {
		t.Run(fmt.Sprintf("encodeidx/%d", size), func(t *testing.T) {
			e, err := New(data, parity, WithMaxGoroutines(1))
			if err != nil {
				t.Fatal(err)
			}
			shards := gf256RandomShards(t, data, parity, size, uint64(size))
			if err := e.Encode(shards); err != nil {
				t.Fatal(err)
			}
			// EncodeIdx only hands the call to the kernel path from a shard of a whole round, so
			// below r.o.perRound it runs the ordinary multiply of the package and reaches no row.
			var want []string
			if name := gf256AddRowName(1, parity); name != "" && size >= e.(*reedSolomon).o.perRound {
				want = []string{name}
			}
			counts := gf256CountKernels(t)
			for j := range data {
				if err := e.EncodeIdx(shards[j], j, shards[data:]); err != nil {
					t.Fatal(err)
				}
			}
			if got := gf256AddRan(counts, nil); !slices.Equal(got, want) {
				t.Errorf("kernels that EncodeIdx of %d bytes ran: got %v, want %v", size, got, want)
			}
		})

		for _, rebuild := range []int{1, 2, 3} {
			t.Run(fmt.Sprintf("decodeidx/%d/rebuild%d", size, rebuild), func(t *testing.T) {
				e, err := New(data, parity, WithMaxGoroutines(1))
				if err != nil {
					t.Fatal(err)
				}
				shards := gf256RandomShards(t, data, parity, size, uint64(size)+uint64(rebuild))
				if err := e.Encode(shards); err != nil {
					t.Fatal(err)
				}
				expectInput := make([]bool, len(shards))
				input := make([][]byte, len(shards))
				for i := range expectInput {
					if slices.Contains(gf256AddLost, i) {
						continue
					}
					expectInput[i] = true
					input[i] = shards[i]
				}
				dst := make([][]byte, len(shards))
				for _, l := range gf256AddLost[:rebuild] {
					dst[l] = make([]byte, size)
				}
				counts := gf256CountKernels(t)
				if err := e.(Extensions).DecodeIdx(dst, expectInput, input); err != nil {
					t.Fatal(err)
				}
				var want []string
				if name := gf256AddRowName(data, rebuild); name != "" {
					want = []string{name}
				}
				if got := gf256AddRan(counts, nil); !slices.Equal(got, want) {
					t.Errorf("kernels that DecodeIdx of %d bytes and %d outputs ran: got %v, want %v",
						size, rebuild, got, want)
				}
			})
		}
	}
}

// gf256AddWant returns the bytes of got with want XORed into them, which is what a call that adds
// into its outputs leaves where it wrote.
func gf256AddWant(got, want []byte) []byte {
	out := make([]byte, len(want))
	for k := range out {
		out[k] = got[k] ^ want[k]
	}
	return out
}

// gf256AddRowName returns the name of the row of the table of the add form for inputs by outputs, or
// the empty string when the table of the architecture holds none.
func gf256AddRowName(inputs, outputs int) string {
	for _, k := range gf256Table {
		if k.inputs == inputs && k.outputs == outputs && k.add {
			return k.name
		}
	}
	return ""
}

// gf256AddRan returns the sorted names of the counted kernels that called more often than before,
// which is how the test of one call ignores what the calls before it counted.
func gf256AddRan(counts map[string]*atomic.Int32, before map[string]int32) []string {
	var ran []string
	for name, calls := range counts {
		if calls.Load()-before[name] != 0 {
			ran = append(ran, name)
		}
	}
	slices.Sort(ran)
	return ran
}
