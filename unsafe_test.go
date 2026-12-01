// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !nounsafe && !gccgo && !appengine

package reedsolomon

import (
	"fmt"
	"testing"
	"unsafe"
)

// TestShardGap checks the padding rule of shardGap: only a block of more than
// one shard, whose aligned stride is a multiple of the page size and at least
// minPadded, is padded.
func TestShardGap(t *testing.T) {
	for _, tc := range []struct {
		shards, each, want int
	}{
		{shards: 0, each: 65536, want: 0},
		{shards: 1, each: 65536, want: 0},
		{shards: 2, each: 0, want: 0},
		{shards: 2, each: 1, want: 0},
		{shards: 2, each: 64, want: 0},
		{shards: 2, each: 4095, want: 0},          // stride 4096, below minPadded
		{shards: 2, each: 4096, want: 0},          // stride 4096, below minPadded
		{shards: 2, each: 4097, want: 0},          // stride 4160
		{shards: 2, each: 16384, want: shardPad},  // stride 16384
		{shards: 2, each: 65535, want: shardPad},  // stride 65536
		{shards: 16, each: 65536, want: shardPad}, // stride 65536
		{shards: 16, each: storageShardSize, want: 0},
		{shards: 16, each: 1 << 20, want: shardPad},
		{shards: 16, each: (1 << 20) + 64, want: 0},
	} {
		if got := shardGap(tc.shards, tc.each); got != tc.want {
			t.Errorf("shardGap(%d, %d) = %d, want %d", tc.shards, tc.each, got, tc.want)
		}
	}
}

// TestAllocAlignedLayout checks the contract of AllocAligned: the number of
// shards, their lengths, the capacity of a shard, the alignment of every shard
// start, and the distance between two shard starts.
func TestAllocAlignedLayout(t *testing.T) {
	sizes := []int{0, 1, 63, 64, 65, 4096, 16000, 16384, 65535, 65536, storageShardSize, 128 << 10, 256 << 10, 1 << 20, (1 << 20) + 64}
	counts := []int{1, 2, 4, 16}
	for _, each := range sizes {
		for _, shards := range counts {
			t.Run(fmt.Sprintf("%dx%d", shards, each), func(t *testing.T) {
				// The rule written out again, so the test does not agree with
				// the implementation by sharing its arithmetic.
				eachAligned := ((each + 63) / 64) * 64
				stride := eachAligned
				if shards > 1 && eachAligned >= 16<<10 && eachAligned&(pageSize-1) == 0 {
					stride += shardPad
				}
				res := AllocAligned(shards, each)
				if len(res) != shards {
					t.Fatalf("got %d shards, want %d", len(res), shards)
				}
				for i := range res {
					if len(res[i]) != each {
						t.Errorf("shard %d: len = %d, want %d", i, len(res[i]), each)
					}
					if cap(res[i]) != eachAligned {
						t.Errorf("shard %d: cap = %d, want %d", i, cap(res[i]), eachAligned)
					}
					if cap(res[i]) > stride {
						t.Errorf("shard %d: capacity %d reaches past the %d byte distance to the next shard", i, cap(res[i]), stride)
					}
					if got := shardStart(res[i]) % alignStart; got != 0 {
						t.Errorf("shard %d: start address is %d off a %d byte boundary", i, got, alignStart)
					}
					if i > 0 {
						if got := shardStart(res[i]) - shardStart(res[i-1]); int(got) != stride {
							t.Errorf("shard %d: starts %d bytes after shard %d, want %d", i, got, i-1, stride)
						}
					}
				}
			})
		}
	}
}

// TestAllocAlignedGapLayout checks the layout builder that the padding
// benchmark times, including the gaps AllocAligned itself does not use.
func TestAllocAlignedGapLayout(t *testing.T) {
	const shards = 16
	for _, each := range []int{64, 16384, 65536, storageShardSize, 256 << 10} {
		for _, gap := range []int{0, 64, 128, 4096, shardPad} {
			t.Run(fmt.Sprintf("%dx%d/gap%d", shards, each, gap), func(t *testing.T) {
				res := allocAlignedGap(shards, each, gap)
				eachAligned := ((each + 63) / 64) * 64
				stride := eachAligned + gap
				if len(res) != shards {
					t.Fatalf("got %d shards, want %d", len(res), shards)
				}
				for i := range res {
					if len(res[i]) != each {
						t.Errorf("shard %d: len = %d, want %d", i, len(res[i]), each)
					}
					if cap(res[i]) != eachAligned {
						t.Errorf("shard %d: cap = %d, want %d", i, cap(res[i]), eachAligned)
					}
					if got := shardStart(res[i]) % alignStart; got != 0 {
						t.Errorf("shard %d: start address is %d off a %d byte boundary", i, got, alignStart)
					}
					if i > 0 {
						if got := shardStart(res[i]) - shardStart(res[i-1]); int(got) != stride {
							t.Errorf("shard %d: starts %d bytes after shard %d, want %d", i, got, i-1, stride)
						}
					}
				}
			})
		}
	}
}

// TestAllocAlignedShardsDoNotOverlap writes over the whole capacity of one
// shard, and past its length, and checks that no other shard changed.
func TestAllocAlignedShardsDoNotOverlap(t *testing.T) {
	const shards = 8
	for _, each := range []int{4096, 16000, 16384, 65536, storageShardSize, 256 << 10} {
		t.Run(fmt.Sprintf("%dx%d", shards, each), func(t *testing.T) {
			res := AllocAligned(shards, each)
			// keep holds the shard slices of a fresh marking. Shard i and the
			// slack behind it hold the value i+1, so a write that reaches from
			// one shard into the next shows up as a wrong byte.
			keep := make([][]byte, shards)
			mark := func() {
				for i := range res {
					full := res[i][:cap(res[i])]
					for j := range full {
						full[j] = byte(i + 1)
					}
				}
				copy(keep, res)
			}
			check := func(from, to int) {
				t.Helper()
				for i := from; i < to; i++ {
					full := keep[i][:cap(keep[i])]
					for j, v := range full {
						if v != byte(i+1) {
							t.Fatalf("shard %d byte %d = %d, want %d: another shard was written through", i, j, v, i+1)
						}
					}
				}
			}

			mark()
			overwrite(res[0], 0xee)
			check(1, shards)

			mark()
			overwrite(res[shards-1], 0x77)
			check(0, shards-1)

			// Appending past the length of a shard stays inside that shard: the
			// capacity of a shard ends before the next shard starts, so an
			// append that has no room left copies the shard.
			mark()
			appended := append(res[3], 0x5d)
			if appended[len(appended)-1] != 0x5d {
				t.Fatalf("the appended byte = %d, want 0x5d", appended[len(appended)-1])
			}
			if len(appended) != each+1 {
				t.Fatalf("len(appended) = %d, want %d", len(appended), each+1)
			}
			for j, v := range keep[3][:each] {
				if v != 4 {
					t.Fatalf("shard 3 byte %d = %d, want 4: the append changed the data", j, v)
				}
			}
			check(0, 3)
			check(4, shards)
		})
	}
}

// overwrite writes v over the whole capacity of b, the bytes behind its length
// included.
func overwrite(b []byte, v byte) {
	full := b[:cap(b)]
	for i := range full {
		full[i] = v
	}
}

// shardStart is the address the data of a shard starts at.
func shardStart(b []byte) uintptr {
	p := unsafe.SliceData(b)
	return uintptr(unsafe.Pointer(p))
}
