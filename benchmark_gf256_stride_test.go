// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !nounsafe && !gccgo && !appengine

package reedsolomon

import (
	"fmt"
	"testing"
)

// strideSizes are the shard sizes BenchmarkGF256Stride runs at. Every size but
// storageShardSize has an aligned stride that is a multiple of the page size,
// which is the layout that puts shards in the same cache sets.
var strideSizes = []int{16 << 10, 64 << 10, storageShardSize, 128 << 10, 256 << 10, 1 << 20}

// strideGaps are the paddings BenchmarkGF256Stride compares, in bytes
// between two shards of one block: none, and the padding AllocAligned uses.
var strideGaps = []int{0, shardPad}

// strideShapes are the shard layouts BenchmarkGF256Stride runs, one goroutine
// each.
var strideShapes = []struct {
	name         string
	data, parity int
}{
	{name: "12x4", data: 12, parity: 4},
	{name: "4x4", data: 4, parity: 4},
}

// BenchmarkGF256Stride times Encode on shards that all share one allocation,
// the way AllocAligned lays them out, with the padding between two shards set
// to each candidate. The kernel work is the same in every sub-benchmark; only
// the distance between the shards changes.
//
// Each sub-benchmark is named <shape>/<size>/gap<bytes>, where the shape is the
// data x parity shard counts, the size is the shard size in bytes and the
// padding is the number of bytes between the stride of two shards.
func BenchmarkGF256Stride(b *testing.B) {
	for _, shape := range strideShapes {
		for _, size := range strideSizes {
			r, err := New(shape.data, shape.parity, WithMaxGoroutines(1))
			if err != nil {
				b.Fatal(err)
			}
			for _, gap := range strideGaps {
				b.Run(fmt.Sprintf("%s/%d/gap%d", shape.name, size, gap), func(b *testing.B) {
					shards := allocAlignedGap(shape.data+shape.parity, size, gap)
					for s := range shape.data {
						fillRandom(shards[s])
					}
					// Warm up so initialization is eliminated.
					if err := r.Encode(shards); err != nil {
						b.Fatal(err)
					}

					b.SetBytes(int64(size * (shape.data + shape.parity)))
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						if err := r.Encode(shards); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}
