// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package reedsolomon

import (
	"fmt"
	"runtime"
	"testing"
)

// BenchmarkGF256 times Encode and Reconstruct at the sizes a storage server
// uses, for every kernel family the running CPU has.
//
// Each sub-benchmark is named <op>/<shape>/<path>/<goroutines>. The op is
// encode or reconstruct, the shape is the data x parity shard counts with the
// number of nil data shards appended for reconstruct, the path is the kernel
// family chosen with options, and the goroutines field is g1 for a single
// goroutine or auto for the count WithAutoGoroutines asks for.
//
// The encoder is built with the path options and the goroutine option only, so
// the call follows what a storage server does. A path the CPU does not have is
// skipped.
func BenchmarkGF256(b *testing.B) {
	kernels := gf256Kernels()
	if len(kernels) == 0 {
		b.Skipf("no %s kernel families known", runtime.GOARCH)
	}
	for _, shape := range gf256Shapes() {
		for _, kernel := range kernels {
			for _, workers := range gf256Workers {
				b.Run(shape.op+"/"+shape.name+"/"+kernel.name+"/"+workers.name, func(b *testing.B) {
					if !kernel.present() {
						b.Skip(kernel.absent)
					}
					opts := make([]Option, 0, len(kernel.opts)+1)
					opts = append(opts, kernel.opts...)
					opts = append(opts, workers.option(shape.size))
					r, err := New(shape.data, shape.parity, opts...)
					if err != nil {
						b.Fatal(err)
					}
					if shape.op == opEncode {
						benchmarkGF256Encode(b, r, shape)
					} else {
						benchmarkGF256Reconstruct(b, r, shape)
					}
				})
			}
		}
	}
}

const (
	opEncode      = "encode"
	opReconstruct = "reconstruct"

	// storageShardSize is 1 MiB divided by 12 data shards, rounded up.
	storageShardSize = 87382
)

// gf256Shape is one benchmark input: an operation over a shard layout.
type gf256Shape struct {
	op     string
	name   string
	data   int
	parity int
	size   int
	lost   int
}

// gf256Shapes returns the layouts a storage server runs: a 16 drive layout with 1 MiB blocks for
// encode and reconstruct, the 8 drive and 4 drive layouts for encode, and the sets of 5 to 11 data
// shards with 4 parity shards for encode, each at the shard size a 1 MiB block gives it.
func gf256Shapes() []gf256Shape {
	shapes := []gf256Shape{
		{op: opEncode, name: "12x4", data: 12, parity: 4, size: storageShardSize},
		{op: opEncode, name: "4x4", data: 4, parity: 4, size: 256 << 10},
		{op: opEncode, name: "2x2", data: 2, parity: 2, size: 512 << 10},
	}
	for _, data := range []int{5, 6, 7, 8, 9, 10, 11} {
		shapes = append(shapes, gf256Shape{
			op:     opEncode,
			name:   fmt.Sprintf("%dx4", data),
			data:   data,
			parity: 4,
			size:   blockShardSize(data),
		})
	}
	for _, lost := range []int{1, 2, 3, 4} {
		shapes = append(shapes, gf256Shape{
			op:     opReconstruct,
			name:   fmt.Sprintf("12x4-lost%d", lost),
			data:   12,
			parity: 4,
			size:   storageShardSize,
			lost:   lost,
		})
	}
	return shapes
}

// blockShardSize returns the shard size a 1 MiB block gives an encoder of data data shards: 1 MiB
// divided by them and rounded up to a multiple of 64, the bytes one iteration of a 64-byte kernel
// covers.
func blockShardSize(data int) int {
	const blockSize = 1 << 20
	return ceil64((blockSize + data - 1) / data)
}

// ceil64 rounds size up to a multiple of 64.
func ceil64(size int) int {
	return (size + 63) &^ 63
}

// gf256Kernel is one kernel family of the CPU, reached through options only.
type gf256Kernel struct {
	name    string
	opts    []Option
	present func() bool
	absent  string
}

// gf256Workers are the goroutine settings of each sub-benchmark.
var gf256Workers = []struct {
	name   string
	option func(shardSize int) Option
}{
	{name: "g1", option: func(int) Option { return WithMaxGoroutines(1) }},
	{name: "auto", option: func(shardSize int) Option { return WithAutoGoroutines(shardSize) }},
}

// gf256Kernels returns the kernel families of the running architecture, in the
// order the benchmarks run them. The options of a family turn off the families
// above it, because each family is the default only when nothing better is on.
func gf256Kernels() []gf256Kernel {
	switch runtime.GOARCH {
	case "amd64":
		return []gf256Kernel{
			{
				name:    "gfni512",
				present: func() bool { return defaultOptions.useAvx512GFNI },
				absent:  "CPU has no AVX-512 GFNI",
			},
			{
				name:    "avxgfni",
				opts:    []Option{WithGFNI(false), WithAVX512(false)},
				present: func() bool { return defaultOptions.useAvxGNFI },
				absent:  "CPU has no AVX GFNI",
			},
			{
				name:    "avx2",
				opts:    []Option{WithGFNI(false), WithAVX512(false), WithAVXGFNI(false)},
				present: func() bool { return defaultOptions.useAVX2 },
				absent:  "CPU has no AVX2",
			},
		}
	case "arm64":
		return []gf256Kernel{
			{
				name:    "sve",
				present: func() bool { return defaultOptions.useSVE },
				absent:  "CPU has no SVE",
			},
			{
				name:    "neon",
				opts:    []Option{WithSVE(false)},
				present: func() bool { return defaultOptions.useNEON },
				absent:  "CPU has no NEON",
			},
		}
	}
	return nil
}

// benchmarkGF256Encode times Encode on shards that hold their data for the
// whole benchmark run.
func benchmarkGF256Encode(b *testing.B, r Encoder, shape gf256Shape) {
	shards := r.(Extensions).AllocAligned(shape.size)
	for s := range shape.data {
		fillRandom(shards[s])
	}
	// Warm up so initialization is eliminated.
	if err := r.Encode(shards); err != nil {
		b.Fatal(err)
	}

	b.SetBytes(int64(shape.size * (shape.data + shape.parity)))
	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if err := r.Encode(shards); err != nil {
			b.Fatal(err)
		}
	}
}

// benchmarkGF256Reconstruct times Reconstruct with shape.lost data shards set
// to nil before every call, so each iteration rebuilds them.
func benchmarkGF256Reconstruct(b *testing.B, r Encoder, shape gf256Shape) {
	shards := r.(Extensions).AllocAligned(shape.size)
	for s := range shape.data {
		fillRandom(shards[s])
	}
	if err := r.Encode(shards); err != nil {
		b.Fatal(err)
	}

	b.SetBytes(int64(shape.size * (shape.data + shape.parity)))
	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		for s := range shape.lost {
			shards[s] = nil
		}
		if err := r.Reconstruct(shards); err != nil {
			b.Fatal(err)
		}
	}
}
