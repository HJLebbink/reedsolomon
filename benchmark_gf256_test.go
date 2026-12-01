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

// BenchmarkGF256Reconstruct times Reconstruct of the server layouts of 4 to 12 data shards and 4
// parity shards, with 1, 2 and 3 shards lost, at the shard size a storage server runs and with one
// goroutine, on the kernel family the CPU gets by default. A rebuild of lost shards of a server of
// data data shards multiplies the data surviving shards, which the encoder fills up to data from
// the parity shards, by one row of the decode matrix per lost shard, so it is a multiply of data
// inputs by lost outputs whatever kind of shard was lost. It is the timing a row of the dispatch
// table of a shape is decided on.
func BenchmarkGF256Reconstruct(b *testing.B) {
	if len(gf256Kernels()) == 0 {
		b.Skipf("no %s kernel families known", runtime.GOARCH)
	}
	for _, data := range []int{4, 5, 6, 7, 8, 9, 10, 11, 12} {
		for _, lost := range []int{1, 2, 3} {
			shape := gf256Shape{
				op:     opReconstruct,
				name:   fmt.Sprintf("%dx4-lost%d", data, lost),
				data:   data,
				parity: 4,
				size:   serverShardSize,
				lost:   lost,
			}
			b.Run(shape.name, func(b *testing.B) {
				r, err := New(shape.data, shape.parity, WithMaxGoroutines(1))
				if err != nil {
					b.Fatal(err)
				}
				benchmarkGF256Reconstruct(b, r, shape)
			})
		}
	}
}

const (
	opEncode      = "encode"
	opReconstruct = "reconstruct"

	// storageShardSize is 1 MiB divided by 12 data shards, rounded up.
	storageShardSize = 87382

	// serverShardSize is the shard size the dispatch table is timed at: 1365 times the 64 bytes
	// one iteration of the narrowest kernel of the table covers.
	serverShardSize = 87360
)

// gf256AddBenchSizes are the shard sizes the two calls that accumulate into their outputs are timed
// at: the one a 1 MiB block gives a server of 12 data shards and a shard of 1 MiB itself.
var gf256AddBenchSizes = []int{storageShardSize, 1 << 20}

// gf256AddLost are the shards a server of 12 data shards and 4 parity shards loses to these calls:
// the four it gives back, so that the twelve that stay are the twelve the call multiplies by.
var gf256AddLost = []int{0, 1, 2, 3}

// BenchmarkGF256EncodeIdx times the parity of a server of 12 data shards and 4 parity shards added
// one data shard at a time with EncodeIdx, at both sizes of gf256AddBenchSizes, with one goroutine
// and with the count a storage server asks for. One iteration makes the twelve calls that together
// produce the parity Encode writes, and the bytes counted are those of that multiply. The parity
// keeps what the calls of the iteration before added to it, which no call reads, so that only the
// calls run in the loop.
func BenchmarkGF256EncodeIdx(b *testing.B) {
	const data, parity = 12, 4
	for _, size := range gf256AddBenchSizes {
		for _, workers := range gf256Workers {
			b.Run(fmt.Sprintf("12x4/%d/%s", size, workers.name), func(b *testing.B) {
				r, err := New(data, parity, workers.option(size))
				if err != nil {
					b.Fatal(err)
				}
				shards := r.(Extensions).AllocAligned(size)
				for s := range data {
					fillRandom(shards[s])
				}
				if err := r.Encode(shards); err != nil {
					b.Fatal(err)
				}
				par := shards[data:]

				b.SetBytes(int64(size * (data + parity)))
				b.ResetTimer()
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					for j := range data {
						if err := r.EncodeIdx(shards[j], j, par); err != nil {
							b.Fatal(err)
						}
					}
				}
			})
		}
	}
}

// BenchmarkGF256DecodeIdx times DecodeIdx of a server of 12 data shards and 4 parity shards that
// lost the four shards of gf256AddLost and rebuilds rebuild of them from the twelve that survived,
// at both sizes of gf256AddBenchSizes, with one goroutine and with the count a storage server asks
// for. The call multiplies the twelve shards it is given by one row of the decode matrix per shard
// it rebuilds and adds the result into those shards, and the bytes counted are those of that
// multiply. The shards it rebuilds keep what the call before added to them.
func BenchmarkGF256DecodeIdx(b *testing.B) {
	const data, parity = 12, 4
	for _, size := range gf256AddBenchSizes {
		for _, rebuild := range []int{1, 2, 3} {
			for _, workers := range gf256Workers {
				b.Run(fmt.Sprintf("12x4/lost%d/%d/%s", rebuild, size, workers.name), func(b *testing.B) {
					r, err := New(data, parity, workers.option(size))
					if err != nil {
						b.Fatal(err)
					}
					shards := r.(Extensions).AllocAligned(size)
					for s := range data {
						fillRandom(shards[s])
					}
					if err := r.Encode(shards); err != nil {
						b.Fatal(err)
					}
					expectInput := make([]bool, data+parity)
					input := make([][]byte, data+parity)
					for i := range expectInput {
						// The four lost shards are the first four data shards.
						if i < len(gf256AddLost) {
							continue
						}
						expectInput[i] = true
						input[i] = shards[i]
					}
					ext := r.(Extensions)
					dst := make([][]byte, data+parity)
					// The shards the call rebuilds come from the allocator of the package as
					// well, because they share the cache sets of the twelve inputs otherwise, and
					// that alone decides how a run of the 1 MiB case turns out.
					rebuilds := ext.AllocAligned(size)
					for i, l := range gf256AddLost[:rebuild] {
						dst[l] = rebuilds[i]
					}
					if err := ext.DecodeIdx(dst, expectInput, input); err != nil {
						b.Fatal(err)
					}

					b.SetBytes(int64(size * (data + rebuild)))
					b.ResetTimer()
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						if err := ext.DecodeIdx(dst, expectInput, input); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}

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
// encode and reconstruct, the 8 drive and 4 drive layouts for encode, the sets of 5 to 11 data
// shards with 4 parity shards for encode, each at the shard size a 1 MiB block gives it, and the
// sets of 2 to 14 data shards with 2 or 3 parity shards and the 8+8 set, all at the shard size the
// 16 drive layout gives a 1 MiB block so that one size serves every encode shape.
func gf256Shapes() []gf256Shape {
	shapes := []gf256Shape{
		{op: opEncode, name: "12x4", data: 12, parity: 4, size: storageShardSize},
		{op: opEncode, name: "4x4", data: 4, parity: 4, size: 256 << 10},
		{op: opEncode, name: "8x8", data: 8, parity: 8, size: storageShardSize},
	}
	for _, parity := range []int{2, 3} {
		for data := 2; data <= 14; data++ {
			shapes = append(shapes, gf256Shape{
				op:     opEncode,
				name:   fmt.Sprintf("%dx%d", data, parity),
				data:   data,
				parity: parity,
				size:   storageShardSize,
			})
		}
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

// The options that pick a kernel family of amd64 as the widest instruction set of an encoder. The
// benchmarks and the tests of the dispatch read these lists, which no other file spells out. They
// are plain literals, so that appending to one copies it.
var (
	// avx512BWOptions leave AVX-512 without any GFNI, which is what the dispatch of the table
	// answers to with a kernel of the AVX-512BW family.
	avx512BWOptions = []Option{WithGFNI(false), WithAVXGFNI(false)}

	// gfni256Options leave GFNI with AVX as the widest instruction set, which is that of the CPUs
	// the 256-bit GFNI family is built for.
	gfni256Options = []Option{WithGFNI(false), WithAVX512(false)}

	// avx2Options leave AVX2 as the widest instruction set, which is what the dispatch of the table
	// answers to with a kernel of the AVX2 family.
	avx2Options = []Option{WithGFNI(false), WithAVX512(false), WithAVXGFNI(false)}
)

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
				// The gate of the family: defaultOptions.useAVX512 is the CPU has AVX-512 F, BW
				// and VL, which is what its kernels are built with, and the options of the path
				// turn both forms of GFNI off.
				name:    "avx512bw",
				opts:    avx512BWOptions,
				present: func() bool { return defaultOptions.useAVX512 },
				absent:  "CPU has no AVX-512F, BW and VL",
			},
			{
				name:    "avxgfni",
				opts:    gfni256Options,
				present: func() bool { return defaultOptions.useAvxGNFI },
				absent:  "CPU has no AVX GFNI",
			},
			{
				name:    "avx2",
				opts:    avx2Options,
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
