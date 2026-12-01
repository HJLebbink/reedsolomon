// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"
)

// The checks and benchmarks of the generated GF(2^8) matrix kernels that both architectures
// share. The test file of each architecture supplies testShapes, cbitShape, cbitKernelCalls and
// skipUnlessKernels.

// call is one implementation of a shape: the name the test and the benchmark give it, the bytes one
// iteration of it covers, and prep, which takes the coefficient rows of the shape and returns the
// function that runs the implementation on a set of input and output slices. prep does the work a
// kernel call needs but that is not the kernel, such as building its matrix, so that neither test
// nor benchmark times it. add says that the implementation XORs what it writes into the bytes the
// outputs already hold instead of overwriting them.
type call struct {
	name  string
	bytes int
	add   bool
	prep  func(coef [][]byte) func(in, out [][]byte, start, n int)
}

// callParts returns the call that runs the parts in order on the same outputs. bytes is that of the
// widest of its parts, which all leave the same bytes of the outputs untouched.
func callParts(name string, bytes int, parts ...call) call {
	return call{
		name:  name,
		bytes: bytes,
		prep: func(coef [][]byte) func(in, out [][]byte, start, n int) {
			run := make([]func(in, out [][]byte, start, n int), 0, len(parts))
			for _, p := range parts {
				run = append(run, p.prep(coef))
			}
			return func(in, out [][]byte, start, n int) {
				for _, r := range run {
					r(in, out, start, n)
				}
			}
		},
	}
}

// cbitCall returns the call of a kernel of the coefficient-bit family. Such a kernel holds the
// coefficients of the default matrix of the shape itself, so prep builds no matrix of the rows it
// is handed and passes an empty one, which the kernel does not read.
func cbitCall[M any](name string, bytes int, fn func(matrix []M, in, out [][]byte, start, n int)) call {
	return call{
		name:  name,
		bytes: bytes,
		prep: func([][]byte) func(in, out [][]byte, start, n int) {
			return func(in, out [][]byte, start, n int) {
				fn(nil, in, out, start, n)
			}
		},
	}
}

// shape is one shape of the matrix multiply and the implementations of it that the test runs and the
// benchmark times.
type shape struct {
	name    string
	inputs  int
	outputs int
	calls   []call
}

// The shard sizes and the offsets in the shard every implementation is checked at, and the shard
// sizes it is timed at. The short sizes reach the tail a kernel leaves to its caller.
var (
	kernelTestSizes  = []int{0, 64, 128, 4096, serverShardSize}
	kernelTestStarts = []int{0, 128}
	kernelBenchSizes = []int{4096, serverShardSize}
)

// TestGF256Kernel runs every kernel of the table on the same random coefficients and inputs, with
// the checks of checkShape.
func TestGF256Kernel(t *testing.T) {
	skipUnlessKernels(t)
	for _, sh := range testShapes() {
		t.Run(sh.name, func(t *testing.T) { checkShape(t, sh, nil) })
	}
}

// BenchmarkGF256Kernel times one kernel call of every shape of the table, with the timing of
// benchShape.
func BenchmarkGF256Kernel(b *testing.B) {
	skipUnlessKernels(b)
	for _, sh := range testShapes() {
		b.Run(sh.name, func(b *testing.B) { benchShape(b, sh, nil) })
	}
}

// checkShape runs every implementation of sh at every size and offset of the test on the same
// inputs, and compares each with gf256Reference. The bytes of the outputs outside the range an
// implementation writes must keep the pattern of gf256FillPattern. coef holds the coefficient rows;
// nil draws random ones.
func checkShape(t *testing.T, sh shape, coef [][]byte) {
	for _, size := range kernelTestSizes {
		for _, start := range kernelTestStarts {
			t.Run(fmt.Sprintf("%d-at-%d", size, start), func(t *testing.T) {
				r := rand.New(rand.NewPCG(uint64(size)*8+uint64(start), 0x5eed))
				rows := coef
				if rows == nil {
					rows = randomCoef(r, sh)
				}
				in := randomInputs(r, sh.inputs, start+size)

				// want holds the bytes every implementation of the shape must write. It is rebuilt
				// for an implementation whose iterations are wider, because those cover fewer bytes
				// of the same length.
				var want [][]byte
				written := -1
				for _, impl := range sh.calls {
					t.Run(impl.name, func(t *testing.T) {
						if w := size &^ (impl.bytes - 1); w != written {
							written = w
							want = gf256Reference(rows, in, start, written)
						}
						out := make([][]byte, sh.outputs)
						for i := range out {
							out[i] = make([]byte, start+size)
							gf256FillPattern(out[i], i)
						}
						impl.prep(rows)(in, out, start, size)
						for i := range out {
							if impl.add {
								checkXorWritten(t, i, out[i], want[i], start)
								continue
							}
							checkWritten(t, i, out[i], want[i], start)
						}
					})
				}
			})
		}
	}
}

// benchShape times one call of every implementation of sh on slices of a shard size, under the name
// <implementation>/<size>, with the bytes it reads and the bytes it writes counted. The length of
// the call drops the bytes the widest iteration of the shape cannot fill, so that every
// implementation is timed on the same bytes. coef holds the coefficient rows; nil draws random ones.
func benchShape(b *testing.B, sh shape, coef [][]byte) {
	block := 0
	for _, c := range sh.calls {
		block = max(block, c.bytes)
	}
	for _, impl := range sh.calls {
		b.Run(impl.name, func(b *testing.B) {
			for _, size := range kernelBenchSizes {
				b.Run(strconv.Itoa(size), func(b *testing.B) {
					n := size &^ (block - 1)
					r := rand.New(rand.NewPCG(uint64(size), 0x5eed))
					rows := coef
					if rows == nil {
						rows = randomCoef(r, sh)
					}
					in := randomInputs(r, sh.inputs, size)
					out := make([][]byte, sh.outputs)
					for i := range out {
						out[i] = make([]byte, size)
					}
					run := impl.prep(rows)

					b.SetBytes(int64(size * (sh.inputs + sh.outputs)))
					b.ResetTimer()
					for range b.N {
						run(in, out, 0, n)
					}
				})
			}
		})
	}
}

// randomCoef returns random coefficient rows of sh: row i holds the coefficient of output i by each
// input.
func randomCoef(r *rand.Rand, sh shape) [][]byte {
	coef := make([][]byte, sh.outputs)
	for i := range coef {
		coef[i] = make([]byte, sh.inputs)
		for j := range coef[i] {
			coef[i][j] = byte(r.IntN(256))
		}
	}
	return coef
}

// randomInputs returns the given count of input slices, each of size random bytes.
func randomInputs(r *rand.Rand, inputs, size int) [][]byte {
	in := make([][]byte, inputs)
	for j := range in {
		in[j] = make([]byte, size)
		for k := range in[j] {
			in[j][k] = byte(r.IntN(256))
		}
	}
	return in
}

// gf256Reference returns the outputs of the multiply of the coefficient rows coef by the inputs over
// n bytes from start, built from galMultiply and XOR. Output i is the sum over the inputs j of
// coef[i][j] times input j.
func gf256Reference(coef, in [][]byte, start, n int) [][]byte {
	out := make([][]byte, len(coef))
	for i := range out {
		out[i] = make([]byte, n)
		for k := range out[i] {
			var v byte
			for j := range in {
				v ^= galMultiply(coef[i][j], in[j][start+k])
			}
			out[i][k] = v
		}
	}
	return out
}

// gf256PatternByte is the byte gf256FillPattern writes at position k of a shard.
func gf256PatternByte(k, shard int) byte {
	return byte(k*7 + shard + 1)
}

// gf256FillPattern writes a pattern that depends on the shard and the byte position, so that a byte
// a kernel left alone stands out.
func gf256FillPattern(b []byte, shard int) {
	for k := range b {
		b[k] = gf256PatternByte(k, shard)
	}
}

// cloneShards returns a copy of every shard of shards. A nil shard stays nil.
func cloneShards(shards [][]byte) [][]byte {
	out := make([][]byte, len(shards))
	for i := range shards {
		out[i] = bytes.Clone(shards[i])
	}
	return out
}

// gf256RandomShards returns shards of size with random data shards and the pattern of
// gf256FillPattern in the parity shards.
func gf256RandomShards(t *testing.T, data, parity, size int, seed uint64) [][]byte {
	t.Helper()
	rnd := rand.New(rand.NewPCG(seed, 0x5eed))
	shards := make([][]byte, data+parity)
	for i := range shards {
		shards[i] = make([]byte, size)
		if i < data {
			for k := range shards[i] {
				shards[i][k] = byte(rnd.IntN(256))
			}
			continue
		}
		gf256FillPattern(shards[i], i)
	}
	return shards
}

// checkWritten checks output i of a call that started at start: out must hold want from start on,
// and every other byte of out must still hold the pattern gf256FillPattern wrote for shard i.
func checkWritten(t *testing.T, i int, out, want []byte, start int) {
	t.Helper()
	if got := out[start : start+len(want)]; !bytes.Equal(got, want) {
		t.Errorf("output %d: got %x, want %x", i, firstDiff(got, want), want[:min(64, len(want))])
	}
	for k, b := range out {
		if k >= start && k < start+len(want) {
			continue
		}
		if pattern := gf256PatternByte(k, i); b != pattern {
			t.Fatalf("output %d: byte %d outside the written range changed: got %02x, want %02x",
				i, k, b, pattern)
		}
	}
}

// checkXorWritten checks output i of a call that XORed its result into the bytes the output held,
// which gf256FillPattern wrote before the call: inside the written range out must hold that pattern
// with want XORed into it, and every other byte must still hold the pattern.
func checkXorWritten(t *testing.T, i int, out, want []byte, start int) {
	t.Helper()
	for k, b := range out {
		pattern := gf256PatternByte(k, i)
		if k >= start && k < start+len(want) {
			pattern ^= want[k-start]
		}
		if b != pattern {
			t.Fatalf("output %d: byte %d of the call that XORs into its outputs: got %02x, want %02x",
				i, k, b, pattern)
		}
	}
}

// firstDiffIndex returns the index of the first byte where got and want differ within their common
// length, or -1.
func firstDiffIndex(got, want []byte) int {
	for i := range min(len(got), len(want)) {
		if got[i] != want[i] {
			return i
		}
	}
	return -1
}

// firstDiff returns the bytes of got around the first byte that differs from want.
func firstDiff(got, want []byte) []byte {
	i := firstDiffIndex(got, want)
	if i < 0 {
		return got
	}
	return got[max(i-8, 0):min(i+8, min(len(got), len(want)))]
}

// The shape of the coefficient-bit family: the parity rows of the matrix New(12, 4) builds, which
// the kernels of that family hold inside themselves.
const (
	cbitIn  = 12
	cbitOut = 4
)

// cbitCoefOf returns a copy of the coefficient table of the generated file for the shape of inputs
// data shards, as the rows a call is prepped with.
func cbitCoefOf(inputs int) [][]byte {
	rows := gf256CbitTable(inputs, cbitOut)
	if rows == nil {
		panic(fmt.Sprintf("no coefficient table of %d inputs", inputs))
	}
	coef := make([][]byte, len(rows))
	for i := range rows {
		coef[i] = slices.Clone(rows[i])
	}
	return coef
}

// cbitCoef returns the coefficient table of the coefficient-bit shape of the tests.
func cbitCoef() [][]byte { return cbitCoefOf(cbitIn) }

// TestGF256CbitMatrix checks the coefficient table the generated Go file carries against the parity
// rows of the encoder of the shape, which is what the kernels of the family were built for.
func TestGF256CbitMatrix(t *testing.T) {
	e, err := New(cbitIn, cbitOut)
	if err != nil {
		t.Fatal(err)
	}
	r, ok := e.(*reedSolomon)
	if !ok {
		t.Fatalf("New gives a %T, want a *reedSolomon", e)
	}
	for i := range cbitMatrix12x4 {
		if len(r.parity[i]) < cbitIn {
			t.Fatalf("parity row %d holds %d coefficients, want %d", i, len(r.parity[i]), cbitIn)
		}
		for j := range cbitMatrix12x4[i] {
			if got, want := r.parity[i][j], cbitMatrix12x4[i][j]; got != want {
				t.Errorf("parity row %d, input %d: got %#x, want %#x", i, j, got, want)
			}
		}
	}
}

// TestGF256CbitKernel runs every implementation of the 12x4 encode multiply of the default matrix
// with the checks of checkShape, over the rows of cbitMatrix12x4.
func TestGF256CbitKernel(t *testing.T) {
	skipUnlessKernels(t)
	checkShape(t, cbitShape, cbitCoef())
}

// TestGF256CbitEncode encodes random shards of serverShardSize bytes with New(12, 4) and compares
// the parity the encoder writes with what a kernel of the coefficient-bit family writes from the
// same data shards, over the bytes the widest kernel of the family covers.
func TestGF256CbitEncode(t *testing.T) {
	skipUnlessKernels(t)
	checkCbitEncode(t, cbitKernelCalls)
}

// checkCbitEncode encodes random shards of serverShardSize bytes with New(12, 4) and compares the
// parity the encoder writes with what every call of calls writes from the same data shards. The
// calls cover the bytes of the widest of them, and the widest is one of the coefficient-bit kernels
// of the family under test.
func checkCbitEncode(t *testing.T, calls []call) {
	t.Helper()
	e, err := New(cbitIn, cbitOut)
	if err != nil {
		t.Fatal(err)
	}
	const size = serverShardSize
	shards := gf256RandomShards(t, cbitIn, cbitOut, size, size)
	if err := e.Encode(shards); err != nil {
		t.Fatal(err)
	}
	block := 0
	for _, c := range calls {
		block = max(block, c.bytes)
	}
	n := size &^ (block - 1)
	for _, impl := range calls {
		t.Run(impl.name, func(t *testing.T) {
			out := make([][]byte, cbitOut)
			for i := range out {
				out[i] = make([]byte, size)
				gf256FillPattern(out[i], i)
			}
			impl.prep(cbitCoef())(shards[:cbitIn], out, 0, n)
			for i := range out {
				checkWritten(t, i, out[i], shards[cbitIn+i][:n], 0)
			}
		})
	}
}

// BenchmarkGF256Cbit times the implementations of the 12x4 encode multiply of the default matrix,
// with the timing of benchShape.
func BenchmarkGF256Cbit(b *testing.B) {
	skipUnlessKernels(b)
	b.Run(cbitShape.name, func(b *testing.B) { benchShape(b, cbitShape, cbitCoef()) })
}
