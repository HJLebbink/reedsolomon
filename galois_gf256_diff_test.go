// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"
)

// The differential tests of the GF(2^8) matrix kernels. Every call compares what the package wrote
// with a product this file builds from the bytes of the field, so that no kernel, no table and no
// generated coefficient of the package stands on both sides of the comparison. Every shard of a
// call sits in a buffer of its own at an address residue this file chooses, with a guard region on
// each side of it that the test checks after the call, so that a kernel writing past the bytes it
// owns is a failure and not a silent pass.

// gf256DiffMul returns a times b in GF(2^8), written shift and add with the reduction by
// x^8 + x^4 + x^3 + x^2 + 1. It is what the products of this file are built from.
func gf256DiffMul(a, b byte) byte {
	var p byte
	for b != 0 {
		if b&1 != 0 {
			p ^= a
		}
		carry := a & 0x80
		a <<= 1
		if carry != 0 {
			a ^= 0x1d
		}
		b >>= 1
	}
	return p
}

// gf256DiffMulTable[i][j] is i times j in the field, built from gf256DiffMul.
var gf256DiffMulTable = func() (t [256][256]byte) {
	for a := range t {
		for b := range t[a] {
			t[a][b] = gf256DiffMul(byte(a), byte(b))
		}
	}
	return t
}()

// gf256DiffProduct returns the product of the coefficient rows by the inputs over n bytes from
// start: output i is the sum over the inputs j of rows[i][j] times input j.
func gf256DiffProduct(rows, in [][]byte, start, n int) [][]byte {
	out := make([][]byte, len(rows))
	for i := range out {
		out[i] = make([]byte, n)
		for j := range in {
			c := rows[i][j]
			if c == 0 {
				continue
			}
			tbl := &gf256DiffMulTable[c]
			src := in[j][start : start+n]
			dst := out[i]
			for k := range dst {
				dst[k] ^= tbl[src[k]]
			}
		}
	}
	return out
}

// TestGF256DiffReference checks the product of this file against the multiply of the package over
// every pair of bytes, which is what tells a difference of the two apart from a bug of the test.
func TestGF256DiffReference(t *testing.T) {
	for a := range gf256DiffMulTable {
		for b := range gf256DiffMulTable[a] {
			if got, want := gf256DiffMulTable[a][b], galMultiply(byte(a), byte(b)); got != want {
				t.Fatalf("%#02x times %#02x: the product of the test holds %#02x, the package %#02x", a, b, got, want)
			}
		}
	}
}

// gf256DiffGuard is the bytes of the guard region on each side of a shard of these tests, which no
// call may write.
const gf256DiffGuard = 64

// gf256DiffPatternByte is the byte a buffer of these tests holds at k before a call. It depends on
// the position alone, so a byte a call wrote outside its shard stands out.
func gf256DiffPatternByte(k int) byte {
	v := uint32(k) * 0x9e3779b9
	v ^= v >> 15
	return byte(v >> 11)
}

// gf256DiffSpan returns a buffer and the shard of size bytes inside it. The base of the buffer is
// aligned to 64 bytes, which the allocator does not promise, so that the shard starts at the address
// residue offset modulo 64. Every byte outside the shard holds gf256DiffPatternByte.
func gf256DiffSpan(size, offset int) (buf, shard []byte) {
	raw := make([]byte, 2*gf256DiffGuard+offset+size+64)
	shift := -int(uintptr(unsafe.Pointer(unsafe.SliceData(raw)))) & 63
	buf = raw[shift : shift+2*gf256DiffGuard+offset+size]
	for k := range buf {
		buf[k] = gf256DiffPatternByte(k)
	}
	return buf, buf[gf256DiffGuard+offset : gf256DiffGuard+offset+size]
}

// gf256DiffBlank returns the lost shard of a buffer: no bytes at the address a shard of size sits at,
// with the capacity that lets Reconstruct refill it there.
func gf256DiffBlank(buf []byte, size, offset int) []byte {
	lo := gf256DiffGuard + offset
	return buf[lo : lo : lo+size]
}

// gf256DiffRandomBytes returns n bytes of the sequence of r, eight bytes at a time.
func gf256DiffRandomBytes(r *rand.Rand, n int) []byte {
	b := make([]byte, n)
	k := 0
	for ; k+8 <= n; k += 8 {
		v := r.Uint64()
		for shift := range 8 {
			b[k+shift] = byte(v >> (8 * shift))
		}
	}
	for ; k < n; k++ {
		b[k] = byte(r.Uint64())
	}
	return b
}

// gf256DiffContents returns the given count of data shards of size bytes of deterministic bytes.
func gf256DiffContents(size, data int, seed uint64) [][]byte {
	r := rand.New(rand.NewPCG(seed, uint64(size)*0x9e3779b1+uint64(data)))
	out := make([][]byte, data)
	for i := range out {
		out[i] = gf256DiffRandomBytes(r, size)
	}
	return out
}

// gf256DiffFirstDiff returns the index of the first byte where got and want differ, or -1.
func gf256DiffFirstDiff(got, want []byte) int {
	limit := min(len(got), len(want))
	for k := range limit {
		if got[k] != want[k] {
			return k
		}
	}
	return -1
}

// gf256DiffCheckBytes fails t when got is not want, naming the shard and the byte the two part at.
func gf256DiffCheckBytes(t *testing.T, where, what string, i int, got, want []byte) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %s %d holds %d bytes, want %d", where, what, i, len(got), len(want))
	}
	if k := gf256DiffFirstDiff(got, want); k >= 0 {
		t.Fatalf("%s: %s %d differs from the product of the test at byte %d of %d: got %#02x, want %#02x",
			where, what, i, k, len(want), got[k], want[k])
	}
}

// gf256DiffCheckShard fails t when a call wrote in the guard region of the buffer of shard i, or when
// the shard does not start at the address residue the case asked for.
func gf256DiffCheckShard(t *testing.T, where string, i int, buf, shard []byte, size, offset int) {
	t.Helper()
	lo, hi := gf256DiffGuard+offset, gf256DiffGuard+offset+size
	for _, r := range [2][2]int{{0, lo}, {hi, len(buf)}} {
		for k := r[0]; k < r[1]; k++ {
			if want := gf256DiffPatternByte(k); buf[k] != want {
				t.Fatalf("%s: shard %d: the call wrote byte %d of the guard region of %d bytes around the shard: got %#02x, want %#02x",
					where, i, k, gf256DiffGuard, buf[k], want)
			}
		}
	}
	if size > 0 {
		if got := int(uintptr(unsafe.Pointer(unsafe.SliceData(shard))) & 63); got != offset {
			t.Fatalf("%s: shard %d starts at address residue %d, want %d", where, i, got, offset)
		}
	}
}

// gf256DiffShape is one encoder shape.
type gf256DiffShape struct{ data, parity int }

// gf256DiffShapes are the shapes of the encoders from 1x1 to 16x8.
var gf256DiffShapes = func() (out []gf256DiffShape) {
	for data := 1; data <= 16; data++ {
		for parity := 1; parity <= 8; parity++ {
			out = append(out, gf256DiffShape{data: data, parity: parity})
		}
	}
	return out
}()

// gf256DiffSizes are the shard sizes of the sweeps: the bytes below, at and around one loop iteration
// of the kernels of the tables, the same around two of those iterations and around a page, and the
// size a storage server runs.
var gf256DiffSizes = []int{0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 87382}

// gf256DiffAllOffsets are the address residues modulo 64 a shard is placed at.
var gf256DiffAllOffsets = func() (out []int) {
	for o := range 64 {
		out = append(out, o)
	}
	return out
}()

// gf256DiffShapeSizes are the shard sizes every encoder shape is encoded at. The sweep of the rows of
// a dispatch table takes all of gf256DiffSizes instead.
func gf256DiffShapeSizes() []int {
	if testing.Short() {
		return []int{0, 1, 16, 17, 64, 65, 128, 129, 4097}
	}
	return gf256DiffSizes
}

// gf256DiffOffsetsFor are the address residues a shard of size is placed at. The short run places
// every shard of the sizes that bracket one iteration of the narrowest kernel of the table at every
// residue, and the rest at the residues that a kernel can tell apart, which the long run takes for
// every size.
func gf256DiffOffsetsFor(size int) []int {
	if !testing.Short() {
		return gf256DiffAllOffsets
	}
	if size == 64 || size == 129 {
		return gf256DiffAllOffsets
	}
	return []int{0, 1, 32, 63}
}

// gf256DiffWorker is one goroutine setting of a call.
type gf256DiffWorker struct {
	name string
	opts func(shardSize int) []Option
}

// gf256DiffWorkers are the goroutine settings of the sweeps: one goroutine, the count a storage
// server asks for, and a count that cuts a shard into many ranges, which is where a kernel call that
// starts in the middle of a shard comes from.
var gf256DiffWorkers = []gf256DiffWorker{
	{name: "g1", opts: func(int) []Option { return []Option{WithMaxGoroutines(1)} }},
	{name: "auto", opts: func(n int) []Option { return []Option{WithAutoGoroutines(n)} }},
	{name: "split", opts: func(int) []Option { return []Option{WithMaxGoroutines(8), WithMinSplitSize(64)} }},
}

// gf256DiffFamily is one kernel family of a machine: the options that leave the encoders of the family
// as the widest they run, the dispatch tables its calls reach, and the names of the tables of the
// other families.
type gf256DiffFamily struct {
	name    string
	opts    []Option
	present func() bool
	tables  func() []gf256KernelEntry
	// foreign names the kernels of the machine that no call of this family may reach.
	foreign []string
}

// gf256DiffCount wraps every kernel of every dispatch table of the machine with a counter and returns
// the counters by kernel name. A test wraps once, before the calls a counter speaks for, because the
// counters of one sweep add up.
func gf256DiffCount(t *testing.T) map[string]*atomic.Int32 {
	t.Helper()
	counts := make(map[string]*atomic.Int32)
	for _, table := range gf256DiffAllTables() {
		for i := range table {
			var calls atomic.Int32
			inner := table[i].kernel
			table[i].kernel = func(matrix []gf256Matrix, in, out [][]byte, start, n int) {
				calls.Add(1)
				inner(matrix, in, out, start, n)
			}
			counts[table[i].name] = &calls
			t.Cleanup(func() { table[i].kernel = inner })
		}
	}
	return counts
}

// gf256DiffCbitNames returns the names of the kernels of the tables of fam that hold the coefficients
// of one matrix inside themselves. Such a kernel computes that matrix and nothing else.
func gf256DiffCbitNames(fam gf256DiffFamily) []string {
	var names []string
	for _, k := range fam.tables() {
		if k.cbit {
			names = append(names, k.name)
		}
	}
	return slices.Sorted(slices.Values(names))
}

// gf256DiffHasDefaultTable reports whether the package holds the default parity rows that the
// coefficient-bit kernels of the shape of data by parity shards were built for. New records an
// encoder as fixed only for such a shape, whichever family of kernels the encoder runs.
func gf256DiffHasDefaultTable(data, parity int) bool {
	return gf256CbitTable(data, parity) != nil
}

// gf256DiffNamesOf returns the names of every kernel of a dispatch table.
func gf256DiffNamesOf(table []gf256KernelEntry) []string {
	var names []string
	for _, k := range table {
		names = append(names, k.name)
	}
	return names
}

// gf256DiffCalls returns the names of the counters that a call added since the counters read before,
// which is how the test of one call ignores what the calls before it counted.
func gf256DiffCalls(counts map[string]*atomic.Int32, before map[string]int32, names []string) []string {
	var ran []string
	for _, name := range names {
		if c := counts[name]; c != nil && c.Load()-before[name] != 0 {
			ran = append(ran, name)
		}
	}
	return ran
}

// gf256DiffReconWorkers are the goroutine settings of the rebuild sweep. The short run takes the count
// a storage server asks for, the setting a rebuild reaches on its own.
func gf256DiffReconWorkers() []gf256DiffWorker {
	if testing.Short() {
		return gf256DiffWorkers[1:2]
	}
	return gf256DiffWorkers
}

// gf256DiffRowsAreDefault reports whether rows are the parity rows of an encoder of the shape that
// runs no matrix option, which are the rows the kernels of the coefficient-bit family hold.
func gf256DiffRowsAreDefault(rows [][]byte, data, parity int, fam gf256DiffFamily) bool {
	def, err := New(data, parity, fam.opts...)
	if err != nil {
		return false
	}
	want := def.(*reedSolomon).parity
	if len(rows) != len(want) {
		return false
	}
	for i := range rows {
		if !bytes.Equal(rows[i], want[i]) {
			return false
		}
	}
	return true
}

// gf256DiffEncodeCase is one encode of these tests: a shape of encoder, a shard size, the address
// residues and the goroutine settings of the call, the bytes of its data shards and the parity the
// product of the file holds for them.
type gf256DiffEncodeCase struct {
	data, parity int
	size         int
	offsets      []int
	workers      []gf256DiffWorker
	fam          gf256DiffFamily
	// opts are the options of the call beyond those of the family and the goroutine setting.
	opts []Option
	// contents are the bytes of the data shards, one slice per data shard.
	contents [][]byte
	// want is the parity of gf256DiffProduct over contents, one slice per parity shard.
	want [][]byte
	// mustNotRun names the kernels that no call of the case may reach.
	mustNotRun []string
	// fixed, when set, is what New has to have recorded about the parity rows of the encoder.
	fixed *bool
	// outFill returns the bytes the parity shards start filled with. Nil draws random bytes.
	outFill func(r *rand.Rand, n int) []byte
}

// run encodes the case at every address residue and goroutine setting of it. The parity must be the
// product of the file byte for byte, the data shards and the guard regions must be as they were, and
// none of the kernels the case rules out may run.
func (c gf256DiffEncodeCase) run(t *testing.T) {
	counts := gf256DiffCount(t)
	for _, offset := range c.offsets {
		for _, w := range c.workers {
			where := fmt.Sprintf("%dx%d of %d bytes at address residue %d, %s family, %s",
				c.data, c.parity, c.size, offset, c.fam.name, w.name)
			opts := append(w.opts(c.size), c.fam.opts...)
			opts = append(opts, c.opts...)
			e, err := New(c.data, c.parity, opts...)
			if err != nil {
				t.Fatalf("%s: New: %v", where, err)
			}
			if c.fixed != nil && e.(*reedSolomon).gf256Fixed != *c.fixed {
				t.Fatalf("%s: New recorded the parity rows as fixed = %v, want %v",
					where, e.(*reedSolomon).gf256Fixed, *c.fixed)
			}
			r := rand.New(rand.NewPCG(uint64(offset)*0x9e3779b1+uint64(c.size), uint64(c.data)*0x85ebca6b+uint64(c.parity)))
			bufs := make([][]byte, c.data+c.parity)
			shards := make([][]byte, c.data+c.parity)
			for i := range shards {
				var content []byte
				switch {
				case i < c.data:
					content = c.contents[i]
				case c.outFill != nil:
					content = c.outFill(r, c.size)
				default:
					content = gf256DiffRandomBytes(r, c.size)
				}
				bufs[i], shards[i] = gf256DiffSpan(c.size, offset)
				copy(shards[i], content)
			}
			err = e.Encode(shards)
			if c.size == 0 {
				if err != ErrShardNoData {
					t.Errorf("%s: Encode of shards of no bytes returned %v, want ErrShardNoData", where, err)
				}
			} else if err != nil {
				t.Fatalf("%s: Encode: %v", where, err)
			}
			for _, name := range c.mustNotRun {
				if calls := counts[name]; calls != nil && calls.Load() != 0 {
					t.Errorf("%s: the kernel %s ran %d times, want 0", where, name, calls.Load())
				}
			}
			for i := range bufs {
				gf256DiffCheckShard(t, where, i, bufs[i], shards[i], c.size, offset)
			}
			for j := range c.contents {
				gf256DiffCheckBytes(t, where, "data shard", j, shards[j], c.contents[j])
			}
			for i := range c.want {
				gf256DiffCheckBytes(t, where, "parity shard", i, shards[c.data+i], c.want[i])
			}
		}
	}
}

// gf256DiffSkipFamily skips a test of a kernel family the CPU cannot run.
func gf256DiffSkipFamily(t *testing.T, fam gf256DiffFamily) {
	t.Helper()
	if fam.present != nil && !fam.present() {
		t.Skipf("the CPU runs no kernels of the %s family", fam.name)
	}
}

// TestGF256DiffEncodeShapes encodes every shape of an encoder from 1x1 to 16x8 that the package
// accepts, at the sizes of the sweep and an address residue of its own, with one goroutine, the count
// a storage server asks for and a count that cuts the shard into ranges, and compares the parity with
// the product of the file over the parity rows of the encoder. Every row of a dispatch table of the
// machine is a shape of this sweep, because the tables hold no shape that 1x1 to 16x8 leaves out.
func TestGF256DiffEncodeShapes(t *testing.T) {
	for _, fam := range gf256DiffFamilies() {
		t.Run(fam.name, func(t *testing.T) {
			gf256DiffSkipFamily(t, fam)
			for _, sh := range gf256DiffShapes {
				rows := gf256DiffRows(t, sh.data, sh.parity, fam)
				for _, size := range gf256DiffShapeSizes() {
					t.Run(fmt.Sprintf("%dx%d/%d", sh.data, sh.parity, size), func(t *testing.T) {
						contents := gf256DiffContents(size, sh.data, uint64(size)*0xd6e8feb86659fd93+uint64(sh.data)*31+uint64(sh.parity))
						c := gf256DiffEncodeCase{
							data:       sh.data,
							parity:     sh.parity,
							size:       size,
							offsets:    []int{(sh.data*29 + sh.parity*7 + size/64 + size) & 63},
							workers:    gf256DiffWorkers,
							fam:        fam,
							mustNotRun: fam.foreign,
						}
						c.want = gf256DiffProduct(rows, contents, 0, size)
						c.contents = contents
						c.run(t)
					})
				}
			}
		})
	}
}

// TestGF256DiffCbitRows compares the parity rows that the kernels of the coefficient-bit family hold
// inside themselves with the parity rows of the encoder of their shape, for every shape of the sweep.
func TestGF256DiffCbitRows(t *testing.T) {
	for _, sh := range gf256DiffShapes {
		table := gf256CbitTable(sh.data, sh.parity)
		if table == nil {
			continue
		}
		t.Run(fmt.Sprintf("%dx%d", sh.data, sh.parity), func(t *testing.T) {
			rows := gf256DiffRows(t, sh.data, sh.parity, gf256DiffFamily{})
			if len(rows) != len(table) {
				t.Fatalf("the encoder holds %d parity rows, the table %d", len(rows), len(table))
			}
			for i := range rows {
				gf256DiffCheckBytes(t, fmt.Sprintf("%dx%d", sh.data, sh.parity), "parity row", i, rows[i], table[i])
			}
		})
	}
}

// gf256DiffRows returns the parity rows of an encoder of the shape, the family and the options.
func gf256DiffRows(t *testing.T, data, parity int, fam gf256DiffFamily, opts ...Option) [][]byte {
	t.Helper()
	all := append(append([]Option{}, fam.opts...), opts...)
	e, err := New(data, parity, all...)
	if err != nil {
		t.Fatalf("New(%d, %d): %v", data, parity, err)
	}
	return e.(*reedSolomon).parity
}

// TestGF256DiffEncodeOffsets places the shard of every shape of a dispatch table of the machine at
// every address residue modulo 64 of every size of the sweep, and compares the parity with the product
// of the file. A kernel reads a whole loop iteration at a time from where the call starts, so the
// residue of the address and the bytes after the last whole iteration are what a table row gets wrong.
func TestGF256DiffEncodeOffsets(t *testing.T) {
	for _, fam := range gf256DiffFamilies() {
		t.Run(fam.name, func(t *testing.T) {
			gf256DiffSkipFamily(t, fam)
			for _, sh := range gf256DiffTableShapes(fam) {
				rows := gf256DiffRows(t, sh.data, sh.parity, fam)
				for _, size := range gf256DiffSizes {
					t.Run(fmt.Sprintf("%dx%d/%d", sh.data, sh.parity, size), func(t *testing.T) {
						contents := gf256DiffContents(size, sh.data, uint64(size)*0xff51afd7ed558ccd+uint64(sh.data)*7+uint64(sh.parity))
						c := gf256DiffEncodeCase{
							data:       sh.data,
							parity:     sh.parity,
							size:       size,
							offsets:    gf256DiffOffsetsFor(size),
							workers:    gf256DiffWorkers,
							fam:        fam,
							mustNotRun: fam.foreign,
						}
						c.want = gf256DiffProduct(rows, contents, 0, size)
						c.contents = contents
						c.run(t)
					})
				}
			}
		})
	}
}

// gf256DiffTableShapes returns the shapes of the dispatch tables of fam, without repeats and in the
// order of the tables.
func gf256DiffTableShapes(fam gf256DiffFamily) []gf256DiffShape {
	var out []gf256DiffShape
	for _, k := range fam.tables() {
		sh := gf256DiffShape{data: k.inputs, parity: k.outputs}
		if !slices.Contains(out, sh) {
			out = append(out, sh)
		}
	}
	return out
}

// TestGF256DiffEncodePrefilledOutputs encodes with the parity shards filled before the call with the
// bytes of the case, which Encode must every one of overwrite. A parity that keeps a byte of the
// fill, or of the guard pattern, is a range the call did not write.
func TestGF256DiffEncodePrefilledOutputs(t *testing.T) {
	for _, fam := range gf256DiffFamilies() {
		t.Run(fam.name, func(t *testing.T) {
			gf256DiffSkipFamily(t, fam)
			fills := []struct {
				name string
				fn   func(r *rand.Rand, n int) []byte
			}{
				{name: "random", fn: func(r *rand.Rand, n int) []byte { return gf256DiffRandomBytes(r, n) }},
				// The guard pattern is the fill a shard of these tests holds before a call, so a
				// byte the call left alone is the byte of the pattern.
				{name: "pattern", fn: func(*rand.Rand, int) []byte { return nil }},
			}
			for _, sh := range []gf256DiffShape{{data: 12, parity: 4}, {data: 10, parity: 4}, {data: 5, parity: 3}, {data: 4, parity: 4}, {data: 1, parity: 1}} {
				rows := gf256DiffRows(t, sh.data, sh.parity, fam)
				for _, size := range []int{1, 17, 64, 65, 129, 4097, 87382} {
					for _, fill := range fills {
						t.Run(fmt.Sprintf("%dx%d/%d/%s", sh.data, sh.parity, size, fill.name), func(t *testing.T) {
							contents := gf256DiffContents(size, sh.data, uint64(size)*0xc4ceb9fe1a85ec53+uint64(sh.data))
							c := gf256DiffEncodeCase{
								data:       sh.data,
								parity:     sh.parity,
								size:       size,
								offsets:    []int{0, 7, 63},
								workers:    gf256DiffWorkers,
								fam:        fam,
								outFill:    fill.fn,
								mustNotRun: fam.foreign,
							}
							c.want = gf256DiffProduct(rows, contents, 0, size)
							c.contents = contents
							c.run(t)
						})
					}
				}
			}
		})
	}
}

// TestGF256DiffEncodeSharedInputs encodes with the data shards all being the same slice of one buffer,
// and with the data shards overlapping in one buffer at the byte. A parity that is right for distinct
// buffers and wrong here reads an input where the call does not say it reads one.
func TestGF256DiffEncodeSharedInputs(t *testing.T) {
	for _, fam := range gf256DiffFamilies() {
		t.Run(fam.name, func(t *testing.T) {
			gf256DiffSkipFamily(t, fam)
			for _, sh := range []gf256DiffShape{{data: 12, parity: 4}, {data: 10, parity: 4}, {data: 5, parity: 4}, {data: 4, parity: 4}, {data: 12, parity: 1}, {data: 3, parity: 2}} {
				rows := gf256DiffRows(t, sh.data, sh.parity, fam)
				for _, size := range []int{1, 65, 4097, 87382} {
					if testing.Short() && size == 87382 {
						continue
					}
					for _, overlap := range []bool{false, true} {
						name := "equal"
						if overlap {
							name = "overlap"
						}
						t.Run(fmt.Sprintf("%dx%d/%d/%s", sh.data, sh.parity, size, name), func(t *testing.T) {
							for _, offset := range []int{0, 1, 32, 63} {
								for _, w := range gf256DiffWorkers {
									where := fmt.Sprintf("%dx%d of %d bytes at address residue %d, %s family, %s, %s inputs",
										sh.data, sh.parity, size, offset, fam.name, w.name, name)
									// One buffer holds the data of every data shard: at the same byte
									// for the equal shards, one byte further on for every shard
									// of the overlapping ones.
									step := 0
									if overlap {
										step = 1
									}
									inBuf, inBase := gf256DiffSpan(size+(sh.data-1)*step, offset)
									copy(inBase, gf256DiffContents(size+(sh.data-1)*step, 1, uint64(size)*0x9e3779b97f4a7c15+uint64(sh.data))[0])
									in := make([][]byte, sh.data)
									for j := range in {
										in[j] = inBase[j*step : j*step+size]
									}
									want := gf256DiffProduct(rows, in, 0, size)
									outBufs := make([][]byte, sh.parity)
									out := make([][]byte, sh.parity)
									for i := range out {
										outBufs[i], out[i] = gf256DiffSpan(size, offset)
										copy(out[i], gf256DiffRandomBytes(rand.New(rand.NewPCG(uint64(i), uint64(size))), size))
									}
									shards := append(append([][]byte{}, in...), out...)
									opts := append(w.opts(size), fam.opts...)
									e, err := New(sh.data, sh.parity, opts...)
									if err != nil {
										t.Fatalf("%s: New: %v", where, err)
									}
									if err := e.Encode(shards); err != nil {
										t.Fatalf("%s: Encode: %v", where, err)
									}
									for i := range outBufs {
										gf256DiffCheckShard(t, where, i, outBufs[i], out[i], size, offset)
									}
									for j := range in {
										gf256DiffCheckBytes(t, where, "data shard", j, in[j], inBase[j*step:j*step+size])
									}
									gf256DiffCheckShard(t, where, sh.data, inBuf, inBase, size+(sh.data-1)*step, offset)
									for i := range want {
										gf256DiffCheckBytes(t, where, "parity shard", i, out[i], want[i])
									}
								}
							}
						})
					}
				}
			}
		})
	}
}

// TestGF256DiffEncodeMatrices encodes the shapes of the coefficient-bit family with the coding matrices
// of the package, whose rows are not the rows those kernels hold, and compares the parity with the
// product of the file over the rows of the encoder. A coefficient-bit row of the shape may not serve
// such a call.
func TestGF256DiffEncodeMatrices(t *testing.T) {
	for _, fam := range gf256DiffFamilies() {
		t.Run(fam.name, func(t *testing.T) {
			gf256DiffSkipFamily(t, fam)
			for _, tt := range gf256DiffMatrixCases() {
				for _, shape := range tt.shapes {
					rows := gf256DiffRows(t, shape.data, shape.parity, fam, tt.opts...)
					if len(rows) != shape.parity || len(rows[0]) < shape.data {
						t.Fatalf("the encoder of %dx%d with %s holds %d parity rows of %d coefficients",
							shape.data, shape.parity, tt.name, len(rows), len(rows[0]))
					}
					isDefault := gf256DiffRowsAreDefault(rows, shape.data, shape.parity, fam)
					fixed := isDefault && gf256DiffHasDefaultTable(shape.data, shape.parity)
					var mustNot []string
					if !isDefault {
						mustNot = append(mustNot, gf256DiffCbitNames(fam)...)
					}
					mustNot = append(mustNot, fam.foreign...)
					for _, size := range gf256DiffMatrixSizes() {
						t.Run(fmt.Sprintf("%dx%d/%s/%d", shape.data, shape.parity, tt.name, size), func(t *testing.T) {
							contents := gf256DiffContents(size, shape.data, uint64(size)*0x27220a952d66c8c5+uint64(shape.data)*0x9e3779b1+uint64(shape.parity))
							c := gf256DiffEncodeCase{
								data:       shape.data,
								parity:     shape.parity,
								size:       size,
								offsets:    gf256DiffMatrixOffsets(),
								workers:    gf256DiffWorkers,
								fam:        fam,
								opts:       tt.opts,
								contents:   contents,
								want:       gf256DiffProduct(rows, contents, 0, size),
								mustNotRun: mustNot,
								fixed:      &fixed,
							}
							c.run(t)
						})
					}
				}
			}
		})
	}
}

// gf256DiffMatrixSizes are the shard sizes the coding matrices are encoded at. The address sweep of
// gf256DiffSizes belongs to the rows of the tables, which the matrix sweep covers with the residues of
// gf256DiffMatrixOffsets.
func gf256DiffMatrixSizes() []int {
	if testing.Short() {
		return gf256DiffShapeSizes()
	}
	return gf256DiffSizes
}

// gf256DiffMatrixOffsets are the address residues of the matrix sweep.
func gf256DiffMatrixOffsets() []int {
	if testing.Short() {
		return []int{0, 63}
	}
	return []int{0, 1, 32, 63}
}

// gf256DiffMatrixCase is one coding matrix of the package and the shapes it is encoded with.
type gf256DiffMatrixCase struct {
	name   string
	opts   []Option
	shapes []gf256DiffShape
}

// gf256DiffMatrixCases returns every coding matrix of the package. The four parity shards of the
// coefficient-bit family are the shape that matters for them; WithFastOneParityMatrix changes the
// matrix only for one parity shard, so it is encoded with one as well.
func gf256DiffMatrixCases() []gf256DiffMatrixCase {
	four := []gf256DiffShape{{data: 12, parity: 4}, {data: 10, parity: 4}}
	one := []gf256DiffShape{{data: 12, parity: 1}, {data: 10, parity: 1}}
	cases := []gf256DiffMatrixCase{
		{name: "default", shapes: four},
		{name: "cauchy", opts: []Option{WithCauchyMatrix()}, shapes: four},
		{name: "jerasure", opts: []Option{WithJerasureMatrix()}, shapes: four},
		{name: "par1", opts: []Option{WithPAR1Matrix()}, shapes: four},
		{name: "fastoneparity", opts: []Option{WithFastOneParityMatrix()}, shapes: append(append([]gf256DiffShape{}, four...), one...)},
		{name: "custom", opts: []Option{WithCustomMatrix(gf256DiffCustomRows(16, 8))}, shapes: four},
	}
	// The custom rows of a case have to span the shape of the case, which the widest shape covers.
	return cases
}

// gf256DiffCustomRows returns coding rows of the given count and width that differ from every matrix
// of the package.
func gf256DiffCustomRows(data, parity int) [][]byte {
	rows := make([][]byte, parity)
	for i := range rows {
		rows[i] = make([]byte, data)
		for j := range rows[i] {
			rows[i][j] = gf256DiffMul(byte(i*7+3), byte(j*5+1))
		}
	}
	return rows
}

// gf256DiffReconShape is one shape of the rebuild sweep and the sets of lost shards of it.
type gf256DiffReconShape struct {
	data, parity, maxLost int
	// name tells the sweep of the lost sets from a single drawn set.
	sample bool
}

// gf256DiffReconShapes are the shapes of the rebuild sweep: 12+4 with every set of one to four lost
// shards of its 16, and one drawn set for 10+4 and for 5+3.
func gf256DiffReconShapes() []gf256DiffReconShape {
	return []gf256DiffReconShape{
		{data: 12, parity: 4, maxLost: 4},
		{data: 10, parity: 4, maxLost: 4, sample: true},
		{data: 5, parity: 3, maxLost: 3, sample: true},
	}
}

// gf256DiffPatterns returns the sets of lost shard numbers of a shape of total shards, from one shard
// lost to maxLost. The sets of a level above two are thinned to every strideFor of them, which costs
// the short run nothing and keeps the long run exhaustive.
func gf256DiffPatterns(total, maxLost int, strideFor func(level int) int) [][]int {
	var out [][]int
	for level := 1; level <= maxLost; level++ {
		var level2 [][]int
		var comb func(next, left int, cur []int)
		comb = func(next, left int, cur []int) {
			if left == 0 {
				level2 = append(level2, slices.Clone(cur))
				return
			}
			for i := next; i <= total-left; i++ {
				comb(i+1, left-1, append(cur, i))
			}
		}
		comb(0, level, nil)
		stride := max(1, strideFor(level))
		for i := 0; i < len(level2); i += stride {
			out = append(out, level2[i])
		}
	}
	return out
}

// gf256DiffReconSizes are the shard sizes of the rebuild sweep, the bytes a storage server runs and
// one byte away from a multiple of 64.
var gf256DiffReconSizes = []int{87360, 87382}

// TestGF256DiffReconstruct encodes a shard set once and rebuilds it with Reconstruct and with
// ReconstructData, for every lost set of the sweep and every goroutine setting, at the sizes of the
// sweep. A lost shard is handed over as a shard of no bytes with the capacity of the buffer it came
// from, which is the form the rebuild refills in place, and as a shard of no bytes at all, which the
// rebuild allocates. Every rebuilt and every surviving shard must hold the bytes Encode wrote, and the
// guard regions of the buffers that hold them must be as they were.
func TestGF256DiffReconstruct(t *testing.T) {
	for _, fam := range gf256DiffFamilies() {
		t.Run(fam.name, func(t *testing.T) {
			gf256DiffSkipFamily(t, fam)
			for _, sh := range gf256DiffReconShapes() {
				for _, size := range gf256DiffReconSizes {
					t.Run(fmt.Sprintf("%d+%d/%d", sh.data, sh.parity, size), func(t *testing.T) {
						gf256DiffReconstructOf(t, fam, sh, size)
					})
				}
			}
		})
	}
}

// gf256DiffReconstructOf runs the rebuild sweep of one shape and size.
func gf256DiffReconstructOf(t *testing.T, fam gf256DiffFamily, sh gf256DiffReconShape, size int) {
	t.Helper()
	rows := gf256DiffRows(t, sh.data, sh.parity, fam)
	contents := gf256DiffContents(size, sh.data, uint64(size)*0x2545f4914f6cdd1d+uint64(sh.data))
	want := gf256DiffProduct(rows, contents, 0, size)
	// full is what the encoder wrote for the data bytes of the set, which the rebuild has to give
	// back byte for byte.
	full := make([][]byte, sh.data+sh.parity)
	copy(full, contents)
	for i := range want {
		full[sh.data+i] = want[i]
	}
	patterns := gf256DiffPatterns(sh.data+sh.parity, sh.maxLost, func(level int) int {
		if testing.Short() && level > 2 {
			return 121
		}
		return 1
	})
	if sh.sample {
		patterns = gf256DiffSampledPatterns(sh.data+sh.parity, sh.parity, uint64(size)*0x9e3779b9+uint64(sh.data))
	}
	counts := gf256DiffCount(t)
	cbit := append(gf256DiffCbitNames(fam), fam.foreign...)
	// The buffers of the set are built once and refilled for every lost set.
	bufs := make([][]byte, len(full))
	for i := range bufs {
		bufs[i], _ = gf256DiffSpan(size, 0)
	}
	for _, w := range gf256DiffReconWorkers() {
		opts := append(w.opts(size), fam.opts...)
		e, err := New(sh.data, sh.parity, opts...)
		if err != nil {
			t.Fatalf("%d+%d of %d bytes, %s family, %s: New: %v", sh.data, sh.parity, size, fam.name, w.name, err)
		}
		if _, err := gf256DiffEncodeInto(t, e, bufs, sh.data, sh.parity, size, 0, full, fam, w); err != nil {
			return
		}
		for _, lost := range patterns {
			for _, dataOnly := range []bool{false, true} {
				for _, nilLost := range gf256DiffNilLost() {
					call := "Reconstruct"
					if dataOnly {
						call = "ReconstructData"
					}
					if nilLost {
						call += ", with the lost shards allocated"
					}
					where := fmt.Sprintf("%d+%d of %d bytes at address residue 0, %s family, %s, lost %v, %s",
						sh.data, sh.parity, size, fam.name, w.name, lost, call)
					shards := make([][]byte, len(full))
					for i := range shards {
						copy(bufs[i][gf256DiffGuard:gf256DiffGuard+size], full[i])
						if slices.Contains(lost, i) {
							if nilLost {
								shards[i] = nil
							} else {
								shards[i] = gf256DiffBlank(bufs[i], size, 0)
							}
							continue
						}
						shards[i] = bufs[i][gf256DiffGuard : gf256DiffGuard+size]
					}
					// The encode of the sweep ran the kernels it is allowed to run, so the
					// counters are read here and the call of this case is what they add to.
					before := make(map[string]int32, len(counts))
					for name, calls := range counts {
						before[name] = calls.Load()
					}
					var err error
					if dataOnly {
						err = e.ReconstructData(shards)
					} else {
						err = e.Reconstruct(shards)
					}
					if ran := gf256DiffCalls(counts, before, cbit); len(ran) != 0 {
						t.Fatalf("%s: the kernels %v of a matrix they hold inside themselves, or of another family, ran during the rebuild, want none", where, ran)
					}
					if err != nil {
						t.Fatalf("%s: %v", where, err)
					}
					for i := range shards {
						wantI := full[i]
						if dataOnly && i >= sh.data && slices.Contains(lost, i) {
							// ReconstructData leaves a lost parity shard alone.
							if len(shards[i]) != 0 {
								t.Fatalf("%s: parity shard %d holds %d bytes after ReconstructData, want none", where, i, len(shards[i]))
							}
							continue
						}
						if len(shards[i]) != size {
							t.Fatalf("%s: shard %d holds %d bytes after the rebuild, want %d", where, i, len(shards[i]), size)
						}
						gf256DiffCheckBytes(t, where, "shard", i, shards[i], wantI)
						if !(nilLost && slices.Contains(lost, i)) {
							gf256DiffCheckShard(t, where, i, bufs[i], shards[i], size, 0)
						}
					}
				}
			}
		}
	}
}

// gf256DiffNilLost are the forms of a lost shard of these tests: a shard of no bytes with the capacity
// of its buffer, which the rebuild refills where it is, and no bytes at all, for which the rebuild
// allocates a shard.
func gf256DiffNilLost() []bool {
	if testing.Short() {
		return []bool{false}
	}
	return []bool{false, true}
}

// gf256DiffEncodeInto encodes the set of bufs and checks it against full, which is the reference of the
// rebuild sweep. It returns the error of Encode, and reports where the call came from.
func gf256DiffEncodeInto(t *testing.T, e Encoder, bufs [][]byte, data, parity, size, offset int, full [][]byte, fam gf256DiffFamily, w gf256DiffWorker) (int, error) {
	t.Helper()
	where := fmt.Sprintf("%dx%d of %d bytes at address residue %d, %s family, %s, encode of the rebuild sweep",
		data, parity, size, offset, fam.name, w.name)
	shards := make([][]byte, len(full))
	for i := range shards {
		copy(bufs[i][gf256DiffGuard+offset:gf256DiffGuard+offset+size], full[i])
		shards[i] = bufs[i][gf256DiffGuard+offset : gf256DiffGuard+offset+size]
	}
	if err := e.Encode(shards); err != nil {
		t.Errorf("%s: Encode: %v", where, err)
		return 0, err
	}
	for i := range shards {
		gf256DiffCheckBytes(t, where, "shard", i, shards[i], full[i])
		gf256DiffCheckShard(t, where, i, bufs[i], shards[i], size, offset)
	}
	return size, nil
}

// gf256DiffSampledPatterns returns one drawn lost set of every count of shards from one to the most a
// shape of total shards can lose and still be rebuilt, which is what the sweep of a shape that is not
// the centre of the tables runs.
func gf256DiffSampledPatterns(total, maxUsable int, seed uint64) [][]int {
	r := rand.New(rand.NewPCG(seed, 0x5eed))
	var out [][]int
	for level := 1; level <= maxUsable; level++ {
		set := r.Perm(total)[:level]
		slices.Sort(set)
		out = append(out, set)
	}
	return out
}

// TestGF256DiffEncodeConcurrent encodes from 8 goroutines on one encoder, each goroutine on a shard set
// of its own, and compares every parity with the product of the file. Run it under the race detector,
// which is also where a kernel that shares state between the goroutines of a call shows up.
func TestGF256DiffEncodeConcurrent(t *testing.T) {
	const goroutines = 8
	for _, fam := range gf256DiffFamilies() {
		t.Run(fam.name, func(t *testing.T) {
			gf256DiffSkipFamily(t, fam)
			for _, sh := range []gf256DiffShape{{data: 12, parity: 4}, {data: 10, parity: 4}, {data: 5, parity: 3}, {data: 4, parity: 4}, {data: 16, parity: 8}} {
				for _, size := range []int{65, 4097, 87382} {
					t.Run(fmt.Sprintf("%dx%d/%d", sh.data, sh.parity, size), func(t *testing.T) {
						for _, w := range gf256DiffWorkers {
							opts := append(w.opts(size), fam.opts...)
							e, err := New(sh.data, sh.parity, opts...)
							if err != nil {
								t.Fatalf("%dx%d of %d bytes, %s family, %s: New: %v", sh.data, sh.parity, size, fam.name, w.name, err)
							}
							rows := e.(*reedSolomon).parity
							bufs := make([][][]byte, goroutines)
							shards := make([][][]byte, goroutines)
							want := make([][][]byte, goroutines)
							contents := make([][][]byte, goroutines)
							for g := range bufs {
								contents[g] = gf256DiffContents(size, sh.data, uint64(g)*0x9e3779b97f4a7c15+uint64(size))
								want[g] = gf256DiffProduct(rows, contents[g], 0, size)
								bufs[g] = make([][]byte, sh.data+sh.parity)
								shards[g] = make([][]byte, sh.data+sh.parity)
								for i := range shards[g] {
									bufs[g][i], shards[g][i] = gf256DiffSpan(size, g&63)
									if i < sh.data {
										copy(shards[g][i], contents[g][i])
									}
								}
							}
							errs := make([]error, goroutines)
							var wg sync.WaitGroup
							for g := range shards {
								wg.Add(1)
								go func(g int) {
									defer wg.Done()
									errs[g] = e.Encode(shards[g])
								}(g)
							}
							wg.Wait()
							for g := range shards {
								where := fmt.Sprintf("%dx%d of %d bytes at address residue %d, %s family, %s, goroutine %d of %d on one encoder",
									sh.data, sh.parity, size, g&63, fam.name, w.name, g, goroutines)
								if errs[g] != nil {
									t.Fatalf("%s: Encode: %v", where, errs[g])
								}
								for i := range shards[g] {
									gf256DiffCheckShard(t, where, i, bufs[g][i], shards[g][i], size, g&63)
									if i < sh.data {
										gf256DiffCheckBytes(t, where, "data shard", i, shards[g][i], contents[g][i])
										continue
									}
									gf256DiffCheckBytes(t, where, "parity shard", i-sh.data, shards[g][i], want[g][i-sh.data])
								}
							}
						}
					})
				}
			}
		})
	}
}

// gf256DiffFuzzSeeds are the entries of the seed corpus of FuzzGF256Encode: the data shards, the parity
// shards, the shard size and the address residue of each.
var gf256DiffFuzzSeeds = [][4]int{
	{12, 4, 4095, 0},
	{12, 4, 4096, 1},
	{12, 4, 4097, 63},
	{12, 4, 128, 32},
	{12, 4, 129, 7},
	{12, 4, 1, 0},
	{12, 4, 0, 5},
	{12, 3, 4097, 13},
	{12, 2, 4097, 27},
	{12, 1, 4097, 41},
	{12, 4, 2048, 8},
	{11, 4, 4095, 0},
	{11, 4, 4097, 55},
	{10, 4, 4096, 63},
	{10, 4, 130, 2},
	{9, 4, 4094, 33},
	{8, 4, 4097, 17},
	{7, 4, 4097, 21},
	{6, 4, 4000, 45},
	{5, 4, 4097, 61},
	{4, 4, 4096, 3},
	{4, 4, 32, 31},
	{3, 3, 4097, 9},
	{16, 8, 4097, 63},
	{1, 1, 4095, 63},
	{13, 5, 1024, 12},
}

// gf256DiffFuzzBytes turns a seed of the corpus into the bytes the fuzz target reads.
func gf256DiffFuzzBytes(seed [4]int, payload int) []byte {
	size, offset := seed[2], seed[3]
	in := make([]byte, 7+payload)
	in[0] = byte(seed[0])
	in[1] = byte(seed[1])
	in[2] = byte(size)
	in[3] = byte(size >> 8)
	in[4] = byte(size >> 16)
	in[5] = byte(size >> 24)
	in[6] = byte(offset)
	for k := range payload {
		in[7+k] = byte(k*131 + seed[0]*7 + seed[1])
	}
	return in
}

// FuzzGF256Encode encodes the shape, the shard size and the address residue of the fuzz input and
// compares the parity with the product of this file, with the guard regions of every shard checked
// afterwards.
//
// The first byte of the input is the count of data shards, the second the count of parity shards, the
// next four the shard size in little order, the seventh the address residue of the shards modulo 64,
// and the bytes after them fill the shards.
func FuzzGF256Encode(f *testing.F) {
	for _, seed := range gf256DiffFuzzSeeds {
		f.Add(gf256DiffFuzzBytes(seed, 64))
	}
	f.Fuzz(func(t *testing.T, in []byte) {
		if len(in) < 8 {
			return
		}
		data := int(in[0])%16 + 1
		parity := int(in[1])%8 + 1
		size := int(uint32(in[2])|uint32(in[3])<<8|uint32(in[4])<<16|uint32(in[5])<<24) & 4095
		offset := int(in[6]) & 63
		payload := in[7:]
		e, err := New(data, parity)
		if err != nil {
			t.Fatalf("New(%d, %d): %v", data, parity, err)
		}
		rows := e.(*reedSolomon).parity
		contents := make([][]byte, data)
		for j := range contents {
			contents[j] = make([]byte, size)
			for k := range contents[j] {
				contents[j][k] = payload[(k*31+j*7)%len(payload)]
			}
		}
		bufs := make([][]byte, data+parity)
		shards := make([][]byte, data+parity)
		for i := range shards {
			bufs[i], shards[i] = gf256DiffSpan(size, offset)
			if i < data {
				copy(shards[i], contents[i])
			}
		}
		where := fmt.Sprintf("%dx%d of %d bytes at address residue %d, from the fuzz input", data, parity, size, offset)
		err = e.Encode(shards)
		if size == 0 {
			if err != ErrShardNoData {
				t.Errorf("%s: Encode of shards of no bytes returned %v, want ErrShardNoData", where, err)
			}
			return
		}
		if err != nil {
			t.Fatalf("%s: Encode: %v", where, err)
		}
		want := gf256DiffProduct(rows, contents, 0, size)
		for i := range bufs {
			gf256DiffCheckShard(t, where, i, bufs[i], shards[i], size, offset)
		}
		for j := range contents {
			gf256DiffCheckBytes(t, where, "data shard", j, shards[j], contents[j])
		}
		for i := range want {
			gf256DiffCheckBytes(t, where, "parity shard", i, shards[data+i], want[i])
		}
	})
}
