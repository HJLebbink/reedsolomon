//go:build !appengine && !noasm && !nogen && !nopshufb && gc

// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package reedsolomon

import (
	"fmt"
	"slices"
	"testing"
)

// cbitKernelCalls are the kernels of the coefficient-bit family of 12x4, named by the count of
// data vectors of one input that one iteration of each holds. The kernels of the AVX-512 GFNI
// family read 64-byte vectors and those of the AVX2 family 32-byte ones, so the bytes one
// iteration covers are named in the count. cbit145_u2 folds the levels with the field element 145
// where the others fold with 2, and writes the same bytes.
var cbitKernelCalls = []call{
	cbitCall("cbit_u1", 64, mulGFNI_12x4_64_cbit_u1),
	cbitCall("cbit_u2", 128, mulGFNI_12x4_64_cbit_u2),
	cbitCall("cbit145_u2", 128, mulGFNI_12x4_64_cbit145_u2),
	// The masked kernel of the row of 12x4, which takes the bytes below the last whole
	// iteration of the kernels above. Its iteration is one data vector, so it is checked
	// over the whole range like a kernel of U=1.
	cbitCall("cbit145_tail", 1, mulGFNI_12x4_64_cbit145_tail),
}

// cbitShapeCalls are the AVX-512 GFNI kernels of the coefficient-bit family of the other shapes,
// by the count of data shards: one kernel of two data vectors of one input per iteration for each.
var cbitShapeCalls = map[int][]call{
	5:  {cbitCall("cbit_u2", 128, mulGFNI_5x4_64_cbit_u2)},
	6:  {cbitCall("cbit_u2", 128, mulGFNI_6x4_64_cbit_u2)},
	7:  {cbitCall("cbit_u2", 128, mulGFNI_7x4_64_cbit_u2)},
	8:  {cbitCall("cbit_u2", 128, mulGFNI_8x4_64_cbit_u2)},
	9:  {cbitCall("cbit_u2", 128, mulGFNI_9x4_64_cbit_u2)},
	10: {cbitCall("cbit_u2", 128, mulGFNI_10x4_64_cbit_u2)},
	// The tail of 11x4 is the masked kernel of the row beside the kernel of the table.
	11: {cbitCall("cbit_u2", 128, mulGFNI_11x4_64_cbit_u2),
		cbitCall("cbit_tail", 1, mulGFNI_11x4_64_cbit_tail)},
}

// cbitShapeCoef returns the coefficient table of the generated file for the shape of inputs data
// shards as the rows a call is prepped with.
func cbitShapeCoef(inputs int) [][]byte {
	var rows [4][]byte
	switch inputs {
	case 5:
		rows = [4][]byte{cbitMatrix5x4[0][:], cbitMatrix5x4[1][:], cbitMatrix5x4[2][:], cbitMatrix5x4[3][:]}
	case 6:
		rows = [4][]byte{cbitMatrix6x4[0][:], cbitMatrix6x4[1][:], cbitMatrix6x4[2][:], cbitMatrix6x4[3][:]}
	case 7:
		rows = [4][]byte{cbitMatrix7x4[0][:], cbitMatrix7x4[1][:], cbitMatrix7x4[2][:], cbitMatrix7x4[3][:]}
	case 8:
		rows = [4][]byte{cbitMatrix8x4[0][:], cbitMatrix8x4[1][:], cbitMatrix8x4[2][:], cbitMatrix8x4[3][:]}
	case 9:
		rows = [4][]byte{cbitMatrix9x4[0][:], cbitMatrix9x4[1][:], cbitMatrix9x4[2][:], cbitMatrix9x4[3][:]}
	case 10:
		rows = [4][]byte{cbitMatrix10x4[0][:], cbitMatrix10x4[1][:], cbitMatrix10x4[2][:], cbitMatrix10x4[3][:]}
	case 11:
		rows = [4][]byte{cbitMatrix11x4[0][:], cbitMatrix11x4[1][:], cbitMatrix11x4[2][:], cbitMatrix11x4[3][:]}
	default:
		panic(fmt.Sprintf("no coefficient table of %d inputs", inputs))
	}
	coef := make([][]byte, len(rows))
	for i := range rows {
		coef[i] = slices.Clone(rows[i])
	}
	return coef
}

// cbitShapes returns the shapes of 5 to 11 data shards and 4 parity shards with the kernels of the
// coefficient-bit family beside the kernels the shape has otherwise: the kernels of the table and
// the kernels of the package that do the same multiply. The coefficients of the family are those
// of cbitShapeCoef, so the generic kernels of a shape are prepped with them too.
func cbitShapes() []shape {
	var out []shape
	for _, s := range testShapes() {
		extra, ok := cbitShapeCalls[s.inputs]
		if !ok || s.outputs != cbitOut {
			continue
		}
		s.calls = append(slices.Clone(s.calls), extra...)
		out = append(out, s)
	}
	return out
}

// TestGF256CbitShapes runs the kernels of the coefficient-bit family of every shape from 5 to 11
// data shards with the checks of checkShape, over the rows of the coefficient table of the shape.
func TestGF256CbitShapes(t *testing.T) {
	skipUnlessKernels(t)
	for _, s := range cbitShapes() {
		t.Run(s.name, func(t *testing.T) { checkShape(t, s, cbitShapeCoef(s.inputs)) })
	}
}

// TestGF256CbitShapeMatrix checks the coefficient table of every shape the generated file carries
// against the parity rows the encoder of that shape builds, which is what the kernels were built
// for.
func TestGF256CbitShapeMatrix(t *testing.T) {
	for inputs := range cbitShapeCalls {
		t.Run(fmt.Sprintf("%dx4", inputs), func(t *testing.T) {
			e, err := New(inputs, cbitOut)
			if err != nil {
				t.Fatal(err)
			}
			r := e.(*reedSolomon)
			for i, row := range cbitShapeCoef(inputs) {
				if !slices.Equal(row, r.parity[i]) {
					t.Errorf("parity row %d: table %x, encoder %x", i, row, r.parity[i])
				}
			}
		})
	}
}

// BenchmarkGF256CbitShapes times the kernels of the shapes of cbitShapes, with the timing of
// benchShape.
func BenchmarkGF256CbitShapes(b *testing.B) {
	skipUnlessKernels(b)
	for _, s := range cbitShapes() {
		b.Run(s.name, func(b *testing.B) { benchShape(b, s, cbitShapeCoef(s.inputs)) })
	}
}

// cbitAvx2KernelCalls are the kernels of the coefficient-bit family that the lowering builds for
// AVX2, with the same names the GFNI kernels have but the width of their vectors in them.
var cbitAvx2KernelCalls = []call{
	cbitCall("cbit_avx2_u1", 32, mulAvx2_12x4_cbit_u1),
	cbitCall("cbit_avx2_u2", 64, mulAvx2_12x4_cbit_u2),
	cbitCall("cbit_avx2_u4", 128, mulAvx2_12x4_cbit_u4),
}

// cbitGfni256KernelCalls are the kernels of the coefficient-bit family that the lowering builds
// for the 256-bit GFNI target, with the width of their vectors in their names. The multiply by 2
// of the Horner rule is one affine transform of 32 bytes there, where the AVX2 kernels above spend
// a shift, a mask, an add and an XOR.
var cbitGfni256KernelCalls = []call{
	cbitCall("cbit_gfni256_u1", 32, mulGFNI256_12x4_32_cbit_u1),
	cbitCall("cbit_gfni256_u2", 64, mulGFNI256_12x4_32_cbit_u2),
	cbitCall("cbit_gfni256_u4", 128, mulGFNI256_12x4_32_cbit_u4),
}

// cbitAvx512BWKernelCalls are the kernels of the coefficient-bit family that the lowering builds
// for AVX-512 on a CPU that has no GFNI. One data vector of that target holds twice the bytes of
// one of the AVX2 family, so the same setting of the U knob covers twice the bytes of a block.
var cbitAvx512BWKernelCalls = []call{
	cbitCall("cbit_avx512bw_u1", 64, mulAvx512BW_12x4_cbit_u1),
	cbitCall("cbit_avx512bw_u2", 128, mulAvx512BW_12x4_cbit_u2),
	cbitCall("cbit_avx512bw_u4", 256, mulAvx512BW_12x4_cbit_u4),
}

// avx2TableVector is the vector length the nibble tables of the AVX2 kernels are built at.
const avx2TableVector = 32

// avx2Kernel is one kernel of the code generation of the package, which reads the nibble tables
// genCodeGenMatrix fills for it.
type avx2Kernel func(matrix []byte, in [][]byte, out [][]byte, start, n int)

// avx2CodegenCall returns the call of the code generation kernel fn of inputs by outputs, over
// the inputs of the shape from inIdx on. bytes is what one iteration of the kernel covers, so
// that the length it writes is n with the low bits of that dropped. prep builds the tables of
// nibbles the kernel reads, the way the package builds them for a call of the AVX2 path.
func avx2CodegenCall(name string, bytes int, fn avx2Kernel, inputs, inIdx, outputs int) call {
	return call{
		name:  name,
		bytes: bytes,
		prep: func(coef [][]byte) func(in, out [][]byte, start, n int) {
			matrix := genCodeGenMatrix(coef, inputs, inIdx, outputs, avx2TableVector, nil)
			return func(in, out [][]byte, start, n int) {
				fn(matrix, in[inIdx:inIdx+inputs], out, start, n)
			}
		},
	}
}

// avx2EncodeCall is what the package runs for the 12x4 encode multiply of the default matrix on
// a CPU that has AVX2 and nothing above it: the 10x4 kernel on the first ten inputs, which
// writes the outputs, and the 2x4 kernel that XORs into them on the last two, each with the
// tables genCodeGenMatrix builds for its inputs. One iteration of either covers a 32-byte vector.
var avx2EncodeCall = callParts("avx2", 32,
	avx2CodegenCall("", 32, mulAvxTwo_10x4, 10, 0, 4),
	avx2CodegenCall("", 32, mulAvxTwo_2x4Xor, 2, 10, 4))

// cbitShape is the 12x4 encode multiply of the default matrix: the pair of avo kernels the package
// runs today, the widest kernel of the MLIR table, the kernels of the coefficient-bit family, and
// what the package runs on a CPU that stops at AVX2, all of which write the same bytes of the same
// outputs.
var cbitShape = shape{
	name:    "12x4",
	inputs:  cbitIn,
	outputs: cbitOut,
	calls: append([]call{
		avo12x4,
		gfniCall("mlir_u2l", 128, mulGFNI_12x4_64_mlir_u2l, 12, 0, 4),
	}, cbitKernelCalls...),
}

func init() {
	// The pair of code generation kernels and the kernels of the AVX2 family hold 32-byte
	// vectors, which a CPU without AVX2 faults on.
	if gf256Avx2CPU && codeGen && pshufb {
		cbitKernelCalls = append(cbitKernelCalls, cbitAvx2KernelCalls...)
		cbitShape.calls = append(append(cbitShape.calls, avx2EncodeCall), cbitAvx2KernelCalls...)
	}
	// The kernels of the 256-bit GFNI family fault on a CPU without GFNI.
	if gf256Gfni256CPU {
		cbitKernelCalls = append(cbitKernelCalls, cbitGfni256KernelCalls...)
		cbitShape.calls = append(cbitShape.calls, cbitGfni256KernelCalls...)
	}
}

func init() {
	// The kernels of the AVX-512 family of the coefficient-bit kind hold 64-byte vectors, which a
	// CPU without AVX-512F, BW and VL faults on.
	if !gf256Avx512BWCPU {
		return
	}
	cbitKernelCalls = append(cbitKernelCalls, cbitAvx512BWKernelCalls...)
	cbitShape.calls = append(cbitShape.calls, cbitAvx512BWKernelCalls...)
}

// cbitAvx2Shape is the 12x4 encode multiply of the default matrix as an AVX2 CPU runs it, without
// the kernels of the AVX-512 GFNI family that the rest of the shape holds. The tests of it run
// where the package has no AVX-512 GFNI path and the kernels above are never built.
var cbitAvx2Shape = shape{
	name:    "12x4",
	inputs:  cbitIn,
	outputs: cbitOut,
	calls:   append([]call{avx2EncodeCall}, cbitAvx2KernelCalls...),
}

// cbitAvx512BWShape is the 12x4 encode multiply of the default matrix as a CPU of the AVX-512
// servers that have no GFNI runs it: the kernels of that family beside the pair of code generation
// kernels of the package, which is what the package runs on such a CPU today.
var cbitAvx512BWShape = shape{
	name:    "12x4",
	inputs:  cbitIn,
	outputs: cbitOut,
	calls:   append([]call{avx2EncodeCall}, cbitAvx512BWKernelCalls...),
}

// skipUnlessAvx2Kernels skips a test of the AVX2 kernels of the coefficient-bit family on a CPU
// that cannot run them.
func skipUnlessAvx2Kernels(t testing.TB) {
	if !gf256Avx2CPU {
		t.Skip("AVX2 not supported")
	}
	if !codeGen || !pshufb {
		t.Skip("generated kernels not built")
	}
}

// TestGF256CbitAVX2Kernel runs every kernel of the coefficient-bit family that the lowering built
// for AVX2, and the pair of code generation kernels of the package that do the same multiply, with
// the checks of checkShape, over the rows of cbitMatrix12x4.
func TestGF256CbitAVX2Kernel(t *testing.T) {
	skipUnlessAvx2Kernels(t)
	checkShape(t, cbitAvx2Shape, cbitCoef())
}

// TestGF256CbitAVX2Encode encodes random shards of 87360 bytes with New(12, 4) and compares the
// parity the encoder writes with what a kernel of the AVX2 family writes from the same data
// shards, over the bytes the widest kernel of that family covers.
func TestGF256CbitAVX2Encode(t *testing.T) {
	skipUnlessAvx2Kernels(t)
	e, err := New(cbitIn, cbitOut)
	if err != nil {
		t.Fatal(err)
	}
	const size = 87360
	shards := gf256RandomShards(t, cbitIn, cbitOut, size, size)
	if err := e.Encode(shards); err != nil {
		t.Fatal(err)
	}
	block := 0
	for _, c := range cbitAvx2KernelCalls {
		block = max(block, c.bytes)
	}
	n := size &^ (block - 1)
	for _, impl := range cbitAvx2Shape.calls {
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

// cbitGfni256Shape is the 12x4 encode multiply of the default matrix as the 256-bit GFNI kernels
// of the family write it, without the kernels of the other families, which a CPU that has no
// AVX-512 GFNI never runs.
var cbitGfni256Shape = shape{
	name:    "12x4",
	inputs:  cbitIn,
	outputs: cbitOut,
	calls:   append([]call{}, cbitGfni256KernelCalls...),
}

// skipUnlessGfni256Kernels skips a test of the kernels of the 256-bit GFNI family on a CPU that
// cannot run them.
func skipUnlessGfni256Kernels(t testing.TB) {
	if !gf256Gfni256CPU {
		t.Skip("GFNI on the 256-bit registers not supported")
	}
}

// TestGF256CbitGFNI256Kernel runs every kernel of the coefficient-bit family that the lowering
// built for the 256-bit GFNI target, with the checks of checkShape, over the rows of
// cbitMatrix12x4.
func TestGF256CbitGFNI256Kernel(t *testing.T) {
	skipUnlessGfni256Kernels(t)
	checkShape(t, cbitGfni256Shape, cbitCoef())
}

// TestGF256CbitGFNI256Encode encodes random shards of 87360 bytes with New(12, 4) and compares the
// parity the encoder writes with what a kernel of the 256-bit GFNI family writes from the same data
// shards, over the bytes the widest kernel of that family covers.
func TestGF256CbitGFNI256Encode(t *testing.T) {
	skipUnlessGfni256Kernels(t)
	e, err := New(cbitIn, cbitOut)
	if err != nil {
		t.Fatal(err)
	}
	const size = 87360
	shards := gf256RandomShards(t, cbitIn, cbitOut, size, size)
	if err := e.Encode(shards); err != nil {
		t.Fatal(err)
	}
	block := 0
	for _, c := range cbitGfni256KernelCalls {
		block = max(block, c.bytes)
	}
	n := size &^ (block - 1)
	for _, impl := range cbitGfni256Shape.calls {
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

// skipUnlessAvx512BWKernels skips a test of the AVX-512 kernels of the coefficient-bit family of a
// CPU without GFNI on a CPU that cannot run them, which is one without AVX-512F, BW and VL, or one
// that has no code generation kernels to run beside them.
func skipUnlessAvx512BWKernels(t testing.TB) {
	if !gf256Avx512BWCPU {
		t.Skip("AVX-512F, BW and VL not supported")
	}
	if !gf256Avx2CPU || !codeGen || !pshufb {
		t.Skip("the kernels of the package the family is timed against are not built")
	}
}

// TestGF256CbitAVX512BWKernel runs every kernel of the coefficient-bit family that the lowering
// built for AVX-512 on a CPU with no GFNI, and the pair of code generation kernels of the package
// that do the same multiply, with the checks of checkShape, over the rows of cbitMatrix12x4.
func TestGF256CbitAVX512BWKernel(t *testing.T) {
	skipUnlessAvx512BWKernels(t)
	checkShape(t, cbitAvx512BWShape, cbitCoef())
}

// TestGF256CbitAVX512BWEncode encodes random shards of 87360 bytes with New(12, 4) and compares
// the parity the encoder writes with what a kernel of the AVX-512 family of a CPU without GFNI
// writes from the same data shards, over the bytes the widest kernel of that family covers.
func TestGF256CbitAVX512BWEncode(t *testing.T) {
	skipUnlessAvx512BWKernels(t)
	e, err := New(cbitIn, cbitOut)
	if err != nil {
		t.Fatal(err)
	}
	const size = 87360
	shards := gf256RandomShards(t, cbitIn, cbitOut, size, size)
	if err := e.Encode(shards); err != nil {
		t.Fatal(err)
	}
	block := 0
	for _, c := range cbitAvx512BWKernelCalls {
		block = max(block, c.bytes)
	}
	n := size &^ (block - 1)
	for _, impl := range cbitAvx512BWShape.calls {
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

// BenchmarkGF256CbitAVX512BW times the 12x4 encode multiply of the default matrix as an AVX-512
// CPU without GFNI runs it, the kernels of that family and the pair of code generation kernels of
// the package, with the timing of benchShape.
func BenchmarkGF256CbitAVX512BW(b *testing.B) {
	skipUnlessAvx512BWKernels(b)
	b.Run(cbitAvx512BWShape.name, func(b *testing.B) { benchShape(b, cbitAvx512BWShape, cbitCoef()) })
}
