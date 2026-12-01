// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The lower command: the machine code of the GF(2^8) kernels of _gen/gf256/mlir becomes the Go
// assembly of the package.
//
// Each kernel is lowered with the LLVM tools: mlir-opt takes it from the dialects it is written
// in to the LLVM dialect, mlir-translate turns that into LLVM IR, opt optimizes it with its
// stack frame kept above the stack pointer, and llc writes Intel assembly for the target. The
// body of the kernel function and the constant pool it reads are then assembled with llvm-mc,
// and the bytes of the result go into a Go assembly file as QUAD, LONG, WORD and BYTE lines,
// each commented with the instruction it holds. Nothing is rewritten into Go assembly syntax.
// A listing that needs a relocation, because it reaches outside its own bytes, fails the run,
// and so does a branch to anything that is not inside the kernel, and a write of a register the
// Go runtime keeps to itself.
//
// The kernel gets a NOSPLIT function of its own, entered with the arguments in the registers of
// the System V calling convention. The glue is a normal Go function: its frame holds the deepest
// byte of stack the kernel reaches plus 128 more, it loads the Go arguments into those
// registers, aligns the stack pointer to 16, and calls the kernel.

package main

import (
	"bytes"
	"fmt"
	"math/bits"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// arg is one Go argument of a kernel: the name the glue reads it under and its offset in the
// frame. The register it goes to comes from the target, which names the calling convention.
type arg struct {
	name string
	off  int
}

// target is one instruction set the body of the kernels is lowered to: its file under the MLIR
// directory, which holds the hooks the body names and the types of one data vector and one
// coefficient, the bytes one of its data vectors holds, the tools' flags that make it, and the
// words the generated comment uses for it.
type target struct {
	name   string
	file   string
	goarch string // the GOARCH the kernels of the target run on, which names their files
	width  int    // the bytes of one data vector

	phrase     string // how the comment of a kernel of this target names the multiply it does
	matrix     string // the sentence that says what the matrix argument of its kernels holds
	matrixType string // the type of that argument in the Go declaration

	// prefix names the kernels of the target, and namedWidth says whether the bytes of one data
	// vector stand between the shape and the knobs of their name.
	prefix     string
	namedWidth bool

	// canTail says the target file holds the masked hooks @loadvm and @storevm of the bytes a call
	// leaves, so that a kernel of this target can have a masked kernel of those bytes. A target
	// without them has no masked kernel: its body can name no hook its file does not define.
	canTail bool

	// triple, mcpu and attrs are what opt, llc and llvm-mc are given: the same target for all
	// three, with the scheduling model of the CPU the kernels are timed on and the features the
	// kernel uses. The registers Go keeps to itself are reserved from the register allocator, and
	// the check of a kernel fails on a write of one of them.
	triple string
	mcpu   string
	attrs  []string
	// mc are the features llvm-mc is given. The registers the allocator is told to keep away
	// from are no features of the machine, so they are not in the list.
	mc []string
	// intel tells whether the listing of the target is in Intel syntax, as every x86-64 one is.
	intel bool
	// regs are the registers of the calling convention the glue loads the Go arguments into, in
	// the order of kernelArgs.
	regs []string
	// entry is the comment of the kernel bytes that says how the kernel is entered, broken at the
	// column the comment of the generated file wraps at.
	entry string
	// coefShape is the type of one coefficient as the body writes it. For the nibble targets a
	// coefficient is the pair of its tables, and for GFNI it is the affine transform, which is one
	// data vector of the target.
	coefShape string

	// vectors are the settings of the U knob: the data vectors of one input per block iteration.
	// They stop where the widest iteration covers two cache lines of an input, 128 bytes.
	vectors []int
	// coefBytes are the bytes one coefficient holds, which with the bytes of one data vector says
	// how many vector registers the coefficients of a shape fill.
	coefBytes int
	// lanes is the count of 64-bit elements one data vector of the target holds, which is the
	// count of copies of the 8x8 bit matrix a coefficient the affine transform reads is spread
	// over. A target whose multiply reads no operand has no such spread and names no lanes.
	lanes int
	// vectorRegs is the count of vector registers a kernel of the target may hold values in,
	// which says how many coefficients the block loop can keep before it starts to spill.
	vectorRegs int
	// shapesOf is the target whose shapes and knobs this target lowers, when it has none of its
	// own.
	shapesOf *target
}

// gfni512 is the AVX-512 GFNI target: one data vector holds 64 bytes, and one coefficient is one
// affine transform.
var gfni512 = &target{
	name:       "gfni512",
	file:       "gfni512.mlir",
	goarch:     "amd64",
	width:      64,
	phrase:     "with the AVX-512 GFNI affine transform",
	matrix:     "matrix holds the 8x8 bit matrix of input j by output i at matrix[j*%d+i], as genGFNIMatrix fills it.",
	matrixType: "[]uint64",
	prefix:     "mulGFNI",
	namedWidth: true,
	triple:     "x86_64-unknown-linux-gnu",
	mcpu:       "sapphirerapids",
	attrs:      []string{"+avx512f", "+avx512bw", "+avx512vl", "+gfni"},
	mc:         []string{"+avx512f", "+avx512bw", "+avx512vl", "+gfni"},
	intel:      true,
	regs:       []string{"DI", "SI", "DX", "CX", "R8"},
	entry:      "entered with the arguments in the registers of the System V\n// calling convention,",
	coefShape:  "64 x i8",
	vectors:    []int{1, 2},
	coefBytes:  64,
	canTail:    true,
	lanes:      8,
	vectorRegs: 32,
}

// gfni256 is the 256-bit GFNI target: one data vector holds 32 bytes, and one coefficient is one
// affine transform of those 32 bytes. It is for the x86 CPUs that have GFNI with 256-bit AVX and no
// AVX-512, which are Alder Lake, Raptor Lake and Sierra Forest. The AVX-512 GFNI target cannot run
// on them, so today they take the AVX2 coefficient-bit kernel, whose multiply by 2 costs four
// instructions; here that multiply is one vgf2p8affineqb. The CPU model is Alder Lake, which has
// GFNI and no AVX-512, so neither opt nor llc can reach a 512-bit register, and the features given
// to llvm-mc leave 512-bit encodings unassemblable should one appear.
var gfni256 = &target{
	name:       "gfni256",
	file:       "gfni256.mlir",
	goarch:     "amd64",
	width:      32,
	phrase:     "with the GFNI affine transform of a 256-bit register",
	matrix:     "matrix holds the 8x8 bit matrix of input j by output i at matrix[j*%d+i], as genGFNIMatrix fills it.",
	matrixType: "[]uint64",
	prefix:     "mulGFNI256",
	namedWidth: true,
	triple:     "x86_64-unknown-linux-gnu",
	mcpu:       "alderlake",
	attrs:      []string{"+avx2", "+gfni"},
	mc:         []string{"+avx2", "+gfni"},
	intel:      true,
	regs:       []string{"DI", "SI", "DX", "CX", "R8"},
	entry:      "entered with the arguments in the registers of the System V\n// calling convention,",
	coefShape:  "32 x i8",
	vectors:    []int{1, 2, 4},
	coefBytes:  32,
	lanes:      4,
	vectorRegs: 16,
}

// avx2 is the AVX2 target: one data vector holds 32 bytes. It holds kernels of the coefficient-bit
// family only, for the x86 servers that have AVX2 and neither AVX-512 nor GFNI. A multiply by 2 is
// arithmetic there, and a multiply by any other coefficient is a pair of vpshufb lookups, so the
// target writes no @coef and no @mul and no kernel of the kernel table: a kernel
// of the table of this target would fail the lowering for the missing hooks. The CPU model is
// Haswell, the widest x86 the target may ask for: it has AVX2 and no AVX-512, so neither opt nor
// llc can reach vpternlogq or a 512-bit register, which the cores the kernels are written for do
// not have.
var avx2 = &target{
	name:       "avx2",
	file:       "avx2.mlir",
	goarch:     "amd64",
	width:      32,
	phrase:     "with a shift, a mask and an XOR",
	matrix:     "matrix holds nothing this kernel reads.",
	matrixType: "[]uint64",
	prefix:     "mulAvx2",
	namedWidth: false,
	triple:     "x86_64-unknown-linux-gnu",
	mcpu:       "haswell",
	attrs:      []string{"+avx2"},
	mc:         []string{"+avx2"},
	intel:      true,
	regs:       []string{"DI", "SI", "DX", "CX", "R8"},
	entry:      "entered with the arguments in the registers of the System V\n// calling convention,",
	coefShape:  "32 x i8",
	vectors:    []int{1, 2, 4},
	coefBytes:  32,
	vectorRegs: 16,
}

// avx512bw is the AVX-512 target of the servers that have no GFNI: one data vector holds 64 bytes
// and the machine has AVX-512F, BW and VL only. It holds kernels of the coefficient-bit family
// only, for the x86 servers that have AVX-512 and neither form of GFNI, where the package otherwise
// runs the kernels of the AVX2 target. A multiply by 2 is an add, a mask of the sign bits and a
// masked XOR there, and a multiply by any other coefficient is a pair of vpshufb lookups, so the
// target writes no @coef and no @mul and no kernel of the kernel table: a kernel of the table of
// this target would fail the lowering for the missing hooks. The CPU model is Skylake-AVX512, the
// widest x86 the target may ask for, and DQ and GFNI are named off beside it, so that neither opt
// nor llc can reach an instruction the gate of the dispatch does not promise the CPU has.
var avx512bw = &target{
	name:       "avx512bw",
	file:       "avx512bw.mlir",
	goarch:     "amd64",
	width:      64,
	phrase:     "with an add, a mask of the sign bits and a masked XOR",
	matrix:     "matrix holds nothing this kernel reads.",
	matrixType: "[]uint64",
	prefix:     "mulAvx512BW",
	namedWidth: false,
	triple:     "x86_64-unknown-linux-gnu",
	mcpu:       "skylake-avx512",
	attrs:      []string{"+avx512f", "+avx512bw", "+avx512vl", "-avx512dq", "-gfni"},
	mc:         []string{"+avx512f", "+avx512bw", "+avx512vl"},
	intel:      true,
	regs:       []string{"DI", "SI", "DX", "CX", "R8"},
	entry:      "entered with the arguments in the registers of the System V\n// calling convention,",
	coefShape:  "64 x i8",
	vectors:    []int{1, 2, 4},
	coefBytes:  64,
	vectorRegs: 32,
}

// neon is the NEON target: one data vector holds 16 bytes, and one coefficient is the pair of its
// 16-byte nibble tables. The scheduling model is that of the Cortex-X925, and SHA3 is on, so that
// LLVM may join three XORs into one eor3. SVE is
// off although that core has it, because a kernel of this target is a NEON kernel: with SVE on, LLVM
// masks a nibble with the SVE form of and, which needs the SVE registers of a machine the name of the
// kernel does not promise.
var neon = &target{
	name:       "neon",
	file:       "neon.mlir",
	goarch:     "arm64",
	width:      16,
	phrase:     "with the NEON table lookups of both nibbles",
	matrix:     "matrix holds the two 16-byte nibble tables of input j by output i in the block of 64 bytes at matrix[64*(j*%d+i):], the low-nibble table at the head of the block and the high-nibble table 32 bytes into it, as genCodeGenMatrix fills it for the vector length of 32.",
	matrixType: "[]byte",
	prefix:     "mulNeon",
	triple:     "aarch64-unknown-linux-gnu",
	mcpu:       "cortex-x925",
	attrs: []string{
		"+neon", "-sve", "-sve2", "-sme", "+sha3",
		"+reserve-x18", "+reserve-x26", "+reserve-x27", "+reserve-x28",
	},
	mc:    []string{"+neon", "+sha3"},
	regs:  []string{"R0", "R1", "R2", "R3", "R4"},
	entry: "entered with the arguments in R0 to R4 of the Arm procedure call\n// standard,",
	// coefShape is the pair of the two 16-byte tables of one coefficient.
	coefShape:  "2 x 16 x i8",
	vectors:    []int{1, 2, 4},
	coefBytes:  32,
	vectorRegs: 32,
}

// neonNoSHA3 is the NEON target of the Arm cores that have no SHA3, such as the Neoverse N1. It
// lowers the kernels of neon with SHA3 off, so every sum is a plain eor instead of an eor3. llvm-mc
// gets no SHA3 either, so a kernel that holds an eor3 fails to assemble. The kernels carry their own
// prefix, so that one binary holds both NEON families.
var neonNoSHA3 = func() *target {
	t := *neon
	t.name = "neonnosha3"
	t.prefix = "mulNeonNoSHA3"
	t.mcpu = "neoverse-n1"
	t.attrs = []string{
		"+neon", "-sve", "-sve2", "-sme", "-sha3",
		"+reserve-x18", "+reserve-x26", "+reserve-x27", "+reserve-x28",
	}
	t.mc = []string{"+neon"}
	t.shapesOf = neon
	return &t
}()

// kernel is one MLIR kernel: the Go function of its glue, the target, shape and knobs its body is
// written with, and the Go declaration of the glue. The glue loads kernelArgs.
type kernel struct {
	name   string
	target *target

	// inputs, outputs and vectors are the I, O and U of the body. hoist is its H knob: the
	// coefficients are read before the block loop at true and inside it at false. add is its X
	// knob: at true the kernel XORs what it writes into the bytes its outputs already hold.
	inputs  int
	outputs int
	vectors int
	hoist   bool
	add     bool

	// masked marks the kernel of the bytes a call leaves below one whole iteration of the kernel of
	// its shape. The body accesses every data vector of such a kernel through the masked hooks of
	// the target, so the kernel reads and writes no byte at or above start+n, and its last data
	// vector holds only the bytes the call leaves. It writes one data vector per input whatever the
	// kernel of its shape writes, which is the knob the name of a masked kernel leaves out.
	masked bool

	// mcpu names the scheduling model opt and llc are given, empty for the one of the target: the
	// search command lowers a variant of a target per scheduling model of its architecture.
	mcpu string

	doc []string
	sig string

	// body, when it is set, is the MLIR of the kernel in place of the body every kernel of the
	// table shares, which is how the coefficient-bit kernels hand the network they write to the
	// same lowering steps.
	body []byte
}

// kernelArgs are the Go arguments every kernel of this package takes. The glue reads each of them
// at the offset named, and the target says which register it goes to.
var kernelArgs = []arg{
	{"matrix_base", 0},
	{"in_base", 24},
	{"out_base", 48},
	{"start", 72},
	{"n", 80},
}

// bytes returns the bytes one iteration of the block loop of k covers.
func (k *kernel) bytes() int { return k.vectors * k.target.width }

// shift returns the shift that turns n into the number of whole blocks of a shard the kernel
// writes, the log2 of the bytes one iteration covers.
func (k *kernel) shift() int {
	b := k.bytes()
	if b&(b-1) != 0 {
		panic(fmt.Sprintf("%s: %d bytes per iteration is no power of two", k.name, b))
	}
	return bits.TrailingZeros(uint(b))
}

// impl returns the part of the name of k that names its knobs: u1h for one data vector per input
// and the coefficients read before the block loop, u2l for two of them and the reads inside it,
// and _xor beside them for the kernel that XORs its result into its outputs.
func (k *kernel) impl() string {
	impl := searchKnob{vectors: k.vectors, hoist: k.hoist}.impl()
	if k.add {
		impl += "_xor"
	}
	return impl
}

// newFormKernel returns the kernel of the target and the shape with the settings of the two knobs,
// of the scheduling model model and of the form. The model is the one opt and llc are given, and
// its name stands in the name of the kernel beside the knobs, so that two kernels that differ only
// in the model they were lowered with can live in one package. The empty model is the one of the
// target, whose kernel carries nothing for it. At add false the kernel overwrites its outputs, at
// true it XORs its result into them, which its name tells with _xor beside the knobs.
func newFormKernel(t *target, inputs, outputs, vectors int, hoist bool, model string, add bool) *kernel {
	k := &kernel{
		target:  t,
		inputs:  inputs,
		outputs: outputs,
		vectors: vectors,
		hoist:   hoist,
		add:     add,
	}
	tail := "mlir_" + k.impl()
	if model != "" {
		tail += "_" + model
	}
	k.name = t.kernelName(inputs, outputs, tail)
	return k.declare(docText(k))
}

// tailKernel returns the masked kernel of the bytes a call leaves below one whole iteration of k:
// the same body of the same shape, reading the coefficients where k reads them and writing one data
// vector per input, which the body accesses through the masked hooks of the target. The masked
// kernel of the shape of a kernel of two data vectors thus runs its one iteration once for the
// first 64 bytes the call leaves and once for the rest of them, the mask of the last data vector
// holding off every byte at or above the end of the call.
func tailKernel(k *kernel) *kernel {
	t := &kernel{
		target:  k.target,
		inputs:  k.inputs,
		outputs: k.outputs,
		vectors: 1,
		hoist:   k.hoist,
		masked:  true,
	}
	t.name = t.target.kernelName(t.inputs, t.outputs, t.tailImpl())
	return t.declare(tailDocText(t))
}

// tailImpl returns the part of the name of a masked kernel that names its setting: the H knob, the
// only knob left to a kernel whose data vectors are the vectors of the target.
func (k *kernel) tailImpl() string {
	if k.hoist {
		return "tail_h"
	}
	return "tail_l"
}

// kernelName returns the name of a kernel of t with the shape: the prefix of the target, the
// shape, the bytes of one data vector where the target puts them in a name, and then tail, which
// names the family and the knobs.
func (t *target) kernelName(inputs, outputs int, tail string) string {
	if t.namedWidth {
		return fmt.Sprintf("%s_%dx%d_%d_%s", t.prefix, inputs, outputs, t.width, tail)
	}
	return fmt.Sprintf("%s_%dx%d_%s", t.prefix, inputs, outputs, tail)
}

// declare fills in the Go declaration of the glue of k, whose name is set, and its comment from
// the text doc, and returns k.
func (k *kernel) declare(doc string) *kernel {
	k.sig = fmt.Sprintf("%s(matrix %s, in [][]byte, out [][]byte, start int, n int)", k.name, k.target.matrixType)
	k.doc = wrap(doc, docWidth)
	return k
}

// docWidth is the column the comment of a generated declaration is wrapped at.
const docWidth = 78

// docText returns the comment of the Go declaration of the glue of k as one paragraph. The shape,
// the bytes of an iteration and the place the coefficients are read in all come from the knobs, so
// one text covers every kernel of the table.
func docText(k *kernel) string {
	form := ""
	if k.add {
		form = " It reads an output where it writes it and XORs its result into the bytes that stood there."
	}
	return fmt.Sprintf("%s takes %d inputs and produces %d outputs of a GF(2^8) matrix multiply, "+
		"%d bytes at a time, %s. "+
		fmt.Sprintf(k.target.matrix, k.outputs)+" "+
		"The %d coefficients of the shape are read %s."+form+" %s",
		k.name, k.inputs, k.outputs, k.bytes(), k.target.phrase,
		k.inputs*k.outputs, k.coefPlace(), k.leftText())
}

// tailDocText returns the comment of the Go declaration of the glue of a masked kernel k. Every
// byte of the range it is given is written, and no byte outside it is read or written, so the text
// of a masked kernel says what its masks reach instead of the bytes an iteration leaves.
func tailDocText(k *kernel) string {
	return fmt.Sprintf("%s takes %d inputs and produces %d outputs of the GF(2^8) matrix multiply "+
		"of %s, %d bytes at a time, %s. "+
		fmt.Sprintf(k.target.matrix, k.outputs)+" "+
		"The %d coefficients of the shape are read %s. %s",
		k.name, k.inputs, k.outputs, tailBytesText, k.bytes(), k.target.phrase,
		k.inputs*k.outputs, k.coefPlace(), maskedLeftText)
}

// tailBytesText names the bytes a masked kernel works on, in the comments of the kernels of both
// families.
const tailBytesText = "the bytes a call leaves below one whole iteration of the kernel of the shape"

// maskedLeftText says what a masked kernel leaves alone.
const maskedLeftText = "Every data vector is loaded and stored through a mask built from n, so the kernel " +
	"reads and writes no byte at or above start+n."

// coefPlace names the place of the block loop where the body of k reads its coefficients.
func (k *kernel) coefPlace() string {
	if k.hoist {
		return "before the block loop"
	}
	return "inside the block loop"
}

// leftText says which bytes of out a kernel that is not masked leaves as they were.
func (k *kernel) leftText() string {
	return fmt.Sprintf("The bytes of out from start+(n>>%d)<<%d on are left as they were.",
		k.shift(), k.shift())
}

// wrap splits the words of text into lines of at most width columns, breaking between words.
func wrap(text string, width int) []string {
	var lines []string
	line := ""
	for _, word := range strings.Fields(text) {
		if line != "" && len(line)+1+len(word) > width {
			lines = append(lines, line)
			line = word
			continue
		}
		if line == "" {
			line = word
		} else {
			line += " " + word
		}
	}
	if line != "" {
		lines = append(lines, line)
	}
	return lines
}

// kernelTargets are the targets the table of kernels holds kernels for, in the order the files of
// their targets are written. The lower command writes the kernels of all targets of one
// architecture into the one pair of files that names that architecture.
var kernelTargets = []*target{gfni512, gfni256, neon, neonNoSHA3}

// kernelShapes are the shapes the kernel table holds for each target: the counts of inputs and
// outputs of the sets a storage server with 4 parity shards runs, which is 4 to 12 drives, of the
// reconstruct of 12 shards with one to three lost, of the reconstruct of a server with 4 to 11 data
// shards and one to three lost, and of the encode of the sets with 2 or 3 parity shards and of the
// 8+8 set. A shape serves an encode and a reconstruct of the same width alike. A shape is only here
// where a kernel of it beats what the package otherwise runs on a machine of its target: the GFNI
// target has no narrow shapes, whose one kernel per call leaves nothing for a generated kernel to
// take, and no 14x3 and no 8x8, whose widest iteration is worth less than ten percent on the Xeon.
// The NEON target has them all, because its kernels of the code generation always read ten input
// headers, however few the shape has.
var kernelShapes = map[*target][]shapeDim{
	gfni512: {
		{4, 4}, {5, 4}, {6, 4}, {7, 4}, {8, 4}, {9, 4}, {10, 4}, {11, 4}, {12, 4},
		{12, 1}, {12, 2}, {12, 3},
		{11, 1}, {11, 2}, {13, 2}, {14, 2},
		{11, 3}, {13, 3},
	},
	// The 256-bit GFNI target has the three shapes whose kernel a machine that stops at 256-bit
	// vectors measurably gains from: the widest encode shape of the storage layout and the two
	// narrow ones the package otherwise runs with a pair of code generation kernels.
	gfni256: {
		{4, 4}, {10, 4}, {12, 4},
	},
	neon: {
		{4, 4}, {5, 4}, {6, 4}, {7, 4}, {8, 4}, {9, 4}, {11, 4}, {12, 4},
		{12, 1}, {12, 2}, {12, 3},
		{4, 1}, {5, 1}, {6, 1}, {7, 1}, {8, 1}, {9, 1}, {10, 1}, {11, 1},
		{4, 2}, {5, 2}, {6, 2}, {7, 2}, {8, 2}, {9, 2}, {10, 2},
		{4, 3}, {5, 3}, {6, 3}, {7, 3}, {8, 3}, {9, 3}, {10, 3},
		{2, 2}, {3, 2}, {11, 2}, {13, 2}, {14, 2},
		{2, 3}, {3, 3}, {11, 3}, {13, 3}, {14, 3},
		{8, 8},
	},
}

// kernelKnobs pins the settings of the two knobs generated for a shape of a target, which keeps a
// shape to the variants whose machine code it can pay for: the widest iteration of a shape costs
// the target's data vectors of registers and about one instruction per coefficient and data vector.
// The two that are kept are the fastest of the shape on one of the machines of the target and the
// next of them, which is the one to fall back on when the other measures worse on a later CPU.
// A shape that kernelShapes holds and this map does not name keeps what searchKnobs returns.
var kernelKnobs = map[*target]map[shapeDim][]searchKnob{
	gfni512: {
		// A shape with two or three outputs spends most of its loop on the loads of the inputs and
		// on the loop itself, so the widest iteration pays for itself and the narrow one does not.
		{11, 1}: {{vectors: 2, hoist: true}},
		{11, 2}: {{vectors: 2, hoist: true}, {vectors: 2}},
		{13, 2}: {{vectors: 2, hoist: true}, {vectors: 2}},
		{14, 2}: {{vectors: 2, hoist: true}, {vectors: 2}},
		{11, 3}: {{vectors: 2, hoist: true}, {vectors: 2}},
		{13, 3}: {{vectors: 2, hoist: true}, {vectors: 2}},
	},
	gfni256: {
		// A coefficient of this target is one 32-byte vector and the machine has 16 of them, so
		// the reads of the wide shapes go inside the loop, where each of them is used before the
		// register is needed again.
		{4, 4}:  {{vectors: 1, hoist: true}, {vectors: 1}, {vectors: 2}},
		{10, 4}: {{vectors: 2}, {vectors: 4}},
		{12, 4}: {{vectors: 2}, {vectors: 4}},
	},
	neon: {
		// The rebuild of a server of 4 to 11 data shards with one to three shards lost runs one
		// setting each: the one that ran fastest on the Cortex-X925.
		{4, 1}:  {{vectors: 2}},
		{4, 2}:  {{vectors: 2, hoist: true}},
		{4, 3}:  {{vectors: 2, hoist: true}},
		{5, 1}:  {{vectors: 2, hoist: true}},
		{5, 2}:  {{vectors: 2, hoist: true}},
		{5, 3}:  {{vectors: 2, hoist: true}},
		{6, 1}:  {{vectors: 2, hoist: true}},
		{6, 2}:  {{vectors: 2, hoist: true}},
		{6, 3}:  {{vectors: 1, hoist: true}},
		{7, 1}:  {{vectors: 2, hoist: true}},
		{7, 2}:  {{vectors: 2, hoist: true}},
		{7, 3}:  {{vectors: 1, hoist: true}},
		{8, 1}:  {{vectors: 1, hoist: true}},
		{8, 2}:  {{vectors: 1, hoist: true}},
		{8, 3}:  {{vectors: 1, hoist: true}},
		{9, 1}:  {{vectors: 2, hoist: true}},
		{9, 2}:  {{vectors: 2, hoist: true}},
		{9, 3}:  {{vectors: 1, hoist: true}},
		{10, 1}: {{vectors: 2, hoist: true}},
		{10, 2}: {{vectors: 2, hoist: true}},
		{10, 3}: {{vectors: 1, hoist: true}},
		{11, 1}: {{vectors: 1, hoist: true}},
		{2, 2}:  {{vectors: 1, hoist: true}, {vectors: 2}},
		{3, 2}:  {{vectors: 1, hoist: true}, {vectors: 2}},
		{11, 2}: {{vectors: 1, hoist: true}, {vectors: 2}},
		{13, 2}: {{vectors: 1, hoist: true}, {vectors: 2}},
		{14, 2}: {{vectors: 1, hoist: true}, {vectors: 2}},
		{2, 3}:  {{vectors: 1, hoist: true}, {vectors: 2}},
		{3, 3}:  {{vectors: 1, hoist: true}, {vectors: 2}},
		// The tables of these shapes need more vector registers than the core has, so the reads go
		// inside the loop, where each of them is used before the register is needed again.
		{11, 3}: {{vectors: 1}, {vectors: 2}},
		{13, 3}: {{vectors: 1}, {vectors: 2}},
		{14, 3}: {{vectors: 1}, {vectors: 2}},
		{8, 8}:  {{vectors: 1}, {vectors: 2}},
	},
}

// addShapes are the shapes the generator writes the add form of, beside the shapes of
// kernelShapes: the kernel reads each of its outputs where it writes it and XORs its result into
// the bytes that stood there. Only the shapes of the calls that accumulate into their outputs are
// here: the one data shard at a time of an encoder of four parity shards, which is what EncodeIdx
// does, and the rebuild of one to three shards of a server of 12 data shards, which is what
// DecodeIdx does.
var addShapes = map[*target][]shapeDim{
	gfni512: {
		{1, 4}, {12, 1}, {12, 2}, {12, 3},
	},
	neon: {
		{1, 4}, {12, 1}, {12, 2}, {12, 3},
	},
}

// addKernelKnobs pins the knobs of the add form of a shape, the way kernelKnobs pins those of the
// overwrite form. The 12 input shapes take the setting their overwrite row runs, because the extra
// read of an output costs a vector register beside theirs.
var addKernelKnobs = map[*target]map[shapeDim][]searchKnob{
	gfni512: {
		{1, 4}:  {{vectors: 1, hoist: true}, {vectors: 1}, {vectors: 2, hoist: true}, {vectors: 2}},
		{12, 1}: {{vectors: 2, hoist: true}},
		{12, 2}: {{vectors: 2, hoist: true}},
		{12, 3}: {{vectors: 2}},
	},
	neon: {
		{1, 4}:  {{vectors: 1, hoist: true}, {vectors: 1}, {vectors: 2, hoist: true}, {vectors: 2}},
		{12, 1}: {{vectors: 1, hoist: true}},
		{12, 2}: {{vectors: 1, hoist: true}},
		{12, 3}: {{vectors: 1}},
	},
}

// tailRows are the kernels of the table that have a masked kernel of their own, named by the
// target, the shape and the knobs of the kernel whose tail that kernel writes: the bytes a call of
// the shape leaves below its last whole iteration are enough there that the masked pass measures
// faster than the byte loop the package otherwise runs over them. A kernel that no row names has no
// masked kernel, and the bytes its call leaves go the way the package otherwise goes.
var tailRows = []struct {
	target *target
	shape  shapeDim
	knob   searchKnob
}{
	{gfni512, shapeDim{inputs: 4, outputs: 4}, searchKnob{vectors: 1, hoist: true}},
	{gfni512, shapeDim{inputs: 11, outputs: 4}, searchKnob{vectors: 2}},
	{gfni512, shapeDim{inputs: 12, outputs: 4}, searchKnob{vectors: 2}},
}

// hasTailRow reports whether the kernel of the target, the shape and the knobs has a masked kernel
// of its own. A target without the masked hooks of its file has none for any of its kernels.
func hasTailRow(t *target, sh shapeDim, kn searchKnob) bool {
	if !t.canTail {
		return false
	}
	for _, r := range tailRows {
		if r.target == t && r.shape == sh && r.knob == kn {
			return true
		}
	}
	return false
}

// kernels are the MLIR kernels of this package: every shape of every target with every setting of
// the two knobs that searchKnobs allows for it, or the settings kernelKnobs pins for it, and the
// add forms of the shapes of addShapes and the masked kernel of every shape of tailRows. The 12 input
// kernels of the NEON target have no hoisted
// reads, because the 96 tables of the shape do not fit in 32 vector registers.
var kernels = tableKernels()

// tableKernels returns the kernels of the table in the order they are written: by target, then by
// shape, then by the knobs, the overwrite forms of a target before its add forms, each overwrite kernel
// followed by the masked kernel of its own shape when the table has one.
func tableKernels() []*kernel {
	var ks []*kernel
	for _, t := range kernelTargets {
		s := t
		if t.shapesOf != nil {
			s = t.shapesOf
		}
		ks = append(ks, formKernels(t, kernelShapes[s], kernelKnobs[s], false)...)
		ks = append(ks, formKernels(t, addShapes[s], addKernelKnobs[s], true)...)
	}
	return ks
}

// formKernels returns the kernels of one form of the shapes of a target: the settings of knobs
// pinned for a shape, or those searchKnobs allows for it when none are, and add tells whether the
// kernels XOR their result into their outputs. Each overwrite kernel is followed by its masked
// kernel when tailRows names it.
func formKernels(t *target, shapes []shapeDim, pinned map[shapeDim][]searchKnob, add bool) []*kernel {
	var ks []*kernel
	for _, sh := range shapes {
		knobs, hasPinned := pinned[sh]
		if !hasPinned {
			knobs = searchKnobs(t, sh.inputs, sh.outputs)
		}
		for _, kn := range knobs {
			k := newFormKernel(t, sh.inputs, sh.outputs, kn.vectors, kn.hoist, "", add)
			ks = append(ks, k)
			if !add && hasTailRow(t, sh, kn) {
				ks = append(ks, tailKernel(k))
			}
		}
	}
	return ks
}

// files returns the generated files of the target: the assembly its kernels go into and the Go
// declarations of their glue.
func (t *target) files() []string {
	return genFiles("galois_gf256", t.goarch)
}

// genPair is the pair of generated files of one architecture and the buffers the kernels of every
// target of that architecture are appended to. Targets of one architecture that write the same pair
// put their kernels beside each other, such as the AVX-512 and the 256-bit GFNI targets, which hold
// kernels of the same shapes.
type genPair struct {
	files   []string
	s, decl bytes.Buffer
}

// genPairs are the pairs of generated files a run writes, in the order the run first asked for them.
type genPairs struct {
	byFile map[string]*genPair
	order  []*genPair
}

// pair returns the pair named by files. A pair the run has not asked for yet starts with the head of
// a generated file in each buffer, and fresh is true for it.
func (g *genPairs) pair(files []string) (p *genPair, fresh bool) {
	if p, ok := g.byFile[files[0]]; ok {
		return p, false
	}
	p = &genPair{files: files}
	p.s.WriteString(fileHead(generator, buildLine) + asmHead)
	p.decl.WriteString(fileHead(generator, buildLine) + goHead)
	if g.byFile == nil {
		g.byFile = map[string]*genPair{}
	}
	g.byFile[files[0]] = p
	g.order = append(g.order, p)
	return p, true
}

// write writes every pair into dir and returns the names of the files, in the order of the pairs.
func (g *genPairs) write(dir string) ([]string, error) {
	var names []string
	for _, p := range g.order {
		if err := writePair(dir, p.files, &p.s, &p.decl); err != nil {
			return nil, err
		}
		names = append(names, p.files...)
	}
	return names, nil
}

// genFiles returns the pair of generated files of stem for goarch: the assembly of the kernels and
// the Go declarations of their glue, in that order.
func genFiles(stem, goarch string) []string {
	return []string{stem + "_" + goarch + ".s", stem + "_" + goarch + ".go"}
}

// The fronts of the generated files after fileHead: the assembly includes the flags of TEXT, and
// the Go file names the package.
const (
	asmHead = "#include \"textflag.h\"\n"
	goHead  = "package reedsolomon\n"
)

// fileHead is the front of every generated file: the line that says which command wrote it, the
// header of the package, and the build constraint build.
func fileHead(generator, build string) string {
	return fmt.Sprintf("// Code generated by command: %s. DO NOT EDIT.\n\n%s\n//go:build %s\n\n", generator, license, build)
}

// writePair writes the assembly s and the Go declarations decl into dir under the two names of
// files, the assembly first.
func writePair(dir string, files []string, s, decl *bytes.Buffer) error {
	for i, out := range []*bytes.Buffer{s, decl} {
		if err := os.WriteFile(filepath.Join(dir, files[i]), out.Bytes(), 0o644); err != nil {
			return err
		}
	}
	return nil
}

// arm reports whether the target is a 64-bit Arm one, whose kernel bytes hold the machine code of
// the Arm procedure call standard and whose glue follows it.
func (t *target) arm() bool { return t.goarch == "arm64" }

// toolFlags returns the flags opt and llc share for the kernel: the target, the scheduling model
// the CPU is timed on, and the features the kernel uses, among them the registers of the Go runtime
// that the register allocator must keep away from. The model of the kernel takes the place of the
// one of its target, which is how the search lowers one target on several CPUs.
func (t *target) toolFlags(k *kernel) []string {
	mcpu := t.mcpu
	if k.mcpu != "" {
		mcpu = k.mcpu
	}
	flags := []string{
		"-mtriple=" + t.triple,
		"-mcpu=" + mcpu,
		"-mattr=" + strings.Join(t.attrs, ","),
	}
	if t.intel {
		flags = append(flags, "-x86-asm-syntax=intel")
	}
	return flags
}

// buildLine is the build constraint of the generated files, the line of galois_gen_amd64.go.
const buildLine = "!appengine && !noasm && !nogen && !nopshufb && gc"

// license is the header every file of this package starts with.
const license = "// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.\n"

// generator names the command that writes the generated files, in the line Go's tools look for.
const generator = "go run ./gf256/xtask lower"

// kernelPaths are the places a command of the GF(2^8) tooling looks: the LLVM tools, the MLIR
// sources, and the package the kernels go into.
type kernelPaths struct {
	llvm string
	mlir string
	out  string
	nets string
}

// flags returns the flags of the three places, with the defaults the help shows.
func (p *kernelPaths) flags() []flagSpec {
	return []flagSpec{
		{
			name: "llvm", arg: "dir", value: &p.llvm,
			usage: "the directory of the LLVM and MLIR tools, with mlir-opt, mlir-translate, opt, llc, llvm-mc and llvm-objdump (default: the LLVM_BIN environment variable, else PATH)",
		},
		{
			name: "out", arg: "dir", value: &p.out,
			usage: "the directory of the reedsolomon package to work on (default: the package root)",
		},
		{
			name: "mlir", arg: "dir", value: &p.mlir,
			usage: "the directory of the MLIR sources (default: _gen/gf256/mlir of the package root)",
		},
		{
			name: "nets", arg: "dir", value: &p.nets,
			usage: "the directory of the committed XOR networks of the coefficient-bit family (default: _gen/gf256/nets of the package root)",
		},
	}
}

// resolve fills in every place the flags left empty and checks that they are there.
func (p *kernelPaths) resolve() error {
	if p.llvm == "" {
		p.llvm = os.Getenv("LLVM_BIN")
	}
	if p.llvm != "" && !isDir(p.llvm) {
		return fmt.Errorf("the LLVM directory %s is no directory", p.llvm)
	}
	if err := defaultRoot(&p.out); err != nil {
		return err
	}
	if p.mlir == "" {
		dir, err := toolDir("mlir")
		if err != nil {
			return fmt.Errorf("%s: no MLIR sources, name their directory with -mlir: %w",
				filepath.Join("gf256", "mlir"), err)
		}
		p.mlir = dir
	}
	if !isDir(p.mlir) {
		return fmt.Errorf("the MLIR directory %s is no directory", p.mlir)
	}
	if p.nets == "" {
		// The networks belong to the tool, like the MLIR sources do. The directory may be
		// missing altogether, which leaves every shape to the greedy pass.
		nets, err := toolDir(cbitNetsDirName)
		if err != nil {
			return err
		}
		p.nets = nets
	}
	return nil
}

// isDir reports whether name is a directory.
func isDir(name string) bool {
	info, err := os.Stat(name)
	return err == nil && info.IsDir()
}

// toolDir returns the path of name in the gf256 directory of the tool, which holds the MLIR sources
// and the committed networks. An empty name gives the directory itself. The tool runs from _gen,
// which holds that directory, and a call from elsewhere falls back to _gen of the package.
func toolDir(name string) (string, error) {
	if candidate := filepath.Join("gf256", name); isDir(candidate) {
		return candidate, nil
	}
	root, err := packageRoot()
	if err != nil {
		return "", err
	}
	return filepath.Join(root, "_gen", "gf256", name), nil
}

// defaultRoot fills in an empty out with the package root.
func defaultRoot(out *string) error {
	if *out != "" {
		return nil
	}
	root, err := packageRoot()
	if err != nil {
		return err
	}
	*out = root
	return nil
}

// packageRoot returns the directory of the reedsolomon package that holds the kernels, the
// directory that holds go.mod of the module and the _gen directory beside it.
func packageRoot() (string, error) {
	cwd, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for dir := filepath.Clean(cwd); ; {
		if isPackageRoot(dir) {
			return dir, nil
		}
		up := filepath.Dir(dir)
		if up == dir {
			return "", fmt.Errorf("%s: no reedsolomon package found, run xtask from _gen or the package, or name it with -out", cwd)
		}
		dir = up
	}
}

// isPackageRoot reports whether dir holds the go.mod of the reedsolomon module. The carriage
// returns go away first, because a Windows checkout can hold CRLF.
func isPackageRoot(dir string) bool {
	text, err := os.ReadFile(filepath.Join(dir, "go.mod"))
	if err != nil {
		return false
	}
	return strings.Contains(strings.ReplaceAll(string(text), "\r", ""), "module github.com/klauspost/reedsolomon\n")
}

// lowerCmd is the lower command: it writes the machine code of the kernels into the package.
type lowerCmd struct {
	kernelPaths
	check bool
}

func (c *lowerCmd) name() string { return "lower" }

func (c *lowerCmd) summary() string {
	return "lower the MLIR kernels into the Go assembly of the package"
}

func (c *lowerCmd) detail() string {
	return "mlir-opt, mlir-translate, opt and llc turn each kernel into a listing, llvm-mc\n" +
		"assembles its body and its constant pool, and the bytes go into byte-holding lines of\n" +
		"the assembly file of its target, each commented with the instruction it holds. The glue\n" +
		"of the kernel, which loads the Go arguments into the registers of the calling convention\n" +
		"of the target, is written into the same file, and its declaration into the Go file of it.\n" +
		"Two runs write the same bytes."
}

func (c *lowerCmd) flags() []flagSpec {
	return append(c.kernelPaths.flags(), flagSpec{
		name:  "check",
		value: &c.check,
		usage: "lower into a temporary directory and fail, naming each file that differs, when the committed files are not what this lowering writes",
	})
}

// defaults leaves every flag of lower empty: the places the command looks in are filled in by
// resolve once the flags are read.
func (c *lowerCmd) defaults() {}

func (c *lowerCmd) run(x *xtask, args []string) error {
	if len(args) > 0 {
		return fmt.Errorf("lower takes no arguments, not %s", strings.Join(args, " "))
	}
	if err := c.resolve(); err != nil {
		return err
	}
	if c.check {
		log, err := c.checkCommitted(x)
		if err != nil {
			return err
		}
		x.step("lower -check: %s", log)
		return nil
	}
	names, err := c.lower(x, c.out)
	if err != nil {
		return err
	}
	x.step("wrote %s: %d kernels", strings.Join(names, ", "), len(kernels))
	return nil
}

// lower writes the generated files of every kernel of every target into dir and returns their
// names. The two files of a target hold the kernels of that target, and of every further target
// that writes the same pair of them.
func (c *lowerCmd) lower(x *xtask, dir string) ([]string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	tmp, err := os.MkdirTemp("", "xtask-lower")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)

	d := &lowering{llvm: llvm{dir: c.llvm}, mlir: c.mlir, tmp: tmp}
	var pairs genPairs
	for _, t := range kernelTargets {
		a, _ := pairs.pair(t.files())
		for _, k := range kernels {
			if k.target != t {
				continue
			}
			if !c.check {
				// A check only wants to hear whether the files match, so the kernel it
				// lowered is named when the run writes them.
				x.step("%s from %s: %dx%d, U=%s", k.name, k.target.file,
					k.inputs, k.outputs, k.impl())
			}
			if _, err := d.gen(&a.s, &a.decl, k); err != nil {
				return nil, fmt.Errorf("%s: %w", k.name, err)
			}
		}
	}
	names, err := pairs.write(dir)
	if err != nil {
		return nil, err
	}
	// The coefficient-bit kernels follow, into files of their own.
	cnames, err := lowerCbit(d, x, dir, c.nets, c.check)
	if err != nil {
		return nil, err
	}
	return append(names, cnames...), nil
}

// checkCommitted lowers into a temporary directory and returns the line of the status for a run
// that passed. It fails when a file of the package differs from it, naming each file that differs.
// The carriage returns go away before the comparison, because a Windows checkout can hold CRLF
// where the tool wrote LF.
func (c *lowerCmd) checkCommitted(x *xtask) (string, error) {
	tmp, err := os.MkdirTemp("", "xtask-check")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)

	names, err := c.lower(x, tmp)
	if err != nil {
		return "", err
	}
	var differing []string
	for _, name := range names {
		got, err := os.ReadFile(filepath.Join(tmp, name))
		if err != nil {
			return "", err
		}
		want, err := os.ReadFile(filepath.Join(c.out, name))
		switch {
		case os.IsNotExist(err):
			differing = append(differing, filepath.Join(c.out, name)+" is missing from the package")
			continue
		case err != nil:
			return "", err
		}
		if !bytes.Equal(bytes.ReplaceAll(got, []byte("\r"), nil), bytes.ReplaceAll(want, []byte("\r"), nil)) {
			differing = append(differing, filepath.Join(c.out, name)+" differs from the lowering")
		}
	}
	if len(differing) > 0 {
		for _, d := range differing {
			x.failf("%s", d)
		}
		return "", fmt.Errorf("run xtask lower: %d of the %d generated files of %s differ from the lowering",
			len(differing), len(names), c.out)
	}
	return fmt.Sprintf("%d generated files of %s match the lowering", len(names), c.out), nil
}

// lowering is one run of the lowering steps: where the tools and the MLIR sources are, and the
// temporary directory the steps of a kernel write to.
type lowering struct {
	llvm llvm
	mlir string
	tmp  string
}

// gen appends the kernel bytes and the glue of k to s, and its Go declaration to decl. It returns
// the listing llc wrote for k, which is what the search command models with llvm-mca.
func (d *lowering) gen(s, decl *bytes.Buffer, k *kernel) (string, error) {
	text, err := d.kernelText(k)
	if err != nil {
		return "", err
	}
	llvm, err := d.llvm.tool("mlir-opt", append(append([]string{}, passes...), "-", "-o", "-"), text)
	if err != nil {
		return "", fmt.Errorf("mlir-opt: %w", err)
	}
	if err := checkStraightLine(llvm, k.name); err != nil {
		return "", err
	}
	ir, err := d.llvm.tool("mlir-translate", []string{"--mlir-to-llvmir", "-", "-o", "-"}, llvm)
	if err != nil {
		return "", fmt.Errorf("mlir-translate: %w", err)
	}
	opt := append([]string{"-O3", "-force-attribute=noredzone"}, k.target.toolFlags(k)...)
	ir, err = d.llvm.tool("opt", append(append(opt, "-"), "-o", "-"), ir)
	if err != nil {
		return "", fmt.Errorf("opt: %w", err)
	}
	llc := append([]string{"-O3", "-asm-verbose=false"}, k.target.toolFlags(k)...)
	listing, err := d.llvm.tool("llc", append(append(llc, "-"), "-o", "-"), ir)
	if err != nil {
		return "", fmt.Errorf("llc: %w", err)
	}
	body, err := extract(string(listing), k.name)
	if err != nil {
		return "", err
	}
	stem := filepath.Join(d.tmp, k.name)
	full, codeLen, err := d.llvm.assembleText(body, stem, k.target)
	if err != nil {
		return "", err
	}
	if codeLen > len(full) {
		return "", fmt.Errorf("the code of %d bytes is longer than the %d byte listing", codeLen, len(full))
	}
	depth, err := k.target.maxStack(body)
	if err != nil {
		return "", err
	}
	obj, err := d.llvm.disassemble(stem+".o", k.target)
	if err != nil {
		return "", err
	}
	if err := k.target.checkRegisters(obj); err != nil {
		return "", err
	}

	fmt.Fprintf(s, "\n// The machine code llc wrote for %s of %s: %d bytes of code and %d\n",
		k.name, k.target.file, codeLen, len(full)-codeLen)
	fmt.Fprintf(s, "// of constant pool, %s and %d bytes of stack below the pointer it is entered with.\n",
		k.target.entry, depth)
	fmt.Fprintf(s, "TEXT ·%sKernel(SB), NOSPLIT|NOFRAME, $0-0\n", k.name)
	emitBytes(s, full[:codeLen], obj, k.target)
	if len(full) > codeLen {
		fmt.Fprintf(s, "\n// The constant pool the kernel reads by loads relative to the instruction pointer.\n")
		emitBytes(s, full[codeLen:], nil, k.target)
	}

	frame, spare := k.target.framePlan(depth)
	fmt.Fprintf(s, "\n// func %s\n", k.sig)
	if spare > 0 {
		fmt.Fprintf(s, "// The frame holds the %d bytes of stack the kernel reaches below the pointer it is\n", depth)
		fmt.Fprintf(s, "// entered with. The glue moves the pointer up %d bytes before the call, so that\n", spare)
		fmt.Fprintf(s, "// all of that stack is inside the frame, and %d more is there for the register\n", frameMargin)
		fmt.Fprintf(s, "// save of the prologue and the alignment.\n")
	} else {
		fmt.Fprintf(s, "// The frame holds the %d bytes of stack the kernel reaches, plus %d more for the\n", depth, frameMargin)
		fmt.Fprintf(s, "// return address of the call, the register save of the prologue and the alignment.\n")
	}
	fmt.Fprintf(s, "TEXT ·%s(SB), $%d-%d\n", k.name, frame, argSize(k))
	fmt.Fprint(s, k.target.glue(k, spare))

	fmt.Fprintf(decl, "\n// %s\n", strings.Join(k.doc, "\n// "))
	fmt.Fprint(decl, "//\n//go:noescape\nfunc "+k.sig+"\n")
	return string(listing), nil
}

// frameMargin is the stack the glue itself reaches below the frame it declares: the return
// address of the call to the kernel, the register save of the Go assembly prologue, and the
// alignment of the stack before the call.
const frameMargin = 128

// frameUnit is the alignment of the frame the glue declares.
const frameUnit = 16

// framePlan returns the frame the glue of a kernel that reaches depth declares and the number of
// bytes the glue moves the stack pointer up before it calls the kernel.
//
// A kernel of the arm64 target opens a frame of its own below the pointer it is entered with, with
// pre-index stores and a sub of the pointer, and gives it back before it returns. What Go reserves
// against the stack bound is the frame of the glue, down to the pointer its prologue leaves, and the
// prologue saves the frame record right there. So the glue moves the pointer up into its own frame
// before the call and back down after it: the stack the kernel works in is then inside the frame
// that was checked, and the frame record at the bottom of that frame is out of the way of it.
func (t *target) framePlan(depth int) (frame, spare int) {
	if !t.arm() {
		return alignUp(frameMargin+depth, frameUnit), 0
	}
	spare = alignUp(depth+frameUnit, frameUnit)
	if depth == 0 {
		spare = 0
	}
	return alignUp(spare+depth+frameMargin, frameUnit), spare
}

// argSize returns the size of the argument frame of k, the top of its last argument.
func argSize(k *kernel) int {
	size := 0
	for _, a := range kernelArgs {
		if a.off+8 > size {
			size = a.off + 8
		}
	}
	return size
}

// glue returns the body of the glue function of k, whose TEXT line is already written with the
// frame that holds the stack of the kernel. The glue loads the Go arguments into the registers the
// calling convention of the target hands them in and calls the kernel bytes.
func (t *target) glue(k *kernel, spare int) string {
	if t.arm() {
		return t.arm64Glue(k, spare)
	}
	return t.amd64Glue(k)
}

// amd64Glue returns the body of the glue function of k, which follows the System V convention.
func (t *target) amd64Glue(k *kernel) string {
	var b strings.Builder
	for i, a := range kernelArgs {
		fmt.Fprintf(&b, "\tMOVQ\t%s+%d(FP), %s\n", a.name, a.off, t.regs[i])
	}
	// The kernels align nothing themselves, and BP is inside none of them, so it holds the
	// stack pointer across the call.
	b.WriteString("\tMOVQ\tSP, BP\n\tANDQ\t$-16, SP\n")
	fmt.Fprintf(&b, "\tCALL\t·%sKernel(SB)\n", k.name)
	b.WriteString("\tMOVQ\tBP, SP\n\tRET\n")
	return b.String()
}

func alignUp(n, unit int) int { return (n + unit - 1) / unit * unit }

// commonFile and bodyFile are the two MLIR files every kernel is built from, beside the file of
// its target: the names the kernels share, and the body they share.
const (
	commonFile = "common.mlir"
	bodyFile   = "body.mlir"
)

// kernelText returns the MLIR of one kernel: the names the kernels share, the hooks of its target,
// and the body with the name, the shape and the knobs of the kernel written into its marked lines.
func (d *lowering) kernelText(k *kernel) ([]byte, error) {
	var text []byte
	for _, name := range []string{commonFile, k.target.file, bodyFile} {
		var bs []byte
		var err error
		if name == bodyFile && k.body != nil {
			bs = k.body
		} else {
			bs, err = os.ReadFile(filepath.Join(d.mlir, name))
		}
		if err != nil {
			return nil, err
		}
		if name == bodyFile {
			s, err := k.substitute(string(bs))
			if err != nil {
				return nil, err
			}
			bs = []byte(s)
		}
		text = append(text, bs...)
	}
	return text, nil
}

// marker starts the comment that names a line of the body the lower command rewrites.
const marker = "// gf256:"

// substitute returns the text of the body with the name, the shape and the knobs of k written into
// the lines whose last comment names a marker. The body is whole MLIR as it stands, and a marker
// the command does not know fails the run, so the body cannot ask for a knob the table of kernels
// does not carry.
func (k *kernel) substitute(text string) (string, error) {
	// The carriage returns go away first, because a Windows checkout holds the lines of the body
	// with one at their end, and the name of a marker is read to the end of its line.
	lines := strings.Split(strings.ReplaceAll(text, "\r", ""), "\n")
	for i, line := range lines {
		if strings.HasPrefix(strings.TrimSpace(line), "//") {
			continue
		}
		code, mark, ok := strings.Cut(line, marker)
		if !ok {
			continue
		}
		indent := code[:len(code)-len(strings.TrimLeft(code, " \t"))]
		// The carriage return of a Windows checkout belongs to the line ending, not the marker.
		mark = strings.TrimRight(mark, " \t\r")
		if mark == "" || strings.ContainsAny(mark, " \t") {
			return "", fmt.Errorf("%s: the marker of %q names nothing", k.name, line)
		}
		one, err := k.marked(strings.TrimRight(code[len(indent):], " \t"), mark)
		if err != nil {
			return "", err
		}
		lines[i] = indent + one + " " + marker + mark
	}
	return strings.Join(lines, "\n"), nil
}

// marked returns the code of a marked line of the body, without its comment, as k wants it. The
// line keeps its own text and only the number or the name the marker stands for goes in, so the
// body stays the one place its loops and its constants are written.
func (k *kernel) marked(code, mark string) (string, error) {
	switch mark {
	case "name":
		return replaceName(code, k.name)
	case "vec":
		return fmt.Sprintf("!vec = vector<%d x i8>", k.target.width), nil
	case "coef":
		return "!coef = vector<" + k.target.coefShape + ">", nil
	case "acc":
		return fmt.Sprintf("!acc = vector<%d x %d x %d x i8>",
			k.outputs, k.vectors, k.target.width), nil
	case "data":
		return fmt.Sprintf("!data = vector<%d x %d x i8>", k.vectors, k.target.width), nil
	case "coefs":
		return fmt.Sprintf("!coefs = vector<%d x %d x %s>",
			k.inputs, k.outputs, k.target.coefShape), nil
	case "cB":
		return replaceAfter(code, "arith.constant ", k.bytes())
	case "cW":
		return replaceAfter(code, "arith.constant ", k.target.width)
	case "cO":
		return replaceAfter(code, "arith.constant ", k.outputs)
	case "cH":
		hoist := 0
		if k.hoist {
			hoist = 1
		}
		return replaceAfter(code, "arith.constant ", hoist)
	case "cX":
		into := 0
		if k.add {
			into = 1
		}
		return replaceAfter(code, "arith.constant ", into)
	case "forI":
		return replaceAfter(code, " to ", k.inputs)
	case "forO":
		return replaceAfter(code, " to ", k.outputs)
	case "forU":
		return replaceAfter(code, " to ", k.vectors)
	case "blocks":
		if !k.masked {
			return code, nil
		}
		// The last data vector of a masked kernel holds only the bytes the call leaves, so its
		// loop runs over every data vector those bytes reach into, not over the whole iterations
		// of the call.
		return "%blocks = func.call @tailblocks(%n, %cB) : (index, index) -> index", nil
	case "loadv":
		if !k.masked {
			return code, nil
		}
		return maskedCall(code, "@loadv(", "@loadvm(")
	case "storev":
		if !k.masked {
			return code, nil
		}
		return maskedCall(code, "@storev(", "@storevm(")
	}
	return "", fmt.Errorf("%s: the marker gf256:%q names no knob of the table", k.name, mark)
}

// maskedCall returns the line that calls the masked hook masked in place of the hook hook, with %n
// as one more operand: the bytes of the call, which the hook compares with the offset of the line
// to build the mask of the bytes that are left of it. The line has to be the call of the hook the
// body writes, so a body whose access changed fails the run instead of lowering a kernel that
// reads the whole of a shard.
func maskedCall(line, hook, masked string) (string, error) {
	operands, types, ok := strings.Cut(line, " : (")
	if !ok || !strings.HasSuffix(operands, ")") {
		return "", fmt.Errorf("%q is no call of %s of the body", line, hook)
	}
	if !strings.Contains(operands, "func.call "+hook) {
		return "", fmt.Errorf("%q holds no call of %s", line, hook)
	}
	operands = strings.Replace(operands, "func.call "+hook, "func.call "+masked, 1)
	operands = operands[:len(operands)-1] + ", %n)"
	at := strings.Index(types, ")")
	if at < 0 {
		return "", fmt.Errorf("%q holds no type list of a call of %s", line, hook)
	}
	types = types[:at] + ", index" + types[at:]
	return operands + " : (" + types, nil
}

// replaceName returns the line that defines a function with the name of that function set to name.
func replaceName(line, name string) (string, error) {
	at := strings.Index(line, "@")
	if at < 0 {
		return "", fmt.Errorf("no function name in %q", line)
	}
	rest := line[at+1:]
	end := strings.IndexAny(rest, "( \t")
	if end < 0 {
		return "", fmt.Errorf("the function name of %q reaches the end of the line", line)
	}
	return line[:at+1] + name + rest[end:], nil
}

// replaceAfter returns the line with the digits that follow anchor set to value. A missing anchor
// or a missing number is an error, so a marked line whose shape changed fails the run instead of
// writing a kernel with the wrong constant in it.
func replaceAfter(line, anchor string, value int) (string, error) {
	at := strings.Index(line, anchor)
	if at < 0 {
		return "", fmt.Errorf("no %q in %q", anchor, line)
	}
	rest := line[at+len(anchor):]
	n := 0
	for n < len(rest) && rest[n] >= '0' && rest[n] <= '9' {
		n++
	}
	if n == 0 {
		return "", fmt.Errorf("no digits after %q in %q", anchor, line)
	}
	return line[:at+len(anchor)] + strconv.Itoa(value) + rest[n:], nil
}

// bodyOps are the operations of the dialects the body is written in that must not survive the
// lowering: the constant loops are there to be unrolled away, and a call to a helper function that
// outlived inlining would leave the kernel reaching outside its own bytes.
var bodyOps = []string{"affine.for", "affine.yield", "scf.for", "scf.yield", "func.call"}

// checkStraightLine fails when the lowering left a loop of the body or a call to one of its helpers
// in the kernel: the block loop must hold straight-line code, the way the kernels written by hand
// do, and the kernel bytes can hold no call outside themselves.
func checkStraightLine(llvm []byte, name string) error {
	for _, line := range strings.Split(string(llvm), "\n") {
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "%") {
			if i := strings.Index(t, "= "); i >= 0 {
				t = t[i+2:]
			}
		}
		for _, op := range bodyOps {
			if !strings.HasPrefix(t, op) || len(t) == len(op) {
				continue
			}
			if strings.ContainsAny(t[len(op):len(op)+1], " {(") {
				return fmt.Errorf("%s: %s survived the lowering: %s", name, op, strings.TrimSpace(line))
			}
		}
	}
	return nil
}
