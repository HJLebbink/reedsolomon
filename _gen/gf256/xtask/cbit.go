// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The coefficient-bit kernels: the encode kernels of the default matrix of a shape, written from
// the bits of the coefficients of that matrix instead of of one affine transform per coefficient.
//
// Every coefficient of the matrix is the sum of the powers of two that its bits name, with 2 the
// field element x of GF(2^8). Multiplying an input by a coefficient therefore gathers into one
// XOR sum per bit of the coefficient: y[i][k] is the XOR of the inputs whose coefficient in output
// i has bit k set, and
//
//	out[i] = 2^0 * y[i][0] XOR 2^1 * y[i][1] XOR ... XOR 2^7 * y[i][7].
//
// Horner's rule folds that sum into eight steps that only ever multiply by 2:
//
//	h[i][7] = y[i][7]
//	h[i][k] = y[i][k] XOR 2*h[i][k+1]   for k = 6 down to 0
//	out[i]  = h[i][0]
//
// A multiply by 2 is the only multiplication the rule needs, and the target of a family says how
// it is written: on GFNI one affine transform with the bit matrix of 2, on NEON an arithmetic shift
// for the top bit, a mask of the reduction polynomial and an add of the byte to itself. Every other
// step of the rule is an XOR, which LLVM folds into vpternlogq and eor3 where it can. The work the
// outputs share is done once: an XOR sum several (i, k) ask for is built once, the sums of the
// distinct rows come from Paar's greedy common-pair elimination, and h[i][k] equals h[i'][k]
// whenever y[i][m] equals y[i'][m] for every m at or above k, so the multiply by 2 under a shared
// prefix is one instruction for all of the outputs that share it.
//
// The lower command writes these kernels with the steps of the other kernels, one pair of files per
// target of the family: galois_gf256cbit_amd64.s and galois_gf256cbit_amd64.go beside the files of
// the kernel table, and the arm64 pair for the NEON target. It builds the matrix of the shape
// itself over GF(2^8), so that it still runs when the generated files of the package are broken.

package main

import (
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// cbitOutputs is the parity count of every shape of the coefficient-bit family: the four parity
// shards of the 16 drive layout of the plan, which every shape of the family has.
const cbitOutputs = 4

// cbitShape is one shape of the coefficient-bit family: the count of data shards, the beta of every
// output that the Horner rule of its kernels folds the levels with, the part of a kernel name that
// tells two representations of one shape apart, and the settings of the U knob to generate for each
// target.
//
// The coefficients of a shape are those of the default encode matrix, which no kernel reads, and the
// beta per output only says how the kernel reaches them: every output writes the same bytes whoever
// its beta is.
type cbitShape struct {
	inputs int
	betas  [cbitOutputs]byte

	// tag stands behind cbit in the name of a kernel of the shape. The empty tag is the plain
	// name, which a shape uses while it holds no second representation.
	tag string

	// uGFNI, uGFNI256, uNEON, uAVX2 and uAVX512BW are the settings of the U knob to generate for the
	// target, and a nil list leaves the shape to the other targets.
	uGFNI, uGFNI256, uNEON, uAVX2, uAVX512BW []int

	// tailGFNI asks for the masked kernel of the bytes a call of the shape leaves below its last
	// whole iteration, which only the target with the masked hooks of them can write.
	tailGFNI bool
}

// cbitShapes are the shapes the generator writes kernels for. The beta of an output is the one the
// basis study of the default matrix gives the fewest operations, and the powers of two stand beside
// it at 12x4, where both are generated so that the timing decides between them. The counts of the
// network of every shape are what the study counted for the same representation, which
// TestCbitCounts checks.
var cbitShapes = []cbitShape{
	{inputs: 5, betas: [4]byte{7, 8, 14, 216}, uGFNI: []int{2}},
	{inputs: 6, betas: [4]byte{2, 2, 156, 156}, uGFNI: []int{2}},
	{inputs: 7, betas: [4]byte{216, 216, 216, 216}, uGFNI: []int{2}},
	{inputs: 8, betas: [4]byte{38, 38, 38, 38}, uGFNI: []int{2}},
	{inputs: 9, betas: [4]byte{154, 33, 242, 172}, uGFNI: []int{2}},
	{inputs: 10, betas: [4]byte{130, 130, 130, 130}, uGFNI: []int{2}, uGFNI256: []int{2, 4}},
	{inputs: 11, betas: [4]byte{242, 242, 242, 242}, uGFNI: []int{2}, tailGFNI: true},
	{inputs: 12, betas: [4]byte{2, 2, 2, 2}, uGFNI: []int{1, 2}, uGFNI256: []int{1, 2, 4}, uNEON: []int{1, 2, 4}, uAVX2: []int{1, 2, 4}, uAVX512BW: []int{1, 2, 4}},
	{inputs: 12, betas: [4]byte{145, 145, 145, 145}, tag: "145", uGFNI: []int{2}, tailGFNI: true},
}

// powersOf2 reports whether every output folds its levels with 2, which is the only multiply the
// arithmetic form of the hook knows.
func (s cbitShape) powersOf2() bool {
	for _, b := range s.betas {
		if b != 2 {
			return false
		}
	}
	return true
}

// singleBeta returns the beta every output shares, when one beta serves the whole shape.
func (s cbitShape) singleBeta() (byte, bool) {
	for _, b := range s.betas[1:] {
		if b != s.betas[0] {
			return 0, false
		}
	}
	return s.betas[0], true
}

// coef returns the coefficients of the shape: the parity rows of its default encode matrix.
func (s cbitShape) coef() [][]byte { return gfEncodeMatrix(s.inputs, cbitOutputs) }

// betaSlice returns a copy of the betas of the outputs as a slice, which the builders of a network
// take and may keep.
func (s cbitShape) betaSlice() []byte { return slices.Clone(s.betas[:]) }

// betasLine returns the beta of every output as one line of the comment of a kernel.
func (s cbitShape) betasLine() string {
	parts := make([]string, len(s.betas))
	for i, b := range s.betas {
		parts[i] = strconv.Itoa(int(b))
	}
	return strings.Join(parts, ", ")
}

// levels names the eight XOR sums an output folds together, in the comment of a kernel.
func (s cbitShape) levels() string {
	if s.powersOf2() {
		return "bits of the eight Horner levels"
	}
	if b, ok := s.singleBeta(); ok {
		return fmt.Sprintf("coordinates in the basis of beta %d of the eight Horner levels", b)
	}
	return fmt.Sprintf("coordinates in the bases of betas %s of the eight Horner levels", s.betasLine())
}

// unit names one of the eight XOR sums of an output.
func (s cbitShape) unit() string {
	if s.powersOf2() {
		return "bit"
	}
	return "coordinate"
}

// vectors returns the settings of the U knob of the shape for the target, which is the empty list
// when the target generates no kernel of the shape. Both NEON targets read the same list, because
// they lower the same kernels.
func (s cbitShape) vectors(f *cbitFamily) []int {
	switch f.t {
	case gfni512:
		return s.uGFNI
	case gfni256:
		return s.uGFNI256
	case neon, neonNoSHA3:
		return s.uNEON
	case avx2:
		return s.uAVX2
	case avx512bw:
		return s.uAVX512BW
	}
	return nil
}

// xorKinds returns the kinds of XOR of the targets that generate kernels of the shape, binary
// first, which are the kinds of network the shape needs.
func (s cbitShape) xorKinds() []cbitXor {
	var has [2]bool
	for _, f := range cbitFamilies {
		if len(s.variants(f)) > 0 {
			has[f.xor] = true
		}
	}
	var kinds []cbitXor
	for _, k := range []cbitXor{cbitBinary, cbitTernary} {
		if has[k] {
			kinds = append(kinds, k)
		}
	}
	return kinds
}

// cbitVariant is one kernel of a shape of the coefficient-bit family: the setting of the U knob of
// the kernel, or the masked kernel of the bytes a call leaves below its last whole iteration.
type cbitVariant struct {
	vectors int
	tail    bool
}

// variants returns the kernels of the shape for the target: one per setting of the U knob of the
// shape, and the masked kernel of the bytes a call leaves where the shape asks for one and the
// target holds the masked hooks they need.
func (s cbitShape) variants(f *cbitFamily) []cbitVariant {
	fs := s.vectors(f)
	vs := make([]cbitVariant, 0, len(fs)+1)
	for _, u := range fs {
		vs = append(vs, cbitVariant{vectors: u})
	}
	if s.tailGFNI && f.t.canTail {
		// A masked kernel writes the vectors of the target, whatever the kernel whose tail it writes
		// writes.
		vs = append(vs, cbitVariant{vectors: 1, tail: true})
	}
	return vs
}

// name returns the name of the kernel of the shape on the target with vectors data vectors per
// iteration, or, with tail set, of the masked kernel of the bytes a call leaves, which stands
// beside it and writes one data vector at a time.
func (s cbitShape) name(f *cbitFamily, vectors int, tail bool) string {
	tag := "cbit"
	if s.tag != "" {
		tag = "cbit" + s.tag
	}
	knobs := fmt.Sprintf("_u%d", vectors)
	if tail {
		// A masked kernel writes the vectors of the target, so no setting of the U knob is left to
		// tell its name apart from the name of the kernel whose tail it writes.
		tag, knobs = tag+"_tail", ""
	}
	return f.t.kernelName(s.inputs, cbitOutputs, tag+knobs)
}

// cbitStem is the start of the names of the generated files of the coefficient-bit kernels, one
// pair per architecture. The name of a Go file ends in its architecture, so each file of a pair
// holds the cbitMatrix12x4 of its own architecture and the two definitions are never both in one
// build.
const cbitStem = "galois_gf256cbit"

// cbitFamily is one target of the coefficient-bit family: the target, and how the multiply by the
// beta of an output is written for it.
type cbitFamily struct {
	t *target

	// xor is the kind of XOR the target has, which picks the network its kernels are built from.
	xor cbitXor

	// mul2 names the hook that multiplies every byte of a data vector by the beta of an output,
	// and mulArg is the name of the operand it reads beside the vector, empty for the hook that
	// reads none. A hook that reads none is arithmetic and multiplies by 2 alone, so the shape of
	// such a family is the shape of the powers of two.
	mul2   string
	mulArg string

	// phrase names, in the comment of a kernel, the instructions the multiply is made of.
	// step names one such multiply in the sentence of Horner's rule, and mulNoun and tableNoun
	// name the multiplies of the network and of the kernel table.
	phrase, step, mulNoun, tableNoun string
}

// cbitFamilies are the targets the coefficient-bit kernels are written for. The GFNI targets do a
// multiply by a beta as the affine transform by the bit matrix of that beta, the same instruction
// the table kernels use with the matrix of a coefficient, each on the registers of its target. The
// NEON and AVX2 targets do a multiply by 2 as a shift, a mask and an XOR, which needs no table at
// all and therefore knows no other beta. The two GFNI targets and the AVX2 one share one pair of
// files of the amd64 architecture. The two NEON targets share the pair of files of arm64.
var cbitFamilies = []*cbitFamily{
	{
		t:    gfni512,
		xor:  cbitTernary,
		mul2: "@mul", mulArg: "%mb",
		phrase:    "with the AVX-512 GFNI affine transform",
		step:      "an affine transform by 2",
		mulNoun:   "affine transforms",
		tableNoun: "affine transforms",
	},
	// The 256-bit GFNI family is for the x86 CPUs that have GFNI with 256-bit AVX and no AVX-512,
	// where the package otherwise runs the AVX2 kernels below, whose multiply by 2 costs four
	// instructions.
	{
		t:    gfni256,
		xor:  cbitBinary,
		mul2: "@mul", mulArg: "%mb",
		phrase:    "with the GFNI affine transform of a 256-bit register",
		step:      "an affine transform by 2",
		mulNoun:   "affine transforms",
		tableNoun: "affine transforms",
	},
	{
		t:         neon,
		xor:       cbitTernary,
		mul2:      "@mul2",
		phrase:    "with a shift, a mask and an XOR",
		step:      "a shift for the top bit, a mask of the reduction and an XOR",
		mulNoun:   "multiplies by 2",
		tableNoun: "multiplies by a coefficient",
	},
	// The NEON family of the cores without SHA3 does the same multiplies. It joins its sums with
	// binary XORs, because those cores have no ternary XOR.
	{
		t:         neonNoSHA3,
		xor:       cbitBinary,
		mul2:      "@mul2",
		phrase:    "with a shift, a mask and an XOR",
		step:      "a shift for the top bit, a mask of the reduction and an XOR",
		mulNoun:   "multiplies by 2",
		tableNoun: "multiplies by a coefficient",
	},
	// The AVX2 family is for the x86 servers that have AVX2 and neither AVX-512 nor GFNI, where
	// the package otherwise runs the table kernels of two vpshufb lookups per input and output.
	{
		t:         avx2,
		xor:       cbitBinary,
		mul2:      "@mul2",
		phrase:    "with a shift, a mask and an XOR",
		step:      "a shift for the top bit, a mask of the reduction and an XOR",
		mulNoun:   "multiplies by 2",
		tableNoun: "pairs of vpshufb lookups",
	},
	// The AVX-512BW family is for the x86 servers that have AVX-512 and neither form of GFNI, where
	// the doubling of a byte reaches the mask register of a masked XOR instead of an affine
	// transform, and one data vector holds twice the bytes of one of the AVX2 family.
	{
		t:      avx512bw,
		xor:    cbitTernary,
		mul2:   "@mul2",
		phrase: "with an add, a mask of the sign bits and a masked XOR",
		step: "a vpaddb of the vector with itself, a vpmovb2m of its sign bits into a mask register " +
			"and a masked XOR with the reduction",
		mulNoun:   "multiplies by 2",
		tableNoun: "pairs of vpshufb lookups",
	},
}

// mulCall returns the line of MLIR that multiplies every byte of d by a beta into name: the hook of
// the family, with the operand it reads beside the vector, and the vector type of the target.
func (f *cbitFamily) mulCall(name, d, vec, arg string) string {
	if f.mulArg == "" {
		return fmt.Sprintf("    %s = func.call %s(%s) : (%s) -> %s\n", name, f.mul2, d, vec, vec)
	}
	return fmt.Sprintf("    %s = func.call %s(%s, %s) : (%s, %s) -> %s\n",
		name, f.mul2, d, arg, vec, vec, vec)
}

// stepText names one multiply of Horner's rule in the comment of a kernel of the shape.
func (f *cbitFamily) stepText(s cbitShape) string {
	if f.mulArg == "" {
		return f.step
	}
	if s.powersOf2() {
		return f.step
	}
	if b, ok := s.singleBeta(); ok {
		return fmt.Sprintf("an affine transform by beta %d", b)
	}
	return "an affine transform by the beta of the output"
}

// gfPolyLow is the low byte of the reduction polynomial x^8 + x^4 + x^3 + x^2 + 1 = 0x11D of
// GF(2^8), the polynomial the byte tables of the package are built with.
const gfPolyLow = 0x1d

// gfMul returns the product of two field elements: carry-less multiply, reduced by the polynomial.
func gfMul(a, b byte) byte {
	var p byte
	x := a
	for y := b; y != 0; y >>= 1 {
		if y&1 != 0 {
			p ^= x
		}
		if x&0x80 != 0 {
			x = x<<1 ^ gfPolyLow
		} else {
			x <<= 1
		}
	}
	return p
}

// gfPow returns a to the power n the way galExp of the package does: a to the power 0 is 1, and 0
// to any positive power is 0.
func gfPow(a byte, n int) byte {
	if n == 0 {
		return 1
	}
	if a == 0 {
		return 0
	}
	r := byte(1)
	for x := a; n > 0; n >>= 1 {
		if n&1 != 0 {
			r = gfMul(r, x)
		}
		x = gfMul(x, x)
	}
	return r
}

// gfInv returns the element that multiplied by a gives 1, which is a to the power 254 of the
// cyclic group of the field.
func gfInv(a byte) byte {
	if a == 0 {
		panic("gfInv of zero")
	}
	return gfPow(a, 254)
}

// gfInvert returns the inverse of a square matrix of the field by Gauss-Jordan elimination over
// the matrix augmented with the identity.
func gfInvert(m [][]byte) [][]byte {
	n := len(m)
	a := make([][]byte, n)
	for r := range a {
		a[r] = make([]byte, 2*n)
		copy(a[r], m[r])
		a[r][n+r] = 1
	}
	// Clear the part below the diagonal, with the diagonal itself at 1, then the part above it.
	for r := range n {
		if a[r][r] == 0 {
			for below := r + 1; below < n; below++ {
				if a[below][r] != 0 {
					a[r], a[below] = a[below], a[r]
					break
				}
			}
		}
		if a[r][r] == 0 {
			panic("the top square of the Vandermonde matrix is singular")
		}
		if a[r][r] != 1 {
			scale := gfInv(a[r][r])
			for c := range 2 * n {
				a[r][c] = gfMul(a[r][c], scale)
			}
		}
		for below := r + 1; below < n; below++ {
			if a[below][r] != 0 {
				scale := a[below][r]
				for c := range 2 * n {
					a[below][c] ^= gfMul(scale, a[r][c])
				}
			}
		}
	}
	for r := range n {
		for above := range r {
			if a[above][r] != 0 {
				scale := a[above][r]
				for c := range 2 * n {
					a[above][c] ^= gfMul(scale, a[r][c])
				}
			}
		}
	}
	inv := make([][]byte, n)
	for r := range inv {
		inv[r] = a[r][n:]
	}
	return inv
}

// gfEncodeMatrix returns the parity rows of the default encode matrix of the shape: row i, column
// j is the coefficient of input j of output i. The matrix is the Vandermonde matrix of the total
// number of shards multiplied by the inverse of its own top square, which is what leaves the data
// shards as they are.
func gfEncodeMatrix(inputs, outputs int) [][]byte {
	total := inputs + outputs
	vm := make([][]byte, total)
	for r := range vm {
		vm[r] = make([]byte, inputs)
		for c := range inputs {
			vm[r][c] = gfPow(byte(r), c)
		}
	}
	top := make([][]byte, inputs)
	for r := range inputs {
		top[r] = append([]byte{}, vm[r][:inputs]...)
	}
	inv := gfInvert(top)
	m := make([][]byte, total)
	for r := range m {
		m[r] = make([]byte, inputs)
		for c := range inputs {
			var v byte
			for k := range inputs {
				v ^= gfMul(vm[r][k], inv[k][c])
			}
			m[r][c] = v
		}
	}
	return m[inputs:]
}

// gfAffine returns the 8x8 bit matrix of the multiply by c in the form the affine transform reads
// it as its matrix operand: byte k of the word holds the bits of the operand that XOR into output
// bit 7-k. The matrix of 1 is the identity 0x0102040810204080.
func gfAffine(c byte) uint64 {
	var w uint64
	for k := range 8 {
		var row byte
		for b := range 8 {
			if gfMul(c, 1<<b)&(1<<(7-k)) != 0 {
				row |= 1 << b
			}
		}
		w |= uint64(row) << (8 * k)
	}
	return w
}

// gfMulWord returns the product of every byte of a word with the same coefficient c, which is the
// multiply by the beta of an output of one eight byte block.
func gfMulWord(c byte, w uint64) uint64 {
	var out uint64
	for b := range 8 {
		out |= uint64(gfMul(c, byte(w>>(8*b)))) << (8 * b)
	}
	return out
}

// cbitCoords returns the coordinate of every field element in the basis 1, beta, beta^2, ...,
// beta^7: the eight bits a_k with c = sum of a_k * beta^k. The eight powers have to be independent
// over GF(2), which is what makes every element have one coordinate; the enumeration below takes
// the 256 combinations of the basis and fails when two of them give the same element.
func cbitCoords(beta byte) [256]byte {
	var basis [8]byte
	basis[0] = 1
	for k := 1; k < 8; k++ {
		basis[k] = gfMul(basis[k-1], beta)
	}
	var coords [256]byte
	var seen [256]bool
	for a := range 256 {
		var v byte
		for k := range 8 {
			if a&(1<<k) != 0 {
				v ^= basis[k]
			}
		}
		if seen[v] {
			panic(fmt.Sprintf("the eight powers of beta %#x are no basis of the field", beta))
		}
		seen[v] = true
		coords[v] = byte(a)
	}
	return coords
}

// zeroSignal is the value of a row that holds no input at all, the constant zero. The signals at
// or above it number the inputs of the shape and then the operations of the network.
const zeroSignal = -1

// cbitLevel tells how much work the builder shares between rows and outputs. The graph command
// draws one network at each level, so that a reader sees what each kind of sharing saves.
//
//   - cbitNone shares nothing. Every row and every Horner step is built again for the output that
//     asks for it, even when another output asks for the same work.
//   - cbitNaive builds identical rows once, as plain chains of XORs, and shares the Horner steps
//     of a common prefix. It leaves out Paar's pair elimination.
//   - cbitFull is the greedy network of the generator: the shared rows and Horner steps, and
//     Paar's pair elimination on top. Most of the saved XORs come from the pair elimination.
type cbitLevel int

const (
	cbitNone cbitLevel = iota
	cbitNaive
	cbitFull
)

// String returns the name that the user types after -reuse.
func (l cbitLevel) String() string {
	switch l {
	case cbitNone:
		return "none"
	case cbitNaive:
		return "naive"
	case cbitFull:
		return "full"
	}
	return fmt.Sprintf("level%d", int(l))
}

// parseCbitLevel returns the level with that name, and whether such a level exists.
func parseCbitLevel(name string) (cbitLevel, bool) {
	for _, l := range []cbitLevel{cbitNone, cbitNaive, cbitFull} {
		if l.String() == name {
			return l, true
		}
	}
	return cbitFull, false
}

// cbitOp is one operation of the network: the XOR of two or three signals, or the affine transform
// of one signal by the bit matrix of the beta of an output. Three operands is the widest an
// instruction of the target is, so a network of a committed file never holds a wider gate.
type cbitOp struct {
	src [3]int
	mul bool

	// three tells a gate of three operands from a gate of two. The third operand of a gate of two
	// is meaningless.
	three bool

	// cst is the field element a multiply by multiplies with, meaningless for an XOR.
	cst byte
}

// cbitKey names an operation, so that the work two outputs ask for is built once. The operands of
// an XOR are in increasing order, and a multiply keeps its operand in both slots and its constant.
type cbitKey struct {
	a, b, c int
	mul     bool
	three   bool
	cst     byte
}

// cbitGroup is the Horner step of one level that several outputs share: the multiply by their beta
// of the step one level above, and the signal of the step.
type cbitGroup struct {
	dbl, h int
}

// cbitNet is the network of a shape: the operations in the order that produces their signals, the
// XOR sum of every coefficient row, and the Horner steps of every level.
type cbitNet struct {
	inputs, outputs int
	coef            [][]byte

	// beta[i] is the field element every level of output i is folded with. The coordinates of a
	// coefficient in the basis 1, beta, beta^2, ..., beta^7 are the bits of the rows of its output.
	beta []byte

	ops  []cbitOp
	seen map[cbitKey]int

	// fresh makes every use of an operation build a new one. Only the none level sets it, and the
	// zero value shares, which is what every other builder of the package needs.
	fresh bool

	// y[i][k] is the signal of the XOR sum of the inputs whose coefficient in output i has
	// coordinate bit k set, and id[i][k] numbers the distinct set of input registers of that sum,
	// at -1 for the set that holds none.
	y  [][]int
	id [][]int

	// groups[k] holds the distinct Horner steps of level k, and group[i][k] the one output i
	// takes at that level.
	groups [8][]*cbitGroup
	group  [][]*cbitGroup

	// out[i] is the signal of the output of the shape, the Horner step of level 0.
	out []int

	// ones counts the ones of the eight rows of every output, distinct the rows that differ,
	// xors the XORs that build the sums, muls the multiplies by 2 and horners the XORs of the
	// Horner steps.
	ones, distinct, xors, muls, horners int

	// xor2, xor3 and mulLive count what an output of the shape reaches: the XOR gates of two and
	// of three operands and the multiplies. countLive writes them, and a network read from a
	// committed file sets xors and muls from them.
	xor2, xor3, mulLive int

	// live marks the operations an output reaches, which are the only ones a file of the nets
	// directory writes down.
	live []bool

	// path names the file the network was read from, empty for the network of the greedy pass.
	path string
}

// cbitOf returns the signal of the operation of a and b, adding the operation to the network when
// it holds no such one yet. The XOR of nothing is its other operand and the XOR of a signal with
// itself is zero, so neither asks for an instruction; a multiply of nothing is zero, and a multiply
// keeps the operand it multiplies in both slots of its key.
func (n *cbitNet) cbitOf(a, b int, mul bool, cst byte) int {
	return n.cbitShare(a, b, mul, cst, true)
}

// cbitShare is cbitOf with the sharing made explicit. The network reuses an operation it already
// holds only when share is true and the network itself shares. The naive level builds the chains
// of its rows with share false, so that every row keeps a chain of its own.
func (n *cbitNet) cbitShare(a, b int, mul bool, cst byte, share bool) int {
	if mul {
		if a == zeroSignal {
			return zeroSignal
		}
		b = a
	} else {
		if a == zeroSignal {
			return b
		}
		if b == zeroSignal {
			return a
		}
		if a == b {
			return zeroSignal
		}
		if a > b {
			a, b = b, a
		}
	}
	share = share && !n.fresh
	key := cbitKey{a: a, b: b, mul: mul, cst: cst}
	if share {
		if s, ok := n.seen[key]; ok {
			return s
		}
	}
	n.ops = append(n.ops, cbitOp{src: [3]int{a, b, 0}, mul: mul, cst: cst})
	s := n.inputs + len(n.ops) - 1
	if share {
		n.seen[key] = s
	}
	return s
}

// xorOfSignals returns the signal of the XOR of a list of signals. The zeros go away and equal
// operands cancel each other, so that a sum which cancels to nothing or to one signal asks for no
// instruction. A sum of three signals is one gate of three operands, which is one instruction of
// the target, and a wider sum is a chain of gates of two.
func (n *cbitNet) xorOfSignals(sigs []int) int {
	list := make([]int, 0, len(sigs))
	for _, s := range sigs {
		if s != zeroSignal {
			list = append(list, s)
		}
	}
	sort.Ints(list)
	cleared := list[:0:0]
	for i := 0; i < len(list); {
		if i+1 < len(list) && list[i] == list[i+1] {
			i += 2
			continue
		}
		cleared = append(cleared, list[i])
		i++
	}
	switch len(cleared) {
	case 0:
		return zeroSignal
	case 1:
		return cleared[0]
	case 2:
		return n.xorOf(cleared[0], cleared[1])
	case 3:
		key := cbitKey{a: cleared[0], b: cleared[1], c: cleared[2], three: true}
		if s, ok := n.seen[key]; ok {
			return s
		}
		n.ops = append(n.ops, cbitOp{src: [3]int{cleared[0], cleared[1], cleared[2]}, three: true})
		s := n.inputs + len(n.ops) - 1
		n.seen[key] = s
		return s
	}
	// A sum wider than one instruction is folded from the left, the way the tree of a row is.
	cur := cleared[0]
	for _, s := range cleared[1:] {
		cur = n.xorOf(cur, s)
	}
	return cur
}

// xorOf returns the signal of the XOR of two signals.
func (n *cbitNet) xorOf(a, b int) int { return n.cbitOf(a, b, false, 0) }

// mulOf returns the signal of a multiplied by the field element c.
func (n *cbitNet) mulOf(a int, c byte) int { return n.cbitOf(a, 0, true, c) }

// buildCbitNet returns the network of the shape with the parity rows coef, whose row i, column j is
// the coefficient of input j of output i, folded with the beta of every output. It shares all the
// work the builder knows how to share.
func buildCbitNet(coef [][]byte, beta []byte) *cbitNet {
	return buildCbitNetLevel(coef, beta, cbitFull)
}

// buildCbitNetLevel returns the network of the shape at one sharing level. The three levels
// compute the same matrix and differ only in the number of operations.
func buildCbitNetLevel(coef [][]byte, beta []byte, level cbitLevel) *cbitNet {
	n := &cbitNet{
		inputs:  len(coef[0]),
		outputs: len(coef),
		coef:    coef,
		beta:    beta,
		seen:    map[cbitKey]int{},
		fresh:   level == cbitNone,
	}
	n.y = make([][]int, n.outputs)
	n.id = make([][]int, n.outputs)
	n.group = make([][]*cbitGroup, n.outputs)
	n.out = make([]int, n.outputs)
	for i := range n.outputs {
		n.y[i] = make([]int, 8)
		n.id[i] = make([]int, 8)
		n.group[i] = make([]*cbitGroup, 8)
	}

	// The rows of every output: the inputs whose coefficient holds the coordinate bit of the level,
	// in the basis of the beta of the output. Above the none level, the sets that several rows have
	// in common are kept once. An output takes the beta that gives its rows the fewest ones.
	ids := map[string]int{}
	var sets [][]int
	for i := range n.outputs {
		coord := cbitCoords(n.beta[i])
		for k := range 8 {
			var set []int
			for j := range n.inputs {
				if coord[coef[i][j]]&(1<<k) != 0 {
					set = append(set, j)
				}
			}
			n.ones += len(set)
			if len(set) == 0 {
				n.id[i][k] = -1
				continue
			}
			key := intsKey(set)
			id, ok := ids[key]
			if !ok || level == cbitNone {
				id = len(sets)
				if level != cbitNone {
					ids[key] = id
				}
				sets = append(sets, set)
			}
			n.id[i][k] = id
		}
	}
	n.distinct = len(sets)

	// The sums of the distinct rows. At the full level, the pairs that several of them hold first
	// turn into signals of their own. Then the chains finish what each row still holds.
	rows := make([][]int, len(sets))
	for i, set := range sets {
		rows[i] = append([]int{}, set...)
	}
	held := rows
	if level == cbitFull {
		held = n.paar(rows)
	}
	tops := make([]int, len(held))
	for i := range held {
		tops[i] = n.tree(held[i], level == cbitFull)
	}
	for i := range n.outputs {
		for k := range 8 {
			if n.id[i][k] < 0 {
				n.y[i][k] = zeroSignal
			} else {
				n.y[i][k] = tops[n.id[i][k]]
			}
		}
	}
	n.xors = len(n.ops)

	// The Horner steps, from the top level down. Two outputs take the same step of a level when
	// their beta, their rows from that level upward and their parent of the rule are all the same,
	// which is what their shared prefix is; the multiply under such a prefix is then one operation
	// for all of them.
	for k := 7; k >= 0; k-- {
		here := map[string]*cbitGroup{}
		for i := range n.outputs {
			key := strconv.Itoa(int(n.beta[i])) + ":" + intsKey(n.id[i][k:])
			g, ok := here[key]
			if !ok {
				g = &cbitGroup{h: n.y[i][k]}
				if k < 7 {
					g.dbl = n.mulOf(n.group[i][k+1].h, n.beta[i])
					g.h = n.xorOf(g.dbl, n.y[i][k])
				}
				here[key] = g
				n.groups[k] = append(n.groups[k], g)
			}
			n.group[i][k] = g
			if k == 0 {
				n.out[i] = g.h
			}
		}
	}
	for _, op := range n.ops[n.xors:] {
		if op.mul {
			n.muls++
		} else {
			n.horners++
		}
	}
	n.countLive()
	return n
}

// intsKey returns the key of a list of numbers for a map: of a set of input registers, or of the
// rows of one output from a level upward, which two outputs share when the Horner step of the
// level is the same work for both.
func intsKey(list []int) string {
	var b strings.Builder
	for _, v := range list {
		fmt.Fprintf(&b, "%d,", v)
	}
	return b.String()
}

// paar runs the greedy common-pair elimination over the rows: while one pair of signals occurs in
// at least two of them, one XOR turns that pair into a signal of its own that every row of the
// pair holds in place of the two. It returns what the rows hold when no pair is left to take.
func (n *cbitNet) paar(rows [][]int) [][]int {
	for {
		count := map[[2]int]int{}
		for _, r := range rows {
			for i := range r {
				for j := i + 1; j < len(r); j++ {
					count[[2]int{r[i], r[j]}]++
				}
			}
		}
		best, bestN := [2]int{}, 1
		for p, c := range count {
			if c > bestN || (c == bestN && (p[0] < best[0] || p[0] == best[0] && p[1] < best[1])) {
				best, bestN = p, c
			}
		}
		if bestN < 2 {
			return rows
		}
		a, b := best[0], best[1]
		s := n.xorOf(a, b)
		for ri, r := range rows {
			if !cbitHas(r, a) || !cbitHas(r, b) {
				continue
			}
			left := make([]int, 0, len(r))
			for _, v := range r {
				if v != a && v != b {
					left = append(left, v)
				}
			}
			// A row that already held the new signal held it together with the pair that makes
			// it, which is the same value twice over: the row loses all three.
			if cbitHas(left, s) {
				without := left[:0]
				for _, v := range left {
					if v != s {
						without = append(without, v)
					}
				}
				left = without
			} else {
				left = append(left, s)
			}
			sort.Ints(left)
			rows[ri] = left
		}
	}
}

// tree sums the signals one row holds left to right with two-input XORs and returns the signal of
// the row: zero for the row that holds nothing, and the signal itself for the row of one. With
// share false the chain is built again, and no chain of another row supplies a part of it.
func (n *cbitNet) tree(r []int, share bool) int {
	switch len(r) {
	case 0:
		return zeroSignal
	case 1:
		return r[0]
	}
	cur := n.cbitShare(r[0], r[1], false, 0, share)
	for _, s := range r[2:] {
		cur = n.cbitShare(cur, s, false, 0, share)
	}
	return cur
}

// cbitHas reports whether the sorted set holds v.
func cbitHas(set []int, v int) bool {
	_, ok := slices.BinarySearch(set, v)
	return ok
}

// cbitKernel returns the kernel of the coefficient-bit family of the target f, the shape and the
// settings of the U knob, with the network the shape is generated for. With tail set it returns the
// masked kernel of the bytes a call of the shape leaves below its last whole iteration, which writes
// one data vector at a time and masks the bytes the call does not reach.
func cbitKernel(f *cbitFamily, s cbitShape, vectors int, tail bool, n *cbitNet) *kernel {
	if tail {
		vectors = 1
	}
	k := &kernel{
		target:  f.t,
		inputs:  s.inputs,
		outputs: cbitOutputs,
		vectors: vectors,
		masked:  tail,
		name:    s.name(f, vectors, tail),
	}
	k.body = []byte(cbitBody(n, f, k.name, vectors, tail))
	return k.declare(cbitDocText(k, n, f, s))
}

// cbitDocText returns the comment of the Go declaration of the glue of k. The coefficients are the
// ones the network was built for, so the text names the counts of the network in place of the
// matrix the kernel does not read.
func cbitDocText(k *kernel, n *cbitNet, f *cbitFamily, s cbitShape) string {
	of, left := "the shape", k.leftText()
	if k.masked {
		of, left = tailBytesText, maskedLeftText
	}
	return fmt.Sprintf("%s takes %d inputs and produces %d outputs of the default encode matrix of %s, "+
		"%d bytes at a time, %s. The coefficients are "+
		"those of cbitMatrix%dx%d, written as the %s of each output: the XOR sum of the inputs of one "+
		"%s goes through %s, and the levels fold "+
		"into one another by XOR, which is %d %s and %d XORs per data vector instead "+
		"of %d %s. No kernel of the family reads matrix, which is there because every "+
		"kernel of the package takes it. %s",
		k.name, k.inputs, k.outputs, of, k.bytes(), f.phrase, k.inputs, k.outputs, s.levels(), s.unit(),
		f.stepText(s), n.muls, f.mulNoun, n.xors+n.horners, k.inputs*k.outputs, f.tableNoun, left)
}

// cbitTable returns the Go declaration of the coefficient table the network of the shape was built
// for, so that a dispatch can compare it with the matrix of an encoder.
func cbitTable(coef [][]byte) string {
	var b strings.Builder
	name := fmt.Sprintf("cbitMatrix%dx%d", len(coef[0]), len(coef))
	fmt.Fprintf(&b, "// %s holds the parity rows of the default encode matrix of %d inputs and %d\n",
		name, len(coef[0]), len(coef))
	fmt.Fprintf(&b, "// outputs: %s[i][j] is the coefficient of input j of output i. The kernels of the\n", name)
	fmt.Fprintf(&b, "// coefficient-bit family were built for these coefficients and no others.\n")
	fmt.Fprintf(&b, "var %s = [%d][%d]byte{\n", name, len(coef), len(coef[0]))
	for i := range coef {
		fmt.Fprintf(&b, "\t{")
		for j := range coef[i] {
			if j > 0 {
				b.WriteString(", ")
			}
			fmt.Fprintf(&b, "0x%02x", coef[i][j])
		}
		fmt.Fprintf(&b, "},\n")
	}
	fmt.Fprintf(&b, "}\n")
	return b.String()
}

// cbitTables returns the coefficient tables of the architecture: one for every shape that a
// target of that architecture writes a kernel for, once, ahead of the declarations of the kernels
// that were built for it. The function gf256CbitTable follows the tables, so that the package finds
// the table of a shape without a list of its own.
func cbitTables(goarch string) string {
	var tables []string
	var done []int
	for _, sh := range cbitShapes {
		if slices.Contains(done, sh.inputs) {
			continue
		}
		for _, f := range cbitFamilies {
			if f.t.goarch == goarch && len(sh.vectors(f)) > 0 {
				done = append(done, sh.inputs)
				tables = append(tables, cbitTable(sh.coef()))
				break
			}
		}
	}
	tables = append(tables, cbitLookup(done))
	return strings.Join(tables, "\n")
}

// cbitLookup returns the Go function that gives the parity rows of the shapes with a table.
func cbitLookup(inputs []int) string {
	var b strings.Builder
	b.WriteString("// gf256CbitTable returns the parity rows of the default encode matrix of inputs data shards and\n")
	b.WriteString("// outputs parity shards, which the coefficient-bit kernels of that shape hold, or nil for a shape\n")
	b.WriteString("// without such kernels.\n")
	b.WriteString("func gf256CbitTable(inputs, outputs int) [][]byte {\n")
	fmt.Fprintf(&b, "\tif outputs != %d {\n\t\treturn nil\n\t}\n\tswitch inputs {\n", cbitOutputs)
	for _, n := range inputs {
		rows := make([]string, cbitOutputs)
		for i := range rows {
			rows[i] = fmt.Sprintf("cbitMatrix%dx%d[%d][:]", n, cbitOutputs, i)
		}
		fmt.Fprintf(&b, "\tcase %d:\n\t\treturn [][]byte{%s}\n", n, strings.Join(rows, ", "))
	}
	b.WriteString("\t}\n\treturn nil\n}\n")
	return b.String()
}

// cbitBody returns the MLIR of the coefficient-bit kernel of the network on the target f: the
// block loop of the shared body, the loads and stores of that target, and the network of the
// shape run once per data vector, one level of the rule at a time, from the top down. A masked body
// reads and writes its data vectors through the masked hooks of the target, which reach no byte at
// or above the end of the call.
func cbitBody(n *cbitNet, f *cbitFamily, name string, vectors int, masked bool) string {
	e := &cbitEmit{
		f:      f,
		n:      n,
		width:  f.t.width,
		vec:    fmt.Sprintf("vector<%d x i8>", f.t.width),
		val:    make([]string, n.inputs+len(n.ops)),
		load:   make([]string, n.inputs),
		in:     make([]string, n.inputs),
		outPtr: make([]string, n.outputs),
		consts: map[int]string{},
		mats:   map[byte]string{},
		masked: masked,
	}
	c0 := e.konst(0)
	c1 := e.konst(1)
	cB := e.konst(f.t.width * vectors)

	// The matrix operand of the affine transform: the 8x8 bit matrix of the beta of an output in
	// each of the 64-bit words the instruction reads, the way the target spreads one coefficient of
	// the matrix. A target whose hook needs no operand, because its multiply is arithmetic, has
	// none, and the betas of such a shape are the powers of two.
	if f.mulArg != "" {
		laneType := fmt.Sprintf("vector<%d x i64>", f.t.lanes)
		for _, b := range n.beta {
			if _, ok := e.mats[b]; ok {
				continue
			}
			w := e.newName()
			fmt.Fprintf(&e.pre, "  %s = arith.constant 0x%016x : i64\n", w, gfAffine(b))
			v := e.newName()
			fmt.Fprintf(&e.pre, "  %s = vector.broadcast %s : i64 to %s\n", v, w, laneType)
			name := fmt.Sprintf("%s%d", f.mulArg, b)
			fmt.Fprintf(&e.pre, "  %s = vector.bitcast %s : %s to %s\n", name, v, laneType, e.vec)
			e.mats[b] = name
		}
	}

	// The data pointers of the inputs and the outputs, moved to start. The headers of the slices
	// stay as they are while the kernel runs, so these sit outside the block loop.
	for j := range n.inputs {
		a := e.newName()
		fmt.Fprintf(&e.pre, "  %s = func.call @slice(%%in, %s) : (!p, index) -> !p\n", a, e.konst(j))
		s := e.newName()
		fmt.Fprintf(&e.pre, "  %s = func.call @at(%s, %%start) : (!p, index) -> !p\n", s, a)
		e.in[j] = s
	}
	for i := range n.outputs {
		a := e.newName()
		fmt.Fprintf(&e.pre, "  %s = func.call @slice(%%out, %s) : (!p, index) -> !p\n", a, e.konst(i))
		s := e.newName()
		fmt.Fprintf(&e.pre, "  %s = func.call @at(%s, %%start) : (!p, index) -> !p\n", s, a)
		e.outPtr[i] = s
	}

	var b strings.Builder
	blocks := e.newName()
	if masked {
		// The last data vector of a masked kernel holds only the bytes the call leaves, so its loop
		// runs over every data vector those bytes reach into.
		fmt.Fprintf(&e.pre, "  %s = func.call @tailblocks(%%n, %s) : (index, index) -> index\n", blocks, cB)
	} else {
		fmt.Fprintf(&e.pre, "  %s = arith.divui %%n, %s : index\n", blocks, cB)
	}
	// One iteration covers the bytes of every input the kernel writes, and the tail those bytes do
	// not fill stays as it was, as in the avo kernels.
	fmt.Fprintf(&b, "  scf.for %%b = %s to %s step %s {\n", c0, blocks, c1)
	fmt.Fprintf(&b, "    %%o = arith.muli %%b, %s : index\n", cB)
	for u := range vectors {
		e.reset()
		// The bytes of the data vector of the block: the first at the offset of the block itself.
		off := "%o"
		if u > 0 {
			o := e.newName()
			fmt.Fprintf(&b, "    %s = arith.addi %%o, %s : index\n", o, e.konst(u*e.width))
			off = o
		}
		for k := 7; k >= 0; k-- {
			for i := range n.outputs {
				e.signal(n.y[i][k], &b, off)
			}
			for _, g := range n.groups[k] {
				if g.dbl != zeroSignal {
					e.signal(g.dbl, &b, off)
				}
				if g.h != zeroSignal {
					e.signal(g.h, &b, off)
				}
			}
		}
		for i := range n.outputs {
			v := e.signal(n.out[i], &b, off)
			if v == "" {
				v = e.zero()
			}
			fmt.Fprint(&b, e.storeCall(e.outPtr[i], off, v))
		}
	}
	fmt.Fprintf(&b, "  }\n")

	var text strings.Builder
	fmt.Fprintf(&text, "func.func @%s(%%matrix: !p, %%in: !p, %%out: !p, %%start: index, %%n: index) {\n", name)
	text.WriteString(e.pre.String())
	text.WriteString(b.String())
	text.WriteString("  func.return\n}\n")
	return text.String()
}

// cbitEmit writes the MLIR of one network of the coefficient-bit family.
type cbitEmit struct {
	f      *cbitFamily
	n      *cbitNet
	width  int
	vec    string
	pre    strings.Builder
	val    []string
	load   []string
	in     []string
	outPtr []string
	consts map[int]string

	// zeroV holds the name of the vector of the target that holds the constant zero, which the
	// emitter defines once before the block loop when a line of the network has no value to name.
	zeroV string

	// mats holds the name of the vector of a target that holds the 8x8 bit matrix of a beta, which
	// the affine transform of that beta reads. cbitBody defines one per beta of the shape.
	mats map[byte]string

	// masked marks the kernel of the bytes a call leaves, whose data vectors the emitter reads and
	// writes through the masked hooks of the target.
	masked bool
	next   int
}

// loadCall returns the line that reads the data vector at the offset off of the pointer p into the
// value named name. A masked kernel reads it through the masked hook of the target, which leaves
// every byte at or above the end of the call unread.
func (e *cbitEmit) loadCall(name, p, off string) string {
	off = strings.TrimSpace(off)
	if e.masked {
		return fmt.Sprintf("    %s = func.call @loadvm(%s, %s, %%n) : (!p, index, index) -> %s\n",
			name, p, off, e.vec)
	}
	return fmt.Sprintf("    %s = func.call @loadv(%s, %s) : (!p, index) -> %s\n", name, p, off, e.vec)
}

// storeCall returns the line that writes the data vector v at the offset off of the pointer p. A
// masked kernel writes it through the masked hook of the target, which leaves every byte at or above
// the end of the call as it was.
func (e *cbitEmit) storeCall(p, off, v string) string {
	off = strings.TrimSpace(off)
	if e.masked {
		return fmt.Sprintf("    func.call @storevm(%s, %s, %s, %%n) : (!p, index, %s, index) -> ()\n",
			p, off, v, e.vec)
	}
	return fmt.Sprintf("    func.call @storev(%s, %s, %s) : (!p, index, %s) -> ()\n", p, off, v, e.vec)
}

// reset forgets the values of the data vector before the one the emitter writes next.
func (e *cbitEmit) reset() {
	for i := range e.val {
		e.val[i] = ""
	}
	for i := range e.load {
		e.load[i] = ""
	}
}

// newName returns the next name of an SSA value of the emitted body.
func (e *cbitEmit) newName() string {
	e.next++
	return fmt.Sprintf("%%v%d", e.next)
}

// konst returns the name of the index constant v, defining it once before the block loop.
func (e *cbitEmit) konst(v int) string {
	if s, ok := e.consts[v]; ok {
		return s
	}
	s := e.newName()
	fmt.Fprintf(&e.pre, "  %s = arith.constant %d : index\n", s, v)
	e.consts[v] = s
	return s
}

// zero returns the name of the vector of the target that holds the constant zero, defining it once
// before the block loop.
func (e *cbitEmit) zero() string {
	if e.zeroV != "" {
		return e.zeroV
	}
	e.zeroV = e.newName()
	fmt.Fprintf(&e.pre, "  %s = arith.constant dense<0> : %s\n", e.zeroV, e.vec)
	return e.zeroV
}

// signal returns the name that holds the signal of the network, writing what produces it before the
// line that uses it. The offsets of the emitted lines are those of the data vector the emitter is
// at, which the loads and the stores of that vector share. The empty string is the signal of the
// constant zero, which no line of the network produces.
func (e *cbitEmit) signal(s int, b *strings.Builder, off string) string {
	if s == zeroSignal {
		return ""
	}
	if s < e.n.inputs {
		if e.load[s] == "" {
			name := e.newName()
			fmt.Fprint(b, e.loadCall(name, e.in[s], off))
			e.load[s] = name
		}
		return e.load[s]
	}
	if e.val[s] != "" {
		return e.val[s]
	}
	op := e.n.ops[s-e.n.inputs]
	a := e.signal(op.src[0], b, off)
	name := e.newName()
	if op.mul {
		fmt.Fprint(b, e.f.mulCall(name, a, e.vec, e.mats[op.cst]))
		e.val[s] = name
		return name
	}
	c := e.signal(op.src[1], b, off)
	if !op.three {
		fmt.Fprintf(b, "    %s = arith.xori %s, %s : %s\n", name, a, c, e.vec)
		e.val[s] = name
		return name
	}
	// A gate of three operands is two lines of the body, which the target writes as one affine
	// three-way XOR when the value of the first line has no other use.
	d := e.signal(op.src[2], b, off)
	inner := e.newName()
	fmt.Fprintf(b, "    %s = arith.xori %s, %s : %s\n", inner, a, c, e.vec)
	fmt.Fprintf(b, "    %s = arith.xori %s, %s : %s\n", name, inner, d, e.vec)
	e.val[s] = name
	return name
}

// lowerCbit writes the generated files of the coefficient-bit family into dir and returns their
// names. It runs after the kernels of the table, with the lowering steps of those kernels, and it
// writes one pair of files per architecture of the family, holding the kernels of every target of
// it.
func lowerCbit(d *lowering, x *xtask, dir, netsDir string, check bool) ([]string, error) {
	// The network of a shape follows from its matrix, the beta of its outputs and the kind of XOR of
	// its target, so every target of one kind and every setting of the U knob of a shape shares one.
	// A shape whose network of a kind is committed in the nets directory takes that one, which a
	// search found.
	nets := make([][2]*cbitNet, len(cbitShapes))
	for i, s := range cbitShapes {
		for _, kind := range s.xorKinds() {
			n, fromFile, err := cbitNetOfShape(netsDir, s, kind)
			if err != nil {
				return nil, err
			}
			nets[i][kind] = n
			if !check {
				source := "the greedy pass"
				if fromFile {
					source = "the committed network"
				}
				x.step("cbit %dx%d, betas %s, %s, from %s: %d ones, %d distinct rows, %d XORs"+
					" (%d ternary), %d multiplies",
					s.inputs, cbitOutputs, s.betasLine(), kind, source, n.ones, n.distinct,
					n.xor2+n.xor3, n.xor3, n.mulLive)
			}
		}
	}

	var pairs genPairs
	for _, f := range cbitFamilies {
		a, fresh := pairs.pair(genFiles(cbitStem, f.t.goarch))
		if fresh {
			a.decl.WriteString("\n" + cbitTables(f.t.goarch))
		}
		for i, sh := range cbitShapes {
			n := nets[i][f.xor]
			for _, v := range sh.variants(f) {
				k := cbitKernel(f, sh, v.vectors, v.tail, n)
				if !check {
					x.step("%s from the network of %dx%d: U=%d, %d %s per data vector",
						k.name, sh.inputs, cbitOutputs, v.vectors, n.muls, f.mulNoun)
				}
				if _, err := d.gen(&a.s, &a.decl, k); err != nil {
					return nil, fmt.Errorf("%s: %w", k.name, err)
				}
			}
		}
	}

	return pairs.write(dir)
}
