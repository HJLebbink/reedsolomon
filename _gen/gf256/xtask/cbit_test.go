// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The tests of the coefficient-bit generator: the matrix it builds, the counts of its network, and
// the network itself against the naive sums of the shape.

package main

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// cbitRows12x4 holds the coefficient-bit rows of New(12, 4) that the generator must give: one line
// per row (i, k), naming the input registers whose coefficient in output i holds bit k.
const cbitRows12x4 = `0 4 8
0 2 8 10
0 1 2 3 4 6 9 11
0 3 5 7 8 9
1 2 4 7 8 9 10 11
0 1 4 5
4 5 6 7
0 1 2 3 4 5 6 7
1 5 9
1 3 9 11
0 1 2 3 5 7 8 10
1 2 4 6 8 9
0 3 5 6 8 9 10 11
0 1 4 5
4 5 6 7
0 1 2 3 4 5 6 7
2 6 10
0 2 8 10
0 1 2 3 4 6 9 11
1 2 5 7 10 11
0 3 5 6 8 9 10 11
2 3 6 7
4 5 6 7
0 1 2 3 4 5 6 7
3 7 11
1 3 9 11
0 1 2 3 5 7 8 10
0 3 4 6 10 11
1 2 4 7 8 9 10 11
2 3 6 7
4 5 6 7
0 1 2 3 4 5 6 7`

// cbitWidest is the count of data shards of the 16 drive layout of the plan, the widest shape of
// the family and the one whose coefficient-bit rows TestCbitMatrix knows by heart.
const cbitWidest = 12

// cbitTestBetas are the betas whose coordinates the field test walks: 2 and every beta a shape of
// the table carries.
func cbitTestBetas() []byte {
	set := map[byte]bool{2: true}
	for _, s := range cbitShapes {
		for _, b := range s.betas {
			set[b] = true
		}
	}
	out := make([]byte, 0, len(set))
	for b := range set {
		out = append(out, b)
	}
	slices.Sort(out)
	return out
}

// cbitNetOf returns the network the generator builds for a shape of the table.
func cbitNetOf(s cbitShape) *cbitNet {
	betas := make([]byte, cbitOutputs)
	copy(betas, s.betas[:])
	return buildCbitNet(gfEncodeMatrix(s.inputs, cbitOutputs), betas)
}

// cbitNetTwo returns the network of the shape with every output folding its levels with 2, which is
// the representation the powers of two give.
func cbitNetTwo(inputs int) *cbitNet {
	return buildCbitNet(gfEncodeMatrix(inputs, cbitOutputs), bytes.Repeat([]byte{2}, cbitOutputs))
}

// cbitShapeOf returns the shape of the table with the inputs and the tag, which the tests of one
// generated kernel look up.
func cbitShapeOf(t *testing.T, inputs int, tag string) cbitShape {
	t.Helper()
	for _, s := range cbitShapes {
		if s.inputs == inputs && s.tag == tag {
			return s
		}
	}
	t.Fatalf("no shape %dx%d with tag %q is generated", inputs, cbitOutputs, tag)
	return cbitShape{}
}

// gfMulByLog multiplies with the log and exp tables of the field, the way galMultiply of the
// package does with its byte tables filled in. The tables are built by doubling, so an element of
// the field that is not a power of 2 shows up as a wrong entry, and the count of them shows up a
// generator of less than the 255 values the field holds.
func gfMulByLog(a, b byte) byte {
	if a == 0 || b == 0 {
		return 0
	}
	return gfExpTable[int(gfLogTable[a])+int(gfLogTable[b])]
}

// gfLogTable and gfExpTable are the tables of the field, built once from the primitive element 2.
var gfLogTable, gfExpTable = buildGfTables()

func buildGfTables() ([256]byte, [512]byte) {
	var log [256]byte
	var exp [512]byte
	seen := map[byte]int{1: 0}
	v := byte(1)
	for i := range 255 {
		if at, ok := seen[v]; ok && at != i {
			panic(fmt.Sprintf("doubling reaches %#x at %d and at %d: 2 is no generator", v, at, i))
		}
		seen[v] = i
		exp[i] = v
		log[v] = byte(i)
		v = gfDouble(v)
	}
	if len(seen) != 255 {
		panic(fmt.Sprintf("the doublings of 1 hold %d values of the field, want 255", len(seen)))
	}
	for i := 255; i < 512; i++ {
		exp[i] = exp[i-255]
	}
	return log, exp
}

// TestCbitMatrix checks that the matrix the generator builds for 12x4 gives the coefficient-bit
// rows of the package, and that the field helpers do what the package's tables do.
func TestCbitMatrix(t *testing.T) {
	coef := gfEncodeMatrix(cbitWidest, cbitOutputs)
	var got strings.Builder
	for i := range cbitOutputs {
		for k := range 8 {
			var sep string
			for j := range cbitWidest {
				if coef[i][j]&(1<<k) != 0 {
					fmt.Fprintf(&got, "%s%d", sep, j)
					sep = " "
				}
			}
			got.WriteString("\n")
		}
	}
	if want := strings.TrimSuffix(cbitRows12x4, "\n"); got.String() != want+"\n" {
		t.Errorf("the coefficient-bit rows of the matrix of 12x4 differ:\ngot:\n%s\nwant:\n%s",
			strings.TrimSuffix(got.String(), "\n"), want)
	}
}

// TestCbitField checks the field arithmetic against the values the encode of the package relies on.
func TestCbitField(t *testing.T) {
	if got := gfDouble(0x80); got != 0x1d {
		t.Errorf("twice 0x80: got %#x, want 0x1d", got)
	}
	for _, tc := range []struct {
		a, b byte
		want byte
	}{
		{0x00, 0x57, 0x00},
		{0x01, 0x57, 0x57},
		{0x57, 0x01, 0x57},
		{0x02, 0x57, 0xae},
		{0x02, 0x80, 0x1d},
	} {
		if got := gfMul(tc.a, tc.b); got != tc.want {
			t.Errorf("gfMul(%#x, %#x) = %#x, want %#x", tc.a, tc.b, got, tc.want)
		}
	}
	for a := range 256 {
		if gfMul(byte(a), 1) != byte(a) {
			t.Errorf("gfMul(%#x, 1) = %#x", a, gfMul(byte(a), 1))
		}
		if gfMul(byte(a), 0) != 0 {
			t.Errorf("gfMul(%#x, 0) = %#x", a, gfMul(byte(a), 0))
		}
		for b := range 256 {
			if gfMul(byte(a), byte(b)) != gfMul(byte(b), byte(a)) {
				t.Errorf("gfMul is not commutative at %#x and %#x", a, b)
			}
			if gfMul(byte(a), byte(b)^0x01) != gfMul(byte(a), byte(b))^byte(a) {
				t.Errorf("gfMul is not distributive at %#x and %#x", a, b)
			}
			if gfMul(byte(a), byte(b)) != gfMulByLog(byte(a), byte(b)) {
				t.Errorf("gfMul(%#x, %#x) disagrees with the log tables", a, b)
			}
		}
	}
	for a := 1; a < 256; a++ {
		if got := gfMul(byte(a), gfInv(byte(a))); got != 1 {
			t.Errorf("the inverse of %#x is wrong: %#x times it is %#x", a, gfInv(byte(a)), got)
		}
	}
	// The matrix operand of the affine transform, of which the kernel uses that of 2.
	if got := gfAffine(1); got != 0x0102040810204080 {
		t.Errorf("the affine matrix of 1: got %#016x, want 0x0102040810204080", got)
	}
	if got := gfAffine(2); got != 0x8001828488102040 {
		t.Errorf("the affine matrix of 2: got %#016x, want 0x8001828488102040", got)
	}
	// The multiply by 2 of eight bytes at once, which is what the affine transform does per byte.
	for _, w := range []uint64{0, 0x0102030405060708, 0x8081828384858687, 0xffeeddccbbaa9988} {
		var want uint64
		for b := range 8 {
			want |= uint64(gfDouble(byte(w>>(8*b)))) << (8 * b)
		}
		if got := gfDoubleWord(w); got != want {
			t.Errorf("gfDoubleWord(%#016x) = %#016x, want %#016x", w, got, want)
		}
	}
	// The multiply by any coefficient of eight bytes at once, which is what the affine transform of
	// a beta does per byte.
	for _, c := range []byte{2, 7, 38, 130, 145, 154, 216, 242} {
		for _, w := range []uint64{0, 0x0102030405060708, 0x8081828384858687, 0xffeeddccbbaa9988} {
			var want uint64
			for b := range 8 {
				want |= uint64(gfMul(c, byte(w>>(8*b)))) << (8 * b)
			}
			if got := gfMulWord(c, w); got != want {
				t.Errorf("gfMulWord(%#x, %#016x) = %#016x, want %#016x", c, w, got, want)
			}
		}
	}
	// The coordinates of the basis of a beta: the powers of two give the element itself, and the
	// coordinates of an element in any other basis multiply back to that element.
	coords2 := cbitCoords(2)
	for c := range 256 {
		if coords2[c] != byte(c) {
			t.Errorf("the coordinate of %#x in the basis of the powers of two: got %#x", c, coords2[c])
		}
	}
	for _, beta := range cbitTestBetas() {
		coord := cbitCoords(beta)
		for c := range 256 {
			var got, power byte
			power = 1
			for a := coord[c]; a != 0; a >>= 1 {
				if a&1 != 0 {
					got ^= power
				}
				power = gfMul(power, beta)
			}
			if got != byte(c) {
				t.Errorf("the coordinate %#x of %#x in the basis of beta %#x multiplies back to %#x",
					coord[c], c, beta, got)
			}
		}
	}
}

// cbitStudyCounts are the counts the basis study of the default matrix gives for the representation
// every shape of the table carries: the ones of the eight rows of each output, the multiplies of the
// network, the two-input XORs that build the sums of the distinct rows, and the XORs of the Horner
// steps. The key names the shape and the beta of each output.
var cbitStudyCounts = map[string]struct{ ones, muls, xors, horners int }{
	"5x4/7, 8, 14, 216":       {ones: 32, muls: 8, xors: 10, horners: 7},
	"6x4/2, 2, 156, 156":      {ones: 52, muls: 16, xors: 12, horners: 15},
	"7x4/216, 216, 216, 216":  {ones: 100, muls: 16, xors: 20, horners: 18},
	"8x4/38, 38, 38, 38":      {ones: 100, muls: 23, xors: 31, horners: 26},
	"9x4/154, 33, 242, 172":   {ones: 80, muls: 24, xors: 27, horners: 17},
	"10x4/130, 130, 130, 130": {ones: 180, muls: 20, xors: 33, horners: 21},
	"11x4/242, 242, 242, 242": {ones: 144, muls: 19, xors: 34, horners: 19},
	"12x4/2, 2, 2, 2":         {ones: 180, muls: 20, xors: 43, horners: 23},
	"12x4/145, 145, 145, 145": {ones: 172, muls: 20, xors: 43, horners: 20},
}

// cbitShapeKey names a shape of the table by its shape and the beta of each of its outputs, which is
// how the counts of the basis study are recorded.
func cbitShapeKey(s cbitShape) string {
	return fmt.Sprintf("%dx%d/%s", s.inputs, cbitOutputs, s.betasLine())
}

// TestCbitCounts checks the network of every generated shape against the counts the basis study
// gives for its representation: the ones of the rows, the multiplies, the XORs of the row sums over
// the distinct rows and the XORs of the Horner steps.
func TestCbitCounts(t *testing.T) {
	for _, s := range cbitShapes {
		t.Run(cbitShapeKey(s), func(t *testing.T) {
			want, ok := cbitStudyCounts[cbitShapeKey(s)]
			if !ok {
				t.Fatalf("no study counts are recorded for %s", cbitShapeKey(s))
			}
			n := cbitNetOf(s)
			t.Logf("%s: ones=%d distinct=%d xors=%d muls=%d horners=%d",
				cbitShapeKey(s), n.ones, n.distinct, n.xors, n.muls, n.horners)
			if n.ones != want.ones {
				t.Errorf("ones = %d, want %d", n.ones, want.ones)
			}
			if n.xors != want.xors {
				t.Errorf("the XORs of the coefficient rows = %d, want %d", n.xors, want.xors)
			}
			if n.muls != want.muls {
				t.Errorf("the multiplies = %d, want %d", n.muls, want.muls)
			}
			if n.horners != want.horners {
				t.Errorf("the XORs of the Horner steps = %d, want %d", n.horners, want.horners)
			}
		})
	}
}

// cbitLoopMuls is the count of affine transforms the block loop of each shape holds per data vector,
// which the test of the generated assembly compares against. The compiler writes one affine
// transform for every multiply of the network that leads to an output, except that it turns a
// multiply whose operand is a multiply nothing else reads into a single transform by the product of
// the two matrices. A level whose row holds nothing leaves its step as the doubled step of the level
// above, which the level below doubles again, and that is where such a pair comes from.
var cbitLoopMuls = map[string]int{
	"5x4/7, 8, 14, 216":       7,
	"6x4/2, 2, 156, 156":      14,
	"7x4/216, 216, 216, 216":  16,
	"8x4/38, 38, 38, 38":      23,
	"9x4/154, 33, 242, 172":   17,
	"10x4/130, 130, 130, 130": 19,
	"11x4/242, 242, 242, 242": 17,
	"12x4/2, 2, 2, 2":         20,
	"12x4/145, 145, 145, 145": 18,
}

// TestCbitLoopMuls walks the network of every shape from its outputs, counts the multiplies that
// lead to one, and takes those the compiler merges into the multiply that reads them out.
func TestCbitLoopMuls(t *testing.T) {
	for _, s := range cbitShapes {
		t.Run(cbitShapeKey(s), func(t *testing.T) {
			want, ok := cbitLoopMuls[cbitShapeKey(s)]
			if !ok {
				t.Fatalf("no count of loop multiplies is recorded for %s", cbitShapeKey(s))
			}
			n := cbitNetOf(s)

			// The operations that lead to an output, and the count of the operations that read
			// each of them, both over those operations alone.
			live := make([]bool, len(n.ops))
			var mark func(signal int)
			mark = func(signal int) {
				if signal < n.inputs {
					return
				}
				i := signal - n.inputs
				if live[i] {
					return
				}
				live[i] = true
				mark(n.ops[i].src[0])
				if !n.ops[i].mul {
					mark(n.ops[i].src[1])
				}
			}
			for _, signal := range n.out {
				mark(signal)
			}
			users := make(map[int]int)
			for i, op := range n.ops {
				if !live[i] {
					continue
				}
				users[op.src[0]]++
				if !op.mul {
					users[op.src[1]]++
				}
			}

			got, merged := 0, 0
			for i, op := range n.ops {
				if !op.mul || !live[i] {
					continue
				}
				got++
				if a := op.src[0]; a >= n.inputs && n.ops[a-n.inputs].mul && users[a] == 1 {
					merged++
				}
			}
			t.Logf("%s: %d multiplies, %d merged into the one that reads them, the loop holds %d",
				cbitShapeKey(s), n.muls, merged, got-merged)
			if got-merged != want {
				t.Errorf("%d affine transforms per data vector, want %d", got-merged, want)
			}
		})
	}
}

// cbitSetWord returns the XOR of the words of the inputs of a set.
func cbitSetWord(in []uint64, set []int) uint64 {
	var out uint64
	for _, j := range set {
		out ^= in[j]
	}
	return out
}

// cbitRowSet returns the input registers whose coefficient in output i holds the coordinate bit k of
// the level, in the basis of the beta of that output.
func cbitRowSet(coef [][]byte, beta []byte, i, k, inputs int) []int {
	coord := cbitCoords(beta[i])
	var set []int
	for j := range inputs {
		if coord[coef[i][j]]&(1<<k) != 0 {
			set = append(set, j)
		}
	}
	return set
}

// TestCbitPaarOnAllRows runs the elimination over the rows with the duplicates kept, which is how
// the count of 44 for the shape was taken before the repeated rows were dropped. The network of the
// distinct rows is what the kernel builds, and it cannot cost more than this.
func TestCbitPaarOnAllRows(t *testing.T) {
	coef := gfEncodeMatrix(cbitWidest, cbitOutputs)
	beta := bytes.Repeat([]byte{2}, cbitOutputs)
	n := &cbitNet{inputs: cbitWidest, outputs: cbitOutputs, seen: map[cbitKey]int{}}
	var rows [][]int
	for i := range cbitOutputs {
		for k := range 8 {
			rows = append(rows, cbitRowSet(coef, beta, i, k, cbitWidest))
		}
	}
	held := n.paar(rows)
	for i := range held {
		n.tree(held[i], true)
	}
	all := len(n.ops)
	distinctNet := cbitNetTwo(cbitWidest)
	distinct := distinctNet.xors
	t.Logf("the 32 rows of 12x4 need %d two-input XORs, the %d distinct ones %d",
		all, distinctNet.distinct, distinct)
	if distinct > all {
		t.Errorf("the network of the distinct rows (%d XORs) costs more than that of all the rows (%d)",
			distinct, all)
	}
}

// TestCbitNetwork runs the network of every shape on random words and compares every output with
// the naive sums: the XOR over the inputs of the input word multiplied by its coefficient. The eight
// rows of an output are read from the network and folded again without its operations, with the beta
// of that output.
func TestCbitNetwork(t *testing.T) {
	r := rand.New(rand.NewPCG(0x5eed, 1))
	two := [cbitOutputs]byte{2, 2, 2, 2}
	cases := append([]cbitShape{
		{inputs: 4, betas: two},
		{inputs: 8, betas: two},
		{inputs: 6, betas: [cbitOutputs]byte{7, 7, 7, 7}},
	}, cbitShapes...)
	for _, s := range cases {
		t.Run(fmt.Sprintf("%dx%d-%s", s.inputs, cbitOutputs, s.betasLine()), func(t *testing.T) {
			coef := gfEncodeMatrix(s.inputs, cbitOutputs)
			beta := make([]byte, cbitOutputs)
			copy(beta, s.betas[:])
			n := buildCbitNet(coef, beta)
			t.Logf("counts: ones=%d distinct=%d xors=%d muls=%d horners=%d",
				n.ones, n.distinct, n.xors, n.muls, n.horners)
			checkCbitNetWords(t, r, n, coef, beta, s.inputs)
		})
	}
}

// checkCbitNetWords runs the network on random words and compares every row sum and every output
// with the naive sums. It also folds the eight rows of an output again with the beta of that
// output, without the operations of the network, to check the rule itself.
func checkCbitNetWords(t *testing.T, r *rand.Rand, n *cbitNet, coef [][]byte, beta []byte, inputs int) {
	t.Helper()
	for round := range 2000 {
		in := make([]uint64, inputs)
		for j := range in {
			in[j] = r.Uint64()
		}
		if round%3 == 0 {
			// A few words of few bits, so that a dropped or doubled term of one level shows.
			for j := range in {
				in[j] &= 0x1010101010101010 >> (round % 8)
			}
		}
		val := n.evalWord(in)

		// The XOR sums of the rows, which every output of the level reads.
		for i := range cbitOutputs {
			for k := range 8 {
				want := cbitSetWord(in, cbitRowSet(coef, beta, i, k, inputs))
				got := n.valueAt(val, n.y[i][k])
				if got != want {
					t.Fatalf("round %d: y[%d][%d]: got %#016x, want %#016x, inputs %#016x",
						round, i, k, got, want, in)
				}
			}
		}

		// The rule itself, run over those sums without the operations of the network.
		for i := range cbitOutputs {
			var h uint64
			for k := 7; k >= 0; k-- {
				h = gfMulWord(beta[i], h) ^ n.valueAt(val, n.y[i][k])
			}
			want := n.naiveWord(in, i)
			if h != want {
				t.Fatalf("round %d: Horner of output %d: got %#016x, want %#016x, inputs %#016x",
					round, i, h, want, in)
			}
			if got := n.valueAt(val, n.out[i]); got != want {
				t.Fatalf("round %d, output %d: got %#016x, want %#016x, inputs %#016x",
					round, i, got, want, in)
			}
		}
	}
}

// TestCbitLevels builds each shape at every sharing level. Every level has to compute the matrix,
// and no level may need more XORs than the level below it. The counts of the 12x4 network with beta
// 2 are the numbers that the README and the graph command quote: 148, 78 and 43 XORs for the rows,
// and 176, 101 and 66 for the whole network.
func TestCbitLevels(t *testing.T) {
	r := rand.New(rand.NewPCG(0x5eed, 2))
	two := [cbitOutputs]byte{2, 2, 2, 2}
	for _, s := range []cbitShape{
		{inputs: 4, betas: two},
		{inputs: 8, betas: two},
		{inputs: 12, betas: two},
		{inputs: 12, betas: [cbitOutputs]byte{145, 145, 145, 145}},
	} {
		t.Run(fmt.Sprintf("%dx%d-%s", s.inputs, cbitOutputs, s.betasLine()), func(t *testing.T) {
			coef := gfEncodeMatrix(s.inputs, cbitOutputs)
			beta := make([]byte, cbitOutputs)
			copy(beta, s.betas[:])
			var xors, totals []int
			for _, level := range []cbitLevel{cbitNone, cbitNaive, cbitFull} {
				n := buildCbitNetLevel(coef, beta, level)
				t.Logf("level %s: ones=%d distinct=%d xors=%d muls=%d horners=%d",
					level, n.ones, n.distinct, n.xors, n.muls, n.horners)
				checkCbitNetWords(t, r, n, coef, beta, s.inputs)
				if len(xors) > 0 && n.xors > xors[len(xors)-1] {
					t.Errorf("level %s needs %d XORs for the rows, more than the %d of the level below it",
						level, n.xors, xors[len(xors)-1])
				}
				xors = append(xors, n.xors)
				totals = append(totals, n.xor2+n.xor3)
			}
			if s.inputs == 12 && s.powersOf2() {
				if want := []int{148, 78, 43}; !slices.Equal(xors, want) {
					t.Errorf("row XORs at the levels none, naive and full: got %v, want %v", xors, want)
				}
				if want := []int{176, 101, 66}; !slices.Equal(totals, want) {
					t.Errorf("XORs of the whole network at the levels none, naive and full: got %v, want %v", totals, want)
				}
			}
		})
	}
}

// TestCbitBodyMLIR checks the shape of the MLIR the generator writes for every kernel of the family:
// the block loop, the count of the operations of the network against that of the network itself, the
// hook the multiply goes through, and one matrix operand of the affine transform for each distinct
// beta of the shape.
func TestCbitBodyMLIR(t *testing.T) {
	for _, f := range cbitFamilies {
		for _, s := range cbitShapes {
			if len(s.vectors(f)) == 0 {
				continue
			}
			n := cbitNetOf(s)
			distinct := map[byte]bool{}
			for _, b := range s.betas {
				distinct[b] = true
			}
			for _, v := range s.variants(f) {
				vectors := v.vectors
				name := s.name(f, vectors, v.tail)
				text := cbitBody(n, f, name, vectors, v.tail)
				// A masked kernel reaches its data vectors through the masked hooks of the target
				// and counts its iterations with the round up of the bytes of the call.
				load, store := "func.call @loadv(", "func.call @storev("
				blocks := "arith.divui"
				if v.tail {
					load, store = "func.call @loadvm(", "func.call @storevm("
					blocks = "func.call @tailblocks("
				}
				for _, want := range []struct {
					op   string
					want int
				}{
					{"arith.xori", (n.xors + n.horners) * vectors},
					{load, n.inputs * vectors},
					{store, n.outputs * vectors},
					{"scf.for ", 1},
					{blocks, 1},
				} {
					got := strings.Count(text, want.op)
					if got != want.want {
						t.Errorf("%s: %d lines hold %q, want %d", name, got, want.op, want.want)
					}
				}
				if v.tail {
					// Every masked access is masked by the bytes the call leaves, which the hook
					// reads beside the offset of the access.
					got, want := strings.Count(text, ", %n) : (!p"), (n.inputs+n.outputs)*vectors
					if got != want {
						t.Errorf("%s: %d masked accesses read the bytes of the call, want %d",
							name, got, want)
					}
				}
				if !strings.HasPrefix(text, "func.func @"+name+"(%matrix: !p,") {
					t.Errorf("%s: the function of the kernel does not start as the lowering expects", name)
				}
				// Every multiply of every data vector goes through the hook of the target.
				for _, hook := range []string{"@mul(", "@mul2("} {
					want := 0
					if hook == f.mul2+"(" {
						want = n.muls * vectors
					}
					if got := strings.Count(text, "func.call "+hook); got != want {
						t.Errorf("%s: %d lines call %s, want %d", name, got, hook, want)
					}
				}
				// The target that multiplies by a table operand holds one vector of the 8x8 bit
				// matrix per distinct beta of the shape, which every multiply of that shape
				// reads, and no other target holds any.
				if f.mulArg != "" {
					if got := strings.Count(text, "= vector.bitcast"); got != len(distinct) {
						t.Errorf("%s: %d matrix operands of the affine transform, want %d",
							name, got, len(distinct))
					}
					for b := range distinct {
						want := fmt.Sprintf("arith.constant 0x%016x", gfAffine(b))
						if got := strings.Count(text, want); got != 1 {
							t.Errorf("%s: %d constants of the bit matrix of beta %d, want 1", name, got, b)
						}
					}
				}
				// The vector of the constant zero that an empty row or an empty Horner
				// value reads is defined once, before the loop over the blocks.
				if got := strings.Count(text, "arith.constant dense<0>"); got > 1 {
					t.Errorf("%s: %d vectors of the constant zero, want at most 1", name, got)
				}
				// Each multiply of a data vector reads the operand of the beta of one output.
				for _, line := range strings.Split(text, "\n") {
					if !strings.Contains(line, "func.call "+f.mul2+"(") {
						continue
					}
					if f.mulArg == "" {
						continue
					}
					ok := false
					for b := range distinct {
						if strings.Contains(line, fmt.Sprintf("%s%d)", f.mulArg, b)) {
							ok = true
						}
					}
					if !ok {
						t.Errorf("%s: a multiply reads no matrix of the shape: %s", name, line)
					}
				}
			}
		}
	}
}

// TestCbitTable checks the table the generated Go file carries against the matrix of the generator.
func TestCbitTable(t *testing.T) {
	coef := gfEncodeMatrix(cbitWidest, cbitOutputs)
	text := cbitTable(coef)
	want := "var cbitMatrix12x4 = [4][12]byte{\n"
	for i := range coef {
		want += "\t{"
		for j := range coef[i] {
			if j > 0 {
				want += ", "
			}
			want += fmt.Sprintf("0x%02x", coef[i][j])
		}
		want += "},\n"
	}
	want += "}\n"
	at := strings.Index(text, "var cbitMatrix12x4")
	if at < 0 {
		t.Fatalf("the generated Go file holds no table:\n%s", text)
	}
	if got := text[at:]; got != want {
		t.Errorf("the table differs:\ngot:\n%s\nwant:\n%s", got, want)
	}
}

// TestCbitKernelName checks the names, the signatures and the comments of the kernels of the family
// on every target that generates them.
func TestCbitKernelName(t *testing.T) {
	wantNames := map[string]bool{
		"mulGFNI_5x4_64_cbit_u2": true, "mulGFNI_6x4_64_cbit_u2": true,
		"mulGFNI_7x4_64_cbit_u2": true, "mulGFNI_8x4_64_cbit_u2": true,
		"mulGFNI_9x4_64_cbit_u2": true, "mulGFNI_10x4_64_cbit_u2": true,
		"mulGFNI_11x4_64_cbit_u2": true, "mulGFNI_11x4_64_cbit_tail": true,
		"mulGFNI_12x4_64_cbit_u1": true, "mulGFNI_12x4_64_cbit_u2": true,
		"mulGFNI_12x4_64_cbit145_u2": true, "mulGFNI_12x4_64_cbit145_tail": true,
		"mulGFNI256_10x4_32_cbit_u2": true, "mulGFNI256_10x4_32_cbit_u4": true,
		"mulGFNI256_12x4_32_cbit_u1": true, "mulGFNI256_12x4_32_cbit_u2": true,
		"mulGFNI256_12x4_32_cbit_u4": true,
		"mulAvx2_12x4_cbit_u1":       true, "mulAvx2_12x4_cbit_u2": true, "mulAvx2_12x4_cbit_u4": true,
		"mulAvx512BW_12x4_cbit_u1": true, "mulAvx512BW_12x4_cbit_u2": true, "mulAvx512BW_12x4_cbit_u4": true,
		"mulNeon_12x4_cbit_u1": true, "mulNeon_12x4_cbit_u2": true, "mulNeon_12x4_cbit_u4": true,
	}
	for _, f := range cbitFamilies {
		for _, s := range cbitShapes {
			for _, v := range s.variants(f) {
				vectors := v.vectors
				n := cbitNetOf(s)
				k := cbitKernel(f, s, vectors, v.tail, n)
				want := s.name(f, vectors, v.tail)
				if k.name != want {
					t.Errorf("name = %s, want %s", k.name, want)
				}
				if !wantNames[k.name] {
					t.Errorf("the kernel name %s is not one the family promises", k.name)
				}
				delete(wantNames, k.name)
				want = want + fmt.Sprintf("(matrix %s, in [][]byte, out [][]byte, start int, n int)",
					f.t.matrixType)
				if k.sig != want {
					t.Errorf("signature = %s, want %s", k.sig, want)
				}
				if k.inputs != s.inputs {
					t.Errorf("inputs = %d, want %d", k.inputs, s.inputs)
				}
				if k.bytes() != f.t.width*vectors {
					t.Errorf("bytes per iteration = %d, want %d", k.bytes(), f.t.width*vectors)
				}
				if k.shift() != wantShift[k.bytes()] {
					t.Errorf("shift = %d, want %d for %d bytes per iteration",
						k.shift(), wantShift[k.bytes()], k.bytes())
				}
				for _, line := range k.doc {
					if len(line) > docWidth+2 {
						t.Errorf("the comment line %q is wider than %d columns", line, docWidth)
					}
					if strings.Contains(line, " - ") {
						t.Errorf("the comment line %q joins clauses with a dash", line)
					}
				}
				// The comment names the hook of its own target, the coefficients of the shape and
				// the counts of its network.
				for _, want := range []string{f.phrase, fmt.Sprintf("%d", n.muls), f.mulNoun,
					f.tableNoun, fmt.Sprintf("cbitMatrix%dx%d", s.inputs, cbitOutputs), s.levels()} {
					if !strings.Contains(strings.Join(k.doc, " "), want) {
						t.Errorf("the comment of %s holds no %q", k.name, want)
					}
				}
				if step := f.stepText(s); !strings.Contains(strings.Join(k.doc, " "), step) {
					t.Errorf("the comment of %s says nothing about %q", k.name, step)
				}
				// The comment of a masked kernel says what its masks reach, and that of a kernel of
				// the whole shard says which bytes its iteration leaves.
				if want := "no byte at or above start+n"; v.tail != strings.Contains(strings.Join(k.doc, " "), want) {
					t.Errorf("the comment of %s holds %q = %v, want %v", k.name, want, !v.tail, v.tail)
				}
			}
		}
	}
	for name := range wantNames {
		t.Errorf("the kernel %s the family promises is not generated", name)
	}
}

// TestCbitShapes checks the table of shapes: one kernel name per shape and setting of the U knob, at
// least one target per shape, and no beta but 2 for a target whose multiply by a beta is arithmetic.
func TestCbitShapes(t *testing.T) {
	names := map[string]bool{}
	for _, f := range cbitFamilies {
		for _, s := range cbitShapes {
			for _, v := range s.variants(f) {
				vectors := v.vectors
				name := s.name(f, vectors, v.tail)
				if names[name] {
					t.Errorf("two kernels are named %s", name)
				}
				names[name] = true
				if vectors <= 0 {
					t.Errorf("%s: U=%d, want at least 1", name, vectors)
				}
				if v.tail && vectors != 1 {
					t.Errorf("%s: a masked kernel writes %d data vectors per input, want 1", name, vectors)
				}
				if f.mulArg == "" && !s.powersOf2() {
					t.Errorf("%s: the arithmetic hook of %s multiplies by 2 alone, but the betas of the shape are %s",
						name, f.t.name, s.betasLine())
				}
			}
		}
	}
	for _, s := range cbitShapes {
		generated := false
		for _, f := range cbitFamilies {
			if len(s.vectors(f)) > 0 {
				generated = true
			}
		}
		if !generated {
			t.Errorf("the shape %dx%d with betas %s generates no kernel",
				s.inputs, cbitOutputs, s.betasLine())
		}
	}
	// The powers of two stand beside the best representation at 12x4, which is the one shape with
	// two of them, so that the timing decides between the two.
	two := cbitShapeOf(t, cbitWidest, "")
	if !two.powersOf2() {
		t.Errorf("the plain 12x4 kernel is not the representation of the powers of two")
	}
	if _, ok := two.singleBeta(); !ok {
		t.Errorf("the powers of two give every output of 12x4 the same beta")
	}
}

// wantShift is the shift of the block of a kernel by the bytes one of its iterations covers.
var wantShift = map[int]int{16: 4, 32: 5, 64: 6, 128: 7, 256: 8}

// gfDouble returns twice a field element, the step Horner's rule takes.
func gfDouble(a byte) byte {
	if a&0x80 != 0 {
		return a<<1 ^ gfPolyLow
	}
	return a << 1
}

// gfDoubleWord returns twice every byte of a word at once. The bit a shift leaves a byte with goes
// out of it and comes back as the reduction polynomial, which reaches no other byte of the word.
func gfDoubleWord(w uint64) uint64 {
	return (w<<1)&0xfefefefefefefefe ^ ((w&0x8080808080808080)>>7)*0x1d
}

// TestCbitGreedyAgainstExhaustive counts the sets of rows on 4 inputs for which the greedy builder
// needs more XORs than the least possible number. A vector of the 4 inputs is a bit mask, so a row
// is one of the 15 nonzero masks and a set of rows is a subset of them. The least number comes from
// a breadth first search over the sets of vectors that a program of two-input XORs has computed. The
// README quotes both the count and the example.
func TestCbitGreedyAgainstExhaustive(t *testing.T) {
	const inputs, vectors = 4, 15

	// The state is the set of vectors computed so far, as a mask with bit v for the vector v. The
	// inputs cost nothing, and one XOR of two computed vectors adds one more.
	var start uint16
	for j := range inputs {
		start |= 1 << (1 << j)
	}
	dist := map[uint16]int{start: 0}
	queue := []uint16{start}
	for len(queue) > 0 {
		s := queue[0]
		queue = queue[1:]
		for x := 1; x <= vectors; x++ {
			for y := x + 1; y <= vectors; y++ {
				if s&(1<<x) == 0 || s&(1<<y) == 0 || s&(1<<(x^y)) != 0 {
					continue
				}
				next := s | 1<<(x^y)
				if _, seen := dist[next]; !seen {
					dist[next] = dist[s] + 1
					queue = append(queue, next)
				}
			}
		}
	}

	// A set of rows is a mask with bit v-1 for the row of vector v.
	least := func(set int) int {
		best := -1
		for s, d := range dist {
			if int(s>>1)&set == set && (best < 0 || d < best) {
				best = d
			}
		}
		return best
	}
	greedy := func(set int) int {
		var rows [][]int
		for v := 1; v <= vectors; v++ {
			if set&(1<<(v-1)) == 0 {
				continue
			}
			var row []int
			for j := range inputs {
				if v&(1<<j) != 0 {
					row = append(row, j)
				}
			}
			rows = append(rows, row)
		}
		n := &cbitNet{inputs: inputs, seen: map[cbitKey]int{}}
		held := n.paar(rows)
		for i := range held {
			n.tree(held[i], true)
		}
		return len(n.ops)
	}

	worse := 0
	for set := 1; set < 1<<vectors; set++ {
		g, l := greedy(set), least(set)
		if g < l {
			t.Fatalf("set %#x: the greedy builder uses %d XORs, below the least possible %d", set, g, l)
		}
		if g > l {
			worse++
		}
	}
	t.Logf("the greedy builder uses more XORs than the least possible for %d of %d sets of rows", worse, 1<<vectors-1)
	if want := 6256; worse != want {
		t.Errorf("greedy is worse for %d sets, want %d, which the README quotes", worse, want)
	}

	// The rows bc, abc, bd, abd and acd, with a as bit 0 and d as bit 3.
	var example int
	for _, v := range []int{0b0110, 0b0111, 0b1010, 0b1011, 0b1101} {
		example |= 1 << (v - 1)
	}
	if got := least(example); got != 5 {
		t.Errorf("the example needs %d XORs, the README says 5", got)
	}
	t.Logf("the example rows: greedy %d XORs, least %d", greedy(example), least(example))
}
