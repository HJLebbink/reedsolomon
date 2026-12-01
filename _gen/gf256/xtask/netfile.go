// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The committed XOR networks of the coefficient-bit family.
//
// The network of a shape normally follows from the greedy pass of cbit.go. It can also be written
// down in a text file, which lets a search spend its time on the network instead of on the
// generator: the file of a shape lives in `_gen/gf256/nets`, `xtask lower` reads it and checks it
// against the matrix product of the shape before it writes a kernel from it, and `xtask search
// net` writes these files.
//
// A shape has up to two files, one per kind of XOR its targets have. A binary network holds only
// binary XORs, for the targets that XOR two registers per instruction. A ternary network also holds
// ternary XORs, for the targets that XOR three registers in one instruction. The kind ends the name
// of the file, as in 12x4-2-binary.txt and 12x4-2-ternary.txt.
//
// The format: blank lines and lines that start with a `#` are ignored, the first two lines that
// are not give the shape and the beta of every output, and every later line names one signal:
//
//	shape 12x4                  the counts of inputs and outputs of the network
//	beta 145 145 145 145        the field element that folds the levels of each output
//	t0 = xor in0 in2            a binary or a ternary XOR
//	t1 = xor t0 in8 in11
//	h0_7 = t1                   the Horner value of output 0 and level 7
//	m0_7 = mul h0_7             the multiply by beta 0 of that value, which level 6 reads
//	h0_6 = xor t3 m0_7          the value of the level below, folded with the multiply
//	h3_6 = h0_6                 an output that shares the Horner step of a level
//	out0 = h0_0                 the signal of an output of the shape
//
// An operand is `zero`, the constant zero, `in<j>` for the input register j, or a name that an
// earlier line defined. A gate holds one to three operands: one names a signal that is already
// there, two are a binary XOR and three a ternary XOR. A binary network holds no ternary XOR. The
// line of a multiply names its signal `m<i>_<k>`, which is the multiply by the beta of output i of
// the Horner value of output i and level k, so the constant comes from the beta and a file cannot
// name another one. The line of a Horner value names its signal `h<i>_<k>`: the XOR sum of the
// inputs whose coefficient in output i holds the coordinate bit k, XORed with the multiply of the
// value one level above. `out<i>` must name the same signal as `h<i>_0`.
//
// A file that fails a check is an error of the lowering, not a fallback to the greedy pass: the
// coefficients a kernel was built from would then be unknown, which is worse than a slower kernel.

package main

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// cbitNetsDirName is the directory of _gen/gf256 that holds the committed networks.
const cbitNetsDirName = "nets"

// cbitXor is the kind of XOR a network may hold, which is the kind the targets of its kernels have.
type cbitXor int

const (
	// cbitBinary networks hold only binary XORs, for the targets without a ternary XOR: AVX2, GFNI
	// on 256-bit registers, and NEON without SHA3.
	cbitBinary cbitXor = iota
	// cbitTernary networks also hold ternary XORs, for the targets that do one in one instruction:
	// vpternlogq on AVX-512, and eor3 on NEON with SHA3.
	cbitTernary
)

// String returns the kind as the name of a file and the -xor flags write it.
func (k cbitXor) String() string {
	if k == cbitTernary {
		return "ternary"
	}
	return "binary"
}

// parseCbitXor reads the kind of XOR that a flag names.
func parseCbitXor(s string) (cbitXor, bool) {
	switch s {
	case "binary":
		return cbitBinary, true
	case "ternary":
		return cbitTernary, true
	}
	return 0, false
}

// cbitNetFileName returns the name of the committed network of the shape for a kind of XOR: the
// shape, the basis its outputs fold their levels with, which is the shared beta of the shape or the
// betas of its four outputs separated by dots, and the kind.
func cbitNetFileName(s cbitShape, kind cbitXor) string {
	if b, ok := s.singleBeta(); ok {
		return fmt.Sprintf("%dx%d-%d-%s.txt", s.inputs, cbitOutputs, b, kind)
	}
	return fmt.Sprintf("%dx%d-%s-%s.txt", s.inputs, cbitOutputs,
		strings.ReplaceAll(cbitBetaText(s.betas[:]), " ", "."), kind)
}

// cbitBetaText writes the beta of every output the way the beta line of a file of the nets directory
// holds them, one number per output separated by a space, which is what the reader of that line
// splits on.
func cbitBetaText(betas []byte) string {
	parts := make([]string, len(betas))
	for i, b := range betas {
		parts[i] = strconv.Itoa(int(b))
	}
	return strings.Join(parts, " ")
}

// cbitZeroSignals returns k signals that name nothing, for the rows of a network only whose Horner
// values were written down.
func cbitZeroSignals(k int) []int {
	sigs := make([]int, k)
	for i := range sigs {
		sigs[i] = zeroSignal
	}
	return sigs
}

// cbitNetPath returns the file a shape reads its network of a kind of XOR from, which is the empty
// string when no directory of networks is known.
func cbitNetPath(dir string, s cbitShape, kind cbitXor) string {
	if dir == "" {
		return ""
	}
	return filepath.Join(dir, cbitNetFileName(s, kind))
}

// cbitNetEntry is one naming line of a network file.
type cbitNetEntry struct {
	// name is the signal the line defines.
	name string
	// rhs names the operands of an XOR gate, or the one signal a multiply or a copy reads.
	rhs []string
	// mul tells a multiply from an XOR gate, and xor tells a gate from a line that copies a signal
	// an earlier line already produced, which is how two outputs say that they share a value.
	mul bool
	xor bool
	// line is the line of the file the entry came from, for the error that names it.
	line int
}

// cbitNetFile is a parsed network file.
type cbitNetFile struct {
	inputs, outputs int
	betas           []byte
	entries         []cbitNetEntry
}

// readCbitNetFile parses the network file of a path.
func readCbitNetFile(path string) (*cbitNetFile, error) {
	text, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return parseCbitNetText(filepath.Base(path), string(text))
}

// parseCbitNetText parses the text of a network file, naming it name in the errors it reports.
func parseCbitNetText(name, text string) (*cbitNetFile, error) {
	nf := &cbitNetFile{}
	var bad []string
	fail := func(line int, format string, args ...any) {
		bad = append(bad, fmt.Sprintf("%s:%d: %s", name, line, fmt.Sprintf(format, args...)))
	}
	header := 0
	defined := map[string]bool{}
	for i, raw := range splitLines(string(text)) {
		no, line := i+1, strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if header < 2 {
			// The two header lines come first: the shape and the beta of every output.
			field := strings.Fields(line)
			switch {
			case field[0] == "shape" && len(field) == 2 && nf.inputs == 0:
				in, out, ok := parseShapeName(field[1])
				if !ok {
					fail(no, "%q is no shape", field[1])
					continue
				}
				nf.inputs, nf.outputs = in, out
			case field[0] == "beta" && nf.betas == nil:
				if len(field) != cbitOutputs+1 {
					fail(no, "beta names %d outputs, want %d", len(field)-1, cbitOutputs)
					continue
				}
				for _, f := range field[1:] {
					v, err := strconv.Atoi(f)
					if err != nil || v < 1 || v > 255 {
						fail(no, "%q is no field element", f)
						continue
					}
					nf.betas = append(nf.betas, byte(v))
				}
				if len(nf.betas) != cbitOutputs {
					fail(no, "%q is no beta line", line)
					continue
				}
			default:
				fail(no, "%q is neither the shape nor the beta line of a network", line)
				continue
			}
			header++
			continue
		}
		name, rhs, ok := strings.Cut(line, "=")
		if !ok {
			fail(no, "%q holds no =", line)
			continue
		}
		e := cbitNetEntry{name: strings.TrimSpace(name), line: no}
		fields := strings.Fields(rhs)
		switch {
		case len(fields) == 0:
			fail(no, "%q holds nothing after =", line)
			continue
		case fields[0] == "xor":
			e.xor = true
			e.rhs = fields[1:]
		case fields[0] == "mul":
			e.mul = true
			e.rhs = fields[1:]
		default:
			// A bare name copies a signal that is already there.
			e.rhs = fields
		}
		// A gate has two or three operands, which is what one instruction of the target is; a
		// multiply and a copy read one signal.
		n := len(e.rhs)
		if (e.mul || !e.xor) && n != 1 {
			fail(no, "%q reads %d signals, want 1", line, n)
			continue
		}
		if e.xor && (n < 2 || n > 3) {
			fail(no, "%q is an XOR gate of %d operands, want 2 or 3", line, n)
			continue
		}
		// The name of a multiply says which output and level it multiplies, so that no file can call
		// an XOR gate by the name of a multiply and have the reader agree with it. A line of that
		// name is either the multiply itself or the signal of the multiply another line already
		// wrote, which is how two outputs say that one instruction serves them both.
		if i, k, ok := cbitSlotName(e.name, "m"); ok {
			switch {
			case e.xor:
				fail(no, "%q is an XOR gate, though its name is the multiply of output %d and level %d",
					e.name, i, k)
				continue
			case k == 0:
				fail(no, "%q names the multiply of level %d, which no level reads", e.name, k)
				continue
			}
		} else if e.mul {
			fail(no, "%q multiplies with the name %q: the name of a multiply is m<i>_<k>", line, e.name)
			continue
		}
		if defined[e.name] {
			fail(no, "%q is defined twice", e.name)
			continue
		}
		// Every operand is the constant zero, an input register of the shape, or a signal a line
		// above this one defined.
		wrong := false
		for _, operand := range e.rhs {
			if operand == "zero" || defined[operand] {
				continue
			}
			if num, ok := strings.CutPrefix(operand, "in"); ok {
				if input, err := strconv.Atoi(num); err == nil && input >= 0 && input < nf.inputs {
					continue
				}
			}
			fail(no, "%q of %q names no signal that an earlier line defined", operand, e.name)
			wrong = true
		}
		if wrong {
			continue
		}
		defined[e.name] = true
		nf.entries = append(nf.entries, e)
	}
	if len(bad) > 0 {
		return nil, fmt.Errorf("%s", strings.Join(bad, "\n"))
	}
	if nf.inputs == 0 || nf.betas == nil {
		return nil, fmt.Errorf("%s: the file holds no shape or no beta line", name)
	}
	return nf, nil
}

// parseShapeName reads the "12x4" of a shape line.
func parseShapeName(s string) (int, int, bool) {
	in, out, ok := strings.Cut(s, "x")
	if !ok {
		return 0, 0, false
	}
	a, err := strconv.Atoi(in)
	if err != nil {
		return 0, 0, false
	}
	b, err := strconv.Atoi(out)
	if err != nil {
		return 0, 0, false
	}
	return a, b, true
}

// signalOf returns the signal an operand of a network file names. `zero` is the constant zero,
// `in<j>` an input register, and every other name a signal an earlier line of the file defined.
func (nf *cbitNetFile) signalOf(sig map[string]int, name string) (int, error) {
	switch {
	case name == "zero":
		return zeroSignal, nil
	case strings.HasPrefix(name, "in"):
		j, err := strconv.Atoi(name[2:])
		if err != nil || j < 0 || j >= nf.inputs {
			return 0, fmt.Errorf("%q names no input register", name)
		}
		return j, nil
	}
	s, ok := sig[name]
	if !ok {
		return 0, fmt.Errorf("%q names no signal that an earlier line defined", name)
	}
	return s, nil
}

// cbitNetFromFile returns the network the parsed file describes for the coefficients and the betas
// of a shape. Every gate of the file becomes an operation of the network, the Horner values of
// every level become its groups, and its counts are those of the operations an output reaches.
func cbitNetFromFile(nf *cbitNetFile, coef [][]byte, betas []byte) (*cbitNet, error) {
	if nf.inputs != len(coef[0]) || nf.outputs != len(coef) {
		return nil, fmt.Errorf("the file is for %dx%d, want %dx%d",
			nf.inputs, nf.outputs, len(coef[0]), len(coef))
	}
	for i, b := range nf.betas {
		if b != betas[i] {
			return nil, fmt.Errorf("output %d folds its levels with beta %d, want %d", i, b, betas[i])
		}
	}
	n := &cbitNet{
		inputs:  len(coef[0]),
		outputs: len(coef),
		coef:    coef,
		beta:    betas,
		seen:    map[cbitKey]int{},
	}
	n.y = make([][]int, n.outputs)
	n.id = make([][]int, n.outputs)
	n.group = make([][]*cbitGroup, n.outputs)
	n.out = make([]int, n.outputs)
	for i := range n.outputs {
		// A file names the Horner values and never the sum of a row on its own, so no row of its
		// own is a signal of the network; cbitRows writes the id of every row.
		n.y[i] = cbitZeroSignals(8)
		n.id[i] = make([]int, 8)
		n.group[i] = make([]*cbitGroup, 8)
	}
	n.cbitRows()

	// The operations of the file, in the order of its lines, which is an order in which the
	// operands of every line precede the line that reads them.
	sig := map[string]int{}
	for _, e := range nf.entries {
		if _, dup := sig[e.name]; dup {
			return nil, fmt.Errorf("line %d defines %q twice", e.line, e.name)
		}
		ops := make([]int, 0, len(e.rhs))
		for _, name := range e.rhs {
			s, err := nf.signalOf(sig, name)
			if err != nil {
				return nil, fmt.Errorf("line %d, %s: %w", e.line, e.name, err)
			}
			ops = append(ops, s)
		}
		if e.mul {
			i, k, ok := cbitSlotName(e.name, "m")
			if !ok {
				return nil, fmt.Errorf("line %d: %q is no multiply: the name of one is m<i>_<k>",
					e.line, e.name)
			}
			if k == 0 || k > 7 {
				return nil, fmt.Errorf("line %d: %q multiplies the value of level %d, which no level reads",
					e.line, e.name, k)
			}
			sig[e.name] = n.mulOf(ops[0], betas[i])
			continue
		}
		sig[e.name] = n.xorOfSignals(ops)
	}

	// The Horner steps. Two outputs share the step of a level when the value of that level and the
	// multiply that feeds it are both the same signal, which is what one group records.
	for k := 7; k >= 0; k-- {
		here := map[[2]int]*cbitGroup{}
		for i := range n.outputs {
			h, ok := sig[fmt.Sprintf("h%d_%d", i, k)]
			if !ok {
				return nil, fmt.Errorf("the file holds no Horner value h%d_%d", i, k)
			}
			dbl := zeroSignal
			if k < 7 {
				// A file leaves the name of a multiply out when the value it multiplies is
				// the constant zero, which is the only case that asks for no instruction.
				if s, ok := sig[fmt.Sprintf("m%d_%d", i, k+1)]; ok {
					if s != zeroSignal {
						if s < n.inputs || !n.ops[s-n.inputs].mul {
							return nil, fmt.Errorf("m%d_%d names a signal that is no multiply", i, k+1)
						}
						dbl = s
					}
				}
			}
			key := [2]int{h, dbl}
			g, ok := here[key]
			if !ok {
				g = &cbitGroup{dbl: dbl, h: h}
				here[key] = g
				n.groups[k] = append(n.groups[k], g)
			}
			n.group[i][k] = g
			if k == 0 {
				n.out[i] = h
			}
		}
	}
	for i := range n.outputs {
		o, ok := sig[fmt.Sprintf("out%d", i)]
		if !ok {
			return nil, fmt.Errorf("the file holds no output out%d", i)
		}
		if o != n.out[i] {
			return nil, fmt.Errorf("out%d names another signal than h%d_0", i, i)
		}
	}
	n.countLive()
	n.xors, n.horners, n.muls = n.xor2+n.xor3, 0, n.mulLive
	return n, nil
}

// cbitSlotName reads the output and the level out of the name of a Horner value or a multiply of
// one, `m3_5` and `h3_5` both naming output 3 and level 5.
func cbitSlotName(name, prefix string) (int, int, bool) {
	i, k, ok := strings.Cut(name, "_")
	if !ok || !strings.HasPrefix(i, prefix) {
		return 0, 0, false
	}
	out, err := strconv.Atoi(i[len(prefix):])
	if err != nil {
		return 0, 0, false
	}
	lvl, err := strconv.Atoi(k)
	if err != nil || lvl < 0 || lvl > 7 {
		return 0, 0, false
	}
	return out, lvl, true
}

// cbitRows counts the ones of the eight rows of every output and the distinct sets of input
// registers those rows ask for, which is what a network of the family has to build.
func (n *cbitNet) cbitRows() {
	ids := map[string]int{}
	for i := range n.outputs {
		coord := cbitCoords(n.beta[i])
		for k := range 8 {
			var set []int
			for j := range n.inputs {
				if coord[n.coef[i][j]]&(1<<k) != 0 {
					set = append(set, j)
				}
			}
			n.ones += len(set)
			if len(set) == 0 {
				n.id[i][k] = -1
				continue
			}
			key := intsKey(set)
			if _, ok := ids[key]; !ok {
				ids[key] = len(ids)
			}
			n.id[i][k] = ids[key]
		}
	}
	n.distinct = len(ids)
}

// countLive counts what an output of the shape reaches: the XOR gates by width and the multiplies.
// A gate no output reaches was written down without a use and costs nothing, because the emitter
// writes the operations the outputs of the shape ask for and nothing else.
func (n *cbitNet) countLive() {
	live := make([]bool, len(n.ops))
	var mark func(signal int)
	mark = func(signal int) {
		if signal == zeroSignal || signal < n.inputs {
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
			if n.ops[i].three {
				mark(n.ops[i].src[2])
			}
		}
	}
	for _, signal := range n.out {
		mark(signal)
	}
	n.xor2, n.xor3, n.mulLive = 0, 0, 0
	n.live = live
	for i, op := range n.ops {
		if !live[i] {
			continue
		}
		switch {
		case op.mul:
			n.mulLive++
		case op.three:
			n.xor3++
		default:
			n.xor2++
		}
	}
}

// evalWord returns the value of every signal of the network on one word of every input, which is
// one eight byte block of a shard.
func (n *cbitNet) evalWord(in []uint64) []uint64 {
	val := make([]uint64, n.inputs+len(n.ops))
	copy(val, in)
	for i, op := range n.ops {
		switch {
		case op.mul:
			val[n.inputs+i] = gfMulWord(op.cst, val[op.src[0]])
		case op.three:
			val[n.inputs+i] = val[op.src[0]] ^ val[op.src[1]] ^ val[op.src[2]]
		default:
			val[n.inputs+i] = val[op.src[0]] ^ val[op.src[1]]
		}
	}
	return val
}

// valueAt returns the word a signal holds in the table of evalWord.
func (n *cbitNet) valueAt(val []uint64, s int) uint64 {
	if s == zeroSignal {
		return 0
	}
	return val[s]
}

// naiveWord returns the word output i must hold on the words of one block: every input word
// multiplied by its coefficient, XORed together, the way the package multiplies.
func (n *cbitNet) naiveWord(in []uint64, i int) uint64 {
	var out uint64
	for b := range 8 {
		var v byte
		for j := range n.inputs {
			v ^= gfMul(n.coef[i][j], byte(in[j]>>(8*b)))
		}
		out |= uint64(v) << (8 * b)
	}
	return out
}

// checkCbitNet reports whether the network writes what the matrix of the shape says it should.
//
// Every operation of a network is linear over GF(2), so a network is a linear map from the input
// bits to the output bits, and two linear maps that agree on every basis vector agree everywhere.
// The check therefore runs the network on every single bit of every input register, which settles
// the map instead of sampling it, and adds random words on top, which read the inputs together the
// way a kernel does.
func checkCbitNet(n *cbitNet) error {
	if len(n.out) != n.outputs || len(n.coef) != n.outputs {
		return fmt.Errorf("the network holds %d outputs for %d rows of coefficients",
			len(n.out), len(n.coef))
	}
	probe := func(in []uint64) error {
		val := n.evalWord(in)
		for i := range n.outputs {
			if got, want := n.valueAt(val, n.out[i]), n.naiveWord(in, i); got != want {
				return fmt.Errorf("output %d of the inputs %#016x: got %#016x, want %#016x",
					i, in, got, want)
			}
		}
		return nil
	}
	for j := range n.inputs {
		for b := range 64 {
			in := make([]uint64, n.inputs)
			in[j] = uint64(1) << b
			if err := probe(in); err != nil {
				return fmt.Errorf("input %d, bit %d: %w", j, b, err)
			}
		}
	}
	r := newCbitRand(0x5eed)
	for round := range 400 {
		in := make([]uint64, n.inputs)
		for j := range in {
			in[j] = r.Uint64()
		}
		if round%4 == 0 {
			// A few bytes of few bits, so that a term dropped from one level shows.
			for j := range in {
				in[j] &= 0x0101010101010101 << (round % 8)
			}
		}
		if err := probe(in); err != nil {
			return fmt.Errorf("random round %d: %w", round, err)
		}
	}
	return nil
}

// loadCbitNet returns the network of the shape and kind of XOR that the committed file of the
// directory describes, and whether the directory holds one. The network is checked against the
// matrix of the shape, so that a file written by hand or damaged is an error rather than a kernel
// that writes other bytes, and a binary network is checked to hold no ternary XOR.
func loadCbitNet(dir string, s cbitShape, kind cbitXor, coef [][]byte) (*cbitNet, bool, error) {
	path := cbitNetPath(dir, s, kind)
	if path == "" {
		return nil, false, nil
	}
	if _, err := os.Stat(path); err != nil {
		if os.IsNotExist(err) {
			return nil, false, nil
		}
		return nil, false, err
	}
	nf, err := readCbitNetFile(path)
	if err != nil {
		return nil, true, err
	}
	betas := s.betaSlice()
	n, err := cbitNetFromFile(nf, coef, betas)
	if err != nil {
		return nil, true, fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	n.path = path
	if kind == cbitBinary && n.xor3 > 0 {
		return nil, true, fmt.Errorf("%s: a binary network holds %d ternary XORs", filepath.Base(path), n.xor3)
	}
	if err := checkCbitNet(n); err != nil {
		return nil, true, fmt.Errorf("%s: the network writes no matrix: %w", filepath.Base(path), err)
	}
	return n, true, nil
}

// cbitNetOfShape returns the network a kernel of the shape is generated from on the targets of a
// kind of XOR: the committed file when the directory of networks holds one for the shape and kind,
// the greedy pass otherwise. The greedy pass builds binary XORs only, so it serves both kinds.
func cbitNetOfShape(dir string, s cbitShape, kind cbitXor) (*cbitNet, bool, error) {
	coef := s.coef()
	n, fromFile, err := loadCbitNet(dir, s, kind, coef)
	if err != nil || fromFile {
		return n, fromFile, err
	}
	betas := s.betaSlice()
	n = buildCbitNet(coef, betas)
	n.countLive()
	return n, false, nil
}

// newCbitRand returns the random source of a search or a check, which is the same for the same
// seed on every machine.
func newCbitRand(seed uint64) *rand.Rand {
	return rand.New(rand.NewPCG(seed^0x9e3779b97f4a7c15, seed*0xff51afd7ed558ccd))
}

// cbitNetText renders a network in the format of a file of the nets directory, so that a search can
// write what it found and the lowering can read it back. The gates come in the order of the
// operations that produced them, every Horner value and every multiply of every level follows from
// the top down, and the outputs come last. The kind of XOR only names the targets in the comment.
func cbitNetText(s cbitShape, kind cbitXor, n *cbitNet) string {
	if n.live == nil {
		n.countLive()
	}
	// The name of a signal: an input register by its number, a multiply by the output and the
	// level whose value it multiplies, a Horner value by its output and level, and anything else
	// by the number of a gate. A signal that several slots share keeps the first name it was given,
	// and the slots that come after it name that name instead, which is how a file says that two
	// outputs take the same step of a level.
	name := make([]string, n.inputs+len(n.ops))
	for j := range n.inputs {
		name[j] = fmt.Sprintf("in%d", j)
	}
	defined := map[int]bool{}
	for i := range n.outputs {
		for k := 1; k <= 7; k++ {
			g := n.group[i][k-1]
			if g == nil || g.dbl == zeroSignal || name[g.dbl] != "" {
				continue
			}
			name[g.dbl] = fmt.Sprintf("m%d_%d", i, k)
			defined[g.dbl] = true
		}
	}
	for k := 7; k >= 0; k-- {
		for i := range n.outputs {
			g := n.group[i][k]
			if g == nil || g.h == zeroSignal || name[g.h] != "" {
				continue
			}
			name[g.h] = fmt.Sprintf("h%d_%d", i, k)
			defined[g.h] = true
		}
	}
	next := 0
	for i := range n.ops {
		sig := n.inputs + i
		if name[sig] == "" {
			name[sig] = fmt.Sprintf("g%d", next)
			next++
		}
	}
	// The name of an operand, which is `zero` for the signal no gate produces.
	sig := func(s int) string {
		if s == zeroSignal {
			return "zero"
		}
		return name[s]
	}

	var b strings.Builder
	fmt.Fprintf(&b, "# %s coefficient-bit XOR network of %d inputs and %d outputs of the default\n",
		kind, s.inputs, cbitOutputs)
	fmt.Fprintf(&b, "# encode matrix, folded with beta %s: %d XORs, %d of them ternary, and\n",
		s.betasLine(), n.xor2+n.xor3, n.xor3)
	fmt.Fprintf(&b, "# %d multiplies per data vector. Written by go run ./gf256/xtask search net and\n",
		n.mulLive)
	fmt.Fprintf(&b, "# read by go run ./gf256/xtask lower, which checks it against the matrix.\n")
	fmt.Fprintf(&b, "shape %dx%d\n", s.inputs, cbitOutputs)
	fmt.Fprintf(&b, "beta %s\n", cbitBetaText(n.beta))
	for i, op := range n.ops {
		if !n.live[i] {
			continue
		}
		at := n.inputs + i
		if op.mul {
			fmt.Fprintf(&b, "%s = mul %s\n", name[at], sig(op.src[0]))
			continue
		}
		ops := []string{sig(op.src[0]), sig(op.src[1])}
		if op.three {
			ops = append(ops, sig(op.src[2]))
		}
		fmt.Fprintf(&b, "%s = xor %s\n", name[at], strings.Join(ops, " "))
	}
	// The lines that name a signal some other line already produced: a Horner value that is a row
	// of one input or the multiply of the level above, and every value or multiply a second output
	// takes from the first.
	for k := 7; k >= 0; k-- {
		for i := range n.outputs {
			g := n.group[i][k]
			if g == nil || defined[g.h] && name[g.h] == fmt.Sprintf("h%d_%d", i, k) {
				continue
			}
			fmt.Fprintf(&b, "h%d_%d = %s\n", i, k, sig(g.h))
		}
	}
	for i := range n.outputs {
		for k := 1; k <= 7; k++ {
			g := n.group[i][k-1]
			if g == nil || defined[g.dbl] && name[g.dbl] == fmt.Sprintf("m%d_%d", i, k) {
				continue
			}
			fmt.Fprintf(&b, "m%d_%d = %s\n", i, k, sig(g.dbl))
		}
	}
	for i := range n.outputs {
		fmt.Fprintf(&b, "out%d = h%d_0\n", i, i)
	}
	return b.String()
}
