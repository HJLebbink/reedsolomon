// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The search for the XOR network of a shape of the coefficient-bit family.
//
// The greedy pass of cbit.go builds the XOR sum of every coefficient row on its own and only then
// folds the levels of an output together, so a gate that two levels would share is built twice. The
// search here asks one question instead: what does it cost to write down every Horner value of the
// shape at once. The value of output i and level k is the XOR sum of the inputs whose coefficient in
// that output holds coordinate bit k, together with the multiply by the beta of the value one level
// above, so every value is a set of atoms, an atom being an input register or one of those
// multiplies. Two values that ask for the same set of atoms share the gates that build them, whatever
// level or output they belong to, which is what the search exploits: it adds one gate at a time,
// always the gate that shortens the sums of the values the most, until every value stands as one atom
// or one gate.
//
// The multiplies of the Horner rule enter the same set of atoms: the values that a pair of outputs
// reaches together are the same value, so the multiply under them is one instruction for both, and
// the union-find of newCbitJob is what finds those pairs.
//
// The greedy is run many times over with the random source of the seed, once in a while taking the
// gate of the tier below the best so that the runs differ, and the best network of a run is destroyed
// and rebuilt a number of times to look for a cheaper one. The seed decides every choice, so the same
// seed writes the same network on every machine.

package main

import (
	"fmt"
	"math/bits"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// cbitSrcLim is the greatest count of values of one sum the search takes as operands of a gate, and
// cbitRuinRounds and cbitRuinMax are the settings of the destruction that looks for a cheaper network
// around the best network of a round.
const (
	cbitSrcLim     = 10
	cbitRuinRounds = 24
	cbitRuinMax    = 4
)

// cbitJob is the joint XOR problem of one shape: the Horner value of every output and level as a set
// of atoms, where an atom is an input register or the multiply by the beta of a Horner value.
type cbitJob struct {
	inputs, outputs int
	coef            [][]byte
	beta            []byte

	// mask[i][k] is the set of atoms the Horner value of output i and level k is the XOR of, and
	// live[i][k] says whether that value is worth a multiply at all. rep[i][k] numbers the
	// multiply that two slots ask for as one atom, and owner[r] is the first slot of atom r.
	mask  [][]uint64
	live  [][]bool
	rep   [][]int
	owner []int

	// cid[i*8+k] is the atom the multiply of the value of output i and level k is in, or -1 for a
	// value no output multiplies.
	cid []int

	// targets are the distinct values that need at least one gate, and vals is the pool of atoms a
	// network builds on: one bit each, the inputs first, then one per multiply.
	targets []uint64
	vals    []uint64
	valOf   map[uint64]int
}

// newCbitJob returns the joint problem of the coefficients and the betas of a shape.
func newCbitJob(coef [][]byte, betas []byte) *cbitJob {
	j := &cbitJob{
		inputs:  len(coef[0]),
		outputs: len(coef),
		coef:    coef,
		beta:    betas,
		valOf:   map[uint64]int{},
	}
	j.mask = make([][]uint64, j.outputs)
	j.live = make([][]bool, j.outputs)
	j.rep = make([][]int, j.outputs)
	for i := range j.outputs {
		j.mask[i] = make([]uint64, 8)
		j.live[i] = make([]bool, 8)
		j.rep[i] = make([]int, 8)
		for k := range 8 {
			j.rep[i][k] = -1
		}
	}
	// The rows of the outputs: the inputs whose coefficient holds the coordinate bit of the level.
	row := make([][]uint64, j.outputs)
	for i := range j.outputs {
		row[i] = make([]uint64, 8)
		coord := cbitCoords(betas[i])
		for k := range 8 {
			var set uint64
			for input := range j.inputs {
				if coord[coef[i][input]]&(1<<k) != 0 {
					set |= 1 << uint(input)
				}
			}
			row[i][k] = set
		}
	}

	// The value of a level is its row plus the multiply of the value one level above, and the
	// multiply of two slots is the same work when both the value and the constant agree. Which slots
	// agree depends on the values, which depends on which slots agree, so both are settled together.
	set := newCbitUF(j.outputs * 8)
	for {
		j.masks(row, set.find)
		if !j.unify(set) {
			break
		}
	}
	// Whether a value is worth a multiply stands on its rows alone and not on the numbering of the
	// atoms, so the live slots are settled first and only the classes that hold one get a number.
	// The values that need no multiply are left unnumbered: no atom is wasted on them, and no atom
	// of the pool stands for nothing.
	j.masks(row, set.find)
	live := make([]bool, j.outputs*8)
	for slot := range live {
		live[slot] = j.mask[slot/8][slot%8] != 0
	}
	j.cid = make([]int, j.outputs*8)
	owner := []int{}
	cls := map[int]int{}
	for slot := range j.cid {
		j.cid[slot] = -1
		if !live[slot] {
			continue
		}
		r := set.find(slot)
		c, ok := cls[r]
		if !ok {
			c = len(owner)
			cls[r] = c
			owner = append(owner, -1)
		}
		j.cid[slot] = c
		if owner[c] < 0 {
			owner[c] = slot
		}
	}
	j.masks(row, j.classOf)
	for i := range j.outputs {
		for k := range 8 {
			j.live[i][k] = j.mask[i][k] != 0
			if j.live[i][k] {
				j.rep[i][k] = j.cid[i*8+k]
			}
		}
	}
	j.owner = owner

	seen := map[uint64]bool{}
	for i := range j.outputs {
		for k := range 8 {
			m := j.mask[i][k]
			if m == 0 || bits.OnesCount64(m) < 2 || seen[m] {
				continue
			}
			seen[m] = true
			j.targets = append(j.targets, m)
		}
	}
	sort.Slice(j.targets, func(a, b int) bool {
		pa, pb := bits.OnesCount64(j.targets[a]), bits.OnesCount64(j.targets[b])
		if pa != pb {
			return pa < pb
		}
		return j.targets[a] < j.targets[b]
	})

	// The pool of atoms: the input registers, then the multiply of every class, which are numbered
	// in order, so that the atom of class r is the value at the position inputs+r of the pool.
	j.vals = make([]uint64, 0, j.inputs+len(owner))
	for b := range j.inputs {
		j.vals = append(j.vals, uint64(1)<<uint(b))
	}
	for r := range owner {
		j.vals = append(j.vals, uint64(1)<<uint(j.inputs+r))
	}
	for v, m := range j.vals {
		j.valOf[m] = v
	}
	return j
}

// classOf returns the atom a slot multiplies into, which is the position of that multiply in the
// pool of the job. Only a value another value multiplies has one.
func (j *cbitJob) classOf(slot int) int {
	if j.cid[slot] < 0 {
		panic("the multiply of a value no output reads feeds a value one reads")
	}
	return j.cid[slot]
}

// masks computes the atom set of every Horner value from the classes of the multiplies.
func (j *cbitJob) masks(row [][]uint64, cls func(slot int) int) {
	for i := range j.outputs {
		j.mask[i][7] = row[i][7]
		for k := 6; k >= 0; k-- {
			m := row[i][k]
			if up := j.mask[i][k+1]; up != 0 {
				m |= 1 << uint(j.inputs+cls(i*8+k+1))
			}
			j.mask[i][k] = m
		}
	}
}

// unify joins the multiply slots whose value and constant agree, and reports whether it joined any.
func (j *cbitJob) unify(set *cbitUF) bool {
	changed := false
	n := j.outputs * 8
	for a := range n {
		ai, ak := a/8, a%8
		if j.mask[ai][ak] == 0 {
			continue
		}
		for b := a + 1; b < n; b++ {
			bi, bk := b/8, b%8
			if j.mask[bi][bk] != j.mask[ai][ak] || j.beta[ai] != j.beta[bi] {
				continue
			}
			if set.union(a, b) {
				changed = true
			}
		}
	}
	return changed
}

// mulSlot returns the output and the level of the first slot that asks for the multiply behind the
// pool value v, which is the multiply a network writes for that atom.
func (j *cbitJob) mulSlot(v int) (int, int, bool) {
	r := v - j.inputs
	if r < 0 || r >= len(j.owner) || j.owner[r] < 0 {
		return 0, 0, false
	}
	return j.owner[r] / 8, j.owner[r] % 8, true
}

// cbitUF is the union-find of the multiply slots of a job.
type cbitUF struct {
	p []int
}

func newCbitUF(n int) *cbitUF {
	u := &cbitUF{p: make([]int, n)}
	for i := range u.p {
		u.p[i] = i
	}
	return u
}

func (u *cbitUF) find(x int) int {
	for u.p[x] != x {
		u.p[x] = u.p[u.p[x]]
		x = u.p[x]
	}
	return x
}

func (u *cbitUF) union(a, b int) bool {
	ra, rb := u.find(a), u.find(b)
	if ra == rb {
		return false
	}
	if ra < rb {
		u.p[rb] = ra
	} else {
		u.p[ra] = rb
	}
	return true
}

// cbitGate is one XOR instruction of a searched network over the atom pool, held by the sets of atoms
// of its operands and of its result, so that a network can be rebuilt without the numbering of the
// run that found it.
type cbitGate struct {
	ops []uint64
	out uint64
}

// cbitGreedy is one run of the constructive search over the pool of a job.
type cbitGreedy struct {
	j      *cbitJob
	vals   []uint64
	valIdx map[uint64]int
	gates  []cbitGate

	// pieces[ti] are the values the sum of target ti is cut into, and done[ti] says that one of them
	// is the whole target, in which case nLeft counts what is left to reach.
	pieces [][]int
	done   []bool
	nLeft  int
	srcLim int
	mix    float64
	rnd    *rand.Rand

	// kind is the kind of XOR the run may add: binary XORs only, or ternary XORs as well.
	kind cbitXor
}

// newCbitGreedy returns the search of a job at its start, where every target is a sum of atoms.
func newCbitGreedy(j *cbitJob, kind cbitXor, srcLim int, rnd *rand.Rand, mix float64) *cbitGreedy {
	g := &cbitGreedy{j: j, kind: kind, srcLim: srcLim, rnd: rnd, mix: mix}
	g.vals = append([]uint64{}, j.vals...)
	g.valIdx = make(map[uint64]int, len(g.vals)+64)
	for v, m := range g.vals {
		g.valIdx[m] = v
	}
	g.pieces = make([][]int, len(j.targets))
	g.done = make([]bool, len(j.targets))
	g.nLeft = len(j.targets)
	for ti := range j.targets {
		g.pieces[ti] = g.cover(ti, 0)
	}
	return g
}

// rebuild returns the search of a job with the gates it can build already in its pool, skipping the
// gates whose operands a ruin took away, which is how a network is rebuilt around the gates that
// survived.
func (j *cbitJob) rebuild(gates []cbitGate, kind cbitXor, srcLim int, rnd *rand.Rand, mix float64) *cbitGreedy {
	g := newCbitGreedy(j, kind, srcLim, rnd, mix)
	for _, gt := range gates {
		ops := make([]int, 0, len(gt.ops))
		ok := len(gt.ops) >= 2
		for _, om := range gt.ops {
			v, found := g.valIdx[om]
			if !found {
				ok = false
				break
			}
			ops = append(ops, v)
		}
		if !ok {
			continue
		}
		var m uint64
		for _, om := range gt.ops {
			m ^= om
		}
		if m == 0 {
			continue
		}
		g.add(m, ops)
	}
	return g
}

// subs returns the values of the pool that are a subset of a target, with the value -1 for the trial
// value extra when that one is a subset too.
func (g *cbitGreedy) subs(ti int, extra uint64) []int {
	t := g.j.targets[ti]
	out := make([]int, 0, 16)
	for v, m := range g.vals {
		if t&m == m {
			out = append(out, v)
		}
	}
	if extra != 0 && t&extra == extra {
		out = append(out, -1)
	}
	return out
}

// maskOf returns the set of atoms of a value of the pool, or of the trial value behind the value -1.
func (g *cbitGreedy) maskOf(v int, extra uint64) uint64 {
	if v == -1 {
		return extra
	}
	return g.vals[v]
}

// cover cuts the sum of a target into as few values of the pool as it finds, always taking the widest
// subset of what is left. A target that is a value of the pool itself comes out as one piece.
func (g *cbitGreedy) cover(ti int, extra uint64) []int {
	subs := g.subs(ti, extra)
	res := g.j.targets[ti]
	var out []int
	for res != 0 {
		best, bestN, bestM := -2, 0, uint64(0)
		for _, v := range subs {
			m := g.maskOf(v, extra)
			if m&res != m {
				continue
			}
			if n := bits.OnesCount64(m); n > bestN {
				best, bestN, bestM = v, n, m
			}
		}
		if best == -2 {
			// No value covers what is left, so the atoms of that go in one by one.
			b := bits.TrailingZeros64(res)
			v, ok := g.valIdx[uint64(1)<<uint(b)]
			if !ok {
				panic("an atom of a target is missing from the pool")
			}
			out = append(out, v)
			res ^= uint64(1) << uint(b)
			continue
		}
		out = append(out, best)
		res ^= bestM
	}
	return out
}

// add pushes a new value into the pool with the gate that produced it, and refreshes the cuts of the
// targets the value is a subset of.
func (g *cbitGreedy) add(m uint64, ops []int) int {
	if v, ok := g.valIdx[m]; ok {
		return v
	}
	v := len(g.vals)
	g.vals = append(g.vals, m)
	g.valIdx[m] = v
	spec := cbitGate{ops: make([]uint64, 0, len(ops)), out: m}
	for _, o := range ops {
		spec.ops = append(spec.ops, g.vals[o])
	}
	g.gates = append(g.gates, spec)
	for ti := range g.j.targets {
		t := g.j.targets[ti]
		if t&m != m || g.done[ti] {
			continue
		}
		if m == t {
			g.done[ti] = true
			g.nLeft--
			g.pieces[ti] = []int{v}
			continue
		}
		if pc := g.cover(ti, 0); len(pc) < len(g.pieces[ti]) {
			g.pieces[ti] = pc
		}
	}
	return v
}

// merge replaces two pieces of the cut of a target with the value that is their XOR, which is a subset
// of the target whenever both pieces are, so the cut stays a cut of it.
func (g *cbitGreedy) merge(ti, a, b int) {
	v := g.add(g.vals[a]^g.vals[b], []int{a, b})
	pc := make([]int, 0, len(g.pieces[ti]))
	for _, p := range g.pieces[ti] {
		if p != a && p != b {
			pc = append(pc, p)
		}
	}
	g.pieces[ti] = append(pc, v)
}

// gain scores a value by how many pieces it takes off the sums of the targets.
func (g *cbitGreedy) gain(m uint64) int {
	gain := 0
	for ti := range g.j.targets {
		if g.done[ti] {
			continue
		}
		t := g.j.targets[ti]
		if t&m != m {
			continue
		}
		old := len(g.pieces[ti])
		if nw := len(g.cover(ti, m)); nw < old {
			gain += old - nw
		}
	}
	return gain
}

// cbitCand is one gate under consideration.
type cbitCand struct {
	mask uint64
	ops  []int
	gain int
}

// candidates lists the binary XORs, and for a ternary run also the ternary XORs, of values of the
// pool that build a subset of a target still outstanding. Only the widest values and the values of
// the current cut of a target are taken as operands, which is what keeps the count of gates to look
// at sane.
func (g *cbitGreedy) candidates() []cbitCand {
	seen := map[uint64]bool{}
	var out []cbitCand
	push := func(ops []int) {
		var m uint64
		for _, o := range ops {
			m ^= g.vals[o]
		}
		if m == 0 || seen[m] {
			return
		}
		seen[m] = true
		out = append(out, cbitCand{mask: m, ops: ops})
	}
	for ti := range g.j.targets {
		if g.done[ti] {
			continue
		}
		src := g.subs(ti, 0)
		if len(src) > g.srcLim {
			sort.Slice(src, func(a, b int) bool {
				pa, pb := bits.OnesCount64(g.vals[src[a]]), bits.OnesCount64(g.vals[src[b]])
				if pa != pb {
					return pa > pb
				}
				return src[a] < src[b]
			})
			keep := map[int]bool{}
			for _, v := range g.pieces[ti] {
				keep[v] = true
			}
			for _, v := range src[:g.srcLim] {
				keep[v] = true
			}
			src = src[:0]
			for v := range keep {
				src = append(src, v)
			}
			sort.Ints(src)
		}
		n := len(src)
		for a := 0; a < n; a++ {
			for b := a + 1; b < n; b++ {
				push([]int{src[a], src[b]})
			}
		}
		if g.kind != cbitTernary {
			continue
		}
		for a := 0; a < n; a++ {
			for b := a + 1; b < n; b++ {
				for c := b + 1; c < n; c++ {
					push([]int{src[a], src[b], src[c]})
				}
			}
		}
	}
	return out
}

// step adds the gate that takes the most pieces off the sums of the targets, or, while no gate does,
// the gate that merges the two widest pieces of the sum with the most pieces left. It reports false
// when every target stands on its own.
func (g *cbitGreedy) step() bool {
	if g.nLeft == 0 {
		return false
	}
	cands := g.candidates()
	best := 0
	for i := range cands {
		cands[i].gain = g.gain(cands[i].mask)
		if cands[i].gain > best {
			best = cands[i].gain
		}
	}
	if best == 0 {
		// Force progress: the two widest pieces of the sum with the most pieces left merge into
		// one, which takes exactly one piece off that sum.
		ti, pn := -1, 0
		for t := range g.j.targets {
			if !g.done[t] && len(g.pieces[t]) > pn {
				ti, pn = t, len(g.pieces[t])
			}
		}
		if ti < 0 {
			return false
		}
		pc := append([]int{}, g.pieces[ti]...)
		sort.Slice(pc, func(a, b int) bool {
			pa, pb := bits.OnesCount64(g.vals[pc[a]]), bits.OnesCount64(g.vals[pc[b]])
			if pa != pb {
				return pa > pb
			}
			return pc[a] < pc[b]
		})
		g.merge(ti, pc[0], pc[1])
		return true
	}
	var top []cbitCand
	for i := range cands {
		if cands[i].gain == best {
			top = append(top, cands[i])
		}
	}
	if g.mix > 0 && g.rnd.Float64() < g.mix {
		// Now and then take a gate of the tier below the best, so that the runs of a search differ.
		var second []cbitCand
		for i := range cands {
			if cands[i].gain == best-1 {
				second = append(second, cands[i])
			}
		}
		if len(second) > 0 {
			top = second
		}
	}
	p := &top[g.rnd.IntN(len(top))]
	g.add(p.mask, p.ops)
	return true
}

// run adds gates until every target of the job stands on its own, and returns the count of gates of
// the run, or -1 when the run cannot finish.
func (g *cbitGreedy) run() int {
	for n := 0; ; n++ {
		if !g.step() {
			if g.nLeft != 0 {
				return -1
			}
			g.prune()
			return len(g.gates)
		}
		if n > 6*len(g.j.targets)+16 {
			return -1
		}
	}
}

// prune takes the gates no target needs any more off the network: the gate a later gate replaced is
// not worth an instruction, and the network should not be charged for it.
func (g *cbitGreedy) prune() {
	gateOf := map[uint64]int{}
	for gi, gt := range g.gates {
		gateOf[gt.out] = gi
	}
	need := map[uint64]bool{}
	var walk func(m uint64)
	walk = func(m uint64) {
		if _, isAtom := g.j.valOf[m]; isAtom {
			return
		}
		if need[m] {
			return
		}
		gi, ok := gateOf[m]
		if !ok {
			return
		}
		need[m] = true
		for _, om := range g.gates[gi].ops {
			walk(om)
		}
	}
	for _, t := range g.j.targets {
		walk(t)
	}
	kept := make([]cbitGate, 0, len(g.gates))
	for _, gt := range g.gates {
		if need[gt.out] {
			kept = append(kept, gt)
		}
	}
	g.gates = kept
}

// searchCbitNet looks for the network of a shape for the targets of a kind of XOR. The rounds are
// the starts of the greedy, each of which is destroyed and rebuilt a number of times, and the seed
// decides every choice the search makes, so that the same seed gives the same network everywhere.
// It returns the network it found beside the network of the greedy pass of the generator, which is
// what a kernel of the shape is built from when the search found nothing cheaper.
func searchCbitNet(s cbitShape, kind cbitXor, rounds int, seed uint64) (found, greedy *cbitNet, err error) {
	coef := s.coef()
	betas := s.betaSlice()
	greedy = buildCbitNet(coef, betas)
	j := newCbitJob(coef, betas)
	rnd := newCbitRand(seed)
	var best []cbitGate
	bestCount := -1
	for round := range rounds {
		mix := 0.0
		if round > 0 {
			mix = 0.25
		}
		g := newCbitGreedy(j, kind, cbitSrcLim, rnd, mix)
		if g.run() < 0 {
			continue
		}
		cur := append([]cbitGate{}, g.gates...)
		if bestCount < 0 || len(cur) < bestCount {
			best, bestCount = append([]cbitGate{}, cur...), len(cur)
		}
		for range cbitRuinRounds {
			drop := 1 + rnd.IntN(cbitRuinMax)
			split, gone := cbitDrop(cur, drop, rnd)
			if gone == 0 {
				continue
			}
			c := j.rebuild(split, kind, cbitSrcLim, rnd, 0.25)
			if c.run() < 0 {
				continue
			}
			if len(c.gates) < len(cur) {
				cur = append([]cbitGate{}, c.gates...)
			}
		}
		if len(cur) < bestCount {
			best, bestCount = append([]cbitGate{}, cur...), len(cur)
		}
	}
	if best == nil {
		return greedy, greedy, fmt.Errorf("the search built no network of %dx%d", s.inputs, cbitOutputs)
	}
	n, err := j.net(best)
	if err != nil {
		return greedy, greedy, err
	}
	if err := checkCbitNet(n); err != nil {
		return greedy, greedy, fmt.Errorf("the searched network writes no matrix: %w", err)
	}
	return n, greedy, nil
}

// cbitDrop returns the gates of a network with a few of them taken out at random, and the count of
// those that were taken out.
func cbitDrop(gates []cbitGate, drop int, rnd *rand.Rand) ([]cbitGate, int) {
	if len(gates) == 0 {
		return gates, 0
	}
	if drop > len(gates) {
		drop = len(gates)
	}
	doomed := make([]bool, len(gates))
	for range drop {
		doomed[rnd.IntN(len(gates))] = true
	}
	kept := make([]cbitGate, 0, len(gates))
	for i, gt := range gates {
		if !doomed[i] {
			kept = append(kept, gt)
		}
	}
	return kept, len(gates) - len(kept)
}

// net returns the network of the job with a searched list of gates, in the shape the generator of a
// kernel reads: the operations of the gates and of the multiplies, the Horner step of every level,
// and the output of the shape.
func (j *cbitJob) net(gates []cbitGate) (*cbitNet, error) {
	n := &cbitNet{
		inputs:  j.inputs,
		outputs: j.outputs,
		coef:    j.coef,
		beta:    j.beta,
		seen:    map[cbitKey]int{},
	}
	n.y = make([][]int, j.outputs)
	n.id = make([][]int, j.outputs)
	n.group = make([][]*cbitGroup, j.outputs)
	n.out = make([]int, j.outputs)
	for i := range j.outputs {
		n.y[i] = cbitZeroSignals(8)
		n.id[i] = make([]int, 8)
		n.group[i] = make([]*cbitGroup, 8)
	}
	n.cbitRows()

	// The signal of a set of atoms: an input register, the multiply of a Horner value, or the gate
	// that built it. A value is written down when something asks for it and not when the search found
	// it, because the multiply of a Horner value is an atom the search reads as given, while the
	// gates that produce that value can well have been found after the gates that read the atom.
	sig := map[uint64]int{}
	muls := map[uint64]int{}
	gateOf := map[uint64]int{}
	for gi, gt := range gates {
		if _, dup := gateOf[gt.out]; !dup {
			gateOf[gt.out] = gi
		}
	}
	var mulOf func(i, k int) (int, error)
	var maskSig func(m uint64) (int, error)
	atomSig := func(m uint64) (int, error) {
		b := bits.TrailingZeros64(m)
		if b < j.inputs {
			return b, nil
		}
		i, k, ok := j.mulSlot(b)
		if !ok {
			return 0, fmt.Errorf("the atom %d of the pool multiplies nothing", b)
		}
		return mulOf(i, k)
	}
	maskSig = func(m uint64) (int, error) {
		if m == 0 {
			return zeroSignal, nil
		}
		if s, ok := sig[m]; ok {
			return s, nil
		}
		if bits.OnesCount64(m) == 1 {
			return atomSig(m)
		}
		gi, ok := gateOf[m]
		if !ok {
			return 0, fmt.Errorf("the sum %#016x of the shape holds no gate", m)
		}
		// The operands of a gate hold fewer atoms than the gate, so they were found before it and
		// the recursion below ends.
		ops := make([]int, 0, len(gates[gi].ops))
		for _, om := range gates[gi].ops {
			s, err := maskSig(om)
			if err != nil {
				return 0, err
			}
			ops = append(ops, s)
		}
		sig[m] = n.xorOfSignals(ops)
		return sig[m], nil
	}
	mulOf = func(i, k int) (int, error) {
		m := j.mask[i][k]
		if m == 0 {
			return zeroSignal, nil
		}
		// Two classes can hold the same set of atoms and still be two multiplies, when their
		// betas differ, so the cache of the multiplies is keyed by the atom and not by the set.
		key := uint64(1) << uint(j.inputs+j.cid[i*8+k])
		if s, ok := muls[key]; ok {
			return s, nil
		}
		h, err := maskSig(m)
		if err != nil {
			return zeroSignal, err
		}
		s := n.mulOf(h, j.beta[i])
		muls[key] = s
		return s, nil
	}

	// The Horner steps, from the top down. Two outputs take the same step of a level when the value
	// of that level and the multiply that feeds it are both the same signal.
	for k := 7; k >= 0; k-- {
		here := map[[2]int]*cbitGroup{}
		for i := range j.outputs {
			h, err := maskSig(j.mask[i][k])
			if err != nil {
				return nil, err
			}
			dbl := zeroSignal
			if k < 7 && j.mask[i][k+1] != 0 {
				dbl, err = mulOf(i, k+1)
				if err != nil {
					return nil, err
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
	n.countLive()
	n.xors, n.horners, n.muls = n.xor2+n.xor3, 0, n.mulLive
	return n, nil
}

// cbitNetCost is what a network costs per data vector: one instruction for every XOR gate and for
// every multiply.
func cbitNetCost(n *cbitNet) int { return n.xor2 + n.xor3 + n.mulLive }

// searchNetCmd is the net part of the search command: it looks for the network of a shape and writes
// the file of the nets directory that holds it.
type searchNetCmd struct {
	kernelPaths
	shapes string
	xor    string
	rounds int
	seed   int
	force  bool
}

func (c *searchNetCmd) name() string { return "net" }

func (c *searchNetCmd) summary() string {
	return "search for the XOR network of a shape and write the file of the nets directory"
}

func (c *searchNetCmd) detail() string {
	return "The search cuts the Horner values of a shape into XOR gates of the atoms its outputs\n" +
		"share, and keeps the network with the fewest gates. A binary network holds binary XORs\n" +
		"only, for the targets without a ternary XOR. A ternary network also holds ternary XORs,\n" +
		"for the targets that do one in one instruction. The seed decides every choice, so the\n" +
		"same seed writes the same file on every machine. A shape whose file would hold no cheaper\n" +
		"network than the greedy pass of the generator is left without a file, unless -force says\n" +
		"otherwise. Run go run ./gf256/xtask lower after a run of this command."
}

func (c *searchNetCmd) flags() []flagSpec {
	return []flagSpec{
		{
			name: "shape", arg: "list", value: &c.shapes,
			usage: "the shapes to search, named by their counts with the beta of the outputs behind a slash to tell two of them apart, for example 12x4/145 (default: every shape of the family)",
		},
		{
			name: "xor", arg: "kind", value: &c.xor,
			usage: "the kind of network to search, binary or ternary (default: each kind that a target of the shape has)",
		},
		{
			name: "rounds", arg: "n", value: &c.rounds,
			usage: "starts of the greedy per shape, each of which is destroyed and rebuilt a number of times (default 200)",
		},
		{
			name: "seed", arg: "n", value: &c.seed,
			usage: "the seed of the random source of the search, which fixes every choice it makes (default 20261129)",
		},
		{
			name: "force", value: &c.force,
			usage: "write the file of a shape even when its network is no cheaper than the greedy pass",
		},
	}
}

func (c *searchNetCmd) defaults() {
	if c.rounds == 0 {
		c.rounds = 200
	}
	if c.seed == 0 {
		c.seed = 20261129
	}
}

func (c *searchNetCmd) run(x *xtask, args []string) error {
	if len(args) > 0 {
		return fmt.Errorf("search net takes no arguments, not %s", strings.Join(args, " "))
	}
	if c.rounds < 1 {
		return fmt.Errorf("-rounds %d: the search needs at least one start of the greedy", c.rounds)
	}
	if c.seed < 0 {
		return fmt.Errorf("-seed %d: the seed of the search is no negative number", c.seed)
	}
	if err := c.resolve(); err != nil {
		return err
	}
	shapes, err := cbitShapesNamed(c.shapes)
	if err != nil {
		return err
	}
	var only []cbitXor
	if c.xor != "" {
		k, ok := parseCbitXor(c.xor)
		if !ok {
			return fmt.Errorf("-xor %s: want binary or ternary", strconv.Quote(c.xor))
		}
		only = []cbitXor{k}
	}
	if err := os.MkdirAll(c.nets, 0o755); err != nil {
		return err
	}
	wrote := 0
	for _, s := range shapes {
		kinds := only
		if kinds == nil {
			kinds = s.xorKinds()
		}
		for _, kind := range kinds {
			name, now, was, err := c.searchOne(x, s, kind)
			if err != nil {
				return err
			}
			if now >= was && !c.force {
				x.printf("%s keeps the greedy pass: the search found %d instructions against its %d",
					name, now, was)
				continue
			}
			wrote++
		}
	}
	if wrote == 0 && !c.force {
		x.printf("no shape of the family needed a file of %s", c.nets)
	}
	return nil
}

// searchOne searches the network of one shape and kind of XOR, reports what it cost against the
// greedy pass, and writes the file of the shape and kind. It returns the name of that file and the
// counts of the network it found and of the network of the greedy pass. A count is instructions on
// the targets of the kind, where a ternary XOR is one instruction.
func (c *searchNetCmd) searchOne(x *xtask, s cbitShape, kind cbitXor) (string, int, int, error) {
	name := cbitNetFileName(s, kind)
	n, base, err := searchCbitNet(s, kind, c.rounds, uint64(c.seed))
	if err != nil {
		return name, 0, 0, err
	}
	now, was := cbitNetCost(n), cbitNetCost(base)
	x.printf("%s: greedy %d instructions (%d XOR, %d multiply), search %d (%d XOR, %d multiply)",
		name, was, base.xor2+base.xor3, base.mulLive, now, n.xor2+n.xor3, n.mulLive)
	if now >= was && !c.force {
		return name, now, was, nil
	}
	// The file is read back and checked against the matrix before it is written, so that the
	// search never leaves a file of the nets directory that the lowering would refuse.
	path := cbitNetPath(c.nets, s, kind)
	text := cbitNetText(s, kind, n)
	nf, err := parseCbitNetText(filepath.Base(path), text)
	if err != nil {
		return name, now, was, err
	}
	coef := s.coef()
	betas := s.betaSlice()
	back, err := cbitNetFromFile(nf, coef, betas)
	if err != nil {
		return name, now, was, err
	}
	if err := checkCbitNet(back); err != nil {
		return name, now, was, fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	if kind == cbitBinary && back.xor3 > 0 {
		return name, now, was, fmt.Errorf("%s: the binary search wrote %d ternary XORs", filepath.Base(path), back.xor3)
	}
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		return name, now, was, err
	}
	x.step("wrote %s: %d XOR gates and %d multiplies per data vector, against %d of the greedy",
		path, back.xor2+back.xor3, back.mulLive, was)
	return name, now, was, nil
}

// cbitShapesNamed returns the shapes of the family that a list of names asks for, which is every
// shape of the family when the list is empty. A name is the count of inputs and outputs, with the
// beta of the outputs behind a slash to tell two shapes of the same counts apart.
func cbitShapesNamed(list string) ([]cbitShape, error) {
	wanted := splitList(list)
	if len(wanted) == 0 {
		return append([]cbitShape{}, cbitShapes...), nil
	}
	var out []cbitShape
	for _, w := range wanted {
		name, beta, _ := strings.Cut(w, "/")
		in, outCount, ok := parseShapeName(name)
		if !ok || outCount != cbitOutputs {
			return nil, fmt.Errorf("%q is no shape of the %dx%d family", w, 0, cbitOutputs)
		}
		var b int
		if beta != "" {
			v, err := strconv.Atoi(beta)
			if err != nil || v < 1 || v > 255 {
				return nil, fmt.Errorf("%q names no beta of %s", beta, w)
			}
			b = v
		}
		var hit []cbitShape
		for _, s := range cbitShapes {
			if s.inputs != in {
				continue
			}
			if beta != "" {
				if shared, ok := s.singleBeta(); !ok || int(shared) != b {
					continue
				}
			}
			hit = append(hit, s)
		}
		switch len(hit) {
		case 0:
			return nil, fmt.Errorf("no shape %s of the coefficient-bit family is generated", w)
		case 1:
			out = append(out, hit[0])
		default:
			return nil, fmt.Errorf("%s is %d shapes of the family, name their beta as %s/%d",
				w, len(hit), w, hit[0].betas[0])
		}
	}
	return out, nil
}
