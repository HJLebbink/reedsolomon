// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The tests of the committed XOR networks: that a file says what the network it was written from
// says, that the check of a file refuses a network that writes another matrix, and that the search
// of a seed writes the same file twice.

package main

import (
	"math/bits"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// cbitTestShape is the shape of a network a test writes down, the widest one of the family with the
// beta the basis study gives the fewest operations.
func cbitTestShape(t *testing.T) cbitShape {
	t.Helper()
	for _, s := range cbitShapes {
		if s.inputs == cbitWidest && s.tag == "145" {
			return s
		}
	}
	t.Fatalf("no shape %dx%d of the family carries the tag 145", cbitWidest, cbitOutputs)
	return cbitShape{}
}

// TestCbitNetRoundTrip writes the network of every shape out in the format of a file of the nets
// directory, reads it back, and asks whether the network that comes back still is the one that was
// written: the same gates, the same multiplies, and the same words on the same inputs.
func TestCbitNetRoundTrip(t *testing.T) {
	for _, s := range cbitShapes {
		t.Run(cbitNetFileName(s, cbitBinary), func(t *testing.T) {
			coef := s.coef()
			betas := s.betaSlice()
			want := buildCbitNet(coef, betas)
			text := cbitNetText(s, cbitBinary, want)
			nf, err := parseCbitNetText(cbitNetFileName(s, cbitBinary), text)
			if err != nil {
				t.Fatalf("the text of the network of %dx%d does not parse:\n%s\n%v",
					s.inputs, cbitOutputs, text, err)
			}
			got, err := cbitNetFromFile(nf, coef, betas)
			if err != nil {
				t.Fatalf("the network of %dx%d does not build: %v\n%s", s.inputs, cbitOutputs, err, text)
			}
			if err := checkCbitNet(got); err != nil {
				t.Fatalf("the network read back writes no matrix: %v", err)
			}
			if got.xor2 != want.xor2 || got.xor3 != want.xor3 || got.mulLive != want.mulLive {
				t.Errorf("the network read back holds %d+%d XOR gates and %d multiplies, want %d+%d and %d",
					got.xor2, got.xor3, got.mulLive, want.xor2, want.xor3, want.mulLive)
			}
			if got.ones != want.ones || got.distinct != want.distinct {
				t.Errorf("the rows of the network read back hold %d ones of %d distinct sets, want %d of %d",
					got.ones, got.distinct, want.ones, want.distinct)
			}
			// Every gate the file wrote is a gate a kernel will pay for, so the file may hold no
			// gate that nothing reads.
			for i, live := range want.live {
				if !live {
					t.Errorf("operation %d of the network of %dx%d is read by nothing", i, s.inputs, cbitOutputs)
				}
			}
		})
	}
}

// TestCbitNetRejectsWrongXor runs the check of a file on a network with one XOR of it changed, which
// is the mistake a hand-edited file is most likely to hold. Every gate of a written network is read
// by an output, so every one of these changes has to make itself felt in an output.
func TestCbitNetRejectsWrongXor(t *testing.T) {
	s := cbitTestShape(t)
	coef := s.coef()
	betas := s.betaSlice()
	base := buildCbitNet(coef, betas)
	text := cbitNetText(s, cbitBinary, base)
	nf, err := parseCbitNetText(cbitNetFileName(s, cbitBinary), text)
	if err != nil {
		t.Fatalf("the text of the network does not parse: %v", err)
	}
	if err := checkCbitNet(mustCbitNet(t, nf, coef, betas)); err != nil {
		t.Fatalf("the network of the file the search would write does not verify: %v", err)
	}
	changed := 0
	for e := range nf.entries {
		gate := nf.entries[e]
		if gate.mul || len(gate.rhs) < 2 {
			continue
		}
		broken := cloneCbitNetFile(nf)
		broken.entries[e].rhs = broken.entries[e].rhs[:len(broken.entries[e].rhs)-1]
		broken.entries[e].rhs = append(broken.entries[e].rhs, "zero")
		if err := checkCbitNetOf(broken, coef, betas); err == nil {
			t.Errorf("the check accepts the network with %q taken off the gate %q",
				gate.rhs[len(gate.rhs)-1], gate.name)
		}
		changed++
	}
	if changed == 0 {
		t.Fatalf("the network of %s holds no gate to break", cbitNetFileName(s, cbitBinary))
	}
	t.Logf("%d gates of %s were each changed and each one was refused", changed, cbitNetFileName(s, cbitBinary))

	// The other ways a file can be wrong are refused at the door, not by the check of the matrix.
	badBeta := cloneCbitNetFile(nf)
	badBeta.betas[0] ^= 1
	if err := checkCbitNetOf(badBeta, coef, betas); err == nil {
		t.Error("the check accepts a file whose beta is not the beta of the shape")
	}
	badShape := cloneCbitNetFile(nf)
	badShape.inputs++
	if err := checkCbitNetOf(badShape, coef, betas); err == nil {
		t.Error("the check accepts a file for another count of inputs than the shape has")
	}
	missingH := cloneCbitNetFile(nf)
	for i := range missingH.entries {
		if missingH.entries[i].name == "h0_3" {
			missingH.entries = append(missingH.entries[:i], missingH.entries[i+1:]...)
			break
		}
	}
	if err := checkCbitNetOf(missingH, coef, betas); err == nil {
		t.Error("the check accepts a file that holds no Horner value h0_3")
	}
	unknown := cloneCbitNetFile(nf)
	unknown.entries[0].rhs = append(slices.Clone(unknown.entries[0].rhs), "nosuchsignal")
	if err := checkCbitNetOf(unknown, coef, betas); err == nil {
		t.Error("the check accepts a gate that reads a signal no line defined")
	}
}

// checkCbitNetOf builds the network of a parsed file and runs the check of it, which is what a
// mutation of a file has to survive to be worth writing down.
func checkCbitNetOf(nf *cbitNetFile, coef [][]byte, betas []byte) error {
	coefCopy := make([][]byte, len(coef))
	for i := range coef {
		coefCopy[i] = append([]byte{}, coef[i]...)
	}
	betaCopy := append([]byte{}, betas...)
	n, err := cbitNetFromFile(nf, coefCopy, betaCopy)
	if err != nil {
		return err
	}
	return checkCbitNet(n)
}

// mustCbitNet builds the network of a parsed file or fails the test.
func mustCbitNet(t *testing.T, nf *cbitNetFile, coef [][]byte, betas []byte) *cbitNet {
	t.Helper()
	n, err := cbitNetFromFile(nf, coef, betas)
	if err != nil {
		t.Fatalf("the network of the file does not build: %v", err)
	}
	return n
}

// cloneCbitNetFile copies a parsed file, so that one mutation cannot reach the next.
func cloneCbitNetFile(nf *cbitNetFile) *cbitNetFile {
	out := &cbitNetFile{
		inputs:  nf.inputs,
		outputs: nf.outputs,
		betas:   append([]byte{}, nf.betas...),
	}
	for _, e := range nf.entries {
		out.entries = append(out.entries, cbitNetEntry{
			name: e.name,
			rhs:  slices.Clone(e.rhs),
			mul:  e.mul,
			line: e.line,
		})
	}
	return out
}

// TestCbitNetFileOfDirectory checks that a shape reads its network from the file of the directory and
// falls back to the greedy pass when the directory holds no file of it, that the binary and the
// ternary network of a shape are two files, and that a binary file holding a ternary XOR is refused.
func TestCbitNetFileOfDirectory(t *testing.T) {
	s := cbitTestShape(t)
	dir := t.TempDir()
	n, fromFile, err := cbitNetOfShape(dir, s, cbitTernary)
	if err != nil {
		t.Fatal(err)
	}
	if fromFile {
		t.Errorf("the shape reads a network from a directory that holds no file")
	}
	if n.path != "" {
		t.Errorf("the network of the greedy pass names the file %q", n.path)
	}
	coef := s.coef()
	betas := s.betaSlice()
	text := cbitNetText(s, cbitTernary, buildCbitNet(coef, betas))
	path := cbitNetPath(dir, s, cbitTernary)
	if path != filepath.Join(dir, "12x4-145-ternary.txt") {
		t.Errorf("the ternary file of the shape is %s, want 12x4-145-ternary.txt", filepath.Base(path))
	}
	if got := filepath.Base(cbitNetPath(dir, s, cbitBinary)); got != "12x4-145-binary.txt" {
		t.Errorf("the binary file of the shape is %s, want 12x4-145-binary.txt", got)
	}
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	n, fromFile, err = cbitNetOfShape(dir, s, cbitTernary)
	if err != nil {
		t.Fatal(err)
	}
	if !fromFile {
		t.Error("the shape took the greedy pass although the directory holds its file")
	}
	if n.path != path {
		t.Errorf("the network names the file %q, want %q", n.path, path)
	}
	if _, fromFile, err := cbitNetOfShape(dir, s, cbitBinary); err != nil || fromFile {
		t.Errorf("the binary network reads the ternary file: from file %v, error %v", fromFile, err)
	}

	// A binary network is for the targets without a ternary XOR, so its file may hold none.
	ternary, _, err := searchCbitNet(s, cbitTernary, 2, 20261129)
	if err != nil {
		t.Fatal(err)
	}
	if ternary.xor3 == 0 {
		t.Fatal("the ternary search wrote no ternary XOR, so the test would not refuse one")
	}
	binPath := cbitNetPath(dir, s, cbitBinary)
	if err := os.WriteFile(binPath, []byte(cbitNetText(s, cbitBinary, ternary)), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := cbitNetOfShape(dir, s, cbitBinary); err == nil {
		t.Error("a binary file with ternary XORs is accepted")
	}

	// A file that was damaged is an error of the caller, not a quiet return to the greedy pass. The
	// beta of the header is damaged, which no check of the matrix could ever forgive.
	bad := strings.Replace(text, "\nbeta 145 145 145 145\n", "\nbeta 144 145 145 145\n", 1)
	if bad == text {
		t.Fatal("the text of the network holds no beta line to damage")
	}
	if err := os.WriteFile(path, []byte(bad), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := cbitNetOfShape(dir, s, cbitTernary); err == nil {
		t.Error("a file with the beta of another shape is accepted")
	}
}

// TestCbitNetSearchSeed runs the search of a shape twice with one seed and asks whether it wrote the
// same network both times, which is what a committed file depends on. A binary search may write no
// ternary XOR.
func TestCbitNetSearchSeed(t *testing.T) {
	for _, s := range []cbitShape{cbitTestShape(t), cbitShapeOf(t, 10, "")} {
		for _, kind := range []cbitXor{cbitBinary, cbitTernary} {
			t.Run(cbitNetFileName(s, kind), func(t *testing.T) {
				const rounds = 12
				const seed = 20261129
				first, base, err := searchCbitNet(s, kind, rounds, seed)
				if err != nil {
					t.Fatal(err)
				}
				second, _, err := searchCbitNet(s, kind, rounds, seed)
				if err != nil {
					t.Fatal(err)
				}
				a, b := cbitNetText(s, kind, first), cbitNetText(s, kind, second)
				if a != b {
					t.Errorf("two runs of the search with the seed %d wrote different files:\n%s\n%s", seed, a, b)
				}
				if now, was := cbitNetCost(first), cbitNetCost(base); now > was {
					t.Errorf("the search of %d rounds cost %d instructions, the greedy pass %d", rounds, now, was)
				}
				if kind == cbitBinary && first.xor3 > 0 {
					t.Errorf("the binary search wrote %d ternary XORs", first.xor3)
				}
				if err := checkCbitNet(first); err != nil {
					t.Errorf("the searched network writes no matrix: %v", err)
				}
				t.Logf("%s: greedy %d, search %d instructions per data vector",
					cbitNetFileName(s, kind), cbitNetCost(base), cbitNetCost(first))
			})
		}
	}
}

// TestCbitNetFormat checks the lines the README describes, so that the format of a file and the
// reader of it cannot drift apart.
func TestCbitNetFormat(t *testing.T) {
	text := `# a network of two inputs and four outputs, for the test of the format
shape 2x4
beta 2 2 2 2
h2_2 = xor in0 in1
m0_1 = mul h2_2
h0_0 = xor in0 m0_1
h1_0 = xor in1 m0_1
m2_1 = mul m0_1
h2_0 = xor in0 m2_1
h3_0 = xor in1 m2_1
h0_7 = zero
h1_7 = zero
h2_7 = zero
h3_7 = zero
h0_6 = zero
h1_6 = zero
h2_6 = zero
h3_6 = zero
h0_5 = zero
h1_5 = zero
h2_5 = zero
h3_5 = zero
h0_4 = zero
h1_4 = zero
h2_4 = zero
h3_4 = zero
h0_3 = zero
h1_3 = zero
h2_3 = zero
h3_3 = zero
h0_2 = zero
h1_2 = zero
h3_2 = h2_2
h0_1 = h2_2
h1_1 = h2_2
h2_1 = m0_1
h3_1 = m0_1
m0_2 = zero
m0_3 = zero
m0_4 = zero
m0_5 = zero
m0_6 = zero
m0_7 = zero
m1_1 = m0_1
m1_2 = zero
m1_3 = zero
m1_4 = zero
m1_5 = zero
m1_6 = zero
m1_7 = zero
m2_2 = m0_1
m2_3 = zero
m2_4 = zero
m2_5 = zero
m2_6 = zero
m2_7 = zero
m3_1 = m2_1
m3_2 = m0_1
m3_3 = zero
m3_4 = zero
m3_5 = zero
m3_6 = zero
m3_7 = zero
out0 = h0_0
out1 = h1_0
out2 = h2_0
out3 = h3_0
`
	nf, err := parseCbitNetText("2x4-2.txt", text)
	if err != nil {
		t.Fatalf("the lines of the format do not parse: %v", err)
	}
	if nf.inputs != 2 || nf.outputs != 4 {
		t.Errorf("the file says %dx%d, want 2x4", nf.inputs, nf.outputs)
	}
	coef := gfEncodeMatrix(2, cbitOutputs)
	betas := []byte{2, 2, 2, 2}
	n, err := cbitNetFromFile(nf, coef, betas)
	if err != nil {
		t.Fatalf("the file of the format does not build: %v", err)
	}
	// The lines above are the network the generator builds for 2x4 of beta 2, held as a file of its
	// own, so the file has to write the encode matrix it claims and no other.
	if err := checkCbitNet(n); err != nil {
		t.Errorf("the network of the format sample writes no matrix: %v", err)
	}
	for _, bad := range []string{
		"shape 2x4\n",
		"beta 2 2 2\n",
		"shape 2x4\nbeta 2 2 2 2\ng0 = xor in0\n",
		"shape 2x4\nbeta 2 2 2 2\ng0 = xor in0 in1 in0 in1\n",
		"shape 2x4\nbeta 2 2 2 2\ng0 = xor in0 in5\n",
		"shape 2x4\nbeta 2 2 2 2\nm0_7 = xor in0 in1\n",
		"shape 2x4\nbeta 2 2 2 2\ng0 = xor in0 in1\ng0 = xor in0 in1\n",
	} {
		if _, err := parseCbitNetText("bad.txt", bad); err == nil {
			t.Errorf("the parser accepts %q", bad)
		}
	}
}

// TestCbitNetJobStructure checks the joint problem the search works on: the Horner value of a level
// is its row plus the multiply of the value above, and a multiply that two slots ask for is one atom.
func TestCbitNetJobStructure(t *testing.T) {
	for _, s := range cbitShapes {
		t.Run(cbitNetFileName(s, cbitTernary), func(t *testing.T) {
			coef := s.coef()
			betas := s.betaSlice()
			j := newCbitJob(coef, betas)
			coord := make([][256]byte, cbitOutputs)
			for i := range cbitOutputs {
				coord[i] = cbitCoords(betas[i])
			}
			for i := range cbitOutputs {
				for k := range 8 {
					var want uint64
					for input := range s.inputs {
						if coord[i][coef[i][input]]&(1<<k) != 0 {
							want |= 1 << uint(input)
						}
					}
					got := j.mask[i][k] & ((uint64(1) << uint(s.inputs)) - 1)
					if got != want {
						t.Fatalf("the value of output %d and level %d holds the inputs %#016x, want %#016x",
							i, k, got, want)
					}
					up := uint64(0)
					if k < 7 && j.mask[i][k+1] != 0 {
						up = 1 << uint(s.inputs+j.rep[i][k+1])
					}
					if j.mask[i][k] != want|up {
						t.Errorf("the value of output %d and level %d is %#016x, want %#016x, its row %#016x",
							i, k, j.mask[i][k], want|up, want)
					}
					if j.live[i][k] != (j.mask[i][k] != 0) {
						t.Errorf("output %d, level %d: live=%v for the value %#016x", i, k, j.live[i][k], j.mask[i][k])
					}
				}
			}
			// Every target is a value of the shape that needs a gate, and no atom of a target is
			// missing from the pool the search builds on.
			for _, tgt := range j.targets {
				if bits.OnesCount64(tgt) < 2 {
					t.Errorf("the target %#016x needs no gate", tgt)
				}
				for b := range 64 {
					if tgt&(uint64(1)<<uint(b)) == 0 {
						continue
					}
					if _, ok := j.valOf[uint64(1)<<uint(b)]; !ok {
						t.Errorf("the atom %d of the target %#016x is no value of the pool", b, tgt)
					}
				}
			}
			// A value that several slots share is one atom, and its owner multiplies the value of a
			// slot that is alive.
			for v := j.inputs; v < len(j.vals); v++ {
				i, k, ok := j.mulSlot(v)
				if !ok {
					t.Errorf("the atom %d of the pool multiplies nothing", v)
					continue
				}
				if !j.live[i][k] || j.rep[i][k] != v-j.inputs {
					t.Errorf("the atom %d of the pool multiplies the dead value of output %d, level %d", v, i, k)
				}
			}
			t.Logf("%s: %d atoms, %d targets", cbitNetFileName(s, cbitTernary), len(j.vals), len(j.targets))
		})
	}
}
