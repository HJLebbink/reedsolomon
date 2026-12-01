// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// dotCounts reads the facts of a document that a drawing must keep: the names of the nodes that
// the document defines, and every edge as a pair of node names.
func dotCounts(t *testing.T, doc string) (nodes map[string]bool, edges [][2]string) {
	t.Helper()
	nodeLine := regexp.MustCompile(`^\s*(\w+) \[`)
	edgeLine := regexp.MustCompile(`^\s*(?:\w+ \[[^\]]*\] )?(\w+) -> (\w+);`)
	nodes = map[string]bool{}
	for _, line := range strings.Split(doc, "\n") {
		if m := edgeLine.FindStringSubmatch(line); m != nil {
			edges = append(edges, [2]string{m[1], m[2]})
		}
		// The lines graph, node and edge set the defaults of the document and define no node.
		if m := nodeLine.FindStringSubmatch(line); m != nil && m[1] != "graph" && m[1] != "node" && m[1] != "edge" {
			nodes[m[1]] = true
		}
	}
	return nodes, edges
}

// TestCbitDot draws the network of every sharing level of the 12x4 shape with beta 2, and the
// committed network of the shape with beta 145, whose gates have three operands. Every gate must
// become one node that has as many incoming edges as it has operands, every output one node with
// one incoming edge, and no edge may name a node that the document does not define.
func TestCbitDot(t *testing.T) {
	nets, err := toolDir(cbitNetsDirName)
	if err != nil {
		t.Fatal(err)
	}
	type drawing struct {
		name string
		n    *cbitNet
	}
	var drawings []drawing
	two, err := graphShape("12x4", 2)
	if err != nil {
		t.Fatal(err)
	}
	for _, level := range []cbitLevel{cbitNone, cbitNaive, cbitFull} {
		n, _, err := graphNet(two, level, nets, cbitTernary)
		if err != nil {
			t.Fatal(err)
		}
		drawings = append(drawings, drawing{"beta2-" + level.String(), n})
	}
	shipped, err := graphShape("12x4", 145)
	if err != nil {
		t.Fatal(err)
	}
	n, source, err := graphNet(shipped, cbitFull, nets, cbitTernary)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(source, "committed network") {
		t.Fatalf("the full level of 12x4 with beta 145 came from %q, want the committed network", source)
	}
	if n.xor3 == 0 {
		t.Fatal("the committed network holds no ternary XOR, so the test would not draw one")
	}
	drawings = append(drawings, drawing{"beta145-full", n})

	for _, d := range drawings {
		t.Run(d.name, func(t *testing.T) {
			doc := cbitDot(d.n, d.name)
			nodes, edges := dotCounts(t, doc)
			gates := d.n.xor2 + d.n.xor3 + d.n.mulLive
			for _, e := range edges {
				for _, end := range e {
					if !nodes[end] && !strings.HasPrefix(end, "zero") {
						t.Errorf("edge %s -> %s names a node the document does not define", e[0], e[1])
					}
				}
			}
			var wantEdges int
			wantEdges += 2*d.n.xor2 + 3*d.n.xor3 + d.n.mulLive
			wantEdges += d.n.outputs
			if len(edges) != wantEdges {
				t.Errorf("the document holds %d edges, want %d", len(edges), wantEdges)
			}
			if want := d.n.inputs + gates + d.n.outputs; len(nodes) != want {
				t.Errorf("the document defines %d nodes, want %d: the inputs, the gates and the outputs",
					len(nodes), want)
			}
			if got := strings.Count(doc, "xor of three"); got != d.n.xor3 {
				t.Errorf("the document holds %d gates of three operands, want %d", got, d.n.xor3)
			}
		})
	}
}

// TestCbitDotLeavesOutDeadGates adds to a network a multiply that no output reads, and checks that
// the document does not draw it.
func TestCbitDotLeavesOutDeadGates(t *testing.T) {
	n := cbitNetTwo(4)
	live := len(n.ops)
	dead := n.mulOf(0, 77)
	if len(n.ops) != live+1 {
		t.Fatalf("the multiply by 77 should be a new operation, the network holds %d where it held %d", len(n.ops), live)
	}
	n.countLive()
	doc := cbitDot(n, "dead gate")
	if strings.Contains(doc, fmt.Sprintf(" s%d [", dead)) {
		t.Errorf("the document draws the gate of signal %d, which no output reaches", dead)
	}
	if nodes, _ := dotCounts(t, doc); len(nodes) != n.inputs+n.xor2+n.xor3+n.mulLive+n.outputs {
		t.Errorf("the document defines %d nodes, want the inputs, the live gates and the outputs", len(nodes))
	}
}

// TestGraphCommand runs the command with every kind of flag a user can get wrong, and with one
// that is right.
func TestGraphCommand(t *testing.T) {
	run := func(c *graphCmd) (string, error) {
		var out bytes.Buffer
		x := &xtask{out: &out, err: &out}
		err := c.run(x, nil)
		return out.String(), err
	}
	// A test writes into a directory of its own, so that no document lands in the package.
	with := func(t *testing.T, edit func(c *graphCmd)) *graphCmd {
		c := &graphCmd{}
		c.defaults()
		c.dir = t.TempDir()
		edit(c)
		return c
	}

	for _, tt := range []struct {
		name string
		edit func(c *graphCmd)
		want string
	}{
		{"shape without x", func(c *graphCmd) { c.shape = "12" }, "-shape wants"},
		{"wrong parity count", func(c *graphCmd) { c.shape = "12x3" }, "the family has 4 outputs"},
		{"too many shards", func(c *graphCmd) { c.shape = "253x4" }, "at most 256"},
		{"beta of one", func(c *graphCmd) { c.beta = 1 }, "not a field element above 1"},
		// The element 2^85 has order 3, so its eight powers span a subfield of four elements.
		{"beta that is no basis", func(c *graphCmd) { c.beta = int(gfPow(2, 85)) }, "no basis"},
		{"unknown level", func(c *graphCmd) { c.reuse = "none,half" }, `unknown sharing level "half"`},
		{"no level", func(c *graphCmd) { c.reuse = " , " }, "names no sharing level"},
		{"two levels to stdout", func(c *graphCmd) { c.dir = "-" }, "exactly one level"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := run(with(t, tt.edit))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("got error %v, want one that holds %q", err, tt.want)
			}
		})
	}

	t.Run("files", func(t *testing.T) {
		c := with(t, func(c *graphCmd) {})
		dir := c.dir
		if _, err := run(c); err != nil {
			t.Fatal(err)
		}
		for _, level := range []string{"none", "naive", "full"} {
			data, err := os.ReadFile(filepath.Join(dir, "cbit-12x4-2-"+level+".dot"))
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasPrefix(string(data), "// cbit network 12x4 beta 2, level "+level) {
				t.Errorf("the document of level %s starts with %q", level, firstLine(string(data)))
			}
		}
	})

	t.Run("stdout", func(t *testing.T) {
		out, err := run(with(t, func(c *graphCmd) { c.dir, c.reuse = "-", "full" }))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(out, "digraph cbit {") || !strings.HasSuffix(out, "}\n") {
			t.Errorf("the document on stdout is no digraph: %q", firstLine(out))
		}
	})
}

// firstLine returns the first line of a text, for the message of a failed check.
func firstLine(s string) string {
	line, _, _ := strings.Cut(s, "\n")
	return line
}
