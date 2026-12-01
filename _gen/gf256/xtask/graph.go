// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The graph command draws the network of the coefficient-bit family as a Graphviz document, so that
// a reader can see which work the network shares and which work it does twice.
//
// The command writes one document for each sharing level that -reuse names. At none, every row and
// every Horner step is built again for the output that asks for it. At naive, identical rows are
// built once as plain chains. At full, the network is the one the generator ships. The row phase of
// the 12x4 network with beta 2 takes 148 XORs at none, 78 at naive and 43 at full.
//
// Render a document with Graphviz, for example:
//
//	dot -Tsvg cbit-12x4-full.dot -o cbit-12x4-full.svg

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// graphCmd is the xtask graph command.
type graphCmd struct {
	shape string
	beta  int
	xor   string
	reuse string
	dir   string
}

func (c *graphCmd) name() string { return "graph" }

func (c *graphCmd) summary() string {
	return "draw the coefficient-bit network as a Graphviz document, one per sharing level"
}

func (c *graphCmd) detail() string {
	return `The document holds the inputs, one node per XOR gate and per multiply, and the outputs. A node
names its signal and the row sums (y) and Horner steps (h) that the signal serves. A signal with
several names is work that the network shares.

The sharing levels differ in how much work the network does once for many outputs:
  none   every row and every Horner step is built again for each output that asks for it
  naive  identical rows are built once as plain chains, and Paar's pair elimination is left out
  full   the network the generator ships for the kind of XOR -xor names: the committed file of
         the nets directory when the shape has one, and the greedy network otherwise

Render a document with Graphviz: dot -Tsvg cbit-12x4-full.dot -o cbit-12x4-full.svg`
}

func (c *graphCmd) flags() []flagSpec {
	return []flagSpec{
		{name: "shape", arg: "inputs x outputs", value: &c.shape,
			usage: "shape of the default encode matrix to draw, with the parity count of the family"},
		{name: "beta", arg: "n", value: &c.beta,
			usage: "the field element that every output folds its levels with"},
		{name: "xor", arg: "kind", value: &c.xor,
			usage: "the network the full level draws: binary, or ternary for the targets with a ternary XOR"},
		{name: "reuse", arg: "list", value: &c.reuse,
			usage: "comma-separated sharing levels to write: none, naive, full"},
		{name: "dir", arg: "path", value: &c.dir,
			usage: `where to write the documents, or "-" for stdout with exactly one level`},
	}
}

func (c *graphCmd) defaults() {
	c.shape, c.beta, c.xor, c.reuse, c.dir = "12x4", 2, "ternary", "none,naive,full", "."
}

func (c *graphCmd) run(x *xtask, args []string) error {
	if len(args) > 0 {
		return fmt.Errorf("unexpected argument %s", strconv.Quote(args[0]))
	}
	s, err := graphShape(c.shape, c.beta)
	if err != nil {
		return err
	}
	levels, err := graphLevels(c.reuse)
	if err != nil {
		return err
	}
	kind, ok := parseCbitXor(c.xor)
	if !ok {
		return fmt.Errorf("-xor %s: want binary or ternary", strconv.Quote(c.xor))
	}
	if c.dir == "-" && len(levels) != 1 {
		return fmt.Errorf(`-dir "-" prints one document, so ask for exactly one level with -reuse`)
	}
	if c.dir != "-" {
		if err := os.MkdirAll(c.dir, 0o755); err != nil {
			return err
		}
	}

	// A directory of networks that cannot be found leaves every shape to the greedy network, and
	// the line of each document says which network it holds.
	nets, err := toolDir(cbitNetsDirName)
	if err != nil {
		nets = ""
	}
	for _, l := range levels {
		n, source, err := graphNet(s, l, nets, kind)
		if err != nil {
			return err
		}
		doc := cbitDot(n, fmt.Sprintf("%dx%d beta %d, level %s, %s", s.inputs, cbitOutputs, c.beta, l, source))
		if c.dir == "-" {
			fmt.Fprint(x.out, doc)
			continue
		}
		path := filepath.Join(c.dir, fmt.Sprintf("cbit-%dx%d-%d-%s.dot", s.inputs, cbitOutputs, c.beta, l))
		if err := os.WriteFile(path, []byte(doc), 0o644); err != nil {
			return err
		}
		x.step("%s: %d XORs (%d ternary), %d multiplies, %s -> %s",
			l, n.xor2+n.xor3, n.xor3, n.mulLive, source, path)
	}
	return nil
}

// graphShape returns the shape the command draws: the shape of the table when its inputs and its
// beta match one, so that the committed network of that shape is found, and a shape of the same
// beta on every output otherwise.
func graphShape(name string, beta int) (cbitShape, error) {
	inputs, outputs, ok := parseShapeName(strings.TrimSpace(name))
	if !ok {
		return cbitShape{}, fmt.Errorf("-shape wants inputs and outputs as 12x4, not %s", strconv.Quote(name))
	}
	if outputs != cbitOutputs {
		return cbitShape{}, fmt.Errorf("-shape %s: the family has %d outputs", name, cbitOutputs)
	}
	if inputs < 1 || inputs+outputs > 256 {
		return cbitShape{}, fmt.Errorf("-shape %s: the field holds at most 256 shards", name)
	}
	if beta < 2 || beta > 255 {
		return cbitShape{}, fmt.Errorf("-beta %d is not a field element above 1", beta)
	}
	if err := cbitBasisError(byte(beta)); err != nil {
		return cbitShape{}, err
	}
	var betas [cbitOutputs]byte
	for i := range betas {
		betas[i] = byte(beta)
	}
	for _, s := range cbitShapes {
		if s.inputs == inputs && s.betas == betas {
			return s, nil
		}
	}
	return cbitShape{inputs: inputs, betas: betas}, nil
}

// cbitBasisError returns the error of a beta whose eight powers are no basis of the field, which is
// the case cbitCoords panics on.
func cbitBasisError(beta byte) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("-beta %d: %v", beta, r)
		}
	}()
	cbitCoords(beta)
	return nil
}

// graphLevels reads the -reuse list.
func graphLevels(list string) ([]cbitLevel, error) {
	var levels []cbitLevel
	for _, name := range splitList(list) {
		l, ok := parseCbitLevel(name)
		if !ok {
			return nil, fmt.Errorf("unknown sharing level %s, want none, naive or full", strconv.Quote(name))
		}
		levels = append(levels, l)
	}
	if len(levels) == 0 {
		return nil, fmt.Errorf("-reuse names no sharing level")
	}
	return levels, nil
}

// graphNet returns the network the command draws for a shape at a level, and a few words that say
// where it came from. Only the full level reads a committed network of the kind of XOR, because the
// other two levels exist to show what the greedy builder saves.
func graphNet(s cbitShape, level cbitLevel, nets string, kind cbitXor) (*cbitNet, string, error) {
	if level != cbitFull {
		betas := s.betaSlice()
		return buildCbitNetLevel(s.coef(), betas, level), "greedy builder", nil
	}
	n, fromFile, err := cbitNetOfShape(nets, s, kind)
	if err != nil {
		return nil, "", err
	}
	if fromFile {
		return n, "committed network " + filepath.Base(n.path), nil
	}
	return n, "greedy builder", nil
}

// cbitDot returns the Graphviz document of a network. The network flows from left to right: the
// inputs, then one node per operation with its operands feeding it, then the outputs. An XOR node
// is an ellipse and a multiply node a box. The name of a node lists the row sums y and the Horner
// steps h that its signal serves, so that shared work shows as a node with more than one name. The
// document leaves out the gates that no output reaches, because they cost nothing.
func cbitDot(n *cbitNet, title string) string {
	// Labels hold only names and operators. A line break in a label is a backslash and an n in the
	// document, so the label is not run through %q, which would escape the backslash.
	label := func(lines ...string) string {
		return `"` + strings.Join(lines, `\n`) + `"`
	}
	tags := map[int][]string{}
	add := func(s int, tag string) {
		if s < 0 || slices.Contains(tags[s], tag) {
			return
		}
		tags[s] = append(tags[s], tag)
	}
	for i := range n.outputs {
		for k := range 8 {
			add(n.y[i][k], fmt.Sprintf("y%d[%d]", i, k))
		}
	}
	for k := range 8 {
		for _, g := range n.groups[k] {
			add(g.h, fmt.Sprintf("h%d", k))
		}
	}

	var b strings.Builder
	fmt.Fprintf(&b, "// cbit network %s\n", title)
	fmt.Fprintf(&b, "// %d XORs (%d of three operands), %d multiplies\n", n.xor2+n.xor3, n.xor3, n.mulLive)
	b.WriteString("digraph cbit {\n")
	b.WriteString("\trankdir=LR;\n")
	b.WriteString("\tgraph [nodesep=0.20 ranksep=0.55 concentrate=true];\n")
	b.WriteString("\tnode [fontsize=10];\n")
	b.WriteString("\tedge [fontsize=8];\n")

	// The inputs stand in one column. A row of one input is that signal itself, so an input node
	// carries the names of the rows it is.
	b.WriteString("\t{ rank=same;\n")
	for j := range n.inputs {
		name := append([]string{fmt.Sprintf("in%d", j)}, tags[j]...)
		fmt.Fprintf(&b, "\t\tin%d [shape=ellipse, style=filled, fillcolor=\"#cfe3f7\", label=%s];\n", j, label(name...))
	}
	b.WriteString("\t}\n")

	// The operations come in the order that produces their signals, so that every edge runs from a
	// lower signal to a higher one and the layout never works against the flow.
	node := func(signal int) string {
		if signal < n.inputs {
			return fmt.Sprintf("in%d", signal)
		}
		return fmt.Sprintf("s%d", signal)
	}
	for idx, op := range n.ops {
		if !n.live[idx] {
			continue
		}
		s := n.inputs + idx
		var kind string
		shape, fill := "ellipse", "#fdf6b2"
		operands := op.src[:2]
		switch {
		case op.mul:
			kind = fmt.Sprintf("multiply by %d", op.cst)
			shape, fill = "box", "#f6d3d3"
			operands = op.src[:1]
		case op.three:
			kind = "xor of three"
			operands = op.src[:3]
		default:
			kind = "xor"
		}
		lines := append([]string{kind, fmt.Sprintf("signal %d", s)}, tags[s]...)
		fmt.Fprintf(&b, "\ts%d [shape=%s, style=filled, fillcolor=%q, label=%s];\n", s, shape, fill, label(lines...))
		for _, from := range operands {
			fmt.Fprintf(&b, "\t%s -> s%d;\n", node(from), s)
		}
	}

	// The outputs stand in one column on the right. Each one is driven by the Horner step of
	// level 0.
	b.WriteString("\t{ rank=sink;\n")
	for i := range n.outputs {
		fmt.Fprintf(&b, "\t\tout%d [shape=ellipse, style=filled, fillcolor=\"#cde7cd\"];\n", i)
		if s := n.out[i]; s < 0 {
			fmt.Fprintf(&b, "\t\tzero%d [shape=ellipse, label=\"0\"] -> out%d;\n", i, i)
		} else {
			fmt.Fprintf(&b, "\t\t%s -> out%d;\n", node(s), i)
		}
	}
	b.WriteString("\t}\n")
	b.WriteString("}\n")
	return b.String()
}
