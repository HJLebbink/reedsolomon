// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The search command: the fastest kernel variant per shape, found on the machine at hand.
//
// The search has three parts, so that the timing of a machine needs nothing but Go. The gen part
// lowers every variant of an architecture, every setting of the two knobs of the body for every
// shape together with every scheduling model of the architecture, models the block loop of each of
// them with llvm-mca, keeps the ones the model does not call clearly slower, and writes those into
// files of their own under the build tag gf256search, beside a test that runs every one of them
// against the pure Go multiply and a benchmark that times them all against the kernels of the
// package. go test then runs that benchmark on the machine that is to be timed, and pick reads its
// output, takes the median of the runs of every variant at each shard size, and writes the winner
// per shape into _gen/gf256/tuned.json, keyed by architecture, CPU name and shape. The clean part
// takes the generated files away again.
//
// A variant wins a shape only if its median at the largest shard size beats that of every other
// variant of the shape and the smallest of its runs beats the median of the base, the kernels of the
// package that do the same multiply today. Otherwise the entry of the table records the base, which
// is what the lower command then writes for that CPU.

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"go/format"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// The names of everything the search writes.
const (
	// searchTag is the build tag of every generated search file: a normal build of the package
	// never sees them.
	searchTag = "gf256search"

	// searchGenerator names the command that writes the generated files, in the line Go's tools
	// look for.
	searchGenerator = "go run ./gf256/xtask search gen"

	// searchBenchmark is the benchmark of the generated test file, which the run script of a
	// machine filters on.
	searchBenchmark = "BenchmarkGF256Search"

	// searchStem is the front of the name of every generated file of an architecture.
	searchStem = "galois_gf256search_"

	// searchBase is the implementation every other variant of a shape is timed against: the
	// kernels of the package that do the same multiply today.
	searchBase = "base"

	// tunedName is the file of the table the pick part writes, in _gen/gf256 beside the MLIR sources.
	tunedName = "tuned.json"
)

// The filter the gen part applies to what llvm-mca modeled.
const (
	// searchIterations is the number of iterations llvm-mca runs a loop for, enough of them that
	// the fill and the drain of the pipeline are a small part of the total.
	searchIterations = 20

	// searchMargin is the gap to the best modeled cycles of a shape a variant may still have and be
	// kept, as a share of the best: 10 percent.
	searchMargin = 0.10

	// searchDefaultKeep is the most variants of one shape the gen part keeps when -keep names none.
	searchDefaultKeep = 8

	// measureBytes is the span of one input the modeled cycles of a variant are counted for: the
	// cycles one block iteration costs, per 64 bytes of each input that iteration covers.
	measureBytes = 64
)

// defaultSearchShapes are the shapes of two common storage layouts: the 8 drive layout with its
// 4 data shards and 4 parity shards, and the 16 drive layout with 12 and 4.
const defaultSearchShapes = "4x4,12x4"

// searchMaxInputs and searchMaxOutputs bound the shapes the search can time: the kernels of the
// package that a base is built from cover at most 10 inputs, so a wider shape runs as those 10 with
// the rest XORing into the outputs, and the generators of the package write up to 10 outputs.
const (
	searchMaxInputs  = 20
	searchMaxOutputs = 10
)

// searchModel is one scheduling model of an architecture: the name opt, llc and llvm-mca are given,
// and the short name a variant of the search carries, which holds no character a benchmark filter
// may not.
type searchModel struct {
	mcpu  string
	short string
}

// searchArchs are the architectures the search enumerates, in the order the help names them.
var searchArchs = []string{"amd64", "arm64"}

// searchModels are the scheduling models every variant is lowered with, per architecture: the CPUs
// the kernels of this package are timed on.
var searchModels = map[string][]searchModel{
	"amd64": {
		{mcpu: "sapphirerapids", short: "spr"},
		{mcpu: "znver4", short: "znver4"},
	},
	"arm64": {
		{mcpu: "cortex-x925", short: "x925"},
		{mcpu: "cortex-a725", short: "a725"},
		{mcpu: "neoverse-v2", short: "nv2"},
	},
}

// searchModelByName returns the model of a CPU, with the architecture it belongs to.
func searchModelByName(cpu string) (searchModel, string, bool) {
	for _, goarch := range searchArchs {
		for _, m := range searchModels[goarch] {
			if m.mcpu == cpu || m.short == cpu {
				return m, goarch, true
			}
		}
	}
	return searchModel{}, "", false
}

// targetByName returns the target a generated kernel of the search was lowered from.
func targetByName(name string) (*target, bool) {
	for _, t := range kernelTargets {
		if t.name == name {
			return t, true
		}
	}
	return nil, false
}

// searchTargets returns the targets of an architecture: every file of the MLIR directory whose
// kernels run on it.
func searchTargets(goarch string) []*target {
	var ts []*target
	for _, t := range kernelTargets {
		if t.goarch == goarch {
			ts = append(ts, t)
		}
	}
	return ts
}

// vectorRegisters is the number of vector registers of a target that names none.
const vectorRegisters = 32

// searchKnob is one setting of the two knobs of the body.
type searchKnob struct {
	vectors int
	hoist   bool
}

// impl returns the two knobs as a variant names them: u2l for two data vectors of one input per
// iteration and the coefficients read inside the block loop.
func (k searchKnob) impl() string {
	return (&kernel{vectors: k.vectors, hoist: k.hoist}).impl()
}

// searchKnobs returns the settings of the two knobs the target allows for a shape, U ascending and
// for each U the hoisted reads first. H, the place the coefficients are read, is a free choice
// except where the coefficients cannot be held before the block loop at all: a shape whose
// coefficients fill more than twice the vector registers of the target would spend the loop
// spilling them, so it reads them inside the loop only.
func searchKnobs(t *target, inputs, outputs int) []searchKnob {
	hoists := []bool{true, false}
	regs := t.vectorRegs
	if regs == 0 {
		regs = vectorRegisters
	}
	coefRegs := (t.coefBytes + t.width - 1) / t.width
	if inputs*outputs*coefRegs > 2*regs {
		hoists = []bool{false}
	}
	var knobs []searchKnob
	for _, u := range t.vectors {
		for _, h := range hoists {
			knobs = append(knobs, searchKnob{vectors: u, hoist: h})
		}
	}
	return knobs
}

// shapeDim is one shape of the matrix multiply: its inputs and its outputs.
type shapeDim struct {
	inputs  int
	outputs int
}

// String returns the shape the way the table and the benchmark name it: 12x4.
func (s shapeDim) String() string { return fmt.Sprintf("%dx%d", s.inputs, s.outputs) }

// parseShapes reads the -shapes list of the gen part, the shapes to search, as 4x4,12x4.
func parseShapes(list string) ([]shapeDim, error) {
	if strings.TrimSpace(list) == "" {
		return nil, fmt.Errorf("-shapes names no shape")
	}
	var shapes []shapeDim
	for _, name := range strings.Split(list, ",") {
		name = strings.TrimSpace(name)
		i, o, ok := strings.Cut(name, "x")
		if !ok {
			return nil, fmt.Errorf("-shapes wants inputs and outputs of the multiply, as %s, not %s",
				defaultSearchShapes, strconv.Quote(name))
		}
		inputs, err := strconv.Atoi(strings.TrimSpace(i))
		if err != nil {
			return nil, fmt.Errorf("-shapes: %s holds no number of inputs", strconv.Quote(name))
		}
		outputs, err := strconv.Atoi(strings.TrimSpace(o))
		if err != nil {
			return nil, fmt.Errorf("-shapes: %s holds no number of outputs", strconv.Quote(name))
		}
		switch {
		case inputs < 1 || outputs < 1:
			return nil, fmt.Errorf("shape %s: a multiply of no input or no output is no kernel", name)
		case inputs > searchMaxInputs || outputs > searchMaxOutputs:
			return nil, fmt.Errorf("shape %s: the base of a shape runs on the kernels of the package, which cover %d inputs and %d outputs",
				name, searchMaxInputs, searchMaxOutputs)
		}
		shapes = append(shapes, shapeDim{inputs: inputs, outputs: outputs})
	}
	return shapes, nil
}

// variant is one kernel variant of the search: the kernel gen lowers for it, the name the table and
// the benchmark give it, and what became of it once its loop had been modeled.
type variant struct {
	k     *kernel
	model searchModel
	shape shapeDim

	// name is the variant of the table: the name of the target, the two knobs and the scheduling
	// model, as neon_u2l_x925.
	name string

	// insns is the number of instructions of the block loop and cycles the modeled cycles of one
	// pass through it, per 64 bytes of each input.
	insns  int
	cycles float64

	// kept is one of the variants the search writes, and drop says why it is not, when it is not.
	kept bool
	drop string

	// asm holds the machine code of the kernel and its glue, and decl the Go declaration of the
	// glue, as the lowering wrote them.
	asm  []byte
	decl []byte
}

// enumerate returns every variant of an architecture: every target file of it, every setting of the
// two knobs each of them allows for the shapes, and every scheduling model of the architecture. The
// order is that of the shapes, the targets, the models and the knobs, so that a run of the search
// lowers and prints the same variants in the same order.
func enumerate(targets []*target, shapes []shapeDim, models []searchModel) []*variant {
	var variants []*variant
	for _, sh := range shapes {
		for _, t := range targets {
			for _, m := range models {
				for _, kn := range searchKnobs(t, sh.inputs, sh.outputs) {
					v := &variant{
						k:     newModelKernel(t, sh.inputs, sh.outputs, kn.vectors, kn.hoist, m.short),
						model: m,
						shape: sh,
						name:  fmt.Sprintf("%s_%s_%s", t.name, kn.impl(), m.short),
					}
					v.k.mcpu = m.mcpu
					variants = append(variants, v)
				}
			}
		}
	}
	return variants
}

// shapeVariants returns the variants of one shape, in the order they were enumerated.
func shapeVariants(variants []*variant, sh shapeDim) []*variant {
	var out []*variant
	for _, v := range variants {
		if v.shape == sh {
			out = append(out, v)
		}
	}
	return out
}

// keepVariants marks which of the modeled variants of one shape the search keeps: those whose
// modeled cycles per 64 bytes of each input stand within margin of the best of the shape, the best
// keep of them. Everything else is marked dropped, with the reason that took it out.
func keepVariants(vs []*variant, margin float64, keep int) {
	// A variant of no modeled cycles never reached the model, whatever its reason says.
	modeled := func(v *variant) bool { return v != nil && v.drop == "" && v.cycles > 0 }
	var best *variant
	for _, v := range vs {
		if !modeled(v) {
			continue
		}
		if best == nil || v.cycles < best.cycles {
			best = v
		}
	}
	if best == nil {
		for _, v := range vs {
			if v.drop == "" {
				v.drop = "no variant of the shape reached the model"
			}
		}
		return
	}
	// The variants within the margin, the fastest first, the name breaking a tie so that the choice
	// of which keep of them to write does not depend on the order they were enumerated in.
	var within []*variant
	limit := best.cycles * (1 + margin)
	for _, v := range vs {
		if modeled(v) && v.cycles <= limit {
			within = append(within, v)
		}
	}
	sort.Slice(within, func(i, j int) bool {
		if within[i].cycles != within[j].cycles {
			return within[i].cycles < within[j].cycles
		}
		return within[i].name < within[j].name
	})
	for i, v := range within {
		if i < keep {
			v.kept = true
			continue
		}
		v.drop = fmt.Sprintf("within the margin, %d variants of the shape are modeled faster", i)
	}
	for _, v := range vs {
		switch {
		case v.kept, v.drop != "":
		case !modeled(v):
			v.drop = "no cycles of its own reached the model"
		case v.cycles/best.cycles-1 > margin:
			v.drop = fmt.Sprintf("%.0f percent over the best modeled cycles of the shape",
				100*(v.cycles/best.cycles-1))
		}
	}
}

// searchCmd is the search command: the three parts of the search.
type searchCmd struct{}

func (c *searchCmd) name() string { return "search" }

func (c *searchCmd) summary() string {
	return "find the fastest kernel variant per shape and record it per CPU"
}

func (c *searchCmd) detail() string {
	return "The search has four parts, so that the timing of a machine needs nothing but Go.\n" +
		"gen lowers every variant of an architecture, models its block loop with llvm-mca, and\n" +
		"writes the kept ones under a build tag of their own, beside the test and the benchmark that\n" +
		"run them. go test of the package then times them on the machine at hand, and pick reads the\n" +
		"benchmark output and writes the winner per shape into _gen/gf256/tuned.json. clean takes\n" +
		"the generated files away again. net searches for the XOR network of a shape of the\n" +
		"coefficient-bit family and writes the file of _gen/gf256/nets that holds it."
}

func (c *searchCmd) flags() []flagSpec { return nil }

func (c *searchCmd) defaults() {}

func (c *searchCmd) run(x *xtask, args []string) error {
	return fmt.Errorf("search needs the name of a part, not %s", strings.Join(args, " "))
}

func (c *searchCmd) parts() []part {
	return []part{&searchGenCmd{}, &searchNetCmd{}, &searchPickCmd{}, &searchCleanCmd{}}
}

// searchGenCmd is the gen part of the search: lower every variant of an architecture, model its
// block loop, and write the kept ones, their test and their benchmark into the package.
type searchGenCmd struct {
	kernelPaths
	arch   string
	mcaCPU string
	shapes string
	keep   int
}

func (c *searchGenCmd) name() string { return "gen" }

func (c *searchGenCmd) summary() string {
	return "lower every variant of an architecture, model its loop, and write the kept ones"
}

func (c *searchGenCmd) detail() string {
	return "Every variant of the architecture is lowered with the steps of the lower command, its\n" +
		"block loop is modeled with llvm-mca, and those within 10 percent of the best modeled cycles\n" +
		"per 64 bytes of each input are kept, at most -keep of them per shape. The kept ones go into\n" +
		"galois_gf256search_<arch>.s and .go of the package, beside a test file that runs every one\n" +
		"of them against the pure Go multiply and benchmarks them against the kernels of the package\n" +
		"under the name BenchmarkGF256Search/<shape>/<variant>/<size>. All three carry the build tag\n" +
		"gf256search, which a normal build of the package does not have."
}

func (c *searchGenCmd) flags() []flagSpec {
	return append(c.kernelPaths.flags(), []flagSpec{
		{
			name: "arch", arg: "arch", value: &c.arch,
			usage: "the architecture to enumerate, amd64 or arm64 (required)",
		},
		{
			name: "mca-cpu", arg: "cpu", value: &c.mcaCPU,
			usage: "the CPU llvm-mca models the loops with, given to its -mcpu (default: the scheduling model of the target)",
		},
		{
			name: "shapes", arg: "list", value: &c.shapes,
			usage: "the shapes to search, as inputs x outputs, separated by commas (default: " + defaultSearchShapes + ")",
		},
		{
			name: "keep", arg: "n", value: &c.keep,
			usage: "the most variants kept per shape (default: " + strconv.Itoa(searchDefaultKeep) + ")",
		},
	}...)
}

func (c *searchGenCmd) defaults() {
	c.shapes = defaultSearchShapes
	c.keep = searchDefaultKeep
}

func (c *searchGenCmd) run(x *xtask, args []string) error {
	if len(args) > 0 {
		return fmt.Errorf("gen takes no arguments, not %s", strings.Join(args, " "))
	}
	if err := c.resolve(); err != nil {
		return err
	}
	if c.arch == "" {
		return fmt.Errorf("gen needs the architecture to enumerate, name it with -arch: %s",
			strings.Join(searchArchs, " or "))
	}
	models, ok := searchModels[c.arch]
	if !ok {
		return fmt.Errorf("unknown -arch %s: gen enumerates %s", strconv.Quote(c.arch),
			strings.Join(searchArchs, " and "))
	}
	targets := searchTargets(c.arch)
	if len(targets) == 0 {
		return fmt.Errorf("no target file of %s lowers to %s", c.mlir, c.arch)
	}
	shapes, err := parseShapes(c.shapes)
	if err != nil {
		return err
	}
	if c.keep < 1 {
		return fmt.Errorf("-keep wants at least 1 variant per shape, not %d", c.keep)
	}
	if c.mcaCPU == "" {
		c.mcaCPU = targets[0].mcpu
	}

	variants := enumerate(targets, shapes, models)
	x.printf("%s: %d %s of %d %s over %d %s, %d scheduling %s", c.arch,
		len(variants), plural(len(variants), "variant"),
		len(targets), plural(len(targets), "target"),
		len(shapes), plural(len(shapes), "shape"),
		len(models), plural(len(models), "model"))
	x.printf("  llvm-mca -mtriple=%s -mcpu=%s -iterations=%d, keeping the %d best per shape within %.0f percent",
		targets[0].triple, c.mcaCPU, searchIterations, c.keep, 100*searchMargin)

	tmp, err := os.MkdirTemp("", "xtask-search")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	d := &lowering{llvm: llvm{dir: c.llvm}, mlir: c.mlir, tmp: tmp}

	for _, v := range variants {
		if err := c.lowerAndModel(d, x, v); err != nil {
			v.drop = err.Error()
			x.failf("%s: %v", v.name, err)
		}
	}
	for _, sh := range shapes {
		keepVariants(shapeVariants(variants, sh), searchMargin, c.keep)
	}
	x.printf("")
	printVariants(x, shapes, variants)

	var kept []*variant
	for _, v := range variants {
		if v.kept {
			kept = append(kept, v)
		}
	}
	if len(kept) == 0 {
		return fmt.Errorf("no variant of %s survived the model of -mcpu=%s: %d were lowered",
			c.arch, c.mcaCPU, len(variants))
	}
	names, err := writeSearchFiles(c.arch, c.out, kept)
	if err != nil {
		return err
	}
	x.step("wrote %d variants of %s: %s", len(kept), c.arch, strings.Join(names, ", "))
	x.printf("time them with %s, then record the winner with %s",
		x.paint(cyanBold, "go test -tags "+searchTag+" -bench BenchmarkGF256Search ."),
		x.paint(cyanBold, "xtask search pick -cpu <cpu> <output>"))
	return nil
}

// lowerAndModel lowers one variant with the steps of the lower command and models its block loop,
// filling in the cycles llvm-mca counts for a pass through it per 64 bytes of each input.
func (c *searchGenCmd) lowerAndModel(d *lowering, x *xtask, v *variant) error {
	var s, decl bytes.Buffer
	listing, err := d.gen(&s, &decl, v.k)
	if err != nil {
		return err
	}
	v.asm = append([]byte(nil), s.Bytes()...)
	v.decl = append([]byte(nil), decl.Bytes()...)
	loop, insns, err := blockLoop(listing, v.k.name)
	if err != nil {
		return err
	}
	cycles, err := d.llvm.mcaCycles(loop, v.k.target, c.mcaCPU, searchIterations)
	if err != nil {
		return err
	}
	v.insns = insns
	v.cycles = cycles * measureBytes / float64(v.k.bytes())
	x.step("%s: %d instructions in the block loop, %.2f cycles per 64 bytes of each input",
		v.name, v.insns, v.cycles)
	return nil
}

// variantHead are the columns of the table of the gen part. The modeled cycles are those of one pass
// through the block loop per 64 bytes of each input, which is what the variants of one shape are
// compared on.
var variantHead = []string{"shape", "variant", "model", "insns", "cycles", "verdict"}

// printVariants writes one line per variant of every shape, in the order they were enumerated, and
// colors the kept ones.
func printVariants(x *xtask, shapes []shapeDim, variants []*variant) {
	rows := make([][]string, 0, len(variants))
	for _, sh := range shapes {
		for _, v := range shapeVariants(variants, sh) {
			verdict := x.paint(greenBold, "kept")
			switch {
			case v.kept:
			case v.drop != "":
				verdict = x.paint(yellow, v.drop)
			default:
				verdict = x.paint(yellow, "dropped")
			}
			rows = append(rows, []string{
				sh.String(), v.name, v.model.mcpu,
				strconv.Itoa(v.insns), cyclesText(v.cycles), verdict,
			})
		}
	}
	printRows(x, variantHead, rows)
}

// cyclesText renders the modeled cycles of a variant, or a dash for one that never reached the
// model.
func cyclesText(v float64) string {
	if v == 0 {
		return "-"
	}
	return strconv.FormatFloat(v, 'f', 2, 64)
}

// blockLoop returns the block loop of the function name of an llc listing and the number of
// instructions in it: the lines between the label a backward branch returns to and that branch, of
// the widest loop of the function. The block loop is what a kernel runs once per block of a shard,
// and the prologue that reads the slice headers and the coefficients runs once for the whole call,
// so it is the loop alone whose throughput the search compares.
func blockLoop(listing, name string) (string, int, error) {
	lines := strings.Split(strings.ReplaceAll(listing, "\r\n", "\n"), "\n")
	at := -1
	for i, l := range lines {
		if strings.TrimRight(l, " \t") == name+":" {
			at = i
			break
		}
	}
	if at < 0 {
		return "", 0, fmt.Errorf("the listing of %s holds no such function", name)
	}
	end := len(lines)
	for i := at; i < len(lines); i++ {
		if strings.HasPrefix(lines[i], ".Lfunc_end") {
			end = i
			break
		}
	}
	defined := map[string]int{}
	for i := at; i < end; i++ {
		if l := strings.Trim(strings.TrimRight(lines[i], " \t"), " \t"); labelLine(l) {
			defined[strings.TrimSuffix(l, ":")] = i
		}
	}
	from, to, found := 0, 0, false
	for i := at; i < end; i++ {
		target := branchTarget(strings.TrimLeft(lines[i], " \t"))
		if target == "" {
			continue
		}
		at, ok := defined[target]
		if !ok || at > i {
			continue
		}
		if !found || i-at > to-from {
			from, to, found = at, i, true
		}
	}
	if !found {
		return "", 0, fmt.Errorf("%s: the listing holds no loop that returns to a label of the function", name)
	}
	var b strings.Builder
	insns := 0
	for i := from; i <= to; i++ {
		l := strings.TrimRight(lines[i], " \t")
		if plain := strings.TrimLeft(l, " \t"); plain == "" || labelLine(plain) ||
			strings.HasPrefix(plain, ".p2align") || strings.HasPrefix(plain, "#") {
			continue
		}
		if b.Len() > 0 {
			b.WriteString("\n")
		}
		b.WriteString(l)
		insns++
	}
	return b.String(), insns, nil
}

// labelLine reports whether a line of a listing holds nothing but a label.
func labelLine(l string) bool {
	return strings.HasSuffix(l, ":") && l != ":" && !strings.ContainsAny(l[:len(l)-1], " \t")
}

// branchTarget returns the label a branch line of a listing jumps to, and the empty string for any
// other instruction.
func branchTarget(line string) string {
	words := strings.Fields(line)
	if len(words) < 2 {
		return ""
	}
	mnemonic := strings.ToLower(words[0])
	branch := strings.HasPrefix(mnemonic, "j") ||
		mnemonic == "b" || strings.HasPrefix(mnemonic, "b.") ||
		mnemonic == "cbz" || mnemonic == "cbnz" || mnemonic == "tbz" || mnemonic == "tbnz"
	if !branch {
		return ""
	}
	target := ""
	// The label is the first word of the operands that is one of the function, which is what an
	// assembler writes for a local label. Everything behind a comment of the listing is no operand,
	// and the # of an arm64 immediate is no label.
	for _, word := range words[1:] {
		if i := strings.Index(word, "//"); i >= 0 {
			word = word[:i]
		}
		if strings.HasPrefix(word, ".L") {
			target = word
			break
		}
	}
	if target == "" {
		return ""
	}
	return strings.TrimRight(target, " \t")
}

// mcaCycles runs llvm-mca over the block loop of a variant and returns the cycles it models for one
// pass through the loop. The scheduling model is that of the CPU the machine at hand is to be timed
// as, whatever model llc wrote the loop for: the same loop through the model of another CPU shows
// how much of its cost that CPU would see.
func (l llvm) mcaCycles(loop string, t *target, mcaCPU string, iterations int) (float64, error) {
	text := loop
	if t.intel {
		// The listings hold Intel syntax without the directive that asks for it.
		text = ".intel_syntax noprefix\n" + loop
	}
	args := []string{
		"-mtriple=" + t.triple,
		"-mcpu=" + mcaCPU,
		"-mattr=" + strings.Join(t.mc, ","),
		"-iterations=" + strconv.Itoa(iterations),
		"-",
	}
	out, err := l.tool("llvm-mca", args, []byte(text))
	if err != nil {
		return 0, fmt.Errorf("-mcpu=%s: %w", mcaCPU, err)
	}
	return mcaSummary(string(out), iterations)
}

// mcaSummary returns the cycles of one iteration out of the summary llvm-mca wrote: the total number
// of cycles of the run over the number of iterations it modeled them for.
func mcaSummary(out string, iterations int) (float64, error) {
	total, runs := 0.0, 0
	for _, line := range strings.Split(strings.ReplaceAll(out, "\r\n", "\n"), "\n") {
		name, value, ok := strings.Cut(strings.TrimSpace(line), ":")
		if !ok {
			continue
		}
		v, err := strconv.ParseFloat(strings.TrimSpace(value), 64)
		if err != nil {
			continue
		}
		switch strings.TrimSpace(name) {
		case "Total Cycles":
			total = v
		case "Iterations":
			runs = int(v)
		}
	}
	if total <= 0 {
		return 0, fmt.Errorf("the output of llvm-mca holds no total cycles:\n%s", out)
	}
	if runs <= 0 {
		runs = iterations
	}
	return total / float64(runs), nil
}

// searchFileNames returns the generated files of an architecture: the assembly of the kept variants,
// the Go declarations of their glue, and the test and the benchmark that run them.
func searchFileNames(goarch string) []string {
	stem := searchStem + goarch
	return []string{stem + ".s", stem + ".go", stem + "_test.go"}
}

// searchBuildLine is the build constraint of the generated files: the tag of the search beside the
// line of galois_gen_amd64.go, so that a normal build of the package sees none of them.
const searchBuildLine = searchTag + " && " + buildLine

// searchFileHead is the front of every generated file of the search: the line that says what wrote
// it, the header of the package, and its build constraint.
func searchFileHead() string {
	return fileHead(searchGenerator, searchBuildLine)
}

// writeSearchFiles writes the generated files of an architecture into dir and returns their names.
func writeSearchFiles(goarch, dir string, kept []*variant) ([]string, error) {
	names := searchFileNames(goarch)
	out := []string{
		searchFileHead() + asmHead,
		searchFileHead() + goHead,
	}
	for _, v := range kept {
		out[0] = out[0] + string(v.asm)
		out[1] = out[1] + string(v.decl)
	}
	test, err := searchTestFile(goarch, kept)
	if err != nil {
		return nil, err
	}
	for i, text := range out {
		if err := os.WriteFile(filepath.Join(dir, names[i]), []byte(text), 0o644); err != nil {
			return nil, err
		}
	}
	if err := os.WriteFile(filepath.Join(dir, names[2]), test, 0o644); err != nil {
		return nil, err
	}
	return names, nil
}

// searchTestImports and searchTestHarness are the fixed part of the generated test file: the
// imports, the test that runs every variant against the pure Go multiply and the benchmark that
// times them. The table of variants follows it. Both use what the kernel test files of the package
// declare, which the tag of the search builds beside them: the call and shape types, the builders
// of a call, checkShape, benchShape, and skipUnlessKernels, the check that the CPU has a path for
// the kernels of the architecture.
const searchTestImports = `
import "testing"
`

// searchTestHarness is the test and the benchmark of the generated test file.
const searchTestHarness = `
// TestGF256Search runs every kept variant of every searched shape with the checks of checkShape:
// against galMultiply and XOR, with the bytes outside the range a variant writes left as they were.
func TestGF256Search(t *testing.T) {
	skipUnlessKernels(t)
	for _, sh := range searchShapes {
		t.Run(sh.name, func(t *testing.T) { checkShape(t, sh, nil) })
	}
}

// ` + searchBenchmark + ` times one call of every searched variant with the timing of benchShape,
// under the name ` + searchBenchmark + `/<shape>/<variant>/<size>.
func ` + searchBenchmark + `(b *testing.B) {
	skipUnlessKernels(b)
	for _, sh := range searchShapes {
		b.Run(sh.name, func(b *testing.B) { benchShape(b, sh, nil) })
	}
}
`

// searchTestFile returns the generated test file of an architecture: the harness of the search and
// the table of the kept variants, with the base of every shape in front of them, formatted the way
// gofmt writes Go.
func searchTestFile(goarch string, kept []*variant) ([]byte, error) {
	callOf := func(v *variant) string {
		return fmt.Sprintf("gfniCall(%q, %d, %s, %d, 0, %d),",
			v.name, v.k.bytes(), v.k.name, v.k.inputs, v.k.outputs)
	}
	baseOf := func(sh shapeDim) string {
		if sh.inputs <= 10 {
			return fmt.Sprintf("gfniCall(%q, %d, mulGFNI_%dx%d_64, %d, 0, %d),",
				searchBase, gfni512.width, sh.inputs, sh.outputs, sh.inputs, sh.outputs)
		}
		// The package has no kernel of more than 10 inputs: it runs the 10 input one on the first
		// ten and the one that XORs into the outputs on the rest, each with the matrix
		// genGFNIMatrix builds for its inputs.
		return fmt.Sprintf("callParts(%q, %d,\n\t\t\tgfniCall(\"\", %d, mulGFNI_10x%d_64, 10, 0, %d),\n"+
			"\t\t\tgfniCall(\"\", %d, mulGFNI_%dx%d_64Xor, %d, 10, %d)),",
			searchBase, gfni512.width, gfni512.width, sh.outputs, sh.outputs,
			gfni512.width, sh.inputs-10, sh.outputs, sh.inputs-10, sh.outputs)
	}
	if goarch != "amd64" {
		callOf = func(v *variant) string {
			return fmt.Sprintf("codeGenCall(%q, %d, neonVectorLength, %s, %d, 0, %d),",
				v.name, v.k.bytes(), v.k.name, v.k.inputs, v.k.outputs)
		}
		baseOf = func(sh shapeDim) string {
			if sh.inputs <= 10 {
				return fmt.Sprintf("codeGenCall(%q, neonVectorLength, neonVectorLength, mulNeon_10x%d, %d, 0, %d),",
					searchBase, sh.outputs, sh.inputs, sh.outputs)
			}
			return fmt.Sprintf("callParts(%q, neonVectorLength,\n\t\t\t"+
				"codeGenCall(\"\", neonVectorLength, neonVectorLength, mulNeon_10x%d, 10, 0, %d),\n\t\t\t"+
				"codeGenCall(\"\", neonVectorLength, neonVectorLength, mulNeon_10x%dXor, %d, 10, %d)),",
				searchBase, sh.outputs, sh.outputs, sh.outputs, sh.inputs-10, sh.outputs)
		}
	}

	var b strings.Builder
	b.WriteString(searchFileHead())
	b.WriteString("package reedsolomon\n")
	b.WriteString(searchTestImports)
	b.WriteString(searchTestHarness)
	b.WriteString(`
// searchShapes are the shapes the search kept variants for, each of them with the kernels of the
// package that do the same multiply beside its variants, under the name ` + searchBase + `.
var searchShapes = []shape{
`)
	// The variants of one shape follow one another, the order enumerate gave them.
	for i := 0; i < len(kept); {
		sh := kept[i].shape
		j := i
		for j < len(kept) && kept[j].shape == sh {
			j++
		}
		fmt.Fprintf(&b, "\t{\n\t\tname: %q,\n\t\tinputs: %d,\n\t\toutputs: %d,\n\t\tcalls: []call{\n\t\t\t%s\n",
			sh.String(), sh.inputs, sh.outputs, baseOf(sh))
		for _, v := range kept[i:j] {
			fmt.Fprintf(&b, "\t\t\t%s\n", callOf(v))
		}
		b.WriteString("\t\t},\n\t},\n")
		i = j
	}
	b.WriteString("}\n")

	src, err := format.Source([]byte(b.String()))
	if err != nil {
		return nil, fmt.Errorf("the generated test file of %s is no Go: %w", goarch, err)
	}
	return src, nil
}

// reCore is the line the run script of a machine writes in front of the benchmarks of one of its
// cores.
var reCore = regexp.MustCompile(`^== core ([0-9]+)$`)

// pickSection is the benchmark output of one core of a machine: the core of its line in the file,
// empty for a file that holds no such line, and the MB/s every search benchmark line of it reported.
type pickSection struct {
	core string
	runs []benchRun
}

// parseBenchSections returns the sections of a benchmark output, in the order of the file. A run
// on a machine with two kinds of cores times the benchmarks on both and writes a line of
// "== core <n>" in front of each of them; a file with no such line is one section of its own.
func parseBenchSections(text string) []pickSection {
	var out []pickSection
	core, lines := "", []string(nil)
	flush := func() {
		var kept []benchRun
		for _, r := range parseBenchOutput(strings.Join(lines, "\n")) {
			if strings.HasPrefix(r.name, searchBenchmark+"/") {
				kept = append(kept, r)
			}
		}
		if len(kept) > 0 {
			out = append(out, pickSection{core: core, runs: kept})
		}
	}
	for _, line := range strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n") {
		if m := reCore.FindStringSubmatch(strings.TrimSpace(line)); m != nil {
			flush()
			core, lines = m[1], nil
			continue
		}
		lines = append(lines, line)
	}
	flush()
	// The lines the script writes in front of the first core name the machine, not a core of it.
	pared := out[:0]
	for _, s := range out {
		if s.core != "" || !hasCore(out) {
			pared = append(pared, s)
		}
	}
	return pared
}

// hasCore reports whether any section of the file came from a line naming a core.
func hasCore(sections []pickSection) bool {
	for _, s := range sections {
		if s.core != "" {
			return true
		}
	}
	return false
}

// searchBench is the name of one benchmark line of the search: the shape, the variant and the shard
// size it ran at.
type searchBench struct {
	shape   shapeDim
	variant string
	size    int
}

// String returns the name the benchmark was run under.
func (b searchBench) String() string {
	return fmt.Sprintf("%s/%s/%s/%d", searchBenchmark, b.shape, b.variant, b.size)
}

// parseSearchBench reads the name a benchmark of the search printed:
// BenchmarkGF256Search/12x4/neon_u2l_x925/87360.
func parseSearchBench(name string) (searchBench, bool) {
	rest, ok := strings.CutPrefix(name, searchBenchmark+"/")
	if !ok {
		return searchBench{}, false
	}
	parts := strings.Split(rest, "/")
	if len(parts) != 3 || parts[1] == "" {
		return searchBench{}, false
	}
	dims, err := parseShapes(parts[0])
	if err != nil || len(dims) != 1 {
		return searchBench{}, false
	}
	size, err := strconv.Atoi(parts[2])
	if err != nil || size <= 0 {
		return searchBench{}, false
	}
	return searchBench{shape: dims[0], variant: parts[1], size: size}, true
}

// variantRuns are the runs of one variant of one shape of one section, the MB/s of each shard size
// it was timed at.
type variantRuns struct {
	variant string
	runs    map[int][]float64
}

// shapeRuns are the runs of every variant of one shape of one section.
type shapeRuns struct {
	shape    shapeDim
	variants []*variantRuns
	sizes    []int
}

// find returns the runs of a variant of the shape, and nil for one the file never named.
func (sh *shapeRuns) find(variant string) *variantRuns {
	for _, v := range sh.variants {
		if v.variant == variant {
			return v
		}
	}
	return nil
}

// shapeRunsOf gathers the benchmark lines of one section into shapes, variants and shard sizes, the
// shapes in the order the file named them first.
func shapeRunsOf(runs []benchRun) ([]*shapeRuns, error) {
	var order []*shapeRuns
	byShape := map[shapeDim]*shapeRuns{}
	for _, r := range runs {
		name, ok := parseSearchBench(r.name)
		if !ok {
			continue
		}
		sh := byShape[name.shape]
		if sh == nil {
			sh = &shapeRuns{shape: name.shape}
			byShape[name.shape] = sh
			order = append(order, sh)
		}
		v := sh.find(name.variant)
		if v == nil {
			v = &variantRuns{variant: name.variant, runs: map[int][]float64{}}
			sh.variants = append(sh.variants, v)
		}
		v.runs[name.size] = append(v.runs[name.size], r.mbps)
	}
	if len(order) == 0 {
		return nil, fmt.Errorf("the file holds no benchmark line of %s", searchBenchmark)
	}
	for _, sh := range order {
		// The sizes are those any variant of the shape was timed at, so that a file that timed one
		// variant at a size the others were not still has that size in its table.
		seen := map[int]bool{}
		for _, v := range sh.variants {
			for size := range v.runs {
				seen[size] = true
			}
		}
		for size := range seen {
			sh.sizes = append(sh.sizes, size)
		}
		sort.Ints(sh.sizes)
	}
	return order, nil
}

// tunedEntry is one entry of the table search pick writes: the variant that won a shape on a CPU,
// the settings the lower command needs to write it again, and the median MB/s of its runs at each
// shard size beside those of the base. An entry whose Variant is the base records that the package
// keeps what it has.
type tunedEntry struct {
	Variant  string             `json:"variant"`
	Target   string             `json:"target,omitempty"`
	MCPU     string             `json:"mcpu,omitempty"`
	Inputs   int                `json:"inputs"`
	Outputs  int                `json:"outputs"`
	Vectors  int                `json:"vectors,omitempty"`
	Hoist    bool               `json:"hoist,omitempty"`
	MBps     map[string]float64 `json:"mbps"`
	BaseMBps map[string]float64 `json:"base_mbps"`
}

// tunedFile is the table of the search: per architecture, per CPU name and per shape, the variant
// that won there.
type tunedFile map[string]map[string]map[string]*tunedEntry

// tunedPath returns the file of the table, in _gen/gf256 beside the MLIR sources.
func tunedPath() (string, error) {
	root, err := packageRoot()
	if err != nil {
		return "", err
	}
	return filepath.Join(root, "_gen", "gf256", tunedName), nil
}

// readTuned returns the table of a file, or an empty one where it is not there yet.
func readTuned(path string) (tunedFile, error) {
	text, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return tunedFile{}, nil
	}
	if err != nil {
		return nil, err
	}
	if len(bytes.TrimSpace(text)) == 0 {
		return tunedFile{}, nil
	}
	var f tunedFile
	if err := json.Unmarshal(text, &f); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if f == nil {
		f = tunedFile{}
	}
	return f, nil
}

// writeTuned writes the table, the keys of every level in the order of the alphabet.
func writeTuned(path string, f tunedFile) error {
	text, err := json.MarshalIndent(f, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, append(text, '\n'), 0o644)
}

// searchPickCmd is the pick part of the search: read the benchmark output of a machine, print what
// its runs say, and record the winner per shape in the table.
type searchPickCmd struct {
	cpus []string
}

func (c *searchPickCmd) name() string { return "pick" }

func (c *searchPickCmd) summary() string {
	return "read a benchmark output and write the winner per shape into " + tunedName
}

func (c *searchPickCmd) detail() string {
	return "The file is the output of a run of " + searchBenchmark + ", of the shape\n" +
		"\"go test -bench " + searchBenchmark + " .\" or of the run script of a machine. Every\n" +
		"variant of a shape that ran is printed beside the base of it, with the median, the smallest\n" +
		"and the largest of its runs at each shard size. A variant wins a shape only if its median at\n" +
		"the largest size beats that of every other variant, the base among them, and the smallest of\n" +
		"its runs beats the median of the base there; otherwise the entry records the base.\n" +
		"-cpu names the CPU the runs belong to, by its scheduling model, and takes the core number of\n" +
		"the file with it for a machine timed on more than one core."
}

func (c *searchPickCmd) flags() []flagSpec {
	return []flagSpec{
		{
			name: "cpu", arg: "core=name", value: &c.cpus,
			usage: "the CPU the runs of core n belong to, by its scheduling model name, as 8=cortex-x925; repeat it for every core section of the file, and leave the core out for a file that holds none (required)",
		},
	}
}

func (c *searchPickCmd) defaults() {}

func (c *searchPickCmd) run(x *xtask, args []string) error {
	if len(args) != 1 {
		return fmt.Errorf("pick takes one benchmark output, as xtask search pick -cpu <cpu> <file>")
	}
	if len(c.cpus) == 0 {
		return fmt.Errorf("pick needs the CPU the runs belong to, name it with -cpu, or one -cpu per core section of the file")
	}
	text, err := os.ReadFile(args[0])
	if err != nil {
		return err
	}
	sections := parseBenchSections(string(text))
	if len(sections) == 0 {
		return fmt.Errorf("%s holds no benchmark line of %s", args[0], searchBenchmark)
	}
	cpus, arch, err := pickCPUs(c.cpus, sections)
	if err != nil {
		return err
	}
	path, err := tunedPath()
	if err != nil {
		return err
	}
	tuned, err := readTuned(path)
	if err != nil {
		return err
	}
	if tuned[arch] == nil {
		tuned[arch] = map[string]map[string]*tunedEntry{}
	}
	var written []string
	seen := map[string]bool{}
	for _, s := range sections {
		cpu := cpus[s.core]
		x.printf("")
		if s.core == "" {
			x.printf("%s", x.paint(greenBold, cpu))
		} else {
			x.printf("%s", x.paint(greenBold, fmt.Sprintf("core %s: %s", s.core, cpu)))
		}
		shapes, err := shapeRunsOf(s.runs)
		if err != nil {
			return fmt.Errorf("%s: %s: %w", args[0], cpu, err)
		}
		// A CPU is replaced whole by the run that names it again, so that a variant that no longer
		// ran leaves the table with it.
		if !seen[cpu] {
			tuned[arch][cpu] = map[string]*tunedEntry{}
			seen[cpu] = true
		}
		for _, sh := range shapes {
			printShape(x, sh)
			entry, why, err := pickShape(sh)
			if err != nil {
				return fmt.Errorf("%s: %s: %w", args[0], cpu, err)
			}
			x.step("%s of %s: %s", why, sh.shape, cpu)
			tuned[arch][cpu][sh.shape.String()] = entry
			written = append(written, fmt.Sprintf("%s/%s/%s", arch, cpu, sh.shape))
		}
	}
	if err := writeTuned(path, tuned); err != nil {
		return err
	}
	x.step("wrote %s: %s", path, strings.Join(written, ", "))
	return nil
}

// pickCPUs returns the CPU name of every core section of a file, with the architecture all of them
// belong to. A file timed on one machine names no core and takes one -cpu; a file the run script of
// a machine with two kinds of cores wrote names a core per section and takes one -cpu per section.
func pickCPUs(flags []string, sections []pickSection) (map[string]string, string, error) {
	cpus := map[string]string{}
	arch := ""
	for _, f := range flags {
		core, cpu, ok := strings.Cut(f, "=")
		if !ok {
			core, cpu = "", f
		} else if core == "" {
			return nil, "", fmt.Errorf("-cpu %s: a core number stands before the =, as 8=cortex-x925", strconv.Quote(f))
		}
		if _, _, ok := strings.Cut(cpu, "="); ok {
			return nil, "", fmt.Errorf("-cpu %s: a CPU name holds no = sign", strconv.Quote(f))
		}
		if _, seen := cpus[core]; seen {
			return nil, "", fmt.Errorf("-cpu names %s twice", coreName(core))
		}
		m, a, ok := searchModelByName(cpu)
		if !ok {
			return nil, "", fmt.Errorf("-cpu %s: the search knows %s, the scheduling models of %s",
				strconv.Quote(cpu), strings.Join(modelNames(), " and "), strings.Join(searchArchs, " and "))
		}
		if m.mcpu != cpu {
			return nil, "", fmt.Errorf("-cpu %s: name the CPU by its scheduling model, %s",
				strconv.Quote(cpu), m.mcpu)
		}
		if arch != "" && a != arch {
			return nil, "", fmt.Errorf("the -cpu flags name CPUs of %s and of %s: one benchmark output times one architecture",
				arch, a)
		}
		arch = a
		cpus[core] = m.mcpu
	}
	needed := []string{""}
	if hasCore(sections) {
		needed = needed[:0]
		for _, s := range sections {
			needed = append(needed, s.core)
		}
	}
	for _, core := range needed {
		if _, ok := cpus[core]; !ok {
			return nil, "", fmt.Errorf("the file times %s and no -cpu names its CPU", coreName(core))
		}
	}
	for core := range cpus {
		if core == "" && !hasCore(sections) {
			continue
		}
		found := false
		for _, s := range sections {
			found = found || s.core == core
		}
		if !found {
			return nil, "", fmt.Errorf("-cpu %s names %s and the file times no such core",
				strconv.Quote(cpus[core]), coreName(core))
		}
	}
	if !hasCore(sections) && len(cpus) > 1 {
		return nil, "", fmt.Errorf("the file names no core, so pick takes one -cpu, not %d", len(cpus))
	}
	return cpus, arch, nil
}

// coreName returns how a core of a benchmark file is named in a message.
func coreName(core string) string {
	if core == "" {
		return "its only run"
	}
	return "core " + core
}

// modelNames returns the scheduling model names of every architecture, for the message of a -cpu
// that names no CPU of the search.
func modelNames() []string {
	var names []string
	for _, goarch := range searchArchs {
		for _, m := range searchModels[goarch] {
			names = append(names, m.mcpu)
		}
	}
	return names
}

// pickHead are the columns of the table of the pick part: the MB/s of every variant beside those of
// the base, the smallest and the largest run of each of them. No ratio column: the medians are what
// to read.
var pickHead = []string{"shape/size", "variant", "base MB/s", "base min", "base max", "MB/s", "min", "max"}

// printShape writes the runs of one shape: every variant of it at every shard size the file timed,
// the median of the base beside each line.
func printShape(x *xtask, sh *shapeRuns) {
	base := sh.find(searchBase)
	var rows [][]string
	for _, size := range sh.sizes {
		b := benchStat{}
		if base != nil {
			b = benchStats(base.runs[size])
		}
		for _, v := range sh.variants {
			s := benchStats(v.runs[size])
			rows = append(rows, slices.Concat([]string{fmt.Sprintf("%s/%d", sh.shape, size), v.variant}, statCells(b), statCells(s)))
		}
	}
	x.printf("")
	printRows(x, pickHead, rows)
}

// pickShape decides the winner of a shape from the runs of one section and returns its entry with
// the line that says what was decided. The winner is the variant whose median at the largest shard
// size of the file stands above that of every other variant of the shape, the base among them, and
// whose smallest run there stands above the median of the base: a variant that once ran as slowly as
// the base has not proven anything. A tie between two of them decides neither, and the entry then
// records the base.
func pickShape(sh *shapeRuns) (*tunedEntry, string, error) {
	if len(sh.sizes) == 0 {
		return nil, "", fmt.Errorf("shape %s: no run of it was timed", sh.shape)
	}
	base := sh.find(searchBase)
	if base == nil {
		return nil, "", fmt.Errorf("shape %s: the file holds no runs of %s, which every variant is timed against",
			sh.shape, searchBase)
	}
	top := sh.sizes[len(sh.sizes)-1]
	baseTop := benchStats(base.runs[top])
	if baseTop.runs == 0 {
		return nil, "", fmt.Errorf("shape %s: the file holds no run of %s at %d bytes", sh.shape, searchBase, top)
	}
	var win *variantRuns
	var winStat benchStat
	for _, v := range sh.variants {
		s := benchStats(v.runs[top])
		if s.runs == 0 {
			continue
		}
		if win == nil || s.median > winStat.median {
			win, winStat = v, s
		}
	}
	for _, v := range sh.variants {
		if v == win {
			continue
		}
		if s := benchStats(v.runs[top]); s.runs > 0 && s.median >= winStat.median {
			win, winStat = nil, benchStat{}
		}
	}
	if win != nil && winStat.min <= baseTop.median {
		win, winStat = nil, benchStat{}
	}

	winner := searchBase
	if win != nil {
		winner = win.variant
	}
	entry := &tunedEntry{
		Variant:  winner,
		Inputs:   sh.shape.inputs,
		Outputs:  sh.shape.outputs,
		MBps:     medians(sh.find(winner), sh.sizes),
		BaseMBps: medians(base, sh.sizes),
	}
	if win != nil {
		t, kn, m, err := parseVariant(win.variant)
		if err != nil {
			return nil, "", fmt.Errorf("shape %s: %w", sh.shape, err)
		}
		entry.Target, entry.MCPU, entry.Vectors, entry.Hoist = t.name, m.mcpu, kn.vectors, kn.hoist
	}
	why := fmt.Sprintf("%s wins with %.2f MB/s at %d bytes, %s %.2f", winner, winStat.median, top, searchBase, baseTop.median)
	if win == nil {
		why = fmt.Sprintf("%s stays: no variant beat %.2f MB/s at %d bytes", searchBase, baseTop.median, top)
	}
	return entry, why, nil
}

// medians returns the median MB/s of the runs of a variant at each shard size of the shape, the size
// as the key of the table.
func medians(v *variantRuns, sizes []int) map[string]float64 {
	out := map[string]float64{}
	if v == nil {
		return out
	}
	for _, size := range sizes {
		if s := benchStats(v.runs[size]); s.runs > 0 {
			out[strconv.Itoa(size)] = s.median
		}
	}
	return out
}

// parseVariant returns the settings of the variant of one of the names the gen part writes: the name
// of the target file, the settings of the two knobs and the scheduling model, as in neon_u2l_x925.
func parseVariant(name string) (*target, searchKnob, searchModel, error) {
	parts := strings.Split(name, "_")
	if len(parts) != 3 {
		return nil, searchKnob{}, searchModel{}, fmt.Errorf(
			"variant %s: a variant is named <target>_u<n><h|l>_<model>, as neon_u2l_x925", strconv.Quote(name))
	}
	t, ok := targetByName(parts[0])
	if !ok {
		return nil, searchKnob{}, searchModel{}, fmt.Errorf("variant %s: no target file of the search is named %s",
			strconv.Quote(name), parts[0])
	}
	impl, ok := strings.CutPrefix(parts[1], "u")
	if !ok || len(impl) < 2 {
		return nil, searchKnob{}, searchModel{}, fmt.Errorf("variant %s: the two knobs are u and n and then h or l, as u2l",
			strconv.Quote(name))
	}
	vectors, err := strconv.Atoi(impl[:len(impl)-1])
	if err != nil || vectors < 1 {
		return nil, searchKnob{}, searchModel{}, fmt.Errorf("variant %s: %s names no number of data vectors",
			strconv.Quote(name), parts[1])
	}
	var hoist bool
	switch impl[len(impl)-1] {
	case 'h':
		hoist = true
	case 'l':
	default:
		return nil, searchKnob{}, searchModel{}, fmt.Errorf("variant %s: the read of the coefficients is h or l, not %s",
			strconv.Quote(name), impl[len(impl)-1:])
	}
	for _, m := range searchModels[t.goarch] {
		if m.short == parts[2] {
			return t, searchKnob{vectors: vectors, hoist: hoist}, m, nil
		}
	}
	return nil, searchKnob{}, searchModel{}, fmt.Errorf("variant %s: %s is no scheduling model of %s",
		strconv.Quote(name), parts[2], t.goarch)
}

// searchCleanCmd is the clean part of the search: take the generated files of the package away again.
type searchCleanCmd struct {
	out string
}

func (c *searchCleanCmd) name() string { return "clean" }

func (c *searchCleanCmd) summary() string {
	return "remove the generated search files of the package"
}

func (c *searchCleanCmd) detail() string {
	return "gen writes the variants it kept, their test and their benchmark into the files named\n" +
		searchStem + "* of the package, which the .gitignore of the repository keeps out of it.\n" +
		"clean removes them, of both architectures. The table of the winners the pick part wrote is\n" +
		"committed and stays where it is."
}

func (c *searchCleanCmd) flags() []flagSpec {
	return []flagSpec{
		{
			name: "out", arg: "dir", value: &c.out,
			usage: "the directory of the reedsolomon package to work on (default: the package root)",
		},
	}
}

func (c *searchCleanCmd) defaults() {}

func (c *searchCleanCmd) run(x *xtask, args []string) error {
	if len(args) > 0 {
		return fmt.Errorf("clean takes no arguments, not %s", strings.Join(args, " "))
	}
	if err := defaultRoot(&c.out); err != nil {
		return err
	}
	var removed []string
	for _, goarch := range searchArchs {
		for _, name := range searchFileNames(goarch) {
			if err := os.Remove(filepath.Join(c.out, name)); err == nil {
				removed = append(removed, name)
			} else if !os.IsNotExist(err) {
				return err
			}
		}
	}
	if len(removed) == 0 {
		x.step("no generated search file of %s to remove", c.out)
		return nil
	}
	x.step("removed %s", strings.Join(removed, ", "))
	return nil
}
