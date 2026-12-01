// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// searchShape4x4 and searchShape12x4 are the shapes gen searches by default.
var (
	searchShape4x4  = shapeDim{inputs: 4, outputs: 4}
	searchShape12x4 = shapeDim{inputs: 12, outputs: 4}
)

// TestSearchKnobs checks the settings of the two knobs a target allows for a shape, which are those of
// the kernel table of the lower command: the NEON target of a shape whose coefficients cannot be held
// before the block loop has the reads inside it alone.
func TestSearchKnobs(t *testing.T) {
	got := searchKnobs(neon, 4, 4)
	if want := []string{"u1h", "u1l", "u2h", "u2l", "u4h", "u4l"}; !slices.Equal(implsOf(got), want) {
		t.Errorf("neon 4x4: got %v, want %v", implsOf(got), want)
	}
	got = searchKnobs(neon, 12, 4)
	if want := []string{"u1l", "u2l", "u4l"}; !slices.Equal(implsOf(got), want) {
		t.Errorf("neon 12x4: got %v, want %v", implsOf(got), want)
	}
	got = searchKnobs(gfni512, 12, 4)
	if want := []string{"u1h", "u1l", "u2h", "u2l"}; !slices.Equal(implsOf(got), want) {
		t.Errorf("gfni512 12x4: got %v, want %v", implsOf(got), want)
	}
}

// implsOf returns the names of the settings of the two knobs.
func implsOf(knobs []searchKnob) []string {
	var out []string
	for _, k := range knobs {
		out = append(out, k.impl())
	}
	return out
}

// TestEnumerate checks the variants one grid of the search holds: how many of them, in what order, and
// what they are named, both in the table and in the assembly.
func TestEnumerate(t *testing.T) {
	variants := enumerate(searchTargets("arm64"), []shapeDim{searchShape4x4}, searchModels["arm64"][:1])
	// Both NEON targets of the architecture. The second has no SHA3, and its kernels carry their
	// own prefix.
	want := []struct{ name, kernel string }{
		{"neon_u1h_x925", "mulNeon_4x4_mlir_u1h_x925"},
		{"neon_u1l_x925", "mulNeon_4x4_mlir_u1l_x925"},
		{"neon_u2h_x925", "mulNeon_4x4_mlir_u2h_x925"},
		{"neon_u2l_x925", "mulNeon_4x4_mlir_u2l_x925"},
		{"neon_u4h_x925", "mulNeon_4x4_mlir_u4h_x925"},
		{"neon_u4l_x925", "mulNeon_4x4_mlir_u4l_x925"},
		{"neonnosha3_u1h_x925", "mulNeonNoSHA3_4x4_mlir_u1h_x925"},
		{"neonnosha3_u1l_x925", "mulNeonNoSHA3_4x4_mlir_u1l_x925"},
		{"neonnosha3_u2h_x925", "mulNeonNoSHA3_4x4_mlir_u2h_x925"},
		{"neonnosha3_u2l_x925", "mulNeonNoSHA3_4x4_mlir_u2l_x925"},
		{"neonnosha3_u4h_x925", "mulNeonNoSHA3_4x4_mlir_u4h_x925"},
		{"neonnosha3_u4l_x925", "mulNeonNoSHA3_4x4_mlir_u4l_x925"},
	}
	if len(variants) != len(want) {
		t.Fatalf("the grid holds %d variants, want %d", len(variants), len(want))
	}
	for i, w := range want {
		v := variants[i]
		if v.name != w.name {
			t.Errorf("variant %d: named %s, want %s", i, v.name, w.name)
		}
		if v.k.name != w.kernel {
			t.Errorf("variant %s: the kernel of the assembly is %s, want %s", w.name, v.k.name, w.kernel)
		}
		if v.k.mcpu != "cortex-x925" || v.model.mcpu != "cortex-x925" {
			t.Errorf("variant %s: lowered with %s and modeled as %s", w.name, v.k.mcpu, v.model.mcpu)
		}
	}
	if variants[0].k.bytes() != 16 || variants[4].k.bytes() != 64 {
		t.Errorf("the bytes of one iteration: %d and %d, want 16 and 64",
			variants[0].k.bytes(), variants[4].k.bytes())
	}

	// Both shapes and both GFNI models: the shapes first, so that the variants of one of them are
	// together in the table, and within a shape the models before the knobs of one model.
	variants = enumerate([]*target{gfni512}, []shapeDim{searchShape4x4, searchShape12x4}, searchModels["amd64"])
	if len(variants) != 16 {
		t.Fatalf("the grid holds %d variants, want 16", len(variants))
	}
	for i, v := range variants {
		knobs := implsOf(searchKnobs(gfni512, searchShape4x4.inputs, searchShape4x4.outputs))
		shape, model := searchShape4x4, searchModels["amd64"][(i/len(knobs))%len(searchModels["amd64"])]
		if i >= 8 {
			shape = searchShape12x4
		}
		if v.shape != shape {
			t.Errorf("variant %d: shape %s, want %s", i, v.shape, shape)
		}
		if v.model != model {
			t.Errorf("variant %d: model %s, want %s", i, v.model.mcpu, model.mcpu)
		}
		if want := "gfni512_" + knobs[i%len(knobs)] + "_" + model.short; v.name != want {
			t.Errorf("variant %d: named %s, want %s", i, v.name, want)
		}
	}
}

// TestParseShapes reads the -shapes list of the gen part, both the default shapes and the command
// lines it turns down.
func TestParseShapes(t *testing.T) {
	shapes, err := parseShapes(" 4x4,12x4 ")
	if err != nil {
		t.Fatalf("the default shapes: %v", err)
	}
	if len(shapes) != 2 || shapes[0] != searchShape4x4 || shapes[1] != searchShape12x4 {
		t.Fatalf("the shapes read: %v", shapes)
	}
	for _, list := range []string{"", "  ", "4", "4x4x4", "ax4", "0x4", "4x0", "21x4", "4x11"} {
		if _, err := parseShapes(list); err == nil {
			t.Errorf("-shapes %s: accepted, want turned down", strconv.Quote(list))
		}
	}
	if shapes, err := parseShapes("20x10"); err != nil || len(shapes) != 1 {
		t.Errorf("-shapes 20x10: %v, %v", shapes, err)
	}
}

// TestKeepVariants checks the filter of the model on fixed numbers: everything within a tenth of the
// best modeled cycles of the shape is kept, at most keep of them, and everything else says why it is
// not.
func TestKeepVariants(t *testing.T) {
	// newVariants names the variants of one shape v0, v1, ... and gives each the cycles of a run of
	// the model.
	newVariants := func(cycles ...float64) []*variant {
		var vs []*variant
		for i, c := range cycles {
			vs = append(vs, &variant{name: fmt.Sprintf("v%d", i), cycles: c})
		}
		return vs
	}

	// The best of the shape is 10.00, so that the margin of a tenth reaches 11.00: two of them stand
	// within it and two of them do not.
	vs := newVariants(12.0, 10.0, 10.5, 11.5)
	keepVariants(vs, searchMargin, 8)
	if kept := keptNames(vs); !slices.Equal(kept, []string{"v1", "v2"}) {
		t.Errorf("kept: %v, want v1 and v2", kept)
	}
	if !strings.HasPrefix(vs[0].drop, "20 percent over") {
		t.Errorf("v0 at 12.00 cycles: %s", vs[0].drop)
	}
	if !strings.HasPrefix(vs[3].drop, "15 percent over") {
		t.Errorf("v3 at 11.50 cycles: %s", vs[3].drop)
	}

	// Within the margin, but more of them than the keep of the command line: the fastest of them are
	// written and the rest say how many of the shape ran faster.
	vs = newVariants(10.9, 10.5, 10.0, 10.7)
	keepVariants(vs, searchMargin, 3)
	if kept := keptNames(vs); !slices.Equal(kept, []string{"v1", "v2", "v3"}) {
		t.Errorf("kept: %v, want the three fastest of them", kept)
	}
	if !strings.Contains(vs[0].drop, "within the margin") || !strings.Contains(vs[0].drop, "3 variants") {
		t.Errorf("v0: %s", vs[0].drop)
	}

	// A tie between two of them at the same number of cycles is decided on the name, so that the same
	// run of gen writes the same variants twice.
	vs = newVariants(10.0, 10.0)
	vs[0].name, vs[1].name = "zzz", "aaa"
	keepVariants(vs, searchMargin, 1)
	if kept := keptNames(vs); !slices.Equal(kept, []string{"aaa"}) {
		t.Errorf("a tie kept %v, want the one of that pair that sorts first", kept)
	}

	// A variant that never reached the model is neither the best of the shape nor one of the kept.
	vs = newVariants(1.0, 10.0)
	vs[0].drop, vs[0].cycles = "llvm-mca: no instructions", 0
	keepVariants(vs, searchMargin, 8)
	if kept := keptNames(vs); !slices.Equal(kept, []string{"v1"}) {
		t.Errorf("kept where one of them failed the model: %v", kept)
	}
	if vs[0].drop != "llvm-mca: no instructions" {
		t.Errorf("the reason of the one that failed was rewritten: %s", vs[0].drop)
	}

	// A variant of no modeled cycles is no best of the shape, even where the model wrote no reason
	// for it.
	vs = newVariants(0, 10.0)
	keepVariants(vs, searchMargin, 8)
	if kept := keptNames(vs); !slices.Equal(kept, []string{"v1"}) {
		t.Errorf("kept where one of them has no cycles: %v", kept)
	}
	if vs[0].drop == "" {
		t.Error("the variant of no cycles was left without a reason")
	}

	// Where none of them reached the model none is kept, and every one of them keeps its own reason.
	vs = newVariants(0, 0)
	vs[0].drop = "no block loop"
	keepVariants(vs, searchMargin, 8)
	if kept := keptNames(vs); kept != nil {
		t.Errorf("kept where none reached the model: %v", kept)
	}
	if vs[0].drop != "no block loop" || vs[1].drop == "" {
		t.Errorf("the reasons of the two: %q and %q", vs[0].drop, vs[1].drop)
	}
}

// keptNames returns the names of the kept variants, in the order they were given.
func keptNames(vs []*variant) []string {
	var out []string
	for _, v := range vs {
		if v.kept {
			out = append(out, v.name)
		}
	}
	return out
}

// mcaOut is the summary of a run of llvm-mca over one block loop of a kernel, of the numbers of the run
// of the GFNI kernel of 4 inputs on 4 outputs at 20 iterations.
const mcaOut = `
           Iterations:             20
           Total Cycles:           348.00
           Total Uops:             1717
           IPC:                    4.934
`

// TestMCASummary reads the cycles of one pass through the loop out of the summary, counts them over
// the iterations of the command line where the summary names none, and turns down one of no cycles.
func TestMCASummary(t *testing.T) {
	cycles, err := mcaSummary(mcaOut, 20)
	if err != nil {
		t.Fatalf("the summary above: %v", err)
	}
	if cycles != 17.4 {
		t.Errorf("the cycles of one iteration: %v, want 17.4", cycles)
	}
	cycles, err = mcaSummary(strings.ReplaceAll(mcaOut, "Iterations:             20", "Iterations:  x"), 4)
	if err != nil {
		t.Fatalf("the summary of no iterations: %v", err)
	}
	if cycles != 87 {
		t.Errorf("348 cycles over the 4 iterations asked for: %v, want 87", cycles)
	}
	if _, err := mcaSummary("Iterations: 20\nIPC: 0\n", 20); err == nil {
		t.Error("a summary of no cycles was accepted")
	}
}

// listingSample is the listing llc writes of a kernel: the prologue that reads the coefficients out of
// the matrix, the block loop one pass through the shard runs, a forward branch of the prologue into
// that loop, and the end of the function.
const listingSample = `	.text
	.globl	mulGFNI_4x4_64_mlir_u1h_spr
	.p2align	4, 0x90
mulGFNI_4x4_64_mlir_u1h_spr:
	push	rbx
	vpbroadcastq	(%rdi), %zmm0
	vpbroadcastq	0x8(%rdi), %zmm1
	shr	$6, %r8
	je	.LBB0_2
	.p2align	4, 0x90
.LBB0_1:
	vgf2p8affineqb	%zmm0, (%rsi), %zmm2
	vpxor	%zmm2, %zmm3, %zmm3
	vpcmov	%zmm4, %zmm5, %zmm6, %zmm7
.LBB0_2:
	add	$1, %rbx
	cmp	$2, %rbx
	jne	.LBB0_1
	vmovdqu64	%zmm3, (%rdx)
	pop	rbx
	ret
.Lfunc_end0:
	.size	mulGFNI_4x4_64_mlir_u1h_spr, .Lfunc_end0-mulGFNI_4x4_64_mlir_u1h_spr
`

// TestBlockLoop takes the block loop of a listing out between the label a backward branch returns to
// and that branch, of the widest loop of the function, with its instructions counted and its labels,
// its alignment and its comments left out.
func TestBlockLoop(t *testing.T) {
	loop, insns, err := blockLoop(listingSample, "mulGFNI_4x4_64_mlir_u1h_spr")
	if err != nil {
		t.Fatalf("the listing above: %v", err)
	}
	if insns != 6 {
		t.Errorf("the block loop holds %d instructions, want 6:\n%s", insns, loop)
	}
	lines := strings.Split(loop, "\n")
	if want := "\tvgf2p8affineqb\t%zmm0, (%rsi), %zmm2"; lines[0] != want {
		t.Errorf("the loop starts at %s, want %s", strconv.Quote(lines[0]), strconv.Quote(want))
	}
	if want := "\tjne\t.LBB0_1"; lines[len(lines)-1] != want {
		t.Errorf("the loop ends at %s, want %s", strconv.Quote(lines[len(lines)-1]), strconv.Quote(want))
	}
	for _, out := range []string{"vpbroadcastq", ".p2align", "pop", "prologue"} {
		if strings.Contains(loop, out) {
			t.Errorf("the loop holds %s, which is no part of it:\n%s", strconv.Quote(out), loop)
		}
	}
	if _, _, err := blockLoop(listingSample, "mulNeon_4x4_mlir_u1h"); err == nil {
		t.Error("a function the listing does not hold was accepted")
	}
	if _, _, err := blockLoop("foo:\n\tret\n.Lfunc_end0:\n", "foo"); err == nil {
		t.Error("a function of no loop was accepted")
	}
}

// TestBranchTarget reads the label of a branch line, of both syntaxes and of the arm64 ones, and
// nothing at all out of any other instruction.
func TestBranchTarget(t *testing.T) {
	for _, line := range []string{
		"	jne	.LBB0_1",
		"	jmp	.LBB0_2 // of the prologue",
		"	b	.LBB0_3",
		"	cbnz	x10, .LBB0_4",
		"	tbnz	x3, #3, .LBB0_5",
	} {
		if got := branchTarget(line); !strings.HasPrefix(got, ".L") {
			t.Errorf("%s: read %s, want the label", strconv.Quote(line), strconv.Quote(got))
		}
	}
	for _, line := range []string{
		"	add	$1, %rbx",
		"	cbnz	x10, foo",
		"	call	qsort",
		"	.section .note.GNU-stack",
	} {
		if got := branchTarget(line); got != "" {
			t.Errorf("%s: read %s, want nothing", strconv.Quote(line), strconv.Quote(got))
		}
	}
}

// benchSearchCores is the output of a run of the benchmark of the search on two kinds of cores: the
// lines the script writes before it names a core, a core line in front of each of its sections, and
// every variant of a shape at both shard sizes, three runs of each of them on the wide core and one on
// the small one.
const benchSearchCores = `goos: linux
goarch: arm64
pkg: github.com/klauspost/reedsolomon
cpu: ARMv8.8 Neoverse-V2 (?)
== core 8
BenchmarkGF256Search/4x4/base/4096-8           	 1456230	      812.4 ns/op	20672.10 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/4096-8           	 1456240	      815.1 ns/op	20603.40 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/4096-8           	 1456250	      818.0 ns/op	20531.20 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/4096-8  	 1490000	      788.0 ns/op	21303.10 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/4096-8  	 1490010	      790.0 ns/op	21249.50 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/4096-8  	 1490020	      792.0 ns/op	21196.00 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/87360-8          	  222220	    14870.0 ns/op	18694.30 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/87360-8          	  222230	    14900.0 ns/op	18656.50 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/87360-8          	  222240	    14950.0 ns/op	18593.80 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-8 	  232300	    14210.0 ns/op	19560.10 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-8 	  232310	    14220.0 ns/op	19546.40 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-8 	  232320	    14230.0 ns/op	19532.70 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/12x4/base/87360-8         	  120000	    28500.0 ns/op	19469.60 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/12x4/base/87360-8         	  120010	    28520.0 ns/op	19455.90 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/12x4/neon_u1l_x925/87360-8	  121000	    28400.0 ns/op	19538.20 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/12x4/neon_u1l_x925/87360-8	  121010	    28450.0 ns/op	19504.10 MB/s	       0 B/op	       0 allocs/op
== core 2
BenchmarkGF256Search/4x4/base/4096-2           	 1200000	      987.0 ns/op	17014.20 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/4096-2  	 1210000	      980.0 ns/op	17136.00 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/87360-2          	  180000	    16000.0 ns/op	17367.40 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-2 	  181000	    15950.0 ns/op	17421.70 MB/s	       0 B/op	       0 allocs/op
PASS
ok  	github.com/klauspost/reedsolomon	55.123s
`

// TestParseBenchSections cuts the output of the run script of a machine into its sections: the lines
// the script writes before it names a core are none of the file, and every core line opens one of them.
func TestParseBenchSections(t *testing.T) {
	sections := parseBenchSections(benchSearchCores)
	if len(sections) != 2 {
		t.Fatalf("the file holds %d sections, want 2", len(sections))
	}
	if sections[0].core != "8" || sections[1].core != "2" {
		t.Errorf("the cores: %s and %s, want 8 and 2", sections[0].core, sections[1].core)
	}
	if len(sections[0].runs) != 16 {
		t.Errorf("core 8 holds %d runs, want 16", len(sections[0].runs))
	}
	if len(sections[1].runs) != 4 {
		t.Errorf("core 2 holds %d runs, want 4", len(sections[1].runs))
	}
	// Where both core lines are cut away, all of the runs are one section of the nameless core: the
	// output of a plain go test -bench of the package names no core at all.
	none := strings.NewReplacer("== core 8\n", "", "== core 2\n", "").Replace(benchSearchCores)
	if one := parseBenchSections(none); len(one) != 1 || one[0].core != "" || len(one[0].runs) != 20 {
		t.Errorf("the file of no core line: %v sections of %v runs", len(one), coresOf(one))
	}
	if s := parseBenchSections("BenchmarkGF256Kernel/4x4/mlir/4096-8\t1000\t1.0 ns/op\t100.00 MB/s\n"); s != nil {
		t.Errorf("a file of no benchmark of the search: %v", coresOf(s))
	}
}

// coresOf returns the cores of the sections, for the message that names them.
func coresOf(sections []pickSection) []string {
	var out []string
	for _, s := range sections {
		out = append(out, strconv.Quote(s.core))
	}
	return out
}

// TestParseSearchBench reads the name a benchmark line of the search printed.
func TestParseSearchBench(t *testing.T) {
	name, ok := parseSearchBench("BenchmarkGF256Search/12x4/neon_u2l_x925/87360")
	if !ok {
		t.Fatal("the name of a benchmark of the search was not read")
	}
	if want := (searchBench{shape: searchShape12x4, variant: "neon_u2l_x925", size: 87360}); name != want {
		t.Errorf("read %+v, want %+v", name, want)
	}
	if name.String() != "BenchmarkGF256Search/12x4/neon_u2l_x925/87360" {
		t.Errorf("the name rebuilt: %s", name.String())
	}
	for _, bad := range []string{
		"BenchmarkGF256Kernel/4x4/mlir/4096",
		"BenchmarkGF256Search/4x4/4096",
		"BenchmarkGF256Search/4x4//4096",
		"BenchmarkGF256Search/4x4/base/0",
		"BenchmarkGF256Search/4x4/base/x",
		"BenchmarkGF256Search/4x4x4/base/4096",
	} {
		if _, ok := parseSearchBench(bad); ok {
			t.Errorf("%s: read as a benchmark of the search", strconv.Quote(bad))
		}
	}
}

// TestShapeRunsOf gathers the benchmark lines of one section into its shapes, its variants and the
// sizes of the shards it timed.
func TestShapeRunsOf(t *testing.T) {
	sections := parseBenchSections(benchSearchCores)
	shapes, err := shapeRunsOf(sections[0].runs)
	if err != nil {
		t.Fatalf("core 8: %v", err)
	}
	if len(shapes) != 2 || shapes[0].shape != searchShape4x4 || shapes[1].shape != searchShape12x4 {
		t.Fatalf("core 8 holds %v, want 4x4 and 12x4 in the order of the file", shapes)
	}
	if len(shapes[0].variants) != 2 || shapes[0].variants[0].variant != searchBase {
		t.Errorf("the variants of 4x4: %v, want the base and one of the search", variantNames(shapes[0]))
	}
	if !reflect.DeepEqual(shapes[0].sizes, []int{4096, 87360}) {
		t.Errorf("the shard sizes of 4x4: %v, want 4096 and 87360", shapes[0].sizes)
	}
	// The 12x4 of the file was timed at the large shard alone.
	if !reflect.DeepEqual(shapes[1].sizes, []int{87360}) {
		t.Errorf("the shard sizes of 12x4: %v, want 87360", shapes[1].sizes)
	}
	base := shapes[0].find(searchBase)
	if base == nil {
		t.Fatal("core 8 holds no base of 4x4")
	}
	if s := benchStats(base.runs[87360]); s.runs != 3 || s.median != 18656.50 || s.min != 18593.80 || s.max != 18694.30 {
		t.Errorf("the runs of the base at 87360: %+v", s)
	}
	if shapes[0].find("neon_u4l_nv2") != nil {
		t.Error("a variant the file never named was found")
	}
	if _, err := shapeRunsOf(nil); err == nil {
		t.Error("a file of no benchmark of the search was read")
	}
}

// variantNames returns the variants of a shape, for the message that names them.
func variantNames(sh *shapeRuns) []string {
	var out []string
	for _, v := range sh.variants {
		out = append(out, v.variant)
	}
	return out
}

// TestPickShapeWinner takes the variant that runs fastest at the largest shard size, with the medians
// of both of them written into the entry.
func TestPickShapeWinner(t *testing.T) {
	sh := &shapeRuns{
		shape: searchShape12x4,
		sizes: []int{4096, 87360},
		variants: []*variantRuns{
			{variant: searchBase, runs: map[int][]float64{
				4096: {20672.10, 20603.40, 20531.20}, 87360: {18694.30, 18656.50, 18593.80},
			}},
			{variant: "neon_u2h_x925", runs: map[int][]float64{
				4096: {21303.10, 21249.50, 21196.00}, 87360: {19560.10, 19546.40, 19532.70},
			}},
		},
	}
	entry, why, err := pickShape(sh)
	if err != nil {
		t.Fatalf("the runs above: %v", err)
	}
	if entry.Variant != "neon_u2h_x925" {
		t.Errorf("the winner: %s, want the variant of the search: %s", entry.Variant, why)
	}
	if entry.Target != "neon" || entry.MCPU != "cortex-x925" || entry.Vectors != 2 || !entry.Hoist {
		t.Errorf("the settings written for the winner: %+v", entry)
	}
	if entry.Inputs != 12 || entry.Outputs != 4 {
		t.Errorf("the shape of the entry: %dx%d, want 12x4", entry.Inputs, entry.Outputs)
	}
	if want := map[string]float64{"4096": 21249.50, "87360": 19546.40}; !reflect.DeepEqual(entry.MBps, want) {
		t.Errorf("the median MB/s of the winner: %v, want %v", entry.MBps, want)
	}
	if want := map[string]float64{"4096": 20603.40, "87360": 18656.50}; !reflect.DeepEqual(entry.BaseMBps, want) {
		t.Errorf("the median MB/s of the base: %v, want %v", entry.BaseMBps, want)
	}
	if !strings.Contains(why, "wins") {
		t.Errorf("the line of the decision: %s", why)
	}
}

// TestPickShapeBase records the base where no variant of the search proved itself: where one of them
// ran as slowly as the base once, and where two of them tie at the top.
func TestPickShapeBase(t *testing.T) {
	// The variant of the search has the highest median at 87360, but one of its runs stands below the
	// median of the base there: it has not proven that it is the faster.
	sh := &shapeRuns{
		shape: searchShape4x4,
		sizes: []int{4096, 87360},
		variants: []*variantRuns{
			{variant: searchBase, runs: map[int][]float64{
				4096: {20672.10, 20603.40, 20531.20}, 87360: {18694.30, 18656.50, 18593.80},
			}},
			{variant: "neon_u2h_x925", runs: map[int][]float64{
				4096: {21303.10, 21249.50, 21196.00}, 87360: {19600.00, 19000.00, 18600.00},
			}},
		},
	}
	entry, why, err := pickShape(sh)
	if err != nil {
		t.Fatalf("the runs above: %v", err)
	}
	if entry.Variant != searchBase {
		t.Errorf("the winner: %s, want the base of the package: %s", entry.Variant, why)
	}
	if entry.Target != "" || entry.MCPU != "" || entry.Vectors != 0 {
		t.Errorf("an entry of the base names no settings of a kernel: %+v", entry)
	}
	if !strings.Contains(why, "stays") {
		t.Errorf("the line of the decision: %s", why)
	}

	// The same variant of the search, of runs that all stand above the base, wins on its own.
	sh.variants[1].runs[87360] = []float64{19560.10, 19546.40, 19532.70}
	if entry, _, err := pickShape(sh); err != nil || entry.Variant != "neon_u2h_x925" {
		t.Errorf("of the runs above the base: %+v, %v", entry, err)
	}

	// Two of them at the same median: neither of them has beaten the other, and the base keeps the
	// shape.
	sh.variants = append(sh.variants, &variantRuns{variant: "neon_u2l_a725", runs: map[int][]float64{
		4096: {21000.00}, 87360: {19546.40, 19546.40, 19546.40},
	}})
	if entry, _, err := pickShape(sh); err != nil || entry.Variant != searchBase {
		t.Errorf("a tie between two of them: %+v, %v, want the base", entry, err)
	}

	// A file that holds no base times nothing against anything, and a shape of no size decides
	// nothing.
	noBase := &shapeRuns{
		shape: searchShape4x4, sizes: []int{4096},
		variants: []*variantRuns{{variant: "neon_u2h_x925", runs: map[int][]float64{4096: {1.0}}}},
	}
	if _, _, err := pickShape(noBase); err == nil {
		t.Error("a shape of no base was decided")
	}
	if _, _, err := pickShape(&shapeRuns{shape: searchShape4x4}); err == nil {
		t.Error("a shape of no timed size was decided")
	}
}

// TestPickCPUs reads the -cpu flags beside the core sections of the file they belong to, and turns down
// the command lines that do not fit the file.
func TestPickCPUs(t *testing.T) {
	sections := parseBenchSections(benchSearchCores)
	cpus, arch, err := pickCPUs([]string{"8=cortex-x925", "2=cortex-a725"}, sections)
	if err != nil {
		t.Fatalf("both cores named: %v", err)
	}
	if arch != "arm64" {
		t.Errorf("the architecture: %s, want arm64", arch)
	}
	if cpus["8"] != "cortex-x925" || cpus["2"] != "cortex-a725" {
		t.Errorf("the CPUs of the cores: %v", cpus)
	}
	for _, bad := range [][]string{
		{"8=cortex-x925"}, // the other core of the file names no CPU
		{"8=cortex-x925", "2=cortex-a725", "3=neoverse-v2"}, // a core the file does not hold
		{"8=cortex-x925", "8=cortex-a725"},                  // one core named twice
		{"cortex-x925"},                                     // a file of cores named by no -cpu of its own
		{"8=x925"},                                          // the short name of a scheduling model
		{"8=not-a-cpu"},                                     // no CPU of the search
		{"8=cortex-x925", "2=sapphirerapids"},               // two architectures in one file
		{"cortex-x925", "cortex-a725"},                      // two CPUs for a file of no core
		{"=cortex-x925", "2=cortex-a725"},                   // no core before the =
	} {
		if _, _, err := pickCPUs(bad, sections); err == nil {
			t.Errorf("-cpu %v: accepted", bad)
		}
	}
	// A file of no core line takes the one CPU of the command line, named by its scheduling model.
	one := []pickSection{{runs: []benchRun{{name: searchBenchmark + "/4x4/base/4096", mbps: 1}}}}
	cpus, arch, err = pickCPUs([]string{"sapphirerapids"}, one)
	if err != nil {
		t.Fatalf("one CPU of a file of no core: %v", err)
	}
	if arch != "amd64" || cpus[""] != "sapphirerapids" {
		t.Errorf("read %v of %s", cpus, arch)
	}
	if _, _, err := pickCPUs([]string{"8=cortex-a725"}, one); err == nil {
		t.Error("a core of a file that names none was accepted")
	}
}

// TestParseVariant reads the settings of a variant out of its name, of both targets and of either read
// of the coefficients.
func TestParseVariant(t *testing.T) {
	for _, want := range []struct {
		variant        string
		target, goarch string
		vectors        int
		hoist          bool
		mcpu, short    string
	}{
		{"neon_u2l_x925", "neon", "arm64", 2, false, "cortex-x925", "x925"},
		{"neon_u4h_nv2", "neon", "arm64", 4, true, "neoverse-v2", "nv2"},
		{"gfni512_u1h_spr", "gfni512", "amd64", 1, true, "sapphirerapids", "spr"},
		{"gfni512_u2l_znver4", "gfni512", "amd64", 2, false, "znver4", "znver4"},
	} {
		target, kn, m, err := parseVariant(want.variant)
		if err != nil {
			t.Errorf("variant %s: %v", want.variant, err)
			continue
		}
		if target.name != want.target || target.goarch != want.goarch {
			t.Errorf("variant %s: target %s of %s, want %s of %s",
				want.variant, target.name, target.goarch, want.target, want.goarch)
		}
		if kn.vectors != want.vectors || kn.hoist != want.hoist {
			read := "l"
			if want.hoist {
				read = "h"
			}
			t.Errorf("variant %s: knobs %+v, want u%d%s", want.variant, kn, want.vectors, read)
		}
		if m.mcpu != want.mcpu || m.short != want.short {
			t.Errorf("variant %s: model %s, want %s", want.variant, m.mcpu, want.mcpu)
		}
	}
	for _, bad := range []string{
		"neon_u2_x925", "neon_x925", "neon_z2l_x925", "neon_u2q_x925",
		"neon_u2l_zzz", "none_u2l_x925", "neon_u0l_x925", "neon",
	} {
		if _, _, _, err := parseVariant(bad); err == nil {
			t.Errorf("variant %s: accepted", strconv.Quote(bad))
		}
	}
}

// TestSearchTestFile writes the test file of an architecture for the variants a search kept, the base of
// the package in front of them: the file must be Go, and the base of a shape of more than 10 inputs is
// the two kernels of the package that do it together.
func TestSearchTestFile(t *testing.T) {
	amd := []*variant{
		{shape: searchShape4x4, name: "gfni512_u1h_spr", k: newFormKernel(gfni512, 4, 4, 1, true, "spr", false)},
		{shape: searchShape12x4, name: "gfni512_u2l_znver4", k: newFormKernel(gfni512, 12, 4, 2, false, "znver4", false)},
	}
	text, err := searchTestFile("amd64", amd)
	if err != nil {
		t.Fatalf("the test file of the variants above: %v", err)
	}
	for _, want := range []string{
		"//go:build " + searchTag + " && " + buildLine,
		"func TestGF256Search(t *testing.T) {",
		"func BenchmarkGF256Search(b *testing.B) {",
		"skipUnlessKernels(t)",
		"skipUnlessKernels(b)",
		"checkShape(t, sh, nil)",
		"benchShape(b, sh, nil)",
		"var searchShapes = []shape{",
		`name:    "12x4",`,
		`gfniCall("base", 64, mulGFNI_4x4_64, 4, 0, 4),`,
		`callParts("base", 64,`,
		`gfniCall("", 64, mulGFNI_10x4_64, 10, 0, 4),`,
		`gfniCall("", 64, mulGFNI_2x4_64Xor, 2, 10, 4)),`,
		`gfniCall("gfni512_u1h_spr", 64, mulGFNI_4x4_64_mlir_u1h_spr, 4, 0, 4),`,
		`gfniCall("gfni512_u2l_znver4", 128, mulGFNI_12x4_64_mlir_u2l_znver4, 12, 0, 4),`,
	} {
		if !strings.Contains(string(text), want) {
			t.Errorf("the test file of amd64 holds no %s", strconv.Quote(want))
		}
	}
	if extra := extraArgs(text); extra != "" {
		t.Errorf("the test file of amd64 holds a Sprintf of the wrong arguments: %s", extra)
	}

	arm := []*variant{
		{shape: searchShape4x4, name: "neon_u2l_nv2", k: newFormKernel(neon, 4, 4, 2, false, "nv2", false)},
		{shape: searchShape12x4, name: "neon_u2l_nv2", k: newFormKernel(neon, 12, 4, 2, false, "nv2", false)},
	}
	text, err = searchTestFile("arm64", arm)
	if err != nil {
		t.Fatalf("the test file of the NEON variants above: %v", err)
	}
	for _, want := range []string{
		"skipUnlessKernels(t)",
		"skipUnlessKernels(b)",
		`codeGenCall("base", neonVectorLength, neonVectorLength, mulNeon_10x4, 4, 0, 4),`,
		`callParts("base", neonVectorLength,`,
		`codeGenCall("", neonVectorLength, neonVectorLength, mulNeon_10x4, 10, 0, 4),`,
		`codeGenCall("", neonVectorLength, neonVectorLength, mulNeon_10x4Xor, 2, 10, 4)),`,
		`codeGenCall("neon_u2l_nv2", 32, neonVectorLength, mulNeon_12x4_mlir_u2l_nv2, 12, 0, 4),`,
	} {
		if !strings.Contains(string(text), want) {
			t.Errorf("the test file of arm64 holds no %s", strconv.Quote(want))
		}
	}
	if extra := extraArgs(text); extra != "" {
		t.Errorf("the test file of arm64 holds a Sprintf of the wrong arguments: %s", extra)
	}
	// The files of both architectures are named for the one they run on, which is what keeps them out
	// of the build of the other.
	if got := searchFileNames("arm64"); len(got) != 3 || got[0] != searchStem+"arm64.s" || got[2] != searchStem+"arm64_test.go" {
		t.Errorf("the files of arm64: %v", got)
	}
}

// extraArgs returns what a Sprintf of the generator left over: the mark fmt writes when the arguments of
// it do not answer the verbs of its line.
func extraArgs(text []byte) string {
	for _, line := range strings.Split(string(text), "\n") {
		if strings.Contains(line, "%!") {
			return strings.TrimSpace(line)
		}
	}
	return ""
}

// TestTunedTable writes the table of the search and reads it again, the keys of every level those of
// the file.
func TestTunedTable(t *testing.T) {
	path := filepath.Join(t.TempDir(), tunedName)
	tuned := tunedFile{
		"arm64": {"cortex-x925": {"4x4": {
			Variant: "neon_u2h_x925", Target: "neon", MCPU: "cortex-x925",
			Inputs: 4, Outputs: 4, Vectors: 2,
			MBps:     map[string]float64{"4096": 21249.5, "87360": 19546.4},
			BaseMBps: map[string]float64{"4096": 20603.4, "87360": 18656.5},
		}}},
	}
	if err := writeTuned(path, tuned); err != nil {
		t.Fatalf("writing the table: %v", err)
	}
	got, err := readTuned(path)
	if err != nil {
		t.Fatalf("reading the table back: %v", err)
	}
	if !reflect.DeepEqual(got, tuned) {
		t.Errorf("the table read back: %+v", got)
	}
	text, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(text), "{\n  \"arm64\"") || !strings.HasSuffix(string(text), "}\n") {
		t.Errorf("the table of the file:\n%s", text)
	}
	// The table of a file that is not there yet is empty, and so is that of an empty file.
	if empty, err := readTuned(filepath.Join(t.TempDir(), tunedName)); err != nil || len(empty) != 0 {
		t.Errorf("the table of no file: %v, %v", empty, err)
	}
	if err := os.WriteFile(path, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if empty, err := readTuned(path); err != nil || len(empty) != 0 {
		t.Errorf("the table of an empty file: %v, %v", empty, err)
	}
	if err := os.WriteFile(path, []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := readTuned(path); err == nil {
		t.Error("a table of no JSON was read")
	}
}
