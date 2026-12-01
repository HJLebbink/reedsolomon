// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The bench command: this tree against a base tree. One test binary is built per tree and the
// two are run alternately, so that the machine drifts the same way under both. The table shows
// the median of the runs of every benchmark with its smallest and its largest run.

package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// benchCmd is the bench command: it times the package of this tree against the same package of a
// base tree.
type benchCmd struct {
	out    string
	base   string
	filter string
	count  int
	cpu    int
	tags   string
}

// defaultBenchFilter is the benchmark family the command times when -filter names none: the
// GF(2^8) kernels of this tooling.
const defaultBenchFilter = "BenchmarkGF256"

// noTest is the argument of -test.run that matches no test of the package. It holds no character
// the Windows command line would take for its own.
const noTest = "xtask_no_test"

// reBenchParallel matches the parallelism that go test puts behind the name of a benchmark, the
// -8 of BenchmarkGF256Kernel/4x4/mlir/4096-8.
var reBenchParallel = regexp.MustCompile(`-\d+$`)

func (c *benchCmd) name() string { return "bench" }

func (c *benchCmd) summary() string {
	return "time this tree against a base tree, alternating the runs of both"
}

func (c *benchCmd) detail() string {
	return "Both trees get a test binary of their own, built with go test -c, and the two\n" +
		"binaries then run alternately, base and this, base and this, count times each, one\n" +
		"iteration of -test.count per run. The table gives the median MB/s of the runs of\n" +
		"every benchmark beside the smallest and the largest run of it, of both trees, so that\n" +
		"a run that stands out stays visible. A benchmark that reports no MB/s is left out.\n" +
		"-cpu pins every run to one core, which is what a difference under 3 percent needs\n" +
		"before it means anything."
}

func (c *benchCmd) flags() []flagSpec {
	return []flagSpec{
		{name: "base", arg: "dir", value: &c.base, usage: "the tree to time against (required)"},
		{name: "out", arg: "dir", value: &c.out, usage: "the directory of the package to time (default: the package root)"},
		{
			name: "filter", arg: "regexp", value: &c.filter,
			usage: "the benchmarks to run, passed to -test.bench (default: " + defaultBenchFilter + "); with -cpu on Windows keep it to letters, digits, /, . and _",
		},
		{name: "count", arg: "n", value: &c.count, usage: "the runs of each tree (default 5)"},
		{
			name: "cpu", arg: "n", value: &c.cpu,
			usage: "pin every run to core n, with start /affinity on Windows and taskset on Linux (default: no pinning)",
		},
		{
			name: "tags", arg: "list", value: &c.tags,
			usage: "the build tags of both trees, as go test -tags takes them (default: none)",
		},
	}
}

// defaults fills in the flags the run of bench cannot do without.
func (c *benchCmd) defaults() {
	c.filter = defaultBenchFilter
	c.count = 5
	c.cpu = -1
}

func (c *benchCmd) run(x *xtask, args []string) error {
	if len(args) > 0 {
		return fmt.Errorf("bench takes no arguments, not %s", strings.Join(args, " "))
	}
	if c.base == "" {
		return fmt.Errorf("bench needs the tree to time against, name it with -base")
	}
	if err := defaultRoot(&c.out); err != nil {
		return err
	}
	for _, dir := range []string{c.out, c.base} {
		if !isPackageRoot(dir) {
			return fmt.Errorf("%s is no reedsolomon package: the trees of bench hold its go.mod", dir)
		}
	}
	if c.count < 1 {
		return fmt.Errorf("-count wants at least 1 run, not %d", c.count)
	}
	if err := checkFilter(c.cpu, c.filter); err != nil {
		return err
	}

	trees := []*tree{
		{label: "base", dir: c.base},
		{label: "this", dir: c.out},
	}
	tmp, err := os.MkdirTemp("", "xtask-bench")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	for _, t := range trees {
		if err := c.build(x, t, tmp); err != nil {
			return err
		}
	}
	x.printf("")
	x.printf("%d %s of each tree, %s, filter %s", c.count, plural(c.count, "run"), c.pin(), strconv.Quote(c.filter))
	for _, t := range trees {
		x.printf("  %s: %s", t.label, t.dir)
	}
	x.printf("")

	for run := 1; run <= c.count; run++ {
		for _, t := range trees {
			n, out, err := c.timeRun(t, tmp, run)
			if err != nil {
				x.failf("%s %s: %v", t.bin, strings.Join(benchArgs(c.filter), " "), err)
				x.echo([]byte(out))
				return err
			}
			x.step("run %d of %d: %s: %d benchmarks", run, c.count, t.label, n)
		}
	}
	names := tableNames(trees)
	if len(names) == 0 {
		return fmt.Errorf("no benchmark of %s matched %s, so nothing was timed", c.out, strconv.Quote(c.filter))
	}
	printTable(x, names, trees)
	return nil
}

// tableNames returns the names of the benchmarks both trees ran, in order.
func tableNames(trees []*tree) []string {
	seen := map[string]bool{}
	var names []string
	for _, t := range trees {
		for name := range t.values {
			if !seen[name] {
				seen[name] = true
				names = append(names, name)
			}
		}
	}
	sort.Strings(names)
	return names
}

// The columns of the table: the median MB/s of each tree beside the smallest and the largest run
// of it. No ratio column, because the medians are what to read.
var tableHead = []string{"benchmark", "base MB/s", "base min", "base max", "this MB/s", "this min", "this max"}

// printTable writes one line per benchmark of trees, aligned on the columns of tableHead.
func printTable(x *xtask, names []string, trees []*tree) {
	base, current := trees[0], trees[1]
	rows := make([][]string, 0, len(names))
	for _, name := range names {
		b := benchStats(base.values[name])
		t := benchStats(current.values[name])
		rows = append(rows, slices.Concat([]string{name}, statCells(b), statCells(t)))
	}
	printRows(x, tableHead, rows)
}

// printRows writes the head of a table and then its rows, each cell filled to the width of its
// column.
func printRows(x *xtask, head []string, rows [][]string) {
	widths := make([]int, len(head))
	for i, h := range head {
		widths[i] = len(h)
		for _, r := range rows {
			widths[i] = max(widths[i], len(r[i]))
		}
	}
	x.printf("%s", row(head, widths))
	for _, r := range rows {
		x.printf("%s", row(r, widths))
	}
}

// statCells returns the median, the smallest and the largest MB/s of s as cells of a table.
func statCells(s benchStat) []string {
	return []string{mbps(s.median, s.runs), mbps(s.min, s.runs), mbps(s.max, s.runs)}
}

// row returns the cells of a line of the table, each filled to the width of its column.
func row(cells []string, widths []int) string {
	var b strings.Builder
	for i, cell := range cells {
		if i > 0 {
			b.WriteString("  ")
		}
		b.WriteString(pad(cell, widths[i]))
	}
	return strings.TrimRight(b.String(), " ")
}

// mbps renders one column of the table. The dash is for a benchmark that reported no MB/s, which
// the table cannot time.
func mbps(v float64, runs int) string {
	if runs == 0 {
		return "-"
	}
	return strconv.FormatFloat(v, 'f', 2, 64)
}

// tree is one of the trees the bench command times: where it is, the test binary built from it,
// and the MB/s every run of every benchmark of it reported.
type tree struct {
	label  string
	dir    string
	bin    string
	values map[string][]float64
}

// build writes the test binary of t into tmp.
func (c *benchCmd) build(x *xtask, t *tree, tmp string) error {
	t.bin = filepath.Join(tmp, exeName(t.label+".test"))
	args := []string{"test", "-c", "-o", t.bin}
	if c.tags != "" {
		args = append(args, "-tags", c.tags)
	}
	cmd := exec.Command("go", append(args, ".")...)
	cmd.Dir = t.dir
	out, err := cmd.CombinedOutput()
	if err != nil {
		x.echo(out)
		return fmt.Errorf("go test -c in %s: %w", t.dir, err)
	}
	x.step("built the test binary of %s", t.dir)
	return nil
}

// benchArgs returns the arguments of one run of a test binary: no test, the benchmarks of filter,
// and one iteration each.
func benchArgs(filter string) []string {
	return []string{"-test.run=" + noTest, "-test.bench=" + filter, "-test.count=1"}
}

// timeRun runs one benchmark run of t and returns the number of benchmarks it read with the
// output the binary wrote. That output goes to a file, because a pinned run reaches the tool
// through a shell.
func (c *benchCmd) timeRun(t *tree, tmp string, run int) (int, string, error) {
	out, err := os.Create(filepath.Join(tmp, fmt.Sprintf("%s-%d.out", t.label, run)))
	if err != nil {
		return 0, "", err
	}
	defer out.Close()
	name, argv := pinArgs(c.cpu, t.bin, benchArgs(c.filter)...)
	cmd := exec.Command(name, argv...)
	cmd.Dir = t.dir
	cmd.Stdout = out
	cmd.Stderr = out
	runErr := cmd.Run()
	text, readErr := os.ReadFile(out.Name())
	if runErr != nil {
		return 0, string(text), runErr
	}
	if readErr != nil {
		return 0, "", readErr
	}
	runs := parseBenchOutput(string(text))
	if len(runs) == 0 {
		return 0, string(text), fmt.Errorf("no benchmark ran")
	}
	if t.values == nil {
		t.values = map[string][]float64{}
	}
	for _, r := range runs {
		t.values[r.name] = append(t.values[r.name], r.mbps)
	}
	return len(runs), string(text), nil
}

// pin returns the line that says how the runs were pinned.
func (c *benchCmd) pin() string {
	if c.cpu < 0 {
		return "no pinning"
	}
	switch runtime.GOOS {
	case "windows":
		return fmt.Sprintf("pinned to core %d with start /affinity", c.cpu)
	case "linux":
		return fmt.Sprintf("pinned to core %d with taskset", c.cpu)
	}
	return fmt.Sprintf("wanting core %d, which %s cannot pin", c.cpu, runtime.GOOS)
}

// pinArgs returns the program and its arguments that run bin with args on core cpu, or on any
// core when cpu is negative. Windows starts the binary through cmd, because that is what can give
// it an affinity mask; Linux has taskset.
func pinArgs(cpu int, bin string, args ...string) (string, []string) {
	if cpu < 0 {
		return bin, append([]string{}, args...)
	}
	if runtime.GOOS == "windows" {
		mask := strconv.FormatUint(uint64(1)<<uint(cpu), 16)
		// The empty title keeps start from taking the path of the binary for one.
		return "cmd", append([]string{"/c", "start", "/b", "/wait", "/affinity", mask, "", bin}, args...)
	}
	if runtime.GOOS == "linux" {
		return "taskset", append([]string{"-c", strconv.Itoa(cpu), bin}, args...)
	}
	return bin, append([]string{}, args...)
}

// checkFilter fails when the run would reach a shell and the filter holds a character that shell
// takes for its own. The pinning of a Windows run goes through cmd, and cmd reads those characters
// as its own syntax.
func checkFilter(cpu int, filter string) error {
	if runtime.GOOS != "windows" || cpu < 0 {
		return nil
	}
	if i := strings.IndexAny(filter, "&|<>^("); i >= 0 {
		return fmt.Errorf("the filter %s holds %s, which the Windows command line takes for its own: run it without -cpu, or keep the filter to letters, digits, /, . and _",
			strconv.Quote(filter), strconv.Quote(filter[i:i+1]))
	}
	return nil
}

// exeName returns the name of an executable of the running system.
func exeName(name string) string {
	if runtime.GOOS == "windows" {
		return name + ".exe"
	}
	return name
}

// plural returns the word with an s when n is more than one.
func plural(n int, word string) string {
	if n == 1 {
		return word
	}
	return word + "s"
}

// benchRun is one run of one benchmark: the name it printed under and the MB/s it reported.
type benchRun struct {
	name string
	mbps float64
}

// parseBenchOutput returns the MB/s of every benchmark line of out, the output one run of a test
// binary of go test -bench wrote. A line is
//
//	BenchmarkGF256Kernel/4x4/mlir/4096-8	 573148	      1802 ns/op	8934.55 MB/s	       0 B/op	0 allocs/op
//
// with the name padded to the width of the widest name of the run, so that the words of a line are
// its fields whatever the padding between them. The name loses the parallelism go test puts behind
// it. A benchmark that reports no MB/s is not returned, because the table times MB/s.
func parseBenchOutput(out string) []benchRun {
	var runs []benchRun
	for _, line := range strings.Split(strings.ReplaceAll(out, "\r\n", "\n"), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 || !strings.HasPrefix(fields[0], "Benchmark") {
			continue
		}
		v, ok := metric(fields, "MB/s")
		if !ok {
			continue
		}
		runs = append(runs, benchRun{name: benchName(fields[0]), mbps: v})
	}
	return runs
}

// benchName returns the name of a benchmark line without the parallelism behind it.
func benchName(name string) string { return reBenchParallel.ReplaceAllString(name, "") }

// metric returns the number that stands before the unit in the fields of a benchmark line.
func metric(fields []string, unit string) (float64, bool) {
	for i, word := range fields {
		if word != unit || i == 0 {
			continue
		}
		v, err := strconv.ParseFloat(fields[i-1], 64)
		if err != nil {
			return 0, false
		}
		return v, true
	}
	return 0, false
}

// benchStat is the median of the runs of one benchmark with the smallest and the largest of them.
type benchStat struct {
	median, min, max float64
	runs             int
}

// benchStats returns the median, the smallest and the largest of values. The median of an even
// number of runs is the mean of the two that sit in the middle.
func benchStats(values []float64) benchStat {
	var s benchStat
	if len(values) == 0 {
		return s
	}
	sorted := make([]float64, len(values))
	copy(sorted, values)
	sort.Float64s(sorted)
	s.runs = len(sorted)
	s.min, s.max = sorted[0], sorted[len(sorted)-1]
	mid := len(sorted) / 2
	if len(sorted)%2 == 1 {
		s.median = sorted[mid]
	} else {
		s.median = (sorted[mid-1] + sorted[mid]) / 2
	}
	return s
}
