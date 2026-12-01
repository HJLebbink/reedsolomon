// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package main

import (
	"runtime"
	"strings"
	"testing"
)

// benchOutput is what one run of a test binary of go test -bench writes: three benchmarks with
// their MB/s, one that reports no bytes and no MB/s, one that is skipped, the parallelism behind
// the names, the padding of every name to the width of the widest one, and the lines around the
// benchmarking itself. The shape of the lines is that of the real binary of this package.
const benchOutput = "goos: windows\r\n" +
	"goarch: amd64\r\n" +
	"pkg: github.com/klauspost/reedsolomon\r\n" +
	"cpu: Intel(R) Xeon(R) W5-2455X\r\n" +
	"BenchmarkGF256Kernel/4x4/avo/4096-12         \t  573148\t   1802 ns/op\t8934.55 MB/s\t       0 B/op\t       0 allocs/op\r\n" +
	"BenchmarkGF256Kernel/4x4/mlir/4096-12        \t  601240\t   1712 ns/op\t9408.12 MB/s\t       0 B/op\t       0 allocs/op\r\n" +
	"BenchmarkGF256Kernel/4x4/avo/87360-12        \t   29480\t  40231 ns/op\t17344.20 MB/s\t       0 B/op\t       0 allocs/op\r\n" +
	"BenchmarkWithoutBytes-12                     \t 1000000\t   100.5 ns/op\t       0 B/op\t       0 allocs/op\r\n" +
	"--- SKIP: BenchmarkSkipped-12 (0.00s)\r\n" +
	"PASS\r\n" +
	"ok  \tgithub.com/klauspost/reedsolomon\t5.021s\r\n"

// TestParseBenchOutput reads the fixed output above and checks the names and the numbers of the
// benchmarks it holds: the parallelism and the padding of a name are gone, the numbers are those of
// the line.
func TestParseBenchOutput(t *testing.T) {
	got := parseBenchOutput(benchOutput)
	want := []benchRun{
		{name: "BenchmarkGF256Kernel/4x4/avo/4096", mbps: 8934.55},
		{name: "BenchmarkGF256Kernel/4x4/mlir/4096", mbps: 9408.12},
		{name: "BenchmarkGF256Kernel/4x4/avo/87360", mbps: 17344.20},
	}
	if len(got) != len(want) {
		t.Fatalf("the benchmarks read: %d, want %d: %+v", len(got), len(want), got)
	}
	for i, w := range want {
		if got[i] != w {
			t.Errorf("benchmark %d: got %+v, want %+v", i, got[i], w)
		}
	}
}

// TestParseBenchOutputSpaces reads the same lines where a tool wrote spaces instead of tabs, the
// way the table of go test -bench looks when it is copied out of a terminal.
func TestParseBenchOutputSpaces(t *testing.T) {
	got := parseBenchOutput(strings.ReplaceAll(benchOutput, "\t", " "))
	if len(got) != 3 {
		t.Fatalf("the benchmarks read: %d, want 3: %+v", len(got), got)
	}
	if got[2].name != "BenchmarkGF256Kernel/4x4/avo/87360" || got[2].mbps != 17344.20 {
		t.Errorf("the last benchmark: %+v", got[2])
	}
}

// TestBenchStats checks the median, the smallest and the largest of the runs of one benchmark, for
// an odd and an even number of runs.
func TestBenchStats(t *testing.T) {
	odd := benchStats([]float64{9000, 8000, 8500, 8200, 8100})
	if odd.median != 8200 || odd.min != 8000 || odd.max != 9000 || odd.runs != 5 {
		t.Errorf("five runs: got %+v, want median 8200, min 8000, max 9000", odd)
	}
	even := benchStats([]float64{8000, 9000, 8000, 10000})
	if even.median != 8500 || even.min != 8000 || even.max != 10000 || even.runs != 4 {
		t.Errorf("four runs: got %+v, want median 8500, min 8000, max 10000", even)
	}
	one := benchStats([]float64{8000})
	if one.median != 8000 || one.min != 8000 || one.max != 8000 || one.runs != 1 {
		t.Errorf("one run: got %+v, want 8000 throughout", one)
	}
	if none := benchStats(nil); none.runs != 0 || none.median != 0 {
		t.Errorf("no run: got %+v, want no runs", none)
	}
	if got := mbps(8000, 0); got != "-" {
		t.Errorf("a benchmark that ran nowhere: got %q, want -", got)
	}
}

// TestBenchArgs checks the arguments of one run of a test binary: no test of the package runs, the
// filter of the benchmarks is passed on, and each run holds one iteration.
func TestBenchArgs(t *testing.T) {
	got := strings.Join(benchArgs("BenchmarkGF256Kernel"), " ")
	want := "-test.run=" + noTest + " -test.bench=BenchmarkGF256Kernel -test.count=1"
	if got != want {
		t.Errorf("the arguments of a run: got %q, want %q", got, want)
	}
}

// TestPinArgs checks how a run is put on one core, and that it is put nowhere without -cpu.
func TestPinArgs(t *testing.T) {
	name, argv := pinArgs(-1, "x.test", "-test.bench=.")
	if name != "x.test" || strings.Join(argv, " ") != "-test.bench=." {
		t.Errorf("an unpinned run: got %s %v", name, argv)
	}
	name, argv = pinArgs(5, "x.test", "-test.bench=.")
	joined := name + " " + strings.Join(argv, " ")
	switch runtime.GOOS {
	case "windows":
		// start takes the affinity mask as a hexadecimal number, and an empty title keeps
		// it from taking the path of the binary for one.
		want := "cmd /c start /b /wait /affinity 20  x.test -test.bench=."
		if joined != want {
			t.Errorf("a pinned run: got %q, want %q", joined, want)
		}
	case "linux":
		want := "taskset -c 5 x.test -test.bench=."
		if joined != want {
			t.Errorf("a pinned run: got %q, want %q", joined, want)
		}
	}
	if _, argv := pinArgs(5, "x.test"); strings.Join(argv, " ") == "" {
		t.Error("a pinned run lost the arguments of the binary")
	}
}
