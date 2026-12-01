// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The LLVM tools the lowering runs, and the pass list of each step.

package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// llvm is the directory of the LLVM and MLIR tools. An empty directory takes them from PATH.
type llvm struct {
	dir string
}

// path returns the program name of the tool name in the directory of l.
func (l llvm) path(name string) string {
	if l.dir == "" {
		return name
	}
	p := filepath.Join(l.dir, name)
	if _, err := os.Stat(p); err != nil {
		if _, err := os.Stat(p + ".exe"); err == nil {
			p += ".exe"
		}
	}
	return p
}

// tool runs the LLVM tool name with args, feeds it input on its standard input and returns what
// it wrote to its standard output.
func (l llvm) tool(name string, args []string, input []byte) ([]byte, error) {
	cmd := exec.Command(l.path(name), args...)
	cmd.Stdin = bytes.NewReader(input)
	var errOut bytes.Buffer
	cmd.Stderr = &errOut
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("%s: %v\n%s", name, err, errOut.Bytes())
	}
	return out, nil
}

// unroll is the pass that takes one level of the constant loops of the body away, fully unrolling
// every loop whose bounds are constants. It is a pass of a function, and a nested pass manager is
// the way to name one, and it runs unrollRounds times: one round removes the innermost loops of a
// nest, so the deeper the loops of a body nest, the more rounds it needs. The lower command fails
// when a loop of the body is left afterwards.
const (
	unroll       = "func.func(affine-loop-unroll{unroll-factor=-1})"
	unrollRounds = 6
)

// passes are the arguments mlir-opt takes to bring a kernel from the dialects it is written in to
// the LLVM dialect.
var passes = []string{"--pass-pipeline=" + pipeline}

// pipeline is the pass list of the lowering. The constant loops of the body go first, so that the
// block loop holds straight-line code the way the kernels written by hand do, and --lower-affine
// then takes the affine dialect to the standard ones; the rest is the list the kernels of this
// package have always been lowered with.
var pipeline = buildPipeline()

// buildPipeline returns the pass list of the lowering as one mlir-opt pipeline string.
func buildPipeline() string {
	steps := make([]string, 0, unrollRounds+12)
	for range unrollRounds {
		steps = append(steps, unroll)
	}
	steps = append(steps,
		"lower-affine",
		"inline",
		"symbol-dce",
		"canonicalize",
		"convert-scf-to-cf",
		"func.func(lower-vector-multi-reduction)",
		"convert-vector-to-llvm",
		"convert-ub-to-llvm",
		"convert-arith-to-llvm",
		"convert-cf-to-llvm",
		"convert-func-to-llvm",
		"reconcile-unrealized-casts",
	)
	return "builtin.module(" + strings.Join(steps, ",") + ")"
}

// splitLines splits text into its lines, whether they end in LF or in the CRLF of a Windows
// checkout or a Windows tool. The empty element after a final newline stays.
func splitLines(text string) []string {
	return strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
}

// splitList splits a comma separated list of a command line into its trimmed, non-empty items.
func splitList(list string) []string {
	var items []string
	for _, item := range strings.Split(list, ",") {
		if item = strings.TrimSpace(item); item != "" {
			items = append(items, item)
		}
	}
	return items
}
