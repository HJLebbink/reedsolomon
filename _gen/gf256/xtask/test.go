// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The test command: the checks of the package, in the order that gives an answer soonest, and
// stopping at the first failure.

package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"go/format"
)

// testCmd is the test command: gofmt, vet for both architectures, the tests with and without
// assembly, the vet of the generator module, and the check that the committed kernels are what
// the lowering writes.
type testCmd struct {
	kernelPaths
	full bool
}

func (c *testCmd) name() string { return "test" }

func (c *testCmd) summary() string {
	return "run the checks of the package, stopping at the first failure"
}

func (c *testCmd) detail() string {
	return "The steps run in this order:\n" +
		"  gofmt of every tracked Go file of the package and of _gen\n" +
		"  go vet ./... of the package for amd64 and for arm64\n" +
		"  go test -count=1 -short ./... of the package\n" +
		"  the same with -tags noasm and with -tags nopshufb\n" +
		"  go vet ./... of _gen\n" +
		"  lower -check\n" +
		"The first step that fails ends the run, and its command line is printed in red."
}

func (c *testCmd) flags() []flagSpec {
	return append(c.kernelPaths.flags(), flagSpec{
		name:  "full",
		value: &c.full,
		usage: "run the whole test suite, dropping -short from the steps that test the package",
	})
}

// defaults leaves every flag of test empty: the places the command looks in are filled in by
// resolve once the flags are read.
func (c *testCmd) defaults() {}

func (c *testCmd) run(x *xtask, args []string) error {
	if len(args) > 0 {
		return fmt.Errorf("test takes no arguments, not %s", strings.Join(args, " "))
	}
	if err := c.resolve(); err != nil {
		return err
	}
	gen := filepath.Join(c.out, "_gen")
	steps := []step{
		{name: "gofmt of the package and of _gen", fn: c.gofmt},
		goStep("go vet ./... of the package for amd64", c.out, "GOARCH=amd64", "go", "vet", "./..."),
		goStep("go vet ./... of the package for arm64", c.out, "GOARCH=arm64", "go", "vet", "./..."),
		goStep("go test ./... of the package", c.out, "", c.testArgs("")...),
		goStep("go test ./... of the package with noasm", c.out, "", c.testArgs("noasm")...),
		goStep("go test ./... of the package with nopshufb", c.out, "", c.testArgs("nopshufb")...),
		goStep("go vet ./... of _gen", gen, "", "go", "vet", "./..."),
		{name: "lower -check", fn: func(*xtask) (string, error) {
			l := &lowerCmd{check: true}
			l.llvm, l.mlir, l.out = c.llvm, c.mlir, c.out
			if err := l.resolve(); err != nil {
				return "", err
			}
			return l.checkCommitted(x)
		}},
	}
	for _, s := range steps {
		log, err := s.run(x)
		if err != nil {
			x.failf("%s", s.display())
			x.echo([]byte(log))
			return err
		}
		if log == "" {
			x.step("%s", s.name)
		} else {
			x.step("%s: %s", s.name, log)
		}
	}
	return nil
}

// testArgs returns the arguments of the step that tests the package, with the tag list of tags
// when it is not empty.
func (c *testCmd) testArgs(tags string) []string {
	args := []string{"go", "test", "-count=1"}
	if !c.full {
		args = append(args, "-short")
	}
	if tags != "" {
		args = append(args, "-tags", tags)
	}
	return append(args, "./...")
}

// step is one step of the test command: the program it runs, where it runs, and the two lines the
// tool prints about it.
type step struct {
	// name is what the tool says about the step.
	name string
	// command is the command line of the step, which a failure prints in red. An empty args
	// leaves it out, because the step is no command.
	command string
	// dir and env say where the program runs and what the environment holds beside its usual
	// content.
	dir string
	env []string
	// args is the program and its arguments. When it is empty the step runs fn.
	args []string
	// fn is the work a step of the tool itself does, and the text it adds to the status line.
	fn func(x *xtask) (string, error)
}

// goStep returns the step of a command of the Go tool chain running in dir, with one environment
// variable added or, when env holds no "=", nothing added.
func goStep(name, dir, env string, args ...string) step {
	s := step{name: name, args: args, dir: dir}
	s.command = strings.Join(args, " ")
	if env != "" {
		s.env = []string{env}
		s.command = env + " " + s.command
	}
	return s
}

// display returns the line that names the step in a failure.
func (s step) display() string {
	if s.command != "" {
		return s.command
	}
	return s.name
}

// run runs the step and returns the text of its line: the whole output of a program that failed,
// for the run to echo, and the line that says a program passed, for the status beside the name.
func (s step) run(x *xtask) (string, error) {
	if s.fn != nil {
		return s.fn(x)
	}
	cmd := exec.Command(s.args[0], s.args[1:]...)
	cmd.Dir = s.dir
	cmd.Env = append(os.Environ(), s.env...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return string(out), err
	}
	return lastDone(string(out)), nil
}

// lastDone returns the last line of the output of a step that starts with ok, the line go test
// ends a package with, and an empty string when the step wrote no such line.
func lastDone(out string) string {
	line := ""
	for _, l := range strings.Split(strings.ReplaceAll(out, "\r\n", "\n"), "\n") {
		if l = strings.TrimSpace(l); strings.HasPrefix(l, "ok") {
			line = strings.Join(strings.Fields(l), " ")
		}
	}
	return line
}

// gofmt formats every tracked Go file of the package and of _gen in process and fails when one of
// them is not formatted. The carriage returns go away first, because a Windows checkout can hold
// CRLF where gofmt wants LF.
func (c *testCmd) gofmt(*xtask) (string, error) {
	cmd := exec.Command("git", "ls-files", "-z")
	cmd.Dir = c.out
	paths, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("git ls-files in %s: %w", c.out, err)
	}
	var unformatted, files []string
	for _, path := range strings.Split(string(paths), "\x00") {
		if !goFileOfPackageAndGen(path) {
			continue
		}
		files = append(files, path)
		text, err := os.ReadFile(filepath.Join(c.out, filepath.FromSlash(path)))
		if os.IsNotExist(err) {
			// A file git still lists and the working tree no longer holds, because its
			// removal is not committed yet. Nothing of it is left to format.
			continue
		}
		if err != nil {
			return "", err
		}
		src := bytes.ReplaceAll(text, []byte("\r"), nil)
		want, err := format.Source(src)
		if err != nil {
			unformatted = append(unformatted, path+": "+err.Error())
			continue
		}
		if !bytes.Equal(src, want) {
			unformatted = append(unformatted, path)
		}
	}
	if len(unformatted) > 0 {
		return strings.Join(unformatted, "\n"), fmt.Errorf("%d Go file is not gofmt'ed", len(unformatted))
	}
	return fmt.Sprintf("%d files", len(files)), nil
}

// goFileOfPackageAndGen reports whether path is a Go file of the package root or of _gen, the two
// trees the gofmt step covers.
func goFileOfPackageAndGen(path string) bool {
	if !strings.HasSuffix(path, ".go") {
		return false
	}
	if !strings.Contains(path, "/") {
		return true
	}
	return strings.HasPrefix(path, "_gen/")
}
