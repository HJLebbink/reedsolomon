// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// Command xtask is the developer tool of the GF(2^8) kernels: one command line that lowers the
// MLIR kernels into the Go assembly of the package, tests the package, and times it against a
// base tree.
//
// It runs from the _gen directory, the way cargo xtask runs from the root of a Rust project:
//
//	cd _gen
//	go run ./gf256/xtask lower
//
// "xtask help" lists the commands, and "xtask <command> -h" prints the help of one of them with
// its flags. The status lines are colored the way clap colors them: green for a step that is
// done, red for a failure, cyan for a command or flag name, yellow for a placeholder. NO_COLOR
// and an output that is no terminal both take the color away.
//
// The exit status is 0 when the command ran, 1 when a step of it failed and 2 when the command
// line itself was wrong.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"golang.org/x/term"
)

// The colors of the help and of the status lines, as clap uses them.
const (
	reset     = "\x1b[0m"
	greenBold = "\x1b[1;32m"
	cyanBold  = "\x1b[1;36m"
	yellow    = "\x1b[33m"
	redBold   = "\x1b[1;31m"
)

// command is one command of the command line, with a flag set of its own.
type command interface {
	// name is what the user types after xtask.
	name() string
	// summary is the one line that says what the command does.
	summary() string
	// detail is what the help of the command says besides that line. It may be empty. Every
	// line of it is indented under the summary.
	detail() string
	// flags are the flags of the command, in the order the help lists them.
	flags() []flagSpec
	// defaults fills in the flags the command cannot do without a value for. It runs before
	// the flag set takes them, so the help shows what was filled in.
	defaults()
	// run runs the command, whose flags are already filled in. args are the arguments the
	// flag set left over.
	run(x *xtask, args []string) error
}

// commands are the commands of the command line, in the order the help lists them.
var commands = []command{
	&lowerCmd{},
	&testCmd{},
	&benchCmd{},
	&searchCmd{},
	&graphCmd{},
}

// part is one part of a command: what the user types after the name of the command, with the flags
// and the work of its own, as "xtask search gen -arch amd64" is one part of the search command. A
// part has the methods of a command.
type part = command

// parted is a command whose work is in parts. The help of such a command lists its parts in place
// of flags, and the help of one of them lists the flags of that part.
type parted interface {
	parts() []part
}

// flagSpec is one flag of a command. The help and the flag set both come from the spec, so what
// a reader sees is what the flag was declared with.
type flagSpec struct {
	// name is the flag without its leading dash.
	name string
	// arg is the placeholder the help shows for the argument of the flag. A switch leaves it
	// empty.
	arg string
	// value points at the field the flag writes: a *string, an *int or a *bool.
	value any
	// usage is the line the help prints beside the flag, its default included.
	usage string
}

// declare declares every flag of specs on fs, with the value the field already holds as the
// default of the flag. A flag of a *[]string is one the command line may give more than once, and
// every occurrence adds to the list.
func declare(fs *flag.FlagSet, specs []flagSpec) {
	for _, s := range specs {
		switch p := s.value.(type) {
		case *string:
			fs.StringVar(p, s.name, *p, s.usage)
		case *int:
			fs.IntVar(p, s.name, *p, s.usage)
		case *bool:
			fs.BoolVar(p, s.name, *p, s.usage)
		case *[]string:
			fs.Var(&occurrences{p}, s.name, s.usage)
		default:
			panic(fmt.Sprintf("flag -%s: value of type %T, want *string, *int, *bool or *[]string", s.name, s.value))
		}
	}
}

// occurrences is the flag of a list: every occurrence of it on the command line adds a value.
type occurrences struct {
	list *[]string
}

func (o *occurrences) String() string {
	if o == nil || o.list == nil {
		return ""
	}
	return strings.Join(*o.list, ",")
}

func (o *occurrences) Set(s string) error {
	*o.list = append(*o.list, s)
	return nil
}

// xtask is one run of the command line: where its output goes, and whether that output may hold
// colors.
type xtask struct {
	out   io.Writer
	err   io.Writer
	color bool
}

// newXTask returns the command line writing to out and err, with colors when out takes them.
func newXTask(out, err io.Writer) *xtask {
	return &xtask{out: out, err: err, color: useColor(out)}
}

// useColor reports whether output to w may hold ANSI escape sequences.
func useColor(w io.Writer) bool {
	if os.Getenv("NO_COLOR") != "" {
		return false
	}
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	return term.IsTerminal(int(f.Fd()))
}

func main() {
	os.Exit(newXTask(os.Stdout, os.Stderr).run(os.Args[1:]))
}

// run dispatches on the first argument and returns the status the process ends with.
func (x *xtask) run(args []string) int {
	if len(args) == 0 || args[0] == "help" || args[0] == "-h" || args[0] == "--help" {
		x.usage()
		return 0
	}
	for _, c := range commands {
		if c.name() != args[0] {
			continue
		}
		return x.command(c, args[1:])
	}
	x.errorf("unknown command %s", strconv.Quote(args[0]))
	x.usage()
	return 2
}

// command runs c on args with a flag set of its own.
func (x *xtask) command(c command, args []string) int {
	if named, ok := c.(parted); ok {
		return x.parts(c, named, args)
	}
	return x.flags(c, "xtask "+c.name(), args)
}

// parts dispatches on the name of the part of c that args asks for and runs it on the rest of the
// command line. Without a part name the help of the command is what comes back.
func (x *xtask) parts(c command, named parted, args []string) int {
	parts := named.parts()
	if len(args) == 0 || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
		x.commandUsage(c)
		return 0
	}
	for _, p := range parts {
		if p.name() == args[0] {
			return x.flags(p, "xtask "+c.name()+" "+p.name(), args[1:])
		}
	}
	x.errorf("%s: unknown part %s", c.name(), strconv.Quote(args[0]))
	x.commandUsage(c)
	return 2
}

// flags runs spec on args with a flag set of its own, printing the help of spec as the flag set asks
// for it and handing what the flag set leaves over to its run. label names the command, or the
// command and its part, in the usage line, in the complaint of a wrong flag and in the failure line.
func (x *xtask) flags(spec command, label string, args []string) int {
	spec.defaults()
	fs := flag.NewFlagSet(label, flag.ContinueOnError)
	fs.SetOutput(&complaint{w: x, to: x.err})
	fs.Usage = func() { x.printUsage(label, spec.summary(), spec.detail(), spec.flags()) }
	declare(fs, spec.flags())
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if err := spec.run(x, fs.Args()); err != nil {
		x.failf("%s: %v", strings.TrimPrefix(label, "xtask "), err)
		return 1
	}
	return 0
}

// complaint is the output of a flag set. What a flag set writes is a complaint about the command
// line, so every write of it goes out in red.
type complaint struct {
	w  *xtask
	to io.Writer
}

func (c *complaint) Write(p []byte) (int, error) {
	fmt.Fprintln(c.to, c.w.paint(redBold, strings.TrimRight(string(p), "\n")))
	return len(p), nil
}

// paint wraps s in the color c when the output of x takes colors.
func (x *xtask) paint(c, s string) string {
	if !x.color {
		return s
	}
	return c + s + reset
}

// printf writes one line of plain output.
func (x *xtask) printf(format string, args ...any) {
	fmt.Fprintf(x.out, format+"\n", args...)
}

// step reports a step of a command that is done, in green.
func (x *xtask) step(format string, args ...any) {
	fmt.Fprintln(x.out, x.paint(greenBold, "ok   "+fmt.Sprintf(format, args...)))
}

// failf reports a step of a command that failed, in red.
func (x *xtask) failf(format string, args ...any) {
	fmt.Fprintln(x.err, x.paint(redBold, "FAIL "+fmt.Sprintf(format, args...)))
}

// errorf reports a command line that is wrong, in red.
func (x *xtask) errorf(format string, args ...any) {
	fmt.Fprintln(x.err, x.paint(redBold, "error: "+fmt.Sprintf(format, args...)))
}

// echo writes the output of a step, indented under the line that names it.
func (x *xtask) echo(out []byte) {
	for _, line := range strings.Split(strings.ReplaceAll(string(out), "\r\n", "\n"), "\n") {
		if line = strings.TrimRight(line, " \t"); line == "" {
			continue
		}
		fmt.Fprintf(x.err, "     %s\n", line)
	}
}

// usage prints the help of the command line itself: what xtask is and one line per command.
func (x *xtask) usage() {
	x.printf("xtask: the developer tool of the GF(2^8) kernels of this repository")
	x.printf("")
	x.printf("%s", x.paint(greenBold, "Usage:"))
	x.printf("  %s %s %s", x.paint(cyanBold, "xtask"), x.paint(yellow, "<command>"), x.paint(yellow, "[options]"))
	x.printf("")
	x.printList("Commands:", commands)
	x.printf("")
	x.printf("Run %s %s for the flags of one command.", x.paint(cyanBold, "xtask <command>"), x.paint(cyanBold, "-h"))
}

// commandUsage prints the help of one command: what it does, how to call it, and its flags, or its
// parts when the command splits its work into parts.
func (x *xtask) commandUsage(c command) {
	named, split := c.(parted)
	if !split {
		x.printUsage("xtask "+c.name(), c.summary(), c.detail(), c.flags())
		return
	}
	x.printUsage("xtask "+c.name()+" <part>", c.summary(), c.detail(), nil)
	x.printf("")
	x.printList("Parts:", named.parts())
	x.printf("")
	x.printf("Run %s %s for the flags of one part.",
		x.paint(cyanBold, "xtask "+c.name()+" <part>"), x.paint(cyanBold, "-h"))
}

// printList prints a heading and one line per command or part: its name, aligned, and its summary.
func (x *xtask) printList(heading string, list []command) {
	width := 0
	for _, c := range list {
		width = max(width, len(c.name()))
	}
	x.printf("%s", x.paint(greenBold, heading))
	for _, c := range list {
		x.printf("  %s  %s", x.paint(cyanBold, pad(c.name(), width)), c.summary())
	}
}

// printUsage prints what a command or one of its parts does, how to call it, and its flags. The
// call is the left side of the usage line, colors included.
func (x *xtask) printUsage(call, summary, detail string, specs []flagSpec) {
	x.printf("%s", summary)
	if d := strings.Trim(detail, "\n"); d != "" {
		x.printf("")
		for _, line := range strings.Split(d, "\n") {
			x.printf("  %s", line)
		}
	}
	x.printf("")
	x.printf("%s", x.paint(greenBold, "Usage:"))
	x.printf("  %s %s", x.paint(cyanBold, call), x.paint(yellow, "[options]"))

	width := len("help")
	for _, s := range specs {
		width = max(width, len(flagText(s)))
	}
	if len(specs) > 0 {
		x.printf("")
		x.printf("%s", x.paint(greenBold, "Options:"))
		for _, s := range specs {
			x.printf("  %s%s", x.flagColumn(s, width), s.usage)
		}
		x.printf("  %s%s", x.flagColumn(flagSpec{name: "h"}, width), "print this help")
	}
}

// flagText returns the plain text of the left column of a flag, which the help aligns on.
func flagText(s flagSpec) string {
	if s.arg == "" {
		return "-" + s.name
	}
	return "-" + s.name + " <" + s.arg + ">"
}

// flagColumn returns the left column of the line of a flag: its name in cyan and its placeholder
// in yellow, filled to width. The filling is counted on the plain text, because the escape
// sequences of the colors take no room on the screen.
func (x *xtask) flagColumn(s flagSpec, width int) string {
	column := x.paint(cyanBold, "-"+s.name)
	if s.arg != "" {
		column += " " + x.paint(yellow, "<"+s.arg+">")
	}
	return column + strings.Repeat(" ", max(0, width-len(flagText(s))+2))
}

// pad returns s filled with spaces on the right to width.
func pad(s string, width int) string {
	return s + strings.Repeat(" ", max(0, width-len(s)))
}
