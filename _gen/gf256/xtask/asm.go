// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The assembly steps of the lowering: run llvm-mc over a listing, take its bytes and its
// instructions, and write them as the byte-holding lines of Go assembly. The rules a kernel of the
// x86-64 targets must follow are here; arm64 has its own file.

package main

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// endLabel names the byte where the code of a listing ends, so that the object file can report
// where the constant pool the listing puts after the ret of the function begins.
const endLabel = "GoKernelCodeEnd"

// reservedAmd64 are the registers a kernel of this target may not write. The list is empty. Go
// leaves R14 and X15 undefined in ABI0 code and restores both on the way back to ABIInternal code,
// and every amd64 signal handler of the runtime loads g from thread-local storage instead of from
// R14, so an ABI0 kernel may write either. The vector registers are all caller saved.
var reservedAmd64 = []string{}

// codeOf returns the text of the listing up to and including its last ret.
func codeOf(text string) (string, bool) {
	lines := strings.Split(text, "\n")
	last := -1
	for i, l := range lines {
		if s := strings.TrimSuffix(strings.TrimSpace(l), ";"); s == "ret" || s == "retq" {
			last = i
		}
	}
	if last < 0 {
		return "", false
	}
	return strings.Join(lines[:last+1], "\n"), true
}

// assembleText runs llvm-mc over the text of a listing of the target and returns the bytes of its
// .text section with the length of the code in it, the part before that constant pool.
func (l llvm) assembleText(text, stem string, t *target) ([]byte, int, error) {
	code, ok := codeOf(text)
	if !ok {
		return nil, 0, fmt.Errorf("%s: no ret", stem)
	}
	head := ""
	if t.intel {
		// The listings hold Intel syntax without the directive that asks for it.
		head = ".intel_syntax noprefix\n"
	}
	src := stem + ".s"
	body := head + code + "\n" + endLabel + ":\n" + strings.TrimPrefix(text, code)
	if err := os.WriteFile(src, []byte(body), 0o644); err != nil {
		return nil, 0, err
	}
	args := []string{"-triple=" + t.triple, "-filetype=obj", "-mattr=" + strings.Join(t.mc, ","), "-o", stem + ".o", src}
	if _, err := l.tool("llvm-mc", args, nil); err != nil {
		return nil, 0, fmt.Errorf("%s: %w", filepath.Base(src), err)
	}
	return textBytes(stem + ".o")
}

// textBytes returns the .text of an object file with the length of the code in it, and fails if
// the object needs any relocation: a kernel that does cannot be copied as bytes, it needs a
// loader.
func textBytes(obj string) ([]byte, int, error) {
	f, err := elf.Open(obj)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	for _, s := range f.Sections {
		if strings.HasPrefix(s.Name, ".rel") && s.Size != 0 {
			return nil, 0, fmt.Errorf("%s: %d bytes of relocations in %s", obj, s.Size, s.Name)
		}
	}
	sec := f.Section(".text")
	if sec == nil {
		return nil, 0, fmt.Errorf("%s has no .text", obj)
	}
	bs, err := sec.Data()
	if err != nil {
		return nil, 0, err
	}
	syms, err := f.Symbols()
	if err != nil && err != elf.ErrNoSymbols {
		return nil, 0, err
	}
	for _, s := range syms {
		if s.Name != endLabel {
			continue
		}
		if int(s.Value) > len(bs) {
			return nil, 0, fmt.Errorf("%s: %s is past the end of .text", obj, endLabel)
		}
		return bs, int(s.Value), nil
	}
	// A listing with no constant pool has no code to tell from data.
	return bs, len(bs), nil
}

// insn is one instruction of a kernel: its address in .text and the text objdump read of it.
type insn struct {
	addr int
	text string
}

// disassemble returns the instructions of an object file of the target in address order.
func (l llvm) disassemble(obj string, t *target) ([]insn, error) {
	args := []string{"-d", "--no-show-raw-insn"}
	if t.intel {
		args = append(args, "-Mintel")
	}
	args = append(args, obj)
	out, err := l.tool("llvm-objdump", args, nil)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", obj, err)
	}
	var insns []insn
	for _, line := range strings.Split(string(out), "\n") {
		// A line is "   12:	vmovdqu64	zmm0, zmmword ptr [rsp]". Only those start with a
		// space: the header line starts with the path of the object.
		if !strings.HasPrefix(line, " ") {
			continue
		}
		i := strings.IndexByte(line, ':')
		if i < 0 {
			continue
		}
		addr, err := strconv.ParseUint(strings.TrimSpace(line[:i]), 16, 64)
		if err != nil {
			continue
		}
		text := strings.TrimSpace(line[i+1:])
		if text == "" {
			continue
		}
		insns = append(insns, insn{addr: int(addr), text: strings.Join(strings.Fields(text), " ")})
	}
	sort.Slice(insns, func(i, j int) bool { return insns[i].addr < insns[j].addr })
	return insns, nil
}

// checkRegisters fails when an instruction of insns writes a register of reserved. A kernel runs
// with the registers of the caller intact, because nothing saves them: the glue of the kernel is
// plain Go, and the kernel is entered from there.
func checkRegisters(insns []insn, reserved []string) error {
	for _, in := range insns {
		dst, ok := destination(in.text)
		if !ok {
			continue
		}
		if slices.Contains(reserved, strings.ToLower(dst)) {
			return fmt.Errorf("the kernel writes the reserved register %s: %s", dst, in.text)
		}
	}
	return nil
}

// destination returns the register an instruction writes, when it writes one of its own. That is
// its first operand, except for a push, which writes only memory, and for the instructions that
// read their operands and write no register.
func destination(text string) (string, bool) {
	fields := strings.SplitN(text, " ", 2)
	if len(fields) < 2 {
		return "", false
	}
	mnemonic := strings.ToLower(fields[0])
	switch {
	case mnemonic == "push" || mnemonic == "pushq":
		return "", false
	case strings.HasPrefix(mnemonic, "cmp"), strings.HasPrefix(mnemonic, "test"),
		mnemonic == "bt", mnemonic == "bts", mnemonic == "lock":
		return "", false
	}
	operands := splitOperands(fields[1])
	if len(operands) == 0 {
		return "", false
	}
	first := strings.TrimSpace(operands[0])
	// A broadcast operand, as vmovapd zmm0, zmmword ptr [rax] {1to16} ends with one, and a
	// register never holds a bracket, a space or the size word objdump writes before memory.
	if i := strings.IndexByte(first, '{'); i >= 0 {
		first = strings.TrimSpace(first[:i])
	}
	if !isRegister(first) {
		return "", false
	}
	return first, true
}

// isRegister reports whether text names a register of the target, as opposed to a piece of memory
// or a number.
func isRegister(text string) bool {
	if text == "" {
		return false
	}
	for i := range len(text) {
		c := text[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9') {
			return false
		}
	}
	// A number is not a register, and every register of the target starts with a letter.
	c := text[0]
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

// splitOperands returns the operands of an instruction line, split on the commas that sit outside
// every bracket.
func splitOperands(s string) []string {
	var ops []string
	depth, start := 0, 0
	for i := range len(s) {
		switch s[i] {
		case '[', '{':
			depth++
		case ']', '}':
			depth--
		case ',':
			if depth == 0 {
				ops = append(ops, s[start:i])
				start = i + 1
			}
		}
	}
	return append(ops, s[start:])
}

// emitBytes writes bs as the byte-holding lines of the architecture of the target, one per
// instruction where insns covers them. bs[0] is the byte at address 0 of .text.
func emitBytes(b *bytes.Buffer, bs []byte, insns []insn, t *target) {
	var in []insn
	for _, x := range insns {
		if x.addr >= 0 && x.addr < len(bs) {
			in = append(in, x)
		}
	}
	pos := 0
	for i, x := range in {
		start := x.addr
		end := len(bs)
		if i+1 < len(in) && in[i+1].addr < end {
			end = in[i+1].addr
		}
		if start < pos {
			continue
		}
		if start > pos {
			emitChunk(b, bs[pos:start], "", t)
		}
		if end > start {
			emitChunk(b, bs[start:end], x.text, t)
		}
		if end > pos {
			pos = end
		}
	}
	if pos < len(bs) {
		emitChunk(b, bs[pos:], "", t)
	}
}

// emitChunk writes bs as the widest byte-holding lines the architecture of the target knows, with
// text as the comment of the first of them. x86-64 has QUAD, LONG, WORD and BYTE; aarch64 has WORD
// and BYTE, and every instruction of it is four bytes wide anyway.
func emitChunk(b *bytes.Buffer, bs []byte, text string, t *target) {
	comment := ""
	if text != "" {
		comment = "\t// " + text
	}
	for i := 0; i < len(bs); {
		n := len(bs) - i
		switch {
		case t.intel && n >= 8:
			fmt.Fprintf(b, "\tQUAD\t$0x%016x%s\n", binary.LittleEndian.Uint64(bs[i:i+8]), comment)
			i += 8
		case t.intel && n >= 4:
			fmt.Fprintf(b, "\tLONG\t$0x%08x%s\n", binary.LittleEndian.Uint32(bs[i:i+4]), comment)
			i += 4
		case t.intel && n >= 2:
			fmt.Fprintf(b, "\tWORD\t$0x%04x%s\n", binary.LittleEndian.Uint16(bs[i:i+2]), comment)
			i += 2
		case !t.intel && n >= 4:
			fmt.Fprintf(b, "\tWORD\t$0x%08x%s\n", binary.LittleEndian.Uint32(bs[i:i+4]), comment)
			i += 4
		default:
			fmt.Fprintf(b, "\tBYTE\t$0x%02x%s\n", bs[i], comment)
			i++
		}
		comment = ""
	}
}

// The shapes with which an x86-64 kernel moves or reaches its own stack. The stack pointer moves
// with pushes and pops and with sub and add of the pointer, and a displacement names an address
// above the pointer, growing up towards the entry.
var (
	reRspDisp = regexp.MustCompile(`\[\s*rsp\s*(?:,\s*)?([+-]?)\s*(0x[0-9a-f]+|[0-9]+)\s*\]`)
	reSubRsp  = regexp.MustCompile(`^\s*sub(?:q)?\s+rsp\s*,\s*[#$]?(0x[0-9a-f]+|[0-9]+)`)
	reAddRsp  = regexp.MustCompile(`^\s*add(?:q)?\s+rsp\s*,\s*[#$]?(0x[0-9a-f]+|[0-9]+)`)
	rePush    = regexp.MustCompile(`^\s*push(?:q)?\b`)
	rePop     = regexp.MustCompile(`^\s*pop(?:q)?\b`)
	reCall    = regexp.MustCompile(`^\s*(?:call|callq)\b`)
)

// maxStackAmd64 returns the deepest byte of the stack the x86-64 code reaches below the stack
// pointer it is entered with. The glue makes a frame deep enough to hold it, because Go looks at
// the size of the stack only where a function begins, and the stack of a goroutine can be small.
//
// The pointer is followed as the code runs: pushes and pops and sub and add of the pointer move
// it, and every access that names it reaches as deep as the address it reads.
func maxStackAmd64(code string) (int, error) {
	var f stackFollow
	for _, ln := range asmLines(code) {
		l, low := ln.text, ln.low
		if rePush.MatchString(low) {
			f.depth += 8
		}
		if rePop.MatchString(low) {
			f.depth -= 8
		}
		if err := f.move(ln, reSubRsp, reAddRsp, reCall); err != nil {
			return 0, err
		}
		// The accesses the instruction makes of its own stack.
		for _, m := range reRspDisp.FindAllStringSubmatch(low, -1) {
			n := 0
			if m[2] != "" {
				v, err := num(m[2])
				if err != nil {
					return 0, fmt.Errorf("bad displacement: %s", l)
				}
				n = v
				if m[1] == "-" {
					n = -n
				}
			}
			f.reach(f.depth - n)
		}
	}
	return f.deepest, nil
}

// stackFollow follows the stack pointer through the code of a kernel: how far below its value at the
// entry it is now, and how far below it the kernel has reached.
type stackFollow struct {
	depth, deepest int
}

// reach records that the kernel touches the byte n below the pointer it was entered with.
func (f *stackFollow) reach(n int) { f.deepest = max(f.deepest, n) }

// move follows an instruction that moves the pointer: sub and add are the patterns of the two
// forms that change it by an immediate, and call the pattern of a call. The pointer never rises
// above its value at the entry.
func (f *stackFollow) move(ln asmLine, sub, add, call *regexp.Regexp) error {
	if n, ok, err := immediate(sub, ln); err != nil {
		return err
	} else if ok {
		f.depth += n
	}
	if n, ok, err := immediate(add, ln); err != nil {
		return err
	} else if ok {
		f.depth -= n
	}
	f.depth = max(f.depth, 0)
	f.reach(f.depth)
	if call.MatchString(ln.low) {
		// A call leaves the address it returns to below the pointer.
		f.reach(f.depth + 8)
	}
	return nil
}

// asmLine is one instruction line of a listing: its text without the label in front of it, and the
// same text in lower case, which the patterns of the stack follow match.
type asmLine struct {
	text, low string
}

// asmLines returns the instruction lines of code. Blank lines, comments and directives are left
// out, and a label on a line of its own introduces the instruction that follows it.
func asmLines(code string) []asmLine {
	var lines []asmLine
	for _, line := range strings.Split(code, "\n") {
		l := strings.TrimSpace(line)
		if l == "" || strings.HasPrefix(l, "//") || strings.HasPrefix(l, "#") || strings.HasPrefix(l, ".") {
			continue
		}
		if i := strings.IndexByte(l, ':'); i >= 0 && !strings.ContainsAny(l[:i], " \t") {
			l = strings.TrimSpace(l[i+1:])
			if l == "" {
				continue
			}
		}
		lines = append(lines, asmLine{text: l, low: strings.ToLower(l)})
	}
	return lines
}

// immediate reads the amount of an instruction matched by re, which holds one number. ok is false
// when re does not match the line.
func immediate(re *regexp.Regexp, ln asmLine) (n int, ok bool, err error) {
	m := re.FindStringSubmatch(ln.low)
	if m == nil {
		return 0, false, nil
	}
	n, err = num(m[1])
	if err != nil {
		return 0, false, fmt.Errorf("bad %s: %s", re.String(), ln.text)
	}
	return n, true, nil
}

// num reads an assembly integer, decimal or hexadecimal.
func num(s string) (int, error) {
	n, err := strconv.ParseInt(strings.TrimPrefix(s, "$"), 0, 64)
	return int(n), err
}
