// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The arm64 side of the lowering: the glue of the Arm procedure call standard, the follow of the
// stack pointer through a kernel of that target, and the rules the kernel follows for the registers
// Go keeps to itself.

package main

import (
	"fmt"
	"regexp"
	"slices"
	"strings"
)

// arm64Glue returns the body of the glue function of k, which follows the Arm procedure call
// standard: the arguments go into R0 to R4, and the call leaves the kernel the return address the
// kernel's own ret reads, which the kernel saves and puts back in its own frame. The kernel opens a
// frame of its own below the pointer it is entered with, so the glue moves the pointer spare bytes up
// into the frame the TEXT line declares before the call and back down after it; see framePlan. Go
// keeps the stack pointer a multiple of 16 across a call and spare is a multiple of 16, so the
// pointer the kernel is entered with is aligned as its pre-index stores need it.
func (t *target) arm64Glue(k *kernel, spare int) string {
	var b strings.Builder
	for i, a := range kernelArgs {
		fmt.Fprintf(&b, "\tMOVD\t%s+%d(FP), %s\n", a.name, a.off, t.regs[i])
	}
	if spare > 0 {
		fmt.Fprintf(&b, "\tADD\t$%d, RSP\n", spare)
	}
	fmt.Fprintf(&b, "\tCALL\t·%sKernel(SB)\n", k.name)
	if spare > 0 {
		fmt.Fprintf(&b, "\tSUB\t$%d, RSP\n", spare)
	}
	b.WriteString("\tRET\n")
	return b.String()
}

// maxStack returns the deepest byte of the stack the kernel reaches below the stack pointer it is
// entered with, which is what the frame of the glue must hold.
func (t *target) maxStack(code string) (int, error) {
	if t.arm() {
		return maxStackARM64(code)
	}
	return maxStackAmd64(code)
}

// checkRegisters fails when the kernel writes a register its target must leave alone, or changes a
// register it promised to put back.
func (t *target) checkRegisters(insns []insn) error {
	if t.arm() {
		return checkAAPCS(insns)
	}
	return checkRegisters(insns, reservedAmd64)
}

// The shapes with which an arm64 kernel moves or reaches its own stack. A pre-index write moves the
// pointer down by the negative immediate it names and works the space it skipped, a post-index read
// gives that space back, and a displacement names an address above the pointer, growing up towards
// the entry. The pointer of aarch64 is sp, written with and without the x that names it a 64-bit
// register.
var (
	rePreIndex  = regexp.MustCompile(`\[\s*(?:x)?sp\s*,\s*#(-?)(0x[0-9a-f]+|[0-9]+)\]!`)
	rePostIndex = regexp.MustCompile(`\[\s*(?:x)?sp\s*\]\s*,\s*#(-?)(0x[0-9a-f]+|[0-9]+)`)
	reSpDisp    = regexp.MustCompile(`\[\s*(?:x)?sp\s*(?:,\s*#(-?)(0x[0-9a-f]+|[0-9]+))?\s*\]`)
	reSubSp     = regexp.MustCompile(`^\s*sub\s+(?:x)?sp\s*,\s*(?:x)?sp\s*,\s*#(0x[0-9a-f]+|[0-9]+)`)
	reAddSp     = regexp.MustCompile(`^\s*add\s+(?:x)?sp\s*,\s*(?:x)?sp\s*,\s*#(0x[0-9a-f]+|[0-9]+)`)
	reBl        = regexp.MustCompile(`^\s*(?:bl|blr)\b`)
)

// stackAccess is the number of bytes an access of the stack is read as being wide: the widest thing a
// kernel moves there is one data vector; the pair of a store pair is two of them. The follow reads an
// access by the address it names, and an access of that width reaches that many bytes above it.
const stackAccess = 16

// maxStackARM64 returns the deepest byte of the stack the arm64 code reaches below the stack pointer
// it is entered with, the way maxStackAmd64 does for x86-64. Every access of the stack is read as
// stackAccess bytes wide, because a store of one data vector reaches past the address it names.
func maxStackARM64(code string) (int, error) {
	depth, max := 0, 0
	reach := func(n int) {
		if n > max {
			max = n
		}
	}
	// signed reads the amount of an immediate whose first group may have caught a minus.
	signed := func(m []string) (int, error) {
		n, err := num(m[2])
		if err != nil {
			return 0, err
		}
		if m[1] == "-" {
			n = -n
		}
		return n, nil
	}
	for _, ln := range asmLines(code) {
		l, low := ln.text, ln.low
		if m := rePreIndex.FindStringSubmatch(low); m != nil {
			// The instruction moves the pointer by the immediate it names and works the stack
			// that is left below it. The immediate of a store is negative: the pointer grows
			// towards 0, so a negative immediate takes it down and the depth goes up.
			n, err := signed(m)
			if err != nil {
				return 0, fmt.Errorf("bad pre-index write: %s", l)
			}
			depth -= n
			reach(depth + widthOf(low))
			continue
		}
		if m := rePostIndex.FindStringSubmatch(low); m != nil {
			n, err := signed(m)
			if err != nil {
				return 0, fmt.Errorf("bad post-index read: %s", l)
			}
			depth -= n
			if depth < 0 {
				depth = 0
			}
			reach(depth + widthOf(low))
			continue
		}
		// The instruction may move the pointer itself, and then works the stack that is left
		// below it.
		if n, ok, err := immediate(reSubSp, ln); err != nil {
			return 0, err
		} else if ok {
			depth += n
		}
		if n, ok, err := immediate(reAddSp, ln); err != nil {
			return 0, err
		} else if ok {
			depth -= n
		}
		if depth < 0 {
			depth = 0
		}
		reach(depth)
		if reBl.MatchString(low) {
			// A call leaves the address it returns to below the pointer.
			reach(depth + 8)
		}
		// The accesses the instruction makes of its own stack. A displacement names an address
		// above the pointer, so the deepest byte of an access of it is that address.
		for _, m := range reSpDisp.FindAllStringSubmatch(low, -1) {
			n := 0
			if m[2] != "" {
				v, err := signed(m)
				if err != nil {
					return 0, fmt.Errorf("bad displacement: %s", l)
				}
				n = v
			}
			reach(depth - n + widthOf(low))
		}
	}
	return max, nil
}

// widthOf returns the number of bytes an instruction of the stack reaches above the address it
// names: a pair of a store pair or a load pair is two data vectors, anything else one.
func widthOf(low string) int {
	if strings.HasPrefix(low, "stp") || strings.HasPrefix(low, "ldp") {
		return 2 * stackAccess
	}
	return stackAccess
}

// goReservedARM64 are the numbers of the general registers the Go runtime keeps to itself on arm64:
// R18 is the platform register, R26 to R28 belong to the runtime, with R28 holding g, and R29 and
// R30 are the frame pointer and the link register. A kernel may change one of them only by putting
// it back before it returns.
var goReservedARM64 = []string{"18", "26", "27", "28", "29", "30"}

// calleeSavedARM64 are the numbers of the registers of the Arm procedure call standard that a kernel
// may only change by putting them back before it returns.
var calleeSavedARM64 = []string{"19", "20", "21", "22", "23", "24", "25", "26", "27", "28"}

// reWritesG matches the register of the Go runtime that a signal handler reads, in any of the
// forms objdump writes a general register in.
var reWritesG = regexp.MustCompile(`\b[wx]28\b`)

// reRegARM64 reads the number of a general register an operand names.
var reRegARM64 = regexp.MustCompile(`^([wx])([0-9]{1,2})$`)

// checkAAPCS fails when a kernel of the arm64 target touches the register that holds g, which a
// signal handler reads while the kernel runs, or when it changes a register of the Go runtime or of
// the Arm procedure call standard that it does not put back before it returns. A kernel gets its
// frame record from the call of its glue, so the store of R29 and R30 of its prologue is the save
// the check asks for and the load of its epilogue puts them back.
func checkAAPCS(insns []insn) error {
	for _, in := range insns {
		if reWritesG.MatchString(strings.ToLower(in.text)) {
			return fmt.Errorf("the kernel writes the register R28, which holds g for the Go runtime: %s", in.text)
		}
	}
	for _, in := range insns {
		for _, reg := range writtenARM64(in.text) {
			m := reRegARM64.FindStringSubmatch(reg)
			if m == nil {
				continue
			}
			n := m[2]
			if !keptARM64(n) {
				continue
			}
			saved, loaded := false, false
			for _, other := range insns {
				t := strings.ToLower(other.text)
				if !mentionsARM64(t, n) {
					continue
				}
				switch {
				case strings.HasPrefix(t, "st"):
					saved = true
				case strings.HasPrefix(t, "ld"):
					loaded = true
				}
			}
			if !saved || !loaded {
				return fmt.Errorf("the kernel changes x%s without restoring it (saved %v, loaded %v): %s",
					n, saved, loaded, in.text)
			}
		}
	}
	return nil
}

// keptARM64 reports whether the number is one of the registers a kernel may only change by putting
// it back: those of the Go runtime and those the Arm procedure call standard saves.
func keptARM64(n string) bool {
	return slices.Contains(goReservedARM64, n) || slices.Contains(calleeSavedARM64, n)
}

// mentionsARM64 reports whether the text of an instruction names general register n. The x and the
// w are the two widths objdump writes a general register in, and the word boundary keeps x1 from
// reading x18.
func mentionsARM64(text, n string) bool {
	return strings.Contains(text, "x"+n+" ") || strings.Contains(text, "x"+n+",") ||
		strings.Contains(text, "x"+n+"]") || strings.Contains(text, "x"+n+"!") ||
		strings.Contains(text, "w"+n+" ") || strings.Contains(text, "w"+n+",") ||
		strings.Contains(text, "w"+n+"]") || strings.Contains(text, "w"+n+"!")
}

// writtenARM64 returns the registers an instruction of a kernel writes. That is its first operand,
// and for the load of a pair also its second, except for the instructions that read their operands
// and write no register: the stores, the comparisons, the branches and the prefetches. A store
// exclusive writes its status into its first operand, so it counts as a write of that register.
func writtenARM64(text string) []string {
	fields := strings.SplitN(text, " ", 2)
	if len(fields) < 2 {
		return nil
	}
	mnemonic := strings.ToLower(fields[0])
	exclusive := strings.HasPrefix(mnemonic, "stx") || strings.HasPrefix(mnemonic, "stlx")
	switch {
	case exclusive:
	case strings.HasPrefix(mnemonic, "st"),
		strings.HasPrefix(mnemonic, "cmp"), strings.HasPrefix(mnemonic, "cmn"),
		strings.HasPrefix(mnemonic, "fcmp"), strings.HasPrefix(mnemonic, "tst"),
		strings.HasPrefix(mnemonic, "prfm"), branchARM64(mnemonic),
		mnemonic == "svc", mnemonic == "brk", mnemonic == "msr",
		mnemonic == "dmb", mnemonic == "dsb", mnemonic == "isb", mnemonic == "nop":
		return nil
	}
	ops := splitOperands(fields[1])
	n := 1
	if strings.HasPrefix(mnemonic, "ldp") || strings.HasPrefix(mnemonic, "ldnp") ||
		strings.HasPrefix(mnemonic, "ldxp") || strings.HasPrefix(mnemonic, "ldaxp") {
		n = 2
	}
	var regs []string
	for _, op := range ops[:min(n, len(ops))] {
		op = strings.TrimSpace(op)
		if reRegARM64.MatchString(op) {
			regs = append(regs, op)
		}
	}
	return regs
}

// branchARM64 reports whether mnemonic is a branch, which writes no register it names. The
// branch with link writes x30, which the check of the restored registers covers. Other
// instructions that start with b, such as bic, bfi and bsl, do write their first operand.
func branchARM64(mnemonic string) bool {
	switch mnemonic {
	case "b", "bl", "br", "blr", "ret", "bti", "cbz", "cbnz", "tbz", "tbnz":
		return true
	}
	return strings.HasPrefix(mnemonic, "b.") || strings.HasPrefix(mnemonic, "bc.")
}
