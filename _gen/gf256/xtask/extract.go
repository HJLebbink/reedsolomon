// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

// The body extraction: what llc writes becomes one function body followed by the constant pool it
// reads. The functions of the kernel's own assembly that it calls follow the body, so a call stays
// inside the bytes, and anything else fails the run.

package main

import (
	"fmt"
	"slices"
	"strings"
)

// pool is a constant pool entry: the alignment directive in front of it and its data lines.
type pool struct {
	align string
	data  []string
}

// label is a label of the listing: the number it becomes, and the line of the body it sits on.
type label struct {
	n    int
	line int
}

// extract returns the body of the function name in asm, followed by the constant pool it reads.
// Each label of llc becomes a numeric local label, so the text defines no name of its own and can
// be copied as bytes. The functions of the same assembly that the kernel calls come after its own
// body, under a numeric label its calls name; a call to anything else is an error.
func extract(asm, name string) (string, error) {
	pools := map[string]*pool{}
	functions := map[string][]string{}
	var align, curPool, inside string
	for _, line := range strings.Split(asm, "\n") {
		directive := strings.TrimLeft(line, " \t")
		switch {
		case inside != "":
			switch {
			case strings.HasPrefix(line, ".Lfunc_end"):
				inside = ""
			case directive != "" && !strings.HasPrefix(directive, ".cfi_"):
				functions[inside] = append(functions[inside], line)
			}
		case function(line) != "":
			f := function(line)
			functions[f] = []string{line}
			inside = f
		case definition(line, ".LCPI") != "":
			pools[definition(line, ".LCPI")] = &pool{align: align}
			curPool = definition(line, ".LCPI")
		case strings.HasPrefix(directive, ".p2align"):
			align = line
			curPool = ""
		case curPool != "" && isData(directive):
			p := pools[curPool]
			p.data = append(p.data, line)
		case directive != "":
			curPool = ""
		}
	}
	if _, ok := functions[name]; !ok {
		return "", fmt.Errorf("no function %s", name)
	}

	// The kernel and the functions it calls, in the order of their first call.
	order := []string{name}
	for k := 0; k < len(order); k++ {
		for _, line := range functions[order[k]] {
			f := callee(line)
			if f == "" {
				continue
			}
			if _, ok := functions[f]; !ok {
				return "", fmt.Errorf("%s calls out of its body: %s", order[k], strings.TrimSpace(line))
			}
			if !slices.Contains(order, f) {
				order = append(order, f)
			}
		}
	}

	// The lines of the body, without the kernel's own label, and each label's number and the
	// index of the line where it lies.
	var lines []string
	labels := map[string]label{}
	nLabels := 0
	for k, f := range order {
		for j, line := range functions[f] {
			if k == 0 && j == 0 {
				continue
			}
			if l := definition(line, ".LBB"); l != "" {
				nLabels++
				labels[l] = label{n: 10*nLabels - 8, line: len(lines)}
			} else if j == 0 {
				nLabels++
				labels[f] = label{n: 10*nLabels - 8, line: len(lines)}
			}
			lines = append(lines, line)
		}
	}

	var b strings.Builder
	var used []string
	for i, line := range lines {
		if l := definition(line, ".LBB"); l != "" {
			fmt.Fprintf(&b, "%d:\n", labels[l].n)
			continue
		}
		if f := function(line); f != "" {
			fmt.Fprintf(&b, "\t.p2align\t4\n%d:\n", labels[f].n)
			continue
		}
		if f := callee(line); f != "" {
			at := strings.LastIndex(line, f)
			fmt.Fprintf(&b, "%s%d%s\n", line[:at], labels[f].n, dir(labels[f].line, i))
			continue
		}
		rest := line
		for {
			at, n, ok := reference(rest)
			if !ok {
				break
			}
			lab := rest[at : at+n]
			l, ok := labels[lab]
			if !ok {
				if _, seen := pools[lab]; !seen {
					return "", fmt.Errorf("%s refers to %s, defined elsewhere", name, lab)
				}
				// A pool entry gets its number at its first use and comes after every line.
				nLabels++
				l = label{n: 10*nLabels - 8, line: len(lines)}
				labels[lab] = l
				used = append(used, lab)
			}
			b.WriteString(rest[:at])
			fmt.Fprintf(&b, "%d%s", l.n, dir(l.line, i))
			rest = rest[at+n:]
		}
		b.WriteString(rest)
		b.WriteString("\n")
	}
	for _, lab := range used {
		p := pools[lab]
		// A pool without data has data directives this file does not know; the body would read
		// whatever follows it.
		if len(p.data) == 0 {
			return "", fmt.Errorf("%s: constant pool %s has no data this tool knows", name, lab)
		}
		if p.align != "" {
			b.WriteString(p.align)
			b.WriteString("\n")
		}
		fmt.Fprintf(&b, "%d:\n", labels[lab].n)
		for _, d := range p.data {
			b.WriteString(d)
			b.WriteString("\n")
		}
	}
	return b.String(), nil
}

// dir returns the suffix of a reference to a label defined at line def from the line at i.
func dir(def, i int) string {
	if def > i {
		return "f"
	}
	return "b"
}

// function returns the function that line starts: a name and a colon at the start of the line,
// which is not a label of llc's own.
func function(line string) string {
	name, ok := strings.CutSuffix(line, ":")
	if !ok || strings.HasPrefix(name, ".L") || name == "" {
		return ""
	}
	for _, c := range []byte(name) {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '.' || c == '$') {
			return ""
		}
	}
	return name
}

// callee returns the function that line calls or jumps to: the target of a call or branch that
// is not a label of llc's own, without the of a call through the PLT.
func callee(line string) string {
	words := strings.Fields(line)
	if len(words) == 0 {
		return ""
	}
	mnemonic := words[0]
	branch := mnemonic == "call" || mnemonic == "callq" || mnemonic == "bl" || mnemonic == "blr" ||
		mnemonic == "b" || strings.HasPrefix(mnemonic, "j") || strings.HasPrefix(mnemonic, "b.")
	if !branch {
		return ""
	}
	target := words[len(words)-1]
	target = strings.TrimSuffix(target, "@PLT")
	if strings.HasPrefix(target, ".L") {
		return ""
	}
	return target
}

// definition returns the label that line defines, when it starts with prefix, digits and a colon.
func definition(line, prefix string) string {
	n := labelLen(line, prefix)
	if n == 0 || !strings.HasPrefix(line[n:], ":") {
		return ""
	}
	return line[:n]
}

// labelLen returns the length of the label at the start of s: prefix and then digits or
// underscores.
func labelLen(s, prefix string) int {
	rest, ok := strings.CutPrefix(s, prefix)
	if !ok {
		return 0
	}
	n := 0
	for n < len(rest) {
		c := rest[n]
		if !(c >= '0' && c <= '9' || c == '_') {
			break
		}
		n++
	}
	if n == 0 {
		return 0
	}
	return len(prefix) + n
}

// reference returns the offset and length of the first label of a body that s refers to.
func reference(s string) (int, int, bool) {
	for at := 0; ; {
		i := strings.Index(s[at:], ".L")
		if i < 0 {
			return 0, 0, false
		}
		i += at
		if n := labelLen(s[i:], ".LBB"); n > 0 {
			return i, n, true
		}
		if n := labelLen(s[i:], ".LCPI"); n > 0 {
			return i, n, true
		}
		at = i + 2
	}
}

// isData reports whether a line, without its indentation, holds constant pool data.
func isData(directive string) bool {
	for _, d := range []string{".quad", ".long", ".word", ".short", ".hword", ".byte", ".zero", ".space"} {
		if rest, ok := strings.CutPrefix(directive, d); ok && (strings.HasPrefix(rest, " ") || strings.HasPrefix(rest, "\t")) {
			return true
		}
	}
	return false
}
