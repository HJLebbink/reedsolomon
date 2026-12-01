// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package main

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestTextBytes walks an object file of each kind past the check that keeps a kernel free of
// relocations: one that needs none, which the tool copies as bytes, and one that reaches outside
// its own bytes, which it cannot.
func TestTextBytes(t *testing.T) {
	text := []byte{0x90, 0xf4, 0x48, 0x8b, 0x04, 0x25, 0x00, 0x00}
	clean := writeELF(t, []elfSection{
		{name: ".text", data: text},
	})
	bs, codeLen, err := textBytes(clean)
	if err != nil {
		t.Fatalf("an object without relocations failed the check: %v", err)
	}
	if !bytes.Equal(bs, text) {
		t.Errorf("the bytes of .text: got %x, want %x", bs, text)
	}
	if codeLen != len(text) {
		t.Errorf("the code of a listing with no constant pool: got %d, want %d", codeLen, len(text))
	}

	withRel := writeELF(t, []elfSection{
		{name: ".text", data: text},
		{name: ".rela.text", kind: 4, data: make([]byte, 24)},
	})
	if _, _, err := textBytes(withRel); err == nil {
		t.Fatal("an object with a relocation passed the check")
	} else if !strings.Contains(err.Error(), ".rela.text") {
		t.Errorf("the failure should name the section: %v", err)
	}
}

// reservedForTest is a nonempty list of registers to hold the check to, which the amd64 list no
// longer provides: every register of that target is free for a kernel of it.
var reservedForTest = []string{"r12", "r12d", "r12w", "r12b"}

// TestCheckRegistersRejected runs a kernel that writes a register of the list past the check of a
// whole disassembly.
func TestCheckRegistersRejected(t *testing.T) {
	insns := []insn{
		{addr: 0, text: "vmovups zmm0, zmmword ptr [rdi]"},
		{addr: 8, text: "mov r12, rax"},
	}
	err := checkRegisters(insns, reservedForTest)
	if err == nil {
		t.Fatal("a kernel writing a register of the list passed the check")
	}
	if !strings.Contains(err.Error(), "r12") || !strings.Contains(err.Error(), "mov r12, rax") {
		t.Errorf("the failure should name the register and the instruction: %v", err)
	}
}

// TestCheckRegistersPassed runs the instructions a kernel may hold past the same check: the stack
// pointer moved, memory written, a comparison, a push, and the registers Go leaves undefined in
// ABI0 code, among them R14, which a kernel of this target writes freely.
func TestCheckRegistersPassed(t *testing.T) {
	insns := []insn{
		{addr: 0, text: "vmovups zmmword ptr [rsi], zmm0"},
		{addr: 16, text: "mov rax, r14"},
		{addr: 24, text: "cmp r14, rax"},
		{addr: 32, text: "push r14"},
		{addr: 40, text: "sub rsp, 0x40"},
		{addr: 48, text: "vgf2p8affineqb zmm1, zmm0, zmm15, 0"},
		{addr: 56, text: "mov r14, rax"},
		{addr: 64, text: "lea r14, qword ptr [rbx + 0x10]"},
		{addr: 72, text: "vmovdqu64 zmm14, zmmword ptr [r14]"},
		{addr: 80, text: "movzx r14b, al"},
		{addr: 88, text: "add rsp, 0x40"},
		{addr: 96, text: "pop r14"},
	}
	if err := checkRegisters(insns, reservedAmd64); err != nil {
		t.Errorf("instructions that write no reserved register failed the check: %v", err)
	}
}

// TestReservedAmd64IsFree checks that the amd64 list keeps no register back for the runtime: R14
// holds g, but an ABI0 kernel may write it, because the runtime restores it on the way back to
// ABIInternal code and reads it from thread-local storage in a signal handler.
func TestReservedAmd64IsFree(t *testing.T) {
	if len(reservedAmd64) != 0 {
		t.Errorf("the amd64 list of reserved registers holds %v, want nothing", reservedAmd64)
	}
	for _, a := range gfni512.attrs {
		if strings.Contains(a, "reserve-r14") {
			t.Errorf("the GFNI target asks llc to keep R14 away from the allocator with %s", a)
		}
	}
}

// TestDestination walks the first operand of the instruction text objdump writes, which is where a
// write of a register shows up.
func TestDestination(t *testing.T) {
	cases := []struct {
		text string
		want string
	}{
		{text: "mov rax, rbx", want: "rax"},
		{text: "mov qword ptr [rsp + 0x10], rax", want: ""},
		{text: "vmovapd zmm1, zmmword ptr [rip + 0x40] {1to8}", want: "zmm1"},
		{text: "xor eax, eax", want: "eax"},
		{text: "pop r14", want: "r14"},
		{text: "push r14", want: ""},
		{text: "cmp rax, rbx", want: ""},
		{text: "ret", want: ""},
		{text: "vzeroupper", want: ""},
		{text: "add [rdi + rcx*8 + 0x20], eax", want: ""},
	}
	for _, c := range cases {
		got, ok := destination(c.text)
		if !ok {
			got = ""
		}
		if got != c.want {
			t.Errorf("%s: got %q, want %q", c.text, got, c.want)
		}
	}
}

// elfSection is one section of the object file a test needs.
type elfSection struct {
	name string
	kind uint32
	data []byte
}

// writeELF writes a 64-bit object file with the sections named and returns its path. The tests of
// the checks on an object file need no LLVM tools with this at hand.
func writeELF(t *testing.T, sections []elfSection) string {
	t.Helper()
	const ehsize, shentsize = 64, 64

	// The string table of the section names, with the empty name first as the format asks.
	shstrtab := []byte{0}
	names := make([]uint32, len(sections))
	for i, s := range sections {
		names[i] = uint32(len(shstrtab))
		shstrtab = append(shstrtab, s.name...)
		shstrtab = append(shstrtab, 0)
	}
	strtabName := uint32(len(shstrtab))
	shstrtab = append(shstrtab, ".shstrtab"...)
	shstrtab = append(shstrtab, 0)

	// The data of every section, then the string table, then the section headers.
	out := make([]byte, ehsize)
	offsets := make([]uint64, len(sections))
	for i, s := range sections {
		offsets[i] = uint64(len(out))
		out = append(out, s.data...)
	}
	strtabOff := uint64(len(out))
	out = append(out, shstrtab...)
	for len(out)%8 != 0 {
		out = append(out, 0)
	}
	shoff := uint64(len(out))

	// The null section at the head of the table holds no name and no data.
	out = append(out, make([]byte, shentsize)...)
	for i, s := range sections {
		kind := s.kind
		if kind == 0 {
			kind = 1 // SHT_PROGBITS
		}
		out = append(out, sectionHeader(names[i], kind, offsets[i], uint64(len(s.data)))...)
	}
	out = append(out, sectionHeader(strtabName, 3, strtabOff, uint64(len(shstrtab)))...) // SHT_STRTAB

	// The header of the file.
	copy(out[:16], []byte{0x7f, 'E', 'L', 'F', 2, 1, 1, 0})
	binary.LittleEndian.PutUint16(out[16:], 1)  // ET_REL
	binary.LittleEndian.PutUint16(out[18:], 62) // EM_X86_64
	binary.LittleEndian.PutUint32(out[20:], 1)  // EV_CURRENT
	binary.LittleEndian.PutUint64(out[40:], shoff)
	binary.LittleEndian.PutUint16(out[52:], ehsize)
	binary.LittleEndian.PutUint16(out[56:], 0) // no program headers
	binary.LittleEndian.PutUint16(out[58:], shentsize)
	binary.LittleEndian.PutUint16(out[60:], uint16(len(sections)+2))
	binary.LittleEndian.PutUint16(out[62:], uint16(len(sections)+1))

	path := filepath.Join(t.TempDir(), "kernel.o")
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// sectionHeader returns the section header of a section of the file.
func sectionHeader(name, kind uint32, off, size uint64) []byte {
	var b [64]byte
	binary.LittleEndian.PutUint32(b[0:], name)
	binary.LittleEndian.PutUint32(b[4:], kind)
	binary.LittleEndian.PutUint64(b[24:], off)
	binary.LittleEndian.PutUint64(b[32:], size)
	binary.LittleEndian.PutUint64(b[48:], 1) // sh_addralign
	return b[:]
}
