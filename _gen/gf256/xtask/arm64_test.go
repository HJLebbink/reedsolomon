// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package main

import (
	"strings"
	"testing"
)

// armListing is the prologue, the body and the epilogue of a kernel of the arm64 target that spills
// two callee-saved registers and the vector registers it has no room for: the pre-index store of the
// prologue opens the frame, the reads and writes of the body work it, and the post-index load of the
// epilogue gives the space back.
const armListing = `
	stp	x29, x30, [sp, #-0x40]!
	str	q8, [sp, #0x10]
	str	q9, [sp, #0x20]
	mov	x29, #1
	ldr	q8, [sp, #0x10]
	ldr	q9, [sp, #0x20]
	ldp	x29, x30, [sp], #0x40
	ret
`

// TestMaxStackARM64 follows the stack pointer of arm64 code. The pre-index store of the prologue
// opens a frame of 0x40 below the pointer the kernel is entered with, the writes of the body reach
// into it, and the post-index load of the epilogue gives it back: the deepest byte is the bottom of
// that frame, read as the pair of vector registers a store pair leaves there.
func TestMaxStackARM64(t *testing.T) {
	depth, err := maxStackARM64(armListing)
	if err != nil {
		t.Fatal(err)
	}
	// The frame of 0x40 = 64 bytes, with a store pair of two vectors reaching above the address
	// the displacement names: the deepest access is the pair at the bottom of the frame.
	if want := 64 + 2*stackAccess; depth != want {
		t.Errorf("the depth of the stack the code reaches: got %#x, want %#x", depth, want)
	}
}

// TestMaxStackARM64Forms reads every shape with which an arm64 kernel reaches its own stack: the
// pointer moves with a pre-index write, a post-index read and sub and add of the pointer, and a
// displacement names an address above it. The depth of each is the deepest byte of the code, named
// in the comment of the case.
func TestMaxStackARM64Forms(t *testing.T) {
	for _, tt := range []struct {
		name string
		code string
		want int
	}{
		{
			// The pointer goes down by the negative immediate and the store lands on it.
			name: "pre-index store pair",
			code: "	stp	q0, q1, [sp, #-0x20]!\n	ret\n",
			want: 0x20 + 2*stackAccess,
		},
		{
			// The pointer comes back up by the immediate and nothing is left below it.
			name: "post-index load pair",
			code: "	stp	q0, q1, [sp, #-0x20]!\n	ldp	q0, q1, [sp], #0x20\n	ret\n",
			want: 0x20 + 2*stackAccess,
		},
		{
			// The frame of the kernel itself, with the write of one vector at its bottom.
			name: "sub of the pointer",
			code: "	sub	sp, sp, #0x130\n	stp	q0, q1, [sp, #0xc0]\n	add	sp, sp, #0x130\n	ret\n",
			want: 0x130,
		},
		{
			// A call leaves the address it returns to below the pointer.
			name: "call",
			code: "	sub	x29, sp, #0x10\n	bl	helper\n	ret\n",
			want: 8,
		},
		{
			// The label of the loop introduces its instruction, which moves the pointer.
			name: "label before the instruction",
			code: "2:\n	sub	sp, sp, #0x10\n	b	2b\n",
			want: 0x10,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			depth, err := maxStackARM64(tt.code)
			if err != nil {
				t.Fatal(err)
			}
			if depth != tt.want {
				t.Errorf("got %#x, want %#x", depth, tt.want)
			}
		})
	}
}

// insnsOf returns the instructions of code, the way the disassembler of the target returns them.
func insnsOf(code string) []insn {
	var out []insn
	for _, l := range strings.Split(code, "\n") {
		l = strings.TrimSpace(l)
		if l == "" {
			continue
		}
		out = append(out, insn{text: strings.Join(strings.Fields(l), " ")})
	}
	return out
}

// TestCheckAAPCS runs the check over the pieces of arm64 code each of which breaks one of its rules,
// and over the code that breaks none of them. A kernel runs with the registers of its caller intact,
// because the glue that calls it is plain Go and saves nothing, and a signal can arrive while it
// runs, so the registers of the Go runtime and those the Arm procedure call standard saves must be
// the same on both sides of the kernel.
func TestCheckAAPCS(t *testing.T) {
	for _, tt := range []struct {
		name string
		code string
		want string // the register the failure names, empty for a kernel that passes
	}{
		{
			name: "clean",
			code: armListing,
		},
		{
			// The kernel of a goroutine runs with g in R28, which a signal handler reads.
			name: "writes g",
			code: "	add	x28, x0, #1\n	ret\n",
			want: "x28",
		},
		{
			// The platform register of the ABI, which the allocator is told away from but
			// which the kernel may still reach for.
			name: "writes the platform register",
			code: "	mov	x18, x0\n	ret\n",
			want: "x18",
		},
		{
			// R27 and R26 belong to the Go runtime.
			name: "writes a register of the runtime",
			code: "	mov	x27, x0\n	mov	x26, x1\n	ret\n",
			want: "x27",
		},
		{
			// A callee-saved register of the convention, with no store and no load of it.
			name: "writes a callee-saved register",
			code: "	mov	x19, x0\n	ret\n",
			want: "x19",
		},
		{
			// The frame record of the call of the glue, saved by the prologue and put back by
			// the epilogue, is the restore the check asks for.
			name: "saves and restores the frame record",
			code: "	stp	x29, x30, [sp, #-16]!\n	ldp	x29, x30, [sp], #16\n	ret\n",
		},
		{
			// A register saved without ever being loaded back is a register lost.
			name: "saves without restoring",
			code: "	mov	x20, x0\n	str	x20, [sp, #0x10]\n	ret\n",
			want: "x20",
		},
		{
			// The vector registers are all caller saved: a kernel of 32 of them is fine.
			name: "writes the vector registers",
			code: "	ldr	q29, [x0]\n	ldr	q30, [x1]\n	ldr	q31, [x2]\n	eor3	v31.16b, v31.16b, v30.16b, v29.16b\n	ret\n",
		},
		{
			// A comparison names its registers and writes none of them.
			name: "compares",
			code: "	cmp	x19, x20\n	b.ne	2b\n	ret\n",
		},
		{
			// A store names its registers and writes memory, not registers.
			name: "stores",
			code: "	stp	x19, x20, [x1]\n	stp	q0, q1, [sp, #-0x20]!\n	ret\n",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := checkAAPCS(insnsOf(tt.code))
			if tt.want == "" {
				if err != nil {
					t.Fatalf("a kernel that follows the rules failed: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("the kernel that writes %s passed", tt.want)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("the failure does not name %s: %v", tt.want, err)
			}
		})
	}
}

// TestWrittenARM64 reads the registers an instruction writes, which is what the check of the
// registers works from. The instructions that name registers and write none of them are the ones a
// plain reading of the first operand would get wrong.
func TestWrittenARM64(t *testing.T) {
	for _, tt := range []struct {
		text string
		want []string
	}{
		{text: "mov x19, x0", want: []string{"x19"}},
		{text: "ldp x29, x30, [sp], #16", want: []string{"x29", "x30"}},
		{text: "add w2, w3, #1", want: []string{"w2"}},
		{text: "str x29, [sp, #0x40]", want: nil},
		{text: "stp q0, q1, [x1]", want: nil},
		{text: "cmp x8, x9", want: nil},
		{text: "b.ne 2b", want: nil},
		{text: "cbz x8, 0x258", want: nil},
		{text: "tbz w0, #3, 0x20", want: nil},
		{text: "ret", want: nil},
		{text: "blr x9", want: nil},
		{text: "tst x0, #1", want: nil},
		{text: "prfm pldl1keep, [x0]", want: nil},
		// A store exclusive writes its status, and some instructions that start with b are
		// not branches.
		{text: "stxr w18, x0, [x1]", want: []string{"w18"}},
		{text: "stlxp w26, x0, x1, [x2]", want: []string{"w26"}},
		{text: "ldxp x0, x1, [x2]", want: []string{"x0", "x1"}},
		{text: "bic x28, x0, x1", want: []string{"x28"}},
		{text: "bfi w18, w0, #3, #4", want: []string{"w18"}},
		{text: "bl 0x40", want: nil},
		// A vector register names no register the check of the registers asks about: they are
		// all caller saved, and only the general ones carry the numbers of the convention.
		{text: "ldr q8, [sp, #0x10]", want: nil},
		{text: "eor3 v17.16b, v17.16b, v21.16b, v18.16b", want: nil},
	} {
		got := writtenARM64(tt.text)
		if strings.Join(got, ",") != strings.Join(tt.want, ",") {
			t.Errorf("%s: got %v, want %v", tt.text, got, tt.want)
		}
	}
}
