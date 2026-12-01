// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

package main

import (
	"strings"
	"testing"
)

// listing is a small piece of what llc writes: two functions, a branch of the kernel to its own
// label, a call of a second function of the same file, and a constant pool entry the kernel reads.
const listing = `	.text
	.globl	mulGFNI_4x4_64_test
	.type	mulGFNI_4x4_64_test,@function
mulGFNI_4x4_64_test:
	.cfi_startproc
	shr	r8, 6
	je	.LBB1_3
	mov	rax, qword ptr [rip + .LCPI0_0]
	.p2align	4
.LBB1_2:
	vmovdqu64	zmm1, zmmword ptr [rdi + rcx]
	add	rcx, 64
	dec	r8
	jne	.LBB1_2
	call	inner
	vzeroupper
	ret
.LBB1_3:
	vzeroupper
	ret
.Lfunc_end0:
	.size	mulGFNI_4x4_64_test, .Lfunc_end0-mulGFNI_4x4_64_test
	.cfi_endproc
	.p2align	4, 0x90
.LCPI0_0:
	.quad	0x123456789abcdef0
	.quad	0xfedcba9876543210
	.globl	inner
	.type	inner,@function
inner:
	.cfi_startproc
	xor	eax, eax
	ret
.Lfunc_end1:
	.cfi_endproc
`

// TestExtract reads the body of the kernel out of a listing and looks at every part of it.
func TestExtract(t *testing.T) {
	body, err := extract(listing, "mulGFNI_4x4_64_test")
	if err != nil {
		t.Fatal(err)
	}
	for _, gone := range []string{
		"mulGFNI_4x4_64_test:", ".LBB", ".LCPI", ".cfi_", ".size", ".globl", ".type",
	} {
		if strings.Contains(body, gone) {
			t.Errorf("the body still holds %s:\n%s", gone, body)
		}
	}
	// The body of the kernel, then the function it calls, then the pool the kernel reads.
	for _, want := range []string{
		"shr\tr8, 6",
		"je\t12f",             // the label of the block the kernel jumps over
		"\t.p2align\t4\n2:\n", // the head of the loop
		"jne\t2b",             // the bottom of the loop, going back to the head
		"call\t22f",           // the call of the function that follows the body
		"[rip + 32f]",         // the constant pool entry, which comes after the code
		"\t.p2align\t4, 0x90\n32:\n\t.quad\t0x123456789abcdef0\n\t.quad\t0xfedcba9876543210\n",
	} {
		if !strings.Contains(body, want) {
			t.Errorf("the body holds no %q:\n%s", want, body)
		}
	}
	// The order of the parts of the body: code, called function, pool.
	code := strings.Index(body, "shr\tr8, 6")
	called := strings.Index(body, "xor\teax, eax")
	pool := strings.Index(body, ".quad\t0x123456789abcdef0")
	if !(code < called && called < pool) {
		t.Errorf("the parts of the body are out of order: code %d, called function %d, pool %d\n%s",
			code, called, pool, body)
	}
}

// TestExtractNoPool reads the body of a function that holds no label and no constant pool, which
// is the shape of the kernel of this package: the code alone, with nothing to name.
func TestExtractNoPool(t *testing.T) {
	body, err := extract(listing, "inner")
	if err != nil {
		t.Fatal(err)
	}
	if want := "\txor\teax, eax\n\tret\n"; body != want {
		t.Errorf("the body of the called function: got %q, want %q", body, want)
	}
}

// TestExtractCallsOutOfBody fails a kernel that calls a function the assembly does not hold,
// because the bytes of the kernel cannot reach a loader for it.
func TestExtractCallsOutOfBody(t *testing.T) {
	out := strings.Replace(listing, "call\tinner", "call\tprintf", 1)
	if _, err := extract(out, "mulGFNI_4x4_64_test"); err == nil {
		t.Fatal("a call out of the assembly passed")
	} else if !strings.Contains(err.Error(), "printf") {
		t.Errorf("the failure should name the callee: %v", err)
	}
}

// TestExtractMissingFunction fails a request for a function the listing does not hold.
func TestExtractMissingFunction(t *testing.T) {
	if _, err := extract(listing, "nowhere"); err == nil {
		t.Fatal("a missing function passed")
	}
}

// TestMaxStack follows the stack pointer of a piece of x86-64 code: the push and the sub of the
// pointer move it, a call leaves the address it returns to below it, and a read above it reaches
// less deep. This is what makes the frame of the glue deep enough for the kernel.
func TestMaxStack(t *testing.T) {
	code := "	push	rbx\n" +
		"	sub	rsp, 0x28\n" +
		"	vmovdqu64	zmm0, zmmword ptr [rsp + 0x10]\n" +
		"	call	rax\n" +
		"	add	rsp, 0x28\n" +
		"	pop	rbx\n" +
		"	ret\n"
	depth, err := maxStackAmd64(code)
	if err != nil {
		t.Fatal(err)
	}
	// The deepest byte is the address a call leaves below the pointer: 8 of the push, 0x28 of
	// the sub of the pointer, and 8 more for the return address.
	if want := 8 + 0x28 + 8; depth != want {
		t.Errorf("the depth of the stack the code reaches: got %#x, want %#x", depth, want)
	}
}
