# GF(2^8) kernels: avo and MLIR compared

The package holds two sets of GF(2^8) matrix kernels. Both sets write the same bytes from the same
coefficient data. The two sets come from different generators. The package also chooses a kernel
from each set in a different way. The MLIR set adds a new method: the coefficient-bit kernel.

## Terms

- The avo kernels are in `galois_gen_*.s` at the root of the package.
- The MLIR kernels are in `galois_gf256*.s`. `xtask lower` writes these files, as
  [README.md](README.md) describes.
- A shape such as 12x4 means 12 input shards and 4 output shards.
- A table kernel reads its coefficients from an array that the caller passes in. A table kernel
  works for any matrix.
- A coefficient-bit kernel has one fixed matrix built into its code.
- GFNI is a set of x86 instructions that multiply bytes in GF(2^8), the byte arithmetic of
  Reed-Solomon codes.
- NEON and SVE are vector instruction sets of Arm cores. SHA3 is an Arm extension that adds `eor3`.
- A binary XOR combines two values: `a XOR b`. A ternary XOR combines three: `a XOR b XOR c`.
  `vpternlogq` on AVX-512 and `eor3` on Arm cores with SHA3 do a ternary XOR in one instruction.
- MLIR is an intermediate language of the LLVM compiler project.

## How the two methods compute an output

Both methods compute the same sum for each output. The table method multiplies first and then
XORs. The coefficient-bit method XORs first and then multiplies. This section explains both methods
on bits. [Widening bits to lanes](#widening-bits-to-lanes) then shows how a kernel computes many
bits at once.

### On bits

GF(2) is the field of one bit: its values are 0 and 1. In GF(2), add is XOR and multiply is AND. A
coefficient of 1 keeps its input. A coefficient of 0 drops its input. An encode over GF(2) is
therefore XORs only: each output is the XOR of the inputs whose coefficient is 1. With the
coefficients 0, 0, 0, 1, 1, 0, 0, 1 for the inputs d0 to d7:

```
p = d3 XOR d4 XOR d7
```

### Values of 8 bits

The package computes in GF(2^8). GF(2^8) is an extension of GF(2) of degree 8: each value is a
group of 8 bits, b0 to b7. An add XORs the matching bits of two values. A multiply by a fixed
coefficient makes each output bit the XOR of some input bits. A multiply by 2, for example, moves
each bit up one place. The multiply then XORs the old bit 7 into bits 0, 2, 3 and 4. These four
bits are the taps of the polynomial 0x11D:

```
out b0 = in b7
out b1 = in b0
out b2 = in b1 XOR in b7
out b3 = in b2 XOR in b7
out b4 = in b3 XOR in b7
out b5 = in b4
out b6 = in b5
out b7 = in b6
```

Every coefficient has such a pattern, an 8x8 bit matrix. The whole encode is therefore XORs of bits
only: each output bit is the XOR of some input bits.

The rest of this section follows output 0 of the 8x4 shape, with the default coefficients of the
package. The inputs d0 to d7 and the output p0 are values of 8 bits. In the formulas, `*` is the
multiply of GF(2^8).

```
p0 = 0x1A*d0 XOR 0x84*d1 XOR 0xBA*d2 XOR 0x33*d3 XOR 0xE7*d4 XOR 0x10*d5 XOR 0xC6*d6 XOR 0x27*d7
```

The other three outputs use other coefficients in the same way.

### Table method: multiply, then XOR

1. The kernel multiplies each input by its coefficient. The pattern of the coefficient turns the 8
   bits of the input into the 8 bits of the product. Output 0 takes 8 multiplies.
2. The kernel XORs the 8 products together, bit by bit. Output 0 takes 7 XORs.

The 4 outputs take 32 multiplies and 28 XORs: one multiply per input and output.

### Coefficient-bit method: XOR, then multiply

The coefficient-bit method turns the encode over GF(2^8) into 8 encodes over GF(2), one per bit of
the coefficients. Horner's rule then combines the 8 results into the output. The example writes
each coefficient in powers of 2. A kernel can also use the powers of another value, called beta.
[What beta does](#what-beta-does) explains this choice.

1. **Split each coefficient into powers of 2.** The bits 1, 3 and 4 of 0x1A are set. 0x1A is
   therefore `2 XOR 8 XOR 16`. The multiply distributes over XOR:
   `0x1A*d0 = 2*d0 XOR 8*d0 XOR 16*d0`. The bits of all 8 coefficients:

   ```
   input   coefficient   bits set
   d0      0x1A          1, 3, 4
   d1      0x84          2, 7
   d2      0xBA          1, 3, 4, 5, 7
   d3      0x33          0, 1, 4, 5
   d4      0xE7          0, 1, 2, 5, 6, 7
   d5      0x10          4
   d6      0xC6          1, 2, 6, 7
   d7      0x27          0, 1, 2, 5
   ```

2. **Group the pieces by bit, not by input.** The sum y[k] is the XOR of the inputs whose
   coefficient has bit k set. Each sum is an encode over GF(2), as in [On bits](#on-bits). Bit k
   of the 8-bit coefficient of an input is the GF(2) coefficient of that input. The example in On
   bits is y[0]. A sum XORs only matching bits: bit b of y[k] comes from bit b of the inputs. This
   step does no multiply:

   ```
   y[0] = d3 XOR d4 XOR d7
   y[1] = d0 XOR d2 XOR d3 XOR d4 XOR d6 XOR d7
   y[2] = d1 XOR d4 XOR d6 XOR d7
   y[3] = d0 XOR d2
   y[4] = d0 XOR d2 XOR d3 XOR d5
   y[5] = d2 XOR d3 XOR d4 XOR d7
   y[6] = d4 XOR d6
   y[7] = d1 XOR d2 XOR d4 XOR d6
   ```

3. **Combine the 8 sums into the output.** The output is
   `y[0] XOR 2*y[1] XOR 4*y[2] XOR ... XOR 128*y[7]`. Horner's rule, the usual way to evaluate a
   polynomial, computes this sum with 7 multiplies by 2. Each multiply by 2 is the pattern in
   [Values of 8 bits](#values-of-8-bits):

   ```
   h  = y[7]
   h  = y[6] XOR 2*h
   h  = y[5] XOR 2*h
   h  = y[4] XOR 2*h
   h  = y[3] XOR 2*h
   h  = y[2] XOR 2*h
   h  = y[1] XOR 2*h
   p0 = y[0] XOR 2*h
   ```

Output 0 takes 21 XORs for the 8 sums. Horner's rule adds 7 multiplies and 7 XORs.

### Widening bits to lanes

A CPU does not compute one bit at a time. A kernel widens each bit of the explanation above to a
lane of many bits. The kernels of the package pack the values as bytes:

- One byte holds the 8 bits of one value. A vector register holds 16 to 64 values, one per byte
  position. A kernel computes each byte position on its own.
- XOR works componentwise: each bit position of the inputs gives the same bit position of the
  output. One XOR instruction therefore XORs every bit of a register. The sums of the
  coefficient-bit method run unchanged on whole registers.
- A multiply mixes the bits inside each byte. Bit 2 of a product by 2, for example, needs bits 1
  and 7 of the input. Those two bits sit at different positions of the register. A binary or a
  ternary XOR combines only bits at the same position. The CPU therefore needs another
  instruction for a multiply:
  - With GFNI, one `vgf2p8affineqb` applies the 8x8 bit matrix of a coefficient to every byte.
    `genGFNIMatrix` builds these matrices.
  - With NEON or AVX2, a table kernel splits each byte into two 4-bit halves. The kernel looks up
    each half in a table of 16 products, with `tbl` on NEON and `vpshufb` on AVX2. An XOR of the
    two results gives the product. `genCodeGenMatrix` builds the tables.
  - Without GFNI, a multiply by 2 needs no table. The kernel adds each byte to itself and XORs
    0x1D into the bytes whose top bit was set. These three or four instructions are the move and
    the taps of the pattern in [Values of 8 bits](#values-of-8-bits).

Another packing puts the same bit of many values into one register. Bits 1 and 7 of a value then
sit at the same position of two registers. A multiply by 2 costs only the 3 XORs of the pattern,
between whole registers. The whole encode becomes one network of binary and ternary XORs. The data
must first be rearranged into this packing and back. The package has no kernels of that kind.

### How the two methods compare

- **Multiplies.** The table method does one multiply per input and output: 32 for 8x4 and 48 for
  12x4. The coefficient-bit method does at most 7 multiplies per output, whatever the number of
  inputs: at most 28 for 8x4 and for 12x4.
- **XORs.** The coefficient-bit method needs more XORs. Output 0 above takes 28 XORs, where the
  table method takes 7. More inputs add only XORs. An XOR costs less than a multiply.
- **Sharing.** The outputs of a coefficient-bit kernel can share sums and Horner steps.
  [Sharing between outputs](#sharing-between-outputs) explains how.
- **When the trade pays.** The coefficient-bit method trades multiplies for XORs. The trade pays
  most for shapes with many inputs. For 8x4, a cost model finds a gain only with a better basis
  than the powers of 2, such as beta 38. The package runs no coefficient-bit kernel of 8x4.

The counts below are per data vector of a 12x4 kernel:

| Kernel                    | Multiplies | XOR gates | Reads matrix | Built for                 |
| ------------------------- | ---------- | --------- | ------------ | ------------------------- |
| Table                     | 48         | 44        | yes          | all GFNI and NEON targets |
| Coefficient-bit, beta 2   | 20         | 66        | no           | all six targets           |
| Coefficient-bit, beta 145 | 20         | 39        | no           | AVX-512 GFNI              |

The table kernel and the beta-2 kernel count binary XORs. The beta-145 network comes from the
[search](#how-the-search-finds-smaller-networks). 25 of its 39 XORs are ternary.

## How the generator builds a coefficient-bit kernel

The generator turns the sums and Horner steps of all outputs into one network. Each XOR and each
multiply of the network is a gate. The kernel runs every gate of the network on each data vector.
The subsections below show how the generator keeps the network small.

### Sharing between outputs

The greedy builder of the generator makes the network. The builder shares work between the
outputs in three ways:

- The builder builds each repeated sum once.
- The builder builds each pair of inputs that several sums use once. At each step, the builder
  takes the pair that the most sums use (Paar's method).
- Two outputs share a Horner step when their beta and their sums from that step up are equal.

In 12x4 with beta 2, all four outputs have the same sums y[6] and y[7]. Two pairs of outputs also
share y[5]. The shared Horner steps lower the multiplies from 28 to 20.

### What beta does

Beta is the byte value that each Horner step multiplies by. Beta decides two things: which inputs
go into each sum, and what each multiply costs.

**Beta decides the sums.** The eight powers 1, beta, beta^2 up to beta^7 form a basis of GF(2^8)
over GF(2). Any byte c is the XOR of some of these powers. Eight bits, `a_0` to `a_7`, say which
powers take part:

```
c = a_0 * 1  XOR  a_1 * beta  XOR  a_2 * beta^2  XOR  ...  XOR  a_7 * beta^7
```

With beta 2, the eight powers are 1, 2, 4 up to 128. The bits are then the plain binary digits of c,
as in the [example](#coefficient-bit-method-xor-then-multiply). With beta 38, the eight powers are
0x01, 0x26, 0x60, 0xC1, 0xB9, 0x0F, 0xDF and 0x1A. The same coefficients then get other bits. For
example, 0x1A is beta^7 itself. The input d0 then goes into y[7] only. The bits and sums of output
0 of 8x4 with beta 38:

```
input   coefficient   bits set
d0      0x1A          7
d1      0x84          0, 1, 4, 7
d2      0xBA          0, 2, 3, 7
d3      0x33          1, 5, 7
d4      0xE7          1, 3
d5      0x10          0, 3, 5, 6
d6      0xC6          0, 2, 3, 4, 6
d7      0x27          0, 1

y[0] = d1 XOR d2 XOR d5 XOR d6 XOR d7
y[1] = d1 XOR d3 XOR d4 XOR d7
y[2] = d2 XOR d6
y[3] = d2 XOR d4 XOR d5 XOR d6
y[4] = d1 XOR d6
y[5] = d3 XOR d5
y[6] = d5 XOR d6
y[7] = d0 XOR d1 XOR d2 XOR d3
```

The 8 sums now take 17 XORs, where the sums of beta 2 take 21. Horner's rule keeps its form, with 38
in place of 2: each step computes `h = y[k] XOR 38*h`. The bits decide which inputs go into each sum
y[k]. The sums then decide how many XORs the outputs can share.

Not every byte can be beta. The eight powers of beta must be independent: no XOR of one or more of
these powers gives zero. Each coefficient then has exactly one set of bits. 240 of the 256 bytes
pass this test.

**Beta decides the cost of a multiply.** A CPU with GFNI multiplies by any beta with one
`vgf2p8affineqb`. A CPU without GFNI multiplies cheaply only by 2, as
[Widening bits to lanes](#widening-bits-to-lanes) shows. The kernels of every other beta use
`vgf2p8affineqb`. A CPU without GFNI runs only the kernels of beta 2.

**The generator picks beta per shape.** For each beta, a study built the network with the greedy
builder. The study scored each beta by the gates of that network. `cbitShapes` in `xtask/cbit.go`
lists the betas with the best score. The score is no proof that a beta is best. A smaller network
for another beta could beat the listed beta. Some shapes give each output a beta of its own. 12x4
has two kernels: one of beta 2 for every target, and one of beta 145 for AVX-512 GFNI. On AVX-512
GFNI, the dispatch runs the beta-145 kernel, because that kernel measured fastest.

### How the search finds smaller networks

`xtask search net` looks for a network with fewer gates than the greedy builder makes. The search
writes each network it finds to `nets/`. A file stays there only when its kernels measured faster.
[README.md](README.md) lists the files.

The search differs from the greedy builder in three ways:

- **One problem for all values.** The greedy builder first builds the 8 sums of each output.
  Horner's rule then combines the 8 sums into the output. The search writes every Horner value of
  every output as one XOR of inputs and multiply results. One gate can then serve values of
  different levels and outputs.
- **Two kinds of network.** A ternary network may hold ternary XORs. Ternary networks are for the
  targets that run a ternary XOR as one instruction: AVX-512 and NEON with SHA3. A binary network
  holds binary XORs only, for AVX2, 256-bit GFNI and NEON without SHA3. The greedy builder adds
  binary XORs only.
- **Many tries.** The search runs its own greedy method 200 times. After the first run, the search
  sometimes takes a gate that is not the best. The runs then differ. After each run, the search
  removes 1 to 4 gates at random and builds the network again, 24 times. The search keeps the
  network with the fewest gates.

A seed fixes every random choice. The same seed therefore writes the same file on every machine.
The search writes a file only when its network has fewer gates than the greedy one. `xtask lower`
checks the network against the encode matrix before it builds a kernel from the network.

The search saves instructions, not XOR work. A ternary XOR does the work of two binary XORs. Counted
that way, the 39 gates of beta 145 hold 64 binary XORs, and the greedy network of beta 145 holds 63.
Each ternary XOR is still one instruction. [Measured speed](#measured-speed) gives the effect on a
Xeon.

The search is a heuristic too. The search proves no lower bound. No network of the package is
proven minimal.

### When the package runs a coefficient-bit kernel

The package runs a coefficient-bit kernel only when two conditions hold:

- The encoder uses the default parity matrix of its shape.
- The call passes the encoder's own parity rows.

Every other call of the shape takes the table kernel.

## What is the same

- **Result.** Both sets write the same output bytes. The tests in `galois_gf256_diff_test.go`
  compare Encode and Reconstruct with a byte-by-byte product, for shapes 1x1 to 16x8.
- **Table method.** Both sets compute a table kernel as
  [Table method](#table-method-multiply-then-xor) shows, with the same GFNI matrices and lookup
  tables. Both sets XOR each product into a register per output. Both sets store each output once
  per block.
- **Go signature.** Both sets use `func(matrix, in, out [][]byte, start, n int)`, as in
  `mulGFNI_10x4_64`.
- **Output forms.** One form overwrites the outputs. The other form XORs into the outputs. The name
  of the second form ends in `Xor` in the avo set and in `_xor` in the MLIR set.
- **Fallback.** A call that finds no MLIR kernel runs the avo kernels.
- **Build.** Both sets are committed as generated files. Building the package needs Go only.

## What differs

### How the two sets are built

- **Generator.** On amd64, `_gen/gen.go` writes the avo kernels with the avo library. On arm64,
  `_gen/gen-arm-sve.go` translates the avo AVX2 kernels to SVE. `_gen/gen-arm-neon.go` then
  translates the SVE kernels to NEON. `xtask lower` builds every MLIR kernel from MLIR files and
  compiles the kernels with LLVM.
- **Tools to regenerate.** The avo kernels need Go only. The MLIR kernels also need LLVM 23.1.6 with
  its MLIR tools.
- **Assembly text.** The avo assembly holds readable instructions. The MLIR assembly holds machine
  code bytes, with each instruction as a comment.
- **Instruction order.** The avo generator fixes the order of the instructions. LLVM picks the order
  of the MLIR kernels for a named CPU model, such as `sapphirerapids` or `cortex-x925`.
- **Size.** On amd64, the avo assembly has 136,000 lines, plus 73,000 lines for builds with the
  `nopshufb` tag. On arm64, the avo assembly has 29,000 lines. The MLIR assembly has 47,000 lines
  on amd64 and 85,000 lines on arm64.

### How the two sets run

- **Call from Go.** Go calls an avo kernel directly. Go calls an MLIR kernel through a glue
  function. The glue function loads the Go arguments into the registers of the C calling
  convention. The LLVM code reads its arguments from those registers.
- **Data per loop pass.** An avo kernel moves a fixed 32 or 64 bytes per input on each loop pass.
  An MLIR kernel moves one, two or four vectors per input, chosen per shape.
- **Coefficient loads.** An avo kernel loads as many coefficients into registers as fit before the
  loop. The avo kernel loads the rest inside the loop. An MLIR kernel loads all its coefficients
  either before the loop or inside the loop, chosen per shape.
- **Ternary XOR.** Some avo kernels on amd64 use `vpternlogd`. The avo kernels on arm64 use none.
  In the MLIR kernels, LLVM forms `vpternlogq` on AVX-512 and `eor3` on Arm cores with SHA3. AVX2
  and Arm cores without SHA3 have no such instruction. The MLIR kernels of those CPUs keep binary
  XORs.
- **Last bytes of a call.** The avo kernels leave the bytes after the last whole loop pass to the
  Go byte loop. On AVX-512 GFNI, the MLIR shapes 4x4, 11x4 and 12x4 have a masked kernel that
  writes those bytes. The other MLIR kernels leave those bytes to the Go byte loop.

### What the two sets cover

- **Methods.** The avo set has table kernels only. The MLIR set has table kernels and
  coefficient-bit kernels.
- **Inputs per call.** An avo kernel takes up to 10 inputs. A call with more inputs runs the avo
  kernels on groups of 10 inputs. Each group after the first XORs into the outputs. An MLIR kernel
  takes up to 13 inputs in one call on amd64, and up to 14 on arm64.
- **Shapes.** The avo set has every shape up to 10x10 on amd64. On arm64 the avo set has only 10x1
  to 10x10. There, a call with fewer than 10 inputs gets zero coefficients for the rest and does
  the work of 10 inputs. The MLIR set has 14 shapes on amd64 and 45 on arm64. The Limits section
  of [README.md](README.md) lists these shapes. A call of any other shape runs the avo kernels.
- **Kernel choice.** The package picks an avo kernel by the count of inputs and outputs of the
  call. The package picks an MLIR kernel from a dispatch table per CPU, by shape and output form.
  Each MLIR shape has the variant that measured fastest.
- **CPUs without AVX-512 GFNI.** Each of these CPUs gets its own MLIR kernels:
  - AVX-512 without GFNI: the avo set runs its AVX2 table kernels. The MLIR set has a
    coefficient-bit kernel for 12x4.
  - AVX2 only: the avo set runs its AVX2 table kernels. The MLIR set has a coefficient-bit kernel
    for 12x4, with beta 2, and no table kernels.
  - GFNI on 256-bit registers only: the avo set runs its 256-bit GFNI table kernels. The MLIR set
    has kernels for 4x4, 10x4 and 12x4.
  - Arm cores without SHA3: the avo set runs the same NEON kernels as on other cores. The MLIR set
    has a second NEON set, built without `eor3`.

## Measured speed

On a Xeon, the MLIR kernels encode 12x4 1.6 times as fast as the avo kernels. On a Cortex-X925 the
MLIR kernels are 2.4 times as fast. Each row of the table comes from its own measurement, made when
its kernels were added. Compare the two numbers within a row only. Shards are 87,382 bytes where
the row says so. With AVX-512 off, the Xeon runs the 256-bit GFNI kernels.

| CPU               | Encode         | avo (MB/s) | MLIR (MB/s) | Speedup |
| ----------------- | -------------- | ---------- | ----------- | ------- |
| Xeon w5-2455X     | 12x4, 87,382 B | 63,651     | 101,158     | 1.59    |
| Xeon, AVX-512 off | 12x4           | 46,759     | 51,354      | 1.10    |
| Xeon, AVX2 only   | 12x4           | 21,379     | 34,478      | 1.61    |
| Cortex-X925       | 12x4, 87,382 B | 12,112     | 29,347      | 2.42    |
| Cortex-X925       | 2x2            | 11,870     | 70,980      | 5.98    |

Two other measurements compare MLIR kernels with each other:

- On the Xeon, the beta-145 kernel of 12x4 encodes at 96,434 MB/s with the network of the greedy
  builder. With the searched network, the same kernel reaches 113,445 MB/s.
- In one measurement with GFNI off, the AVX-512 coefficient-bit kernel of 12x4 encodes at 43,229
  MB/s. In the same measurement, the AVX2 coefficient-bit kernel reaches 33,822 MB/s.

Nobody has timed the NEON kernels without SHA3 on a core without SHA3. `BenchmarkGF256Gate` is the
benchmark to run on such a core.
