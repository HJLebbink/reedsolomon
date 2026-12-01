# GF(2^8) kernels: avo and MLIR compared

The package holds two sets of GF(2^8) matrix kernels. Both sets write the same bytes from the same
coefficient data. The two sets come from different generators. The package also chooses a kernel
from each set in a different way. The MLIR set adds a new method: the coefficient-bit kernel.

## Terms

- The avo kernels are in `galois_gen_*.s` at the root of the package. On amd64, `_gen/gen.go`
  writes them with the avo library. On arm64, `_gen/gen-arm-sve.go` translates the AVX2 kernels to
  SVE. `_gen/gen-arm-neon.go` then translates the SVE kernels to NEON.
- The MLIR kernels are in `galois_gf256*.s`. `xtask lower` writes them, as [README.md](README.md)
  describes.
- A shape such as 12x4 means 12 input shards and 4 output shards.
- A table kernel reads its coefficients from an array that the caller passes in.
- A coefficient-bit kernel has one fixed matrix built into its code.
- GFNI is a set of Intel instructions that multiply bytes in GF(2^8), the byte arithmetic of
  Reed-Solomon codes.
- NEON and SVE are vector instruction sets of Arm cores. SHA3 is an Arm extension that adds `eor3`.
- A binary XOR combines two values: `a XOR b`. A ternary XOR combines three: `a XOR b XOR c`.
  `vpternlogq` on AVX-512 and `eor3` on Arm cores with SHA3 do a ternary XOR in one instruction.
- MLIR is an intermediate language of the LLVM compiler project.

## What is the same

- **Result.** Both sets write the same output bytes. The tests in `galois_gf256_diff_test.go`
  compare Encode and Reconstruct with a byte-by-byte product, for shapes 1x1 to 16x8.
- **Table method.** Both sets do one multiply per pair of input and output. Both sets XOR each
  product into a register per output. Both sets store each output once per block.
- **GFNI multiply.** One `vgf2p8affineqb` multiplies a vector by one coefficient. `genGFNIMatrix`
  builds the 8x8 bit matrix of each coefficient.
- **NEON multiply.** Two `tbl` lookups, one per half of a byte, and one XOR give the product.
  `genCodeGenMatrix` builds the lookup tables.
- **Go signature.** Both sets use `func(matrix, in, out [][]byte, start, n int)`, as in
  `mulGFNI_10x4_64`.
- **Output forms.** One form overwrites the outputs. The other form XORs into the outputs. The name
  of the second form ends in `Xor` in the avo set and in `_xor` in the MLIR set.
- **Fallback.** A call that finds no MLIR kernel runs the avo kernels.
- **Build.** Both sets are committed as generated files. Building the package needs Go only.

## What differs

The MLIR kernels come from a different generator. LLVM compiles and schedules the MLIR kernels. The
MLIR set has kernels for fewer shapes than the avo set. A call of any other shape runs the avo
kernels. Each shape in the MLIR set gets the variant that measured fastest.

### How the two sets are built

- **Generator.** On amd64, `_gen/gen.go` writes the avo kernels with the avo library. On arm64, two
  tools translate the avo AVX2 kernels to SVE, and then to NEON. `xtask lower` builds every MLIR
  kernel from MLIR files and compiles it with LLVM.
- **Tools to regenerate.** The avo kernels need Go only. The MLIR kernels also need LLVM 23.1.6 with
  its MLIR tools.
- **Assembly text.** The avo assembly holds readable instructions. The MLIR assembly holds machine
  code bytes, with each instruction as a comment.
- **Instruction order.** The avo generator fixes the order of the instructions. LLVM picks the order
  of the MLIR kernels for a named CPU model, such as `sapphirerapids` or `cortex-x925`.
- **Size.** `galois_gen_amd64.s` has 136,000 lines, and `galois_gen_arm64.s` has 29,000. The MLIR
  assembly has 47,000 lines on amd64 and 85,000 lines on arm64.

### How the two sets run

- **Call from Go.** Go calls an avo kernel directly. It calls an MLIR kernel through a glue
  function. The glue function loads the Go arguments into the registers of the C calling
  convention, where the LLVM code expects them.
- **Data per loop pass.** An avo kernel moves a fixed 32 or 64 bytes per input on each loop pass.
  An MLIR kernel moves one, two or four vectors per input, chosen per shape.
- **Coefficient loads.** An avo kernel loads as many coefficients into registers as fit before the
  loop. It loads the rest inside the loop. An MLIR kernel loads all its coefficients either before
  the loop or inside the loop, chosen per shape.
- **Ternary XOR.** Some avo kernels on amd64 use `vpternlogd`. The avo kernels on arm64 use
  none. In the MLIR kernels, LLVM forms `vpternlogq` on AVX-512. On Arm cores with SHA3, it forms
  `eor3`. AVX2 and Arm cores without SHA3 have no such instruction. Their MLIR kernels keep
  binary XORs.
- **Last bytes of a call.** The avo kernels leave the bytes after the last whole loop pass to the
  Go byte loop. On AVX-512 GFNI, the MLIR shapes 4x4, 11x4 and 12x4 have a masked kernel that
  writes those bytes. The other MLIR kernels leave those bytes to the Go byte loop.

### What the two sets cover

- **Methods.** The avo set has table kernels only. The MLIR set has table kernels and
  coefficient-bit kernels.
- **Inputs per call.** An avo kernel takes up to 10 inputs. A call with more inputs runs the avo
  kernels in groups of 10, and each group XORs into the outputs again. An MLIR kernel takes up to
  14 inputs in one call.
- **Shapes.** The avo set has every shape up to 10x10 on amd64. On arm64 it has only 10x1 to 10x10.
  There, a call with fewer than 10 inputs gets zero coefficients for the rest and does the work of
  10 inputs. The MLIR set has 14 shapes on amd64 and 45 on arm64. The Limits section of
  [README.md](README.md) lists these shapes.
- **Kernel choice.** The package picks an avo kernel by the count of inputs and outputs of the
  call. It picks an MLIR kernel from a dispatch table per CPU, by shape and output form.
- **CPUs without AVX-512 GFNI.** Each of these CPUs gets its own MLIR kernels:
  - AVX-512 without GFNI: the avo set runs its AVX2 table kernels. The MLIR set has a
    coefficient-bit kernel for 12x4.
  - AVX2 only: the avo set runs its AVX2 table kernels. The MLIR set has a coefficient-bit kernel
    for 12x4, with beta 2. It has no AVX2 table kernels, because the nibble lookup of a table
    kernel runs on one execution port of these CPUs.
  - GFNI on 256-bit registers only: the avo set runs its 256-bit GFNI table kernels. The MLIR set
    has kernels for 4x4, 10x4 and 12x4.
  - Arm cores without SHA3: the avo set runs the same NEON kernels as on other cores. The MLIR set
    has a second NEON set, built without `eor3`.

## The coefficient-bit method

A coefficient-bit kernel splits each coefficient into its 8 bits. Each multiply by a coefficient
then becomes XORs of inputs. A few multiplies by one fixed byte join the results. For 12x4 the
kernel needs 20 multiplies per data vector, where a table kernel needs 48. The coefficients decide
which inputs each XOR combines. The generator builds these XORs into the kernel. The kernel then
works for one matrix only. The avo set has no kernel of this kind.

The generator builds such a kernel in four steps:

1. The generator writes each coefficient as 8 bits, in a basis made of the powers of one fixed byte
   value, called beta. The subsection [What beta does](#what-beta-does) explains this.
2. For each output and each bit k, the kernel XORs together the inputs whose coefficient has bit k
   set. This gives 8 sums per output, y[0] to y[7].
3. Horner's rule, the usual way to evaluate a polynomial, joins the 8 sums with 7 multiplies by
   beta. The formula below the list shows the rule.
4. The generator shares work between outputs. It builds each repeated sum once. It builds each pair
   of inputs that several sums use once (Paar's method). Two outputs share a Horner step when their
   beta and their sums from that step up are equal.

```
out = y[0]  XOR  beta * (y[1]  XOR  beta * (y[2]  XOR  ...  XOR  beta * y[7]))
```

### What beta does

Beta is the byte value that each Horner step multiplies by. It decides two things: which inputs go
into each sum, and what each multiply costs.

**Beta decides the sums.** The eight powers 1, beta, beta^2 up to beta^7 form the basis. Any byte c
is the XOR of some of these powers. Eight bits, `a_0` to `a_7`, say which powers take part:

```
c = a_0 * 1  XOR  a_1 * beta  XOR  a_2 * beta^2  XOR  ...  XOR  a_7 * beta^7
```

With beta 2, the eight powers are 1, 2, 4 up to 128. The bits are then the plain binary digits of c.
For example, 3 is 1 XOR 2. A multiply of x by 3 is therefore `x XOR 2 * x`. A different beta gives
each coefficient different bits. The bits decide which inputs go into each sum y[k]. The sums then
decide how many XORs the outputs can share.

Not every byte can be beta. The eight powers of beta must be independent: no XOR of one or more of
these powers gives zero. Each coefficient then has exactly one set of bits. 240 of the 256 bytes
pass this test.

**Beta decides the cost of a multiply.** A multiply by beta 2 doubles each byte. A CPU without GFNI
doubles with three or four plain instructions. These instructions add each byte to itself and XOR
0x1D into the bytes whose top bit was set. A CPU with GFNI multiplies by any beta with one
`vgf2p8affineqb`. The kernels of every other beta use that instruction. A CPU without GFNI runs only
the kernels of beta 2.

**The generator picks beta per shape.** A study scored each beta by the operations of the network
that the greedy builder (steps 2 to 4 above) makes for it. `cbitShapes` in `xtask/cbit.go` lists
the betas with the best score. The score is no proof that a beta is best. A smaller network for
another beta could beat it. Some shapes give each output a beta of its own. 12x4 has two kernels:
one of beta 2 for every target, and one of beta 145 for AVX-512 GFNI. On AVX-512 GFNI, the
dispatch runs the beta-145 kernel, because it measured fastest.

The counts below are per data vector of a 12x4 kernel:

| Kernel                    | Multiplies | XOR gates | Reads matrix | Built for                 |
| ------------------------- | ---------- | --------- | ------------ | ------------------------- |
| Table                     | 48         | 44        | yes          | all GFNI and NEON targets |
| Coefficient-bit, beta 2   | 20         | 66        | no           | all six targets           |
| Coefficient-bit, beta 145 | 20         | 39        | no           | AVX-512 GFNI              |

The rows of beta 2 count binary XORs. The beta-145 network comes from the search below, and 25 of
its 39 XORs are ternary.

### How the search finds smaller networks

The greedy builder makes the network of every shape. `xtask search net` looks for a network with
fewer gates and writes it to `nets/`. A file stays there only when its kernels measured faster.
[README.md](README.md) lists the files.

The search differs from the greedy builder in three ways:

- **One problem for all values.** The greedy builder first builds the 8 sums of each output, and
  Horner's rule then joins them. The search writes every Horner value of every output as one XOR of
  inputs and multiply results. One gate can then serve values of different levels and outputs.
- **Two kinds of network.** A ternary network may hold ternary XORs, for the targets that do one in
  one instruction: AVX-512 and NEON with SHA3. A binary network holds binary XORs only, for AVX2,
  256-bit GFNI and NEON without SHA3. The greedy builder adds binary XORs only.
- **Many tries.** The search runs its own greedy method 200 times. After the first run, it now and
  then takes a gate that is not the best, so the runs differ. After each run, it removes 1 to 4
  gates at random and builds the network again, 24 times. It keeps the network with the fewest
  gates.

A seed fixes every random choice, so the same seed writes the same file on every machine. The
search writes a file only when its network has fewer gates than the greedy one. `xtask lower`
checks the network against the encode matrix before it builds a kernel from the network.

The search saves instructions, not XOR work. A ternary XOR does the work of two binary XORs. Counted
that way, the 39 gates hold 64 binary XORs, and the greedy network of beta 145 holds 63. Each
ternary XOR is still one instruction.
[Measured speed](#measured-speed) gives the effect on a Xeon.

The search is a heuristic too. It proves no lower bound, and no network of the package is proven
minimal.

### When the package runs a coefficient-bit kernel

The package runs a coefficient-bit kernel only when two conditions hold:

- The encoder uses the default parity matrix of its shape.
- The call passes the encoder's own parity rows.

Every other call of the shape takes the table kernel.

## Measured speed

On a Xeon, the MLIR kernels encode 12x4 1.6 times as fast as the avo kernels. On a Cortex-X925 the
MLIR kernels are 2.4 times as fast. Each row comes from the measurement made when its kernels were
added. Compare the two numbers within a row: each row comes from its own measurement. Shards are
87,382 bytes where the row says so.

| CPU               | Encode         | avo (MB/s) | MLIR (MB/s) | Speedup |
| ----------------- | -------------- | ---------- | ----------- | ------- |
| Xeon w5-2455X     | 12x4, 87,382 B | 63,651     | 101,158     | 1.59    |
| Xeon, AVX-512 off | 12x4           | 46,759     | 51,354      | 1.10    |
| Xeon, AVX2 only   | 12x4           | 21,379     | 34,478      | 1.61    |
| Cortex-X925       | 12x4, 87,382 B | 12,112     | 29,347      | 2.42    |
| Cortex-X925       | 2x2            | 11,870     | 70,980      | 5.98    |

Two measurements compare MLIR kernels with each other:

- On the Xeon, the searched network takes the beta-145 kernel from 96,434 to 113,445 MB/s for 12x4.
  Before, that kernel used the network of the greedy builder.
- With GFNI off, the AVX-512 coefficient-bit kernel encodes 12x4 at 43,229 MB/s. The AVX2
  coefficient-bit kernel reaches 33,822 MB/s.

Nobody has timed the NEON kernels without SHA3 on a core without SHA3. `BenchmarkGF256Gate` is the
benchmark to run on such a core.
