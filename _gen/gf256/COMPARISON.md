# GF(2^8) kernels: avo and MLIR compared

The package holds two sets of GF(2^8) matrix kernels. Both sets write the same bytes from the same
coefficient data. The MLIR kernels differ from the avo kernels in how they are built and chosen.
They also add a new method: the coefficient-bit kernel.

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
- NEON and SVE are vector instruction sets of Arm cores. SHA3 is an Arm extension that adds `eor3`,
  an XOR of three registers.
- MLIR is an intermediate language of the LLVM compiler project.

## What is the same

- **Result.** Both sets write the same output bytes. The tests in `galois_gf256_diff_test.go`
  compare Encode and Reconstruct with a byte-by-byte product, for shapes 1x1 to 16x8.
- **Table method.** Both do one multiply per pair of input and output. They XOR each product into a
  register per output. They store each output once per block.
- **GFNI multiply.** One `vgf2p8affineqb` multiplies a vector by one coefficient. `genGFNIMatrix`
  builds the 8x8 bit matrix of each coefficient.
- **NEON multiply.** Two `tbl` lookups, one per half of a byte, and one XOR give the product.
  `genCodeGenMatrix` builds the lookup tables.
- **Go signature.** Both use `func(matrix, in, out [][]byte, start, n int)`, as in
  `mulGFNI_10x4_64`.
- **Output forms.** One form overwrites the outputs. The other XORs into them. Its name ends in
  `Xor` in the avo set and in `_xor` in the MLIR set.
- **Fallback.** A call that finds no MLIR kernel runs the avo kernels.
- **Build.** Both sets are committed as generated files. Building the package needs Go only.

## What differs

The MLIR kernels come from a different generator. LLVM compiles and schedules them. They cover fewer
shapes than the avo kernels. Each shape they cover gets the variant that measured fastest.

### How they are built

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

### How they run

- **Call from Go.** Go calls an avo kernel directly. It calls an MLIR kernel through a glue
  function. The glue function loads the Go arguments into the registers of the C calling
  convention, where the LLVM code expects them.
- **Data per loop pass.** An avo kernel moves a fixed 32 or 64 bytes per input on each loop pass.
  An MLIR kernel moves one, two or four vectors per input, chosen per shape.
- **Coefficient loads.** An avo kernel loads as many coefficients into registers as fit before the
  loop. It loads the rest inside the loop. An MLIR kernel loads all of them before the loop or all
  of them inside it, chosen per shape.
- **Three-input XOR.** Some avo kernels on amd64 use `vpternlogd`. The avo kernels on arm64 use
  none. In the MLIR kernels, LLVM forms `vpternlogq` on AVX-512. On Arm cores with SHA3, it forms
  `eor3`.
- **Last bytes of a call.** The avo kernels leave the bytes after the last whole loop pass to the
  Go byte loop. On AVX-512 GFNI, the MLIR shapes 4x4, 11x4 and 12x4 have a masked kernel that
  writes those bytes. The other MLIR kernels leave them to the Go byte loop.

### What they cover

- **Methods.** The avo set has table kernels only. The MLIR set has table kernels and
  coefficient-bit kernels.
- **Inputs per call.** An avo kernel takes up to 10 inputs. A call with more inputs runs the avo
  kernels in groups of 10, and each group XORs into the outputs again. An MLIR kernel takes up to
  14 inputs in one call.
- **Shapes.** The avo set has every shape up to 10x10 on amd64. On arm64 it has only 10x1 to 10x10.
  There, a call with fewer than 10 inputs gets zero coefficients for the rest and does the work of
  10 inputs. The MLIR set has 14 shapes on amd64 and 45 on arm64. The Limits section of
  [README.md](README.md) lists them.
- **Kernel choice.** The package picks an avo kernel by the count of inputs and outputs of the
  call. It picks an MLIR kernel from a dispatch table per CPU, by shape and output form.
- **CPUs without AVX-512 GFNI.** Each of these CPUs gets its own MLIR kernels:
  - AVX-512 without GFNI: the avo set runs its AVX2 table kernels. The MLIR set has a
    coefficient-bit kernel for 12x4.
  - AVX2 only: the avo set runs its AVX2 table kernels. The MLIR set has a coefficient-bit kernel
    for 12x4.
  - GFNI on 256-bit registers only: the avo set runs its 256-bit GFNI table kernels. The MLIR set
    has kernels for 4x4, 10x4 and 12x4.
  - Arm cores without SHA3: the avo set runs the same NEON kernels as on other cores. The MLIR set
    has a second NEON set, built without `eor3`.

## The coefficient-bit method

A coefficient-bit kernel knows its matrix when it is built. It therefore replaces most multiplies
with XORs. For 12x4 it needs 20 multiplies per data vector, where a table kernel needs 48. The avo
set has no kernel of this kind.

The generator builds such a kernel in four steps:

1. It writes each coefficient as 8 bits, in a basis made of the powers of one fixed byte value,
   called beta.
2. For each output and each bit k, the kernel XORs together the inputs whose coefficient has bit k
   set. That gives 8 sums per output, y[0] to y[7].
3. Horner's rule, the usual way to evaluate a polynomial, joins the 8 sums with 7 multiplies by
   beta. The formula below the list shows it.
4. The generator shares work between outputs. It builds each repeated sum once. It builds each pair
   of inputs that several sums use once (Paar's method). Two outputs share a Horner step when their
   beta and their sums from that step up are equal.

```
out = y[0]  XOR  beta * (y[1]  XOR  beta * (y[2]  XOR  ...  XOR  beta * y[7]))
```

A multiply by beta 2 doubles each byte. A CPU without GFNI doubles with a few plain integer
instructions. A CPU with GFNI multiplies by any beta with one `vgf2p8affineqb`.

The counts below are per data vector of a 12x4 kernel:

| Kernel                    | Multiplies | XOR gates | Reads matrix | Built for                 |
| ------------------------- | ---------- | --------- | ------------ | ------------------------- |
| Table                     | 48         | 44        | yes          | all GFNI and NEON targets |
| Coefficient-bit, beta 2   | 20         | 66        | no           | all six targets           |
| Coefficient-bit, beta 145 | 20         | 39        | no           | AVX-512 GFNI              |

In the beta-145 kernel, 25 of the 39 XOR gates take three operands. The greedy builder needs 63 XOR
gates for the same outputs. `xtask search net` found the network of 39 gates. `nets/12x4-145.txt`
holds it.

The package runs a coefficient-bit kernel only when two conditions hold:

- The encoder uses the default parity matrix of its shape.
- The call passes the encoder's own parity rows.

Every other call of the shape takes the table kernel.

## Measured speed

On a Xeon, the MLIR kernels encode 12x4 1.6 times as fast as the avo kernels. On a Cortex-X925 they
are 2.4 times as fast. The commit messages that added each kernel set record these numbers. Compare
the two numbers within a row: each row comes from its own measurement. Shards are 87,382 bytes
where the row says so.

| CPU               | Encode         | avo (MB/s) | MLIR (MB/s) | Speedup |
| ----------------- | -------------- | ---------- | ----------- | ------- |
| Xeon w5-2455X     | 12x4, 87,382 B | 63,651     | 101,158     | 1.59    |
| Xeon, AVX-512 off | 12x4           | 46,759     | 51,354      | 1.10    |
| Cortex-X925       | 12x4, 87,382 B | 12,112     | 29,347      | 2.42    |
| Cortex-X925       | 2x2            | 11,870     | 70,980      | 5.98    |

Two measurements compare MLIR kernels with each other:

- On the Xeon, the beta-145 coefficient-bit kernel encodes 12x4 at 113,445 MB/s. The beta-2 kernel
  reaches 96,434 MB/s.
- With GFNI off, the AVX-512 coefficient-bit kernel encodes 12x4 at 43,229 MB/s. The AVX2
  coefficient-bit kernel reaches 33,822 MB/s.

Nobody has timed the NEON kernels without SHA3 on a core without SHA3. `BenchmarkGF256Gate` measures
them there.
