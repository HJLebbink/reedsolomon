# GF(2^8) kernels from MLIR

This directory holds the sources and the tool that write the GF(2^8) matrix kernels in the files
`galois_gf256*_amd64.*` and `galois_gf256*_arm64.*` of the package. GF(2^8) is the byte arithmetic
of Reed-Solomon codes. Each kernel multiplies a matrix of coefficients by a set of input shards and
writes the output shards.

The generated files are committed. Building and using the package needs Go only. Only someone who
changes or regenerates the kernels needs the LLVM tools.

## Contents

| Path                 | Holds                                                               |
| -------------------- | ------------------------------------------------------------------- |
| `mlir/body.mlir`     | the kernel body that every shape and target shares                  |
| `mlir/common.mlir`   | address helpers that the body and the targets use                   |
| `mlir/gfni512.mlir`  | the loads, stores and multiplies of the AVX-512 GFNI target         |
| `mlir/gfni256.mlir`  | the loads, stores and multiplies of the 256-bit GFNI target         |
| `mlir/avx512bw.mlir` | the loads, stores and multiplies of the AVX-512 target with no GFNI |
| `mlir/avx2.mlir`     | the loads, stores and multiplies of the AVX2 target                 |
| `mlir/neon.mlir`     | the loads, stores and multiplies of the NEON target                 |
| `xtask/`             | the developer tool that lowers, tests, times and searches           |
| `nets/`              | the searched XOR networks that replace the greedy ones              |
| `tuned.json`         | the fastest variant per shape that `xtask search` measured          |
| `COMPARISON.md`      | how these kernels compare with the avo kernels of the package       |

## What a kernel computes

A kernel takes I input slices, O output slices, a start offset and a length. For each output i it
computes

    out[i] = c[0][i] * in[0]  XOR  c[1][i] * in[1]  XOR  ...  XOR  c[I-1][i] * in[I-1]

Here `c[j][i]` is the coefficient of input j in output i, and `*` is the GF(2^8) multiply of the
bytes at one position. A table kernel reads the coefficients from an array that the caller builds. A
coefficient-bit kernel has one matrix built into its code and reads no array.

A kernel keeps the outputs of one block in vector registers. It joins the products into those
registers with XOR. It stores the block once. It writes whole iterations only. The call leaves the
remaining bytes to the masked kernel of the row where the row has one, and to the byte loop of the
package otherwise.

## Kernel families

There are two families. A table kernel takes any matrix, which the caller passes in each call. A
coefficient-bit kernel computes only the default parity matrix of its shape, which is built into its
code. Each target writes these kernels:

| Target               | Table kernels                        | Coefficient-bit kernels         | Coefficient-bit shapes |
| -------------------- | ------------------------------------ | ------------------------------- | ---------------------- |
| AVX-512 with GFNI    | `mulGFNI_<I>x<O>_64_mlir_u<U><P>`    | `mulGFNI_<I>x4_64_cbit<B>_u<U>` | 5x4 to 12x4            |
| 256-bit GFNI         | `mulGFNI256_<I>x<O>_32_mlir_u<U><P>` | `mulGFNI256_<I>x4_32_cbit_u<U>` | 10x4 and 12x4          |
| AVX-512 without GFNI | none                                 | `mulAvx512BW_12x4_cbit_u<U>`    | 12x4                   |
| AVX2                 | none                                 | `mulAvx2_12x4_cbit_u<U>`        | 12x4                   |
| NEON with SHA3       | `mulNeon_<I>x<O>_mlir_u<U><P>`       | `mulNeon_12x4_cbit_u<U>`        | 12x4                   |
| NEON without SHA3    | `mulNeonNoSHA3_<I>x<O>_mlir_u<U><P>` | `mulNeonNoSHA3_12x4_cbit_u<U>`  | 12x4                   |

One arm64 binary holds the kernels of both NEON targets. The dispatch gives each core the table it
can run.

The AVX-512 GFNI target also writes masked kernels. A masked kernel takes the bytes after the last
whole loop iteration and touches no byte past the end of the range. Their names are
`mulGFNI_<I>x<O>_64_tail_<P>` and `mulGFNI_<I>x4_64_cbit<B>_tail`.

The parts of a name:

- `<I>` and `<O>` are the counts of inputs and outputs.
- `64` and `32` in a GFNI name are the size of a vector in bytes.
- `<U>` is the count of data vectors per input in one loop iteration: 1, 2 or 4. A vector is 64
  bytes on AVX-512, 32 bytes on 256-bit GFNI and AVX2, and 16 bytes on NEON.
- `<P>` is `h` when the kernel loads the coefficients once before the loop, and `l` when it loads
  them inside the loop.
- `<B>` is empty, except for `145` in the second 12x4 kernel. That kernel folds its outputs with
  beta 145 instead of 2; see the coefficient-bit kernels below.
- The name of a kernel that XORs its result into its outputs ends in `_xor` beside the knobs. One
  without it overwrites them.

### Table kernels

A table kernel reads the matrix of the call, so one kernel serves any matrix. Each coefficient comes
in the form that the target multiplies with:

- GFNI: one 64-bit word holds the 8x8 bit matrix of the coefficient. `vgf2p8affineqb` applies that
  matrix to every byte of a vector, and the result is the multiply by the coefficient.
- NEON: 64 bytes hold two 16-byte tables, one for the low and one for the high 4 bits of a byte. Two
  `tbl` lookups and an XOR give the product, because the multiply splits over the two halves of the
  byte.

The kernel does one multiply per input and output and XORs each product into the accumulator of its
output. For 12 inputs and 4 outputs that is 48 multiplies per data vector. The 48 multiplies share
no work.

`vgf2p8affineqb` knows no reduction polynomial. The matrix carries the polynomial. The package uses
the polynomial x^8 + x^4 + x^3 + x^2 + 1, written 0x11D. A multiply by 2 shifts a byte left by one
bit. When bit 7 drops out, the multiply XORs 0x1D into the byte, which flips bits 0, 2, 3 and 4.
These four bits are the taps of the polynomial.

A multiply by a fixed coefficient c is linear in the bits of a byte. An 8x8 bit matrix can
therefore do this multiply. The product of c and 2^b gives the output bits that input bit b flips.
`gf2p811dMulMatrices` in `galois.go` holds the 256 matrices, and `gfAffine` in `xtask/cbit.go`
builds the same ones. The matrix of 2 is `0x8001828488102040`. Counted from the high byte, byte k
lists the input bits of output bit k:

    matrix byte:   80   01   82   84   88   10   20   40
    output bit:     0    1    2    3    4    5    6    7
    input bits:     7    0   1,7  2,7  3,7   4    5    6

Input bit 7 reaches output bits 0, 2, 3 and 4, which are the taps. The other entries are the shift
by one bit.

GFNI also has `vgf2p8mulb`, which multiplies two bytes directly. Its polynomial is fixed to the AES
polynomial 0x11B, not the 0x11D of the package. The kernels therefore do not use `vgf2p8mulb`.

### Coefficient-bit kernels

A coefficient-bit kernel knows one matrix. The tool reads the bits of the coefficients and writes
the work into the code, so the kernel reads no coefficient while it runs.

Every output folds the bits with a field element of its own, called beta. The coordinates of a
coefficient c in the basis 1, beta, beta^2, ..., beta^7 are the eight bits `a_k` with
`c = a_0 + a_1 * beta + ... + a_7 * beta^7`. One output is then

    out = y[0]  XOR  beta * y[1]  XOR  beta^2 * y[2]  XOR  ...  XOR  beta^7 * y[7]

where y[k] is the XOR of the inputs whose coefficient has bit k set. Horner's rule folds the eight
sums into steps that only multiply by beta:

    h[7] = y[7]
    h[k] = y[k]  XOR  beta * h[k+1]     for k = 6 down to 0
    out  = h[0]

Where beta is 2, the multiply is a doubling of every byte. Where the CPU has GFNI, a multiply by any
beta is one affine transform. A CPU without GFNI runs only the kernels of beta 2, and its target
writes the doubling plainly: a vector added to itself, with the reduction polynomial 0x1d XORed
into the bytes whose top bit was set. On AVX-512 that is a `vpaddb`, a `vpmovb2m` of the sign bits
into a mask register and a masked `vpxorq`. On AVX2 and NEON the doubling is a shift, a mask and an
XOR.

The generator gives each shape the betas that need the fewest operations for its matrix.
`cbitShapes` in `xtask/cbit.go` lists these betas. Some shapes give each output a beta of its own.
12x4 has two versions. The one with beta 2 is built for every target. The one with beta 145 is built
for AVX-512 GFNI only, and the dispatch runs that version there.

The generator removes the work that the outputs repeat:

- Rows that ask for the same set of inputs build that XOR sum once.
- Paar's greedy pair elimination finds a pair of signals that at least two rows hold. It makes the
  XOR of that pair a signal of its own. Every row that holds the pair then uses that signal.
- Two outputs share a Horner step when their beta and their rows from that level upward are the
  same. The multiply under such a step is then one instruction for all of those outputs.

For the 12+4 matrix with beta 2, this leaves 66 XORs and 20 multiplies per data vector. The table
kernel of the same shape needs 48 multiplies. LLVM folds chains of binary XORs, which combine two
values, into ternary XORs, which combine three. A ternary XOR is `vpternlogq` on AVX-512 and `eor3`
on NEON. The NEON kernels for the cores without SHA3 keep binary XORs.

### Is the network minimal?

No. The tool gives no proof of a lower bound, and the greedy builder does not reach one.

- An exhaustive search over every set of rows on 4 inputs finds 6256 of 32767 sets for which the
  greedy builder needs more XORs than the least possible number. `TestCbitGreedyAgainstExhaustive`
  repeats that search. For the rows bc, abc, bd, abd and acd the least number is 5, with bc = b^c,
  abc = a^bc, bd = b^d, abd = a^bd and acd = abc^bd. The greedy builder uses 7, because it never
  XORs two whole rows.
- The same gap shows at full size. For 12x4 with beta 145, the greedy builder needs 63 binary XORs,
  and `xtask search net -xor binary` finds a network of 57.
- The general problem is to find the shortest linear program over GF(2). It is NP-hard, so no fast
  tool can promise the fewest XORs for every matrix.

A smaller network is also not always faster code. Register pressure, scheduling and the folding into
ternary XORs decide the time. `xtask bench` and `xtask search` stay the final judge, not the
counts.

## The XOR network of a shape

The greedy pass above builds the network of every shape on its own. A shape can also keep its
network in a text file in `nets`. A shape has up to two networks, one per kind of XOR its targets
have:

- A binary network holds binary XORs only. AVX2, the 256-bit GFNI target and NEON without SHA3
  build their kernels from it.
- A ternary network also holds ternary XORs. AVX-512 with and without GFNI and NEON with SHA3 build
  their kernels from it, because they do a ternary XOR in one instruction.

The name of a file gives the shape, the basis its outputs fold with, and the kind, for example
`nets/12x4-145-ternary.txt`. `xtask lower` reads the file and checks the network against the
encode matrix of the shape. The check applies the network to all single-bit inputs and to random
ones. Only after that check does `xtask lower` write a kernel from the network. `xtask lower` also
refuses a binary file that holds a ternary XOR. A file that fails a check is an
error of the lowering and no quiet return to the greedy pass, because the coefficients a kernel was
built from would then be unknown.

`xtask search net` looks for a cheaper network of each kind a shape needs, or of the kind `-xor`
names, and writes these files. Its `-seed` decides every choice the search makes, so the same seed
writes the same file on every machine. A network with fewer gates is not always faster code, so a
file stays in `nets` only when its kernels measured faster. Today `nets` holds two:

- `12x4-145-ternary.txt` takes 39 XORs, 25 of them ternary, where the greedy pass needs 63 binary
  XORs. The AVX-512 GFNI kernel of 12x4 runs this network.
- `10x4-130-binary.txt` takes 52 binary XORs where the greedy pass needs 54. This network makes the
  256-bit GFNI kernel of 10x4 about 5% faster on an i9-11900K.

A file holds blank lines, comment lines that start with `#`, the shape, the beta of every output,
and one line per signal:

    shape 12x4                  the counts of inputs and outputs of the network
    beta 145 145 145 145        the field element that folds the levels of each output
    g0 = xor in0 in2            a binary or a ternary XOR
    g1 = xor g0 in8 in11
    h0_7 = g1                   the Horner value of output 0 and level 7
    m0_7 = mul h0_7             that value multiplied by the beta of output 0
    h0_6 = xor g3 m0_7          the level below, folded with the multiply
    h3_6 = h0_6                 an output that shares the Horner step of a level
    out0 = h0_0                 the signal of an output of the shape

- An operand is `zero`, or `in<j>` for input register j, or a name that a line above defined.
- A gate is a binary or a ternary XOR, because some targets do a ternary XOR in one instruction. A
  line of one name copies a signal another line already wrote, which is how two outputs say that one
  gate or one multiply serves them both.
- `m<i>_<k>` is the multiply by the beta of output i of the Horner value `h<i>_<k>`, so the constant
  comes from the shape and a file names no other. `h<i>_<k>` is the XOR of the inputs whose
  coefficient in output i holds coordinate bit k, XORed with the multiply of the value one level
  above. `out<i>` names the same signal as `h<i>_0`.
- A gate the outputs never reach is left out, because the kernel pays for nothing it does not read.

## How the package uses the kernels

The tables in `galois_gf256_dispatch_amd64.go` and `galois_gf256_dispatch_arm64.go` name the kernel
each shape runs. An encoder runs the first table of this list whose features its CPU has and its
options leave on, so the tables never compete:

| Table                | Architecture | Features                                          |
| -------------------- | ------------ | ------------------------------------------------- |
| `gf256Table`         | amd64        | AVX-512 F, BW, DQ and VL with GFNI                |
| `gf256Gfni256Table`  | amd64        | AVX2 with GFNI, and AVX-512 GFNI off              |
| `gf256Avx512BWTable` | amd64        | AVX-512 F, BW and VL, and neither form of GFNI on |
| `gf256Avx2Table`     | amd64        | AVX2, and neither form of GFNI on                 |
| `gf256Table`         | arm64        | Advanced SIMD with SHA3                           |
| `gf256NoSHA3Table`   | arm64        | Advanced SIMD without SHA3                        |

A call runs a generated kernel when all of these hold:

- The CPU has the features of one of the tables.
- The options of the encoder leave those features on.
- The call either overwrites its outputs or XORs into its outputs. The generator writes a kernel
  form for each case. The plain form overwrites the outputs. The form whose name ends in `_xor`
  reads each output and XORs its result into the bytes there. A call takes the form that matches
  what the call does with its outputs. The call takes that form only where the table holds a row of
  that form for its shape.
- The table holds a row for the shape of the call.

A coefficient-bit row applies only when the parity matrix of the encoder is the default matrix, and
the call passes the parity rows of the encoder itself. Other calls of the shape take the table row.
A row with a masked kernel also writes the bytes after its last whole loop iteration. A row without
one leaves those bytes to the rest of the package.

## How LLVM output enters the Go package

The Go assembler cannot read LLVM output, so `xtask lower` writes the machine code itself:

1. `mlir-opt` lowers the kernel to the LLVM dialect. `mlir-translate`, `opt -O3` and `llc` then
   compile the kernel for the CPU model of the target, which the table below lists. `xtask lower`
   also tells `llc` which feature flags the target may use. A kernel then cannot reach an
   instruction that its dispatch gate does not promise.
2. `llvm-mc` assembles the code and its constant pool together, so the code reaches the pool without
   a relocation.
3. The tool writes the bytes as `QUAD`, `LONG`, `WORD` and `BYTE` lines in a `NOSPLIT|NOFRAME`
   function. Each line carries the instruction as a comment.
4. A glue function with the Go signature loads the arguments into the registers of the C calling
   convention and calls the bytes. The frame of the glue function holds the deepest stack use of
   the kernel plus 128 bytes. When the glue function starts, Go checks that the goroutine stack
   can hold this frame. Go grows the stack when the frame does not fit. The kernel then always has
   enough stack.

| Target               | CPU model        |
| -------------------- | ---------------- |
| AVX-512 with GFNI    | `sapphirerapids` |
| 256-bit GFNI         | `alderlake`      |
| AVX-512 without GFNI | `skylake-avx512` |
| AVX2                 | `haswell`        |
| NEON with SHA3       | `cortex-x925`    |
| NEON without SHA3    | `neoverse-n1`    |

The tool stops with an error when a kernel:

- holds a relocation or a branch out of its own code,
- writes R14 on amd64, which holds the Go goroutine pointer,
- writes x28 on arm64, which holds the Go goroutine pointer,
- changes x18, x26, x27, x29 or x30 on arm64 without restoring it.

Two runs of `lower` write the same bytes.

## Requirements

The kernels need these LLVM and MLIR tools: `mlir-opt`, `mlir-translate`, `opt`, `llc`, `llvm-mc`
and `llvm-objdump`, and `llvm-mca` for `search gen`. `xtask` looks for these programs in the
directory that `-llvm` names, else in the `LLVM_BIN` environment variable, else on `PATH`.

The committed files come from LLVM 23.1.6. Another version may write other bytes, and `lower -check`
then fails.

## Commands

Run the tool from `_gen` as `go run ./gf256/xtask <command>`. `xtask <command> -h` prints the flags
of a command.

| Command  | What it does                                                                              |
| -------- | ----------------------------------------------------------------------------------------- |
| `lower`  | lowers every kernel and writes the assembly and Go files; `-check` fails on stale files   |
| `test`   | runs gofmt, go vet for amd64 and arm64, go test with and without assembly, `lower -check` |
| `bench`  | times this tree against a base tree in alternating runs, optionally pinned to one core    |
| `search` | finds the fastest variant per shape (`gen`, `net`, `pick`, `clean`) and records it        |
| `graph`  | draws the network of a shape as Graphviz documents at three sharing levels                |

`xtask graph` draws the coefficient-bit network three times and takes away one kind of sharing at a
time, so that the saving of each kind is visible. For 12x4 with beta 2, the rows take 148 XORs when
every row builds its own sums, 78 when identical rows are built once, and 43 with Paar's pair
elimination. With the Horner XORs, the whole network takes 176, 101 and 66 XORs. The full level
draws the committed network of the kind `-xor` names, ternary by default, when `nets` holds one. So
`-beta 145` shows the network with its ternary XORs. The command writes into the current directory
unless `-dir` names another one. Render a document with Graphviz:

    go run ./gf256/xtask graph -dir /tmp/graphs
    dot -Tsvg /tmp/graphs/cbit-12x4-2-full.dot -o cbit-12x4-2-full.svg

## Adding a shape

1. Add the shape to the generator:
   - A table kernel goes in `kernelShapes` of `xtask/lower.go`, and its `_xor` form in `addShapes`.
     `kernelKnobs` and `addKernelKnobs` pin its variants, and `tailRows` asks for a masked kernel.
   - A coefficient-bit kernel goes in `cbitShapes` of `xtask/cbit.go`. Its expected counts go in
     `cbitStudyCounts` and `cbitLoopMuls` of `xtask/cbit_test.go`.
2. Run `xtask lower`, then `xtask test`.
3. Time the variants with `BenchmarkGF256Kernel`, and add the fastest as a row of the dispatch
   table.

## Limits

A call runs a generated kernel only when the table of its CPU holds a row of its shape and form.
Every other call goes the way the package otherwise goes. A shape is written as inputs x outputs. A
range such as 10x4 to 12x4 means 10x4, 11x4 and 12x4.

| Table                | Architecture | Table kernels                                       | Coefficient-bit kernels | `_xor` kernels    |
| -------------------- | ------------ | --------------------------------------------------- | ----------------------- | ----------------- |
| `gf256Table`         | amd64        | 4x4, 10x4 to 12x4, 11x1 to 11x3, 12x1 to 12x3, 13x3 | 7x4, 9x4 to 12x4        | 1x4, 12x1 to 12x3 |
| `gf256Gfni256Table`  | amd64        | 4x4, 10x4, 12x4                                     | 10x4, 12x4              | none              |
| `gf256Avx512BWTable` | amd64        | none                                                | 12x4                    | none              |
| `gf256Avx2Table`     | amd64        | none                                                | 12x4                    | none              |
| `gf256Table`         | arm64        | the shapes in the list below                        | 12x4                    | 1x4, 12x1 to 12x3 |
| `gf256NoSHA3Table`   | arm64        | the same shapes as `gf256Table` of arm64            | 12x4                    | 1x4, 12x1 to 12x3 |

The table kernels of both arm64 tables cover these shapes:

- 1 output: 4 to 12 inputs.
- 2 or 3 outputs: 2 to 14 inputs.
- 4 outputs: 4 to 9, 11 and 12 inputs. 10x4 has no row.
- 8 outputs: 8 inputs.

The other limits:

- A coefficient-bit kernel computes only the default parity matrix of its own shape. A call with
  another matrix takes the table kernel of the shape.
- In `gf256Table` of amd64, 7x4 and 9x4 have only a coefficient-bit kernel. A call of those shapes
  with another matrix runs the older kernels of the package.
- The AVX-512 target without GFNI and the AVX2 target build only the coefficient-bit kernels of
  12x4. A coefficient-bit kernel works only for the matrix built into it. The dispatch
  tables of these two targets therefore serve the default 12x4 matrix and no other.
- Only `gf256Table` of amd64 has masked kernels, in its rows of 4x4, 11x4 and 12x4.
- `lower` does not read `tuned.json`. A developer sets the dispatch rows by hand.
- There is no SVE target.
