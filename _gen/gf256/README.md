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
| `nets/`              | the XOR network a shape keeps instead of building greedily          |
| `tuned.json`         | the fastest variant per shape that `xtask search` measured          |

## Kernel families

| Family          | Names                                                             | Coefficients                                        |
| --------------- | ----------------------------------------------------------------- | --------------------------------------------------- |
| Table           | `mulGFNI_<I>x<O>_64_mlir_u<U><P>`, `mulNeon_<I>x<O>_mlir_u<U><P>` | any matrix, passed in each call                     |
| Coefficient-bit | `mulGFNI_12x4_64_cbit_u<U>`, `mulNeon_12x4_cbit_u<U>`             | the default 12+4 parity matrix, built into the code |
| Coefficient-bit | `mulAvx512BW_12x4_cbit_u<U>`, `mulAvx2_12x4_cbit_u<U>`            | the same matrix, for the CPUs that have no GFNI     |

The parts of a name:

- `<I>` and `<O>` are the counts of inputs and outputs.
- `<U>` is the count of data vectors per input in one loop iteration. A vector is 64 bytes on
  AVX-512, 32 bytes on AVX2 and 16 bytes on NEON.
- `<P>` is `h` when the kernel loads the coefficients once before the loop, and `l` when it loads
  them inside the loop.
- The name of a kernel that XORs its result into its outputs ends in `_xor` beside the knobs. One
  without it overwrites them.

A table kernel multiplies each input by each coefficient. On AVX-512 that is one `vgf2p8affineqb`
per input and output. On NEON it is two `tbl` lookups, one for the low and one for the high 4 bits
of each byte.

A coefficient-bit kernel writes each output as the sum over k of 2^k times y(k). Here y(k) is the
XOR of the inputs whose coefficient has bit k set. The tool shares XORs between the rows with a
greedy XOR network, and it sums the terms with Horner's rule. For the 12+4 matrix this takes 66 XORs
and 20 multiplies by 2 per vector. A multiply by 2 is one GFNI instruction where the CPU has GFNI.
Where it has none, the target writes it plainly: a vector added to itself, with the reduction
polynomial 0x1d XORed into the bytes whose top bit was set. On AVX-512 that is a `vpaddb`, a
`vpmovb2m` of the sign bits into a mask register and a masked `vpxorq`. On AVX2 and NEON it is a
shift, a mask and an XOR.

## The XOR network of a shape

The greedy pass above builds the network of every shape on its own. A shape can also keep its network
in a text file in `nets`, named for the shape and for the basis its outputs fold with, for example
`nets/12x4-145.txt`. `xtask lower` reads the file, checks the network against the encode matrix of
the shape by applying it to all single-bit inputs and to random ones, and only then writes a kernel
from it. A file that fails a check is an error of the lowering and no quiet return to the greedy
pass, because the coefficients a kernel was built from would then be unknown. `xtask search net`
looks for a cheaper network and writes these files; its `-seed` decides every choice the search
makes, so the same seed writes the same file on every machine.

A file holds blank lines, comment lines that start with `#`, the shape, the beta of every output,
and one line per signal:

    shape 12x4                  the counts of inputs and outputs of the network
    beta 145 145 145 145        the field element that folds the levels of each output
    g0 = xor in0 in2            an XOR gate of two or three operands
    g1 = xor g0 in8 in11
    h0_7 = g1                   the Horner value of output 0 and level 7
    m0_7 = mul h0_7             that value multiplied by the beta of output 0
    h0_6 = xor g3 m0_7          the level below, folded with the multiply
    h3_6 = h0_6                 an output that shares the Horner step of a level
    out0 = h0_0                 the signal of an output of the shape

- An operand is `zero`, or `in<j>` for input register j, or a name that a line above defined.
- A gate names two or three operands, because the target XORs three registers in one instruction. A
  line of one name copies a signal another line already wrote, which is how two outputs say that one
  gate or one multiply serves them both.
- `m<i>_<k>` is the multiply by the beta of output i of the Horner value `h<i>_<k>`, so the constant
  comes from the shape and a file names no other. `h<i>_<k>` is the XOR of the inputs whose
  coefficient in output i holds coordinate bit k, XORed with the multiply of the value one level
  above. `out<i>` names the same signal as `h<i>_0`.
- A gate the outputs never reach is left out, because the kernel pays for nothing it does not read.

The network of `12x4` of beta 145 that `nets/12x4-145.txt` holds takes 39 XOR gates and 20 multiplies
per data vector, where the greedy pass needs 63 XOR gates for the same outputs.

## How the package uses them

The tables in `galois_gf256_dispatch_amd64.go` and `galois_gf256_dispatch_arm64.go` name the kernel
each shape runs. On amd64 there are three tables: the one of AVX-512 with GFNI, the one of AVX-512
without GFNI and the one of AVX2. An encoder runs the table of the widest set its CPU has and its
options leave on, so the tables never compete. A call runs a generated kernel when all of these hold:

- The CPU has AVX-512 F, BW, DQ and VL with GFNI, or AVX-512 F, BW and VL with neither form of GFNI,
  or AVX2 with neither form of GFNI (amd64); on arm64 it has Advanced SIMD with SHA3.
- The options of the encoder leave those features on.
- The call overwrites its outputs, or it accumulates into them. The generator writes both forms:
  the plain one overwrites, and the one whose name ends in `_xor` reads an output where it writes
  it and XORs its result into the bytes that stood there. A call takes the form that matches what
  it does with its outputs, and only where the table holds a row of that form of its shape.
- The table holds a row for the shape of the call.

A coefficient-bit row applies only when the parity matrix of the encoder is the default matrix, and
the call passes the parity rows of the encoder itself. Other calls of the shape take the table row.
The bytes after the last whole loop iteration go the way the package otherwise goes.

## How LLVM output enters the Go package

The Go assembler cannot read LLVM output, so `xtask lower` writes the machine code itself:

1. `mlir-opt` lowers the kernel to the LLVM dialect. `mlir-translate`, `opt -O3` and `llc` then
   compile it for the CPU model of the target: `sapphirerapids` for the kernels of GFNI,
   `skylake-avx512` for those of AVX-512 without GFNI, `haswell` for those of AVX2, and `cortex-x925`
   on arm64. `llc` is also told which feature flags the target may use, so that a kernel cannot
   reach an instruction its dispatch gate does not promise.
2. `llvm-mc` assembles the code and its constant pool together, so the code reaches the pool without
   a relocation.
3. The tool writes the bytes as `QUAD`, `LONG`, `WORD` and `BYTE` lines in a `NOSPLIT|NOFRAME`
   function. Each line carries the instruction as a comment.
4. A glue function with the Go signature loads the arguments into the registers of the C calling
   convention and calls the bytes. Its frame holds the deepest stack use of the kernel plus 128
   bytes, so Go grows the goroutine stack before the kernel runs.

The tool stops with an error when a kernel:

- holds a relocation or a branch out of its own code,
- writes R14 on amd64, which holds the Go goroutine pointer,
- writes x28 on arm64, which holds the Go goroutine pointer,
- changes x18, x26, x27, x29 or x30 on arm64 without restoring it.

Two runs of `lower` write the same bytes.

## Requirements

The kernels need these LLVM and MLIR tools: `mlir-opt`, `mlir-translate`, `opt`, `llc`, `llvm-mc`
and `llvm-objdump`, and `llvm-mca` for `search gen`. The tool takes them from the directory given
with `-llvm`, else from the `LLVM_BIN` environment variable, else from `PATH`.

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

## Adding a shape

1. Add the shape and its variants to the kernel table in `xtask/lower.go`.
2. Run `xtask lower`, then `xtask test`.
3. Time the variants with `BenchmarkGF256Kernel`, and add the fastest as a row of the dispatch
   table.

## Limits

- The dispatch tables hold 12x4, 10x4 and 4x4 on amd64, and 12x4 and 4x4 on arm64. Other shapes use
  the kernels of the package.
- Calls that add to their outputs run a kernel of the `_xor` family only where the table holds a row
  of that form of their shape; the rest go the way the package otherwise goes.
- The coefficient-bit kernels compute only the default 12+4 parity matrix.
- `lower` does not read `tuned.json`. The dispatch rows are set by hand.
- There is no SVE target. The AVX2 and AVX-512BW targets cover the coefficient-bit family only, and
  their tables hold the one row of 12x4, since a kernel of that family computes one fixed matrix.
