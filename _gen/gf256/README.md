# GF(2^8) kernels from MLIR

This directory holds the sources and the tool that write the GF(2^8) matrix kernels in the files
`galois_gf256*_amd64.*` and `galois_gf256*_arm64.*` of the package. GF(2^8) is the byte arithmetic
of Reed-Solomon codes. Each kernel multiplies a matrix of coefficients by a set of input shards and
writes the output shards.

The generated files are committed. Building and using the package needs Go only. Only someone who
changes or regenerates the kernels needs the LLVM tools.

## Contents

| Path                | Holds                                                       |
| ------------------- | ----------------------------------------------------------- |
| `mlir/body.mlir`    | the kernel body that every shape and target shares          |
| `mlir/common.mlir`  | address helpers that the body and the targets use           |
| `mlir/gfni512.mlir` | the loads, stores and multiplies of the AVX-512 GFNI target |
| `mlir/neon.mlir`    | the loads, stores and multiplies of the NEON target         |
| `xtask/`            | the developer tool that lowers, tests, times and searches   |
| `tuned.json`        | the fastest variant per shape that `xtask search` measured  |

## Kernel families

| Family          | Names                                                             | Coefficients                                        |
| --------------- | ----------------------------------------------------------------- | --------------------------------------------------- |
| Table           | `mulGFNI_<I>x<O>_64_mlir_u<U><P>`, `mulNeon_<I>x<O>_mlir_u<U><P>` | any matrix, passed in each call                     |
| Coefficient-bit | `mulGFNI_12x4_64_cbit_u<U>`, `mulNeon_12x4_cbit_u<U>`             | the default 12+4 parity matrix, built into the code |

The parts of a name:

- `<I>` and `<O>` are the counts of inputs and outputs.
- `<U>` is the count of data vectors per input in one loop iteration. A vector is 64 bytes on
  AVX-512 and 16 bytes on NEON.
- `<P>` is `h` when the kernel loads the coefficients once before the loop, and `l` when it loads
  them inside the loop.

A table kernel multiplies each input by each coefficient. On AVX-512 that is one `vgf2p8affineqb`
per input and output. On NEON it is two `tbl` lookups, one for the low and one for the high 4 bits
of each byte.

A coefficient-bit kernel writes each output as the sum over k of 2^k times y(k). Here y(k) is the
XOR of the inputs whose coefficient has bit k set. The tool shares XORs between the rows with a
greedy XOR network, and it sums the terms with Horner's rule. For the 12+4 matrix this takes 66 XORs
and 20 multiplies by 2 per vector. A multiply by 2 is one GFNI instruction on AVX-512 and a few
plain instructions on NEON.

## How the package uses them

The tables in `galois_gf256_dispatch_amd64.go` and `galois_gf256_dispatch_arm64.go` name the kernel
each shape runs. A call runs a generated kernel when all of these hold:

- The CPU has AVX-512 F, BW, DQ and VL with GFNI (amd64), or Advanced SIMD with SHA3 (arm64).
- The options of the encoder leave those features on.
- The call overwrites its outputs. The kernels have no form that adds to them.
- The table holds a row for the shape of the call.

A coefficient-bit row applies only when the parity matrix of the encoder is the default matrix, and
the call passes the parity rows of the encoder itself. Other calls of the shape take the table row.
The bytes after the last whole loop iteration go the way the package otherwise goes.

## How LLVM output enters the Go package

The Go assembler cannot read LLVM output, so `xtask lower` writes the machine code itself:

1. `mlir-opt` lowers the kernel to the LLVM dialect. `mlir-translate`, `opt -O3` and `llc` then
   compile it for the CPU model of the target: `sapphirerapids` on amd64, `cortex-x925` on arm64.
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
| `search` | finds the fastest variant per shape (`gen`, `pick`, `clean`) and records it               |

## Adding a shape

1. Add the shape and its variants to the kernel table in `xtask/lower.go`.
2. Run `xtask lower`, then `xtask test`.
3. Time the variants with `BenchmarkGF256Kernel`, and add the fastest as a row of the dispatch
   table.

## Limits

- The dispatch tables hold 12x4, 10x4 and 4x4 on amd64, and 12x4 and 4x4 on arm64. Other shapes use
  the kernels of the package.
- Calls that add to their outputs use the kernels of the package.
- The coefficient-bit kernels compute only the default 12+4 parity matrix.
- `lower` does not read `tuned.json`. The dispatch rows are set by hand.
- There is no AVX2 or SVE target.
