// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import "bytes"

// The dispatch of the GF(2^8) matrix kernels that the MLIR lowering writes. The table of each
// architecture names the kernel a shape runs. galois_gf256_none.go stands in for this file
// where those kernels are not built.

// gf256KernelEntry is one row of the dispatch table of an architecture.
type gf256KernelEntry struct {
	// name is the name of the generated function the row selects.
	name string
	// inputs and outputs is the shape of the multiply: the count of input shards the
	// coefficient rows span and the count of output shards they write.
	inputs, outputs int
	// bytes is the bytes one iteration of the block loop covers: the vector size of the
	// target times the data vectors per input, which the name of the kernel spells u1, u2
	// or u4. A call of n bytes writes n with the low bits of that count dropped, so the
	// bytes of an output beyond that keep what they held.
	bytes int
	// cbit marks the kernels that hold the coefficients of the default matrix of their
	// shape inside themselves, the cbitMatrix table of that shape. Such a kernel computes
	// the parity of that matrix and nothing else, so it may only run when the coefficient
	// rows of the call are the parity rows of an encoder of that shape whose parity is
	// that matrix.
	cbit bool
	// add marks the kernels that XOR what they write into the bytes their outputs already
	// hold instead of overwriting them. Such a kernel serves a call that accumulates into
	// its outputs and a kernel without it a call that clears them; see gf256Run.
	add bool
	// kernel is the generated function. gf256Call of the architecture builds its matrix,
	// which a cbit kernel does not read. n is a multiple of bytes.
	kernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)
	// tail is the masked kernel of the row: the same shape over the bytes the kernel leaves
	// below its last whole iteration, reading and writing no byte beyond the range it is
	// given. nil is the common case, where those bytes go the way the package otherwise goes.
	tail func(matrix []gf256Matrix, in, out [][]byte, start, n int)
}

// gf256Setup records in the encoder the choice of the table that depends on its matrix
// alone, so that a call only reads it back. New calls it.
func gf256Setup(r *reedSolomon) {
	if r.gf256Rows() != nil {
		r.gf256Fixed = gf256FixedParity(r.parity, r.dataShards, r.parityShards)
	}
}

// gf256KernelFor returns the row of table that computes the multiply of a call, or nil
// when no row does. inputs by outputs is the shape of the call and rows its coefficient rows.
// fixed tells that the rows are the parity rows of an encoder whose parity is the matrix the
// cbit kernels hold, which is what lets such a kernel serve the call. clear tells that the
// call clears its outputs before the multiply: such a call takes a row whose kernels
// overwrite them, and a call that keeps what they hold takes one whose kernels XOR into them.
func gf256KernelFor(table []gf256KernelEntry, inputs, outputs int, rows [][]byte, fixed, clear bool) *gf256KernelEntry {
	// The package only ever clears the outputs of a shape this wide, and a kernel that
	// overwrites its outputs needs that of the range it wrote.
	if inputs+outputs < codeGenMinShards || len(rows) < outputs {
		return nil
	}
	for _, row := range rows[:outputs] {
		if len(row) < inputs {
			return nil
		}
	}
	for i := range table {
		k := &table[i]
		if k.inputs != inputs || k.outputs != outputs || (k.cbit && !fixed) || k.add == clear {
			continue
		}
		return k
	}
	return nil
}

// gf256Run runs the generated kernel of the shape over the bytes [start, stop) of a call and
// returns the first byte it did not write. ok is false when the call must go the way the
// package otherwise goes. A call that clears its outputs runs a kernel that overwrites them,
// and a call that accumulates into them runs one that XORs its result into the bytes that
// stood there.
func (r *reedSolomon) gf256Run(matrixRows, inputs, outputs [][]byte, start, stop int, clear bool) (next int, ok bool) {
	rows := r.gf256Rows()
	if rows == nil {
		return start, false
	}
	// A cbit row computes the default matrix of its own shape, so the call has to span the whole
	// shape of the encoder as well as pass its parity rows.
	fixed := r.gf256Fixed && len(inputs) == r.dataShards && len(outputs) == r.parityShards &&
		gf256AreParity(matrixRows, r.parity)
	k := gf256KernelFor(rows, len(inputs), len(outputs), matrixRows, fixed, clear)
	if k == nil || stop-start < k.bytes {
		return start, false
	}
	n := (stop - start) &^ (k.bytes - 1)
	if k.tail != nil {
		// The masked kernel takes the bytes the kernel of the row leaves below its last whole
		// iteration, so the call covers the whole range and the byte loop is skipped.
		n = stop - start
	}
	if raceEnabled {
		raceReadSlices(inputs, start, n)
		if k.add {
			// The kernel reads every byte of the range it writes.
			raceReadSlices(outputs, start, n)
		}
		raceWriteSlices(outputs, start, n)
	}
	r.gf256Call(k, matrixRows, inputs, outputs, start, n)
	return start + n, true
}

// gf256FixedParity reports whether the parity rows of an encoder of inputs data shards and outputs
// parity shards are the parity rows of the default matrix of that shape, which are the only rows
// the kernels of the cbit family of the shape compute. It is false for a shape that has no table.
func gf256FixedParity(parity [][]byte, inputs, outputs int) bool {
	table := gf256CbitTable(inputs, outputs)
	if table == nil || len(parity) != len(table) {
		return false
	}
	for i := range parity {
		if !bytes.Equal(parity[i], table[i]) {
			return false
		}
	}
	return true
}

// gf256AreParity reports whether rows are the parity rows of an encoder themselves, the same
// backing arrays, so that a kernel that holds the coefficients of those rows computes exactly
// the multiply the call asks for.
func gf256AreParity(rows, parity [][]byte) bool {
	if len(rows) != len(parity) {
		return false
	}
	for i := range rows {
		if len(rows[i]) == 0 || len(rows[i]) != len(parity[i]) {
			return false
		}
		if &rows[i][0] != &parity[i][0] {
			return false
		}
	}
	return true
}
