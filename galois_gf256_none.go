// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build appengine || noasm || nogen || nopshufb || !gc || !(amd64 || arm64)

package reedsolomon

// gf256Setup does nothing where the generated GF(2^8) matrix kernels are not built.
func gf256Setup(*reedSolomon) {}

// gf256Run leaves every call to the other kernels of the package where the generated GF(2^8)
// matrix kernels are not built.
func (r *reedSolomon) gf256Run(_, _, _ [][]byte, start, _ int, _ bool) (next int, ok bool) {
	return start, false
}
