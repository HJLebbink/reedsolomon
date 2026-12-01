// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// gf256DiffFamilies are the kernel families of amd64 whose dispatch the differential tests walk: the
// AVX-512 kernels an encoder runs by default, and the AVX2 kernels of the encoder that stops at AVX2.
// The second family names the rows of the first as foreign, because an encoder that has no GFNI rows
// must not reach one.
func gf256DiffFamilies() []gf256DiffFamily {
	return []gf256DiffFamily{
		{
			name:    "gfni512",
			present: func() bool { return gf256CPU && defaultOptions.useAvx512GFNI },
			tables:  func() []gf256KernelEntry { return gf256Table },
		},
		{
			name:    "avx2",
			opts:    []Option{WithGFNI(false), WithAVX512(false), WithAVXGFNI(false)},
			present: func() bool { return gf256Avx2CPU && codeGen && pshufb && defaultOptions.useAVX2 },
			tables:  func() []gf256KernelEntry { return gf256Avx2Table },
			foreign: gf256DiffNamesOf(gf256Table),
		},
	}
}

// gf256DiffAllTables returns every dispatch table of the machine.
func gf256DiffAllTables() [][]gf256KernelEntry {
	return [][]gf256KernelEntry{gf256Table, gf256Avx2Table}
}
