// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// gf256DiffFamilies is the kernel family of arm64 whose dispatch the differential tests walk: the
// NEON kernels, which the table runs wherever the CPU has SVE, since SVE runs at 128 bits here.
func gf256DiffFamilies() []gf256DiffFamily {
	return []gf256DiffFamily{
		{
			name:    "neon",
			present: func() bool { return gf256CPU && defaultOptions.useNEON },
			tables:  func() []gf256KernelEntry { return gf256Table },
		},
	}
}

// gf256DiffAllTables returns every dispatch table of the machine.
func gf256DiffAllTables() [][]gf256KernelEntry {
	return [][]gf256KernelEntry{gf256Table}
}
