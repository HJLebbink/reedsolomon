// Copyright 2026, Klaus Post/Minio Inc. See LICENSE for details.

//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "testing"

// gf256DiffFamilies is the kernel families of arm64 whose dispatch the differential tests walk. The
// neon family is the table of the cores with SHA3, which runs even where the CPU has SVE, since SVE
// runs at 128 bits here. The neonnosha3 family is the table of the cores without SHA3. Its gate
// forces that table, so the sweep also runs it on a core that has SHA3. Each family rules out the
// rows of the other, so a sweep also checks which table a call reached.
func gf256DiffFamilies() []gf256DiffFamily {
	return []gf256DiffFamily{
		{
			name:    "neon",
			present: func() bool { return gf256CPU && defaultOptions.useNEON },
			tables:  func() []gf256KernelEntry { return gf256Table },
			foreign: gf256DiffNamesOf(gf256NoSHA3Table),
		},
		{
			name:    "neonnosha3",
			present: func() bool { return gf256NoSHA3CPU && defaultOptions.useNEON },
			tables:  func() []gf256KernelEntry { return gf256NoSHA3Table },
			foreign: gf256DiffNamesOf(gf256Table),
			gate:    func(t testing.TB) { forceGF256Rows(t, gf256RowsNoSHA3) },
		},
	}
}

// gf256DiffAllTables returns every dispatch table of the machine.
func gf256DiffAllTables() [][]gf256KernelEntry {
	return [][]gf256KernelEntry{gf256Table, gf256NoSHA3Table}
}
