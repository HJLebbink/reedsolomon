//go:build !nounsafe && !gccgo && !appengine

/**
 * Reed-Solomon Coding over 8-bit values.
 *
 * Copyright 2023, Klaus Post
 */

package reedsolomon

import (
	"unsafe"
)

const unsafeEnabled = true

const (
	// alignEach is the granularity of the capacity of a shard, and alignStart
	// is the alignment every shard start gets, both in bytes.
	alignEach  = 64
	alignStart = 64

	// pageSize is the stride at which every shard of a block starts at the same
	// offset in a page. minPadded is the smallest shard size that gets padding.
	// shardPad is the distance added between two such shards: one page moves
	// them apart in the large caches and one cache line in the small ones.
	pageSize  = 4096
	minPadded = 16 << 10
	shardPad  = pageSize + alignStart
)

// AllocAligned allocates 'shards' slices, with 'each' bytes.
// Each slice will start on a 64 byte aligned boundary.
func AllocAligned(shards, each int) [][]byte {
	if false {
		res := make([][]byte, shards)
		for i := range res {
			res[i] = make([]byte, each)
		}
		return res
	}
	return allocAlignedGap(shards, each, shardGap(shards, each))
}

// shardGap is the number of bytes of padding to put between two shards of one
// block.
//
// All shards of a call share one allocation, so the distance between two shard
// starts is their common stride. When that stride is a multiple of the page
// size, every shard of the call starts at the same offset within a page and
// competes for the same cache sets of every level, which costs more than the
// padding does. Those shards are moved apart by shardPad. Other strides keep
// their layout, and so do a single shard, which has no other shard to collide
// with, and shards below minPadded, which fit in the small caches together.
func shardGap(shards, each int) int {
	if shards < 2 {
		return 0
	}
	eachAligned := ((each + alignEach - 1) / alignEach) * alignEach
	if eachAligned < minPadded || eachAligned&(pageSize-1) != 0 {
		return 0
	}
	return shardPad
}

// allocAlignedGap lays 'shards' slices of 'each' bytes out in one block, gap
// bytes apart. The gap must be a multiple of the alignment, which keeps every
// shard start on a 64 byte boundary. The capacity of a shard stays its size
// rounded up to 64 bytes, which is never more than the distance to the next
// shard, so appending past the length of a shard copies it instead of writing
// into the shard that follows it.
func allocAlignedGap(shards, each, gap int) [][]byte {
	eachAligned := ((each + alignEach - 1) / alignEach) * alignEach
	stride := eachAligned + gap
	total := make([]byte, stride*shards+63)
	align := uint(uintptr(unsafe.Pointer(&total[0]))) & (alignStart - 1)
	if align > 0 {
		total = total[alignStart-align:]
	}
	res := make([][]byte, shards)
	for i := range res {
		res[i] = total[:each:eachAligned]
		total = total[stride:]
	}
	return res
}

// load64 will load from b at index i.
func load64[I indexer](b []byte, i I) uint64 {
	//return binary.LittleEndian.Uint64(b[i:])
	//return *(*uint64)(unsafe.Pointer(&b[i]))
	return *(*uint64)(unsafe.Add(unsafe.Pointer(unsafe.SliceData(b)), i))
}

// Store64 will store v at b.
func store64[I indexer](b []byte, v uint64, i I) {
	//binary.LittleEndian.PutUint64(b[i:], v)
	*(*uint64)(unsafe.Add(unsafe.Pointer(unsafe.SliceData(b)), i)) = v
}

// load16 will load from b at index i.
func load16[I indexer](b []byte, i I) uint16 {
	//return binary.LittleEndian.Uint64(b[i:])
	//return *(*uint64)(unsafe.Pointer(&b[i]))
	return *(*uint16)(unsafe.Add(unsafe.Pointer(unsafe.SliceData(b)), i))
}

// Store16 will store v at b.
func store16[I indexer](b []byte, v uint16, i I) {
	//binary.LittleEndian.PutUint64(b[i:], v)
	*(*uint16)(unsafe.Add(unsafe.Pointer(unsafe.SliceData(b)), i)) = v
}

func load8[I indexer](b []byte, i I) uint8 {
	return *(*uint8)(unsafe.Add(unsafe.Pointer(unsafe.SliceData(b)), i))
}

func store8[I indexer](b []byte, v uint8, i I) {
	*(*uint8)(unsafe.Add(unsafe.Pointer(unsafe.SliceData(b)), i)) = v
}
