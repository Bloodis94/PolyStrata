#pragma once
// strata-poly's own KvCacheProvider (kv_cache_provider.hpp): a tree of immutable blocks named by a hash chain, in
// two tiers.  RAM holds a budget of blocks, least recently used out first (the deepest first among equals, so a
// shared trunk outlives its leaves); every block also goes to disk, in append-only segment files and an index, on
// a thread of its own.  A block that leaves RAM stays on disk.  At start the index is read, not the rows.
//
// Layout under DIR: <key>/index.bin (fixed records, each with its own checksum: a torn tail is cut at load),
// <key>/seg-NNNNNN.dat (the rows, back to back), <key>/usage.bin (last use and use count, written at exit),
// <key>/key.txt (the compatibility key in clear).  <key> is the first 64 bits of H(compatibility key) in hex, so
// caches of different models or settings live side by side.

#include "kv_cache_provider.hpp"

#include <cstdio>
#include <memory>
#include <string>

namespace strata::kvc {

struct BlockCacheOptions {
    std::string dir;                              ///< where the disk tier lives
    uint64_t ram_bytes = 4ull << 30;              ///< RAM tier budget
    uint64_t disk_bytes = 8ull << 30;             ///< disk tier budget: past it, new blocks stay in RAM only
    uint64_t segment_bytes = 1ull << 30;          ///< a segment file's size before the next one starts
    uint64_t sync_bytes = 64ull << 20;            ///< data written between two fdatasync()s of the writer
    bool sync = true;                             ///< fdatasync before an index record goes down
    FILE* log = nullptr;                          ///< where the cache says what it does (null: nowhere)
};

std::unique_ptr<KvCacheProvider> make_block_cache(const BlockCacheOptions& o);

/// XXH64, for the chain and the rows' checksums.
uint64_t xxh64(const void* data, size_t n, uint64_t seed);

}  // namespace strata::kvc
