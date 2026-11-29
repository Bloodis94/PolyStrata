#pragma once
// The contract between an engine and a cache of attention rows (KV), for the --block-cache path of strata-poly.
//
// No engine type crosses it: tokens (int32 ids), the rows as opaque bytes, and a compatibility key.  The engine
// cuts a sequence into blocks of grain() tokens, block i = tokens [grain*i, grain*(i+1)), and names block i by a
// chain of hashes, h_0 = H(compatibility key), h_i = H(h_{i-1} || tokens of block i): a block's id says the whole
// prefix up to its end.  The rows of a block are what the engine's save_rows() writes for those tokens; the cache
// never reads them.  Blocks are immutable: written once, never changed.  No recurrent state goes through here.
//
// Another cache replaces this one by implementing KvCacheProvider alone.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata::kvc {

/// A block's id: 128 bits of the hash chain.
struct BlockId {
    uint64_t lo = 0, hi = 0;
    bool operator==(const BlockId& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const BlockId& o) const { return !(*this == o); }
    bool null() const { return lo == 0 && hi == 0; }
};
struct BlockIdHash {
    size_t operator()(const BlockId& b) const { return (size_t) (b.lo ^ (b.hi * 0x9E3779B97F4A7C15ull)); }
};

/// What the engine declares once, before anything else.
struct Description {
    std::string compat_key;     ///< the model and every setting that changes what the rows' bytes mean
    uint64_t row_bytes = 0;     ///< bytes of one token's rows
    uint32_t grain = 128;       ///< tokens of a block
};

/// Bytes of a block's rows, made without being cleared: a block of Tiel's is 2.88 MB, and clearing it cost a pass
/// over memory that the copy filling it makes anyway.
class RowBuffer {
public:
    explicit RowBuffer(size_t n) : p_(new uint8_t[n]), n_(n) {}
    uint8_t* data() { return p_.get(); }
    const uint8_t* data() const { return p_.get(); }
    size_t size() const { return n_; }
    const uint8_t* begin() const { return p_.get(); }
    const uint8_t* end() const { return p_.get() + n_; }
    bool operator==(const RowBuffer& o) const { return n_ == o.n_ && std::memcmp(p_.get(), o.p_.get(), n_) == 0; }
    bool operator!=(const RowBuffer& o) const { return !(*this == o); }

private:
    std::unique_ptr<uint8_t[]> p_;
    size_t n_;
};
/// The rows of a block in RAM, grain * row_bytes long.  Shared, never written once made.
using Rows = std::shared_ptr<const RowBuffer>;
inline std::shared_ptr<RowBuffer> make_rows(size_t n) { return std::make_shared<RowBuffer>(n); }

/// Node flags (one byte of the node's metadata).
enum : uint8_t {
    kFromReplay = 1,   ///< the block's rows were computed after a replay: from a rebuilt, not an exact, state
};

/// The reserved per-node metadata of hint(): successors seen, an intent vector, ...  Not read by v1.
constexpr size_t kHintBytes = 32;

/// A fetch in flight.  wait(i) blocks until block i of the fetch is in RAM and returns its rows, or null when it
/// is not there (gone, unreadable, its checksum wrong).  A null ends what the fetch can give: the blocks after it
/// are not a prefix any more.  Safe to call from any thread.
class Fetch {
public:
    virtual ~Fetch() = default;
    virtual size_t size() const = 0;
    virtual Rows wait(size_t i) = 0;
    /// The time the fetch's thread spent on it so far, in ms.
    virtual double busy_ms() const = 0;
};

struct ProviderStats {
    uint64_t nodes = 0, ram_nodes = 0, disk_nodes = 0, from_replay = 0;
    uint64_t ram_bytes = 0, disk_bytes = 0;
    uint64_t puts = 0, put_dropped = 0, writes = 0, write_errors = 0, ram_evictions = 0;
    uint64_t fetch_ram = 0, fetch_disk = 0, fetch_bad = 0;
    uint64_t queued = 0;   ///< puts not on disk yet
};

class KvCacheProvider {
public:
    virtual ~KvCacheProvider() = default;
    /// The engine says what it is.  False (with why): the cache cannot serve it.
    virtual bool describe(const Description& d, std::string& why) = 0;
    /// The ids of the whole blocks among n tokens: floor(n / grain) of them, the hash chain.
    virtual std::vector<BlockId> chain(const int32_t* ids, size_t n) const = 0;
    /// How many blocks from the start of ids (n tokens) the cache has, consecutive.  Metadata only.
    virtual size_t match(const int32_t* ids, size_t n) = 0;
    /// Whether the cache has the block.
    virtual bool has(const BlockId& b) const = 0;
    /// Bring the rows of the blocks to RAM, in order, on the cache's own thread.  Returns at once.
    virtual std::shared_ptr<Fetch> fetch(const std::vector<BlockId>& blocks) = 0;
    /// Keep a block: its id, its parent's (null for block 0), its depth (block index), flags, and its rows.  Returns
    /// at once; the write to disk is deferred to the cache's thread, and a write error stays there.
    virtual void put(const BlockId& b, const BlockId& parent, uint32_t depth, uint8_t flags, Rows rows) = 0;
    /// Optional metadata for a node (kHintBytes at most); v1 keeps it, nothing reads it.
    virtual void hint(const BlockId& b, const uint8_t* data, size_t n) = 0;
    /// Waits until every put so far is on disk (or failed).  For tests and shutdown.
    virtual void flush() = 0;
    virtual ProviderStats stats() const = 0;
};

}  // namespace strata::kvc
