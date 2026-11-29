// The block cache without a GPU: the hash chain, the index, the RAM tier's evictions, the disk tier read back after
// the cache (the process's part of it) starts again, a damaged block, a torn index, a full disk tier and a write
// that fails.  block_cache_test [DIR]: DIR (default /dev/shm/block_cache_test) is emptied first and at the end.

#include "block_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

using namespace strata::kvc;
namespace fs = std::filesystem;

static int failures = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
            ++failures;                                                           \
        }                                                                         \
    } while (0)

static const uint64_t kRow = 64;   // bytes per token: a block is 8 KiB
static const uint32_t kGrain = 128;
static const uint64_t kBlock = kRow * kGrain;

static Description desc(const std::string& key = "model-A kv=f16") { return {key, kRow, kGrain}; }

static std::vector<int32_t> tokens(size_t n, uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<int32_t> t(n);
    for (auto& x : t) x = (int32_t) (g() % 150000);
    return t;
}

// the rows a block "has": a function of its id, so a block read back can be checked
static Rows rows_of(const BlockId& b) {
    auto v = std::make_shared<std::vector<uint8_t>>(kBlock);
    std::mt19937_64 g(b.lo ^ b.hi);
    for (size_t i = 0; i < kBlock; i += 8) {
        const uint64_t x = g();
        std::memcpy(v->data() + i, &x, 8);
    }
    return v;
}

static std::unique_ptr<KvCacheProvider> open_cache(const std::string& dir, uint64_t ram_blocks, uint64_t disk_blocks,
                                                   const Description& d = desc()) {
    BlockCacheOptions o;
    o.dir = dir;
    o.ram_bytes = ram_blocks * kBlock;
    o.disk_bytes = disk_blocks * kBlock;
    o.segment_bytes = 16 * kBlock;   // several segments
    o.sync_bytes = 4 * kBlock;
    o.log = stderr;
    auto c = make_block_cache(o);
    std::string why;
    if (!c->describe(d, why)) {
        std::fprintf(stderr, "describe: %s\n", why.c_str());
        std::exit(2);
    }
    return c;
}

static void put_all(KvCacheProvider& c, const std::vector<int32_t>& t, uint8_t flags = 0) {
    const auto ch = c.chain(t.data(), t.size());
    for (size_t i = 0; i < ch.size(); ++i) c.put(ch[i], i ? ch[i - 1] : BlockId{}, (uint32_t) i, flags, rows_of(ch[i]));
}

static bool fetch_ok(KvCacheProvider& c, const std::vector<BlockId>& ids) {
    auto f = c.fetch(ids);
    for (size_t i = 0; i < ids.size(); ++i) {
        Rows r = f->wait(i);
        if (!r || *r != *rows_of(ids[i])) return false;
    }
    return true;
}

static std::string key_dir(const std::string& root) {
    for (const auto& e : fs::directory_iterator(root))
        if (e.is_directory()) return e.path().string();
    return {};
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "/dev/shm/block_cache_test";
    fs::remove_all(root);

    // ---- the hash chain
    {
        auto c = open_cache(root + "/chain", 100, 100);
        auto other = open_cache(root + "/chain2", 100, 100, desc("model-B kv=f16"));
        const auto t = tokens(1000, 1);
        const auto a = c->chain(t.data(), t.size());
        CHECK(a.size() == 1000 / kGrain);   // 7 whole blocks, the tail is none
        const auto p = c->chain(t.data(), 3 * kGrain + 5);
        CHECK(p.size() == 3);
        for (size_t i = 0; i < p.size(); ++i) CHECK(p[i] == a[i]);   // a prefix's ids are the prefix of the ids
        auto t2 = t;
        t2[4 * kGrain + 17] ^= 1;   // one token of block 4
        const auto b = c->chain(t2.data(), t2.size());
        for (size_t i = 0; i < 4; ++i) CHECK(b[i] == a[i]);
        for (size_t i = 4; i < b.size(); ++i) CHECK(b[i] != a[i]);   // the change runs down the chain
        const auto o = other->chain(t.data(), t.size());
        CHECK(o[0] != a[0]);   // another key, another chain
        // the same tokens in another block place are another id (the chain carries the place)
        std::vector<int32_t> twice(t.begin(), t.begin() + kGrain);
        twice.insert(twice.end(), t.begin(), t.begin() + kGrain);
        const auto tw = c->chain(twice.data(), twice.size());
        CHECK(tw[0] != tw[1]);
    }

    // ---- index, match, has, fetch from RAM
    const std::string dir = root + "/main";
    const auto t = tokens(20 * kGrain + 50, 7);   // 20 blocks
    std::vector<BlockId> ids;
    {
        auto c = open_cache(dir, 100, 100);
        CHECK(c->match(t.data(), t.size()) == 0);
        put_all(*c, t, kFromReplay);
        ids = c->chain(t.data(), t.size());
        CHECK(c->match(t.data(), t.size()) == 20);
        CHECK(c->match(t.data(), 7 * kGrain + 3) == 7);
        auto t3 = t;
        t3[9 * kGrain] += 1;
        CHECK(c->match(t3.data(), t3.size()) == 9);
        CHECK(c->has(ids[19]));
        CHECK(fetch_ok(*c, ids));
        c->flush();
        const auto s = c->stats();
        CHECK(s.nodes == 20 && s.disk_nodes == 20 && s.ram_nodes == 20 && s.from_replay == 20);
        CHECK(s.fetch_disk == 0);
        // put of a block already there changes nothing (blocks are immutable)
        c->put(ids[0], {}, 0, 0, rows_of(ids[5]));
        CHECK(fetch_ok(*c, {ids[0]}));
        // a put of the wrong size is refused
        c->put(BlockId{1, 2}, {}, 0, 0, std::make_shared<std::vector<uint8_t>>(kBlock - 1));
        CHECK(!c->has(BlockId{1, 2}));
    }

    // ---- RAM tier: a budget of 5 blocks; the least recently used go, the deepest first among equals
    {
        const std::string d2 = root + "/evict";
        auto c = open_cache(d2, 5, 100);
        put_all(*c, t);
        c->flush();
        auto s = c->stats();
        CHECK(s.ram_nodes == 5);
        CHECK(s.disk_nodes == 20);
        CHECK(s.ram_evictions == 15);
        // the last five put are in RAM: fetching them reads no disk
        const uint64_t disk_before = s.fetch_disk;
        CHECK(fetch_ok(*c, std::vector<BlockId>(ids.begin() + 15, ids.end())));
        CHECK(c->stats().fetch_disk == disk_before);
        // the first ten come from disk, byte for byte
        CHECK(fetch_ok(*c, std::vector<BlockId>(ids.begin(), ids.begin() + 10)));
        s = c->stats();
        CHECK(s.fetch_disk == 10);
        CHECK(s.ram_nodes == 5);
        // they were fetched together (one stamp): the deepest of them left first, so the trunk 0..4 stays
        CHECK(fetch_ok(*c, std::vector<BlockId>(ids.begin(), ids.begin() + 5)));
        CHECK(c->stats().fetch_disk == 10);
        // a block leaving RAM stays on disk: everything still matches
        CHECK(c->match(t.data(), t.size()) == 20);
    }

    // ---- restart: the index comes back, the rows stay on disk until fetched
    {
        auto c = open_cache(dir, 100, 100);
        auto s = c->stats();
        CHECK(s.nodes == 20 && s.disk_nodes == 20 && s.ram_nodes == 0 && s.from_replay == 20);
        CHECK(c->match(t.data(), t.size()) == 20);
        CHECK(fetch_ok(*c, ids));
        CHECK(c->stats().fetch_disk == 20);
        // grow the tree: a branch off block 11
        auto t4 = t;
        for (size_t i = 12 * kGrain; i < t4.size(); ++i) t4[i] = (int32_t) (i % 1000);
        put_all(*c, t4);
        c->flush();
        CHECK(c->stats().nodes == 20 + 8);
    }
    {
        auto c = open_cache(dir, 100, 100);
        CHECK(c->stats().nodes == 28);
        auto t4 = t;
        for (size_t i = 12 * kGrain; i < t4.size(); ++i) t4[i] = (int32_t) (i % 1000);
        CHECK(c->match(t4.data(), t4.size()) == 20);
        CHECK(fetch_ok(*c, c->chain(t4.data(), t4.size())));
    }

    // ---- a damaged block: its fetch says no, and so does every block after it in that fetch
    {
        const std::string kd = key_dir(dir);
        // block 3's place: records are in put order, the first segment holds blocks 0..15
        const int fd = ::open((kd + "/seg-000000.dat").c_str(), O_RDWR);
        CHECK(fd >= 0);
        uint8_t x = 0;
        CHECK(::pread(fd, &x, 1, 3 * kBlock + 100) == 1);
        x ^= 0x5a;
        CHECK(::pwrite(fd, &x, 1, 3 * kBlock + 100) == 1);
        ::close(fd);
        auto c = open_cache(dir, 100, 100);
        auto f = c->fetch(ids);
        for (size_t i = 0; i < 3; ++i) CHECK(f->wait(i) && *f->wait(i) == *rows_of(ids[i]));
        CHECK(!f->wait(3));
        CHECK(!f->wait(4));
        CHECK(c->stats().fetch_bad == 1);
        CHECK(c->match(t.data(), t.size()) == 3);   // the damaged block left the tree
    }

    // ---- a torn index: half a record at its end is cut, the rest stays
    {
        const std::string kd = key_dir(dir);
        const auto before = fs::file_size(kd + "/index.bin");
        FILE* f = std::fopen((kd + "/index.bin").c_str(), "ab");
        std::vector<uint8_t> junk(70, 0xab);
        std::fwrite(junk.data(), 1, junk.size(), f);
        std::fclose(f);
        auto c = open_cache(dir, 100, 100);
        // the damaged block's record is whole: it is back in the tree until a fetch reads it again
        CHECK(c->stats().nodes == 28);
        CHECK(fs::file_size(kd + "/index.bin") == before);
    }

    // ---- the disk tier full: blocks past it live in RAM only, and leave the cache when RAM lets them go
    {
        auto c = open_cache(root + "/full", 4, 10);
        put_all(*c, t);
        c->flush();
        auto s = c->stats();
        CHECK(s.disk_nodes == 10);
        CHECK(s.put_dropped == 10);
        CHECK(s.ram_nodes <= 4);
        CHECK(s.disk_bytes <= 10 * kBlock);
    }

    // ---- a write that fails: put() returns as ever, the blocks stay in RAM, nothing throws
    {
        const std::string d5 = root + "/broken";
        {
            auto c = open_cache(d5, 100, 100);   // makes the key's folder
        }
        const std::string kd = key_dir(d5);
        fs::create_directories(kd + "/seg-000000.dat");   // a folder where the segment goes: open() fails
        auto c = open_cache(d5, 100, 100);
        put_all(*c, t);
        c->flush();
        auto s = c->stats();
        CHECK(s.write_errors == 20);
        CHECK(s.disk_nodes == 0);
        CHECK(s.ram_nodes == 20);
        CHECK(c->match(t.data(), t.size()) == 20);
        CHECK(fetch_ok(*c, ids));
    }

    fs::remove_all(root);
    if (failures) {
        std::fprintf(stderr, "block_cache_test: %d failures\n", failures);
        return 1;
    }
    std::printf("block_cache_test: all passed\n");
    return 0;
}
