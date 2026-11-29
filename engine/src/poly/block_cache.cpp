// The block cache of block_cache.hpp.  Two threads of its own: the writer (put's disk half) and the fetcher (rows
// from disk to RAM).  Neither ever holds the mutex while it does I/O, so match(), has(), put() and fetch() on the
// request's thread wait for a map lookup at most.

#include "block_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

namespace strata::kvc {

// ---------------------------------------------------------------------------------------------------------- XXH64
namespace {
constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                   P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
inline uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t round1(uint64_t acc, uint64_t in) { return rotl(acc + in * P2, 31) * P1; }
inline uint64_t merge(uint64_t acc, uint64_t v) { return (acc ^ round1(0, v)) * P1 + P4; }
}  // namespace

uint64_t xxh64(const void* data, size_t len, uint64_t seed) {
    const uint8_t* p = (const uint8_t*) data;
    const uint8_t* end = p + len;
    uint64_t h;
    if (len >= 32) {
        uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        const uint8_t* limit = end - 32;
        do {
            v1 = round1(v1, rd64(p));
            v2 = round1(v2, rd64(p + 8));
            v3 = round1(v3, rd64(p + 16));
            v4 = round1(v4, rd64(p + 24));
            p += 32;
        } while (p <= limit);
        h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
        h = merge(h, v1);
        h = merge(h, v2);
        h = merge(h, v3);
        h = merge(h, v4);
    } else {
        h = seed + P5;
    }
    h += (uint64_t) len;
    while (p + 8 <= end) {
        h ^= round1(0, rd64(p));
        h = rotl(h, 27) * P1 + P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h ^= (uint64_t) rd32(p) * P1;
        h = rotl(h, 23) * P2 + P3;
        p += 4;
    }
    while (p < end) {
        h ^= (*p) * P5;
        h = rotl(h, 11) * P1;
        ++p;
    }
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

namespace {

constexpr uint64_t kSeedLo = 0x626c6f636b2d6c6full, kSeedHi = 0x626c6f636b2d6869ull, kSeedSum = 0x726f77732d73756dull;
constexpr uint64_t kIndexMagic = 0x3130584449434253ull;   // "SBCIDX01"
constexpr uint64_t kRecMagic = 0x4345524b434f4c42ull;     // "BLOCKREC"
constexpr uint64_t kUsageMagic = 0x3130454741535542ull;   // "BUSAGE01"

BlockId h128(const void* p, size_t n) { return {xxh64(p, n, kSeedLo), xxh64(p, n, kSeedHi)}; }

struct IndexHeader {
    uint64_t magic, key_lo, key_hi, row_bytes;
    uint32_t grain, version;
    uint64_t check;
};
static_assert(sizeof(IndexHeader) == 48);

struct Rec {
    uint64_t magic;
    BlockId id, parent;
    uint32_t depth;
    uint8_t flags, pad[3];
    uint32_t seg, pad2;
    uint64_t off, len, sum;
    uint8_t hint[kHintBytes];
    uint64_t spare;
    uint64_t check;   // xxh64 of the bytes before it
};
static_assert(sizeof(Rec) == 128);

struct Node {
    BlockId parent;
    uint32_t depth = 0;
    uint8_t flags = 0;
    std::array<uint8_t, kHintBytes> hint{};
    Rows ram;
    bool on_disk = false, queued = false;
    uint32_t seg = 0;
    uint64_t off = 0, len = 0, sum = 0;
    uint64_t last_use = 0;
    uint32_t uses = 0;
};

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// The cache's threads give way to the request's: lower CPU priority, and the best-effort I/O class's lowest level.
void background_priority() {
    const pid_t tid = (pid_t) syscall(SYS_gettid);
    setpriority(PRIO_PROCESS, (id_t) tid, 10);
    syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, tid, (2 << 13) | 7);
}

bool pwrite_all(int fd, const uint8_t* p, size_t n, uint64_t off) {
    while (n > 0) {
        const ssize_t w = ::pwrite(fd, p, n, (off_t) off);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w, n -= (size_t) w, off += (uint64_t) w;
    }
    return true;
}
bool pread_all(int fd, uint8_t* p, size_t n, uint64_t off) {
    while (n > 0) {
        const ssize_t r = ::pread(fd, p, n, (off_t) off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r, n -= (size_t) r, off += (uint64_t) r;
    }
    return true;
}

class BlockCache;

class FetchImpl final : public Fetch {
public:
    explicit FetchImpl(std::vector<BlockId> ids) : ids_(std::move(ids)), rows_(ids_.size()), state_(ids_.size(), 0) {}
    size_t size() const override { return ids_.size(); }
    Rows wait(size_t i) override {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [&] { return i >= ids_.size() || state_[i] != 0 || bad_at_ <= i; });
        if (i >= ids_.size() || bad_at_ <= i) return nullptr;
        return state_[i] == 1 ? rows_[i] : nullptr;
    }
    double busy_ms() const override { return busy_ms_.load(); }

    void give(size_t i, Rows r) {
        {
            std::lock_guard<std::mutex> l(m_);
            if (r) rows_[i] = std::move(r), state_[i] = 1;
            else state_[i] = 2, bad_at_ = std::min(bad_at_, i);
        }
        cv_.notify_all();
    }
    bool done(size_t i) const {
        std::lock_guard<std::mutex> l(m_);
        return state_[i] != 0 || bad_at_ <= i;
    }

    std::vector<BlockId> ids_;
    std::atomic<double> busy_ms_{0.0};

private:
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::vector<Rows> rows_;
    std::vector<uint8_t> state_;   // 0 pending, 1 there, 2 missing
    size_t bad_at_ = SIZE_MAX;
};

class BlockCache final : public KvCacheProvider {
public:
    explicit BlockCache(const BlockCacheOptions& o) : o_(o) {}
    ~BlockCache() override {
        {
            std::lock_guard<std::mutex> l(m_);
            quit_ = true;
        }
        wcv_.notify_all();
        fcv_.notify_all();
        if (writer_.joinable()) writer_.join();
        if (fetcher_.joinable()) fetcher_.join();
        if (described_) save_usage();
        for (auto& [_, fd] : seg_fd_) ::close(fd);
        if (index_fd_ >= 0) ::close(index_fd_);
    }

    bool describe(const Description& d, std::string& why) override {
        if (described_) {
            why = "describe() was called already";
            return false;
        }
        if (d.row_bytes == 0 || d.grain == 0) {
            why = "no rows to keep";
            return false;
        }
        d_ = d;
        h0_ = h128(d.compat_key.data(), d.compat_key.size());
        block_bytes_ = (uint64_t) d.grain * d.row_bytes;
        char hex[17];
        std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) h0_.lo);
        dir_ = std::filesystem::path(o_.dir) / hex;
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            why = "cannot make " + dir_.string() + ": " + ec.message();
            return false;
        }
        if (FILE* f = std::fopen((dir_ / "key.txt").c_str(), "w")) {
            std::fprintf(f, "%s\nrow_bytes=%llu grain=%u\n", d.compat_key.c_str(), (unsigned long long) d.row_bytes,
                         d.grain);
            std::fclose(f);
        }
        if (!load_index(why)) return false;
        load_usage();
        described_ = true;
        writer_ = std::thread([this] { write_loop(); });
        fetcher_ = std::thread([this] { fetch_loop(); });
        return true;
    }

    std::vector<BlockId> chain(const int32_t* ids, size_t n) const override {
        const size_t g = d_.grain, blocks = n / g;
        std::vector<BlockId> out(blocks);
        std::vector<uint8_t> buf(16 + g * 4);
        BlockId h = h0_;
        for (size_t i = 0; i < blocks; ++i) {
            std::memcpy(buf.data(), &h.lo, 8);
            std::memcpy(buf.data() + 8, &h.hi, 8);
            std::memcpy(buf.data() + 16, ids + i * g, g * 4);
            h = h128(buf.data(), buf.size());
            out[i] = h;
        }
        return out;
    }

    size_t match(const int32_t* ids, size_t n) override {
        const std::vector<BlockId> c = chain(ids, n);
        std::lock_guard<std::mutex> l(m_);
        size_t k = 0;
        while (k < c.size() && nodes_.count(c[k])) ++k;
        return k;
    }

    bool has(const BlockId& b) const override {
        std::lock_guard<std::mutex> l(m_);
        return nodes_.count(b) != 0;
    }

    std::shared_ptr<Fetch> fetch(const std::vector<BlockId>& blocks) override {
        auto f = std::make_shared<FetchImpl>(blocks);
        bool pending = false;
        {
            std::lock_guard<std::mutex> l(m_);
            const uint64_t now = ++clock_;
            for (size_t i = 0; i < blocks.size(); ++i) {
                auto it = nodes_.find(blocks[i]);
                if (it == nodes_.end()) {
                    f->give(i, nullptr);
                    break;
                }
                Node& n = it->second;
                n.last_use = now;
                ++n.uses;
                if (n.ram) {
                    ++st_.fetch_ram;
                    f->give(i, n.ram);
                } else {
                    pending = true;
                }
            }
            if (pending) fq_.push_back(f);
        }
        if (pending) fcv_.notify_one();
        return f;
    }

    void put(const BlockId& b, const BlockId& parent, uint32_t depth, uint8_t flags, Rows rows) override {
        if (!rows || rows->size() != block_bytes_) return;
        {
            std::lock_guard<std::mutex> l(m_);
            ++st_.puts;
            if (nodes_.count(b)) return;
            Node& n = nodes_[b];
            n.parent = parent;
            n.depth = depth;
            n.flags = flags;
            n.ram = std::move(rows);
            n.len = block_bytes_;
            n.last_use = ++clock_;
            n.uses = 1;
            ram_bytes_ += block_bytes_;
            if (disk_bytes_ + queued_bytes_ + block_bytes_ <= o_.disk_bytes) {
                n.queued = true;
                queued_bytes_ += block_bytes_;
                wq_.push_back(b);
            } else {
                ++st_.put_dropped;   // the disk tier is full: this block lives in RAM only
            }
            evict_locked();
        }
        wcv_.notify_one();
    }

    void hint(const BlockId& b, const uint8_t* data, size_t n) override {
        std::lock_guard<std::mutex> l(m_);
        auto it = nodes_.find(b);
        if (it == nodes_.end()) return;
        std::memcpy(it->second.hint.data(), data, std::min(n, kHintBytes));
    }

    void flush() override {
        std::unique_lock<std::mutex> l(m_);
        idle_cv_.wait(l, [&] { return wq_.empty() && !writing_; });
    }

    ProviderStats stats() const override {
        std::lock_guard<std::mutex> l(m_);
        ProviderStats s = st_;
        s.nodes = nodes_.size();
        for (const auto& [_, n] : nodes_) {
            s.ram_nodes += n.ram ? 1 : 0;
            s.disk_nodes += n.on_disk ? 1 : 0;
            s.from_replay += (n.flags & kFromReplay) ? 1 : 0;
        }
        s.ram_bytes = ram_bytes_;
        s.disk_bytes = disk_bytes_;
        s.queued = wq_.size() + (writing_ ? 1 : 0);
        return s;
    }

private:
    void say(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
        if (!o_.log) return;
        va_list a;
        va_start(a, fmt);
        std::fprintf(o_.log, "strata-poly: block cache: ");
        std::vfprintf(o_.log, fmt, a);
        std::fprintf(o_.log, "\n");
        std::fflush(o_.log);
        va_end(a);
    }

    std::string seg_name(uint32_t s) const {
        char b[32];
        std::snprintf(b, sizeof b, "seg-%06u.dat", s);
        return (dir_ / b).string();
    }

    int seg_fd(uint32_t s, bool write) {
        std::lock_guard<std::mutex> l(wfd_m_);
        auto it = seg_fd_.find(s);
        if (it != seg_fd_.end()) return it->second;
        // one descriptor per segment for both threads: read and write (the writer appends to the last one)
        const int fd = ::open(seg_name(s).c_str(), write ? (O_RDWR | O_CREAT) : O_RDWR, 0644);
        if (fd >= 0) seg_fd_[s] = fd;
        return fd;
    }

    // RAM over budget: the RAM copies of the least recently used blocks go, the deepest first among equals.  A
    // block not on disk yet (queued) stays; one that never will be (disk tier full, or a write failed) goes
    // altogether.
    void evict_locked() {
        if (ram_bytes_ <= o_.ram_bytes) return;
        std::vector<std::pair<std::pair<uint64_t, int64_t>, BlockId>> c;
        for (const auto& [id, n] : nodes_)
            if (n.ram && !n.queued) c.push_back({{n.last_use, -(int64_t) n.depth}, id});
        std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [_, id] : c) {
            if (ram_bytes_ <= o_.ram_bytes) break;
            auto it = nodes_.find(id);
            it->second.ram.reset();
            ram_bytes_ -= block_bytes_;
            ++st_.ram_evictions;
            if (!it->second.on_disk) nodes_.erase(it);
        }
    }

    bool load_index(std::string& why) {
        const std::string path = (dir_ / "index.bin").string();
        index_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
        if (index_fd_ < 0) {
            why = "cannot open " + path + ": " + std::strerror(errno);
            return false;
        }
        const off_t size = ::lseek(index_fd_, 0, SEEK_END);
        IndexHeader h{kIndexMagic, h0_.lo, h0_.hi, d_.row_bytes, d_.grain, 1, 0};
        h.check = xxh64(&h, offsetof(IndexHeader, check), 0);
        const auto fresh = [&] {
            if (::ftruncate(index_fd_, 0) != 0 || !pwrite_all(index_fd_, (const uint8_t*) &h, sizeof h, 0)) return false;
            index_end_ = sizeof h;
            return true;
        };
        if (size < (off_t) sizeof h) {
            if (!fresh()) { why = "cannot write " + path; return false; }
            return true;
        }
        IndexHeader got{};
        if (!pread_all(index_fd_, (uint8_t*) &got, sizeof got, 0) || std::memcmp(&got, &h, sizeof h) != 0) {
            say("%s belongs to another key or is damaged: starting it again", path.c_str());
            // the segments of a damaged index are no one's: they go too
            for (const auto& e : std::filesystem::directory_iterator(dir_))
                if (e.path().filename().string().rfind("seg-", 0) == 0) std::filesystem::remove(e.path());
            if (!fresh()) { why = "cannot write " + path; return false; }
            return true;
        }
        const Clock::time_point t0 = Clock::now();
        uint64_t off = sizeof h, cut = 0, missing = 0;
        std::vector<Rec> recs((size_t) ((size - (off_t) off) / (off_t) sizeof(Rec)));
        if (!recs.empty() && !pread_all(index_fd_, (uint8_t*) recs.data(), recs.size() * sizeof(Rec), off)) recs.clear();
        std::unordered_map<uint32_t, uint64_t> seg_size;
        for (const Rec& r : recs) {
            if (r.magic != kRecMagic || r.check != xxh64(&r, offsetof(Rec, check), 0) || r.len != block_bytes_) {
                ++cut;
                break;
            }
            off += sizeof(Rec);
            if (!seg_size.count(r.seg)) {
                std::error_code ec;
                const auto s = std::filesystem::file_size(seg_name(r.seg), ec);
                seg_size[r.seg] = ec ? 0 : (uint64_t) s;
            }
            next_seg_ = std::max(next_seg_, r.seg);
            if (r.off + r.len > seg_size[r.seg]) {
                ++missing;
                continue;
            }
            Node& n = nodes_[r.id];
            n.parent = r.parent;
            n.depth = r.depth;
            n.flags = r.flags;
            std::memcpy(n.hint.data(), r.hint, kHintBytes);
            n.on_disk = true;
            n.seg = r.seg;
            n.off = r.off;
            n.len = r.len;
            n.sum = r.sum;
            disk_bytes_ += r.len;
        }
        if (off < (uint64_t) size && ::ftruncate(index_fd_, (off_t) off) != 0) {
            why = "cannot cut the torn tail of " + path;
            return false;
        }
        index_end_ = off;
        // the segment to append to: the last one named, at its end
        seg_ = next_seg_;
        {
            std::error_code ec;
            const auto s = std::filesystem::file_size(seg_name(seg_), ec);
            seg_end_ = ec ? 0 : (uint64_t) s;
        }
        say("%s: %zu blocks on disk (%.1f MiB) read from the index in %.1f ms%s%s", dir_.c_str(), nodes_.size(),
            disk_bytes_ / 1048576.0, ms_since(t0), cut ? "; a torn record cut" : "",
            missing ? "; records past their segment's end skipped" : "");
        return true;
    }

    void load_usage() {
        FILE* f = std::fopen((dir_ / "usage.bin").c_str(), "rb");
        if (!f) return;
        uint64_t magic = 0, clock = 0, n = 0;
        if (std::fread(&magic, 8, 1, f) == 1 && magic == kUsageMagic && std::fread(&clock, 8, 1, f) == 1 &&
            std::fread(&n, 8, 1, f) == 1) {
            clock_ = std::max(clock_, clock);
            for (uint64_t i = 0; i < n; ++i) {
                BlockId id;
                uint64_t last = 0;
                uint32_t uses = 0;
                if (std::fread(&id, sizeof id, 1, f) != 1 || std::fread(&last, 8, 1, f) != 1 ||
                    std::fread(&uses, 4, 1, f) != 1)
                    break;
                auto it = nodes_.find(id);
                if (it != nodes_.end()) it->second.last_use = last, it->second.uses = uses;
            }
        }
        std::fclose(f);
    }

    void save_usage() {
        const auto path = dir_ / "usage.bin", tmp = dir_ / "usage.bin.tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        uint64_t n = 0;
        for (const auto& [_, node] : nodes_) n += node.on_disk ? 1 : 0;
        std::fwrite(&kUsageMagic, 8, 1, f);
        std::fwrite(&clock_, 8, 1, f);
        std::fwrite(&n, 8, 1, f);
        for (const auto& [id, node] : nodes_) {
            if (!node.on_disk) continue;
            std::fwrite(&id, sizeof id, 1, f);
            std::fwrite(&node.last_use, 8, 1, f);
            std::fwrite(&node.uses, 4, 1, f);
        }
        const bool ok = std::fclose(f) == 0;
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, path, ec);
    }

    // The writer: blocks to their segment, then (after a sync) their records to the index, then they count as on
    // disk.  An error is said once and the block stays in RAM only; nothing of it reaches a request.
    void write_loop() {
        background_priority();
        struct Done {
            BlockId id;
            Rec rec;
        };
        std::vector<Done> unsynced;
        uint64_t unsynced_bytes = 0;
        bool told = false;
        const auto fail = [&](const char* what) {
            if (!told) say("a write to disk failed (%s: %s); blocks stay in RAM only", what, std::strerror(errno));
            told = true;
        };
        const auto sync = [&] {
            if (unsynced.empty()) return;
            const int fd = seg_fd(seg_, true);
            bool ok = fd >= 0 && (!o_.sync || ::fdatasync(fd) == 0);
            std::vector<Rec> recs;
            for (const Done& d : unsynced) recs.push_back(d.rec);
            ok = ok && pwrite_all(index_fd_, (const uint8_t*) recs.data(), recs.size() * sizeof(Rec), index_end_);
            ok = ok && (!o_.sync || ::fdatasync(index_fd_) == 0);
            if (ok) index_end_ += recs.size() * sizeof(Rec);
            else fail("index");
            // the rows just written are on disk now: they need not stay in the page cache too
            if (ok && fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            std::lock_guard<std::mutex> l(m_);
            for (const Done& d : unsynced) {
                auto it = nodes_.find(d.id);
                if (it == nodes_.end()) continue;
                Node& n = it->second;
                n.queued = false;
                queued_bytes_ -= block_bytes_;
                if (ok) {
                    n.on_disk = true;
                    n.seg = d.rec.seg;
                    n.off = d.rec.off;
                    n.sum = d.rec.sum;
                    disk_bytes_ += block_bytes_;
                    ++st_.writes;
                } else {
                    ++st_.write_errors;
                }
            }
            unsynced.clear();
            unsynced_bytes = 0;
            evict_locked();
        };
        for (;;) {
            BlockId id;
            Rows rows;
            Node meta;
            {
                std::unique_lock<std::mutex> l(m_);
                if (wq_.empty()) {
                    if (!unsynced.empty()) {
                        l.unlock();
                        sync();
                        continue;
                    }
                    writing_ = false;
                    idle_cv_.notify_all();
                    wcv_.wait(l, [&] { return quit_ || !wq_.empty(); });
                    if (wq_.empty()) return;   // quit, with everything written
                }
                id = wq_.front();
                wq_.pop_front();
                writing_ = true;
                auto it = nodes_.find(id);
                if (it == nodes_.end()) continue;
                rows = it->second.ram;
                meta = it->second;
                meta.ram.reset();
            }
            if (!rows) continue;
            if (seg_end_ + block_bytes_ > o_.segment_bytes && seg_end_ > 0) {
                sync();
                ++seg_;
                seg_end_ = 0;
            }
            const int fd = seg_fd(seg_, true);
            Rec r{};
            r.magic = kRecMagic;
            r.id = id;
            r.parent = meta.parent;
            r.depth = meta.depth;
            r.flags = meta.flags;
            r.seg = seg_;
            r.off = seg_end_;
            r.len = block_bytes_;
            r.sum = xxh64(rows->data(), rows->size(), kSeedSum);
            std::memcpy(r.hint, meta.hint.data(), kHintBytes);
            r.check = xxh64(&r, offsetof(Rec, check), 0);
            if (fd < 0 || !pwrite_all(fd, rows->data(), rows->size(), seg_end_)) {
                fail("segment");
                std::lock_guard<std::mutex> l(m_);
                auto it = nodes_.find(id);
                if (it != nodes_.end()) it->second.queued = false, queued_bytes_ -= block_bytes_, ++st_.write_errors;
                continue;
            }
            seg_end_ += block_bytes_;
            unsynced.push_back({id, r});
            unsynced_bytes += block_bytes_;
            if (unsynced_bytes >= o_.sync_bytes) sync();
        }
    }

    // The fetcher: the blocks of a fetch that are not in RAM, read in order, checked against their checksum.
    void fetch_loop() {
        background_priority();
        for (;;) {
            std::shared_ptr<FetchImpl> f;
            {
                std::unique_lock<std::mutex> l(m_);
                fcv_.wait(l, [&] { return quit_ || !fq_.empty(); });
                if (quit_) return;
                f = fq_.front();
                fq_.pop_front();
            }
            const Clock::time_point t0 = Clock::now();
            for (size_t i = 0; i < f->size(); ++i) {
                if (f->done(i)) continue;
                const BlockId id = f->ids_[i];
                Node meta;
                bool there = false;
                {
                    std::lock_guard<std::mutex> l(m_);
                    auto it = nodes_.find(id);
                    if (it != nodes_.end()) {
                        there = true;
                        if (it->second.ram) {
                            ++st_.fetch_ram;
                            f->give(i, it->second.ram);
                            continue;
                        }
                        meta = it->second;
                    }
                }
                if (!there || !meta.on_disk) {
                    f->give(i, nullptr);
                    break;
                }
                auto buf = std::make_shared<std::vector<uint8_t>>(meta.len);
                const int fd = seg_fd(meta.seg, false);
                const bool ok = fd >= 0 && pread_all(fd, buf->data(), buf->size(), meta.off) &&
                                xxh64(buf->data(), buf->size(), kSeedSum) == meta.sum;
                std::lock_guard<std::mutex> l(m_);
                if (!ok) {
                    ++st_.fetch_bad;
                    say("block at depth %u: %s; it leaves the cache", meta.depth,
                        fd < 0 ? "its segment cannot be opened" : "unreadable or its checksum is wrong");
                    // its descendants stay, unreachable, until the RAM tier lets them go
                    auto it = nodes_.find(id);
                    if (it != nodes_.end()) {
                        if (it->second.ram) ram_bytes_ -= block_bytes_;
                        if (it->second.on_disk) disk_bytes_ -= block_bytes_;
                        nodes_.erase(it);
                    }
                    f->give(i, nullptr);
                    break;
                }
                ++st_.fetch_disk;
                auto it = nodes_.find(id);
                Rows r = buf;
                if (it != nodes_.end() && !it->second.ram) {
                    it->second.ram = r;
                    ram_bytes_ += block_bytes_;
                }
                f->give(i, r);
                evict_locked();
            }
            f->busy_ms_.store(ms_since(t0));
        }
    }

    BlockCacheOptions o_;
    Description d_;
    BlockId h0_;
    uint64_t block_bytes_ = 0;
    std::filesystem::path dir_;
    bool described_ = false;

    mutable std::mutex m_;
    std::condition_variable wcv_, fcv_, idle_cv_;
    bool quit_ = false, writing_ = false;
    std::unordered_map<BlockId, Node, BlockIdHash> nodes_;
    uint64_t clock_ = 0, ram_bytes_ = 0, disk_bytes_ = 0, queued_bytes_ = 0;
    ProviderStats st_;
    std::deque<BlockId> wq_;
    std::deque<std::shared_ptr<FetchImpl>> fq_;

    // the writer's and the fetcher's files (seg_fd_ is shared: wfd_m_ guards it)
    std::mutex wfd_m_;
    std::unordered_map<uint32_t, int> seg_fd_;
    int index_fd_ = -1;
    uint64_t index_end_ = 0, seg_end_ = 0;
    uint32_t seg_ = 0, next_seg_ = 0;

    std::thread writer_, fetcher_;
};

}  // namespace

std::unique_ptr<KvCacheProvider> make_block_cache(const BlockCacheOptions& o) { return std::make_unique<BlockCache>(o); }

}  // namespace strata::kvc
