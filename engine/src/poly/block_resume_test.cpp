// BlockResume (block_resume.hpp) without a GPU: a fake engine whose recurrent state is a hash of every token read
// (so an exact state is told from a rebuilt one) and whose rows are a function of token and place, driven by the
// calls Session::generate() makes.  Checks the ways resume() takes and that a resume from an anchor gives the
// state and the rows a read from the start would.  block_resume_test [DIR] (default /dev/shm/block_resume_test).

#include "block_cache.hpp"
#include "block_resume.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace strata;
namespace fs = std::filesystem;

static int failures = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
            ++failures;                                                           \
        }                                                                         \
    } while (0)

// The fake engine: rows of 16 bytes a token, a state of 8 bytes of hash and 8 of position (state_bytes 16).
struct FakeEngine {
    static constexpr size_t kRow = 16;
    std::vector<uint8_t> rows = std::vector<uint8_t>(kRow * 200000);
    uint64_t h = 0;
    int64_t p = 0;
    int reads = 0;          // tokens read
    static uint64_t step(uint64_t h, int32_t t) { return (h ^ (uint64_t) (uint32_t) t) * 0x100000001B3ull + 0x9E37; }
    static void row_of(int32_t t, int64_t at, uint8_t* dst) {
        for (size_t i = 0; i < kRow; ++i) dst[i] = (uint8_t) ((t * 31 + at * 7 + (int64_t) i) & 0xff);
    }
    size_t row_bytes() const { return kRow; }
    size_t state_bytes() const { return 16; }
    int max_read() const { return 1000; }
    int64_t pos() const { return p; }
    void reset() { h = 0, p = 0; }
    void save_state(uint8_t* dst) { std::memcpy(dst, &h, 8), std::memcpy(dst + 8, &p, 8); }
    void load_state(const uint8_t* src, int64_t at) { std::memcpy(&h, src, 8), p = at; }
    void save_rows(int64_t first, int64_t n, uint8_t* dst) { std::memcpy(dst, rows.data() + first * kRow, n * kRow); }
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        (void) count;
        std::memcpy(rows.data() + first * kRow, src + (first - from) * kRow, n * kRow);
    }
    struct Mark { int at; uint8_t* state; };
    bool read(const int32_t* t, int n, const Mark* marks = nullptr, int n_marks = 0) {
        for (int i = 0; i < n; ++i) {
            for (int m = 0; m < n_marks; ++m)
                if (marks[m].at == i && marks[m].state) save_state(marks[m].state);
            row_of(t[i], p, rows.data() + p * kRow);
            h = step(h, t[i]);
            ++p;
            ++reads;
        }
        return true;
    }
    static uint64_t hash_of(const std::vector<int32_t>& ids, size_t n) {
        uint64_t x = 0;
        for (size_t i = 0; i < n; ++i) x = step(x, ids[i]);
        return x;
    }
};

using BR = poly::BlockResume<FakeEngine>;

struct Result {
    const char* way;
    int64_t r, read;
    bool exact;   // the state after the prompt is the exact one
    bool rows_ok; // rows [0, n) are the token-and-place rows
    std::vector<int32_t> answer;
};

// One request as Session::generate() makes it: resume, the prompt in reads of `chunk` tokens with turn_at's mark,
// the last token alone, then `gen` tokens of answer (each fed but the last), then commit.
static Result request(FakeEngine& e, BR& b, const std::vector<int32_t>& ids, int64_t turn_at, int gen, uint32_t seed) {
    const int reads0 = e.reads;
    const int64_t n = (int64_t) ids.size();
    int64_t i = b.resume(ids);
    b.turn_at(turn_at);
    std::vector<std::pair<int64_t, uint8_t*>> due;
    while (i < n) {
        const bool last = i == n - 1;
        const int64_t m = last ? 1 : std::min<int64_t>(n - 1 - i, 700);
        b.before(i, last);
        if (!last) {
            b.inside(i, m, due);
            std::vector<FakeEngine::Mark> marks;
            for (auto& d : due) marks.push_back({(int) d.first, d.second});
            e.read(ids.data() + i, (int) m, marks.data(), (int) marks.size());
        } else {
            e.read(ids.data() + i, 1);
        }
        b.read(ids.data() + i, m);
        i += m;
    }
    Result res{b.report().way, b.report().r, e.reads - reads0, e.h == FakeEngine::hash_of(ids, ids.size()), true, {}};
    for (int64_t k = 0; k < n; ++k) {
        uint8_t want[FakeEngine::kRow];
        FakeEngine::row_of(ids[(size_t) k], k, want);
        if (std::memcmp(want, e.rows.data() + k * FakeEngine::kRow, FakeEngine::kRow) != 0) res.rows_ok = false;
    }
    std::mt19937 g(seed);
    for (int k = 0; k < gen; ++k) {
        const int32_t t = (int32_t) (g() % 1000 + 5);
        res.answer.push_back(t);
        if (k + 1 < gen) {   // the last token is shown, never fed
            e.read(&t, 1);
            b.read(&t, 1);
        }
    }
    b.commit();
    return res;
}

static std::vector<int32_t> doc(size_t n, uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<int32_t> v(n);
    for (auto& x : v) x = (int32_t) (g() % 5000 + 2000);
    return v;
}
static std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

static std::unique_ptr<kvc::KvCacheProvider> cache(const std::string& dir) {
    kvc::BlockCacheOptions o;
    o.dir = dir;
    o.ram_bytes = 64ull << 20;
    o.disk_bytes = 64ull << 20;
    auto c = kvc::make_block_cache(o);
    std::string why;
    if (!c->describe({"fake", FakeEngine::kRow, 128}, why)) std::exit(2);
    return c;
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "/dev/shm/block_resume_test";
    fs::remove_all(root);
    const std::vector<int32_t> USER = {1, 11};        // a user turn's header
    const std::vector<int32_t> ASSIST = {1, 12, 99, 98}; // the assistant header, 99 98 standing for the thinking header

    // ---- three conversations taking turns: each turn is the last prompt, the answer as written, a new turn; with
    // room for three conversations' anchors (exactly) and for eight
    for (int slots : {3, 8}) {
        FakeEngine e;
        auto c = cache(root + "/three" + std::to_string(slots));
        BR b(e, *c, 128, nullptr, slots, true);
        std::vector<std::vector<int32_t>> conv = {doc(3000, 1), doc(2500, 2), doc(1800, 3)};
        for (auto& v : conv) v = cat(v, ASSIST);
        std::vector<std::vector<int32_t>> last(3);
        int anchors = 0;
        for (int round = 0; round < 4; ++round)
            for (int a = 0; a < 3; ++a) {
                std::vector<int32_t>& ids = conv[(size_t) a];
                int64_t known = 0;   // what the engine held of this conversation after its last turn
                if (round > 0) {
                    known = (int64_t) (ids.size() + last[(size_t) a].size()) - 1;
                    ids = cat(cat(cat(ids, last[(size_t) a]), USER), cat(doc(40, 100 + round * 3 + a), ASSIST));
                }
                Result r = request(e, b, ids, (int64_t) ids.size() - (int64_t) ASSIST.size(), 50 + 100 * a, 7 + round * 3 + a);
                last[(size_t) a] = r.answer;
                CHECK(r.rows_ok);
                if (round == 0) {
                    CHECK(r.exact);
                    continue;
                }
                // the state at the end of the last answer fits: no replay, exact, only the new tokens read
                CHECK(std::string(r.way) == "anchor");
                CHECK(r.exact);
                CHECK(r.read == (int64_t) ids.size() - known);
                anchors += std::string(r.way) == "anchor";
            }
        CHECK(anchors == 9);
    }

    // ---- branches: several questions on the same conversation, each a branch from its end, with another
    // conversation in between; every branch finds the branch point's anchor, with room for three conversations
    for (int slots : {3, 4, 8}) {
        FakeEngine e;
        auto c = cache(root + "/branch" + std::to_string(slots));
        BR b(e, *c, 128, nullptr, slots, true);
        const auto base = cat(doc(2600, 21), ASSIST);
        Result rb = request(e, b, base, 2600, 40, 1);
        const auto trunk = cat(base, rb.answer);
        int anchors = 0;
        for (int q = 0; q < 6; ++q) {
            request(e, b, cat(doc(800 + q, 30 + q), ASSIST), 800 + q, 5, 50 + q);   // another conversation
            const auto ids = cat(cat(trunk, USER), cat(doc(25, 60 + q), ASSIST));
            Result r = request(e, b, ids, (int64_t) ids.size() - 4, 10, 70 + q);
            anchors += std::string(r.way) == "anchor";
            CHECK(r.exact && r.rows_ok);
            CHECK(r.read == (int64_t) ids.size() - (int64_t) trunk.size() + 1);
        }
        CHECK(anchors == 6);
    }

    // ---- branches with two conversations going on and an unrelated request between each branch (agents.py's
    // facts after its rounds), four slots
    {
        FakeEngine e;
        auto c = cache(root + "/branch-busy");
        BR b(e, *c, 128, nullptr, 4, true);
        const auto base = cat(doc(2600, 81), ASSIST);
        auto x = cat(doc(1900, 82), ASSIST), y = cat(doc(1700, 83), ASSIST);
        Result rb = request(e, b, base, 2600, 40, 1);
        Result rx = request(e, b, x, 1900, 30, 2);
        Result ry = request(e, b, y, 1700, 30, 3);
        const auto trunk = cat(base, rb.answer);
        int anchors = 0;
        for (int q = 0; q < 6; ++q) {
            request(e, b, cat(doc(300, 90 + q), ASSIST), 300, 2, 60 + q);   // unrelated, short
            const auto ids = cat(cat(trunk, USER), cat(doc(25, 100 + q), ASSIST));
            Result r = request(e, b, ids, (int64_t) ids.size() - 4, 10, 70 + q);
            anchors += std::string(r.way) == "anchor";
            CHECK(r.exact && r.rows_ok);
        }
        CHECK(anchors == 6);
        (void) rx, (void) ry;   // x and y, idle for twelve requests, are the least recently used: they may go
    }

    // ---- --batch: the answer is written in a slot's sequence, which the tracker does not see; when it is done,
    // commit_slot() puts its blocks and takes its end, and the conversation's next turn, after another one, resumes
    // there (the fake engine's one sequence stands for the slot's)
    {
        FakeEngine e;
        auto c = cache(root + "/slot");
        BR b(e, *c, 128, nullptr, 4, false);
        const auto base = cat(doc(2000, 41), ASSIST);
        Result r = request(e, b, base, 2000, 1, 1);   // GEN 1: the prompt and its first token, picked, not fed
        std::vector<int32_t> held = base;
        int32_t t = r.answer[0];
        std::mt19937 g(5);
        for (int k = 0; k < 300; ++k) {   // the slot feeds its tokens (Engine::step())
            e.read(&t, 1);
            held.push_back(t);
            t = (int32_t) (g() % 1000 + 5);
        }
        b.commit_slot(held, b.approx_from(), b.request_id());
        CHECK(c->match(held.data(), held.size()) == held.size() / 128);   // the answer's blocks too
        request(e, b, cat(doc(900, 42), ASSIST), 900, 5, 2);           // another conversation
        const auto next = cat(cat(held, USER), cat(doc(20, 43), ASSIST));
        Result n = request(e, b, next, 0, 5, 3);
        CHECK(std::string(n.way) == "anchor");
        CHECK(n.r == (int64_t) held.size());
        CHECK(n.exact && n.rows_ok);
        // adopt(): sequence 0 takes a slot's copy, and a prompt that goes on from it reads only what is new
        FakeEngine e2;
        auto c2 = cache(root + "/adopt");
        BR b2(e2, *c2, 128, nullptr, 4, false);
        Result r2 = request(e2, b2, base, 2000, 1, 1);
        std::vector<int32_t> held2 = base;
        int32_t t2 = r2.answer[0];
        for (int k = 0; k < 50; ++k) {
            e2.read(&t2, 1);
            held2.push_back(t2);
            t2 = (int32_t) (k + 7);
        }
        b2.leave();
        b2.adopt(held2, -1);
        const auto next2 = cat(cat(held2, USER), cat(doc(20, 44), ASSIST));
        Result n2 = request(e2, b2, next2, 0, 5, 4);
        CHECK(std::string(n2.way) == "extend");
        CHECK(n2.read == (int64_t) (next2.size() - held2.size()));
        CHECK(n2.exact && n2.rows_ok);
    }

    // ---- the same request again: the anchor at n-1, one token read
    {
        FakeEngine e;
        auto c = cache(root + "/again");
        BR b(e, *c, 128, nullptr, 8, true);
        const auto ids = cat(doc(2000, 5), ASSIST);
        request(e, b, ids, 2000, 30, 1);
        request(e, b, cat(doc(900, 6), ASSIST), 900, 10, 2);   // another conversation in between
        Result r = request(e, b, ids, 2000, 30, 1);
        CHECK(std::string(r.way) == "anchor");
        CHECK(r.read == 1);
        CHECK(r.exact && r.rows_ok);
    }

    // ---- a template that renders the last turn again without its thinking header (Clover's): the prompt differs
    // from the last one before its n-1, so the anchor at turn_at is the one that fits
    {
        FakeEngine e;
        auto c = cache(root + "/turn");
        BR b(e, *c, 128, nullptr, 8, true);
        const auto base = doc(2300, 8);
        const auto p1 = cat(base, ASSIST);
        Result r1 = request(e, b, p1, (int64_t) base.size(), 60, 3);
        request(e, b, cat(doc(700, 9), ASSIST), 700, 5, 4);    // another conversation in between
        // the next prompt: the header without the 99, the answer, a new user turn
        auto p2 = cat(cat(base, std::vector<int32_t>{1, 12}), r1.answer);
        p2 = cat(cat(p2, USER), cat(doc(30, 10), ASSIST));
        Result r2 = request(e, b, p2, (int64_t) p2.size() - 4, 10, 5);
        CHECK(std::string(r2.way) == "anchor");
        CHECK(r2.r == (int64_t) base.size());   // from turn_at of the last prompt
        CHECK(r2.exact && r2.rows_ok);
        // without the anchors at turn_at the same request replays
        FakeEngine e2;
        auto c2 = cache(root + "/turn-off");
        BR b2(e2, *c2, 128, nullptr, 8, false);
        Result s1 = request(e2, b2, p1, (int64_t) base.size(), 60, 3);
        request(e2, b2, cat(doc(700, 9), ASSIST), 700, 5, 4);
        auto q2 = cat(cat(base, std::vector<int32_t>{1, 12}), s1.answer);
        q2 = cat(cat(q2, USER), cat(doc(30, 10), ASSIST));
        Result s2 = request(e2, b2, q2, (int64_t) q2.size() - 4, 10, 5);
        CHECK(std::string(s2.way) == "replay");
        CHECK(!s2.exact);   // a rebuilt state
        CHECK(s2.read > r2.read);
    }

    // ---- --block-states 0: replay only, and LRU: with one anchor kept, the older conversation replays
    {
        FakeEngine e;
        auto c = cache(root + "/none");
        BR b(e, *c, 128, nullptr, 0, true);
        const auto a = cat(doc(1500, 11), ASSIST), o = cat(doc(1500, 12), ASSIST);
        Result ra = request(e, b, a, 1500, 20, 1);
        request(e, b, o, 1500, 20, 2);
        Result r = request(e, b, cat(cat(cat(a, ra.answer), USER), ASSIST), 0, 5, 3);
        CHECK(std::string(r.way) == "replay");
        FakeEngine e1;
        auto c1 = cache(root + "/one");
        BR b1(e1, *c1, 128, nullptr, 1, false);
        Result x = request(e1, b1, a, 1500, 20, 1);   // anchors: a's n-1, then a's end (one kept: the end)
        request(e1, b1, o, 1500, 20, 2);              // o's end pushes a's out
        Result y = request(e1, b1, cat(cat(cat(a, x.answer), USER), ASSIST), 0, 5, 3);
        CHECK(std::string(y.way) == "replay");
    }

    // ---- an anchor whose blocks the cache no longer has: the request replays from what is there
    {
        FakeEngine e;
        kvc::BlockCacheOptions o;
        o.dir = root + "/gone";
        o.ram_bytes = 4 * 128 * FakeEngine::kRow;   // 4 blocks in RAM
        o.disk_bytes = 0;                           // and none on disk
        auto c = kvc::make_block_cache(o);
        std::string why;
        c->describe({"fake", FakeEngine::kRow, 128}, why);
        BR b(e, *c, 128, nullptr, 8, true);
        const auto a = cat(doc(2000, 13), ASSIST);
        Result ra = request(e, b, a, 2000, 20, 1);
        request(e, b, cat(doc(2000, 14), ASSIST), 2000, 20, 2);   // its blocks push a's out of the cache
        Result r = request(e, b, cat(cat(cat(a, ra.answer), USER), ASSIST), 0, 5, 3);
        CHECK(std::string(r.way) == "replay" || std::string(r.way) == "fresh");
        CHECK(r.rows_ok);
    }

    fs::remove_all(root);
    if (failures) {
        std::fprintf(stderr, "block_resume_test: %d failures\n", failures);
        return 1;
    }
    std::printf("block_resume_test: all passed\n");
    return 0;
}
