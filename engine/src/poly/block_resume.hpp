#pragma once
// The --block-cache path of strata-poly: how a request resumes when the engine keeps no recurrent state on disk.
// It talks to the engine through its low-level primitives only (reset, load_state, save_state, save_rows,
// load_rows, read) and to the cache through KvCacheProvider.  None of the conversation cache (conversations.hpp)
// is used.
//
// Session::generate() drives it as it drives Conversations: resume() puts the engine at the place the prompt is
// read from, inside() and read() see the prompt read, before(at, last) is where a prompt's last token is about to
// go in.  After the request, commit() gives the cache the new whole blocks.
//
// Anchors: exact recurrent states kept in RAM (never on disk, never in the tree), so that several conversations
// that take turns each find theirs.  An anchor at place p holds the state at p, the id of the block before p and
// the tokens and rows of the part block [128 * (p / 128), p), so it needs nothing of the engine's live sequence:
// the rows before it come from the cache's blocks.  Each request takes up to three: at the place its last turn
// begins (turn_at, which the server sends), written by the engine inside the prompt's read, only under
// --block-state-turn 1 (the engine breaks the read there: LFM2.5's prefill 5-9% slower at 16-32K, and Claude
// Code's requests on it never resumed from one; a template that writes the last turn again, as Clover's, needs
// it); at its prompt's n-1
// (save_state() before the last token), for the same request again; at the end of its answer (save_state() after
// DONE), for the conversation's next turn when another came in between.  A request's anchors go together, as a
// slot.  A slot that one later request went on from (its conversation's next turn) is superseded; one that two or
// more went on from is a place several branch from (the same document asked several questions) and is not.  At
// most --block-states slots that are not superseded stay, and as many superseded ones beside them, each kind least
// recently used out: nothing tells a next turn from a first branch when it is made, so a superseded slot waits for
// a second use apart from the conversations that are going on.  A plain LRU of single states lost the anchor of
// the conversation about to come back each time, with three of them taking turns; superseded slots out first lost
// the branch point before its second use, with three conversations and a branch between.
//
// Resume, for a request of n tokens that does not extend the live sequence whole, takes what reads fewer tokens:
//   - an anchor at p whose tokens the request starts with: rows [0, p) from the live sequence or from the cache's
//     blocks and the anchor's part block, its state, then tokens [p, n);
//   - replay: r = the furthest of the common prefix with the live sequence (its rows are in VRAM) and
//     grain * (blocks the cache has); the rows [0, r) the engine lacks are fetched and loaded; s = max(0, r - K);
//     the exact rows [s, r) are set aside, the state goes to empty at s (load_state of zeros), tokens [s, r) are
//     read to rebuild the state, and the exact rows [s, r) go back over the ones the replay computed.  Reads
//     (r - s) + (n - r).

#include "kv_cache_provider.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

template<class E>
class BlockResume {
public:
    using Clock = std::chrono::steady_clock;

    struct Report {
        const char* way = "fresh";   // extend, anchor, replay, fresh
        int64_t n = 0, r = 0, s = 0;
        int64_t from_cache = 0, from_live = 0, replayed = 0;
        size_t blocks_fetched = 0;
        uint64_t disk_fetches = 0;
        double match_ms = 0, fetch_ms = 0, replay_ms = 0, tip_save_ms = 0, tip_save2_ms = -1, end_save_ms = 0;
        int64_t cost_tip = -1, cost_replay = -1;   // cost_tip: the best anchor's
        const char* anchor_kind = "";              // the anchor resumed from: "n-1" or "turn"
        int anchors_taken = 0;                     // anchors this request took
        int64_t seen = -1;   // STRATA_BLOCK_SEEN: the longest prefix shared with an earlier sequence
        size_t put_blocks = 0, put_from_replay = 0, inline_put_blocks = 0;
        double put_ms = 0, inline_put_ms = 0;
        // STRATA_BLOCK_VERIFY=1
        int verified = 0;              // 1 checked
        size_t blocks_same = 0, blocks_checked = 0;
        bool replay_rows_same = true, tail_rows_same = true;
    };

    /// replay_tokens: K.  states: conversations (requests) whose anchors are kept, up to three each (0: none).
    /// turn_states: an anchor at turn_at too.
    BlockResume(E& e, kvc::KvCacheProvider& p, int64_t replay_tokens, FILE* log, int states = 4,
                bool turn_states = false)
        : e_(e), p_(p), k_(replay_tokens), log_(log), row_(e.row_bytes()), grain_(128),
          max_slots_(states < 0 ? 0 : (size_t) states), turn_states_(turn_states && states > 0) {
        zero_.assign(e_.state_bytes(), 0);
        verify_ = env("STRATA_BLOCK_VERIFY");
        seen_on_ = env("STRATA_BLOCK_SEEN");
        tip_twice_ = env("STRATA_BLOCK_TIP_TWICE");
    }

    /// The engine's clean start, checked: after reset() its state is all zeros, which is what load_state() of
    /// zero_ gives at any place.  Returns how many bytes are not zero.
    size_t check_zero_state() {
        e_.reset();
        std::vector<uint8_t> st(e_.state_bytes());
        e_.save_state(st.data());
        size_t nz = 0;
        for (uint8_t b : st) nz += b != 0;
        return nz;
    }

    // ---- the Track interface of Session::generate()
    int64_t resume(const std::vector<int32_t>& ids);
    void turn_at(int64_t at) { turn_ = at; }
    int64_t until_checkpoint(int64_t, int64_t want) const { return want; }
    /// Before the token at `at` goes in.  The prompt's last: its state (at n-1) becomes an anchor.  A read that
    /// starts right at turn_at: the state there becomes one (the read's marks are only inside it).
    void before(int64_t at, bool last) {
        if (max_slots_ == 0 || at < 1 || (int64_t) seq_.size() != at) return;
        if (!last && !(turn_states_ && at == turn_)) return;
        const Clock::time_point t0 = Clock::now();
        std::shared_ptr<std::vector<uint8_t>> st = state_buffer();
        e_.save_state(st->data());
        const double ms = ms_since(t0);
        if (last) rep_.tip_save_ms = ms;
        if (last && tip_twice_) {   // diagnosis: the second copy has no work of the read's left to wait for on the card
            const Clock::time_point t1 = Clock::now();
            e_.save_state(st->data());
            rep_.tip_save2_ms = ms_since(t1);
        }
        take_anchor(at, std::move(st), last ? "n-1" : "turn");
    }
    /// A read of n tokens from `at` in one go: when turn_at falls inside it, the engine writes the state there.
    void inside(int64_t at, int64_t n, std::vector<std::pair<int64_t, uint8_t*>>& out) {
        out.clear();
        mark_.reset();
        if (!turn_states_ || turn_ <= at || turn_ >= at + n) return;
        mark_ = state_buffer();
        mark_at_ = turn_;
        out.emplace_back(turn_ - at, mark_->data());
    }
    /// The engine read these tokens (the prompt's, or the answer's as it goes).  A block they complete goes to the
    /// cache now, inside the read's time: after a long prompt the copies from the card held the next request up
    /// (237 blocks after a 30K prompt: 569 ms).  A state inside() asked for is the engine's now.
    void read(const int32_t* t, int64_t n) {
        const int64_t had = (int64_t) seq_.size() / grain_;
        seq_.insert(seq_.end(), t, t + n);
        const int64_t now = (int64_t) seq_.size() / grain_;
        if (now > had) {
            const Clock::time_point t0 = Clock::now();
            const std::vector<kvc::BlockId> chain = p_.chain(seq_.data(), (size_t) (now * grain_));
            size_t put = 0;
            for (int64_t j = had; j < now; ++j) put += put_block(chain, j) ? 1 : 0;
            rep_.inline_put_blocks += put;
            rep_.inline_put_ms += ms_since(t0);
        }
        if (mark_ && (int64_t) seq_.size() >= mark_at_) {
            take_anchor(mark_at_, std::move(mark_), "turn");
            mark_.reset();
        }
    }
    /// A read was given up: the rows of seq_ are good, the state is not.  A state inside() asked for is not
    /// written.  The anchors stand on their own and stay.
    int64_t rewind() {
        state_ok_ = false;
        mark_.reset();
        return (int64_t) seq_.size();
    }
    void prompt_was(int64_t) {}
    const std::vector<int32_t>& seq() const { return seq_; }
    /// The tokens resume() replayed: generate() counts them read, not reused.
    int64_t replayed() const { return rep_.replayed; }

    // ---- --batch: Session::generate() reads every prompt in sequence 0, which this tracks; a batch slot's
    // sequence is a copy of it that goes on writing with the others (Engine::step()).
    /// The request resume() last took up, and where its rows came from a rebuilt state: what a slot copied from
    /// sequence 0 carries.
    uint64_t request_id() const { return req_; }
    int64_t approx_from() const { return approx_from_; }
    /// A request id for a slot whose prompt was read outside sequence 0 (a BCO read ahead).
    uint64_t new_request_id() { return ++req_; }
    /// Sequence 0 is about to hold another (a slot's copy, from_slot()).
    void leave() { mark_.reset(); }
    /// Sequence 0 holds `seq` now, the state at its end (copy_seq() of a slot's sequence).
    void adopt(std::vector<int32_t> seq, int64_t approx) {
        seq_ = std::move(seq);
        state_ok_ = true;
        approx_from_ = approx;
        mark_.reset();
    }
    /// A batch slot's answer is done; the engine is bound to the slot's sequence, which holds `held` with the state at
    /// its end.  Its whole blocks the cache does not have go to it (the answer's, written outside sequence 0), and
    /// its end becomes an anchor of request `req` (the conversation's next turn, when the slot holds another by then).
    void commit_slot(const std::vector<int32_t>& held, int64_t approx, uint64_t req);

    /// After an engine error: nothing in the engine is known.  The anchors stand on their own and stay.
    void drop() {
        seq_.clear();
        state_ok_ = false;
        approx_from_ = -1;
        mark_.reset();
    }

    /// After the request: the whole blocks of the live sequence the cache does not have, copied from the card
    /// and handed to put().  The rows are exact everywhere in [0, seq) now (the replay's own went back).
    void commit();

    const Report& report() const { return rep_; }

    /// One log line for the request (prompt_ms: generate()'s prompt time, which includes resume()).
    void say(double prompt_ms) const {
        if (!log_) return;
        const kvc::ProviderStats st = p_.stats();
        const double read_ms = prompt_ms - rep_.match_ms - rep_.fetch_ms - rep_.replay_ms;
        std::fprintf(log_,
                     "strata-poly: block cache: way=%s n=%lld r=%lld s=%lld cache=%lld live=%lld replay=%lld read=%lld "
                     "cost_tip=%lld cost_replay=%lld | match %.2f ms, fetch %.1f ms (%zu blocks, %llu from disk), "
                     "replay %.1f ms, read %.1f ms, tip_save %.1f ms | put %zu blocks (%zu after a replay) in %.1f ms, during the read %zu in %.1f ms | "
                     "tree %llu nodes, %llu in RAM (%.0f MiB), %llu on disk (%.0f MiB), %llu queued, %llu after a "
                     "replay, %llu dropped, %llu write errors\n",
                     rep_.way, (long long) rep_.n, (long long) rep_.r, (long long) rep_.s, (long long) rep_.from_cache,
                     (long long) rep_.from_live, (long long) rep_.replayed, (long long) (rep_.n - rep_.r),
                     (long long) rep_.cost_tip, (long long) rep_.cost_replay, rep_.match_ms, rep_.fetch_ms,
                     rep_.blocks_fetched, (unsigned long long) rep_.disk_fetches, rep_.replay_ms, read_ms,
                     rep_.tip_save_ms, rep_.put_blocks, rep_.put_from_replay, rep_.put_ms, rep_.inline_put_blocks, rep_.inline_put_ms,
                     (unsigned long long) st.nodes, (unsigned long long) st.ram_nodes, st.ram_bytes / 1048576.0,
                     (unsigned long long) st.disk_nodes, st.disk_bytes / 1048576.0, (unsigned long long) st.queued,
                     (unsigned long long) st.from_replay, (unsigned long long) st.put_dropped,
                     (unsigned long long) st.write_errors);
        size_t bytes = 0;
        for (const Anchor& a : anchors_) bytes += a.state->size() + a.tail_rows.size();
        std::fprintf(log_, "strata-poly: block cache: anchors: %zu held for %zu conversations of %zu (%.0f MiB), %d "
                           "taken by this request (n-1 %.1f ms, end of the answer %.1f ms after DONE)%s%s\n",
                     anchors_.size(), slots(), max_slots_, bytes / 1048576.0, rep_.anchors_taken, rep_.tip_save_ms,
                     rep_.end_save_ms,
                     *rep_.anchor_kind ? "; resumed from the one at " : "", *rep_.anchor_kind ? rep_.anchor_kind : "");
        if (rep_.seen >= 0)
            std::fprintf(log_, "strata-poly: block cache: seen: %lld of the %lld tokens were in an earlier sequence\n",
                         (long long) rep_.seen, (long long) rep_.n);
        if (rep_.tip_save2_ms >= 0)
            std::fprintf(log_, "strata-poly: block cache: tip state saved again at once in %.1f ms\n", rep_.tip_save2_ms);
        if (rep_.verified)
            std::fprintf(log_, "strata-poly: block cache: verify: %zu of %zu cached blocks in [0, r) equal byte for "
                               "byte; replay rows [s, r) restored exactly: %s; anchor part block rows exact: %s\n",
                         rep_.blocks_same, rep_.blocks_checked, rep_.replay_rows_same ? "yes" : "NO",
                         rep_.tail_rows_same ? "yes" : "NO");
        std::fflush(log_);
    }

private:
    struct Anchor {
        int64_t pos = -1;
        kvc::BlockId last_block;        // the block before the part block (null when pos < grain)
        std::vector<int32_t> tail;      // the part block's tokens: [grain * (pos / grain), pos)
        std::vector<uint8_t> tail_rows; // their rows, as save_rows() writes them
        std::shared_ptr<std::vector<uint8_t>> state;
        int64_t approx = -1;            // approx_from_ when the state was taken
        uint64_t stamp = 0;
        uint64_t req = 0;               // the request that took it: a request's anchors stay and go together
        const char* kind = "";
    };

    static bool env(const char* name) {
        const char* v = std::getenv(name);
        return v && std::string(v) == "1";
    }
    static double ms_since(Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    }
    static int64_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        const size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return (int64_t) i;
    }
    bool put_block(const std::vector<kvc::BlockId>& chain, int64_t j) { return put_block(chain, j, approx_from_); }
    bool put_block(const std::vector<kvc::BlockId>& chain, int64_t j, int64_t approx);
    void read_tokens(const int32_t* t, int64_t n) {
        for (int64_t i = 0; i < n;) {
            const int64_t m = std::min<int64_t>(n - i, e_.max_read());
            if (!e_.read(t + i, (int) m)) throw std::runtime_error("block cache: the replay's read was given up");
            i += m;
        }
    }
    size_t slots() const { return slots_.size(); }
    /// The anchors of request `req` go.
    void drop_slot(uint64_t req) {
        slots_.erase(std::remove_if(slots_.begin(), slots_.end(), [&](const Slot& x) { return x.req == req; }),
                     slots_.end());
        for (auto it = anchors_.begin(); it != anchors_.end();) {
            if (it->req == req) {
                spare_.push_back(std::move(it->state));
                it = anchors_.erase(it);
            } else {
                ++it;
            }
        }
    }
    /// A state's buffer: one the anchors let go of, else a new one.
    std::shared_ptr<std::vector<uint8_t>> state_buffer() {
        if (!spare_.empty()) {
            auto b = std::move(spare_.back());
            spare_.pop_back();
            return b;
        }
        return std::make_shared<std::vector<uint8_t>>(e_.state_bytes());
    }
    /// The state at `at` of the live sequence (its first `at` tokens, whose rows the engine has) becomes an anchor.
    void take_anchor(int64_t at, std::shared_ptr<std::vector<uint8_t>> st, const char* kind) {
        take_anchor(seq_, at, std::move(st), kind, approx_from_, req_);
    }
    /// The same for the bound sequence holding `toks`, as request `req`'s.
    void take_anchor(const std::vector<int32_t>& toks, int64_t at, std::shared_ptr<std::vector<uint8_t>> st,
                     const char* kind, int64_t approx, uint64_t req);
    /// Whether the request (its chain of whole blocks) starts with the anchor's tokens.
    bool fits(const Anchor& a, const std::vector<int32_t>& ids, const std::vector<kvc::BlockId>& chain) const {
        const int64_t j = a.pos / grain_;
        if (a.pos > (int64_t) ids.size()) return false;
        if (j > 0 && ((int64_t) chain.size() < j || chain[(size_t) j - 1] != a.last_block)) return false;
        return std::equal(a.tail.begin(), a.tail.end(), ids.begin() + j * grain_);
    }
    /// Blocks [j0, j1) of ids into the engine, in order; returns the block the loading stopped at (j1: all).
    int64_t load_blocks(const std::vector<kvc::BlockId>& chain, int64_t j0, int64_t j1, std::vector<kvc::Rows>* keep) {
        if (j1 <= j0) return j1;
        const Clock::time_point t0 = Clock::now();
        const std::vector<kvc::BlockId> want(chain.begin() + j0, chain.begin() + j1);
        const uint64_t disk0 = p_.stats().fetch_disk;
        const std::shared_ptr<kvc::Fetch> f = p_.fetch(want);
        int64_t got = j0;
        for (size_t i = 0; i < want.size(); ++i) {
            kvc::Rows rows = f->wait(i);
            if (!rows) break;
            const int64_t at = (j0 + (int64_t) i) * grain_;
            e_.load_rows(rows->data(), at, grain_, at, grain_);
            if (keep) keep->push_back(rows);
            ++got;
        }
        rep_.blocks_fetched += (size_t) (got - j0);
        rep_.disk_fetches += p_.stats().fetch_disk - disk0;
        rep_.fetch_ms += ms_since(t0);
        return got;
    }
    /// STRATA_BLOCK_VERIFY: the loaded blocks [j0, ...) against what the engine holds now.
    void verify_blocks(const std::vector<kvc::Rows>& loaded, int64_t j0, int64_t r) {
        rep_.verified = 1;
        std::vector<uint8_t> now((size_t) grain_ * row_);
        for (size_t i = 0; i < loaded.size(); ++i) {
            const int64_t at = (j0 + (int64_t) i) * grain_;
            if (at + grain_ > r) {   // the block that r falls in: only its rows before r count
                const int64_t m = r - at;
                std::vector<uint8_t> part((size_t) m * row_), want((size_t) m * row_);
                e_.save_rows(at, m, part.data());
                e_.load_rows(loaded[i]->data(), at, grain_, at, m);   // rewrite [at, r) from the block, then read back
                e_.save_rows(at, m, want.data());
                ++rep_.blocks_checked;
                rep_.blocks_same += part == want;
                continue;
            }
            e_.save_rows(at, grain_, now.data());
            ++rep_.blocks_checked;
            rep_.blocks_same += std::equal(now.begin(), now.end(), loaded[i]->begin());
        }
    }

    E& e_;
    kvc::KvCacheProvider& p_;
    int64_t k_;
    FILE* log_;
    size_t row_;
    int64_t grain_;
    size_t max_slots_;
    uint64_t req_ = 0, parent_ = 0;   // this request; the one whose anchors it goes on from (0: none)
    struct Slot {
        uint64_t req;
        int uses = 0;             // requests that went on from it
        bool superseded = false;  // one did, and took anchors of its own
    };
    std::vector<Slot> slots_;
    Slot* slot(uint64_t req) {
        for (Slot& x : slots_)
            if (x.req == req) return &x;
        return nullptr;
    }
    bool turn_states_;
    bool verify_ = false, tip_twice_ = false, seen_on_ = false;   // STRATA_BLOCK_VERIFY, _TIP_TWICE, _SEEN

    std::vector<int32_t> seq_;        // the live sequence: its rows are in the engine
    bool state_ok_ = true;            // the engine's state is the one at the end of seq_
    int64_t approx_from_ = -1;        // rows of seq_ from here on came from a rebuilt state (-1: none)
    int64_t turn_ = -1;               // the request's turn_at
    std::vector<uint8_t> zero_, stash_;
    std::vector<Anchor> anchors_;
    std::vector<std::shared_ptr<std::vector<uint8_t>>> spare_;   // states' buffers out of use
    std::shared_ptr<std::vector<uint8_t>> mark_;                 // inside()'s state, until read() has it
    int64_t mark_at_ = -1;
    uint64_t clock_ = 0;
    // STRATA_BLOCK_SEEN=1, a measure only: the sequences before (prompt and answer), to say how many tokens of a
    // request no earlier one had
    std::vector<std::vector<int32_t>> seen_;
    Report rep_;
};

template<class E>
void BlockResume<E>::take_anchor(const std::vector<int32_t>& toks, int64_t at, std::shared_ptr<std::vector<uint8_t>> st,
                                 const char* kind, int64_t approx, uint64_t req) {
    if (max_slots_ == 0 || at < 1 || at > (int64_t) toks.size()) {
        if (st) spare_.push_back(std::move(st));
        return;
    }
    Anchor a;
    a.pos = at;
    const int64_t j = at / grain_;
    if (j > 0) a.last_block = p_.chain(toks.data(), (size_t) (j * grain_)).back();
    a.tail.assign(toks.begin() + j * grain_, toks.begin() + at);
    a.tail_rows.resize(a.tail.size() * row_);
    if (!a.tail.empty()) e_.save_rows(j * grain_, (int64_t) a.tail.size(), a.tail_rows.data());
    a.state = std::move(st);
    a.approx = approx;
    a.stamp = ++clock_;
    a.req = req;
    a.kind = kind;
    if (!slot(req)) {
        slots_.push_back({req});
        // the slot this request went on from: superseded when this is the only one that did
        if (req == req_)
            if (Slot* p = parent_ != 0 ? slot(parent_) : nullptr) p->superseded = p->uses == 1;
    }
    // one anchor per place of a sequence: an older one for the same tokens goes
    for (auto it = anchors_.begin(); it != anchors_.end();) {
        if (it->pos == a.pos && it->last_block == a.last_block && it->tail == a.tail) {
            spare_.push_back(std::move(it->state));
            it = anchors_.erase(it);
        } else {
            ++it;
        }
    }
    anchors_.push_back(std::move(a));
    // too many slots of a kind (going on, superseded): the one of that kind used least lately goes (a slot's last
    // use is its anchors' latest stamp); never this request's own, nor the one it went on from while not superseded
    for (const bool sup : {false, true}) {
        for (;;) {
            size_t count = 0;
            uint64_t pick = 0, pick_stamp = UINT64_MAX;
            for (const Slot& x : slots_) {
                if (x.superseded != sup) continue;
                ++count;
                if (x.req == req_ || x.req == req || (x.req == parent_ && !x.superseded)) continue;
                uint64_t st = 0;
                for (const Anchor& y : anchors_)
                    if (y.req == x.req) st = std::max(st, y.stamp);
                if (st < pick_stamp) pick = x.req, pick_stamp = st;
            }
            if (count <= max_slots_ || pick == 0) break;
            drop_slot(pick);
        }
    }
    while (spare_.size() > 2) spare_.pop_back();   // a buffer or two for the next request's states, no more
    if (req == req_) ++rep_.anchors_taken;
}

template<class E>
void BlockResume<E>::commit_slot(const std::vector<int32_t>& held, int64_t approx, uint64_t req) {
    const Clock::time_point t0 = Clock::now();
    const int64_t blocks = (int64_t) held.size() / grain_;
    size_t put = 0;
    if (blocks > 0) {
        const std::vector<kvc::BlockId> chain = p_.chain(held.data(), (size_t) (blocks * grain_));
        for (int64_t j = 0; j < blocks; ++j) put += put_block(chain, j, approx) ? 1 : 0;
    }
    const double put_ms = ms_since(t0);
    bool end = false;
    const Clock::time_point t1 = Clock::now();
    if (max_slots_ > 0 && req != 0 && !held.empty() && e_.pos() == (int64_t) held.size()) {
        std::shared_ptr<std::vector<uint8_t>> st = state_buffer();
        e_.save_state(st->data());
        take_anchor(held, (int64_t) held.size(), std::move(st), "end", approx, req);
        end = true;
    }
    if (log_)
        std::fprintf(log_, "strata-poly: block cache: batch slot answer done: %zu tokens held, %zu new blocks in %.1f ms, "
                           "end anchor %s in %.1f ms, %zu anchors for %zu conversations\n",
                     held.size(), put, put_ms, end ? "taken" : "not taken", ms_since(t1), anchors_.size(), slots());
}

template<class E>
int64_t BlockResume<E>::resume(const std::vector<int32_t>& ids) {
    rep_ = Report{};
    mark_.reset();
    ++req_;
    parent_ = 0;
    const int64_t n = (int64_t) ids.size();
    rep_.n = n;
    if (seen_on_) {
        rep_.seen = 0;
        for (const auto& q : seen_) rep_.seen = std::max(rep_.seen, common(q, ids));
    }
    const int64_t cap = std::max<int64_t>(0, n - 1);   // a token to read is left, for the logits
    const int64_t len = (int64_t) seq_.size();
    const int64_t c = common(seq_, ids);

    const Clock::time_point tm = Clock::now();
    const std::vector<kvc::BlockId> chain = p_.chain(ids.data(), (size_t) n);
    // the request whose anchors this one goes on from: its conversation's last turn, which this one supersedes
    {
        int64_t at = -1;
        for (const Anchor& a : anchors_)
            if (a.pos <= n && a.pos > at && fits(a, ids, chain)) at = a.pos, parent_ = a.req;
        if (Slot* p = parent_ != 0 ? slot(parent_) : nullptr) {
            ++p->uses;
            if (p->uses > 1) p->superseded = false;   // a place several go on from
        }
    }

    // the request goes on from the end of the live sequence: nothing to bring back
    if (state_ok_ && len > 0 && c == len && len <= cap) {
        rep_.way = "extend";
        rep_.r = rep_.s = rep_.from_live = len;
        rep_.match_ms = ms_since(tm);
        return len;
    }

    const int64_t c_live = std::min(c, cap);
    // all n tokens: a prompt of whole blocks that the cache has whole resumes at n-1 from its last block's rows
    // (asked of the first n-1 only, that block was not found, and 128 more tokens were read)
    const int64_t blocks = (int64_t) p_.match(ids.data(), (size_t) n);
    rep_.match_ms = ms_since(tm);
    int64_t rb = blocks * grain_;
    int64_t r = std::max(c_live, std::min(rb, cap));
    int64_t s = std::max<int64_t>(0, r - k_);
    rep_.cost_replay = (r - s) + (n - r);

    // the furthest anchor the request starts with, whose rows are there: the live sequence's, or the cache's
    // blocks before its part block
    Anchor* best = nullptr;
    for (Anchor& a : anchors_) {
        if (a.pos > cap || !fits(a, ids, chain)) continue;
        if (a.pos > c_live && a.pos / grain_ > blocks) continue;
        if (!best || a.pos > best->pos) best = &a;
    }
    if (best) rep_.cost_tip = n - best->pos;

    if (best && rep_.cost_tip <= rep_.cost_replay) {
        Anchor& a = *best;
        const int64_t j = a.pos / grain_;
        std::vector<kvc::Rows> loaded;
        bool ok = true;
        int64_t j0 = j;
        if (c_live < a.pos) {   // rows [0, pos) are not all live: the blocks past the live prefix and the part block
            j0 = c_live / grain_;
            ok = load_blocks(chain, j0, j, verify_ ? &loaded : nullptr) == j;
            if (ok && !a.tail.empty())
                e_.load_rows(a.tail_rows.data(), j * grain_, (int64_t) a.tail.size(), j * grain_, (int64_t) a.tail.size());
        }
        if (ok) {
            const Clock::time_point t0 = Clock::now();
            e_.load_state(a.state->data(), a.pos);
            rep_.replay_ms = ms_since(t0);   // the state's copy to the card
            seq_.assign(ids.begin(), ids.begin() + a.pos);
            state_ok_ = true;
            approx_from_ = a.approx;
            a.stamp = ++clock_;
            rep_.way = "anchor";
            rep_.anchor_kind = a.kind;
            rep_.r = rep_.s = a.pos;
            rep_.from_live = c_live >= a.pos ? a.pos : j0 * grain_;
            rep_.from_cache = a.pos - rep_.from_live;
            if (verify_ && c_live < a.pos) {
                verify_blocks(loaded, j0, a.pos);
                if (!a.tail.empty()) {
                    std::vector<uint8_t> back(a.tail_rows.size());
                    e_.save_rows(j * grain_, (int64_t) a.tail.size(), back.data());
                    rep_.tail_rows_same = back == a.tail_rows;
                }
            }
            return a.pos;
        }
        // a block under the anchor is gone: it goes, and the request replays from what is there
        spare_.push_back(std::move(a.state));
        anchors_.erase(anchors_.begin() + (best - anchors_.data()));
        best = nullptr;
    }

    // rows [0, r) into the engine: the live prefix's are there, the cache's blocks past it are loaded
    std::vector<kvc::Rows> loaded;   // STRATA_BLOCK_VERIFY: what each loaded block was
    int64_t j0 = 0;
    if (rb > c_live) {
        j0 = c_live / grain_;   // the block the live prefix ends in comes whole from the cache
        const int64_t got = load_blocks(chain, j0, rb / grain_, verify_ ? &loaded : nullptr);
        if (got * grain_ < rb) {   // a block failed: the cache's part ends before it
            rb = got * grain_;
            if (rb <= c_live) j0 = 0, loaded.clear();
            r = std::max(c_live, std::min(rb, cap));
            s = std::max<int64_t>(0, r - k_);
        }
        rep_.from_live = rb > c_live ? j0 * grain_ : r;
        rep_.from_cache = r - rep_.from_live;
    } else {
        rep_.from_live = r;
    }

    // the state: rebuilt from empty at s by reading [s, r), the exact rows [s, r) put back after
    const Clock::time_point t1 = Clock::now();
    const int64_t old_approx = approx_from_;
    const int64_t keep = old_approx >= 0 && old_approx < r ? old_approx : -1;
    if (r == 0) {
        e_.reset();
        approx_from_ = -1;
    } else {
        stash_.resize((size_t) (r - s) * row_);
        if (r > s) e_.save_rows(s, r - s, stash_.data());
        e_.load_state(zero_.data(), s);
        read_tokens(ids.data() + s, r - s);
        if (r > s) e_.load_rows(stash_.data(), s, r - s, s, r - s);
        approx_from_ = s > 0 ? (keep >= 0 ? keep : r) : keep;
    }
    rep_.replay_ms = ms_since(t1);
    rep_.replayed = r - s;
    rep_.r = r;
    rep_.s = s;
    rep_.way = r == 0 ? "fresh" : "replay";
    seq_.assign(ids.begin(), ids.begin() + r);
    state_ok_ = true;

    if (verify_ && r > 0) {
        verify_blocks(loaded, j0, r);
        if (r > s) {
            std::vector<uint8_t> back(stash_.size());
            e_.save_rows(s, r - s, back.data());
            rep_.replay_rows_same = back == stash_;
        }
    }
    return r;
}

template<class E>
void BlockResume<E>::commit() {
    const Clock::time_point t0 = Clock::now();
    const int64_t blocks = (int64_t) seq_.size() / grain_;
    if (blocks > 0) {
        const std::vector<kvc::BlockId> chain = p_.chain(seq_.data(), (size_t) (blocks * grain_));
        for (int64_t j = 0; j < blocks; ++j) rep_.put_blocks += put_block(chain, j) ? 1 : 0;
    }
    rep_.put_ms = ms_since(t0);
    // the state at the end of the answer: the conversation's next turn starts with the prompt and the answer
    if (max_slots_ > 0 && state_ok_ && (int64_t) seq_.size() > rep_.n && e_.pos() == (int64_t) seq_.size()) {
        const Clock::time_point t1 = Clock::now();
        std::shared_ptr<std::vector<uint8_t>> st = state_buffer();
        e_.save_state(st->data());
        take_anchor((int64_t) seq_.size(), std::move(st), "end");
        rep_.end_save_ms = ms_since(t1);
    }
    if (seen_on_) {
        // the sequence, unless one before it holds it whole; ones it holds whole go
        const auto holds = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            return a.size() >= b.size() && std::equal(b.begin(), b.end(), a.begin());
        };
        if (std::none_of(seen_.begin(), seen_.end(), [&](const auto& q) { return holds(q, seq_); })) {
            seen_.erase(std::remove_if(seen_.begin(), seen_.end(), [&](const auto& q) { return holds(seq_, q); }),
                        seen_.end());
            seen_.push_back(seq_);
        }
    }
}

template<class E>
bool BlockResume<E>::put_block(const std::vector<kvc::BlockId>& chain, int64_t j, int64_t approx) {
    if (p_.has(chain[(size_t) j])) return false;
    auto rows = kvc::make_rows((size_t) grain_ * row_);
    e_.save_rows(j * grain_, grain_, rows->data());
    const uint8_t flags = approx >= 0 && (j + 1) * grain_ > approx ? kvc::kFromReplay : 0;
    p_.put(chain[(size_t) j], j ? chain[(size_t) j - 1] : kvc::BlockId{}, (uint32_t) j, flags, std::move(rows));
    rep_.put_from_replay += flags ? 1 : 0;
    return true;
}

}  // namespace strata::poly
