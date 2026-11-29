#pragma once
// The --block-cache path of strata-poly: how a request resumes when the engine keeps no recurrent state but the
// one at the end of its live sequence (and one more, at n-1 of the last prompt).  It talks to the engine through
// its low-level primitives only (reset, load_state, save_state, save_rows, load_rows, read) and to the cache
// through KvCacheProvider.  None of the conversation cache (conversations.hpp) is used.
//
// Session::generate() drives it as it drives Conversations: resume() puts the engine at the place the prompt is
// read from, read() records what the engine read, before(at, last) is where the tip state is taken.  After the
// request, commit() gives the cache the new whole blocks.
//
// Resume, for a request of n tokens that does not extend the live sequence whole:
//   - the tip: the exact state at n-1 of the last prompt, if the request starts with those tokens; reads n - tip;
//   - replay: r = the furthest of the common prefix with the live sequence (its rows are in VRAM) and
//     grain * (blocks the cache has); the rows [0, r) the engine lacks are fetched and loaded; s = max(0, r - K);
//     the exact rows [s, r) are set aside, the state goes to empty at s (load_state of zeros), tokens [s, r) are
//     read to rebuild the state, and the exact rows [s, r) go back over the ones the replay computed.  Reads
//     (r - s) + (n - r).
// The cheaper of the two is taken.

#include "kv_cache_provider.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

template<class E>
class BlockResume {
public:
    using Clock = std::chrono::steady_clock;

    struct Report {
        const char* way = "fresh";   // extend, tip, replay, fresh
        int64_t n = 0, r = 0, s = 0;
        int64_t from_cache = 0, from_live = 0, replayed = 0;
        size_t blocks_fetched = 0;
        uint64_t disk_fetches = 0;
        double match_ms = 0, fetch_ms = 0, replay_ms = 0, tip_save_ms = 0, tip_save2_ms = -1;
        int64_t cost_tip = -1, cost_replay = -1;
        int64_t seen = -1;   // STRATA_BLOCK_SEEN: the longest prefix shared with an earlier sequence
        size_t put_blocks = 0, put_from_replay = 0, inline_put_blocks = 0;
        double put_ms = 0, inline_put_ms = 0;
        // STRATA_BLOCK_VERIFY=1
        int verified = 0;              // 1 checked
        size_t blocks_same = 0, blocks_checked = 0;
        bool replay_rows_same = true;
    };

    BlockResume(E& e, kvc::KvCacheProvider& p, int64_t replay_tokens, FILE* log)
        : e_(e), p_(p), k_(replay_tokens), log_(log), row_(e.row_bytes()), grain_(128) {
        zero_.assign(e_.state_bytes(), 0);
        tip_.resize(e_.state_bytes());
        verify_ = std::getenv("STRATA_BLOCK_VERIFY") && std::string(std::getenv("STRATA_BLOCK_VERIFY")) == "1";
        no_tip_ = std::getenv("STRATA_BLOCK_NO_TIP") && std::string(std::getenv("STRATA_BLOCK_NO_TIP")) == "1";
        seen_on_ = std::getenv("STRATA_BLOCK_SEEN") && std::string(std::getenv("STRATA_BLOCK_SEEN")) == "1";
        tip_twice_ = std::getenv("STRATA_BLOCK_TIP_TWICE") && std::string(std::getenv("STRATA_BLOCK_TIP_TWICE")) == "1";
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
    void turn_at(int64_t) {}
    int64_t until_checkpoint(int64_t, int64_t want) const { return want; }
    void before(int64_t at, bool last) {
        if (!last || at < 1 || no_tip_) return;
        const Clock::time_point t0 = Clock::now();
        e_.save_state(tip_.data());
        rep_.tip_save_ms = ms_since(t0);
        if (tip_twice_) {   // diagnosis: the second copy has no work of the read's left to wait for on the card
            const Clock::time_point t1 = Clock::now();
            e_.save_state(tip_.data());
            rep_.tip_save2_ms = ms_since(t1);
        }
        tip_pos_ = at;
        tip_ok_ = true;
        tip_approx_ = approx_from_;
    }
    void inside(int64_t, int64_t, std::vector<std::pair<int64_t, uint8_t*>>& out) { out.clear(); }
    /// The engine read these tokens (the prompt's, or the answer's as it goes).  A block they complete goes to the
    /// cache now, inside the read's time: after a long prompt the copies from the card held the next request up
    /// (237 blocks after a 30K prompt: 569 ms).
    void read(const int32_t* t, int64_t n) {
        const int64_t had = (int64_t) seq_.size() / grain_;
        seq_.insert(seq_.end(), t, t + n);
        const int64_t now = (int64_t) seq_.size() / grain_;
        if (now <= had) return;
        const Clock::time_point t0 = Clock::now();
        const std::vector<kvc::BlockId> chain = p_.chain(seq_.data(), (size_t) (now * grain_));
        size_t put = 0;
        for (int64_t j = had; j < now; ++j) put += put_block(chain, j) ? 1 : 0;
        rep_.inline_put_blocks += put;
        rep_.inline_put_ms += ms_since(t0);
    }
    /// A read was given up: the rows of seq_ are good, the state is not.
    int64_t rewind() {
        state_ok_ = false;
        tip_ok_ = false;
        return (int64_t) seq_.size();
    }
    void prompt_was(int64_t) {}
    const std::vector<int32_t>& seq() const { return seq_; }
    /// The tokens resume() replayed: generate() counts them read, not reused.
    int64_t replayed() const { return rep_.replayed; }

    /// After an engine error: nothing in the engine is known.
    void drop() {
        seq_.clear();
        state_ok_ = tip_ok_ = false;
        approx_from_ = -1;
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
        if (rep_.seen >= 0)
            std::fprintf(log_, "strata-poly: block cache: seen: %lld of the %lld tokens were in an earlier sequence\n",
                         (long long) rep_.seen, (long long) rep_.n);
        if (rep_.tip_save2_ms >= 0)
            std::fprintf(log_, "strata-poly: block cache: tip state saved again at once in %.1f ms\n", rep_.tip_save2_ms);
        if (rep_.verified)
            std::fprintf(log_, "strata-poly: block cache: verify: %zu of %zu cached blocks in [0, r) equal byte for "
                               "byte; replay rows [s, r) restored exactly: %s\n",
                         rep_.blocks_same, rep_.blocks_checked, rep_.replay_rows_same ? "yes" : "NO");
        std::fflush(log_);
    }

private:
    static double ms_since(Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    }
    static int64_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        const size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return (int64_t) i;
    }
    bool put_block(const std::vector<kvc::BlockId>& chain, int64_t j);
    void read_tokens(const int32_t* t, int64_t n) {
        for (int64_t i = 0; i < n;) {
            const int64_t m = std::min<int64_t>(n - i, e_.max_read());
            if (!e_.read(t + i, (int) m)) throw std::runtime_error("block cache: the replay's read was given up");
            i += m;
        }
    }

    E& e_;
    kvc::KvCacheProvider& p_;
    int64_t k_;
    FILE* log_;
    size_t row_;
    int64_t grain_;
    bool verify_ = false, tip_twice_ = false, no_tip_ = false, seen_on_ = false;   // STRATA_BLOCK_VERIFY, _TIP_TWICE, _NO_TIP

    std::vector<int32_t> seq_;        // the live sequence: its rows are in the engine
    bool state_ok_ = true;            // the engine's state is the one at the end of seq_
    int64_t approx_from_ = -1;        // rows of seq_ from here on came from a rebuilt state (-1: none)
    std::vector<uint8_t> zero_, tip_, stash_;
    int64_t tip_pos_ = -1, tip_approx_ = -1;
    // STRATA_BLOCK_SEEN=1, a measure only: the sequences before (prompt and answer), to say how many tokens of a
    // request no earlier one had
    std::vector<std::vector<int32_t>> seen_;
    bool tip_ok_ = false;
    Report rep_;
};

template<class E>
int64_t BlockResume<E>::resume(const std::vector<int32_t>& ids) {
    rep_ = Report{};
    const int64_t n = (int64_t) ids.size();
    rep_.n = n;
    if (seen_on_) {
        rep_.seen = 0;
        for (const auto& q : seen_) rep_.seen = std::max(rep_.seen, common(q, ids));
    }
    const int64_t cap = std::max<int64_t>(0, n - 1);   // a token to read is left, for the logits
    const int64_t len = (int64_t) seq_.size();
    const int64_t c = common(seq_, ids);

    // the request goes on from the end of the live sequence: nothing to bring back
    if (state_ok_ && len > 0 && c == len && len <= cap) {
        rep_.way = "extend";
        rep_.r = rep_.s = rep_.from_live = len;
        return len;
    }

    const Clock::time_point tm = Clock::now();
    const int64_t c_live = std::min(c, cap);
    // all n tokens: a prompt of whole blocks that the cache has whole resumes at n-1 from its last block's rows
    // (asked of the first n-1 only, that block was not found, and 128 more tokens were read)
    const int64_t blocks = (int64_t) p_.match(ids.data(), (size_t) n);
    rep_.match_ms = ms_since(tm);
    int64_t rb = blocks * grain_;
    int64_t r = std::max(c_live, std::min(rb, cap));
    int64_t s = std::max<int64_t>(0, r - k_);
    const int64_t cost_replay = (r - s) + (n - r);
    const bool tip = tip_ok_ && tip_pos_ >= 1 && tip_pos_ <= cap && c >= tip_pos_;
    const int64_t cost_tip = tip ? n - tip_pos_ : -1;
    rep_.cost_tip = cost_tip;
    rep_.cost_replay = cost_replay;

    if (tip && cost_tip <= cost_replay) {
        rep_.way = "tip";
        const Clock::time_point t0 = Clock::now();
        e_.load_state(tip_.data(), tip_pos_);
        rep_.replay_ms = ms_since(t0);   // the state's copy to the card
        seq_.resize((size_t) tip_pos_);
        state_ok_ = true;
        approx_from_ = tip_approx_;
        rep_.r = rep_.s = rep_.from_live = tip_pos_;
        return tip_pos_;
    }
    tip_ok_ = false;   // the rows under it may go now; before() takes a new one at this prompt's n-1

    // rows [0, r) into the engine: the live prefix's are there, the cache's blocks past it are loaded
    std::vector<kvc::Rows> loaded;   // STRATA_BLOCK_VERIFY: what each loaded block was
    int64_t j0 = 0;
    if (rb > c_live) {
        j0 = c_live / grain_;   // the block the live prefix ends in comes whole from the cache
        const Clock::time_point t0 = Clock::now();
        const std::vector<kvc::BlockId> chain = p_.chain(ids.data(), (size_t) rb);
        const std::vector<kvc::BlockId> want(chain.begin() + j0, chain.end());
        const uint64_t disk0 = p_.stats().fetch_disk;
        const std::shared_ptr<kvc::Fetch> f = p_.fetch(want);
        int64_t got = j0;
        for (size_t i = 0; i < want.size(); ++i) {
            kvc::Rows rows = f->wait(i);
            if (!rows) break;
            const int64_t at = (j0 + (int64_t) i) * grain_;
            e_.load_rows(rows->data(), at, grain_, at, grain_);
            if (verify_) loaded.push_back(rows);
            ++got;
        }
        rep_.blocks_fetched = (size_t) (got - j0);
        rep_.disk_fetches = p_.stats().fetch_disk - disk0;
        rep_.fetch_ms = ms_since(t0);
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
        rep_.verified = 1;
        std::vector<uint8_t> now((size_t) grain_ * row_);
        for (size_t i = 0; i < loaded.size(); ++i) {
            const int64_t at = (j0 + (int64_t) i) * grain_;
            if (at + grain_ > r) {   // the block that r falls in: only its rows before r count
                const int64_t m = r - at;
                std::vector<uint8_t> part((size_t) m * row_);
                e_.save_rows(at, m, part.data());
                // the block's rows as save_rows would have written them for [at, at + m): layer after layer
                std::vector<uint8_t> want(part.size());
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
    if (blocks == 0) return;
    const std::vector<kvc::BlockId> chain = p_.chain(seq_.data(), (size_t) (blocks * grain_));
    for (int64_t j = 0; j < blocks; ++j) rep_.put_blocks += put_block(chain, j) ? 1 : 0;
    rep_.put_ms = ms_since(t0);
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
bool BlockResume<E>::put_block(const std::vector<kvc::BlockId>& chain, int64_t j) {
    if (p_.has(chain[(size_t) j])) return false;
    auto rows = kvc::make_rows((size_t) grain_ * row_);
    e_.save_rows(j * grain_, grain_, rows->data());
    const uint8_t flags = approx_from_ >= 0 && (j + 1) * grain_ > approx_from_ ? kvc::kFromReplay : 0;
    p_.put(chain[(size_t) j], j ? chain[(size_t) j - 1] : kvc::BlockId{}, (uint32_t) j, flags, std::move(rows));
    rep_.put_from_replay += flags ? 1 : 0;
    return true;
}

}  // namespace strata::poly
