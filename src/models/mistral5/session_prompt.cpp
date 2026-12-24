// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/mixed_prompt.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/prompt_pass.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::models::mistral5 {

namespace {
constexpr int kStopEvery = 4;   // blocks between looks for a stop inside a pass
}

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as a pass of
// its buffers holds, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err,
                           const model::PrefillRequest* request) {
    const int E = g_.n_embd;
    // The server can pass several images in a single read (#3668). Keep mixed
    // reads separate from the text-only checkpoint, workspace and copy policies.
    const model::PrefillRequest* mixed = request && request->n_images ? request : nullptr;
    if (mixed) request = nullptr;
    // A change to the copy map invalidates the prompt's staging tables.
    if (prompt_->retained_copies() && !prompt_end(err)) return false;
    const bool tail = rows <= chunk_from();
    const bool text = tokens && !embeds && !mixed;
    const bool small = text && rows <= ShortStaging::limit &&
        (pos0 + rows <= PromptPath::kMaxChunk ||
         (request && request->resumed_text && pos0 == request->pos && rows == request->n_tokens &&
          selective_suffix(pos0, rows, request->total_tokens)));
    if (!windows && !tail && !prompt_->begin(stream_, rows, windows, err, text, small)) return false;
    if (windows || tail) {
        prompt_->before_window();
        // A window can overwrite the spare score workspace and taps.
        if (request && request->checkpoint && request->checkpoint->boundary)
            request->checkpoint->boundary->view.regions.clear();
        // Pair unscored windows for short solo text and resumed suffixes.
        // A partial final window can keep both pieces when they use the same
        // attention bucket and no pending copy plan relies on the extra step.
        const bool solo = request && request->adaptive_copies && tokens && !embeds && w_.R == kSoloRows;
        const bool full = solo && rows >= kSoloRows && pos0 + kSoloRows <= 262144;
        const bool join = solo && rows > kRows && rows < kSoloRows && pos0 + rows <= 262144 &&
                          keys_of(pos0 + kRows - 1) == keys_of(pos0 + rows - 1) &&
                          !m_.experts()->peer() && !m_.experts()->filling_limit();
        if (!join) rows = full ? kSoloRows : std::min(kRows, rows);
        if (mixed) {
            embeds = image_window(*mixed, pos0, E, rows);
            if (embeds) tokens = nullptr;
        }
        if (embeds && cudaMemcpyAsync(w_.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        // Read the final token with the preceding text, but leave it out
        // of the prompt length, checkpoints and history. Decode still owns
        // its output projection and sampling. Never enlarge the KV backing.
        const int64_t last = pos0 + rows;
        if (solo && request->final_token >= 0 && request->final_token < g_.n_vocab &&
            !request->more && !request->rows_after && !request->next_n &&
            last == request->pos + request->n_tokens && rows > 0 && rows < kSoloRows &&
            last <= 262144 && last < backed_ && !shared_end_ && segs_.empty() &&
            m_.slots() == 1 && !m_.batch_rows() && m_.mtp() && g_.n_embd == 3072 &&
            !m_.experts()->peer() && !m_.experts()->filling_limit() && keys_of(last) == keys_of(last - 1)) {
            int32_t joined[kSoloRows];
            std::copy_n(tokens, rows, joined);
            joined[rows] = request->final_token;
            if (!forward(joined, rows + 1, pos0, 0, nullptr, err, -1, rows + 1 <= kRows || rows + 1 == kSoloRows))
                return false;
            prepared_ = {last, rows};
            return true;
        }
        // Avoid retaining a graph for each of the fifteen possible suffix lengths.
        return forward(tokens, rows, pos0, 0, embeds ? w_.hn : nullptr, err, -1, !join);
    }
    // a pass of S chunks of R rows, run block by block so that each layer's staged experts serve every chunk of it; a
    // chunk's rows, states and caches go as they would one chunk after the other
    const int offered = rows;
    const int R = prompt_->chunk_rows();
    if (m_.slots() == 1) rows = prompt_->pass_rows(rows);
    int S = std::max(1, std::min(prompt_->pass_cap(), (rows + R - 1) / R));
    if (S > 1 && rows - (S - 1) * R <= kRows) --S;   // a window-sized tail uses the window kernels
    rows = std::min(rows, S * R);
    // Decode scratch is idle after settle() during a solo staged prompt. No
    // outstanding window and no subsequent step may share that scratch.
    model::PrefillCheckpoint* cp = request && g_.gdp.heads * (1 + g_.gdp.n) % 4 == 0
                                       ? request->checkpoint : nullptr;
    // The caller has backed this whole text request. On a fresh, private
    // read, only positions through this pass can be read or written by the
    // mixer and drafter. Reuse the unfilled tail for another pass's streams.
    // Keep the first checkpoint on its original boundary and leave restored
    // sessions, incomplete passes and short suffixes on their usual path.
    const int owned = S;
    const int64_t streams = (int64_t) R * kStreams * E * sizeof(float);
    const int64_t bytes = streams + (int64_t) 2 * R * sizeof(int32_t);
    const bool fresh = request && !request->pos && tokens && !embeds && offered == request->n_tokens - pos0 &&
        g_.n_embd == 3072 && m_.context() == (1 << 20) && m_.slots() == 1 && w_.R == kSoloRows &&
        m_.experts()->off_card() && m_.tier() && m_.tier()->peers().empty() && !m_.tier()->spill().experts &&
        segs_.empty() && !shared_end_ && !win_rows_ && cells_ && owned == prompt_->pass_cap() &&
        (!cp || !cp->boundary || !cp->boundary->view.regions.empty());
    const int64_t offset = fresh ? prompt_tail_offset(R, S, rows, pos0, request->n_tokens, backed_, cs_, bytes) : 0;
    if (offset) {
        S *= 2;
        rows *= 2;
    }
    const PromptCapture view = cp ? prompt_capture(cp->pos, request->pos + request->n_tokens, pos0, rows,
                                                   R, g_.gdp.conv - 1, kRows) : PromptCapture{};
    // The first 16 rows of the idle input record hold both convolution
    // histories. The other 16 rows hold the earlier recurrent state.
    const int64_t hist = (int64_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols();
    const int64_t plane = (int64_t) g_.gdp_layers() * kRows * g_.gdp.conv_cols();
    model::PrefillCheckpoint* extra = view.chunk >= 0 && cp && cp->earlier && cp->earlier->pos < cp->pos &&
        m_.slots() == 1 && 2 * hist <= plane && (int64_t) gs_floats_ <= plane ? cp->earlier : nullptr;
    const PromptCapture prior = extra ? prompt_capture(extra->pos, request->pos + request->n_tokens, pos0, rows,
                                                       R, g_.gdp.conv - 1, kRows) : PromptCapture{};
    // The single-session index and logits buffer is idle during a staged
    // pass. MTP history only builds keys. All snapshots leave the device
    // before the next window can consume this scratch.
    model::PrefillCheckpoint* near = extra && cp->nearby && extra->pos < cp->nearby->pos &&
        cp->nearby->pos < cp->pos && w_.R == kSoloRows && w_.scores &&
        w_.score_cap >= (int64_t) gs_floats_ + hist ? cp->nearby : nullptr;
    const PromptCapture nearby = near ? prompt_capture(near->pos, request->pos + request->n_tokens, pos0, rows,
                                                       R, g_.gdp.conv - 1, kRows) : PromptCapture{};
    // The second free plane in window scratch is independent of the three late checkpoints.
    // It is usable only during a complete solo staged pass, and may not exist at shorter contexts.
    const int64_t plane_floats = (int64_t) gs_floats_ + hist;
    // A separate document end uses the main view for its nearest point,
    // leaving the first score plane unused. The second stays independent.
    model::PrefillCheckpoint* middle = extra && prior.chunk >= 0 && cp->interior &&
        (!cp->nearby || near) && cp->interior->pos < extra->pos && w_.R == kSoloRows && w_.scores &&
        w_.score_cap >= 2 * plane_floats ? cp->interior : nullptr;
    const int64_t cut = middle ? interior_position(middle->pos, middle->latest, pos0, R) : -1;
    const PromptCapture interior = middle && cut < extra->pos
        ? prompt_capture(cut, request->pos + request->n_tokens, pos0, rows, R, g_.gdp.conv - 1, kRows)
        : PromptCapture{};
    // At a pass boundary the previous pass already produced every state.
    // Copy it before the new chunks write the histories. The ordinary
    // scratch lifetime still ends with this final, uninterrupted pass.
    const bool at_start = middle && cut == pos0 && middle->latest >= cut && request->pos < pos0 &&
                          win_rows_ == 0 && win_pos_ == pos0 && (!m_.mtp() || mtp_next_ == pos0 - 1);
    const auto save_end = [&](float* dst, float* last) {
        const auto copy = [&](float* to, const float* from, size_t count) {
            return cudaMemcpyAsync(to, from, count * sizeof(float), cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
        };
        if (copy(dst, gs_, gs_floats_) && copy(dst + gs_floats_, gconv_, hist) &&
            (!m_.mtp() || copy(last, h_last_, E))) return true;
        err = "copying the previous pass's end state";
        return false;
    };
    if (at_start && !save_end(w_.scores + plane_floats, tap_ + 3 * E)) return false;
    // The staged chunks never use the solo score buffer. In place of the
    // nearby capture, retain one settled pass without changing any chunk.
    model::PrefillCheckpoint* first = cp && !cp->nearby && cp->interior && cp->earlier ? cp->boundary : nullptr;
    if (first && first->view.regions.empty() && request->pos == 0 && pos0 >= first->pos &&
        pos0 <= first->latest && pos0 < cp->interior->pos && pos0 > 0 && pos0 % 4096 == 0 &&
        m_.slots() == 1 && w_.R == kSoloRows && w_.scores && w_.score_cap >= 2 * plane_floats &&
        win_rows_ == 0 && win_pos_ == pos0 && (!m_.mtp() || mtp_next_ == pos0 - 1)) {
        if (!save_end(w_.scores, tap_ + 2 * E)) return false;
        first->pos = pos0;
        state_view(first->view, w_.scores, w_.scores + gs_floats_, tap_ + 2 * E);
    }
    // Copy only a settled state, before a later pass can write it. Existing pass sizes
    // and all of the final cuts stay unchanged. At most one new point per boundary.
    if (first && !first->passes.empty() && !first->view.regions.empty() && !request->pos &&
        pos0 > first->pos && pos0 % 4096 == 0 && pos0 < cp->interior->pos && !win_rows_ &&
        win_pos_ == pos0 && (!m_.mtp() || mtp_next_ == pos0 - 1)) {
        for (auto& point : first->passes) {
            if (point.saved > 0) continue;
            if (point.pos <= 0 || pos0 < point.pos || !point.host || point.bytes != running_bytes()) break;
            core::RunningState state;
            state_view(state, gs_, gconv_, h_last_);
            if (!core::running_copy_out(state, point.host, err)) return false;
            point.saved = pos0;
            break;
        }
    }
    const auto cuts = [&](int s) {
        return SnapshotRows{prior.rows_in(s), view.rows_in(s), nearby.rows_in(s), interior.rows_in(s)};
    };
    Work& w = prompt_->work();
    struct RestoreChunk {
        PromptPath* path;
        ~RestoreChunk() { path->use(0); }
    } restore{prompt_};
    const auto select = [&](int s) {
        if (s < owned) return prompt_->use(s);
        uint8_t* base = cells_ + offset + (s - owned) * bytes;
        w.streams = reinterpret_cast<float*>(base);
        w.io = reinterpret_cast<int32_t*>(base + streams);
    };
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };
    try {
        for (int s = 0; s < S; ++s) {
            select(s);
            const int32_t* ids = tokens ? tokens + (size_t) s * R : nullptr;
            prompt_->stage(ids, n_of(s), at(s), stream_);
            if (embeds) {
                cudaMemcpyAsync(w.hn, embeds + (size_t) s * R * E, (size_t) n_of(s) * E * 4, cudaMemcpyHostToDevice, stream_);
                replicate_streams(w.hn, n_of(s), E, w.streams, stream_);
            } else if (m_.embedding_host() && reuse_embedding_rows(ids, n_of(s), g_.n_vocab)) {
                // Each staged chunk has separate streams and token IDs. Projection scratch
                // is shared serially and stays idle until these gathers finish.
                embed_prompt(m_.embedding(), w.io, n_of(s), E, g_.n_vocab, w.streams, true, w.proj, stream_);
            } else {
                embed_streams(m_.embedding(), w.io, n_of(s), E, w.streams, stream_);
            }
            // Both gather paths above have finished using their temporary
            // storage before the next operation on this stream. Only this
            // chunk's intersection with a picture replaces the token rows.
            if (mixed && !overlay_images(*mixed, at(s), n_of(s), E,
                    [&](const float* data, int row, int count) {
                        if (cudaMemcpyAsync(w.hn, data, (size_t) count * E * sizeof(float),
                                            cudaMemcpyHostToDevice, stream_) != cudaSuccess) return false;
                        replicate_streams(w.hn, count, E, w.streams + (size_t) row * kStreams * E, stream_);
                        return true;
                    })) {
                err = "cannot copy the picture's rows into the prompt";
                return false;
            }
        }
        // The pinned offset scratch is safe after the stream's sole token
        // upload. A short restored suffix needs it for only its new rows.
        const bool suffix = request && request->resumed_text && pos0 == request->pos && rows == request->n_tokens &&
                            selective_suffix(pos0, rows, request->total_tokens);
        // Once all streams are in place, a single chunk can use selective
        // expert loads regardless of how the input rows were produced.
        const bool single_pass = S == 1 && tokens && !embeds && (pos0 + rows <= PromptPath::kMaxChunk || suffix);
        const bool last = request && tokens && !embeds &&
            PromptRefill::final_pass(rows, pos0 + rows - request->pos, request->n_tokens, request->total_tokens,
                                     request->more, request->rows_after, request->next_n, chunk_from());
        const bool final_text = single_pass && request && request->rows_after == 0 &&
            request->next_n == 0 && !request->more && request->total_tokens == rows && request->n_tokens == rows;
        prompt_->start(stream_, single_pass ? rows : 0, last, final_text);
        if (S == 1) body(w, rows, 0, keys_of(pos0 + rows - 1), false, -1, pos0 + rows, cuts(0));
        bool stopped = false;
        for (int bi = 0; S > 1 && bi < (int) m_.blocks().size(); ++bi) {
            // The host runs well ahead of the card, so a stop is looked for every few blocks after the card has caught up
            // (it is idle for the time the next launches take). A stopped pass leaves the session stale, as a stop between
            // passes does: nothing continues from it.
            if (stop_ && *stop_ && bi > 0 && bi % (offset ? kStopEvery / 2 : kStopEvery) == 0) {
                cudaStreamSynchronize(stream_);
                if ((*stop_)()) {
                    stopped = true;
                    break;
                }
            }
            for (int s = 0; s < S; ++s) {
                select(s);
                prompt_->hold(s + 1 < S);
                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi, at(s) + n_of(s), cuts(s));
            }
        }
        prompt_->hold(false);
        if (stopped) {
            cudaStreamSynchronize(stream_);
            rows = 0;
            return true;
        }
        for (int s = 0; s < S; ++s) {
            select(s);
            const int n = n_of(s);
            const int64_t p0 = at(s);
            const int32_t* tk = tokens ? tokens + (size_t) s * R : nullptr;
            if (S > 1) {
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
            }
            if (!m_.mtp()) continue;
            // Each saved suffix will supply its own first token on restore.
            const auto tap = [&](int cut, float* dst) {
                return cut == 0 || cudaMemcpyAsync(dst, w.hn + (size_t) (cut - 1) * E, (size_t) E * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
            };
            if (!tap(view.rows_in(s), tap_) || !tap(prior.rows_in(s), tap_ + E) ||
                !tap(nearby.rows_in(s), tap_ + 2 * E) || !tap(interior.rows_in(s), tap_ + 3 * E)) {
                err = "copying a document checkpoint row";
                return false;
            }
            std::vector<int32_t> next((size_t) n);
            for (int i = 0; i < n; ++i) next[(size_t) i] = tk ? tk[i] : g_.img_token;
            if (p0 > 0 && mtp_next_ == p0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = p0 + n - 1;
        }
        if (offset && cudaMemsetAsync(cells_ + offset, 0, (size_t) owned * bytes, stream_) != cudaSuccess) {
            err = "clearing the prompt streams";
            return false;
        }
    } catch (const std::exception& e) {
        // A failed launch can unwind before the side stream records or joins its event.
        (void) cudaStreamSynchronize(side_);
        prompt_->drain_host();
        prompt_->hold(false);
        err = e.what();
        return false;
    }
    if (view.chunk >= 0) state_view(cp->view, gs_win_, rec_in_, tap_);
    if (prior.chunk >= 0) state_view(extra->view, rec_conv_, rec_in_ + hist, tap_ + E);
    if (nearby.chunk >= 0) state_view(near->view, w_.scores, w_.scores + gs_floats_, tap_ + 2 * E);
    if (at_start || interior.chunk >= 0) {
        middle->pos = cut;
        state_view(middle->view, w_.scores + plane_floats, w_.scores + plane_floats + gs_floats_, tap_ + 3 * E);
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode.
bool Session::prompt_end(std::string& err) { return prompt_->end(stream_, err); }

// A staged pass still has a substantial transfer cost even when only nonempty experts are required.
// Retain the original crossover and the same prompt arithmetic on each side of the boundary.
int Session::chunk_from() const {
    constexpr int kCopiedFrom = 320;
    return m_.experts()->off_card() ? kCopiedFrom : 2 * kRows;
}

// The bytes the expert copies a lend closed need to open again, before a read that runs as chunks: the server's idle
// conversations leave VRAM for them first (pool_yield_read). Otherwise the conversations a burst of requests left
// beside the card keep its room, and every later prompt reads in windows. 0 while a read holds the copies.
uint64_t Session::prompt_room_wanted(int64_t tokens) {
    if (tokens <= chunk_from() || prompt_->began()) return 0;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return m_.tier()->closed_wanted(free_b);
}

// A full single-user part, with a safe chunk tail even on a narrow plan.
// Leave shorter tails and explicit reproducibility on the usual split path.
bool Session::prefill_checkpoint(int64_t pos, int64_t end) const {
    return m_.slots() == 1 && g_.gdp.conv > 1 && g_.gdp.conv - 1 <= kRows &&
           g_.gdp.heads * (1 + g_.gdp.n) % 4 == 0 &&
           end >= 4096 && end <= 49152 && end % 4096 > 320 && pos < end &&
           pos >= end - 128 && pos % 4096 >= g_.gdp.conv - 1;
}

bool Session::prefill_mixed_images() const {
    const char* v = std::getenv("BASALT_NANO_MIXED");
    return v && std::strcmp(v, "1") == 0 && m_.slots() == 1 && !m_.batch_rows() && !m_.experts()->peer();
}

// A prompt piece: passes of chunks (PromptPath::begin sizes them to the piece and the card's room), a short tail in
// windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    prepared_ = {};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos < 0 || r.n_tokens < 0 || r.pos > m_.context() - r.n_tokens)
        return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    std::vector<int32_t> marked;
    if (r.n_images && (!prefill_mixed_images() || r.yield || r.chunk_rows || r.beside || r.between ||
                       r.others || r.checkpoint || !image_tokens(r, g_.img_token, g_.n_vocab, marked)))
        return {model::Status::Error, "mistral5: invalid or unsupported mixed prompt"};
    const int32_t* tokens = r.n_images ? marked.data() : r.tokens;
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = r.stop ? &r.stop : nullptr;
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    if (!m_.draft_ctx(tokens, r.n_tokens, -1, stream_))
        return {model::Status::Error, "mistral5: the draft vocabulary update failed"};
    int done = 0;
    const bool alone = m_.slots() == 1 && !r.yield && !r.chunk_rows && !r.beside && !r.between && !r.others && !r.n_images;
    bool windows = prompt_windows(r.n_tokens, r.pos, alone, m_.experts()->has_draft_copies(),
                                  m_.experts()->priority_ready());
    // A stream of medium reads used to discard the outstanding plan on every miss.
    // Publish finished rows before begin_window and enqueue the next group only
    // after the prompt window launches and reserves its inputs.
    // A bounded suffix on a restored session can keep its published tables too.
    const bool resumed = alone && r.adaptive_copies && r.pos >= 1024 && r.pos + r.n_tokens <= 262144 &&
                         r.n_tokens <= 832 && m_.experts()->has_draft_copies();
    // Longer suffixes can reuse the tables only after all four priority layers are published.
    // In-flight plans retain the 400 or 576 row limit imposed by filling_limit().
    if (resumed && m_.experts()->priority_ready()) windows = true;
    const bool progress_plan = alone && r.adaptive_copies && r.n_tokens >= 128 &&
                               (r.pos + r.n_tokens <= 1024 || (resumed && r.n_tokens <= 576)) &&
                               r.n_tokens <= m_.experts()->filling_limit();
    // A repetitive restored tail can reuse the same transfer plan as an
    // initial repetitive text. Never change a window with a plan in flight.
    const bool repeat_tail = resumed && r.resumed_text && segs_.empty() &&
                             selective_suffix(r.pos, r.n_tokens, r.total_tokens);
    if (windows && !r.n_images && r.adaptive_copies && (!r.pos || repeat_tail) && !progress_plan &&
        m_.context() == (1 << 20) && g_.n_expert == 512 && g_.n_moe == 28 && g_.n_used == 10 &&
        m_.stage_slot() == 3342336 && m_.experts()->off_card() && m_.tier() &&
        !m_.tier()->frozen() && m_.tier()->peers().empty() && !m_.tier()->spill().experts &&
        stage_repeated(r.tokens, r.n_tokens, r.total_tokens, r.more)) windows = false;
    windows = windows || progress_plan;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        // the chunks left, spread evenly over the passes they need (7 chunks, 3 a pass: 3, 2, 2), so the last pass is not a lone
        // short tail that waits for a whole sweep of the staging
        const int left = r.n_tokens - t0;
        // Keep a short final read on the same window kernels as a single-chunk pass.
        const int tail = left % PromptPath::kMaxChunk;
        const int bulk = left > tail && tail <= chunk_from() ? left - tail : left;
        const int chunks = (bulk + PromptPath::kMaxChunk - 1) / PromptPath::kMaxChunk;
        const int passes_left = (chunks + prompt_->pass_limit() - 1) / prompt_->pass_limit();
        int n = std::min(bulk, (chunks + passes_left - 1) / passes_left * PromptPath::kMaxChunk);
        // One independent text read can use the entire staged pass, including
        // the three-buffer plan. Otherwise keep the upstream balanced batches.
        if (alone) n = prompt_lookahead(left, PromptPath::kMaxChunk, true);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (progress_plan && !m_.experts()->advance_prompt(err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(tokens + t0, nullptr, n, at, windows, err, (r.n_images || (alone && segs_.empty())) ? &r : nullptr))
            return {model::Status::Error, "mistral5: " + err};
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        hist_.insert(hist_.end(), tokens + t0, tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) stale_ = false;
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    model::ImageJob job;
    job.data = data;
    job.bytes = bytes;
    auto r = encode_images(&job, 1);
    if (r.ok()) {
        rows = std::move(job.rows);
        n_rows = job.n_rows;
        grid = job.grid;
    }
    return r;
}

int Session::image_group_limit() const {
    const char* v = std::getenv("BASALT_NANO_IMAGES");
    return v && std::strcmp(v, "1") == 0 && m_.flags().vision_stream && m_.slots() == 1 &&
           !m_.batch_rows() && !m_.experts()->peer() ? ImageEncoder::kMaxGroup : 1;
}

model::Result Session::encode_images(model::ImageJob* jobs, int count) {
    prepared_ = {};
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    // Drop temporary decode copies first. Only borrow tier slots if the encoder still needs room.
    std::string err;
    core::ExpertTier* tier = m_.tier();
    const uint64_t room = enc.region_bytes();
    bool borrowed = false;
    auto fits = [&] {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) return free_b >= tier->free_floor() + room;
        (void) cudaGetLastError();
        err = "cannot query free memory for the image encoder";
        return false;
    };
    if (tier && !fits()) {
        if (!err.empty()) return {model::Status::Error, "mistral5: " + err};
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (!fits()) {
            if (!err.empty()) return {model::Status::Error, "mistral5: " + err};
            if (!tier->frozen()) {
                if (tier->partial_lend()) (void) tier->lend(room);
                else if (tier->main_card_homes() > 0) tier->shrink();
                else tier->lend_all();
                tier->settle();
                borrowed = true;
            }
            if (!borrowed || !fits()) {
                std::string restore;
                if (borrowed && !prompt_->restore_tier(stream_, restore)) return {model::Status::Error, "mistral5: " + restore};
                if (err.empty()) err = "no room on the card for the image encoder (" + std::to_string(room >> 20) + " MiB)";
                return {model::Status::Error, "mistral5: " + err};
            }
        }
    }
    bool encoded = false;
    try {
        encoded = enc.encode_images(jobs, count, brk.data(), end.data(), err);
    } catch (const std::exception& e) {
        // Preprocessing and materialising the output rows can allocate after the tier has lent its slots.
        err = e.what();
    }
    if (borrowed) {
        std::string restore;
        if (!prompt_->restore_tier(stream_, restore)) return {model::Status::Error, "mistral5: " + restore};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_rows); !b.ok()) return b;
    std::string err;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    bool windows = false;
    for (int t0 = 0; t0 < n_rows;) {
        int n = std::min(PromptPath::kMaxChunk, n_rows - t0);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(nullptr, rows + (size_t) t0 * E, n, pos + t0, windows, err))
            return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
