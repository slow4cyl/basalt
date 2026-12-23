// src/models/museglimmer/session_prompt.cpp - a Muse Glimmer session's prompt: the chunks of the canonical grid.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/vision/video.hpp"

namespace basalt::models::museglimmer {

// A prompt read in pieces of the canonical grid (each ends at the next multiple of the chunk size at the absolute position): a
// piece that reaches past its chunk's first decode window of rows runs the prompt path, one within them decode windows,
// so a prompt's rows take the same arithmetic in one call, one call a piece, or calls cut past a chunk's first window
// (the server's turn checkpoint). A piece read beside batch windows (r.beside, on a worker thread)
// runs on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares
// no scratch, stream or graph with the windows.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    keep_before(r.pos);
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside) cudaStreamSynchronize(stream_);   // after the session's own work
    // The request only promises continuity to this stop. Leave split, concurrent
    // and non-text paths alone. A cancelled read can resume sooner than planned.
    const bool skip_unread = !r.beside && !m_.cut().split() && g_.q8;
    const int grid = prompt_chunk(g_);
    const int64_t end = r.pos + r.n_tokens;
    const int64_t stop = end + std::clamp<int64_t>(r.rows_after, 0, m_.context() - end);
    // With two global KV heads, 12 consumer warps, G=16 and 170 SMs,
    // 1020 rows fill exactly one wave. 1024 needs a second wave for
    // eight warps. Repartition only a continuous span of prompt rows.
    // A final decode fragment on the canonical grid remains untouched.
    const int64_t begin = std::max<int64_t>(32768, r.pos);
    const int64_t limit = end % grid <= kRows ? end - end % grid : end;
    // A cached turn can start near the end of a grid cell. Two partial
    // reads then scan the same long history. Combine complete prompt
    // spans when this eliminates a pass, preserving the final decode tail.
    const int64_t span = limit - begin;
    const bool edit = skip_unread && span > 0 && span < 4 * grid && q8_prefill_mode() == Q8Prefill::Int8 &&
                      (span <= 1020 || !ds_ || !draft_reaches(*ds_, begin, (int)span, stop)) &&
                      (span + 1019) / 1020 < (limit - 1) / grid - begin / grid + 1;
    int sms = 0;
    const bool packed = skip_unread && !g_.q6k && !r.yield && m_.kv_host_vmm() && m_.sessions() == 1 &&
                        m_.kv_type() == KvType::I8 && q8_prefill_mode() != Q8Prefill::Both &&
                        grid == 1024 && g_.n_head == 32 && g_.n_kv == 2 && (span >= 4 * grid || edit) &&
                        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, m_.device()) == cudaSuccess && sms == 170;
    int windows = 0;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const bool inside = packed && at >= begin && at < limit;
        int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / grid + 1) * grid - at);
        if (inside) {
            const int left = (int) (limit - at);
            // Avoid an extra thin tail after a series of full chunks.
            n = left <= 1020 ? left : left < 1530 ? (left + 1) / 2 : 1020;
        }
        if (inside || (at + n - 1) % grid >= kRows) {   // the prompt path
            staged_parts_ = 0;
            prefix_valid_[1] = 0;
            const bool taps = !skip_unread || (ds_ && draft_reaches(*ds_, at, n, stop));
            const bool kv_only = skip_unread && at + n < stop;
            // The target can share a read. The drafter's BF16 reductions
            // can depend on the row count, so keep its original shapes.
            const int cut = edit && inside && taps ? grid - (int)(at % grid) : 0;
            try {
                if (m_.cut().split()) split_prompt(r.tokens + t0, nullptr, n, at);
                else sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside, -1, taps, kv_only, cut);
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("museglimmer: the prompt: ") + e.what()};
            }
            if (ds_ && taps) sh_->prompt.draft_commit(*ds_, n, at, ps, cut);
            else if (ds_) note_skip(*ds_, at, n);
            if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
            if (cudaStreamSynchronize(ps) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            head_rows_ = 0;     // no logits for these rows
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "museglimmer: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            const int64_t keys = stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, keys, logits_);
            draft_commit(x_->draft.dacc, n, at, stream_);
            x_ = sh_.get();
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "museglimmer: " + err};
            draft_commit(x_->draft.dacc, n, at, stream_);
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
    stale_ = false;
    return {};
}

// ---- [vision] pictures (vision/encoder.hpp): each <|patch|> run's rows are the projector's, read in place of the tokens'
// embeddings after their norm, at plain sequential positions and under the causal mask, as a prompt's chunks are.
model::Result Session::lend_encoder() {
    vision::ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "museglimmer: started without --vision"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the session stream failed"};
    // ENC runs between calls, each of which syncs its stream: nothing reads the prompt path's buffers until they come back
    Shared* sh = sh_.get();
    const uint64_t spare = m_.card_spare();
    const bool drop_graphs = m_.kv_host_vmm() && m_.kv_alias_prompt() && alone();
    enc.set_lender({[this, sh, spare, drop_graphs](uint64_t want, std::string& e) {
                        if (drop_graphs) clear_graphs();
                        sh->prompt.park();
                        size_t free_b = 0, total_b = 0;
                        cudaMemGetInfo(&free_b, &total_b);
                        if (free_b >= want + spare) return true;
                        std::string ue;
                        if (!sh->prompt.unpark(ue)) basalt::log::error("basalt museglimmer", "the prompt path's buffers: %s", ue.c_str());
                        e = "no device memory for the image encoder (" + std::to_string((unsigned long long) (want >> 20)) +
                            " MiB beside the card's " + std::to_string((unsigned long long) (spare >> 20)) + " MiB spare; " +
                            std::to_string((unsigned long long) (free_b >> 20)) + " MiB free with the prompt path's buffers lent)";
                        return false;
                    },
                    [sh] {
                        std::string e;
                        if (!sh->prompt.unpark(e)) {   // no prompt may run without them: the card is out of memory it just had
                            basalt::log::error("basalt museglimmer",
                                               "the prompt path's buffers lent to the image encoder cannot come back: %s", e.c_str());
                            std::abort();
                        }
                    }});
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    std::string err;
    grid = {};
    if (!m_.encoder().encode(data, bytes, rows, n_rows, grid.w, grid.h, err)) return {model::Status::Error, "museglimmer: " + err};
    return {};
}

// A video as MuseGlimmerVideoProcessor reads it: frames sampled at `fps` (at most max_frames, an even count), decoded at
// their own size, each pair resized to the video plan and encoded as one group; a group's time is its first frame's.
model::Result Session::encode_video(const std::string& path, double fps, int max_frames,
                                    const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                                    model::ImageGrid& grid, std::vector<double>& times) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    vision::ImageEncoder& enc = m_.encoder();
    const vision::Geometry& vg = enc.geometry();
    basalt::vision::VideoOptions vo;
    const int most = std::min(max_frames, vg.video_max_frames);
    const double rate = vision::sample_rate(fps, vg);
    vo.sample = [&](int64_t total, double src_fps) { return vision::sample_frames(total, src_fps, rate, most); };
    vo.source_size = true;
    vo.max_held_pixels = 1ll << 30;   // the frames at their own size, 3 GiB of RGB at most
    basalt::vision::Video v;
    std::string err;
    if (!basalt::vision::read_video(path, vo, v, err)) return {model::Status::Error, "museglimmer: " + err};
    const int n = (int) v.indices.size();
    int per = 0;
    if (!enc.encode_frames(v.frames, n, v.canvas.w, v.canvas.h, group, per, err)) return {model::Status::Error, "museglimmer: " + err};
    groups = (n + 1) / 2;
    const vision::ImagePlan p = vision::plan_video(v.canvas.w, v.canvas.h, vg);
    grid = {p.cols, p.rows};
    times.clear();
    for (int g = 0; g < groups; ++g) times.push_back((double) v.indices[(size_t) (2 * g)] / (v.fps > 0 ? v.fps : 24.0));
    return {};
}

void Session::images_done() { m_.encoder().release(); }

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "museglimmer: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    m_.encoder().release();   // the prompt path's buffers back, should a request read rows without images_done
    keep_before(pos);
    staged_parts_ = 0;
    prefix_valid_[1] = 0;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in
    std::string err;
    const int E = g_.n_embd;
    const int grid = prompt_chunk(g_);
    for (int t0 = 0; t0 < n_rows;) {   // pieces of the canonical grid, as prefill_chunk reads a prompt
        const int64_t at = pos + t0;
        const int n = (int) std::min<int64_t>(n_rows - t0, (at / grid + 1) * grid - at);
        try {
            if (m_.cut().split()) split_prompt(nullptr, rows + (size_t) t0 * E, n, at);
            else sh_->prompt.picture(rows + (size_t) t0 * E, n, at, caches_, stream_);
        } catch (const std::exception& e) {
            return {model::Status::Error, std::string("museglimmer: the picture: ") + e.what()};
        }
        if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.image_token);
        t0 += n;
    }
    head_rows_ = 0;   // no logits for these rows
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::museglimmer
