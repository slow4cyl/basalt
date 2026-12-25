int ExpertTier::fetch(int layer, Lookup& lk, const Use* use) { return fetch_impl(layer, lk, use, nullptr); }

int ExpertTier::fetch_rows(int layer, Lookup& lk, const int* start) { return fetch_impl(layer, lk, nullptr, start); }

int ExpertTier::fetch_impl(int layer, Lookup& lk, const Use* use, const int* start) {
    fetch_active_.store(false, std::memory_order_relaxed);   // an early return leaves no stale fetch for finish_cpu to observe
    fetch_scratch_used_ = false;
    if (s_.diag_tier_frozen) return 0;
    if (direct_vram_ssd_) return fetch_direct_ssd(layer, lk, use, start);
    // with the RAM tier caching the file the bus stays with the reads and the promotions
    if (reads_.is_open()) return 0;
    const bool use_scratch = fetch_scratch_ != nullptr && fetch_scratch_banks_ > 0 && fetch_scratch_bank_bytes_ > 0;
    int np = 0, nf = 0;
    // Without scratch, only an expert that earned a permanent slot goes over the bus; with non-evicting fetch scratch,
    // every pinned RAM miss is eligible (hot ones claim a permanent slot, cold ones stage in scratch without thrashing LRU).
    const auto eligible = [&](int i) {
        return !lk.dropped[i] && pinned(layer, lk.experts[i]) && cuda_pinned(layer) &&
               (use_scratch || s_.admit_uses == 0 || lk.again[i]);
    };
    for (int i = 0; i < lk.k; ++i)
        if (!lk.dev[i] && !lk.peer[i] && !lk.dropped[i]) ++(eligible(i) ? np : nf);
    // Learn the PCIe-bus vs. CPU split dynamically in both single-link (one/split) and dual-link (peer) modes so the
    // machine's real PCIe bandwidth(s) and CPU memory throughput stay balanced across narrow and wide windows.
    const int win_tok = window_tokens_.load(std::memory_order_relaxed);
    const int regime = core::policy::bus_regime(win_tok);
    // On admit_uses == 0 tiers, narrow/medium windows (T <= 3: conv/prose) warm permanent VRAM slots first and use
    // fetch_scratch only as overflow when claim() returns < 0; wide speculative bursts (T >= 4: struct) gate
    // permanent admission behind earns_slot() so burst misses stream through scratch without thrashing warm LRU.
    const bool protect_lru = s_.admit_uses > 0 || win_tok >= 4;
    // Single-miss PCIe fetches in short windows (m == 1, T <= 3) stream through non-evicting fetch_scratch
    // on cold first misses so they offload the CPU without evicting warm VRAM slots; repeat misses still admit.
    const bool single_miss_scratch = use_scratch && np == 1 && nf == 0 && win_tok < 4;
    int left = core::policy::adaptive_bus_count(np, nf, bus_share_[regime].load(std::memory_order_relaxed));
    // A layer that sends every pinned miss over the bus pairs no CPU batch with it, so finish_cpu learns nothing and the
    // share freezes. Every 32nd such layer keeps its smallest miss on the CPU (near-zero overhead) to re-probe the split.
    if (nf == 0 && np >= 2 && left >= np && (bus_probe_tick_.fetch_add(1, std::memory_order_relaxed) & 31u) == 0) left = np - 1;
    // A second card fetches a link-weighted share of the bus's misses over its own link into a scratch slot and computes
    // them there (half on symmetric links; proportionally less/more on asymmetric PCIe topologies). Their main card slots
    // are claimed all the same (when they earn one), filled behind the window's work as a promotion is.
    core::PeerExperts* pc = peer_for(layer);   // this layer's second card: it computes the experts it fetches
    const double link0 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link0 : 1.0;
    const double link1 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link1 : 1.0;
    int far = pc ? std::min(core::policy::adaptive_peer_bus_count(left, link0, link1), pc->scratch_free()) : 0;
    const auto earns_slot = [&](int i) -> bool {
        if (s_.admit_uses > 0 && !lk.again[i]) return false;
        if (s_.admit_margin > 0 && !looks_.empty()) {
            uint64_t best = 0;
            const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
            const int32_t vs = oldest_slot(layer, /*homes_too=*/false, best, need);
            if (vs < 0 || best == tick_) return false;
            const int32_t vo = owner_[(size_t) vs];
            const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
            // Only protect warm slots (lv > 0): untouched slots after prompt/clear_looks() must warm immediately.
            if (lv > 0 && (int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) return false;
        }
        return true;
    };
    // Pick eligible RAM misses to fetch over PCIe. Prioritize experts shared by more tokens (one PCIe transfer serves
    // all of them on the GPU), then misses that earn a permanent VRAM slot; on mixed-rate v8 layers where CPU compute
    // time is nearly bitrate-independent while PCIe transfer scales linearly with blob size, prefer sending smaller
    // cold scratch misses over PCIe and leaving larger cold blobs for the CPU.
    int order[kMaxK];
    int n_ord = 0;
    bool ord_earns[kMaxK] = {};
    uint64_t ord_bytes[kMaxK] = {};
    const bool per_exp = has_per_expert(layer);
    for (int i = lk.k - 1; i >= 0; --i) {
        if (lk.dev[i] || lk.peer[i] || !eligible(i)) continue;   // pinned sources only
        order[n_ord++] = i;
        if (per_exp) {
            ord_earns[i] = use_scratch && protect_lru && earns_slot(i);
            ord_bytes[i] = blob_bytes_at(layer, lk.experts[i]);
        }
    }
    if (n_ord > 1) {
        std::stable_sort(order, order + n_ord, [&](int a, int b) {
            const int na = use ? use[a].nt : start ? start[a + 1] - start[a] : 1;
            const int nb = use ? use[b].nt : start ? start[b + 1] - start[b] : 1;
            if (na != nb) return na > nb;
            if (per_exp) {
                if (ord_earns[a] != ord_earns[b]) return ord_earns[a];
                if (ord_bytes[a] != ord_bytes[b]) return ord_bytes[a] < ord_bytes[b];
            }
            return lk.again[a] && !lk.again[b];
        });
    }
    int started = 0;
    int far_started = 0;
    const int bank = fetch_scratch_bank_;
    uint64_t scratch_off = 0;
    bool waited_scratch = false;
    for (int idx = 0; idx < n_ord && left > 0; ++idx) {
        const int i = order[idx];
        --left;
        const uint64_t e_bytes = blob_bytes_at(layer, lk.experts[i]);
        const bool admit = !use_scratch
                               ? true
                               : (single_miss_scratch ? (lk.again[i] && earns_slot(i))
                                                      : (!protect_lru || earns_slot(i)));
        if (far > 0 && pc->scratch_fits(e_bytes)) {
            if (admit) {
                const int32_t slot = claim(layer, lk.experts[i], lk.host[i], copy_stream_, false, false, /*later=*/true);
                if (slot < 0 && !use_scratch) continue;
            }
            lk.peer[i] = pc->fetch(lk.experts[i], lk.host[i], e_bytes);
            if (!lk.peer[i]) continue;
            --far;
            ++far_started;
        } else {
            int32_t slot = -1;
            if (admit) slot = claim(layer, lk.experts[i], lk.host[i], fetch_stream_, false, /*whole=*/true);
            if (slot >= 0) {
                lk.dev[i] = slot_ptr(slot);
                lk.host[i] = nullptr;
                ++started;
            } else if (use_scratch) {
                const uint64_t aligned = (e_bytes + 255ull) & ~uint64_t(255u);
                if (scratch_off + aligned > fetch_scratch_bank_bytes_) continue;
                if (!waited_scratch && fetch_scratch_released_[bank]) {
                    cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0);
                    fetch_scratch_released_[bank] = false;
                    waited_scratch = true;
                }
                uint8_t* dst = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_ + (size_t) scratch_off;
                cudaMemcpyAsync(dst, lk.host[i], e_bytes, cudaMemcpyHostToDevice, fetch_stream_);
                scratch_off += aligned;
                lk.dev[i] = dst;
                lk.host[i] = nullptr;
                ++started;
            } else {
                continue;
            }
        }
        lk.fetched[i] = true;
        --cpu_;
        ++fetched_;
    }
    fetch_scratch_used_ = scratch_off > 0;
    if (started) {
        cudaEventRecord(fetch_ev_, fetch_stream_);
        (void) cudaStreamQuery(fetch_stream_);   // submit the copies now: the driver can hold queued work until a query
        cudaStreamWaitEvent(copy_stream_, fetch_ev_, 0);   // keep background promotions behind this layer's critical-path fetch
    }
    if (started > 0 || far_started > 0) {
        fetch_main_ = started > 0;
        fetch_peer_ = far_started > 0 ? pc : nullptr;
        fetch_active_.store(true, std::memory_order_release);   // finish_cpu weighs the fetch event(s) against the CPU share
    }
    return started;
}

bool ExpertTier::await_fetch(cudaStream_t main, std::string& err) {
    if (direct_vram_ssd_) return await_direct_ssd(main, err);
    const cudaError_t ce = cudaStreamWaitEvent(main, fetch_ev_, 0);
    if (ce == cudaSuccess) return true;
    err = std::string("waiting for expert fetch: ") + cudaGetErrorString(ce);
    return false;
}

void ExpertTier::release_fetch(cudaStream_t main) {
    if (!fetch_scratch_used_ || fetch_scratch_banks_ <= 0) return;
    const int bank = fetch_scratch_bank_;
    fetch_scratch_used_ = false;
    if (fetch_done_ev_[bank])
        fetch_scratch_released_[bank] = cudaEventRecord(fetch_done_ev_[bank], main) == cudaSuccess;
    if (fetch_scratch_banks_ > 1) fetch_scratch_bank_ ^= 1;
}

void ExpertTier::promote(int layer, const Lookup& lk) {
    if (s_.diag_tier_frozen) return;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.fetched[i] || lk.dropped[i] || !pinned(layer, lk.experts[i]) || !cuda_pinned(layer)) continue;   // pinned sources only
        // with the RAM tier caching the file, the experts the CPU keeps computing; else a repeat miss
        if (reads_.is_open() && s_.admit_uses == 0 ? !core::policy::count_use(uses_[(size_t) layer * n_expert_ + lk.experts[i]]) : !lk.again[i]) continue;
        if (s_.admit_margin > 0 && !looks_.empty()) {   // only an expert looked up enough more than its victim
            uint64_t best = 0;
            const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
            const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, need);
            if (vs < 0 || best == tick_) {
                // Keep peer promotions reachable when the main card has no evictable slot; without peers nothing can claim.
                if (peers_.empty()) continue;
            } else {
                const int32_t vo = owner_[(size_t) vs];
                const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
                if ((int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) continue;
            }
        }
        if (!move_to_peer(layer, lk.experts[i], lk.host[i]))
            claim(layer, lk.experts[i], lk.host[i], copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true);
    }
}
