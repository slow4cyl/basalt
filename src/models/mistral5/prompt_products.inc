mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx8_planes(m, xq_, rows, y, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mlp_ready(up, down, rows, y, st);
}

void PromptPath::feed(const Mx8& up, const Mx8& down, float* streams, const float* update, const float* update2,
                      const float* write, const float* retain, const float* logit, const float* norm, int rows,
                      float* y, cudaStream_t st) {
    stream_feed(streams, update, update2, write, retain, m_.geo().max_forget, logit, norm, m_.geo().rms_eps,
                rows, xq_, st);
    mlp_ready(up, down, rows, y, st);
}

void PromptPath::mlp_ready(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, xq_, rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, xq_, rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    mx8_planes(down, eb_.xq_h, rows, y, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, xb_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y,
                         int64_t ld_y, bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::gdp_planes(const Mx8& projection, const float* planes, int rows, float* out, const uint16_t* weights,
                            int64_t n_out, float* ab, int64_t ld, cudaStream_t st) {
    // The mixer plane is dead before the recurrent scan reuses its storage.
    const auto* bf = reinterpret_cast<const uint16_t*>(planes);
    mx8_planes(projection, bf + (size_t) rows * projection.K, rows, out, st);
    gemm_xb(weights, n_out, projection.K, bf, rows, ab, ld, false, st);
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st, bool packed) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    if (first_pending_) issue_initial();
    const auto* hi = packed ? reinterpret_cast<const uint16_t*>(x) : xb_;
    if (!packed) bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_xb(lat_down, g.n_latent, E, hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, hi, rows, rlog, g.n_expert, false, st);
    if (!packed) bf16_lo(x, xb_, n, st);
    gemm_xb(router, g.n_expert, E, packed ? hi + n : xb_, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

bool PromptPath::batched_scan(int rows, bool parallel) {
    if (!scan_batch_ || rows < 2048 || rows > rows_) return false;
    if (!scan_reported_) {
        basalt::log::info("basalt mistral5", "gdp scan fp32: %d rows (%d heads, %s)",
                          rows, m_.geo().gdp.heads, parallel ? "parallel" : "serial");
        scan_reported_ = true;
    }
    return true;
}

float* PromptPath::scan_destination(int rows) const {
    // After the routing and GDP projections, the router plane can hold the gate. The scan
    // still owns conv, so a joined chunk cannot send the expert outputs to ex_rows there.
    // A single, two-bank FP8 read may run its ready group beside GDP.
    // Leave CPU assistance, joined chunks and late rows on their normal paths.
    if (selective_rows_ && (!scan_batch_ || rows != selective_rows_ || rows <= PromptHost::kLimit || assisted_ ||
        w_->combine_early || m_.context() != (1 << 20) || m_.kv_fmt() != KvFmt::Fp8)) return nullptr;
    if (rows < 2048 || rows > rows_ || !staging_ || m_.slots() != 1 ||
        !m_.tier()->peers().empty() || m_.tier()->spill().experts) return nullptr;
    const Geometry& g = m_.geo();
    if (g.n_embd != 3072 || g.n_used != 10 || g.n_latent != 768 || g.n_ff_exp != 4096 ||
        g.n_expert != 512 || g.n_moe != 28 || g.gdp.heads != 24 || g.gdp.n != 3 || g.gdp.conv != 4 ||
        eb_.xq_h != w_->proj) return nullptr;
    if (!w_->combine_early) return w_->ex_rows;
    // Both areas fit in the old projection. Round up before the stores of the down product.
    const size_t offset = (ExpertBufs::hidden_bytes(g, rows) + 255) & ~size_t(255);
    const size_t bytes = (size_t) rows * g.n_used * g.n_latent * sizeof(float);
    const size_t room = (size_t) rows * (g.gdp.conv_cols() + g.gdp.out_cols()) * sizeof(float);
    return offset + bytes <= room ? w_->proj + offset / sizeof(float) : nullptr;
}

void PromptPath::latent(int l, const float* lat, const int32_t* ids, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
    // Start transfers before the mixer as usual. Its fork event publishes
    // the sorted indices, split plan and ready prefix to the side stream.
    if (selective_rows_) {
        if (pending_ != -1) throw std::runtime_error("an expert group is still pending");
        const auto& g = m_.geo();
        bk::moe_sort(ids, rows, g.n_used, g.n_expert, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
        ready_blocks_ = stage_active(l, rows, st);
    }
}

void PromptPath::experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (selective_rows_) {
        if (l != pending_ || rows != selective_rows_) throw std::runtime_error("wrong ready expert group");
        run_group(l, rows, out, eb_.split_plan, ready_blocks_, st);
        return;
    } else if (staging_) {
        require_stage(cudaStreamWaitEvent(st, copied_[l & 1], 0));
    }
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st, m_.tier()->sparse_down(), m_.tier()->fmt(l).down_sectors);
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        require_stage(cudaEventRecord(done_[l & 1], st));
        const int next = l + (shared_stage_ ? 1 : 2);
        if (next < g.n_moe) issue(next);
        else if (refill_last_ && l + 2 == g.n_moe) refill_draft();
    }
}

void PromptPath::run_group(int l, int rows, float* out, int32_t* plan, int blocks, cudaStream_t st) {
    if (!blocks) return;
    const Geometry& g = m_.geo();
    const size_t offset = (size_t) l * g.n_expert;
    ExpertBufs group = eb_;
    group.blk = plan;
    expert_products(g, group, reinterpret_cast<const unsigned long long*>(up_ptrs_ + offset),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + offset), xq_lat_, rows, nullptr, rows,
                    (int64_t) rows * g.n_used, out, st, m_.tier()->sparse_down(), m_.tier()->fmt(l).down_sectors, nullptr, blocks);
}

void PromptPath::finish_experts(int l, int rows, float* out, cudaStream_t st) {
    if (!selective_rows_) return;
    if (l != pending_ || rows != selective_rows_) throw std::runtime_error("wrong pending expert group");
    const int n = m_.geo().n_expert + 1;
    const bool proposed = assisted_ && host_->count;
    if (proposed) host_->join();
    const bool collected = proposed && host_->rejected != host_->selected;
    if (proposed && host_->rejected.any()) {
        // Restore only rejected experts. The original group offsets remain unchanged.
        stage_selected(l, io_h_, true);
        auto* restored = io_h_ + 3 * n;
        prompt_cpu_omit(host_->selected & ~host_->rejected, restored);
        late_blocks_ = restored[n - 1];
        require_stage(cudaMemcpyAsync(eb_.split_plan + n, restored, n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        require_stage(cudaEventRecord(staged_, st));
    }
    if (collected) {
        // The bounds readback completed earlier uses of out. The live GPU groups write
        // disjoint rows. Publish the CPU rows before recording the final copy event.
        for (int i = 0; i < host_->count; ++i) {
            if (host_->rejected[host_->jobs[i].expert]) continue;
            batch_dst_.push_back(out + (size_t) host_->jobs[i].dest * PromptHost::kWidth);
            batch_src_.push_back(host_->data->result[i]);
            batch_len_.push_back(PromptHost::kWidth * sizeof(float));
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        require_stage(cudaEventRecord(copied_[l & 1], copy_));
    }
    if (proposed && l + 1 >= initial_prompt_layers(rows) && l + 1 < m_.geo().n_moe)
        stage_selected(l + 1, nullptr);
    // The next bounds readback on st finishes all result transfers before reuse.
    require_stage(cudaStreamWaitEvent(st, copied_[l & 1], 0));
    run_group(l, rows, out, eb_.split_plan + n, late_blocks_, st);
    require_stage(cudaEventRecord(done_[l & 1], st));
    pending_ = -1;
}
