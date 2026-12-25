void gdp_conv_prompt(float* proj, int64_t ld, const float* w, float* state, int rows, const GdpShape& s,
                     float* history, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, void* stream) {
    const int cols = s.conv_cols(), n = s.conv - 1;
    if (n < 1 || n > 8 || rows < n || ld < cols) throw std::runtime_error("mistral5 gdp_conv_prompt: taps, rows or stride");
    const auto st = (cudaStream_t) stream;
    const unsigned tiles = (unsigned) s.tiles(rows);
    bk::launch_pdl(gdp_history_kernel, dim3((unsigned) ((cols * n + 255) / 256), tiles), dim3(256), 0, st,
                   proj, ld, state, history, cols, n, rows);
    const dim3 grid((unsigned) (cols / kGdpK + 1), tiles);
    const auto go = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, st, proj, ld, w, history, cols, ab, ld_ab, a_log, dt_bias, s.heads, s.n, rows);
    };
    switch (s.conv) {
    case 2: go(gdp_conv_prep_rows_kernel<2>); break;
    case 3: go(gdp_conv_prep_rows_kernel<3>); break;
    case 4: go(gdp_conv_prep_rows_kernel<4>); break;
    case 5: go(gdp_conv_prep_rows_kernel<5>); break;
    case 6: go(gdp_conv_prep_rows_kernel<6>); break;
    case 7: go(gdp_conv_prep_rows_kernel<7>); break;
    case 8: go(gdp_conv_prep_rows_kernel<8>); break;
    default: go(gdp_conv_prep_rows_kernel<9>); break;
    }
    check("gdp_conv_prompt");
}

void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream) {
    if (rows <= 0 || nseg <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_prep_segs_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (cudaStream_t) stream, proj, ld, w, cols, s.conv, ab_in, ld_ab, a_log, dt_bias, s.heads, s.n, segs, nseg, off);
    check("gdp_conv_prep_segs");
}

void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream) {
    if (nseg <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps), (unsigned) nseg);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_scan_segs_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 2: bk::launch_pdl(gdp_scan_segs_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 3: bk::launch_pdl(gdp_scan_segs_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 4: bk::launch_pdl(gdp_scan_segs_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan_segs");
}

void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_prep_kernel, dim3(rows), dim3(kPrepThreads), 0, (cudaStream_t) stream, conv, ab, ld_ab, a_log,
        dt_bias, s.heads, s.n);
    check("gdp_prep");
}

void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps));
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1:
        bk::launch_pdl(gdp_scan_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 2:
        bk::launch_pdl(gdp_scan_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 3: {
        // A multi-row scan keeps two sets of inputs live. Four warps per
        // block give the scheduler smaller units for that longer recurrence.
        constexpr int W = 4;
        if (rows > 1)
            bk::launch_pdl(gdp_scan_kernel<3, W>, dim3((warps + W - 1) / W), dim3(W * 32), 0, st, conv, ab, ld_ab,
                           state, state_out, rows, s.heads, out);
        else
            bk::launch_pdl(gdp_scan_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                           s.heads, out);
        break;
    }
    case 4:
        bk::launch_pdl(gdp_scan_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan");
}

void gdp_commit(const float* conv, const float* ab, float* state, int layers, int kept, const GdpShape& s, void* stream) {
    if (layers <= 0 || kept <= 0) return;
    if (kept > (layers == 1 ? kSoloRows : kRows)) throw std::runtime_error("mistral5 gdp_commit: rows");
    const dim3 grid((unsigned) ((s.heads * kGdpV + kScanWarps - 1) / kScanWarps), (unsigned) layers);
    const auto launch = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kScanWarps * 32), 0, (cudaStream_t) stream, conv, ab, state, kept, s.heads);
    };
    switch (s.n) {
    case 1: launch(gdp_commit_kernel<1>); break;
    case 2: launch(gdp_commit_kernel<2>); break;
    case 3: launch(gdp_commit_kernel<3>); break;
    case 4: launch(gdp_commit_kernel<4>); break;
    default: throw std::runtime_error("mistral5 gdp_commit: 1 to 4 Householder steps");
    }
    check("gdp_commit");
}

void gdp_gram(const float* conv, int64_t ld, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((s.heads + 7) / 8), (unsigned) rows), blk(256);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_gram_kernel<1>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    case 2: bk::launch_pdl(gdp_gram_kernel<2>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    case 3: bk::launch_pdl(gdp_gram_kernel<3>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    case 4: bk::launch_pdl(gdp_gram_kernel<4>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    default: throw std::runtime_error("mistral5 gdp_gram: 1 to 4 Householder steps");
    }
    check("gdp_gram");
}

void gdp_scan_prompt(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    // Share each staged query, key and record across twice as many values when two blocks per head fill the device.
    int dev = 0, sms = 0;
    const bool wide = core::current_device_integrated() && cudaGetDevice(&dev) == cudaSuccess &&
                      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0 && s.heads * 2 >= sms;
    const auto go = [&]<int Warps>() {
        constexpr int values = Warps * kScanRowsWarp;
        const dim3 grid((unsigned) (s.heads * (kGdpV / values)));
        const size_t smem = (size_t) kScanStages * ((kGdpK * (1 + s.n) + kScanRec + s.n * values) * sizeof(float) + 16);
        const auto launch = [&](auto kernel) {
            bk::launch_pdl(kernel, grid, dim3((Warps + 1) * 32), smem, st, conv, ld, ab, ld_ab, state, state_out, rows, s.heads, out);
        };
        switch (s.n) {
        case 1: launch(gdp_scan_prompt_kernel<1, Warps>); break;
        case 2: launch(gdp_scan_prompt_kernel<2, Warps>); break;
        case 3: launch(gdp_scan_prompt_kernel<3, Warps>); break;
        case 4: launch(gdp_scan_prompt_kernel<4, Warps>); break;
        default: throw std::runtime_error("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
        }
    };
    if (wide) go.template operator()<8>();
    else go.template operator()<4>();
    check("gdp_scan_prompt");
}

void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* codes, GdpCodes format, void* stream) {
    if (rows <= 0) return;
    const auto kernel = format == GdpCodes::MXFP8 ? gdp_gate_norm_kernel<true> : gdp_gate_norm_kernel<false>;
    bk::launch_pdl(kernel, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, y, codes);
    check("gdp_gate_norm");
}
