// src/models/mistral5/kernels/scan_parity.hpp - bitwise prompt state and readout over repeated ring turns.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

// Compare all 24 heads with a nonzero initial state. Include tails, both
// state layouts and the two extremes of normal full-size chunks.
inline bool test_full_head_batches() {
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess) return false;
    if (prop.major != 12 || prop.minor != 0 || prop.multiProcessorCount < 96 || prop.sharedMemPerBlockOptin < 73760)
        return true;
    const GdpShape g{};
    const int R = 16384, C = g.conv_cols(), L = g.heads * (1 + g.n + g.rec_n()), O = g.out_cols();
    const size_t S = (size_t) O * kGdpK;
    if (g.heads != 24 || g.n != 3 || C != 16896 || L != 480) return false;
    float* conv = dev(seeded_uniform((size_t) R * C, -0.0625f, 0.0625f, 435));
    float* ab = dev(seeded_uniform((size_t) R * L, 0.10f, 0.95f, 143));
    float* initial = dev(seeded_uniform(S, -0.25f, 0.25f, 731));
    float* state = zeros<float>(S);
    float* out = zeros<float>((size_t) R * O);
    ck("single-card scan allocation");
    gdp_gram(conv, C, ab, L, R, g, nullptr);
    bool ok = true;
    for (int rows : {2048, 2049, 4095, 8192, 10240, R}) {
        const size_t y = (size_t) rows * O;
        auto scan = [&](bool batch, bool alias) {
            const float* src = alias ? state : initial;
            if (batch) gdp_scan_prompt_tp2(conv, ab, L, src, state, rows, g, out, nullptr);
            else gdp_scan_prompt(conv, C, ab, L, src, state, rows, g, out, nullptr);
        };
        scan(false, false);
        const auto a = host(out, y), b = host(state, S);
        for (bool alias : {false, true}) {
            cudaMemset(out, 0xff, y * sizeof(float));
            cudaMemset(state, 0xff, S * sizeof(float));
            if (alias) cudaMemcpy(state, initial, S * sizeof(float), cudaMemcpyDeviceToDevice);
            scan(true, alias);
            const auto c = host(out, y), d = host(state, S);
            ok &= !std::memcmp(a.data(), c.data(), y * sizeof(float)) &&
                  !std::memcmp(b.data(), d.data(), S * sizeof(float));
            ok &= std::all_of(c.begin(), c.end(), [](float x) { return std::isfinite(x); }) &&
                  std::all_of(d.begin(), d.end(), [](float x) { return std::isfinite(x); });
            ck("full-head scan parity");
        }
        if (rows == R || rows == 2048) {
            const double one = time_us([&] { scan(false, false); }, 12);
            const double many = time_us([&] { scan(true, false); }, 12);
            const double bytes = (double) (rows * (C + 24 * 16 + O) + 2 * S) * sizeof(float);
            std::printf("bench gdp fp32 H=24 R=%d row=%.2f us batch=%.2f us logical=%.1f/%.1f GB/s\n",
                        rows, one, many, bytes / (1000 * one), bytes / (1000 * many));
        }
    }
    cudaFree(conv), cudaFree(ab), cudaFree(initial), cudaFree(state), cudaFree(out);
    return ok;
}

inline bool test_scan_bits() {
    constexpr int R = 129;
    Rng rng(87);
    const auto data = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float& x : v) x = (rng.unit() - 0.5f) * scale;
        return dev(v);
    };
    const uint64_t outputs[] = {0x921ecac5861ad011ull, 0x428d7b34e39a056cull, 0xa977fb72d9c8b655ull, 0x06ce4ed0568c1fe6ull};
    const uint64_t states[] = {0xd6cb66eb876d07f5ull, 0x0363adaf6a93edd0ull, 0xbbf3f2d2b58798caull, 0x498f8d4f71a0edbdull};
    bool ok = true;
    for (int n = 1; n <= 4; ++n) {
        GdpShape g;
        g.n = n;
        const int lab = g.heads * (1 + n + g.rec_n()), cols = g.out_cols();
        const size_t count = (size_t) cols * kGdpK;
        float* conv = data((size_t) R * g.conv_cols(), 0.125f);
        float* ab = data((size_t) R * lab, 1.f);
        float* state = data(count, 0.0625f);
        float* split = zeros<float>(count);
        cudaMemcpy(split, state, count * sizeof(float), cudaMemcpyDeviceToDevice);
        float* out = zeros<float>((size_t) R * cols);
        gdp_gram(conv, g.conv_cols(), ab, lab, R, g, nullptr);
        gdp_scan_prompt(conv, g.conv_cols(), ab, lab, state, state, R, g, out, nullptr);
        const auto y = host(out, (size_t) R * cols), s = host(state, count);
        const auto hy = fnv1a64(y.data(), y.size() * sizeof(float)), hs = fnv1a64(s.data(), s.size() * sizeof(float));
        ok &= hy == outputs[n - 1] && hs == states[n - 1];
        // Exercise both sides of the first ring wrap, including a separate destination for the state.
        for (int cut : {7, 8, 9, 63}) {
            cudaMemset(out, 0xff, y.size() * sizeof(float));
            gdp_scan_prompt(conv, g.conv_cols(), ab, lab, split, state, cut, g, out, nullptr);
            gdp_scan_prompt(conv + cut * g.conv_cols(), g.conv_cols(), ab + cut * lab, lab, state, state, R - cut, g,
                            out + cut * cols, nullptr);
            ok &= host(out, y.size()) == y && host(state, count) == s;
        }
        cudaFree(split);
        cudaFree(conv), cudaFree(ab), cudaFree(state), cudaFree(out);
    }
    return ok && test_full_head_batches();
}

}  // namespace basalt::models::mistral5::kernel_test
