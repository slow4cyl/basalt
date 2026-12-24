// Make a deterministic, untrained MXFP8 output matrix. Use offset zero with head.cpp.
// Pass equal or band. The latter doubles the first 8192 row scales.
// Each little-endian group of four bytes holds four independent E4M3 codes.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "equal") && std::strcmp(argv[1], "band"))) return 2;
    const bool band = std::strcmp(argv[1], "band") == 0;
    std::mt19937 rng(6623);
    uint32_t tile[24][33];
    for (int row = 0; row < 262144; ++row) {
        const uint32_t exponent = 127 - 10 + (band && row < 8192);
        for (auto& block : tile) {
            block[0] = exponent * 0x01010101u;
            // Random signs with E4M3 magnitudes 32..120.
            for (int col = 1; col <= 32; ++col) block[col] = (rng() & 0x8f8f8f8fu) | 0x60606060u;
        }
        if (std::fwrite(tile, sizeof(tile), 1, stdout) != 1) return 1;
    }
    return std::fflush(stdout) == 0 ? 0 : 1;
}
