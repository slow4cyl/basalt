// src/models/mistral5/vision_test.cpp - a picture's plan and preprocessing against mistral_common 1.13.1's ImageEncoder
// (its cell grid, its block of tokens, and the processed array's sums and three sampled values) for three synthetic
// pictures: one upscaled to its cells, one within the limit, one shrunk to 1,540 pixels; and the encoder's
// metadata-only stage over a synthetic pack (no readable fd, no CUDA device).
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"
#include "models/mistral5/vision_reader.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

basalt::vision::Image synth(int w, int h) {
    basalt::vision::Image im;
    im.w = w;
    im.h = h;
    im.rgb.resize((size_t) w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = im.rgb.data() + ((size_t) y * w + x) * 3;
            p[0] = (uint8_t) ((x * 7 + y * 3) % 256);
            p[1] = (uint8_t) ((x * x + 5 * y) % 256);
            p[2] = (uint8_t) (((x ^ y) * 11) % 256);
        }
    return im;
}

struct Want {
    int w, h, ph, pw, tokens;
    double sum, abs, s0, s1, s2;
};

constexpr int kTypeF32 = 0, kTypeBF16 = 30;

void add_tensor(Pack& pack, const std::string& name, int type, uint64_t bytes) {
    TensorRef t;
    t.name = name;
    t.type = type;
    t.bytes = bytes;
    t.offset = 0;
    pack.tensors[name] = t;
}

Pack synth_pack(int layers, bool nano = false) {
    Pack pack;
    Geometry& g = pack.geo;
    g.n_embd = nano ? 3072 : 256;
    g.v_layers = layers;
    g.v_width = nano ? 2048 : 256;
    g.v_ff = nano ? 6144 : 512;
    g.v_heads = nano ? 16 : 2;
    g.v_patch = 14;
    g.v_image = 1540;
    g.v_merge = 2;
    g.v_theta = 10000.f;
    g.rms_eps = 1e-5f;
    const uint64_t W = g.v_width, F = g.v_ff, E = g.n_embd, pp = 3 * 14 * 14;
    add_tensor(pack, "v.patch_embd", kTypeBF16, W * pp * 2);
    add_tensor(pack, "v.ln_pre", kTypeF32, W * 4);
    add_tensor(pack, "v.pre_proj_norm", kTypeF32, W * 4);
    add_tensor(pack, "v.merger", kTypeBF16, W * W * 4 * 2);
    add_tensor(pack, "v.adapter_in", kTypeBF16, E * W * 2);
    add_tensor(pack, "v.adapter_out", kTypeBF16, E * E * 2);
    for (int l = 0; l < layers; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        add_tensor(pack, b + "attn_qkv", kTypeBF16, 3 * W * W * 2);
        add_tensor(pack, b + "attn_out", kTypeBF16, W * W * 2);
        add_tensor(pack, b + "ffn_gate_up", kTypeBF16, 2 * F * W * 2);
        add_tensor(pack, b + "ffn_down", kTypeBF16, W * F * 2);
        add_tensor(pack, b + "attn_norm", kTypeF32, W * 4);
        add_tensor(pack, b + "ffn_norm", kTypeF32, W * 4);
    }
    return pack;
}

int reader_cases() {
    using namespace basalt::platform;
    const std::string path = temp_dir() + "/basalt-vision-" + std::to_string(process_id()) + ".bin";
    std::vector<uint8_t> data((4u << 20) + 193);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 37 + i / 257);
    const int out = open_write_utf8(path);
    if (out < 0) return 1;
    const bool written = pwrite_all(out, data.data(), data.size(), 0);
    close_fd(out);
    const int fd = written ? open_fd_utf8(path) : -1;
    int fail = 0;
    auto require = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
        fail += !ok;
    };
    if (fd >= 0) {
        std::vector<uint8_t> dst(data.size() + 2, 0x5a);
        {
            VisionReader reader(fd);
            const size_t n = data.size() - 31;
            require(reader.read(dst.data() + 1, n, 31) && dst[0] == 0x5a && dst[n + 1] == 0x5a &&
                    std::equal(data.begin() + 31, data.end(), dst.begin() + 1), "unaligned multi-chunk read through EOF");
            require(!reader.read(dst.data(), 128, data.size() - 127), "truncated tensor is rejected");
            require(!reader.read(dst.data(), 10, UINT64_MAX - 5), "offset overflow is rejected");
            require(reader.read(dst.data(), 61, 4095) && std::equal(data.begin() + 4095, data.begin() + 4156, dst.begin()),
                    "an independent span after a short read succeeds");
        }
        require(pread_all(fd, dst.data(), 1, 1) && dst[0] == data[1], "reader leaves the pack open");
        close_fd(fd);
    } else {
        fail = 1;
    }
    remove_file(path);
    return fail;
}

int stage_metadata_cases() {
    int fail = 0;
    auto require = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
        fail += !ok;
    };
    const Pack pack = synth_pack(2);
    // stage with fd = -1 succeeds only if it reads no weight bytes and needs no CUDA device
    ImageEncoder enc;
    std::string err;
    require(enc.stage(pack, -1, /*stream=*/true, err), "metadata-only stage succeeds with no readable fd");
    require(err.empty(), "stage leaves err empty on success");
    require(enc.staged(), "staged after metadata stage");
    require(enc.weights_bytes() == 4016128, "weights_bytes counts aligned globals + 2 layers");
    require(enc.region_bytes() > 0, "region_bytes computes the device carve");
    {
        // Metadata only. Check the device carve at Nano geometry without allocating the weights.
        const Pack full = synth_pack(30, true);
        ImageEncoder image;
        std::string e;
        require(image.stage(full, -1, /*stream=*/true, e), "Nano streaming metadata");
        require(image.region_bytes(plan_image(1280, 720, 1540)) == 556679168, "landscape device bytes");
        require(image.region_bytes(plan_image(1024, 1024, 1540)) == 590692352, "square device bytes");
        require(image.region_bytes(plan_image(512, 512, 1540)) == 392511488, "small device bytes");
        require(image.region_bytes(plan_image(1540, 1540, 1540)) == image.region_bytes() &&
                    image.region_bytes() == 916275200, "largest image keeps the original cap");
        require(!image.region_bytes({0, 55}) && !image.region_bytes({55, 56}), "invalid grid rejected");
    }
    // a 1-layer pack also stages structurally
    {
        Pack one = synth_pack(1);
        ImageEncoder e;
        std::string er;
        require(e.stage(one, -1, /*stream=*/true, er), "one-layer pack stages structurally");
        require(e.staged(), "staged after a one-layer metadata stage");
        require(e.weights_bytes() == 2703360, "weights_bytes of a one-layer pack is globals + one layer");
    }
    // missing tensor, wrong type, wrong byte count each fail naming the tensor
    {
        Pack p = pack;
        p.tensors.erase("v.merger");
        ImageEncoder e;
        std::string er;
        const bool ok = e.stage(p, -1, /*stream=*/true, er);
        require(!ok && !e.staged() && er.find("v.merger") != std::string::npos,
                "missing tensor fails naming v.merger");
    }
    {
        Pack p = pack;
        p.tensors["v.ln_pre"].type = kTypeBF16;
        ImageEncoder e;
        std::string er;
        const bool ok = e.stage(p, -1, /*stream=*/true, er);
        require(!ok && !e.staged() && er.find("v.ln_pre") != std::string::npos,
                "wrong type fails naming v.ln_pre");
    }
    {
        Pack p = pack;
        p.tensors["v.blk.1.ffn_down"].bytes -= 2;
        ImageEncoder e;
        std::string er;
        const bool ok = e.stage(p, -1, /*stream=*/true, er);
        require(!ok && !e.staged() && er.find("v.blk.1.ffn_down") != std::string::npos,
                "wrong byte count fails naming v.blk.1.ffn_down");
    }
    return fail;
}

}  // namespace

int main() {
    // python: ImageEncoder(ImageConfig(14, 1540, spatial_merge_size=2), ...)(ImageChunk(image=PIL synth(w, h)))
    const Want wants[] = {
        {61, 37, 56, 84, 8, 2087.954102, 11963.003900, -1.803921, 1.271495, -1.560959},
        {900, 300, 308, 924, 374, 159636.004689, 762272.083145, -1.793648, 0.111563, -0.686893},
        {2000, 1000, 784, 1540, 1568, 678059.727529, 3233894.769391, -1.776178, 0.143664, 1.164397},
    };
    int fail = 0;
    for (const Want& t : wants) {
        const ImagePlan p = plan_image(t.w, t.h, 1540);
        std::vector<float> img;
        preprocess(synth(t.w, t.h), p, img);
        const int H = p.h(), W = p.w();
        double sum = 0, abs = 0;
        for (float v : img) {
            sum += v;
            abs += std::fabs(v);
        }
        const double s0 = img[0], s1 = img[(size_t) H * W + (size_t) (H / 2) * W + W / 3], s2 = img[(size_t) 3 * H * W - 1];
        const bool ok = H == t.ph && W == t.pw && p.block_rows() == t.tokens && img.size() == (size_t) 3 * H * W &&
                        std::fabs(abs - t.abs) < 1e-4 * t.abs && std::fabs(sum - t.sum) < 1e-4 * t.abs &&
                        std::fabs(s0 - t.s0) < 2e-3 && std::fabs(s1 - t.s1) < 2e-3 && std::fabs(s2 - t.s2) < 2e-3;
        std::printf("%s %dx%d: %dx%d, %d rows, sum %.4f (want %.4f), abs %.4f (want %.4f), samples %.5f %.5f %.5f\n",
                    ok ? "ok" : "FAIL", t.w, t.h, W, H, p.block_rows(), sum, t.sum, abs, t.abs, s0, s1, s2);
        fail += !ok;
    }
    fail += stage_metadata_cases();
    fail += reader_cases();
    return fail ? 1 : 0;
}
