// src/models/mistral5/vision.cpp - Mistral 5 image input: the release's preprocessing (mistral_common's image encoder)
// and the image encoder on the card, its products on cuBLAS (BF16 in, fp32 out), its weights staged in page-locked RAM
// (or, with --vision-stream, streamed a layer at a time from the model file through transient pinned staging).
#include "models/mistral5/vision.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision_reader.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>

namespace basalt::models::mistral5 {

namespace {

constexpr int kTypeF32 = 0, kTypeBF16 = 30;
constexpr int kCell = 28;                 // pixels a merged cell spans (14-pixel patches, 2x2)
constexpr int kQueryBlock = 256;          // the attention's query rows a pass
constexpr uint64_t kCublasWorkspace = 32ull << 20;
// mistral_common's DATASET_MEAN and DATASET_STD
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

// cv2's cubic weights (a = -0.75), in float as cv2 computes them for float pictures
void cubic_weights(float x, float w[4]) {
    const float A = -0.75f;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

struct Taps {
    std::vector<int> at;      // 4 source indices an output index, clamped (cv2's replicated border)
    std::vector<float> w;     // their weights
};

Taps taps(int src, int dst) {
    Taps t;
    t.at.resize((size_t) dst * 4);
    t.w.resize((size_t) dst * 4);
    const double scale = (double) src / (double) dst;
    for (int d = 0; d < dst; ++d) {
        float f = (float) ((d + 0.5) * scale - 0.5);
        const int s = (int) std::floor(f);
        f -= (float) s;
        cubic_weights(f, &t.w[(size_t) d * 4]);
        for (int k = 0; k < 4; ++k) t.at[(size_t) d * 4 + k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return t;
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool blas_ok(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err.assign(what);
    err.append(": cuBLAS status ");
    err.append(std::to_string((int) s));
    return false;
}

}  // namespace

ImagePlan plan_image(int w, int h, int image_size) {
    double fw = w, fh = h;
    const double ratio = std::max(fh / image_size, fw / image_size);
    if (ratio > 1) {   // Python's round: half to even
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    ImagePlan p;
    p.cols = ((int) fw - 1) / kCell + 1;
    p.rows = ((int) fh - 1) / kCell + 1;
    return p;
}

void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar) {
    const int W = p.w(), H = p.h(), sw = src.w, sh = src.h;
    planar.assign((size_t) 3 * W * H, 0.f);
    std::vector<float> rows((size_t) sh * W * 3);   // the picture resized across, every source row
    if (W == sw && H == sh) {   // cv2 copies a picture already at its size
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float) src.rgb[i];
    } else {
        const Taps tx = taps(sw, W);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t b = (size_t) x * 4;
                    float v = 0.f;
                    for (int k = 0; k < 4; ++k) v += (float) src.rgb[((size_t) y * sw + tx.at[b + k]) * 3 + c] * tx.w[b + k];
                    rows[((size_t) y * W + x) * 3 + c] = v;
                }
    }
    const Taps ty = taps(sh, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = 0.f;
                if (H == sh && W == sw) {
                    v = rows[((size_t) y * W + x) * 3 + c];
                } else {   // cv2 resizes both ways once either side changes
                    const size_t b = (size_t) y * 4;
                    for (int k = 0; k < 4; ++k) v += rows[((size_t) ty.at[b + k] * W + x) * 3 + c] * ty.w[b + k];
                }
                float n = v / 255.f;
                n -= kMean[c];
                n /= kStd[c];
                planar[((size_t) c * H + y) * W + x] = n;
            }
}

// ---- the encoder

struct LayerSlices {
    uint64_t qkv = 0, out = 0, gate_up = 0, down = 0, attn_norm = 0, ffn_norm = 0, bytes = 0;
};

struct ImageEncoder::Impl {
    int W = 0, F = 0, heads = 0, hd = 0, patch = 0, image = 0, layers = 0, E = 0;
    float theta = 1e4f, eps = 1e-5f, text_eps = 1e-5f;
    LayerSlices ls;
    // the global tensors' offsets in `globals`
    uint64_t g_patch = 0, g_ln_pre = 0, g_pre_proj = 0, g_merger = 0, g_ad_in = 0, g_ad_out = 0, g_bytes = 0;
    struct Span {
        uint64_t offset, bytes, dst;
    };
    // Group 0 holds the globals. Each other group describes one layer in upload order.
    std::vector<std::vector<Span>> groups;
    int fd = -1;   // borrowed for the lifetime of the model
    uint64_t weight_bytes = 0;
    uint8_t* host = nullptr;   // null when reading layers on demand

    bool load(int group, uint8_t* dst, VisionReader* reader, std::string& err) const {
        for (const Span& sp : groups[group]) {
            if (!(reader ? reader->read(dst + sp.dst, sp.bytes, sp.offset)
                         : platform::pread_all(fd, dst + sp.dst, sp.bytes, sp.offset))) {
                err = group ? "reading image encoder layer " + std::to_string(group - 1) + " failed"
                            : "reading the image encoder globals failed";
                return false;
            }
        }
        if (group == 0) {   // widen the patch embedding to FP32 in place, from the end
            const uint16_t* src = (const uint16_t*) (dst + g_patch);
            for (uint64_t i = groups[0].front().bytes / 2; i-- > 0;) {
                const uint32_t u = (uint32_t) src[i] << 16;
                std::memcpy(dst + g_patch + i * 4, &u, 4);
            }
        }
        return true;
    }

    ~Impl() {
        if (host) cudaFreeHost(host);
    }
    int max_patches() const {
        const int side = (image - 1) / kCell + 1;
        return side * side * 4;
    }
    // the work buffers of n patches, carved in order
    struct Region {
        float* x;
        uint16_t *h, *q, *k, *v;
        uint8_t* big;
        uint64_t big_bytes;
        uint8_t* globals;
        uint8_t* layer[2];
        void* ws;
        uint64_t bytes;
    };
    Region carve(uint8_t* base, int n, int resident = 0, bool one_slot = false) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = base ? base + o : nullptr;
            o += align(b);
            return p;
        };
        // Only the residual survives from one layer to the next. Attention and
        // feed-forward scratch stay sized to the largest single picture.
        r.x = (float*) take((uint64_t) std::max(resident, n) * W * 4);
        r.h = (uint16_t*) take((uint64_t) n * W * 2);
        r.q = (uint16_t*) take((uint64_t) n * W * 2);
        r.k = (uint16_t*) take((uint64_t) n * W * 2);
        r.v = (uint16_t*) take((uint64_t) n * W * 2);
        r.big_bytes = std::max<uint64_t>((uint64_t) n * 3 * W * 4, (uint64_t) heads * std::min(n, kQueryBlock) * n * 6);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * 3 * patch * patch * 4 * 2);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * (E + 1024) * 4);
        r.big = take(r.big_bytes);
        r.globals = take(g_bytes);
        r.layer[0] = take(ls.bytes);
        r.layer[1] = one_slot ? r.layer[0] : take(ls.bytes);
        r.ws = take(kCublasWorkspace);
        r.bytes = o;
        return r;
    }
};

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->weight_bytes : 0; }

uint64_t ImageEncoder::region_bytes() const { return impl_ ? impl_->carve(nullptr, impl_->max_patches()).bytes : 0; }

bool ImageEncoder::stage(const Pack& pack, int fd, bool stream, std::string& err) {
    const Geometry& g = pack.geo;
    auto m = std::make_unique<Impl>();
    if (g.v_heads < 1 || g.v_layers < 1 || (size_t) g.v_layers > pack.tensors.size()) {
        err = "invalid image encoder layer or head count";
        return false;
    }
    m->W = g.v_width;
    m->F = g.v_ff;
    m->heads = g.v_heads;
    m->hd = g.v_width / g.v_heads;
    m->patch = g.v_patch;
    m->image = g.v_image;
    m->layers = g.v_layers;
    m->E = g.n_embd;
    m->theta = g.v_theta;
    m->text_eps = g.rms_eps;
    if (m->patch * g.v_merge != kCell || m->hd % 4) {
        err = "an image encoder of another patch or head size";
        return false;
    }
    const int W = m->W, F = m->F, E = m->E, pp = 3 * m->patch * m->patch;
    struct Want {
        std::string name;
        int type;
        uint64_t bytes;
        uint64_t* at;
    };
    std::vector<Want> globals = {
        {"v.patch_embd", kTypeBF16, (uint64_t) W * pp * 2, &m->g_patch},
        {"v.ln_pre", kTypeF32, (uint64_t) W * 4, &m->g_ln_pre},
        {"v.pre_proj_norm", kTypeF32, (uint64_t) W * 4, &m->g_pre_proj},
        {"v.merger", kTypeBF16, (uint64_t) W * W * 4 * 2, &m->g_merger},
        {"v.adapter_in", kTypeBF16, (uint64_t) E * W * 2, &m->g_ad_in},
        {"v.adapter_out", kTypeBF16, (uint64_t) E * E * 2, &m->g_ad_out},
    };
    // the patch embedding widened to fp32 (the pixels stay fp32), the rest as stored
    uint64_t o = 0;
    for (Want& w : globals) {
        *w.at = o;
        o += align(w.name == "v.patch_embd" ? w.bytes * 2 : w.bytes);
    }
    m->g_bytes = o;
    LayerSlices& ls = m->ls;
    o = 0;
    auto slice = [&](uint64_t b) {
        const uint64_t at = o;
        o += align(b);
        return at;
    };
    ls.qkv = slice((uint64_t) 3 * W * W * 2);
    ls.out = slice((uint64_t) W * W * 2);
    ls.gate_up = slice((uint64_t) 2 * F * W * 2);
    ls.down = slice((uint64_t) W * F * 2);
    ls.attn_norm = slice((uint64_t) W * 4);
    ls.ffn_norm = slice((uint64_t) W * 4);
    ls.bytes = o;
    m->weight_bytes = m->g_bytes + (uint64_t) m->layers * ls.bytes;
    m->fd = fd;
    // Validate the complete layout before allocating or reading the weights.
    m->groups.resize(1 + (size_t) m->layers);
    const auto* section = pack.file.find("gguf");
    int group = 0;
    auto want = [&](const std::string& name, int type, uint64_t bytes, uint64_t dst) {
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != bytes) {
            err = name + ": missing or not of the encoder's shape";
            return false;
        }
        if (section && (t->offset < section->offset || bytes > section->bytes ||
                        t->offset - section->offset > section->bytes - bytes)) {
            err = name + ": outside the encoder's section";
            return false;
        }
        m->groups[group].push_back({t->offset, bytes, dst});
        return true;
    };
    for (const Want& w : globals)
        if (!want(w.name, w.type, w.bytes, *w.at)) return false;
    for (int l = 0; l < m->layers; ++l) {
        group = l + 1;
        const std::string b = "v.blk." + std::to_string(l) + ".";
        if (!want(b + "attn_qkv", kTypeBF16, (uint64_t) 3 * W * W * 2, ls.qkv) ||
            !want(b + "attn_out", kTypeBF16, (uint64_t) W * W * 2, ls.out) ||
            !want(b + "ffn_gate_up", kTypeBF16, (uint64_t) 2 * F * W * 2, ls.gate_up) ||
            !want(b + "ffn_down", kTypeBF16, (uint64_t) W * F * 2, ls.down) ||
            !want(b + "attn_norm", kTypeF32, (uint64_t) W * 4, ls.attn_norm) ||
            !want(b + "ffn_norm", kTypeF32, (uint64_t) W * 4, ls.ffn_norm))
            return false;
    }
    if (!stream) {
        if (!cuda_ok(cudaHostAlloc((void**) &m->host, m->weight_bytes, cudaHostAllocPortable), "pinning the encoder's weights", err))
            return false;
        if (!m->load(0, m->host, nullptr, err)) return false;
        for (int l = 0; l < m->layers; ++l)
            if (!m->load(l + 1, m->host + m->g_bytes + (uint64_t) l * ls.bytes, nullptr, err)) return false;
    }
    impl_ = std::move(m);
    return true;
}

struct ImageEncoder::Picture {
    ImagePlan plan;
    const std::vector<float>* planar = nullptr;
    std::vector<float>* out = nullptr;
    int offset = 0;
    int chunk = 0;
    int patches() const { return plan.cols * plan.rows * 4; }
};

bool ImageEncoder::encode_images(model::ImageJob* jobs, int count, const float* brk, const float* end, std::string& err) {
    if (!impl_ || !jobs || count < 1 || count > kMaxGroup || !brk || !end) {
        err = "invalid image group";
        return false;
    }
    const int E = impl_->E;
    // Standalone or ordered groups. Never enlarge the tier reservation. No
    // encoded data or encoder weights are retained here between commands.
    std::vector<float> planar[kMaxGroup], cells[kMaxGroup];
    Picture pics[kMaxGroup];
    int first = 0, pending = 0, largest = 0, total = 0;
    const auto flush = [&]() {
        if (!pending) return true;
        if (!run_group(pics, pending, err)) return false;
        for (int j = 0; j < pending; ++j) {
            auto& job = jobs[first + j];
            const ImagePlan p = pics[j].plan;
            job.n_rows = p.block_rows();
            job.grid = {};
            job.rows.resize((size_t) job.n_rows * E);
            float* o = job.rows.data();
            for (int y = 0; y < p.rows; ++y) {
                std::memcpy(o, cells[j].data() + (size_t) y * p.cols * E, (size_t) p.cols * E * 4);
                o += (size_t) p.cols * E;
                std::memcpy(o, y + 1 == p.rows ? end : brk, (size_t) E * 4);
                o += E;
            }
        }
        first += pending;
        pending = largest = total = 0;
        return true;
    };
    for (int i = 0; i < count; ++i) {
        auto& job = jobs[i];
        if (!job.data || !job.bytes) {
            err = "an empty picture";
            return false;
        }
        vision::Image img;
        std::vector<uint8_t> alpha;
        if (!vision::decode_image(job.data, job.bytes, img, err, vision::kMaxImagePixels, &alpha)) return false;
        if (!alpha.empty()) {   // a transparent picture over white, as PIL's paste with its alpha as the mask
            for (size_t i = 0; i < alpha.size(); ++i)
                for (int c = 0; c < 3; ++c) {
                    const int a = alpha[i], s = img.rgb[i * 3 + c];
                    const int t = 255 * (255 - a) + s * a + 128;
                    img.rgb[i * 3 + c] = (uint8_t) (((t >> 8) + t) >> 8);
                }
        }
        const ImagePlan p = plan_image(img.w, img.h, impl_->image);
        const int n = p.cols * p.rows * 4;
        if (pending && (total + n > 2 * impl_->max_patches() ||
                        impl_->carve(nullptr, std::max(largest, n), total + n, !impl_->host).bytes > region_bytes())) {
            if (!flush()) return false;
        }
        preprocess(img, p, planar[pending]);
        pics[pending] = {p, &planar[pending], &cells[pending]};
        ++pending;
        total += n;
        largest = std::max(largest, n);
    }
    return flush();
}

bool ImageEncoder::run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& out, std::string& err) {
    Picture single{p, &planar, &out};
    return run_group(&single, 1, err);
}

bool ImageEncoder::run_group(Picture* pics, int count, std::string& err) {
    if (!impl_ || count < 1 || count > kMaxGroup) {
        err = "no image encoder or invalid picture count";
        return false;
    }
    const Impl& m = *impl_;
    const int W = m.W, F = m.F, E = m.E, H = m.heads, hd = m.hd;
    const int pp = 3 * m.patch * m.patch;
    int largest = 0, total = 0;
    for (int i = 0; i < count; ++i) {
        auto& pic = pics[i];
        const auto& p = pic.plan;
        if (p.cols < 1 || p.rows < 1 || (int64_t) p.cols * p.rows > m.max_patches() / 4 ||
            pic.planar->size() != (size_t) 3 * p.w() * p.h()) {
            err = "a picture outside the encoder's plan";
            return false;
        }
        const int n = pic.patches();
        largest = std::max(largest, n);
        pic.offset = total;
        total += n;
        // Reproduce the exact GEMM shapes selected on a standalone encode.
        const uint64_t bytes = m.carve(nullptr, n).big_bytes;
        pic.chunk = (int) std::max<uint64_t>(1, std::min<uint64_t>(n, bytes / ((uint64_t) F * 10)));
    }
    // A streamed group can trade its second device weight slot for residual
    // rows. Queue uploads in compute order in that case. Host slots still
    // alternate, so reading the next layer overlaps the current layer.
    const bool one_slot = !m.host && count > 1 && m.carve(nullptr, largest, total).bytes > region_bytes();
    Impl::Region r = m.carve(nullptr, largest, total, one_slot);
    if (r.bytes > region_bytes()) {
        err = "picture group exceeds the encoder workspace";
        return false;
    }
    uint8_t* base = nullptr;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {};
    cublasHandle_t blas = nullptr;
    const uint64_t stage_bytes = std::max(m.g_bytes, m.ls.bytes);
    uint8_t* hstage = nullptr;
    std::unique_ptr<uint8_t[]> pageable;
    if (!m.host) {
        const auto status = cudaHostAlloc((void**) &hstage, 2 * stage_bytes, cudaHostAllocDefault);
        if (status == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            pageable.reset(new (std::nothrow) uint8_t[2 * stage_bytes]);
            if (!pageable) { err = "no memory for image staging"; return false; }
            hstage = pageable.get();
        } else if (!cuda_ok(status, "pinning the encoder's staging", err)) return false;
    }
    bool ok = cuda_ok(cudaMalloc((void**) &base, r.bytes), "the encoder's buffers", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = cuda_ok(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event", err) &&
             cuda_ok(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "event", err);
    ok = ok && blas_ok(cublasCreate(&blas), "cublasCreate", err);
    if (ok) {
        r = m.carve(base, largest, total, one_slot);
        ok = blas_ok(cublasSetStream(blas, s), "encoder stream", err) &&
             blas_ok(cublasSetWorkspace(blas, r.ws, kCublasWorkspace), "encoder workspace", err) &&
             blas_ok(cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH), "encoder math mode", err);
    }
    const float one = 1.f, zero = 0.f;
    // Y[rows][out] (+)= X[rows][in] . Wt[out][in]^T; X, Wt of type `in_t`, Y of type `out_t`
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows_, int in, int outn, cudaDataType in_t,
                      cudaDataType out_t, bool accumulate) {
        return ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows_, in, &one, Wt, in_t, in, X, in_t, in,
                                               accumulate ? &one : &zero, Y, out_t, outn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                  "an encoder product", err);
    };
    try {
        std::unique_ptr<VisionReader> reader;
        if (ok && hstage) {
            reader = std::make_unique<VisionReader>(m.fd);
            ok = m.load(0, hstage, reader.get(), err);
        }
        auto fetch = [&](int l) {
            const int b = l & 1;
            uint8_t* src = nullptr;
            if (hstage) {
                // The host slot is reusable after its copy, even while the GPU computes on that layer.
                if (l >= 2 && !cuda_ok(cudaEventSynchronize(ready[b]), "waiting for the upload", err)) return false;
                src = hstage + b * stage_bytes;
                if (!m.load(1 + l, src, reader.get(), err)) return false;
            } else {
                src = m.host + m.g_bytes + (uint64_t) l * m.ls.bytes;
            }
            // The device slot is reusable only after computation on the previous occupant has finished.
            const cudaStream_t upload = one_slot ? s : cs;
            return (one_slot || l < 2 || cuda_ok(cudaStreamWaitEvent(cs, freed[b], 0), "waiting for a layer slot", err)) &&
                   cuda_ok(cudaMemcpyAsync(r.layer[b], src, m.ls.bytes, cudaMemcpyHostToDevice, upload), "uploading a layer", err) &&
                   cuda_ok(cudaEventRecord(ready[b], upload), "recording a layer upload", err);
        };
        if (ok) {
            ok = cuda_ok(cudaMemcpyAsync(r.globals, hstage ? hstage : m.host, m.g_bytes, cudaMemcpyHostToDevice, s),
                         "the encoder's weights", err);
            if (ok && hstage) ok = cuda_ok(cudaStreamSynchronize(s), "uploading the encoder globals", err);
            if (ok && !hstage) ok = fetch(0) && (m.layers < 2 || fetch(1));
            for (int i = 0; ok && i < count; ++i) {
                const auto& pic = pics[i];
                const auto& planar = *pic.planar;
                const int gx = 2 * pic.plan.cols, gy = 2 * pic.plan.rows, n = pic.patches();
                float* state = r.x + (size_t) pic.offset * W;
                // the patches: planar in the big buffer's second half, its rows in the first
                float* rowsf = (float*) r.big;
                float* pl = rowsf + (size_t) n * pp;
                ok = ok && cuda_ok(cudaMemcpyAsync(pl, planar.data(), planar.size() * 4, cudaMemcpyHostToDevice, s), "the picture", err);
                if (ok) v_patches(pl, gx, gy, m.patch, rowsf, s);
                ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, W, n, pp, &one, r.globals + m.g_patch, CUDA_R_32F, pp,
                                                rowsf, CUDA_R_32F, pp, &zero, pl, CUDA_R_32F, W, CUBLAS_COMPUTE_32F,
                                                CUBLAS_GEMM_DEFAULT),
                                   "the patch embedding", err);
                if (ok) kernels::rms_norm_rows(pl, (const float*) (r.globals + m.g_ln_pre), state, n, W, m.eps, s);
            }
        }
        if (ok && hstage) ok = fetch(0);
        for (int l = 0; ok && l < m.layers; ++l) {
            const int b = l & 1;
            if (!one_slot) ok = cuda_ok(cudaStreamWaitEvent(s, ready[b], 0), "waiting for a layer", err);
            if (!ok) break;
            const uint8_t* L = r.layer[b];
            const uint16_t* qkv_w = (const uint16_t*) (L + m.ls.qkv);
            // Reuse this immutable layer until every picture has consumed it.
            // Positions and attention always start over at each image boundary.
            for (int i = 0; ok && i < count; ++i) {
                const auto& pic = pics[i];
                const int gx = 2 * pic.plan.cols, n = pic.patches();
                float* state = r.x + (size_t) pic.offset * W;
                float* qkv = (float*) r.big;
                v_rms_bf16(state, (const float*) (L + m.ls.attn_norm), n, W, m.eps, r.h, s);
                if (!linear(r.h, qkv_w, qkv, n, W, 3 * W, CUDA_R_16BF, CUDA_R_32F, false)) break;
                v_qkv_rope(qkv, n, gx, H, hd, m.theta, r.q, r.k, r.v, s);
                // attention a block of queries at a time: scores [H][qb][n] fp32, then probabilities BF16 after them
                for (int q0 = 0; ok && q0 < n; q0 += kQueryBlock) {
                    const int qb = std::min(kQueryBlock, n - q0);
                    float* sc = (float*) r.big;
                    uint16_t* pr = (uint16_t*) (r.big + (uint64_t) H * qb * n * 4);
                    const float scale = 1.f / std::sqrt((float) hd);
                    ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qb, hd, &scale, r.k, CUDA_R_16BF, W,
                                                            hd, r.q + (size_t) q0 * W, CUDA_R_16BF, W, hd, &zero, sc, CUDA_R_32F, n,
                                                            (long long) qb * n, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                 "the encoder's scores", err);
                    if (!ok) break;
                    v_softmax_bf16(sc, (int64_t) H * qb, n, pr, s);
                    ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qb, n, &one, r.v, CUDA_R_16BF, W, hd,
                                                            pr, CUDA_R_16BF, n, (long long) qb * n, &zero, r.h + (size_t) q0 * W,
                                                            CUDA_R_16BF, W, hd, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                 "the encoder's attention", err);
                }
                if (!linear(r.h, L + m.ls.out, state, n, W, W, CUDA_R_16BF, CUDA_R_32F, true)) break;
                v_rms_bf16(state, (const float*) (L + m.ls.ffn_norm), n, W, m.eps, r.h, s);
                // the MLP a chunk of rows at a time: gate|up fp32, then the gated product BF16 after it
                const int chunk = pic.chunk;
                for (int r0 = 0; ok && r0 < n; r0 += chunk) {
                    const int rc = std::min(chunk, n - r0);
                    float* gu = (float*) r.big;
                    uint16_t* act = (uint16_t*) (r.big + (uint64_t) rc * 2 * F * 4);
                    if (!linear(r.h + (size_t) r0 * W, L + m.ls.gate_up, gu, rc, W, 2 * F, CUDA_R_16BF, CUDA_R_32F, false)) break;
                    v_swiglu(gu, rc, F, act, s);
                    if (!linear(act, L + m.ls.down, state + (size_t) r0 * W, rc, F, W, CUDA_R_16BF, CUDA_R_32F, true)) break;
                }
            }
            if (!one_slot) ok = ok && cuda_ok(cudaEventRecord(freed[b], s), "releasing a layer slot", err);
            if (hstage) {
                // Read the next layer while the current one runs.
                if (ok && l + 1 < m.layers) ok = fetch(l + 1);
            } else if (ok && l + 2 < m.layers) ok = fetch(l + 2);
        }
        for (int i = 0; ok && i < count; ++i) {
            const auto& pic = pics[i];
            auto& out = *pic.out;
            const int gx = 2 * pic.plan.cols, gy = 2 * pic.plan.rows, n = pic.patches(), nm = n / 4;
            const float* state = r.x + (size_t) pic.offset * W;
            // the 2x2 merge, then the adapter: gelu(x . in^T) . out^T
            v_rms_bf16(state, (const float*) (r.globals + m.g_pre_proj), n, W, m.text_eps, r.h, s);
            v_unfold2(r.h, gx, gy, W, r.q, s);
            linear(r.q, r.globals + m.g_merger, r.k, nm, 4 * W, W, CUDA_R_16BF, CUDA_R_16BF, false);
            float* a = (float*) r.big;
            linear(r.k, r.globals + m.g_ad_in, a, nm, W, E, CUDA_R_16BF, CUDA_R_32F, false);
            if (ok) v_gelu_bf16(a, (int64_t) nm * E, r.v, s);
            float* y = a + (size_t) nm * E;
            linear(r.v, r.globals + m.g_ad_out, y, nm, E, E, CUDA_R_16BF, CUDA_R_32F, false);
            out.resize((size_t) nm * E);
            ok = ok && cuda_ok(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (s) cudaStreamSynchronize(s);
    if (cs) cudaStreamSynchronize(cs);
    if (blas) cublasDestroy(blas);
    for (int i = 0; i < 2; ++i) {
        if (ready[i]) cudaEventDestroy(ready[i]);
        if (freed[i]) cudaEventDestroy(freed[i]);
    }
    if (s) cudaStreamDestroy(s);
    if (cs) cudaStreamDestroy(cs);
    if (base) cudaFree(base);
    if (hstage && !pageable) cudaFreeHost(hstage);
    return ok;
}

}  // namespace basalt::models::mistral5
