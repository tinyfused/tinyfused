// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Core Runtime Implementation (C++17)
// Shared by all 12 Bare-CUDA engines:
//   parakeet, kokoro, cohere2, piper, whisper, moonshine,
//   sam, birefnet, florence2, vit, chronos2, text_enc.
#include "tf_cuda_core.h"

#include <cuda_fp16.h>
#include <nvrtc.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pwd.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <system_error>
#include <thread>

namespace tfcuda {

namespace {

static std::atomic<int> g_autotune_override{-1}; // -1 = use env or the engine's default, 0 = off, 1 = on

static std::string cu_err_str(CUresult r) {
    const char* name = nullptr;
    const char* desc = nullptr;
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &desc);
    return std::string(name ? name : "CUDA_DRV_ERR") + ": " + (desc ? desc : "unknown");
}

static std::string cublas_err_str(cublasStatus_t s) {
    return "cublasStatus_t(" + std::to_string(static_cast<int>(s)) + ")";
}

static bool file_exists(const std::string& p) {
    struct stat st {};
    return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool dir_exists(const std::string& p) {
    struct stat st {};
    return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static void mkdir_p(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) {
            mkdir(cur.c_str(), 0700);
        }
    }
    if (!cur.empty()) mkdir(cur.c_str(), 0700);
}

static std::string home_dir() {
    if (const char* h = std::getenv("HOME"); h && h[0] == '/') return h;
    if (const struct passwd* pw = getpwuid(getuid()); pw && pw->pw_dir && pw->pw_dir[0] == '/') return pw->pw_dir;
    return "";
}

// $TF_CUDA_CACHE_DIR, else Python's default_cache_dir("cuda_cache") rule, which also holds for libraries
// loaded with a bare ctypes.CDLL: $TINYFUSED_CACHE_DIR/cuda_cache, else ($XDG_CACHE_HOME or ~/.cache)
// /tinyfused/tfw/cuda_cache. "" (no home) disables the disk caches: no shared world-writable /tmp fallback.
static std::string kernel_cache_dir() {
    if (const char* own = std::getenv("TF_CUDA_CACHE_DIR")) return own;
    if (const char* base = std::getenv("TINYFUSED_CACHE_DIR"); base && base[0]) {
        std::string dir = base;
        if (dir[0] == '~') dir = home_dir() + dir.substr(1);
        return dir + "/cuda_cache";
    }
    std::string root;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] == '/') {
        root = xdg;
    } else {
        const std::string home = home_dir();
        if (home.empty()) return "";
        root = home + "/.cache";
    }
    return root + "/tinyfused/tfw/cuda_cache";
}

// Unique per process *and* per call temp suffix: concurrent writers (threads or processes)
// never share a temp file, and the final rename() is atomic.
static std::string unique_tmp_suffix() {
    static std::atomic<uint64_t> counter{0};
    return ".tmp." + std::to_string((int)::getpid()) + "." + std::to_string(counter.fetch_add(1));
}

static std::string parent_dir(const std::string& p) {
    auto pos = p.find_last_of('/');
    return (pos == std::string::npos) ? "" : p.substr(0, pos);
}

static void add_unique_dir(std::vector<std::string>& dirs, const std::string& d) {
    if (d.empty() || !dir_exists(d)) return;
    if (std::find(dirs.begin(), dirs.end(), d) == dirs.end()) {
        dirs.push_back(d);
    }
}

static std::string self_lib_dir() {
    Dl_info dli {};
    if (dladdr(reinterpret_cast<const void*>(&tf_cuda_core_device_name), &dli) && dli.dli_fname) {
        char real_buf[4096];
        const char* resolved = realpath(dli.dli_fname, real_buf);
        std::string p(resolved ? resolved : dli.dli_fname);
        return parent_dir(p);
    }
    return "";
}

static void discover_include_dirs(std::vector<std::string>& out) {
    // 1. Optional env overrides (colon-separated)
    for (const char* ev : {"TF_CUDA_INCLUDE_PATHS", "TF_CUDA_INCLUDE_DIRS", "TF_CUDA_INCLUDE_DIR"}) {
        if (const char* env = std::getenv(ev)) {
            std::stringstream ss(env);
            std::string item;
            while (std::getline(ss, item, ':')) {
                add_unique_dir(out, item);
            }
        }
    }
    // 2. Shader directories near this shared library (installed wheel _shaders/ or repo native/tf_cuda_core/)
    std::string lib_dir = self_lib_dir();
    if (!lib_dir.empty()) {
        std::string pkg_dir = parent_dir(lib_dir);
        add_unique_dir(out, pkg_dir + "/_shaders");
        add_unique_dir(out, lib_dir + "/shaders");
        // Walk up to find repo native/tf_cuda_core
        std::string cur = lib_dir;
        for (int depth = 0; depth < 6 && !cur.empty(); ++depth) {
            add_unique_dir(out, cur + "/native/tf_cuda_core");
            add_unique_dir(out, cur + "/tf_cuda_core");
            cur = parent_dir(cur);
        }
    }
    if (const char* env_sdir = std::getenv("TF_CUDA_SHADER_DIR")) {
        add_unique_dir(out, env_sdir);
    }
    // 3. Auto-discover from loaded libnvrtc.so location (pip/venv nvidia/* layout)
    Dl_info dli {};
    if (dladdr(reinterpret_cast<const void*>(&nvrtcCompileProgram), &dli) && dli.dli_fname) {
        std::string lib_path(dli.dli_fname);
        std::string ldir = parent_dir(lib_path);   // .../nvidia/cuda_nvrtc/lib
        std::string pdir = parent_dir(ldir);       // .../nvidia/cuda_nvrtc
        std::string nv_root = parent_dir(pdir);    // .../nvidia
        add_unique_dir(out, pdir + "/include");
        add_unique_dir(out, pdir + "/include/cccl");
        add_unique_dir(out, nv_root + "/cuda_runtime/include");
        add_unique_dir(out, nv_root + "/cuda_nvcc/include");
        add_unique_dir(out, nv_root + "/cublas/include");
        add_unique_dir(out, nv_root + "/cuda_cccl/include");
        add_unique_dir(out, nv_root + "/cu13/include/cccl");
    }
    // 4. Standard system fallbacks
    add_unique_dir(out, "/usr/local/cuda/include");
    add_unique_dir(out, "/usr/local/cuda/include/cccl");
    add_unique_dir(out, "/usr/include");
}

// TF_CUDA_AUTOTUNE decides for every engine. Without it the engine's own default counts, which is off: a timing
// decides between algorithms that round differently, so with the tuner on two processes can return different last bits.
static bool autotune_setting(bool engine_default) {
    int ov = g_autotune_override.load();
    if (ov >= 0) return ov != 0;
    if (const char* env = std::getenv("TF_CUDA_AUTOTUNE"); env && *env) {
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0;
    }
    return engine_default;
}

static bool env_autotune_verbose() {
    const char* env = std::getenv("TF_CUDA_AUTOTUNE_VERBOSE");
    return env && env[0] && std::strcmp(env, "0") != 0;
}

// =========================================================================
// Minimal Standards-Compliant Recursive-Descent JSON Parser
// =========================================================================
class JsonParserImpl {
    const char* s_;
    size_t pos_ = 0;
    size_t len_ = 0;

    void skip_ws() {
        while (pos_ < len_ && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= len_ || s_[pos_] != '"') { err = "Expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < len_) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= len_) { err = "Unterminated escape"; return false; }
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > len_) { err = "Bad \\u escape"; return false; }
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= (unsigned)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= (unsigned)(h - 'A' + 10);
                        }
                        if (code < 0x80) {
                            out.push_back((char)code);
                        } else if (code < 0x800) {
                            out.push_back((char)(0xC0u | (code >> 6)));
                            out.push_back((char)(0x80u | (code & 0x3Fu)));
                        } else {
                            out.push_back((char)(0xE0u | (code >> 12)));
                            out.push_back((char)(0x80u | ((code >> 6) & 0x3Fu)));
                            out.push_back((char)(0x80u | (code & 0x3Fu)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "Unterminated JSON string";
        return false;
    }

    bool parse_value(JsonVal& out, std::string& err) {
        skip_ws();
        if (pos_ >= len_) { err = "Unexpected EOF in JSON"; return false; }
        char c = s_[pos_];
        if (c == '"') {
            out.type = JsonVal::J_STR;
            return parse_string(out.sval, err);
        }
        if (c == '{') {
            out.type = JsonVal::J_OBJ;
            ++pos_;
            skip_ws();
            if (pos_ < len_ && s_[pos_] == '}') { ++pos_; return true; }
            while (pos_ < len_) {
                skip_ws();
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (pos_ >= len_ || s_[pos_] != ':') { err = "Expected ':' in JSON object"; return false; }
                ++pos_;
                auto v = std::make_shared<JsonVal>();
                if (!parse_value(*v, err)) return false;
                out.oval.emplace(std::move(k), std::move(v));
                skip_ws();
                if (pos_ < len_ && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < len_ && s_[pos_] == '}') { ++pos_; return true; }
                err = "Expected ',' or '}' in JSON object";
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonVal::J_ARR;
            ++pos_;
            skip_ws();
            if (pos_ < len_ && s_[pos_] == ']') { ++pos_; return true; }
            while (pos_ < len_) {
                JsonVal v;
                if (!parse_value(v, err)) return false;
                out.aval.push_back(std::move(v));
                skip_ws();
                if (pos_ < len_ && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < len_ && s_[pos_] == ']') { ++pos_; return true; }
                err = "Expected ',' or ']' in JSON array";
                return false;
            }
            return false;
        }
        if (c == 't' && pos_ + 4 <= len_ && std::memcmp(s_ + pos_, "true", 4) == 0) {
            out.type = JsonVal::J_BOOL; out.bval = true; pos_ += 4; return true;
        }
        if (c == 'f' && pos_ + 5 <= len_ && std::memcmp(s_ + pos_, "false", 5) == 0) {
            out.type = JsonVal::J_BOOL; out.bval = false; pos_ += 5; return true;
        }
        if (c == 'n' && pos_ + 4 <= len_ && std::memcmp(s_ + pos_, "null", 4) == 0) {
            out.type = JsonVal::J_NULL; pos_ += 4; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = pos_;
            bool neg = (s_[pos_] == '-');
            bool flt = false;
            if (neg) ++pos_;
            while (pos_ < len_ && std::isdigit((unsigned char)s_[pos_])) ++pos_;
            if (pos_ < len_ && s_[pos_] == '.') {
                flt = true; ++pos_;
                while (pos_ < len_ && std::isdigit((unsigned char)s_[pos_])) ++pos_;
            }
            if (pos_ < len_ && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
                flt = true; ++pos_;
                if (pos_ < len_ && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
                while (pos_ < len_ && std::isdigit((unsigned char)s_[pos_])) ++pos_;
            }
            std::string num_s(s_ + start, pos_ - start);
            out.type = JsonVal::J_NUM;
            out.dval = std::strtod(num_s.c_str(), nullptr);
            if (flt) {
                out.is_int = false;
                out.is_int_literal = false;
                out.has_i64 = false;
                out.has_u64 = false;
                if (std::isfinite(out.dval) &&
                    out.dval >= -9223372036854775808.0 &&
                    out.dval < 9223372036854775808.0) {
                    out.ival = (int64_t)out.dval;
                } else {
                    out.ival = 0;
                }
                if (!neg && std::isfinite(out.dval) &&
                    out.dval >= 0.0 && out.dval < 18446744073709551616.0) {
                    out.uval = (uint64_t)out.dval;
                } else {
                    out.uval = 0;
                }
            } else {
                out.is_int_literal = true;
                errno = 0;
                long long iv = std::strtoll(num_s.c_str(), nullptr, 10);
                out.has_i64 = (errno != ERANGE);
                out.is_int = out.has_i64;
                out.ival = out.has_i64 ? (int64_t)iv : 0;
                if (neg) {
                    out.has_u64 = false;
                    out.uval = 0;
                } else {
                    errno = 0;
                    unsigned long long uv = std::strtoull(num_s.c_str(), nullptr, 10);
                    out.has_u64 = (errno != ERANGE);
                    out.uval = out.has_u64 ? (uint64_t)uv : 0;
                }
            }
            return true;
        }
        err = std::string("Unexpected JSON char: ") + c;
        return false;
    }

public:
    static bool run(const std::string& text, JsonVal& out, std::string& err) {
        JsonParserImpl p;
        p.s_ = text.data();
        p.len_ = text.size();
        p.pos_ = 0;
        return p.parse_value(out, err);
    }
};

// =========================================================================
// Persistent cuBLASLt Disk Cache (~/.cache/tinyfused/tfw/cuda_cache/cublaslt_smXX.bin)
// Binary format:
//   struct Header { char magic[4] = "TFCL"; uint32_t ver = 1; uint32_t sm_arch; uint32_t count; uint64_t lt_ver; };
//   struct Record { uint64_t h1; uint64_t h2; cublasLtMatmulAlgo_t algo; float best_ms; float h0_ms; };
// =========================================================================
struct DiskCacheHeader {
    char magic[4];
    uint32_t ver;
    uint32_t sm_arch;
    uint32_t count;
    uint64_t lt_ver;
};

struct DiskCacheRecord {
    uint64_t h1;
    uint64_t h2;
    cublasLtMatmulAlgo_t algo;
    float best_ms;
    float h0_ms;
};

static std::string disk_algo_cache_path(const Context& ctx) {
    return ctx.cache_dir + "/cublaslt_sm" + std::to_string(ctx.sm_arch) + ".bin";
}

static DiskAlgoKey make_disk_algo_key(const Context& ctx, const GemmKey& k) {
    uint64_t data[20];
    data[0]  = (uint64_t)ctx.sm_arch;
    data[1]  = (uint64_t)ctx.cublaslt_version;
    data[2]  = (uint64_t)k.M;
    data[3]  = (uint64_t)k.N;
    data[4]  = (uint64_t)k.K;
    data[5]  = (uint64_t)k.lda;
    data[6]  = (uint64_t)k.ldb;
    data[7]  = (uint64_t)k.ldc;
    data[8]  = (uint64_t)((k.trans_a << 1) | k.trans_b);
    data[9]  = (uint64_t)((k.dtype_a << 16) | (k.dtype_b << 8) | k.dtype_c);
    data[10] = (uint64_t)((k.epilogue << 8) | k.bias_dtype);
    data[11] = (uint64_t)k.pedantic_fp32;
    data[12] = (uint64_t)k.batch_count;
    data[13] = (uint64_t)k.stride_a;
    data[14] = (uint64_t)k.stride_b;
    data[15] = (uint64_t)k.stride_c;
    data[16] = (uint64_t)(ctx.lt_workspace_bytes >= (32ULL << 20) ? 32 : (ctx.lt_workspace_bytes >> 20));
    data[17] = 0x5446434c5631ULL; // "TFCLV1"
    data[18] = (uint64_t)ctx.sm_count;
    data[19] = 0x20261208ULL;

    DiskAlgoKey dk;
    dk.h1 = fnv1a64(data, sizeof(data));
    data[17] ^= 0xa5a5a5a55a5a5a5aULL;
    dk.h2 = fnv1a64(data, sizeof(data));
    return dk;
}

static void load_disk_algo_cache(Context& ctx) {
    ctx.disk_algo_cache.clear();
    if (ctx.cache_dir.empty()) return;
    std::string path = disk_algo_cache_path(ctx);
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    ::flock(fd, LOCK_SH);

    DiskCacheHeader hdr{};
    ssize_t nr = ::read(fd, &hdr, sizeof(hdr));
    if (nr == (ssize_t)sizeof(hdr) &&
        std::memcmp(hdr.magic, "TFCL", 4) == 0 &&
        hdr.ver == 4 &&
        hdr.sm_arch == (uint32_t)ctx.sm_arch &&
        hdr.lt_ver == (uint64_t)ctx.cublaslt_version &&
        hdr.count <= 65536) {
        std::vector<DiskCacheRecord> recs(hdr.count);
        size_t need = (size_t)hdr.count * sizeof(DiskCacheRecord);
        size_t got = 0;
        while (got < need) {
            ssize_t r = ::read(fd, reinterpret_cast<uint8_t*>(recs.data()) + got, need - got);
            if (r <= 0) break;
            got += (size_t)r;
        }
        if (got == need) {
            ctx.disk_algo_cache.reserve(hdr.count * 2);
            for (const auto& rec : recs) {
                ctx.disk_algo_cache[DiskAlgoKey{rec.h1, rec.h2}] = DiskAlgoEntry{rec.algo, rec.best_ms, rec.h0_ms};
            }
        }
    }
    ::flock(fd, LOCK_UN);
    ::close(fd);
}

static void save_disk_algo_cache(Context& ctx) {
    if (!ctx.disk_algo_dirty || ctx.disk_algo_cache.empty() || ctx.cache_dir.empty()) return;
    std::string path = disk_algo_cache_path(ctx);
    std::string lock_path = path + ".lock";
    int lfd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    if (lfd >= 0) ::flock(lfd, LOCK_EX);

    // Merge with any concurrent entries written by other processes
    std::unordered_map<DiskAlgoKey, DiskAlgoEntry, DiskAlgoKeyHash> merged = ctx.disk_algo_cache;
    {
        int rfd = ::open(path.c_str(), O_RDONLY);
        if (rfd >= 0) {
            DiskCacheHeader hdr{};
            if (::read(rfd, &hdr, sizeof(hdr)) == (ssize_t)sizeof(hdr) &&
                std::memcmp(hdr.magic, "TFCL", 4) == 0 &&
                hdr.ver == 4 &&
                hdr.sm_arch == (uint32_t)ctx.sm_arch &&
                hdr.lt_ver == (uint64_t)ctx.cublaslt_version &&
                hdr.count <= 65536) {
                std::vector<DiskCacheRecord> recs(hdr.count);
                size_t need = (size_t)hdr.count * sizeof(DiskCacheRecord);
                size_t got = 0;
                while (got < need) {
                    ssize_t r = ::read(rfd, reinterpret_cast<uint8_t*>(recs.data()) + got, need - got);
                    if (r <= 0) break;
                    got += (size_t)r;
                }
                if (got == need) {
                    for (const auto& rec : recs) {
                        DiskAlgoKey dk{rec.h1, rec.h2};
                        if (merged.find(dk) == merged.end()) {
                            merged[dk] = DiskAlgoEntry{rec.algo, rec.best_ms, rec.h0_ms};
                        }
                    }
                }
            }
            ::close(rfd);
        }
    }

    std::string tmp_path = path + unique_tmp_suffix();
    std::ofstream ofs(tmp_path, std::ios::binary);
    if (ofs) {
        DiskCacheHeader hdr{};
        std::memcpy(hdr.magic, "TFCL", 4);
        hdr.ver = 4;
        hdr.sm_arch = (uint32_t)ctx.sm_arch;
        hdr.count = (uint32_t)merged.size();
        hdr.lt_ver = (uint64_t)ctx.cublaslt_version;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        for (const auto& kv : merged) {
            DiskCacheRecord rec{};
            rec.h1 = kv.first.h1;
            rec.h2 = kv.first.h2;
            rec.algo = kv.second.algo;
            rec.best_ms = kv.second.best_ms;
            rec.h0_ms = kv.second.h0_ms;
            ofs.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
        }
        ofs.close();
        ::rename(tmp_path.c_str(), path.c_str());
    }

    if (lfd >= 0) {
        ::flock(lfd, LOCK_UN);
        ::close(lfd);
    }
    ctx.disk_algo_dirty = false;
}

static size_t elem_size_for_dtype(cudaDataType_t dt) {
    switch (dt) {
        case CUDA_R_16F:
        case CUDA_R_16BF: return 2;
        case CUDA_R_32F:  return 4;
        case CUDA_R_64F:  return 8;
        default:          return 4;
    }
}

static void destroy_gemm_plan(CachedGemmPlan& p) {
    if (p.layout_c) { cublasLtMatrixLayoutDestroy(p.layout_c); p.layout_c = nullptr; }
    if (p.layout_a) { cublasLtMatrixLayoutDestroy(p.layout_a); p.layout_a = nullptr; }
    if (p.layout_b) { cublasLtMatrixLayoutDestroy(p.layout_b); p.layout_b = nullptr; }
    if (p.op_desc)  { cublasLtMatmulDescDestroy(p.op_desc);    p.op_desc  = nullptr; }
    p.valid = false;
}

// Enforce FP32 split-K reduction scheme on any split-K algo so FP16 outputs never lose precision!
static bool sanitize_splitk_fp32(
    Context& ctx,
    const CachedGemmPlan& plan,
    cudaDataType_t dtype_c,
    cublasLtMatmulAlgo_t& algo)
{
    int splitk = 1;
    size_t sz = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
        splitk > 1 && dtype_c != CUDA_R_32F) {
        uint32_t red = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz) == CUBLAS_STATUS_SUCCESS) {
            if (red != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE && red != CUBLASLT_REDUCTION_SCHEME_NONE) {
                uint32_t fp32_red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &fp32_red, sizeof(fp32_red));
            }
        }
    }
    cublasLtMatmulHeuristicResult_t chk{};
    cublasStatus_t cs = cublasLtMatmulAlgoCheck(
        ctx.lt_handle, plan.op_desc,
        plan.layout_b, plan.layout_a, plan.layout_c, plan.layout_c,
        &algo, &chk);
    return (cs == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize <= ctx.lt_workspace_bytes);
}

static bool parse_tfw_mapped_json(const std::string& path, MappedWeights& out, std::string& err) {
    JsonVal root;
    if (!parse_json_file(path, root, err)) return false;
    if (root.type != JsonVal::J_OBJ) {
        err = "Invalid JSON root in " + path;
        return false;
    }
    out.precision = root.get_str("precision", "");
    out.enc_quant = root.get_str("enc_quant", "");

    if (const JsonVal* offs = root.get("offsets"); offs && offs->type == JsonVal::J_OBJ) {
        for (const auto& kv : offs->oval) {
            out.tensors[kv.first].offset = (size_t)kv.second->as_u64(0);
        }
    }
    if (const JsonVal* dts = root.get("dtypes"); dts && dts->type == JsonVal::J_OBJ) {
        // Annotate only: a dtype without an offset must not create an entry (it would alias offset 0).
        for (const auto& kv : dts->oval) {
            auto it = out.tensors.find(kv.first);
            if (it != out.tensors.end()) it->second.dtype = kv.second->as_str("");
        }
    }
    if (const JsonVal* tens = root.get("tensors"); tens && tens->type == JsonVal::J_OBJ) {
        for (const auto& kv : tens->oval) {
            const JsonVal& tv = *kv.second;
            TensorInfo info;
            if (tv.type == JsonVal::J_OBJ) {
                info.offset = (size_t)tv.at("offset").as_u64(0);
                info.nbytes = (size_t)tv.at("nbytes").as_u64(0);
                info.dtype  = tv.get_str("dtype", "");
                if (const JsonVal* sh = tv.get("shape"); sh && sh->type == JsonVal::J_ARR) {
                    for (const auto& d : sh->aval) info.shape.push_back(d.as_int(0));
                }
            } else if (tv.type == JsonVal::J_NUM) {
                info.offset = (size_t)tv.as_u64(0);
            }
            out.tensors[kv.first] = std::move(info);
        }
    }
    if (const JsonVal* cfg = root.get("config"); cfg && cfg->type == JsonVal::J_OBJ) {
        if (const JsonVal* ga = cfg->get("global_attn_indexes"); ga && ga->type == JsonVal::J_ARR) {
            for (const auto& idx : ga->aval) out.sam_global_attn_indexes.push_back(idx.as_int(0));
        }
        if (const JsonVal* dur = cfg->get("durations"); dur && dur->type == JsonVal::J_ARR) {
            for (const auto& d : dur->aval) out.durations.push_back(d.as_int(0));
        }
        for (const auto& kv : cfg->oval) {
            const JsonVal& cv = *kv.second;
            if (cv.type == JsonVal::J_STR) {
                out.cfg_str[kv.first] = cv.sval;
            } else if (cv.type == JsonVal::J_NUM) {
                out.cfg_float[kv.first] = cv.as_double(0.0);
                if (cv.is_int) out.cfg_int[kv.first] = cv.ival;
            } else if (cv.type == JsonVal::J_BOOL) {
                out.cfg_int[kv.first] = cv.bval ? 1 : 0;
            }
        }
    }
    if (const JsonVal* voc = root.get("vocabulary"); voc && voc->type == JsonVal::J_ARR) {
        out.vocabulary.reserve(voc->aval.size());
        for (const auto& tok : voc->aval) out.vocabulary.push_back(tok.as_str(""));
    }
    if (out.tensors.empty()) {
        err = "No tensors parsed from " + path;
        return false;
    }
    return true;
}

static inline float fp16_bits_to_f32_host(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rne_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

} // namespace

// =========================================================================
// Public Utilities & JSON API
// =========================================================================
bool parse_json(const std::string& text, JsonVal& out, std::string& err_out) {
    return JsonParserImpl::run(text, out, err_out);
}

bool parse_json_file(const std::string& path, JsonVal& out, std::string& err_out) {
    std::string txt;
    if (!read_text_file(path, txt)) {
        err_out = "Failed to open JSON manifest: " + path;
        return false;
    }
    if (!JsonParserImpl::run(txt, out, err_out)) {
        err_out = "JSON parse error in " + path + ": " + err_out;
        return false;
    }
    return true;
}

size_t GemmKeyHash::operator()(const GemmKey& k) const {
    auto mix = [](size_t h, uint64_t v) -> size_t {
        h ^= (size_t)(v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        return h;
    };
    size_t h = 0;
    h = mix(h, (uint64_t)k.M);
    h = mix(h, (uint64_t)k.N);
    h = mix(h, (uint64_t)k.K);
    h = mix(h, (uint64_t)k.lda);
    h = mix(h, (uint64_t)k.ldb);
    h = mix(h, (uint64_t)k.ldc);
    h = mix(h, (uint64_t)((k.trans_a << 1) | k.trans_b));
    h = mix(h, (uint64_t)((k.dtype_a << 16) | (k.dtype_b << 8) | k.dtype_c));
    h = mix(h, (uint64_t)((k.epilogue << 8) | k.bias_dtype));
    h = mix(h, (uint64_t)k.pedantic_fp32);
    h = mix(h, (uint64_t)k.batch_count);
    h = mix(h, (uint64_t)k.stride_a);
    h = mix(h, (uint64_t)k.stride_b);
    h = mix(h, (uint64_t)k.stride_c);
    return h;
}

uint64_t fnv1a64(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t fnv1a64_str(const std::string& s) {
    return fnv1a64(s.data(), s.size());
}

bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

std::string read_text_file_str(const std::string& path) {
    std::string out;
    read_text_file(path, out);
    return out;
}

std::string resolve_shader_path(const std::string& filename, const std::string& engine) {
    if (filename.empty()) return "";
    if (filename[0] == '/' && file_exists(filename)) return filename;

    std::vector<std::string> cands;
    if (const char* env_dir = std::getenv("TF_CUDA_SHADER_DIR")) {
        if (env_dir[0]) {
            cands.push_back(std::string(env_dir) + "/" + filename);
            if (!engine.empty()) cands.push_back(std::string(env_dir) + "/" + engine + "/" + filename);
        }
    }

    std::string ldir = self_lib_dir();
    if (!ldir.empty()) {
        std::string pdir = parent_dir(ldir);
        cands.push_back(pdir + "/_shaders/" + filename);
        cands.push_back(ldir + "/shaders/" + filename);
        cands.push_back(ldir + "/" + filename);
        std::string cur = ldir;
        for (int depth = 0; depth < 6 && !cur.empty(); ++depth) {
            cands.push_back(cur + "/native/tf_cuda_core/" + filename);
            if (!engine.empty()) {
                cands.push_back(cur + "/native/cuda/engines/" + engine + "/" + filename);
            }
            for (const char* eng : {
                     "parakeet", "kokoro", "cohere2", "piper", "whisper", "moonshine",
                     "sam", "birefnet", "florence2", "vit", "chronos2", "text_enc"}) {
                cands.push_back(cur + "/native/cuda/engines/" + eng + "/" + filename);
            }
            cur = parent_dir(cur);
        }
    }
    for (const auto& c : cands) {
        if (file_exists(c)) return c;
    }
    return "";
}

// =========================================================================
// Lifecycle
// =========================================================================
// cublasLtDestroy waits for the whole CUDA context. That call ends every graph capture under way in another
// thread, thread-local mode or not, and can crash the driver beside one. So a closed engine leaves its handle to
// the next engine on the device, and no handle is destroyed. A handle never serves two engines at a time, so a
// library keeps no more handles than it had engines open at the same time.
namespace {
struct IdleLtHandles {
    std::mutex mutex;
    std::map<int, std::vector<cublasLtHandle_t>> lists;
};
IdleLtHandles& idle_lt_handles() {
    static IdleLtHandles* const idle = new IdleLtHandles;  // never freed: engines may close during process exit
    return *idle;
}
cublasStatus_t acquire_lt_handle(Context& ctx) {
    IdleLtHandles& idle = idle_lt_handles();
    {
        std::lock_guard<std::mutex> lock(idle.mutex);
        auto& handles = idle.lists[ctx.device_id];
        if (!handles.empty()) {
            ctx.lt_handle = handles.back();
            handles.pop_back();
            return CUBLAS_STATUS_SUCCESS;
        }
    }
    const cublasStatus_t status = cublasLtCreate(&ctx.lt_handle);
    if (status != CUBLAS_STATUS_SUCCESS) ctx.lt_handle = nullptr;  // destroy_context would hand it to the next engine
    return status;
}
void release_lt_handle(Context& ctx) {
    IdleLtHandles& idle = idle_lt_handles();
    std::lock_guard<std::mutex> lock(idle.mutex);
    idle.lists[ctx.device_id].push_back(ctx.lt_handle);
    ctx.lt_handle = nullptr;
}
}  // namespace

bool init_context(Context& ctx, int device_id, size_t lt_workspace_mb) {
    ctx.last_error.clear();
    ctx.device_id = device_id;

    cudaError_t ce = cudaSetDevice(device_id);
    if (ce != cudaSuccess) {
        ctx.last_error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce);
        destroy_context(ctx);
        return false;
    }
    ce = cudaFree(0);
    if (ce != cudaSuccess) {
        ctx.last_error = std::string("cudaFree(0) context init failed: ") + cudaGetErrorString(ce);
        destroy_context(ctx);
        return false;
    }

    CUresult cr = cuInit(0);
    if (cr != CUDA_SUCCESS) {
        ctx.last_error = "cuInit failed: " + cu_err_str(cr);
        destroy_context(ctx);
        return false;
    }
    cr = cuCtxGetCurrent(&ctx.cu_ctx);
    if (cr != CUDA_SUCCESS || !ctx.cu_ctx) {
        ctx.last_error = "cuCtxGetCurrent failed: " + cu_err_str(cr);
        destroy_context(ctx);
        return false;
    }
    cr = cuCtxGetDevice(&ctx.cu_dev);
    if (cr != CUDA_SUCCESS) {
        ctx.last_error = "cuCtxGetDevice failed: " + cu_err_str(cr);
        destroy_context(ctx);
        return false;
    }

    cudaDeviceProp prop {};
    ce = cudaGetDeviceProperties(&prop, device_id);
    if (ce != cudaSuccess) {
        ctx.last_error = std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(ce);
        destroy_context(ctx);
        return false;
    }
    ctx.cc_major = prop.major;
    ctx.cc_minor = prop.minor;
    ctx.sm_arch  = prop.major * 10 + prop.minor;
    ctx.sm_count = prop.multiProcessorCount;
    ctx.l2_bytes = prop.l2CacheSize;
    ctx.max_smem_optin = prop.sharedMemPerBlockOptin;
    ctx.device_name = prop.name;

    // Populate single-source-of-truth hardware-physics ArchProfile
    {
        ArchProfile& a = ctx.arch;
        a.has_tf32         = (ctx.sm_arch >= 80);
        a.has_fp8          = (ctx.sm_arch >= 89);
        a.fp8_absmax_ctas  = (unsigned)std::max(16, ctx.sm_count > 0 ? ctx.sm_count : 58);
        a.fp8_static_ctas  = (unsigned)std::max(64, (ctx.sm_count > 0 ? ctx.sm_count : 58) * 4);
        a.fp8_min_m        = (ctx.sm_arch >= 90) ? 256 : 192;
        a.fp8_min_n        = (ctx.sm_arch >= 90 || ctx.sm_count >= 100) ? 768 : 16;
    }

    ce = cudaStreamCreateWithFlags(&ctx.stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        ctx.last_error = std::string("cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(ce);
        destroy_context(ctx);
        return false;
    }
    ce = cudaStreamCreateWithFlags(&ctx.tune_stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        ctx.tune_stream = nullptr;
    }

    cublasStatus_t cs = acquire_lt_handle(ctx);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        ctx.last_error = "cublasLtCreate failed: " + cublas_err_str(cs);
        destroy_context(ctx);
        return false;
    }
    ctx.cublaslt_version = cublasLtGetVersion();

    ctx.lt_workspace_bytes = lt_workspace_mb * 1024ULL * 1024ULL;
    if (ctx.lt_workspace_bytes > 0) {
        ce = cudaMalloc(&ctx.lt_workspace, ctx.lt_workspace_bytes);
        if (ce != cudaSuccess) {
            ctx.last_error = std::string("cudaMalloc lt_workspace failed: ") + cudaGetErrorString(ce);
            destroy_context(ctx);
        return false;
        }
    }

    ctx.cache_dir = kernel_cache_dir();
    if (!ctx.cache_dir.empty()) mkdir_p(ctx.cache_dir);

    discover_include_dirs(ctx.nvrtc_include_dirs);

    ctx.autotune_enabled = autotune_setting(ctx.autotune_default);
    ctx.fp8_auto_enabled = precision_opt_in(ctx, "TF_CUDA_FP8", 89);
    ctx.int8_auto_enabled = precision_opt_in(ctx, "TF_CUDA_INT8", 75);
    ctx.tf32_optin_enabled = precision_opt_in(ctx, "TF_CUDA_TF32", 80);
    load_disk_algo_cache(ctx);
    return true;
}

void flush_autotune_cache(Context& ctx) {
    save_disk_algo_cache(ctx);
}


bool lt_gemm_nt_supports_epilogue(
    Context& ctx,
    int M, int N, int K,
    cudaDataType_t dtA, cudaDataType_t dtB, cudaDataType_t dtC,
    cublasLtEpilogue_t epilogue)
{
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layC = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatrixLayoutCreate(&layB, dtB, (uint64_t)K, (uint64_t)N, (int64_t)K);
    cublasLtMatrixLayoutCreate(&layA, dtA, (uint64_t)K, (uint64_t)M, (int64_t)K);
    cublasLtMatrixLayoutCreate(&layC, dtC, (uint64_t)N, (uint64_t)M, (int64_t)N);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &ctx.lt_workspace_bytes, sizeof(ctx.lt_workspace_bytes));
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    cublasStatus_t cs = cublasLtMatmulAlgoGetHeuristic(
        ctx.lt_handle, desc, layB, layA, layC, layC, pref, 1, &res, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatmulDescDestroy(desc);
    return (cs == CUBLAS_STATUS_SUCCESS && returned > 0 && res.state == CUBLAS_STATUS_SUCCESS);
}

bool precision_opt_in(const Context& ctx, const char* name, int min_sm) {
    const char* value = std::getenv(name);
    if (!value || value[0] != '1') return false;
    if (ctx.sm_arch >= min_sm) return true;
    static std::mutex mu;
    static std::set<std::string> reported;
    std::lock_guard<std::mutex> lock(mu);
    if (reported.insert(name).second) {
        std::fprintf(stderr, "[tf_cuda_core] %s=1 ignored: it needs sm_%d or newer and %s is sm_%d\n",
                     name, min_sm, ctx.device_name.c_str(), ctx.sm_arch);
    }
    return false;
}

void register_weights(Context& ctx, const void* p, size_t bytes) {
    if (p && bytes) ctx.weight_ranges.push_back({(uintptr_t)p, (uintptr_t)p + bytes});
}

// Frees every copy made from [lo, hi) and tells whether there was one.
static bool drop_packed(Context::PackedCache& cache, uintptr_t lo, uintptr_t hi) {
    const auto first = cache.lower_bound({lo, 0, 0, false}), last = cache.lower_bound({hi, 0, 0, false});
    const bool any = first != last;
    for (auto it = first; it != last; ++it) {
        cudaFree(it->second.data);
        cudaFree(it->second.scale);
    }
    cache.erase(first, last);
    return any;
}

void release_weights(Context& ctx, const void* p) {
    const auto it = std::find_if(ctx.weight_ranges.begin(), ctx.weight_ranges.end(),
                                 [p](const Context::WeightRange& r) { return r.lo == (uintptr_t)p; });
    if (it == ctx.weight_ranges.end()) return;
    const Context::WeightRange range = *it;
    ctx.weight_ranges.erase(it);
    if (ctx.stream) cudaStreamSynchronize(ctx.stream);
    bool dropped = false;
    for (auto* cache : {&ctx.fp8_weights, &ctx.i8_weights, &ctx.fp8_biases})
        dropped |= drop_packed(*cache, range.lo, range.hi);
    if (dropped) graph_clear(ctx);  // a captured graph reads the copies
}

void destroy_context(Context& ctx) {
    save_disk_algo_cache(ctx);
    graph_clear(ctx);
    for (auto& kv : ctx.gemm_cache) {
        destroy_gemm_plan(kv.second);
    }
    ctx.gemm_cache.clear();
    for (auto* cache : {&ctx.fp8_weights, &ctx.i8_weights, &ctx.fp8_biases}) drop_packed(*cache, 0, UINTPTR_MAX);
    ctx.weight_ranges.clear();
    for (auto* s : {&ctx.fp8_act, &ctx.fp8_c_pad, &ctx.i8_act, &ctx.i8_act_scale, &ctx.i8_c_i32}) {
        cudaFree(s->p);
        *s = {};
    }
    for (void* p : ctx.retired_scratch) cudaFree(p);
    ctx.retired_scratch.clear();
    for (float** p : {&ctx.d_fp8_act_scale, &ctx.d_fp8_tmp_amax}) {
        cudaFree(*p);
        *p = nullptr;
    }
    ctx.disk_algo_cache.clear();

    for (CUmodule m : ctx.loaded_modules) {
        if (m) cuModuleUnload(m);
    }
    ctx.loaded_modules.clear();
    ctx.module_parts.clear();

    if (ctx.lt_workspace) { cudaFree(ctx.lt_workspace); ctx.lt_workspace = nullptr; }
    if (ctx.lt_handle)    release_lt_handle(ctx);
    if (ctx.tune_stream)  { cudaStreamDestroy(ctx.tune_stream); ctx.tune_stream = nullptr; }
    if (ctx.stream)       { cudaStreamDestroy(ctx.stream); ctx.stream = nullptr; }
}

// =========================================================================
// NVRTC Compilation + Disk Cache
// =========================================================================
// Appends the name and hash of every header that a shader includes in quotes, directly or through another header.
// NVRTC takes a header from the first directory that has it, and so does this. Without it a changed header would
// load the old kernels from the disk cache. <...> headers come with CUDA, and the NVRTC version stands for them.
// `headers` receives their names and texts.
static void append_header_hashes(const std::string& source, const std::vector<std::string>& dirs,
                                 std::set<std::string>& seen, std::string& out,
                                 std::vector<std::pair<std::string, std::string>>* headers = nullptr) {
    const char* space = " \t";
    for (size_t at = source.find('#'); at != std::string::npos; at = source.find('#', at + 1)) {
        size_t i = source.find_first_not_of(space, at + 1);
        if (i == std::string::npos || source.compare(i, 7, "include")) continue;
        i = source.find_first_not_of(space, i + 7);
        if (i == std::string::npos || source[i] != '"') continue;
        const std::string name = source.substr(i + 1, source.find('"', i + 1) - i - 1);
        if (!seen.insert(name).second) continue;
        for (const std::string& dir : dirs) {
            std::string text;
            if (!read_text_file(dir + "/" + name, text)) continue;
            out += "|" + name + ":" + std::to_string((unsigned long long)fnv1a64_str(text));
            append_header_hashes(text, dirs, seen, out, headers);
            if (headers) headers->emplace_back(name, std::move(text));
            break;
        }
    }
}

// The text for one of several programs that share the kernels of a module. Every place that defines kernels belongs to one
// program; `place` counts them over all texts. In the others it defines a template that nobody uses: the compiler only
// reads it, and the machine code of the kernels that stay is the same as in one program.
static std::string kernels_of_part(const std::string& text, int part, int parts, int& place) {
    static const std::string kernel = "extern \"C\" __global__", unused = "template <int TfElsewhere> __global__";
    std::string out;
    size_t from = 0;
    for (size_t at; (at = text.find(kernel, from)) != std::string::npos; from = at + kernel.size())
        out.append(text, from, at - from).append(place++ % parts == part ? kernel : unused);
    return out.append(text, from, std::string::npos);
}

// The module in a file of the cache, or nullptr.
static CUmodule load_cached_module(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return nullptr;
    std::streamsize sz = ifs.tellg();
    if (sz <= 64) return nullptr;
    ifs.seekg(0, std::ios::beg);
    std::vector<char> buf((size_t)sz + 1, 0);
    CUmodule mod = nullptr;
    return ifs.read(buf.data(), sz) && cuModuleLoadData(&mod, buf.data()) == CUDA_SUCCESS ? mod : nullptr;
}

CUmodule compile_or_load_module(
    Context& ctx,
    const std::string& cache_tag,
    const std::string& cuda_source,
    const std::vector<std::string>& extra_options,
    bool use_fast_math,
    std::string* out_cubin_path,
    int parts)
{
    int sm_ver = ctx.sm_arch > 0 ? ctx.sm_arch : (ctx.cc_major * 10 + ctx.cc_minor);
    int nv_maj = 0, nv_min = 0;
    nvrtcVersion(&nv_maj, &nv_min);

    std::vector<std::string> filtered_opts;
    filtered_opts.reserve(extra_options.size());
    for (const auto& opt : extra_options) {
        if (opt == "--no-fast-math") {
            use_fast_math = false;
        } else if (opt == "--use_fast_math") {
            use_fast_math = true;
        } else {
            filtered_opts.push_back(opt);
        }
    }

    std::set<std::string> seen;
    std::string header_tag;
    std::vector<std::pair<std::string, std::string>> headers;
    append_header_hashes(cuda_source, ctx.nvrtc_include_dirs, seen, header_tag, parts > 1 ? &headers : nullptr);

    std::string hash_input = cuda_source + header_tag + "|sm_" + std::to_string(sm_ver) +
                             "|nvrtc_" + std::to_string(nv_maj) + "." + std::to_string(nv_min) +
                             "|fm=" + (use_fast_math ? "1" : "0") + "|v2";
    for (const auto& opt : filtered_opts) {
        hash_input += "|";
        hash_input += opt;
    }

    struct Program {
        std::string path, source, log;
        std::vector<std::pair<std::string, std::string>> headers;  // read from memory instead of from their folder
        std::vector<char> image;
        CUmodule module = nullptr;
    };
    std::vector<Program> programs((size_t)std::max(1, parts));
    std::vector<Program*> missing;
    for (Program& program : programs) {
        std::string key = hash_input;
        if (parts > 1) key += "|" + std::to_string(&program - programs.data()) + " of " + std::to_string(parts);
        uint64_t h1 = fnv1a64_str(key);
        uint64_t h2 = fnv1a64_str(std::string("salt2:") + key);
        char hbuf[40];
        std::snprintf(hbuf, sizeof(hbuf), "%016llx%08llx",
                      (unsigned long long)h1, (unsigned long long)(h2 & 0xffffffffULL));

        program.path = ctx.cache_dir + "/" + cache_tag + "_" + hbuf + "_sm" + std::to_string(sm_ver);
        for (const char* kind : {".cubin", ".ptx"}) {
            if (ctx.cache_dir.empty() || program.module) break;
            program.module = load_cached_module(program.path + kind);
            if (program.module) {
                ctx.loaded_modules.push_back(program.module);
                ctx.last_cubin_path = program.path + kind;
            }
        }
        if (!program.module) missing.push_back(&program);
    }

    // Called by several threads. NVRTC compiles different programs at the same time, and nothing here uses the card.
    auto try_compile = [&](const Program& program, bool emit_cubin, std::vector<char>& out_bin, std::string& log_out) -> bool {
        nvrtcProgram prog = nullptr;
        std::vector<const char*> names, texts;
        for (const auto& header : program.headers) {
            names.push_back(header.first.c_str());
            texts.push_back(header.second.c_str());
        }
        nvrtcResult nr = nvrtcCreateProgram(&prog, program.source.c_str(), (cache_tag + ".cu").c_str(),
                                            (int)names.size(), texts.data(), names.data());
        if (nr != NVRTC_SUCCESS) {
            log_out = std::string("nvrtcCreateProgram failed: ") + nvrtcGetErrorString(nr);
            return false;
        }
        std::vector<std::string> opts_s;
        opts_s.push_back(std::string("--gpu-architecture=") + (emit_cubin ? "sm_" : "compute_") + std::to_string(sm_ver));
        opts_s.push_back("--std=c++17");
        opts_s.push_back("-DTF_SM_ARCH=" + std::to_string(sm_ver));
        opts_s.push_back("-diag-suppress=177");
        opts_s.push_back("-diag-suppress=550");
        if (use_fast_math) {
            opts_s.push_back("--use_fast_math");
        } else {
            opts_s.push_back("--fmad=true");
        }
        for (const auto& inc : ctx.nvrtc_include_dirs) {
            opts_s.push_back("--include-path=" + inc);
        }
        for (const auto& eo : filtered_opts) {
            opts_s.push_back(eo);
        }
        std::vector<const char*> opts_c;
        opts_c.reserve(opts_s.size());
        for (const auto& s : opts_s) opts_c.push_back(s.c_str());

        nr = nvrtcCompileProgram(prog, (int)opts_c.size(), opts_c.data());
        size_t log_sz = 0;
        nvrtcGetProgramLogSize(prog, &log_sz);
        if (log_sz > 1) {
            log_out.resize(log_sz);
            nvrtcGetProgramLog(prog, log_out.data());
        }
        if (nr != NVRTC_SUCCESS) {
            nvrtcDestroyProgram(&prog);
            if (log_out.empty()) log_out = std::string("nvrtcCompileProgram failed: ") + nvrtcGetErrorString(nr);
            return false;
        }

        if (emit_cubin) {
            size_t csz = 0;
            nr = nvrtcGetCUBINSize(prog, &csz);
            if (nr != NVRTC_SUCCESS || csz == 0) {
                nvrtcDestroyProgram(&prog);
                return false;
            }
            out_bin.resize(csz);
            nr = nvrtcGetCUBIN(prog, out_bin.data());
            nvrtcDestroyProgram(&prog);
            return nr == NVRTC_SUCCESS;
        } else {
            size_t psz = 0;
            nr = nvrtcGetPTXSize(prog, &psz);
            if (nr != NVRTC_SUCCESS || psz == 0) {
                nvrtcDestroyProgram(&prog);
                return false;
            }
            out_bin.resize(psz);
            nr = nvrtcGetPTX(prog, out_bin.data());
            nvrtcDestroyProgram(&prog);
            return nr == NVRTC_SUCCESS;
        }
    };

    auto build = [&](Program& program) {
        program.source = cuda_source;
        if (parts > 1) {
            const int part = (int)(&program - programs.data());
            int place = 0;
            program.headers = headers;
            for (auto& header : program.headers) header.second = kernels_of_part(header.second, part, parts, place);
            program.source = kernels_of_part(cuda_source, part, parts, place);
        }
        std::vector<char>& bin = program.image;
        bool is_cubin = try_compile(program, true, bin, program.log);
        if (!is_cubin) {
            std::string ptx_log;
            if (!try_compile(program, false, bin, ptx_log)) {
                if (!ptx_log.empty()) program.log = ptx_log;
                bin.clear();
                return;
            }
        }

        program.path += is_cubin ? ".cubin" : ".ptx";
        std::string tmp_path = program.path + unique_tmp_suffix();
        if (!ctx.cache_dir.empty()) {
            std::ofstream ofs(tmp_path, std::ios::binary);
            if (ofs) {
                ofs.write(bin.data(), (std::streamsize)bin.size());
                ofs.close();
                if (!ofs.good() || ::rename(tmp_path.c_str(), program.path.c_str()) != 0) {
                    ::unlink(tmp_path.c_str());
                }
            }
        }
    };
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i; (i = next++) < missing.size();) build(*missing[i]);
    };
    std::vector<std::thread> helpers;
    for (size_t i = 1; i < std::min<size_t>(missing.size(), std::thread::hardware_concurrency()); ++i) {
        try {
            helpers.emplace_back(work);
        } catch (const std::system_error&) {
            break;  // no more threads for this process: the ones that run do the work
        }
    }
    work();
    for (std::thread& helper : helpers) helper.join();

    for (Program* program : missing) {
        if (program->image.empty()) {
            ctx.last_error = "NVRTC compile failed for " + cache_tag + ":\n" + program->log;
            return nullptr;
        }
        ctx.last_cubin_path = program->path;
        CUresult cr = cuModuleLoadData(&program->module, program->image.data());
        if (cr != CUDA_SUCCESS || !program->module) {
            ctx.last_error = "cuModuleLoadData failed for " + cache_tag + ": " + cu_err_str(cr);
            return nullptr;
        }
        ctx.loaded_modules.push_back(program->module);
    }
    if (out_cubin_path) *out_cubin_path = ctx.last_cubin_path;
    const CUmodule first = programs[0].module;
    for (size_t i = 1; i < programs.size(); ++i) ctx.module_parts[first].push_back(programs[i].module);
    return first;
}

CUfunction find_kernel(const Context& ctx, CUmodule mod, const char* fn_name) {
    CUfunction fn = nullptr;
    if (cuModuleGetFunction(&fn, mod, fn_name) == CUDA_SUCCESS) return fn;
    const auto rest = ctx.module_parts.find(mod);
    if (rest == ctx.module_parts.end()) return nullptr;
    for (CUmodule part : rest->second)
        if (cuModuleGetFunction(&fn, part, fn_name) == CUDA_SUCCESS) return fn;
    return nullptr;
}

CUfunction get_kernel(Context& ctx, CUmodule mod, const char* fn_name) {
    CUfunction fn = find_kernel(ctx, mod, fn_name);
    if (!fn) {
        CUresult cr = cuModuleGetFunction(&fn, mod, fn_name);
        ctx.last_error = std::string("cuModuleGetFunction('") + fn_name + "') failed: " + cu_err_str(cr);
        return nullptr;
    }
    return fn;
}

bool set_kernel_max_smem(Context& ctx, CUfunction fn, int max_smem_bytes) {
    if (!fn) return false;
    int cap = std::min(max_smem_bytes, ctx.max_smem_optin);
    CUresult cr = cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, cap);
    if (cr != CUDA_SUCCESS) {
        ctx.last_error = "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES) failed: " + cu_err_str(cr);
        return false;
    }
    return true;
}

bool audit_kernel(CUfunction fn, const char* fn_name, KernelResourceInfo& out) {
    if (!fn) return false;
    out.name = fn_name ? fn_name : "";
    cuFuncGetAttribute(&out.num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
    cuFuncGetAttribute(&out.local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
    cuFuncGetAttribute(&out.shared_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
    cuFuncGetAttribute(&out.max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn);
    return true;
}

static void record_failure(Context& ctx, cudaError_t error) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const bool recording = cudaStreamIsCapturing(ctx.stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone;
    cudaError_t& first = recording ? ctx.capture_error : ctx.call_error;
    if (first == cudaSuccess) first = error;
}

// Counts a product as failed until done() says otherwise. A tier that failed and left the product to the next one is no failure.
struct ProductOutcome {
    Context& ctx;
    const cudaError_t before, before_capture;
    bool ok = false;
    explicit ProductOutcome(Context& c) : ctx(c), before(c.call_error), before_capture(c.capture_error) {}
    bool done(bool success) { return ok = success; }
    ~ProductOutcome() {
        if (ok) {
            ctx.call_error = before;
            ctx.capture_error = before_capture;
        } else {
            record_failure(ctx, cudaErrorUnknown);
        }
    }
};

bool launch_kernel(
    Context& ctx,
    CUfunction fn,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shared_mem_bytes,
    void** kernel_params)
{
    CUresult cr = cuLaunchKernel(
        fn, gx, gy, gz, bx, by, bz,
        shared_mem_bytes,
        reinterpret_cast<CUstream>(ctx.stream),
        kernel_params,
        nullptr);
    if (cr != CUDA_SUCCESS) {
        ctx.last_error = "cuLaunchKernel failed: " + cu_err_str(cr);
        record_failure(ctx, static_cast<cudaError_t>(cr));  // both APIs number their errors alike
        return false;
    }
    return true;
}

// =========================================================================
// Weight Loaders
// =========================================================================
// Exact non-negative integer byte count from a manifest JSON number.
static bool manifest_uint(const JsonVal* v, uint64_t& out) {
    if (!v || v->type != JsonVal::J_NUM) return false;
    if (v->dval < 0.0) return false;  // also rejects negative integers (dval mirrors them)
    if (v->is_int_literal) {
        if (!v->has_u64) return false;
        out = v->uval;
        return true;
    }
    double d = v->dval;
    if (!std::isfinite(d) || d < 0.0 || d >= 18446744073709551616.0) return false;
    uint64_t u = (uint64_t)d;
    if ((double)u != d) return false;
    out = u;
    return true;
}

bool validate_tfw_manifest(const std::string& json_path, size_t file_size, std::string& err) {
    JsonVal root;
    if (!parse_json_file(json_path, root, err)) return false;
    if (root.type != JsonVal::J_OBJ) {
        err = "Invalid .tfw.json manifest (not a JSON object): " + json_path;
        return false;
    }
    if (const JsonVal* tb = root.get("total_bytes")) {
        uint64_t total = 0;
        if (!manifest_uint(tb, total)) {
            err = ".tfw.json total_bytes must be a non-negative integer";
            return false;
        }
        if (total > file_size) {
            err = ".tfw.json total_bytes " + std::to_string(total) + " exceeds .tfw file size " +
                  std::to_string(file_size) + " (truncated or mismatched weights)";
            return false;
        }
    }
    bool has_table = false;
    for (const char* tname : {"offsets", "tensors"}) {
        const JsonVal* t = root.get(tname);
        if (!t) continue;
        if (t->type != JsonVal::J_OBJ) {
            err = std::string(".tfw.json '") + tname + "' must be a JSON object";
            return false;
        }
        has_table = true;
        for (const auto& kv : t->oval) {
            const JsonVal& e = *kv.second;
            uint64_t off = 0, nbytes = 0;
            bool ok = false;
            if (e.type == JsonVal::J_NUM) {
                ok = manifest_uint(&e, off);
            } else if (e.type == JsonVal::J_OBJ) {
                ok = manifest_uint(e.get("offset"), off);
                if (ok && e.get("nbytes")) ok = manifest_uint(e.get("nbytes"), nbytes);
            }
            if (!ok) {
                err = std::string(".tfw.json ") + tname + "['" + kv.first +
                      "'] must be a non-negative integer offset (or {offset, nbytes})";
                return false;
            }
            if (off >= file_size || nbytes > file_size - off) {  // overflow-safe
                err = std::string(".tfw.json ") + tname + "['" + kv.first + "'] out of bounds: offset " +
                      std::to_string(off) + " + nbytes " + std::to_string(nbytes) + " > file size " +
                      std::to_string(file_size);
                return false;
            }
        }
    }
    if (!has_table) {
        err = ".tfw.json has no 'offsets' or 'tensors' table: " + json_path;
        return false;
    }
    return true;
}

bool load_tfw_raw(Context& ctx, const std::string& tfw_path, DeviceWeights& out) {
    int fd = ::open(tfw_path.c_str(), O_RDONLY);
    if (fd < 0) {
        ctx.last_error = "Failed to open .tfw: " + tfw_path + " (" + std::strerror(errno) + ")";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        ctx.last_error = "Invalid .tfw file size: " + tfw_path;
        return false;
    }
    size_t total = (size_t)st.st_size;
    if (!validate_tfw_manifest(tfw_path + ".json", total, ctx.last_error)) {
        ::close(fd);
        return false;
    }
    uint8_t* d_ptr = nullptr;
    cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(&d_ptr), total);
    if (ce != cudaSuccess) {
        ::close(fd);
        ctx.last_error = "cudaMalloc weights (" + std::to_string(total) + " B) failed: " + cudaGetErrorString(ce);
        return false;
    }

    // Double-buffered 2 x 8 MB pinned staging -> overlaps read() with PCIe Gen4 H2D DMA,
    // keeping Host Peak RSS <= 16 MB regardless of weight file size!
    constexpr size_t kChunk = 8ULL * 1024 * 1024;
    size_t chunk_sz = std::min(kChunk, total);
    void* stage[2] = {nullptr, nullptr};
    bool pinned = (cudaMallocHost(&stage[0], chunk_sz) == cudaSuccess) &&
                  (cudaMallocHost(&stage[1], chunk_sz) == cudaSuccess);
    if (!pinned) {
        cudaGetLastError();
        if (stage[0]) { cudaFreeHost(stage[0]); stage[0] = nullptr; }
        if (stage[1]) { cudaFreeHost(stage[1]); stage[1] = nullptr; }
        stage[0] = std::malloc(chunk_sz);
        stage[1] = std::malloc(chunk_sz);
        if (!stage[0] || !stage[1]) {
            std::free(stage[0]);
            std::free(stage[1]);
            cudaFree(d_ptr);
            ::close(fd);
            ctx.last_error = "Host staging allocation failed while loading " + tfw_path;
            return false;
        }
    }

    cudaEvent_t ev[2] = {nullptr, nullptr};
    cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming);

    size_t off = 0;
    int cur = 0;
    bool in_flight[2] = {false, false};
    bool ok = true;
    while (off < total) {
        if (in_flight[cur]) {
            cudaEventSynchronize(ev[cur]);
            in_flight[cur] = false;
        }
        size_t to_read = std::min(chunk_sz, total - off);
        size_t got = 0;
        while (got < to_read) {
            ssize_t r = ::read(fd, static_cast<uint8_t*>(stage[cur]) + got, to_read - got);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                ctx.last_error = "Short read on .tfw: " + tfw_path;
                ok = false;
                break;
            }
            got += (size_t)r;
        }
        if (!ok) break;
        ce = cudaMemcpyAsync(d_ptr + off, stage[cur], got, cudaMemcpyHostToDevice, ctx.stream);
        if (ce != cudaSuccess) {
            ctx.last_error = std::string("cudaMemcpyAsync weights failed: ") + cudaGetErrorString(ce);
            ok = false;
            break;
        }
        cudaEventRecord(ev[cur], ctx.stream);
        in_flight[cur] = true;
        off += got;
        cur ^= 1;
    }
    if (ok) {
        ce = cudaStreamSynchronize(ctx.stream);
        if (ce != cudaSuccess) {
            ctx.last_error = std::string("cudaStreamSynchronize weights failed: ") + cudaGetErrorString(ce);
            ok = false;
        }
    } else {
        cudaStreamSynchronize(ctx.stream);
    }

    cudaEventDestroy(ev[0]);
    cudaEventDestroy(ev[1]);
    if (pinned) {
        cudaFreeHost(stage[0]);
        cudaFreeHost(stage[1]);
    } else {
        std::free(stage[0]);
        std::free(stage[1]);
    }
    ::close(fd);

    if (!ok) {
        cudaFree(d_ptr);
        return false;
    }
    out.d_ptr = d_ptr;
    out.size_bytes = total;
    out.owner = &ctx;
    register_weights(ctx, d_ptr, total);
    return true;
}

// d_ptr is released from its context before the allocator can reuse the address.
template <class Weights>
static void free_registered(Weights& w) {
    if (!w.d_ptr) return;
    if (w.owner) release_weights(*w.owner, w.d_ptr);
    cudaFree(w.d_ptr);
    w.d_ptr = nullptr;
    w.owner = nullptr;
}

void free_tfw_raw(DeviceWeights& w) {
    free_registered(w);
    w.size_bytes = 0;
}

bool load_tfw_weights(
    Context& ctx,
    const std::string& tfw_path,
    MappedWeights& out,
    bool keep_host_mmap)
{
    if (!parse_tfw_mapped_json(tfw_path + ".json", out, ctx.last_error)) {
        return false;
    }
    if (!keep_host_mmap) {
        DeviceWeights dw;
        if (!load_tfw_raw(ctx, tfw_path, dw)) return false;
        out.owner = dw.owner;
        out.d_ptr = dw.d_ptr;
        out.file_size = dw.size_bytes;
        out.host_ptr = nullptr;
        out.fd = -1;
        return true;
    }

    int fd = ::open(tfw_path.c_str(), O_RDONLY);
    if (fd < 0) {
        ctx.last_error = "open() failed for weights: " + tfw_path;
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        ctx.last_error = "fstat() failed or empty weights: " + tfw_path;
        return false;
    }
    size_t sz = (size_t)st.st_size;
    if (!validate_tfw_manifest(tfw_path + ".json", sz, ctx.last_error)) {
        ::close(fd);
        return false;
    }
    void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        ctx.last_error = "mmap() failed for weights: " + tfw_path;
        return false;
    }
    ::madvise(ptr, sz, MADV_SEQUENTIAL);
    ::madvise(ptr, sz, MADV_WILLNEED);

    void* d_ptr = nullptr;
    cudaError_t ce = cudaMalloc(&d_ptr, sz);
    if (ce != cudaSuccess) {
        ::munmap(ptr, sz);
        ::close(fd);
        ctx.last_error = "cudaMalloc weights failed: " + std::string(cudaGetErrorString(ce));
        return false;
    }
    cudaError_t reg_err = cudaHostRegister(ptr, sz, cudaHostRegisterReadOnly);
    if (reg_err == cudaSuccess) {
        ce = cudaMemcpyAsync(d_ptr, ptr, sz, cudaMemcpyHostToDevice, ctx.stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(ctx.stream);
        cudaHostUnregister(ptr);
    } else {
        cudaGetLastError();
        ce = upload(ctx, d_ptr, ptr, sz);
    }
    if (ce != cudaSuccess) {
        cudaFree(d_ptr);
        ::munmap(ptr, sz);
        ::close(fd);
        ctx.last_error = "H2D upload failed: " + std::string(cudaGetErrorString(ce));
        return false;
    }
    out.d_ptr = d_ptr;
    out.file_size = sz;
    out.owner = &ctx;
    register_weights(ctx, d_ptr, sz);
    out.host_ptr = ptr;
    out.fd = fd;
    return true;
}

void release_host_mmap(MappedWeights& w) {
    if (w.host_ptr && w.host_ptr != MAP_FAILED) {
        ::munmap(w.host_ptr, w.file_size);
        w.host_ptr = nullptr;
    }
    if (w.fd >= 0) {
        ::close(w.fd);
        w.fd = -1;
    }
}

void free_tfw_weights(MappedWeights& w) {
    free_registered(w);
    release_host_mmap(w);
    w.file_size = 0;
    w.tensors.clear();
}

// =========================================================================
// BF12 Builders (Per-row e_base host transcoder + GPU 2-plane pool)
// =========================================================================
bool build_bf12_from_fp16(
    Context& ctx,
    const uint16_t* h_fp16,
    int N, int K,
    BF12Matrix& out)
{
    free_bf12_matrix(out);
    if (!h_fp16 || N <= 0 || K <= 0 || (K & 1) != 0) {
        ctx.last_error = "build_bf12_from_fp16: invalid args";
        return false;
    }

    std::vector<uint8_t> p0((size_t)N * (size_t)K, 0);
    std::vector<uint8_t> p1((size_t)N * (size_t)(K >> 1), 0);
    std::vector<uint8_t> ebase((size_t)N, 0);
    std::vector<int32_t> esc_ptr((size_t)N + 1, 0);
    std::vector<int32_t> esc_col;
    std::vector<float>   esc_val;
    esc_col.reserve((size_t)N * 4);
    esc_val.reserve((size_t)N * 4);

    int max_row_esc = std::max(1, K / 1000);
    std::vector<uint16_t> row_bf((size_t)K);
    std::vector<float>    row_f32((size_t)K);

    for (int r = 0; r < N; ++r) {
        const uint16_t* src = h_fp16 + (size_t)r * (size_t)K;
        int hist[256] = {};
        int max_e = 1;
        for (int k = 0; k < K; ++k) {
            float wf = fp16_bits_to_f32_host(src[k]);
            row_f32[(size_t)k] = wf;
            uint16_t b = f32_to_bf16_rne_host(wf);
            row_bf[(size_t)k] = b;
            int e = (b >> 7) & 0xFF;
            if (e > 0 && e < 255) {
                hist[e]++;
                if (e > max_e) max_e = e;
            }
        }
        int e_hi = max_e;
        int above = 0;
        for (int e = max_e; e >= 15; --e) {
            if (above + hist[e] <= max_row_esc && hist[e] > 0 && e > max_e - 3) {
                int lo_cnt = 0;
                for (int le = std::max(1, e - 15); le < e - 14; ++le) lo_cnt += hist[le];
                if (lo_cnt > hist[e] * 8) {
                    above += hist[e];
                    e_hi = e - 1;
                    continue;
                }
            }
            break;
        }
        int eb = std::max(1, e_hi - 14);
        ebase[(size_t)r] = (uint8_t)(eb - 1);

        uint8_t* dp0 = p0.data() + (size_t)r * (size_t)K;
        uint8_t* dp1 = p1.data() + (size_t)r * (size_t)(K >> 1);
        for (int k = 0; k < K; ++k) {
            uint16_t b = row_bf[(size_t)k];
            int s = (b >> 15) & 1;
            int e = (b >> 7) & 0xFF;
            int m = b & 0x7F;
            uint8_t ec = 0;
            if (e >= eb && e <= eb + 14) {
                dp0[k] = (uint8_t)((s << 7) | m);
                ec = (uint8_t)((e - eb) + 1);
            } else if (e > eb + 14) {
                dp0[k] = 0;
                ec = 0;
                esc_col.push_back(k);
                esc_val.push_back(row_f32[(size_t)k]);
            } else {
                dp0[k] = 0;
                ec = 0;
            }
            if ((k & 1) == 0) dp1[k >> 1] = ec;
            else              dp1[k >> 1] |= (uint8_t)(ec << 4);
        }
        esc_ptr[(size_t)r + 1] = (int32_t)esc_col.size();
    }

    int nnz = (int)esc_col.size();
    int nnz_alloc = std::max(1, nnz);
    size_t sz_p0 = p0.size();
    size_t sz_p1 = p1.size();
    size_t sz_eb = ebase.size();
    size_t sz_ep = esc_ptr.size() * sizeof(int32_t);
    size_t sz_ec = (size_t)nnz_alloc * sizeof(int32_t);
    size_t sz_ev = (size_t)nnz_alloc * sizeof(float);

    if (cudaMalloc(&out.d_p0, sz_p0) != cudaSuccess ||
        cudaMalloc(&out.d_p1, sz_p1) != cudaSuccess ||
        cudaMalloc(&out.d_ebase, sz_eb) != cudaSuccess ||
        cudaMalloc(&out.d_esc_ptr, sz_ep) != cudaSuccess ||
        cudaMalloc(&out.d_esc_col, sz_ec) != cudaSuccess ||
        cudaMalloc(&out.d_esc_val, sz_ev) != cudaSuccess) {
        free_bf12_matrix(out);
        ctx.last_error = "cudaMalloc failed for BF12Matrix";
        return false;
    }

    cudaMemcpyAsync(out.d_p0, p0.data(), sz_p0, cudaMemcpyHostToDevice, ctx.stream);
    cudaMemcpyAsync(out.d_p1, p1.data(), sz_p1, cudaMemcpyHostToDevice, ctx.stream);
    cudaMemcpyAsync(out.d_ebase, ebase.data(), sz_eb, cudaMemcpyHostToDevice, ctx.stream);
    cudaMemcpyAsync(out.d_esc_ptr, esc_ptr.data(), sz_ep, cudaMemcpyHostToDevice, ctx.stream);
    if (nnz > 0) {
        cudaMemcpyAsync(out.d_esc_col, esc_col.data(), (size_t)nnz * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream);
        cudaMemcpyAsync(out.d_esc_val, esc_val.data(), (size_t)nnz * sizeof(float), cudaMemcpyHostToDevice, ctx.stream);
    } else {
        cudaMemsetAsync(out.d_esc_col, 0, sz_ec, ctx.stream);
        cudaMemsetAsync(out.d_esc_val, 0, sz_ev, ctx.stream);
    }
    cudaStreamSynchronize(ctx.stream);

    out.N = N;
    out.K = K;
    out.nnz_esc = nnz;
    out.total_bytes = sz_p0 + sz_p1 + sz_eb + sz_ep + sz_ec + sz_ev;
    return true;
}

void free_bf12_matrix(BF12Matrix& m) {
    if (m.d_p0)      { cudaFree(m.d_p0);      m.d_p0 = nullptr; }
    if (m.d_p1)      { cudaFree(m.d_p1);      m.d_p1 = nullptr; }
    if (m.d_ebase)   { cudaFree(m.d_ebase);   m.d_ebase = nullptr; }
    if (m.d_esc_ptr) { cudaFree(m.d_esc_ptr); m.d_esc_ptr = nullptr; }
    if (m.d_esc_col) { cudaFree(m.d_esc_col); m.d_esc_col = nullptr; }
    if (m.d_esc_val) { cudaFree(m.d_esc_val); m.d_esc_val = nullptr; }
    m.N = m.K = m.nnz_esc = 0;
    m.total_bytes = 0;
}

void Bf12Pool::destroy() {
    if (d_hi8)     { cudaFree(d_hi8);     d_hi8 = nullptr; }
    if (d_lo4)     { cudaFree(d_lo4);     d_lo4 = nullptr; }
    if (d_esc_ptr) { cudaFree(d_esc_ptr); d_esc_ptr = nullptr; }
    if (d_esc_col) { cudaFree(d_esc_col); d_esc_col = nullptr; }
    if (d_esc_val) { cudaFree(d_esc_val); d_esc_val = nullptr; }
    mats.clear();
    total_hi8 = 0;
    total_lo4 = 0;
    total_escapes = 0;
    ready = false;
}

bool Bf12Pool::build(Context& ctx, CUfunction fn_pack, const DeviceWeights& w, const std::vector<Bf12Spec>& specs) {
    destroy();
    if (!fn_pack || !w.d_ptr || specs.empty()) return false;
    if (const char* dis = std::getenv("TF_CUDA_DISABLE_BF12")) {
        if (dis[0] == '1') {
            mats.resize(specs.size());
            ready = true;
            return true;
        }
    }

    auto align256 = [](uint64_t v) -> uint64_t { return (v + 255ULL) & ~255ULL; };
    const size_t n_mats = specs.size();
    mats.resize(n_mats);
    uint64_t tot_hi8 = 0, tot_lo4 = 0;
    for (size_t i = 0; i < n_mats; ++i) {
        const auto& sp = specs[i];
        auto& m = mats[i];
        m.N = sp.N; m.K = sp.K;
        if (sp.N <= 0 || sp.K <= 0 || (sp.K & 7) != 0) { m.valid = false; continue; }
        m.hi8_off = tot_hi8;
        m.lo4_off = tot_lo4;
        tot_hi8 += align256((uint64_t)sp.N * (uint64_t)sp.K);
        tot_lo4 += align256((uint64_t)sp.N * (uint64_t)(sp.K >> 1));
        m.valid = true;
    }
    if (tot_hi8 == 0 || tot_lo4 == 0) { ready = true; return true; }

    if (cudaMalloc(reinterpret_cast<void**>(&d_hi8), (size_t)tot_hi8) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_lo4), (size_t)tot_lo4) != cudaSuccess) {
        destroy();
        return false;
    }
    total_hi8 = (size_t)tot_hi8;
    total_lo4 = (size_t)tot_lo4;

    constexpr int kEscCap = 4096;
    uint32_t* d_cnt = nullptr;
    Bf12RawEsc* d_raw = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_cnt), std::max<size_t>(n_mats * sizeof(uint32_t), 16)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_raw), n_mats * (size_t)kEscCap * sizeof(Bf12RawEsc)) != cudaSuccess) {
        if (d_cnt) cudaFree(d_cnt);
        if (d_raw) cudaFree(d_raw);
        destroy();
        return false;
    }
    cudaMemsetAsync(d_cnt, 0, n_mats * sizeof(uint32_t), ctx.stream);

    for (size_t i = 0; i < n_mats; ++i) {
        const auto& sp = specs[i];
        const auto& m = mats[i];
        if (!m.valid) continue;
        Bf12PackParams pp { sp.N, sp.K, kEscCap, 0 };
        const void* src_p = w.at(sp.src_off);
        void* hi_p = d_hi8 + m.hi8_off;
        void* lo_p = d_lo4 + m.lo4_off;
        void* cnt_p = d_cnt + i;
        void* raw_p = d_raw + i * (size_t)kEscCap;
        void* args[] = { &src_p, &hi_p, &lo_p, &cnt_p, &raw_p, &pp };
        uint64_t pairs = (uint64_t)sp.N * (uint64_t)(sp.K >> 1);
        unsigned int gx = (unsigned int)((pairs + 255ULL) / 256ULL);
        if (!launch_kernel(ctx, fn_pack, gx, 1, 1, 256, 1, 1, 0, args)) {
            cudaFree(d_cnt);
            cudaFree(d_raw);
            destroy();
            return false;
        }
    }

    std::vector<uint32_t> h_cnt(n_mats, 0);
    cudaMemcpyAsync(h_cnt.data(), d_cnt, n_mats * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx.stream);
    cudaStreamSynchronize(ctx.stream);

    std::vector<int32_t> csr_ptr;
    std::vector<uint16_t> csr_col;
    std::vector<uint16_t> csr_val;
    std::vector<Bf12RawEsc> tmp_raw;

    for (size_t i = 0; i < n_mats; ++i) {
        auto& m = mats[i];
        if (!m.valid) continue;
        uint32_t c = h_cnt[i];
        if (c == 0) { m.n_esc = 0; continue; }
        if ((int)c > kEscCap) { m.valid = false; m.n_esc = 0; continue; }

        tmp_raw.resize(c);
        cudaMemcpy(tmp_raw.data(), d_raw + i * (size_t)kEscCap, c * sizeof(Bf12RawEsc), cudaMemcpyDeviceToHost);
        std::sort(tmp_raw.begin(), tmp_raw.end(), [](const Bf12RawEsc& a, const Bf12RawEsc& b) {
            return (a.row != b.row) ? (a.row < b.row) : (a.col < b.col);
        });

        while ((csr_ptr.size() * sizeof(int32_t)) & 255u) csr_ptr.push_back(0);
        while ((csr_col.size() * sizeof(uint16_t)) & 255u) csr_col.push_back(0);
        while ((csr_val.size() * sizeof(uint16_t)) & 255u) csr_val.push_back(0);

        m.esc_ptr_off = csr_ptr.size() * sizeof(int32_t);
        m.esc_col_off = csr_col.size() * sizeof(uint16_t);
        m.esc_val_off = csr_val.size() * sizeof(uint16_t);
        m.n_esc = (int)c;
        total_escapes += (int)c;

        size_t p_base = csr_ptr.size();
        csr_ptr.resize(p_base + (size_t)m.N + 1, 0);
        int cur = 0;
        for (int r = 0; r < m.N; ++r) {
            csr_ptr[p_base + (size_t)r] = cur;
            while (cur < (int)c && tmp_raw[(size_t)cur].row == r) {
                csr_col.push_back(tmp_raw[(size_t)cur].col);
                csr_val.push_back(tmp_raw[(size_t)cur].val_bits);
                ++cur;
            }
        }
        csr_ptr[p_base + (size_t)m.N] = cur;
    }

    cudaFree(d_cnt);
    cudaFree(d_raw);

    if (csr_ptr.empty()) csr_ptr.push_back(0);
    if (csr_col.empty()) csr_col.push_back(0);
    if (csr_val.empty()) csr_val.push_back(0);

    size_t ptr_b = std::max<size_t>(csr_ptr.size() * sizeof(int32_t), 16);
    size_t col_b = std::max<size_t>(csr_col.size() * sizeof(uint16_t), 16);
    size_t val_b = std::max<size_t>(csr_val.size() * sizeof(uint16_t), 16);
    if (cudaMalloc(reinterpret_cast<void**>(&d_esc_ptr), ptr_b) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_esc_col), col_b) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_esc_val), val_b) != cudaSuccess) {
        destroy();
        return false;
    }
    cudaMemcpyAsync(d_esc_ptr, csr_ptr.data(), csr_ptr.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream);
    cudaMemcpyAsync(d_esc_col, csr_col.data(), csr_col.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream);
    cudaMemcpyAsync(d_esc_val, csr_val.data(), csr_val.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream);
    cudaStreamSynchronize(ctx.stream);

    ready = true;
    return true;
}

// =========================================================================
// LEVER 1: Pinned Per-Shape cuBLASLt Autotuner + Persistent Disk Cache
// =========================================================================

// =========================================================================
// FP8 E4M3 tier (sm_89+): registered weights packed once, activations quantized per call
// =========================================================================
static const char* kTfCoreFp8Source = R"CUH(
#include <cuda_fp16.h>
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;

__device__ __forceinline__ uint16_t tfc_f16x2_to_e4m3x2(uint32_t h2) {
#if __CUDA_ARCH__ >= 890
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(h2));
    return out;
#else
    return 0;
#endif
}

__device__ __forceinline__ float tfc_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

extern "C" __global__ void __launch_bounds__(256) tfc_absmax_f16_v4(
    const __half* __restrict__ x, float* __restrict__ amax, int n)
{
    __shared__ float sm[8];
    int tid = (int)threadIdx.x;
    int gid = (int)(blockIdx.x * 256 + tid);
    int stride = (int)(gridDim.x * 256);
    float mx = 0.0f;
    int n8 = n >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    for (int i = gid; i < n8; i += stride) {
        uint4 u = x8[i];
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
        float m0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
        float m1 = fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y)));
        mx = fmaxf(mx, fmaxf(m0, m1));
    }
    mx = tfc_warp_max(mx);
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]);
        atomicMax(reinterpret_cast<int*>(amax), __float_as_int(g));
    }
}

extern "C" __global__ void __launch_bounds__(256) tfc_quant_f16_to_e4m3_v4(
    const __half* __restrict__ src, uint8_t* __restrict__ dst,
    const float* __restrict__ amax_in, float* __restrict__ scale_out, int n, int n_pad)
{
    float am = fmaxf(*amax_in, 1e-6f);
    float inv = 448.0f / am;
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = am / 448.0f;
    int gid = (int)(blockIdx.x * 256 + threadIdx.x);
    int stride = (int)(gridDim.x * 256);
    int n8 = n >> 3;
    int np8 = n_pad >> 3;
    const uint4* s8 = reinterpret_cast<const uint4*>(src);
    uint2* d8 = reinterpret_cast<uint2*>(dst);
    for (int i = gid; i < n8; i += stride) {
        uint4 u = s8[i];
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
        __half2 h0 = __floats2half2_rn(v0.x * inv, v0.y * inv);
        __half2 h1 = __floats2half2_rn(v1.x * inv, v1.y * inv);
        __half2 h2 = __floats2half2_rn(v2.x * inv, v2.y * inv);
        __half2 h3 = __floats2half2_rn(v3.x * inv, v3.y * inv);
        uint16_t e0 = tfc_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h0));
        uint16_t e1 = tfc_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h1));
        uint16_t e2 = tfc_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h2));
        uint16_t e3 = tfc_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h3));
        d8[i] = make_uint2((uint32_t)e0 | ((uint32_t)e1 << 16), (uint32_t)e2 | ((uint32_t)e3 << 16));
    }
    for (int i = n8 + gid; i < np8; i += stride) {
        d8[i] = make_uint2(0u, 0u);
    }
}

extern "C" __global__ void __launch_bounds__(256) tfc_quant_f16_transpose_to_e4m3(
    const __half* __restrict__ src, uint8_t* __restrict__ dst,
    const float* __restrict__ amax_in, float* __restrict__ scale_out, int K, int N)
{
    float am = fmaxf(*amax_in, 1e-6f);
    float inv = 448.0f / am;
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = am / 448.0f;
    // Each thread writes 2 consecutive K elements of row n -> dst[n, k..k+1] via cvt e4m3x2!
    int idx = (int)(blockIdx.x * 256 + threadIdx.x);
    int k2 = K >> 1;
    int total = N * k2;
    if (idx >= total) return;
    int n = idx / k2;
    int k = (idx - n * k2) << 1;
    float v0 = __half2float(src[(size_t)k * N + n]) * inv;
    float v1 = __half2float(src[(size_t)(k + 1) * N + n]) * inv;
    __half2 hs = __floats2half2_rn(v0, v1);
    reinterpret_cast<uint16_t*>(dst)[idx] = tfc_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&hs));
}

extern "C" __global__ void __launch_bounds__(256) tfc_cast_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst, int n)
{
    int i = (int)(blockIdx.x * 256 + threadIdx.x);
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

extern "C" __global__ void __launch_bounds__(256) tfc_add_bias_f32(
    float* __restrict__ y, const float* __restrict__ b, int total, int N)
{
    int i = (int)(blockIdx.x * 256 + threadIdx.x);
    if (i < total) y[i] += b[i % N];
}

extern "C" __global__ void __launch_bounds__(256) tfc_add_bias_f16_to_f32(
    float* __restrict__ y, const __half* __restrict__ b, int total, int N)
{
    int i = (int)(blockIdx.x * 256 + threadIdx.x);
    if (i < total) y[i] += __half2float(b[i % N]);
}

)CUH";

static bool ensure_core_fp8_ready(Context& ctx) {
    if (ctx.fp8_mod) return true;
    if (ctx.fp8_mod_attempted) return false;
    ctx.fp8_mod_attempted = true;
    ctx.fp8_mod = compile_or_load_module(ctx, "tf_core_fp8_sm89_v6", kTfCoreFp8Source, {}, false);
    if (!ctx.fp8_mod) { fprintf(stderr, "[tf_cuda_core] FP8 NVRTC FAIL: %s\n", ctx.last_error.c_str()); return false; }
    ctx.fn_fp8_absmax        = get_kernel(ctx, ctx.fp8_mod, "tfc_absmax_f16_v4");
    ctx.fn_fp8_quant_static   = get_kernel(ctx, ctx.fp8_mod, "tfc_quant_f16_to_e4m3_v4");
    ctx.fn_fp8_quant_static_t = get_kernel(ctx, ctx.fp8_mod, "tfc_quant_f16_transpose_to_e4m3");
    ctx.fn_fp8_cast_bias_f16 = get_kernel(ctx, ctx.fp8_mod, "tfc_cast_f32_to_f16");
    ctx.fn_fp8_add_bias_f32  = get_kernel(ctx, ctx.fp8_mod, "tfc_add_bias_f32");
    ctx.fn_fp8_add_bias_f16_to_f32 = get_kernel(ctx, ctx.fp8_mod, "tfc_add_bias_f16_to_f32");
    const bool ready = ctx.fn_fp8_absmax && ctx.fn_fp8_quant_static && ctx.fn_fp8_quant_static_t &&
                       ctx.fn_fp8_cast_bias_f16 && ctx.fn_fp8_add_bias_f32 && ctx.fn_fp8_add_bias_f16_to_f32 &&
                       cudaMalloc(&ctx.d_fp8_act_scale, 16) == cudaSuccess &&
                       cudaMalloc(&ctx.d_fp8_tmp_amax, 16) == cudaSuccess;
    if (!ready) ctx.fp8_mod = nullptr;  // the module stays loaded, but the tier is off
    return ready;
}

static bool is_static_weight_ptr(const Context& ctx, const void* ptr, size_t bytes) {
    uintptr_t p = (uintptr_t)ptr;
    for (const auto& r : ctx.weight_ranges) {
        if (p >= r.lo && p + bytes <= r.hi) return true;
    }
    return false;
}

bool can_auto_fp8_gemm(
    const Context& ctx,
    int M, int N, int K,
    bool trans_a, bool trans_b,
    cudaDataType_t dtype_a, cudaDataType_t dtype_b, cudaDataType_t dtype_c,
    const void* B, int lda, int ldb, int ldc,
    float beta, cublasLtEpilogue_t epilogue, int batch_count,
    const void* bias, cudaDataType_t bias_dtype)
{
    if (!ctx.fp8_auto_enabled || ctx.sm_arch < 89) return false;
    if (dtype_a != CUDA_R_16F || dtype_b != CUDA_R_16F) return false;
    if (trans_a || batch_count != 1) return false;
    if (epilogue != CUBLASLT_EPILOGUE_DEFAULT &&
        epilogue != CUBLASLT_EPILOGUE_BIAS &&
        epilogue != CUBLASLT_EPILOGUE_GELU_BIAS) return false;
    if (epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
        if (!bias) return false;
        if (bias_dtype == CUDA_R_32F) {
            if (!is_static_weight_ptr(ctx, bias, (size_t)N * 4)) return false;
        } else if (bias_dtype != CUDA_R_16F && bias_dtype != CUDA_R_16BF) {
            return false;
        }
    }
    const int min_m = ctx.arch.fp8_min_m > 0 ? ctx.arch.fp8_min_m : 192;
    const int min_n_f16 = ctx.arch.fp8_min_n > 16 ? ctx.arch.fp8_min_n : 16;
    if (dtype_c == CUDA_R_16F) {
        if (M < min_m || K < 16 || N < min_n_f16 || (K & 15) != 0 || (N & 15) != 0) return false;
    } else if (dtype_c == CUDA_R_32F) {
        // Compute-bound FP8->FP32 threshold with beta == 0.0f guard:
        // - beta == 0.0f protects unnormalized FP32 residual streams (e.g. SAM Proj/FC2 IoU 0.999)
        // - K>=512, N>=256 avoids bandwidth-bound regressions (BiRefNet Stage 0/1 K=192/384)
        //   while accelerating VGGT-1B, Qwen3.5 Vision, DINOv2, RF-DETR, TabICL, ACE-Step, HTDemucs.
        if (beta != 0.0f) return false;
        if (epilogue == CUBLASLT_EPILOGUE_GELU_BIAS) return false;
        if (M < min_m || K < 512 || N < 256 || (K & 15) != 0 || (N & 15) != 0) return false;
        if (!trans_b && K < 768) return false;
    } else {
        return false;
    }
    if (lda != K || ldb != (trans_b ? K : N) || ldc != N) return false;
    const size_t b_bytes = (size_t)N * (size_t)K * 2;
    return is_static_weight_ptr(ctx, B, b_bytes);
}

// =========================================================================
// Shared by the FP8 and INT8 tiers
// =========================================================================
enum class Tier { NotTaken, Done, Failed };

// One row-major product C[M, N] = alpha * A[M, K] @ op(B) + beta * C, as lt_gemm receives it.
struct GemmCall {
    int M, N, K;
    bool trans_b;
    const void *A, *B;
    cudaDataType_t dtype_c;
    void* C;
    float alpha, beta;
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    const void* bias = nullptr;
    cudaDataType_t bias_dtype = CUDA_R_16F;

    size_t c_elem() const { return elem_size_for_dtype(dtype_c); }
    // The tier kernels load and store 16 bytes at a time.
    bool aligned() const { return (((uintptr_t)A | (uintptr_t)B | (uintptr_t)C | (uintptr_t)bias) & 15) == 0; }
};

static int round_up_16(int v) { return (v + 15) & ~15; }

static bool is_capturing(Context& ctx) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(ctx.stream, &status);
    return status != cudaStreamCaptureStatusNone;
}

// Captured graphs hold scratch addresses, also graphs an engine keeps outside ctx, so an outgrown block stays
// allocated until destroy_context. Growing by at least half keeps all of them below twice the final size.
static bool reserve_scratch(Context& ctx, Context::Scratch& s, size_t bytes) {
    if (bytes <= s.bytes) return true;
    if (is_capturing(ctx)) return false;
    const size_t size = std::max(bytes, s.bytes + s.bytes / 2);
    void* p = nullptr;
    if (cudaMalloc(&p, size) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (s.p) ctx.retired_scratch.push_back(s.p);
    s = {p, size};
    return true;
}

// The cached copy for `key`, made by `pack` on first use. Null while capturing or when a step of `pack` failed.
template <class Pack>
static const Context::PackedWeight* packed(Context& ctx, Context::PackedCache& cache, const Context::PackedKey& key,
                                           size_t bytes, size_t scale_bytes, Pack pack) {
    const auto it = cache.find(key);
    if (it != cache.end()) return &it->second;
    if (is_capturing(ctx)) return nullptr;
    Context::PackedWeight w;
    if (cudaMalloc(&w.data, bytes) == cudaSuccess && cudaMalloc(&w.scale, scale_bytes) == cudaSuccess && pack(w))
        return &(cache[key] = w);
    cudaFree(w.data);
    cudaFree(w.scale);
    cudaGetLastError();
    return nullptr;
}

// Times the candidates on tune_stream and returns the fastest, or -1 when nothing could be timed. The output goes to a
// private buffer: the caller's C may hold a residual that beta still needs.
static int fastest_algo(Context& ctx, const CachedGemmPlan& plan, const std::vector<cublasLtMatmulAlgo_t>& pool,
                        int fallback, const void* A, const void* B, size_t c_bytes, const void* one, const void* zero,
                        float& best_ms, float& h0_ms) {
    void* d_c = nullptr;
    if (c_bytes == 0 || cudaMalloc(&d_c, c_bytes) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    cudaMemsetAsync(d_c, 0, c_bytes, ctx.tune_stream);
    // Prior writes to A, B and bias on ctx.stream come first.
    cudaEvent_t sync_ev = nullptr, ev0 = nullptr, ev1 = nullptr;
    cudaEventCreateWithFlags(&sync_ev, cudaEventDisableTiming);
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(sync_ev, ctx.stream);
    cudaStreamWaitEvent(ctx.tune_stream, sync_ev, 0);

    constexpr int warm = 2, reps = 8;
    auto time_cand = [&](const cublasLtMatmulAlgo_t& cand, float& ms) {
        for (int r = -warm; r < reps; ++r) {
            if (r == 0) cudaEventRecord(ev0, ctx.tune_stream);
            if (cublasLtMatmul(ctx.lt_handle, plan.op_desc, one, B, plan.layout_b, A, plan.layout_a, zero,
                               d_c, plan.layout_c, d_c, plan.layout_c, &cand, ctx.lt_workspace,
                               ctx.lt_workspace_bytes, ctx.tune_stream) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        cudaEventRecord(ev1, ctx.tune_stream);
        cudaEventSynchronize(ev1);
        cudaEventElapsedTime(&ms, ev0, ev1);
        ms /= (float)reps;
        return true;
    };

    // Pre-warm boost clocks & L2 state with the fallback before measuring ANY candidate!
    float unused = 0.0f;
    time_cand(pool[fallback], unused);
    int best = fallback;
    best_ms = h0_ms = 1e30f;
    for (int i = 0; i < (int)pool.size(); ++i) {
        float ms = 1e30f;
        if (!time_cand(pool[i], ms)) continue;
        if (i == fallback) h0_ms = ms;
        if (ms < best_ms) {
            best_ms = ms;
            best = i;
        }
    }
    // Interleaved post-verification eliminates clock-ramp/L2-warm bias: the fallback stays unless it loses by >= 3%.
    bool accept = false;
    if (best != fallback && best_ms < h0_ms * 0.97f) {
        float h0_after = h0_ms, best_after = best_ms;
        if (time_cand(pool[fallback], h0_after) && time_cand(pool[best], best_after)) {
            const float h0_ref = std::min(h0_ms, h0_after), best_ref = std::max(best_ms, best_after);
            if (best_ref < h0_ref * 0.97f) {
                h0_ms = h0_ref;
                best_ms = best_ref;
                accept = true;
            }
        }
    }
    if (!accept) {
        best = fallback;
        best_ms = h0_ms;
    }
    cudaStreamSynchronize(ctx.tune_stream);
    cudaEventDestroy(sync_ev);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_c);
    return best;
}

// cuBLASLt on 8-bit operands, C[M, N] = A[M, K] @ B[N, K]^T: FP8 with a scale per operand, or INT8 to INT32.
struct QuantProduct {
    int M, N, K;
    cudaDataType_t elem, out;
    const void *A, *B;
    const float *scale_a = nullptr, *scale_b = nullptr;
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    const void* bias = nullptr;
    cudaDataType_t bias_dtype = CUDA_R_16F;

    bool fp8() const { return elem == CUDA_R_8F_E4M3; }
};

static bool describe_quant_plan(const QuantProduct& q, CachedGemmPlan& p) {
    auto set = [&p](cublasLtMatmulDescAttributes_t what, const auto& value) {
        return cublasLtMatmulDescSetAttribute(p.op_desc, what, &value, sizeof(value)) == CUBLAS_STATUS_SUCCESS;
    };
    const cublasOperation_t left = CUBLAS_OP_T, right = CUBLAS_OP_N;
    const int8_t fast_accumulation = 1;
    return cublasLtMatmulDescCreate(&p.op_desc, q.fp8() ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32I,
                                    q.fp8() ? CUDA_R_32F : CUDA_R_32I) == CUBLAS_STATUS_SUCCESS &&
           set(CUBLASLT_MATMUL_DESC_TRANSA, left) && set(CUBLASLT_MATMUL_DESC_TRANSB, right) &&
           (!q.fp8() || set(CUBLASLT_MATMUL_DESC_FAST_ACCUM, fast_accumulation)) &&
           (!q.bias || (set(CUBLASLT_MATMUL_DESC_EPILOGUE, q.epilogue) &&
                        set(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, q.bias_dtype))) &&
           cublasLtMatrixLayoutCreate(&p.layout_b, q.elem, q.K, q.N, q.K) == CUBLAS_STATUS_SUCCESS &&
           cublasLtMatrixLayoutCreate(&p.layout_a, q.elem, q.K, q.M, q.K) == CUBLAS_STATUS_SUCCESS &&
           cublasLtMatrixLayoutCreate(&p.layout_c, q.out, q.N, q.M, q.N) == CUBLAS_STATUS_SUCCESS;
}

// Plans are cached by shape, the operands of a call are not part of the key.
static bool bind_operands(const QuantProduct& q, CachedGemmPlan& p) {
    auto set = [&p](cublasLtMatmulDescAttributes_t what, const void* ptr) {
        return !ptr || cublasLtMatmulDescSetAttribute(p.op_desc, what, &ptr, sizeof(ptr)) == CUBLAS_STATUS_SUCCESS;
    };
    return set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, q.scale_b) &&
           set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, q.scale_a) && set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, q.bias);
}

static bool choose_quant_algo(Context& ctx, const QuantProduct& q, const GemmKey& key, CachedGemmPlan& p) {
    const bool tune = ctx.autotune_enabled;
    const DiskAlgoKey dkey = make_disk_algo_key(ctx, key);
    const auto known = ctx.disk_algo_cache.find(dkey);
    if (tune && known != ctx.disk_algo_cache.end()) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(ctx.lt_handle, p.op_desc, p.layout_b, p.layout_a, p.layout_c, p.layout_c,
                                    &known->second.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ctx.lt_workspace_bytes) {
            p.algo = known->second.algo;
            return true;
        }
    }
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx.lt_workspace_bytes,
                                         sizeof(ctx.lt_workspace_bytes));
    cublasLtMatmulHeuristicResult_t found[8];
    int returned = 0;
    const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx.lt_handle, p.op_desc, p.layout_b, p.layout_a,
                                                             p.layout_c, p.layout_c, pref, tune ? 8 : 1, found, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    std::vector<cublasLtMatmulAlgo_t> pool;
    for (int i = 0; st == CUBLAS_STATUS_SUCCESS && i < returned; ++i)
        if (found[i].state == CUBLAS_STATUS_SUCCESS && found[i].workspaceSize <= ctx.lt_workspace_bytes)
            pool.push_back(found[i].algo);
    if (pool.empty()) {
        ctx.last_error = "cuBLASLt has no algorithm for this 8-bit product";
        return false;
    }
    int best = -1;
    if (tune && pool.size() > 1 && ctx.tune_stream && !is_capturing(ctx)) {
        const float f_one = 1.0f, f_zero = 0.0f;
        const int32_t i_one = 1, i_zero = 0;
        const size_t c_bytes = (size_t)q.M * (size_t)q.N * elem_size_for_dtype(q.out);
        float best_ms = 0.0f, h0_ms = 0.0f;
        best = fastest_algo(ctx, p, pool, 0, q.A, q.B, c_bytes, q.fp8() ? (const void*)&f_one : &i_one,
                            q.fp8() ? (const void*)&f_zero : &i_zero, best_ms, h0_ms);
        if (best >= 0) {
            ctx.disk_algo_cache[dkey] = DiskAlgoEntry{pool[best], best_ms, h0_ms};
            ctx.disk_algo_dirty = true;
        }
    }
    p.algo = pool[std::max(best, 0)];
    return true;
}

// The plan for q with q's operands bound, or null with ctx.last_error set. Writes no output.
static CachedGemmPlan* quant_plan(Context& ctx, const QuantProduct& q) {
    GemmKey key{};
    key.M = q.M; key.N = q.N; key.K = q.K;
    key.lda = q.K; key.ldb = q.K; key.ldc = q.N;
    key.trans_b = 1;
    key.dtype_a = key.dtype_b = (int)q.elem;
    key.dtype_c = (int)q.out;
    key.epilogue = (int)q.epilogue;
    key.bias_dtype = q.bias ? (int)q.bias_dtype : 0;
    key.pedantic_fp32 = q.fp8() ? 2 : 3;  // the compute type of the 8-bit plans
    key.batch_count = 1;
    const auto it = ctx.gemm_cache.find(key);
    if (it != ctx.gemm_cache.end()) return bind_operands(q, it->second) ? &it->second : nullptr;
    CachedGemmPlan p{};
    if (!describe_quant_plan(q, p) || !bind_operands(q, p) || !choose_quant_algo(ctx, q, key, p)) {
        if (ctx.last_error.empty()) ctx.last_error = "cuBLASLt cannot describe this 8-bit product";
        destroy_gemm_plan(p);
        return nullptr;
    }
    p.valid = true;
    return &(ctx.gemm_cache[key] = p);
}

static bool run_quant_product(Context& ctx, const QuantProduct& q, const void* alpha, const void* beta, void* C) {
    const CachedGemmPlan* p = quant_plan(ctx, q);
    if (!p) return false;
    const cublasStatus_t st = cublasLtMatmul(ctx.lt_handle, p->op_desc, alpha, q.B, p->layout_b, q.A, p->layout_a, beta,
                                             C, p->layout_c, C, p->layout_c, &p->algo, ctx.lt_workspace,
                                             ctx.lt_workspace_bytes, ctx.stream);
    if (st != CUBLAS_STATUS_SUCCESS) ctx.last_error = "8-bit cublasLtMatmul failed: " + cublas_err_str(st);
    return st == CUBLAS_STATUS_SUCCESS;
}

static bool fp8_quantize(Context& ctx, const void* src, void* dst, float* scale, int elems, int padded) {
    const unsigned g_max = std::min(ctx.arch.fp8_absmax_ctas, (unsigned)std::max(1, (elems / 8 + 255) / 256));
    const unsigned g_quant = std::min(ctx.arch.fp8_static_ctas, (unsigned)std::max(1, (padded / 8 + 255) / 256));
    void* a1[] = {&src, &ctx.d_fp8_tmp_amax, &elems};
    void* a2[] = {&src, &dst, &ctx.d_fp8_tmp_amax, &scale, &elems, &padded};
    return cudaMemsetAsync(ctx.d_fp8_tmp_amax, 0, 4, ctx.stream) == cudaSuccess &&
           launch_kernel(ctx, ctx.fn_fp8_absmax, g_max, 1, 1, 256, 1, 1, 0, a1) &&
           launch_kernel(ctx, ctx.fn_fp8_quant_static, g_quant, 1, 1, 256, 1, 1, 0, a2);
}

// B[N, K] (or B[K, N] when trans_b is false) as FP8 rows of K.
static const Context::PackedWeight* fp8_weight(Context& ctx, const void* B, int N, int K, bool trans_b) {
    return packed(ctx, ctx.fp8_weights, {(uintptr_t)B, N, K, trans_b}, (size_t)N * K, 16, [&](Context::PackedWeight& w) {
        int elems = N * K;
        if (trans_b) return fp8_quantize(ctx, B, w.data, w.scale, elems, elems);
        void* a1[] = {&B, &ctx.d_fp8_tmp_amax, &elems};
        void* a2[] = {&B, &w.data, &ctx.d_fp8_tmp_amax, &w.scale, &K, &N};
        return cudaMemsetAsync(ctx.d_fp8_tmp_amax, 0, 4, ctx.stream) == cudaSuccess &&
               launch_kernel(ctx, ctx.fn_fp8_absmax, ctx.arch.fp8_absmax_ctas, 1, 1, 256, 1, 1, 0, a1) &&
               launch_kernel(ctx, ctx.fn_fp8_quant_static_t, (unsigned)((elems / 2 + 255) / 256), 1, 1, 256, 1, 1, 0, a2);
    });
}

// cuBLASLt takes no FP32 bias with FP16 output.
static const void* fp8_bias_f16(Context& ctx, const void* bias, int N) {
    const auto* w = packed(ctx, ctx.fp8_biases, {(uintptr_t)bias, N, 0, false}, (size_t)N * 2, 1, [&](Context::PackedWeight& w) {
        void* a[] = {&bias, &w.data, &N};
        return launch_kernel(ctx, ctx.fn_fp8_cast_bias_f16, (unsigned)((N + 255) / 256), 1, 1, 256, 1, 1, 0, a);
    });
    return w ? w->data : nullptr;
}

// L2-resident M-chunking for high-batch FP8:
// Prevents 2-pass quantization + FP8 GEMM from thrashing L2 into double DRAM reads when
// A_f16 (2*M*K) + A_e4m3 (1*M*K) > 80% of L2, and avoids cuBLASLt's M>=16384 heuristic cliff!
static int fp8_chunk_rows(const Context& ctx, int M, int K) {
    if (M < 4096) return M;
    const size_t l2 = (ctx.l2_bytes >= (8 << 20)) ? (size_t)ctx.l2_bytes : (32ULL << 20);
    const size_t budget = (l2 * 8ULL) / 10ULL;
    if (3ULL * (size_t)M * (size_t)K <= budget && M < 16384) return M;
    int rows = 8192;
    while (rows > 2048 && 3ULL * (size_t)rows * (size_t)K > budget) rows >>= 1;
    return std::min(rows, M);
}

struct Chunks { int rows, tail; };

static Chunks fp8_chunks(const Context& ctx, int M, int K) {
    const int rows = fp8_chunk_rows(ctx, M, K);
    return {rows, M % rows ? M % rows : rows};
}

// Room for one chunk of activations, and for the output of a tail that is not a multiple of 16 rows.
static bool fp8_scratch(Context& ctx, Chunks c, int N, int K, size_t c_elem) {
    return reserve_scratch(ctx, ctx.fp8_act, (size_t)round_up_16(c.rows) * (size_t)K) &&
           ((c.tail & 15) == 0 ||
            reserve_scratch(ctx, ctx.fp8_c_pad, (size_t)round_up_16(c.tail) * (size_t)N * c_elem));
}

static Tier fp8_gemm(Context& ctx, const GemmCall& c) {
    if (!c.aligned()) return Tier::NotTaken;
    if (!ctx.fp8_mod && (is_capturing(ctx) || !ensure_core_fp8_ready(ctx))) return Tier::NotTaken;
    const auto [chunk, tail] = fp8_chunks(ctx, c.M, c.K);
    const auto* w = fp8_weight(ctx, c.B, c.N, c.K, c.trans_b);
    if (!w || !fp8_scratch(ctx, {chunk, tail}, c.N, c.K, c.c_elem())) return Tier::NotTaken;

    QuantProduct q{round_up_16(chunk), c.N, c.K, CUDA_R_8F_E4M3, c.dtype_c, ctx.fp8_act.p, w->data,
                   ctx.d_fp8_act_scale, w->scale};
    // cuBLASLt sm_89 FP8 rejects CUDA_R_32F output + EPILOGUE_BIAS, so a kernel adds the bias afterwards.
    const bool bias_after = c.bias && c.dtype_c == CUDA_R_32F && c.epilogue == CUBLASLT_EPILOGUE_BIAS;
    if (c.bias && !bias_after) {
        q.epilogue = c.epilogue;
        q.bias = c.bias;
        q.bias_dtype = c.bias_dtype;
        if (c.bias_dtype == CUDA_R_32F) {
            q.bias = fp8_bias_f16(ctx, c.bias, c.N);
            q.bias_dtype = CUDA_R_16F;
            if (!q.bias) return Tier::NotTaken;
        }
    }
    // Both plans exist before the first write to C: from then on a fallback would apply the residual twice.
    if (!quant_plan(ctx, q)) return Tier::NotTaken;
    q.M = round_up_16(tail);
    if (!quant_plan(ctx, q)) return Tier::NotTaken;

    const size_t row_bytes = (size_t)c.N * c.c_elem();
    for (int m0 = 0; m0 < c.M; m0 += chunk) {
        const int rows = std::min(chunk, c.M - m0);
        const size_t bytes = (size_t)rows * row_bytes;
        q.M = round_up_16(rows);
        const void* a = static_cast<const uint8_t*>(c.A) + (size_t)m0 * (size_t)c.K * 2;
        void* out = static_cast<uint8_t*>(c.C) + (size_t)m0 * row_bytes;
        void* target = rows == q.M ? out : ctx.fp8_c_pad.p;
        const bool ok =
            fp8_quantize(ctx, a, ctx.fp8_act.p, ctx.d_fp8_act_scale, rows * c.K, q.M * c.K) &&
            (target == out || c.beta == 0.0f ||
             cudaMemcpyAsync(target, out, bytes, cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess) &&
            run_quant_product(ctx, q, &c.alpha, &c.beta, target) &&
            (target == out || cudaMemcpyAsync(out, target, bytes, cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess);
        if (!ok) return m0 == 0 ? Tier::NotTaken : Tier::Failed;
    }
    if (bias_after) {
        int total = c.M * c.N, cols = c.N;
        void* a[] = {const_cast<void**>(&c.C), const_cast<const void**>(&c.bias), &total, &cols};
        const CUfunction add = c.bias_dtype == CUDA_R_32F ? ctx.fn_fp8_add_bias_f32 : ctx.fn_fp8_add_bias_f16_to_f32;
        if (!launch_kernel(ctx, add, (unsigned)((total + 255) / 256), 1, 1, 256, 1, 1, 0, a)) return Tier::Failed;
    }
    ++ctx.fp8_gemm_calls;
    return Tier::Done;
}

static bool fp8_takes(const Context& ctx, int M, int N, int K, const void* B) {
    return ctx.arch.has_fp8 && M > 0 && N >= 16 && K >= 16 && ((N | K) & 15) == 0 &&
           is_static_weight_ptr(ctx, B, (size_t)N * (size_t)K * 2);
}

bool prepare_fp8(Context& ctx, int M, int N, int K, const void* B) {
    return fp8_takes(ctx, M, N, K, B) && ensure_core_fp8_ready(ctx) && fp8_weight(ctx, B, N, K, true) &&
           fp8_scratch(ctx, fp8_chunks(ctx, M, K), N, K, sizeof(float));
}

bool lt_gemm_nt_fp8(Context& ctx, int M, int N, int K, const void* A, const void* B, cudaDataType_t dtype_c, void* C,
                    float alpha, float beta) {
    ProductOutcome outcome(ctx);
    if (fp8_takes(ctx, M, N, K, B)) {
        const Tier t = fp8_gemm(ctx, {M, N, K, true, A, B, dtype_c, C, alpha, beta});
        if (t != Tier::NotTaken) return outcome.done(t == Tier::Done);
        ++ctx.fp8_gemm_fallbacks;
    }
    return outcome.done(lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, B, dtype_c, C, alpha, beta));
}

// =========================================================================
// Universal sm_75+ Auto-W8A8 INT8 Tensor Core Engine (Per-Ch W8 + Per-Tok A8)
// =========================================================================
static const char* kTfCoreInt8Source = R"CUH(
#include <cuda_fp16.h>
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;

__device__ __forceinline__ float tfi8_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

__device__ __forceinline__ uint32_t tfi8_pack4(float v0, float v1, float v2, float v3, float inv) {
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    return ((uint32_t)(q0 & 0xFF)) |
           (((uint32_t)(q1 & 0xFF)) << 8) |
           (((uint32_t)(q2 & 0xFF)) << 16) |
           (((uint32_t)(q3 & 0xFF)) << 24);
}

__device__ __forceinline__ uint2 tfi8_quant_u4(uint4 u, float inv) {
    float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    return make_uint2(
        tfi8_pack4(v0.x, v0.y, v1.x, v1.y, inv),
        tfi8_pack4(v2.x, v2.y, v3.x, v3.y, inv));
}

__device__ __forceinline__ float tfi8_u4_amax(uint4 u) {
    float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    float m0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
    float m1 = fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y)));
    return fmaxf(m0, m1);
}

// Single-pass in-register row-wise FP16 -> INT8 quantizer (zero double DRAM reads for K <= 4096!)
// Grid: (rows_pad, 1, 1), Block: (256, 1, 1). Works for both A[M, K] and W[N, K].
extern "C" __global__ void __launch_bounds__(256) tfc_i8_quant_row_f16_v4(
    const __half* __restrict__ src, int8_t* __restrict__ dst,
    float* __restrict__ row_scales, int rows, int K)
{
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int k8 = K >> 3;
    uint2* d8 = reinterpret_cast<uint2*>(dst + (size_t)row * (size_t)K);
    if (row >= rows) {
        for (int i = tid; i < k8; i += 256) d8[i] = make_uint2(0u, 0u);
        if (tid == 0) row_scales[row] = 0.0f;
        return;
    }

    __shared__ float sm[8];
    __shared__ float s_inv;
    const uint4* s8 = reinterpret_cast<const uint4*>(src + (size_t)row * (size_t)K);

    float mx = 0.0f;
    if (k8 <= 512) {
        // Fast single-pass register path: up to K=4096 held completely in 2 uint4 registers/thread!
        uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
        if (tid < k8) {
            r0 = s8[tid];
            mx = fmaxf(mx, tfi8_u4_amax(r0));
        }
        if (tid + 256 < k8) {
            r1 = s8[tid + 256];
            mx = fmaxf(mx, tfi8_u4_amax(r1));
        }
        mx = tfi8_warp_max(mx);
        if ((tid & 31) == 0) sm[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0) {
            float g = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]);
            g = fmaxf(g, 1e-6f);
            row_scales[row] = g * (1.0f / 127.0f);
            s_inv = 127.0f / g;
        }
        __syncthreads();
        float inv = s_inv;
        if (tid < k8) d8[tid] = tfi8_quant_u4(r0, inv);
        if (tid + 256 < k8) d8[tid + 256] = tfi8_quant_u4(r1, inv);
    } else {
        for (int i = tid; i < k8; i += 256) mx = fmaxf(mx, tfi8_u4_amax(s8[i]));
        mx = tfi8_warp_max(mx);
        if ((tid & 31) == 0) sm[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0) {
            float g = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]);
            g = fmaxf(g, 1e-6f);
            row_scales[row] = g * (1.0f / 127.0f);
            s_inv = 127.0f / g;
        }
        __syncthreads();
        float inv = s_inv;
        for (int i = tid; i < k8; i += 256) d8[i] = tfi8_quant_u4(s8[i], inv);
    }
}

// One-time static weight transpose+quant: src[K, N] FP16 -> dst[N, K] INT8 + w_scales[N]
extern "C" __global__ void __launch_bounds__(256) tfc_i8_quant_w_nn_f16(
    const __half* __restrict__ src, int8_t* __restrict__ dst,
    float* __restrict__ w_scales, int K, int N)
{
    int n = (int)blockIdx.x;
    if (n >= N) return;
    int tid = (int)threadIdx.x;
    __shared__ float sm[8];
    __shared__ float s_inv;
    float mx = 0.0f;
    for (int k = tid; k < K; k += 256) mx = fmaxf(mx, fabsf(__half2float(src[(size_t)k * (size_t)N + n])));
    mx = tfi8_warp_max(mx);
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]);
        g = fmaxf(g, 1e-6f);
        w_scales[n] = g * (1.0f / 127.0f);
        s_inv = 127.0f / g;
    }
    __syncthreads();
    float inv = s_inv;
    int8_t* drow = dst + (size_t)n * (size_t)K;
    for (int k = tid; k < K; k += 256) {
        int q = max(-127, min(127, __float2int_rn(__half2float(src[(size_t)k * (size_t)N + n]) * inv)));
        drow[k] = (int8_t)q;
    }
}

__device__ __forceinline__ float tfi8_gelu_tanh(float x) {
    float z = 0.7978845608f * (x + 0.044715f * x * x * x);
#if __CUDA_ARCH__ >= 750
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(z));
    return 0.5f * x * (1.0f + t);
#else
    return 0.5f * x * (1.0f + tanhf(z));
#endif
}

// Vectorized INT32 -> FP16 fused dequant (+ optional bias + optional GELU + optional beta residual)
// Grid: ((N/4 + 255)/256, M, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) tfc_i8_dequant_f16(
    const int32_t* __restrict__ acc, const float* __restrict__ a_scale,
    const float* __restrict__ w_scale, const void* __restrict__ bias,
    __half* __restrict__ dst, int M, int N,
    float alpha, float beta, int bias_mode, int gelu_mode)
{
    int m = (int)blockIdx.y;
    int n4 = (int)(blockIdx.x * 256 + threadIdx.x);
    int N4 = N >> 2;
    if (m >= M || n4 >= N4) return;

    int4 q = reinterpret_cast<const int4*>(acc + (size_t)m * (size_t)N)[n4];
    float4 ws = reinterpret_cast<const float4*>(w_scale)[n4];
    float asc = a_scale[m] * alpha;

    float v0 = (float)q.x * asc * ws.x;
    float v1 = (float)q.y * asc * ws.y;
    float v2 = (float)q.z * asc * ws.z;
    float v3 = (float)q.w * asc * ws.w;

    if (bias_mode == 1) {
        uint2 b4 = reinterpret_cast<const uint2*>(bias)[n4];
        float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&b4.x));
        float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&b4.y));
        v0 += b0.x; v1 += b0.y; v2 += b1.x; v3 += b1.y;
    } else if (bias_mode == 2) {
        float4 b4 = reinterpret_cast<const float4*>(bias)[n4];
        v0 += b4.x; v1 += b4.y; v2 += b4.z; v3 += b4.w;
    }

    if (gelu_mode == 1) {
        v0 = tfi8_gelu_tanh(v0);
        v1 = tfi8_gelu_tanh(v1);
        v2 = tfi8_gelu_tanh(v2);
        v3 = tfi8_gelu_tanh(v3);
    }

    uint2* out4 = reinterpret_cast<uint2*>(dst + (size_t)m * (size_t)N);
    if (beta != 0.0f) {
        uint2 prev = out4[n4];
        float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&prev.x));
        float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&prev.y));
        v0 += beta * p0.x; v1 += beta * p0.y; v2 += beta * p1.x; v3 += beta * p1.y;
    }
    __half2 h0 = __floats2half2_rn(v0, v1);
    __half2 h1 = __floats2half2_rn(v2, v3);
    out4[n4] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}

// Vectorized INT32 -> FP32 fused dequant (+ optional bias + optional GELU + optional beta residual)
extern "C" __global__ void __launch_bounds__(256) tfc_i8_dequant_f32(
    const int32_t* __restrict__ acc, const float* __restrict__ a_scale,
    const float* __restrict__ w_scale, const void* __restrict__ bias,
    float* __restrict__ dst, int M, int N,
    float alpha, float beta, int bias_mode, int gelu_mode)
{
    int m = (int)blockIdx.y;
    int n4 = (int)(blockIdx.x * 256 + threadIdx.x);
    int N4 = N >> 2;
    if (m >= M || n4 >= N4) return;

    int4 q = reinterpret_cast<const int4*>(acc + (size_t)m * (size_t)N)[n4];
    float4 ws = reinterpret_cast<const float4*>(w_scale)[n4];
    float asc = a_scale[m] * alpha;

    float v0 = (float)q.x * asc * ws.x;
    float v1 = (float)q.y * asc * ws.y;
    float v2 = (float)q.z * asc * ws.z;
    float v3 = (float)q.w * asc * ws.w;

    if (bias_mode == 1) {
        uint2 b4 = reinterpret_cast<const uint2*>(bias)[n4];
        float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&b4.x));
        float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&b4.y));
        v0 += b0.x; v1 += b0.y; v2 += b1.x; v3 += b1.y;
    } else if (bias_mode == 2) {
        float4 b4 = reinterpret_cast<const float4*>(bias)[n4];
        v0 += b4.x; v1 += b4.y; v2 += b4.z; v3 += b4.w;
    }

    if (gelu_mode == 1) {
        v0 = tfi8_gelu_tanh(v0);
        v1 = tfi8_gelu_tanh(v1);
        v2 = tfi8_gelu_tanh(v2);
        v3 = tfi8_gelu_tanh(v3);
    }

    float4* out4 = reinterpret_cast<float4*>(dst + (size_t)m * (size_t)N);
    if (beta != 0.0f) {
        float4 prev = out4[n4];
        v0 += beta * prev.x; v1 += beta * prev.y; v2 += beta * prev.z; v3 += beta * prev.w;
    }
    out4[n4] = make_float4(v0, v1, v2, v3);
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t tfi8_smem_u32(const void* ptr) {
    uint32_t addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ void tfi8_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = tfi8_smem_u32(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
}

__device__ __forceinline__ void tfi8_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    uint32_t addr = tfi8_smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void tfi8_mma_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Fused W8A8 INT8 Tensor Core GEMM (sm_80+, 128x128x64, 3-stage cp.async, 1-sync/iter)
// Zero INT32 DRAM round-trip: dequantizes (a_scale[m]*w_scale[n]) + bias + GELU directly in registers!
template <bool OUT_F32>
__device__ __forceinline__ void tfc_w8a8_mma_gemm_impl(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    const void* __restrict__ bias,
    void* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta, int bias_mode, int gelu_mode)
{
    const int grid_m = (M + 127) >> 7;
    const int grid_n = (N + 127) >> 7;
    const int group_m = 8;
    const int blocks_per_group = group_m * grid_n;
    const int bid = (int)blockIdx.x;
    const int group_id = bid / blocks_per_group;
    const int first_m = group_id * group_m;
    const int cur_group_m = min(grid_m - first_m, group_m);
    const int in_group = bid - group_id * blocks_per_group;
    const int bm = first_m + (in_group % cur_group_m);
    const int bn = in_group / cur_group_m;
    const int m0 = bm * 128;
    const int n0 = bn * 128;
    if (m0 >= M || n0 >= N) return;

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp_id >> 2) * 64;
    const int wn = (warp_id & 3) * 32;

    extern __shared__ uint8_t smem[];
    uint8_t* sA_base = smem;
    uint8_t* sB_base = smem + 3 * 8192;

    const int ld_col16 = tid & 3;
    const int ld_row0  = tid >> 2;
    const int ld_row1  = ld_row0 + 64;
    const int sa_off0  = ld_row0 * 64 + ((ld_col16 ^ (ld_row0 & 3)) << 4);
    const int sa_off1  = ld_row1 * 64 + ((ld_col16 ^ (ld_row1 & 3)) << 4);

    const bool a_v0 = (m0 + ld_row0) < M;
    const bool a_v1 = (m0 + ld_row1) < M;
    const bool b_v0 = (n0 + ld_row0) < N;
    const bool b_v1 = (n0 + ld_row1) < N;

    const int8_t* gA0 = A + (size_t)min(m0 + ld_row0, M - 1) * (size_t)K + ld_col16 * 16;
    const int8_t* gA1 = A + (size_t)min(m0 + ld_row1, M - 1) * (size_t)K + ld_col16 * 16;
    const int8_t* gB0 = W + (size_t)min(n0 + ld_row0, N - 1) * (size_t)K + ld_col16 * 16;
    const int8_t* gB1 = W + (size_t)min(n0 + ld_row1, N - 1) * (size_t)K + ld_col16 * 16;

    const int num_k = K >> 6;
    const int a_ld_row = lane & 15;
    const int a_ld_c16 = lane >> 4;
    const int b_ld_row = ((lane >> 4) * 8) + (lane & 7);
    const int b_ld_c16 = (lane >> 3) & 1;

    int32_t acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    auto issue_stage = [&](int kt, int stg) {
        uint8_t* sA = sA_base + stg * 8192;
        uint8_t* sB = sB_base + stg * 8192;
        size_t koff = (size_t)kt * 64;
        if (a_v0) tfi8_cp_async_16(sA + sa_off0, gA0 + koff);
        if (a_v1) tfi8_cp_async_16(sA + sa_off1, gA1 + koff);
        if (b_v0) tfi8_cp_async_16(sB + sa_off0, gB0 + koff);
        if (b_v1) tfi8_cp_async_16(sB + sa_off1, gB1 + koff);
        asm volatile("cp.async.commit_group;\n");
    };

    if (num_k > 0) issue_stage(0, 0);
    if (num_k > 1) issue_stage(1, 1);
    if (num_k > 1) asm volatile("cp.async.wait_group 1;\n");
    else asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    int cur_stg = 0, wr_stg = 2;
    for (int kt = 0; kt < num_k; ++kt) {
        if (kt + 2 < num_k) issue_stage(kt + 2, wr_stg);
        const uint8_t* sA = sA_base + cur_stg * 8192;
        const uint8_t* sB = sB_base + cur_stg * 8192;

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t a_reg[4][4];
            uint32_t b_reg[4][2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r = wm + mi * 16 + a_ld_row;
                int c = ((kh * 2 + a_ld_c16) ^ (r & 3)) << 4;
                tfi8_ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], sA + r * 64 + c);
            }
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                int r = wn + nj2 * 16 + b_ld_row;
                int c = ((kh * 2 + b_ld_c16) ^ (r & 3)) << 4;
                tfi8_ldmatrix_x4(b_reg[nj2 * 2][0], b_reg[nj2 * 2][1],
                                 b_reg[nj2 * 2 + 1][0], b_reg[nj2 * 2 + 1][1], sB + r * 64 + c);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    tfi8_mma_m16n8k32(
                        acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b_reg[nj][0], b_reg[nj][1]);
                }
            }
        }
        if (kt + 2 < num_k) asm volatile("cp.async.wait_group 1;\n");
        else if (kt + 1 < num_k) asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        cur_stg = (cur_stg == 2) ? 0 : (cur_stg + 1);
        wr_stg  = (wr_stg == 2)  ? 0 : (wr_stg + 1);
    }

    const int r_off = lane >> 2;
    const int c_off = (lane & 3) * 2;
    if (!OUT_F32 && beta == 0.0f && (n0 + 128) <= N && (m0 + 128) <= M) {
        // Coalesced 128-byte uint4 smem-staged FP16 epilogue (eliminates 4-byte scattered store amplification!)
        // Reuses the 49152B dynamic smem: 128 rows x 136 halfs (stride 136 = +8 padding -> 0 bank conflicts) = 34816B!
        __syncthreads();
        __half* sC = reinterpret_cast<__half*>(smem);
        constexpr int SC_STRIDE = 136;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int col = n0 + wn + nj * 8 + c_off;
            float ws0 = w_scale[col];
            float ws1 = w_scale[col + 1];
            float bs0 = 0.0f, bs1 = 0.0f;
            if (bias_mode == 1) {
                __half2 bh = *reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(bias) + col);
                float2 bf = __half22float2(bh);
                bs0 = bf.x; bs1 = bf.y;
            } else if (bias_mode == 2) {
                const float* bp = reinterpret_cast<const float*>(bias);
                bs0 = bp[col]; bs1 = bp[col + 1];
            }
            int scol = wn + nj * 8 + c_off;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int srow0 = wm + mi * 16 + r_off;
                int srow1 = srow0 + 8;
                float asc0 = a_scale[m0 + srow0] * alpha;
                float v0 = (float)acc[mi][nj][0] * asc0 * ws0 + bs0;
                float v1 = (float)acc[mi][nj][1] * asc0 * ws1 + bs1;
                if (gelu_mode == 1) { v0 = tfi8_gelu_tanh(v0); v1 = tfi8_gelu_tanh(v1); }
                *reinterpret_cast<__half2*>(sC + srow0 * SC_STRIDE + scol) = __floats2half2_rn(v0, v1);

                float asc1 = a_scale[m0 + srow1] * alpha;
                float u0 = (float)acc[mi][nj][2] * asc1 * ws0 + bs0;
                float u1 = (float)acc[mi][nj][3] * asc1 * ws1 + bs1;
                if (gelu_mode == 1) { u0 = tfi8_gelu_tanh(u0); u1 = tfi8_gelu_tanh(u1); }
                *reinterpret_cast<__half2*>(sC + srow1 * SC_STRIDE + scol) = __floats2half2_rn(u0, u1);
            }
        }
        __syncthreads();
        // 256 threads x 8 uint4 stores (8 halfs each) = 16384 halfs = full 128x128 tile in 100% coalesced 128B sectors!
        const int st_c8 = tid & 15;     // 0..15 -> 16 * 8 = 128 halfs per row (16 threads = 256B = 2 full 128B lines!)
        const int st_r0 = tid >> 4;     // 0..15
        __half* gC_base = reinterpret_cast<__half*>(C);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int sr = st_r0 + s * 16;
            uint4 v = *reinterpret_cast<const uint4*>(sC + sr * SC_STRIDE + st_c8 * 8);
            *reinterpret_cast<uint4*>(gC_base + (size_t)(m0 + sr) * (size_t)N + n0 + st_c8 * 8) = v;
        }
        return;
    }

    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        int col = n0 + wn + nj * 8 + c_off;
        if (col + 1 >= N) continue;
        float ws0 = w_scale[col];
        float ws1 = w_scale[col + 1];
        float bs0 = 0.0f, bs1 = 0.0f;
        if (bias_mode == 1) {
            __half2 bh = *reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(bias) + col);
            float2 bf = __half22float2(bh);
            bs0 = bf.x; bs1 = bf.y;
        } else if (bias_mode == 2) {
            const float* bp = reinterpret_cast<const float*>(bias);
            bs0 = bp[col]; bs1 = bp[col + 1];
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int row0 = m0 + wm + mi * 16 + r_off;
            int row1 = row0 + 8;
            if (row0 < M) {
                float asc = a_scale[row0] * alpha;
                float v0 = (float)acc[mi][nj][0] * asc * ws0 + bs0;
                float v1 = (float)acc[mi][nj][1] * asc * ws1 + bs1;
                if (gelu_mode == 1) { v0 = tfi8_gelu_tanh(v0); v1 = tfi8_gelu_tanh(v1); }
                if (OUT_F32) {
                    float2* dst = reinterpret_cast<float2*>(reinterpret_cast<float*>(C) + (size_t)row0 * N + col);
                    if (beta != 0.0f) { float2 pv = *dst; v0 += beta * pv.x; v1 += beta * pv.y; }
                    *dst = make_float2(v0, v1);
                } else {
                    __half2* dst = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(C) + (size_t)row0 * N + col);
                    if (beta != 0.0f) { float2 pv = __half22float2(*dst); v0 += beta * pv.x; v1 += beta * pv.y; }
                    *dst = __floats2half2_rn(v0, v1);
                }
            }
            if (row1 < M) {
                float asc = a_scale[row1] * alpha;
                float v0 = (float)acc[mi][nj][2] * asc * ws0 + bs0;
                float v1 = (float)acc[mi][nj][3] * asc * ws1 + bs1;
                if (gelu_mode == 1) { v0 = tfi8_gelu_tanh(v0); v1 = tfi8_gelu_tanh(v1); }
                if (OUT_F32) {
                    float2* dst = reinterpret_cast<float2*>(reinterpret_cast<float*>(C) + (size_t)row1 * N + col);
                    if (beta != 0.0f) { float2 pv = *dst; v0 += beta * pv.x; v1 += beta * pv.y; }
                    *dst = make_float2(v0, v1);
                } else {
                    __half2* dst = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(C) + (size_t)row1 * N + col);
                    if (beta != 0.0f) { float2 pv = __half22float2(*dst); v0 += beta * pv.x; v1 += beta * pv.y; }
                    *dst = __floats2half2_rn(v0, v1);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tfc_w8a8_mma_gemm_f16(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ a_scale, const float* __restrict__ w_scale,
    const void* __restrict__ bias, void* __restrict__ C,
    int M, int N, int K, float alpha, float beta, int bias_mode, int gelu_mode)
{
    tfc_w8a8_mma_gemm_impl<false>(A, W, a_scale, w_scale, bias, C, M, N, K, alpha, beta, bias_mode, gelu_mode);
}

extern "C" __global__ void __launch_bounds__(256, 2) tfc_w8a8_mma_gemm_f32(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ a_scale, const float* __restrict__ w_scale,
    const void* __restrict__ bias, void* __restrict__ C,
    int M, int N, int K, float alpha, float beta, int bias_mode, int gelu_mode)
{
    tfc_w8a8_mma_gemm_impl<true>(A, W, a_scale, w_scale, bias, C, M, N, K, alpha, beta, bias_mode, gelu_mode);
}
#endif
)CUH";

static bool ensure_core_int8_ready(Context& ctx) {
    if (ctx.i8_mod) return true;
    if (ctx.i8_mod_attempted) return false;
    ctx.i8_mod_attempted = true;
    ctx.i8_mod = compile_or_load_module(ctx, "tf_core_int8_v2", kTfCoreInt8Source, {}, true);
    if (!ctx.i8_mod) { fprintf(stderr, "[tf_cuda_core] INT8 NVRTC FAIL: %s\n", ctx.last_error.c_str()); return false; }
    ctx.fn_i8_quant_w_nt    = get_kernel(ctx, ctx.i8_mod, "tfc_i8_quant_row_f16_v4");
    ctx.fn_i8_quant_w_nn    = get_kernel(ctx, ctx.i8_mod, "tfc_i8_quant_w_nn_f16");
    ctx.fn_i8_quant_act_row = ctx.fn_i8_quant_w_nt;
    ctx.fn_i8_dequant_f16   = get_kernel(ctx, ctx.i8_mod, "tfc_i8_dequant_f16");
    ctx.fn_i8_dequant_f32   = get_kernel(ctx, ctx.i8_mod, "tfc_i8_dequant_f32");
    if (ctx.sm_arch >= 80) {
        ctx.fn_i8_mma_gemm_f16 = get_kernel(ctx, ctx.i8_mod, "tfc_w8a8_mma_gemm_f16");
        ctx.fn_i8_mma_gemm_f32 = get_kernel(ctx, ctx.i8_mod, "tfc_w8a8_mma_gemm_f32");
        if (ctx.fn_i8_mma_gemm_f16) set_kernel_max_smem(ctx, ctx.fn_i8_mma_gemm_f16, 49152);
        if (ctx.fn_i8_mma_gemm_f32) set_kernel_max_smem(ctx, ctx.fn_i8_mma_gemm_f32, 49152);
    }
    return ctx.fn_i8_quant_w_nt && ctx.fn_i8_quant_w_nn && ctx.fn_i8_dequant_f16 && ctx.fn_i8_dequant_f32;
}

static bool can_auto_int8_gemm(
    const Context& ctx,
    int M, int N, int K,
    bool trans_a, bool trans_b,
    cudaDataType_t dtype_a, cudaDataType_t dtype_b, cudaDataType_t dtype_c,
    const void* B, int lda, int ldb, int ldc,
    float beta, cublasLtEpilogue_t epilogue, int batch_count,
    const void* bias, cudaDataType_t bias_dtype)
{
    if (!ctx.int8_auto_enabled || ctx.sm_arch < 75) return false;
    if (dtype_a != CUDA_R_16F || dtype_b != CUDA_R_16F) return false;
    if (dtype_c != CUDA_R_16F && dtype_c != CUDA_R_32F) return false;
    if (trans_a || batch_count != 1) return false;
    if (epilogue != CUBLASLT_EPILOGUE_DEFAULT &&
        epilogue != CUBLASLT_EPILOGUE_BIAS &&
        epilogue != CUBLASLT_EPILOGUE_GELU_BIAS) return false;
    if (epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
        if (!bias || (bias_dtype != CUDA_R_16F && bias_dtype != CUDA_R_32F)) return false;
    }
    if (dtype_c == CUDA_R_32F && beta != 0.0f) return false;
    // On sm_80+, fused mma.sync.m16n8k32->FP16/FP32 eliminates INT32 DRAM buffer and wins cleanly when K>=768, N>=768, M>=1024.
    // On sm_75 (T4), I8->I32+dequant only wins when K >= 2*N (e.g. FC2 K=3072, N=768) to avoid I32 output BW tax.
    if (ctx.sm_arch < 80 && K < 2 * N) return false;
    if (M < 1024 || K < 768 || N < 768 || (K & 15) != 0 || (N & 15) != 0) return false;
    if (lda != K || ldb != (trans_b ? K : N) || ldc != N) return false;
    const size_t b_bytes = (size_t)N * (size_t)K * 2;
    return is_static_weight_ptr(ctx, B, b_bytes);
}

// W[N, K] (or W[K, N] when trans_b is false) as INT8 rows of K with one scale per row.
static const Context::PackedWeight* int8_weight(Context& ctx, const void* B, int N, int K, bool trans_b) {
    return packed(ctx, ctx.i8_weights, {(uintptr_t)B, N, K, trans_b}, (size_t)N * K, (size_t)N * sizeof(float),
                  [&](Context::PackedWeight& w) {
        void* rows[] = {&B, &w.data, &w.scale, &N, &K};
        void* columns[] = {&B, &w.data, &w.scale, &K, &N};
        return launch_kernel(ctx, trans_b ? ctx.fn_i8_quant_w_nt : ctx.fn_i8_quant_w_nn, (unsigned)N, 1, 1, 256, 1, 1, 0,
                             trans_b ? rows : columns);
    });
}

// The fused MMA kernel re-reads the weights per chunk, so only its activation buffer is capped (<= 96 MB). The INT32
// path of sm_75 keeps its output buffer inside L2.
static int int8_chunk_rows(const Context& ctx, int M, int N, bool fused) {
    if (fused) return std::min(M, 32768);
    if (M <= 4096) return M;
    const size_t l2 = (ctx.l2_bytes >= (8 << 20)) ? (size_t)ctx.l2_bytes : (24ULL << 20);
    const size_t budget = std::max<size_t>((24ULL << 20), (l2 * 7ULL) / 10ULL);
    int rows = 8192;
    while (rows > 2048 && (size_t)rows * (size_t)N * 4ULL > budget) rows >>= 1;
    return std::min(rows, M);
}

static Tier int8_gemm(Context& ctx, const GemmCall& c) {
    if (!c.aligned()) return Tier::NotTaken;
    if (!ctx.i8_mod && (is_capturing(ctx) || !ensure_core_int8_ready(ctx))) return Tier::NotTaken;
    const bool f32 = c.dtype_c == CUDA_R_32F;
    const CUfunction fn_fused = f32 ? ctx.fn_i8_mma_gemm_f32 : ctx.fn_i8_mma_gemm_f16;
    const CUfunction fn_dequant = f32 ? ctx.fn_i8_dequant_f32 : ctx.fn_i8_dequant_f16;
    const bool fused = (c.K & 63) == 0 && fn_fused != nullptr;
    const int chunk = int8_chunk_rows(ctx, c.M, c.N, fused);
    const int tail = c.M % chunk ? c.M % chunk : chunk;
    const size_t padded = (size_t)round_up_16(chunk);
    const auto* w = int8_weight(ctx, c.B, c.N, c.K, c.trans_b);
    if (!w || !reserve_scratch(ctx, ctx.i8_act, padded * (size_t)c.K) ||
        !reserve_scratch(ctx, ctx.i8_act_scale, padded * sizeof(float)))
        return Tier::NotTaken;
    QuantProduct q{(int)padded, c.N, c.K, CUDA_R_8I, CUDA_R_32I, ctx.i8_act.p, w->data};
    if (!fused) {
        if (!reserve_scratch(ctx, ctx.i8_c_i32, padded * (size_t)c.N * sizeof(int32_t)) || !quant_plan(ctx, q))
            return Tier::NotTaken;
        q.M = round_up_16(tail);
        if (!quant_plan(ctx, q)) return Tier::NotTaken;
    }

    int bias_mode = !c.bias || c.epilogue == CUBLASLT_EPILOGUE_DEFAULT ? 0 : (c.bias_dtype == CUDA_R_16F ? 1 : 2);
    int gelu_mode = c.epilogue == CUBLASLT_EPILOGUE_GELU_BIAS ? 1 : 0;
    int N = c.N, K = c.K;
    float alpha = c.alpha, beta = c.beta;
    const void* bias = c.bias;
    const int32_t one = 1, zero = 0;
    for (int m0 = 0; m0 < c.M; m0 += chunk) {
        int rows = std::min(chunk, c.M - m0);
        q.M = round_up_16(rows);
        const void* a = static_cast<const uint8_t*>(c.A) + (size_t)m0 * (size_t)K * 2;
        void* out = static_cast<uint8_t*>(c.C) + (size_t)m0 * (size_t)N * c.c_elem();
        void* quantize[] = {&a, &ctx.i8_act.p, &ctx.i8_act_scale.p, &rows, &K};
        bool ok = launch_kernel(ctx, ctx.fn_i8_quant_act_row, (unsigned)q.M, 1, 1, 256, 1, 1, 0, quantize);
        if (fused) {
            const unsigned blocks = (unsigned)(((rows + 127) >> 7) * ((N + 127) >> 7));
            void* args[] = {&ctx.i8_act.p, const_cast<void**>(&w->data), &ctx.i8_act_scale.p, const_cast<float**>(&w->scale),
                            &bias, &out, &rows, &N, &K, &alpha, &beta, &bias_mode, &gelu_mode};
            ok = ok && launch_kernel(ctx, fn_fused, blocks, 1, 1, 256, 1, 1, 49152, args);
        } else {
            void* args[] = {&ctx.i8_c_i32.p, &ctx.i8_act_scale.p, const_cast<float**>(&w->scale), &bias,
                            &out, &rows, &N, &alpha, &beta, &bias_mode, &gelu_mode};
            ok = ok && run_quant_product(ctx, q, &one, &zero, ctx.i8_c_i32.p) &&
                 launch_kernel(ctx, fn_dequant, (unsigned)((N / 4 + 255) / 256), (unsigned)rows, 1, 256, 1, 1, 0, args);
        }
        if (!ok) return m0 == 0 ? Tier::NotTaken : Tier::Failed;
    }
    ++ctx.i8_gemm_calls;
    return Tier::Done;
}

bool lt_gemm(
    Context& ctx,
    int M, int N, int K,
    bool trans_a, bool trans_b,
    cudaDataType_t dtype_a, const void* A, int lda,
    cudaDataType_t dtype_b, const void* B, int ldb,
    cudaDataType_t dtype_c, void* C, int ldc,
    float alpha, float beta,
    cublasLtEpilogue_t epilogue,
    const void* bias,
    cudaDataType_t bias_dtype,
    int batch_count,
    int64_t stride_a, int64_t stride_b, int64_t stride_c,
    bool pedantic_fp32)
{
    if (lda <= 0) lda = trans_a ? M : K;
    if (ldb <= 0) ldb = trans_b ? K : N;
    if (ldc <= 0) ldc = N;
    ProductOutcome outcome(ctx);
    // A caller that asks for strict FP32 accumulation gets it whatever the environment enables.
    if (!pedantic_fp32) {
        const bool has_bias = epilogue != CUBLASLT_EPILOGUE_DEFAULT;
        const GemmCall call{M, N, K, trans_b, A, B, dtype_c, C, alpha, beta, epilogue, has_bias ? bias : nullptr, bias_dtype};
        Tier taken = Tier::NotTaken;
        if (can_auto_fp8_gemm(ctx, M, N, K, trans_a, trans_b, dtype_a, dtype_b, dtype_c,
                              B, lda, ldb, ldc, beta, epilogue, batch_count, bias, bias_dtype)) {
            taken = fp8_gemm(ctx, call);
            if (taken == Tier::NotTaken) ++ctx.fp8_gemm_fallbacks;
        }
        if (taken == Tier::NotTaken &&
            can_auto_int8_gemm(ctx, M, N, K, trans_a, trans_b, dtype_a, dtype_b, dtype_c,
                               B, lda, ldb, ldc, beta, epilogue, batch_count, bias, bias_dtype)) {
            taken = int8_gemm(ctx, call);
            if (taken == Tier::NotTaken) ++ctx.i8_gemm_fallbacks;
        }
        if (taken != Tier::NotTaken) return outcome.done(taken == Tier::Done);
    }

    const bool has_bias = bias != nullptr && epilogue != CUBLASLT_EPILOGUE_DEFAULT;
    // Not a test for a bias: CUDA_R_32F is 0 too.
    const int bias_dt_key = has_bias ? (int)bias_dtype : 0;

    const bool use_tf32 = (!pedantic_fp32 && ctx.tf32_optin_enabled && ctx.arch.has_tf32 &&
                           dtype_a == CUDA_R_32F && dtype_b == CUDA_R_32F);
    const int ctype_key = pedantic_fp32 ? 1 : (use_tf32 ? 2 : 0);

    GemmKey key{
        M, N, K, lda, ldb, ldc,
        trans_a ? 1 : 0, trans_b ? 1 : 0,
        (int)dtype_a, (int)dtype_b, (int)dtype_c,
        (int)epilogue, bias_dt_key, ctype_key,
        batch_count, stride_a, stride_b, stride_c
    };

    auto it = ctx.gemm_cache.find(key);
    if (it == ctx.gemm_cache.end()) {
        if (ctx.gemm_cache.size() > 2048) {
            cudaStreamCaptureStatus evict_cap = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(ctx.stream, &evict_cap);
            if (evict_cap == cudaStreamCaptureStatusNone) {
                for (auto& kv : ctx.gemm_cache) destroy_gemm_plan(kv.second);
                ctx.gemm_cache.clear();
            }
        }
        CachedGemmPlan plan{};
        // Row-major C[M, N] = op(A)[M, K] @ op(B)[K, N]
        //  <=> Col-major C^T[N, M] = op(B)^T[N, K] @ op(A)^T[K, M]
        cublasOperation_t op_left  = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_right = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

        cublasComputeType_t ctype = pedantic_fp32
            ? CUBLAS_COMPUTE_32F_PEDANTIC
            : (use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F);
        cublasStatus_t cs = cublasLtMatmulDescCreate(&plan.op_desc, ctype, CUDA_R_32F);
        if (cs != CUBLAS_STATUS_SUCCESS) {
            ctx.last_error = "cublasLtMatmulDescCreate failed: " + cublas_err_str(cs);
            return false;
        }
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_left, sizeof(op_left));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_right, sizeof(op_right));
        if (epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
            if (has_bias) {
                if (dtype_c == CUDA_R_16F && bias_dtype == CUDA_R_32F) {
                    destroy_gemm_plan(plan);
                    ctx.last_error = "cuBLASLt 12.x does not support FP32 bias with FP16 output; use FP16 bias or FP32 output";
                    return false;
                }
                cs = cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dtype, sizeof(bias_dtype));
                if (cs != CUBLAS_STATUS_SUCCESS) {
                    destroy_gemm_plan(plan);
                    ctx.last_error = "cublasLtMatmulDescSetAttribute(BIAS_DATA_TYPE) failed: " + cublas_err_str(cs);
                    return false;
                }
            }
        }

        uint64_t b_rows = trans_b ? (uint64_t)K : (uint64_t)N;
        uint64_t b_cols = trans_b ? (uint64_t)N : (uint64_t)K;
        uint64_t a_rows = trans_a ? (uint64_t)M : (uint64_t)K;
        uint64_t a_cols = trans_a ? (uint64_t)K : (uint64_t)M;

        cs = cublasLtMatrixLayoutCreate(&plan.layout_b, dtype_b, b_rows, b_cols, (int64_t)ldb);
        if (cs == CUBLAS_STATUS_SUCCESS)
            cs = cublasLtMatrixLayoutCreate(&plan.layout_a, dtype_a, a_rows, a_cols, (int64_t)lda);
        if (cs == CUBLAS_STATUS_SUCCESS)
            cs = cublasLtMatrixLayoutCreate(&plan.layout_c, dtype_c, (uint64_t)N, (uint64_t)M, (int64_t)ldc);
        if (cs != CUBLAS_STATUS_SUCCESS) {
            destroy_gemm_plan(plan);
            ctx.last_error = "cublasLtMatrixLayoutCreate failed: " + cublas_err_str(cs);
            return false;
        }

        if (batch_count > 1) {
            cublasLtMatrixLayoutSetAttribute(plan.layout_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count));
            cublasLtMatrixLayoutSetAttribute(plan.layout_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b));
            cublasLtMatrixLayoutSetAttribute(plan.layout_a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count));
            cublasLtMatrixLayoutSetAttribute(plan.layout_a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
            cublasLtMatrixLayoutSetAttribute(plan.layout_c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count));
            cublasLtMatrixLayoutSetAttribute(plan.layout_c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c));
        }

        bool found_algo = false;
        DiskAlgoKey dkey = make_disk_algo_key(ctx, key);

        // With the tuner off nothing is timed and no choice is reused: every shape takes the first heuristic,
        // whatever the load or the order of the inputs.
        // The tuner stops after four input lengths of a product. On an A10G it made 153 shapes 6% faster on average, but
        // their first calls took 4.7 s instead of 0.6 s, which speech and text lengths that rarely repeat never earn back.
        // The cache marks each tuned length under a negative row count.
        constexpr int kTunedLengths = 4;
        GemmKey product = key;
        product.stride_a = product.stride_b = product.stride_c = 0;
        product.M = -1;
        while (product.M >= -kTunedLengths && ctx.disk_algo_cache.count(make_disk_algo_key(ctx, product)))
            --product.M;
        const int64_t gemm_ops = (int64_t)M * (int64_t)N * (int64_t)K;
        const bool large_fp16_gemm = (
            ctx.sm_arch >= 80 && batch_count == 1 && !trans_a && trans_b &&
            dtype_a == CUDA_R_16F && dtype_b == CUDA_R_16F &&
            M >= 1024 && N >= 384 && K >= 384 && gemm_ops >= 1500000000LL
        );
        // Respect programmatic autotune_enabled=false strictly (no hidden tuning or cache reuse when off).
        // When autotune IS enabled, large compute-bound FP16 GEMMs bypass the 4-length small-M budget.
        const bool allow_cache = ctx.autotune_enabled;
        const bool want_tune = ctx.autotune_enabled && (product.M >= -kTunedLengths || large_fp16_gemm);
        // For large FP16 products and fused GELU, also time CUTLASS TensorOp (id=21) tiles: on sm_80+ the cuBLASLt
        // 12.x heuristic often picks the legacy s1688 (id=5) and an unfused kernel.
        const bool cutlass_tune = (
            want_tune && ctx.sm_arch >= 80 && batch_count == 1 && !trans_a && trans_b &&
            dtype_a == CUDA_R_16F && dtype_b == CUDA_R_16F &&
            (dtype_c == CUDA_R_16F || dtype_c == CUDA_R_32F) &&
            ((epilogue == CUBLASLT_EPILOGUE_GELU_BIAS && M >= 1024) || large_fp16_gemm)
        );

        // Step 1: Fast persistent disk-cache hit (< 0.01 ms, 100% CUDA-Graph capture safe!)
        if (allow_cache) {
            auto dit = ctx.disk_algo_cache.find(dkey);
            if (dit != ctx.disk_algo_cache.end()) {
                cublasLtMatmulAlgo_t cand = dit->second.algo;
                if (sanitize_splitk_fp32(ctx, plan, dtype_c, cand)) {
                    plan.algo = cand;
                    found_algo = true;
                }
            }
        }

        // Step 2: Heuristic query (top-16 candidates) + optional warm autotuning
        if (!found_algo) {
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &ctx.lt_workspace_bytes, sizeof(ctx.lt_workspace_bytes));
            // Allow normal non-split-K AND FP32 workspace split-K (forbid imprecise FP16 split-K!)
            if (dtype_c != CUDA_R_32F) {
                uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    &red_mask, sizeof(red_mask));
            }

            constexpr int kMaxCand = 16;
            const int req_cand = want_tune ? kMaxCand : 2;
            cublasLtMatmulHeuristicResult_t hres[kMaxCand];
            int returned = 0;
            cs = cublasLtMatmulAlgoGetHeuristic(
                ctx.lt_handle, plan.op_desc,
                plan.layout_b, plan.layout_a, plan.layout_c, plan.layout_c,
                pref, req_cand, hres, &returned);
            // Fallback to full reduction mask only if compute-type mask returned 0 algos
            if ((cs != CUBLAS_STATUS_SUCCESS || returned == 0) && dtype_c != CUDA_R_32F) {
                uint32_t full_mask = CUBLASLT_REDUCTION_SCHEME_MASK;
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    &full_mask, sizeof(full_mask));
                cs = cublasLtMatmulAlgoGetHeuristic(
                    ctx.lt_handle, plan.op_desc,
                    plan.layout_b, plan.layout_a, plan.layout_c, plan.layout_c,
                    pref, kMaxCand, hres, &returned);
            }
            cublasLtMatmulPreferenceDestroy(pref);

            if (cs != CUBLAS_STATUS_SUCCESS || returned == 0) {
                destroy_gemm_plan(plan);
                ctx.last_error = "cublasLtMatmulAlgoGetHeuristic failed (M=" + std::to_string(M) +
                                 ", N=" + std::to_string(N) + ", K=" + std::to_string(K) +
                                 ", epi=" + std::to_string((int)epilogue) +
                                 ", returned=" + std::to_string(returned) + "): " + cublas_err_str(cs);
                return false;
            }

            // Default fallback: first valid heuristic candidate
            int default_idx = -1;
            for (int i = 0; i < returned; ++i) {
                if (hres[i].state == CUBLAS_STATUS_SUCCESS &&
                    sanitize_splitk_fp32(ctx, plan, dtype_c, hres[i].algo)) {
                    default_idx = i;
                    break;
                }
            }
            if (default_idx < 0) default_idx = 0;
            plan.algo = hres[default_idx].algo;

            // Check if stream is capturing — never time candidates inside CUDA Graph capture!
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(ctx.stream, &cap_status);

            // Deterministic, zero-timing sm_80+ upgrade: when autotune is off (or capturing), cuBLASLt 12.x
            // heuristics often return legacy single-stage s1688 (id=5) for large FP16 GEMMs instead of
            // pipelined multi-stage s16816 TensorOp (id=21). On sm_80..86 restrict to CUDA_R_16F outputs
            // so FP32-bias GEMMs never trigger unfused globalKernel epilogues; on sm_89+ include FP32 outputs.
            if (ctx.sm_arch >= 80 && (!want_tune || cap_status != cudaStreamCaptureStatusNone) &&
                batch_count == 1 && !trans_a && trans_b &&
                dtype_a == CUDA_R_16F && dtype_b == CUDA_R_16F &&
                (dtype_c == CUDA_R_16F || (ctx.sm_arch >= 89 && dtype_c == CUDA_R_32F)) &&
                M >= 1024 && N >= 320 && K >= 320) {
                int algo_id = -1;
                size_t id_sz = 0;
                if (cublasLtMatmulAlgoConfigGetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_ID,
                                                         &algo_id, sizeof(algo_id), &id_sz) == CUBLAS_STATUS_SUCCESS &&
                    algo_id == 5) {
                    cublasLtMatmulAlgo_t c21{};
                    if (cublasLtMatmulAlgoInit(ctx.lt_handle, ctype, CUDA_R_32F,
                                               dtype_b, dtype_a, dtype_c, dtype_c, 21, &c21) == CUBLAS_STATUS_SUCCESS) {
                        uint32_t em = 0;
                        size_t esz = 0;
                        cublasLtMatmulAlgoCapGetAttribute(&c21, CUBLASLT_ALGO_CAP_EPILOGUE_MASK, &em, sizeof(em), &esz);
                        if ((em & (uint32_t)epilogue) == (uint32_t)epilogue) {
                            const int min_ctas = std::max(ctx.sm_count, 58);
                            const bool wide_m = (M >= 4096) && ((((int64_t)M + 255) / 256) * (((int64_t)N + 127) / 128) >= min_ctas);
                            const int pref_pairs[7][2] = {
                                {wide_m ? 23 : 20, wide_m ? 10 : 9},
                                {wide_m ? 23 : 20, wide_m ? 9  : 10},
                                {wide_m ? 20 : 20, wide_m ? 9  : 11},
                                {wide_m ? 20 : 23, wide_m ? 10 : 10},
                                {wide_m ? 20 : 23, wide_m ? 11 : 9},
                                {wide_m ? 23 : 20, 34},
                                {wide_m ? 20 : 23, 34},
                            };
                            for (int pi = 0; pi < 7; ++pi) {
                                int ti = pref_pairs[pi][0], si = pref_pairs[pi][1];
                                cublasLtMatmulAlgoConfigSetAttribute(&c21, CUBLASLT_ALGO_CONFIG_TILE_ID, &ti, sizeof(ti));
                                cublasLtMatmulAlgoConfigSetAttribute(&c21, CUBLASLT_ALGO_CONFIG_STAGES_ID, &si, sizeof(si));
                                cublasLtMatmulHeuristicResult_t chk{};
                                if (cublasLtMatmulAlgoCheck(ctx.lt_handle, plan.op_desc,
                                                            plan.layout_b, plan.layout_a, plan.layout_c, plan.layout_c,
                                                            &c21, &chk) == CUBLAS_STATUS_SUCCESS &&
                                    chk.state == CUBLAS_STATUS_SUCCESS &&
                                    chk.workspaceSize <= ctx.lt_workspace_bytes) {
                                    cublasLtMatmulAlgo_t cand = c21;
                                    if (sanitize_splitk_fp32(ctx, plan, dtype_c, cand)) {
                                        plan.algo = cand;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Build combined candidate pool: heuristic candidates + targeted CUTLASS TensorOp (id=21) tiles
            std::vector<cublasLtMatmulAlgo_t> cand_pool;
            cand_pool.reserve(32);
            int pool_default_idx = 0;
            for (int i = 0; i < returned; ++i) {
                if (hres[i].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasLtMatmulAlgo_t c = hres[i].algo;
                if (!sanitize_splitk_fp32(ctx, plan, dtype_c, c)) continue;
                if (i == default_idx) pool_default_idx = (int)cand_pool.size();
                cand_pool.push_back(c);
            }
            if (cand_pool.empty()) {
                cand_pool.push_back(plan.algo);
                pool_default_idx = 0;
            }
            if (cutlass_tune && cap_status == cudaStreamCaptureStatusNone) {
                cublasLtMatmulAlgo_t c21{};
                if (cublasLtMatmulAlgoInit(ctx.lt_handle, ctype, CUDA_R_32F,
                                           dtype_b, dtype_a, dtype_c, dtype_c, 21, &c21) == CUBLAS_STATUS_SUCCESS) {
                    uint32_t em = 0;
                    size_t esz = 0;
                    cublasLtMatmulAlgoCapGetAttribute(&c21, CUBLASLT_ALGO_CAP_EPILOGUE_MASK, &em, sizeof(em), &esz);
                    if ((em & (uint32_t)epilogue) == (uint32_t)epilogue) {
                        static constexpr int kTiles[]  = {20, 23, 24};
                        static constexpr int kStages[] = {9, 10, 11, 13, 14};
                        for (int ti : kTiles) {
                            cublasLtMatmulAlgoConfigSetAttribute(&c21, CUBLASLT_ALGO_CONFIG_TILE_ID, &ti, sizeof(ti));
                            for (int si : kStages) {
                                cublasLtMatmulAlgoConfigSetAttribute(&c21, CUBLASLT_ALGO_CONFIG_STAGES_ID, &si, sizeof(si));
                                cublasLtMatmulHeuristicResult_t chk{};
                                if (cublasLtMatmulAlgoCheck(ctx.lt_handle, plan.op_desc,
                                                            plan.layout_b, plan.layout_a, plan.layout_c, plan.layout_c,
                                                            &c21, &chk) == CUBLAS_STATUS_SUCCESS &&
                                    chk.state == CUBLAS_STATUS_SUCCESS &&
                                    chk.workspaceSize <= ctx.lt_workspace_bytes) {
                                    cublasLtMatmulAlgo_t cand = c21;
                                    if (sanitize_splitk_fp32(ctx, plan, dtype_c, cand)) {
                                        cand_pool.push_back(cand);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (want_tune &&
                cap_status == cudaStreamCaptureStatusNone &&
                cand_pool.size() > 1 &&
                ctx.tune_stream != nullptr)
            {
                const size_t c_elems = (batch_count > 1)
                    ? ((size_t)(batch_count - 1) * (size_t)std::max<int64_t>(stride_c, (int64_t)M * ldc) + (size_t)M * ldc)
                    : ((size_t)M * (size_t)ldc);
                if (bias != nullptr && epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
                    cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
                }
                const float one = 1.0f, zero = 0.0f;
                float best_ms = 1e30f, h0_ms = 1e30f;
                const int best_idx = fastest_algo(ctx, plan, cand_pool, pool_default_idx, A, B,
                                                  c_elems * elem_size_for_dtype(dtype_c), &one, &zero, best_ms, h0_ms);
                if (best_idx >= 0) {
                    plan.algo = cand_pool[best_idx];
                    if (best_idx != pool_default_idx) {
                        ctx.autotune_shapes_improved++;
                        if (env_autotune_verbose()) {
                            std::fprintf(stderr,
                                "[tf_cuda_core autotune] M=%d N=%d K=%d (dt=%d/%d/%d epi=%d): "
                                "cand[%d] %.4f ms vs h0[%d] %.4f ms (%.2fx)\n",
                                M, N, K, (int)dtype_a, (int)dtype_b, (int)dtype_c, (int)epilogue,
                                best_idx, best_ms, pool_default_idx, h0_ms, h0_ms / best_ms);
                        }
                    }
                    ctx.autotune_shapes_tuned++;
                    if (h0_ms < 1e20f) {
                        ctx.autotune_h0_total_ms += h0_ms;
                        ctx.autotune_best_total_ms += best_ms;
                    }
                    ctx.disk_algo_cache[dkey] = DiskAlgoEntry{plan.algo, best_ms, h0_ms};
                    if (!large_fp16_gemm) {
                        ctx.disk_algo_cache[make_disk_algo_key(ctx, product)] = ctx.disk_algo_cache[dkey];
                    }
                    ctx.disk_algo_dirty = true;
                }
            }
        }

        plan.valid = true;
        it = ctx.gemm_cache.emplace(key, plan).first;
    }

    CachedGemmPlan& plan = it->second;
    if (bias != nullptr && epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }

    cublasStatus_t cs = cublasLtMatmul(
        ctx.lt_handle, plan.op_desc,
        &alpha,
        B, plan.layout_b,
        A, plan.layout_a,
        &beta,
        C, plan.layout_c,
        C, plan.layout_c,
        &plan.algo,
        ctx.lt_workspace, ctx.lt_workspace_bytes,
        ctx.stream);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        ctx.last_error = "cublasLtMatmul failed (M=" + std::to_string(M) +
                         ", N=" + std::to_string(N) + ", K=" + std::to_string(K) +
                         "): " + cublas_err_str(cs);
        return false;
    }
    return outcome.done(true);
}

// =========================================================================
// CUDA Graph Capture / Replay Helpers
// =========================================================================
cudaError_t upload(Context& ctx, void* dst, const void* src, size_t bytes) {
    const cudaError_t ce = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ctx.stream);
    const cudaError_t done = cudaStreamSynchronize(ctx.stream);
    return ce != cudaSuccess ? ce : done;
}

void* half_copy(Context& ctx, const void* src, size_t n) {
    std::vector<float> full(n);
    if (cudaMemcpy(full.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return nullptr;
    std::vector<__half> half(n);
    for (size_t i = 0; i < n; ++i) {
        half[i] = __float2half(full[i]);
        if (!std::isfinite(__half2float(half[i]))) return nullptr;
    }
    void* dst = nullptr;
    if (cudaMalloc(&dst, n * sizeof(__half)) != cudaSuccess) return nullptr;
    if (upload(ctx, dst, half.data(), n * sizeof(__half)) == cudaSuccess) return dst;
    cudaFree(dst);
    return nullptr;
}

cudaError_t synchronize(Context& ctx) {
    const cudaError_t ce = cudaStreamSynchronize(ctx.stream);
    if (ce != cudaSuccess) return ce;
    return ctx.call_error != cudaSuccess ? ctx.call_error : ctx.capture_error;
}

cudaError_t end_capture(Context& ctx, cudaGraph_t* graph) {
    const cudaError_t ce = cudaStreamEndCapture(ctx.stream, graph);
    if (ce != cudaSuccess) cudaGetLastError();
    const cudaError_t missed = ctx.capture_error;
    ctx.capture_error = cudaSuccess;
    if (ce != cudaSuccess || missed == cudaSuccess) return ce;
    cudaGraphDestroy(*graph);
    *graph = nullptr;
    return missed;
}

cudaError_t launch_graph(Context& ctx, cudaGraphExec_t exec) {
    const cudaError_t ce = cudaGraphLaunch(exec, ctx.stream);
    if (ce != cudaSuccess) {
        ctx.last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(ce);
        record_failure(ctx, ce);
    }
    return ce;
}

bool graph_begin_capture(Context& ctx) {
    cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) {
        ctx.last_error = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool graph_end_capture(Context& ctx, uint64_t key) {
    cudaGraph_t graph = nullptr;
    cudaError_t ce = end_capture(ctx, &graph);
    if (ce != cudaSuccess || !graph) {
        ctx.last_error = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    ce = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (ce != cudaSuccess || !exec) {
        ctx.last_error = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ce);
        return false;
    }
    CachedGraph& cached = ctx.graph_cache[key];
    if (cached.exec) cudaGraphExecDestroy(cached.exec);
    cached = {exec, ++ctx.graph_clock};
    return true;
}

void graph_abort_capture(Context& ctx) {
    ctx.capture_error = cudaSuccess;
    if (!ctx.stream) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream, &st) != cudaSuccess) {
        cudaGetLastError();
        st = cudaStreamCaptureStatusActive;  // unknown: try to end it anyway
    }
    if (st == cudaStreamCaptureStatusNone) return;
    cudaGraph_t g = nullptr;
    cudaStreamEndCapture(ctx.stream, &g);  // ends invalidated captures too (returns an error)
    if (g) cudaGraphDestroy(g);
    cudaGetLastError();  // clear the non-sticky capture error
}

bool graph_has(const Context& ctx, uint64_t key) {
    return ctx.graph_cache.find(key) != ctx.graph_cache.end();
}

bool graph_launch(Context& ctx, uint64_t key) {
    auto it = ctx.graph_cache.find(key);
    if (it == ctx.graph_cache.end()) {
        ctx.last_error = "graph_launch: key not found";
        return false;
    }
    it->second.used = ++ctx.graph_clock;
    return launch_graph(ctx, it->second.exec) == cudaSuccess;
}

void graph_evict_if_over(Context& ctx, size_t max_entries) {
    while (ctx.graph_cache.size() > max_entries) {
        auto oldest = std::min_element(ctx.graph_cache.begin(), ctx.graph_cache.end(),
            [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
        cudaGraphExecDestroy(oldest->second.exec);
        ctx.graph_cache.erase(oldest);
    }
}

void graph_clear(Context& ctx) {
    for (auto& kv : ctx.graph_cache) cudaGraphExecDestroy(kv.second.exec);
    ctx.graph_cache.clear();
}

// =========================================================================
// Zero-copy device-pointer ABI
// =========================================================================
namespace {
// Restores the device that was current on entry unless dismissed (failure paths of make_device_span).
struct DeviceRestore {
    int dev = -1;
    bool armed = false;
    DeviceRestore() { armed = cudaGetDevice(&dev) == cudaSuccess; if (!armed) cudaGetLastError(); }
    ~DeviceRestore() { if (armed) { cudaSetDevice(dev); cudaGetLastError(); } }
};

bool stream_on_current_context(cudaStream_t stream, std::string& err) {
    // 0 / cudaStreamLegacy / cudaStreamPerThread are special handles valid on every device
    if (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread) return true;
    CUcontext sctx = nullptr, cur = nullptr;
    if (cuStreamGetCtx(reinterpret_cast<CUstream>(stream), &sctx) != CUDA_SUCCESS || cuCtxGetCurrent(&cur) != CUDA_SUCCESS ||
        cur == nullptr) {
        err = "invalid CUDA stream handle";
        return false;
    }
    if (sctx != cur) { err = "stream belongs to another device / context"; return false; }
    return true;
}
} // namespace

bool make_device_span(uintptr_t ptr, size_t bytes, size_t align, uintptr_t stream_handle, int expected_device,
                      DeviceSpan& out, std::string& err) {
    out = DeviceSpan{};
    if (align == 0 || (align & (align - 1)) != 0) { err = "alignment must be a power of two"; return false; }
    if (ptr == 0 && bytes != 0) { err = "null device pointer for a non-empty span"; return false; }
    if (ptr % align != 0) { err = "device pointer is not " + std::to_string(align) + "-byte aligned"; return false; }

    DeviceRestore restore;
    int dev = expected_device;
    if (ptr != 0) {
        cudaPointerAttributes attr{};
        const cudaError_t ce = cudaPointerGetAttributes(&attr, reinterpret_cast<const void*>(ptr));
        cudaGetLastError();   // the query can leave a (non-sticky) error behind even when it returns: clear it
        if (ce != cudaSuccess) { err = std::string("cudaPointerGetAttributes failed: ") + cudaGetErrorString(ce); return false; }
        if (attr.type != cudaMemoryTypeDevice && attr.type != cudaMemoryTypeManaged) {
            err = "pointer is not CUDA device or managed memory (host memory would need a copy)";
            return false;
        }
        if (expected_device >= 0 && attr.device != expected_device) {
            err = "pointer lives on device " + std::to_string(attr.device) + ", expected " + std::to_string(expected_device);
            return false;
        }
        if (expected_device < 0) {
            int cur = -1;
            if (cudaGetDevice(&cur) != cudaSuccess) { cudaGetLastError(); err = "cudaGetDevice failed"; return false; }
            if (attr.device != cur) {
                err = "pointer lives on device " + std::to_string(attr.device) + ", current device is " + std::to_string(cur);
                return false;
            }
        }
        dev = attr.device;
    } else if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); err = "cudaGetDevice failed"; return false; }
    }
    if (!restore.armed || restore.dev != dev) {
        cudaError_t ce = cudaSetDevice(dev);
        if (ce != cudaSuccess) { cudaGetLastError(); err = std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce); return false; }
    }
    CUcontext cur_ctx = nullptr;
    if (cuCtxGetCurrent(&cur_ctx) != CUDA_SUCCESS || cur_ctx == nullptr) {
        cudaFree(nullptr);   // make the device's primary context current for the driver-API checks below
        cudaGetLastError();
    }

    if (ptr != 0) {
        CUdeviceptr base = 0;
        size_t alloc_bytes = 0;
        if (cuMemGetAddressRange(&base, &alloc_bytes, (CUdeviceptr)ptr) != CUDA_SUCCESS) {
            err = "cuMemGetAddressRange failed (pointer not inside a live allocation of this context)";
            return false;
        }
        const uintptr_t lo = (uintptr_t)base;
        const uintptr_t off = ptr - lo;
        if (ptr < lo || off > alloc_bytes || bytes > alloc_bytes - off) {
            err = "span of " + std::to_string(bytes) + " bytes overruns its allocation (" +
                  std::to_string(alloc_bytes - std::min<size_t>(off, alloc_bytes)) + " bytes left)";
            return false;
        }
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (!stream_on_current_context(stream, err)) return false;
    restore.armed = false;   // success: the span's device stays current
    out.ptr = reinterpret_cast<void*>(ptr);
    out.bytes = bytes;
    out.device = dev;
    out.stream = stream;
    return true;
}

// =========================================================================
// Checked launchers for the shared fused kernels
// =========================================================================
namespace {
bool aligned_to(const void* p, uintptr_t a) { return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0; }
// product of non-negative factors within `limit` (64-bit, overflow-safe)
bool product_within(std::initializer_list<uint64_t> f, uint64_t limit, uint64_t& out) {
    uint64_t v = 1;
    for (uint64_t n : f) {
        if (n != 0 && v > limit / n) return false;
        v *= n;
    }
    out = v;
    return true;
}
bool launch_checked(CUfunction fn, dim3 grid, dim3 block, unsigned smem, cudaStream_t stream, void** args, std::string& err) {
    const CUresult r = cuLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, smem,
                                      reinterpret_cast<CUstream>(stream), args, nullptr);
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(r, &s);
        err = std::string("cuLaunchKernel failed: ") + (s ? s : "unknown");
        return false;
    }
    return true;
}
constexpr uint64_t kMaxGridX = 2147483647ull;
} // namespace

bool launch_fused_residual_norm(CUfunction fn, const float* x, const float* residual, const float* w, const float* b,
                                float* h, void* y_half, const FusedNormParams& p, int block, cudaStream_t stream,
                                std::string& err) {
    if (!fn) { err = "null kernel"; return false; }
    if (p.M <= 0 || p.D <= 0) { err = "M and D must be positive"; return false; }
    if (!(p.eps >= 0.0f) || !std::isfinite(p.eps)) { err = "eps must be finite and >= 0"; return false; }
    if (block < 32 || block > 1024 || block % 32 != 0) { err = "block must be a multiple of 32 in [32, 1024]"; return false; }
    uint64_t n = 0;
    if ((uint64_t)p.M > kMaxGridX || !product_within({(uint64_t)p.M, (uint64_t)p.D}, (uint64_t)INT64_MAX / 4, n)) {
        err = "M * D too large"; return false;
    }
    if (!x || !residual || !w || !h || !y_half || (p.has_bias && !b)) { err = "null buffer"; return false; }
    if (!aligned_to(x, 4) || !aligned_to(residual, 4) || !aligned_to(w, 4) || !aligned_to(h, 4) ||
        (p.has_bias && !aligned_to(b, 4)) || !aligned_to(y_half, 2)) { err = "misaligned buffer"; return false; }
    FusedNormParams pp = p;
    const float* bb = p.has_bias ? b : w;   // never read without bias
    void* args[] = {(void*)&x, (void*)&residual, (void*)&w, (void*)&bb, (void*)&h, (void*)&y_half, (void*)&pp};
    return launch_checked(fn, dim3((unsigned)p.M), dim3((unsigned)block), 0, stream, args, err);
}

bool launch_qkv_rope_scatter(CUfunction fn, const void* qkv, void* q, void* k_cache, void* v_cache,
                             const QkvRopeParams& p, cudaStream_t stream, std::string& err) {
    if (!fn) { err = "null kernel"; return false; }
    if (p.B < 0 || p.S < 0 || p.Hq <= 0 || p.Hkv <= 0 || p.D <= 0 || p.max_seq <= 0) { err = "invalid shape"; return false; }
    if (p.rope_dims < 0 || p.rope_dims > p.D || (p.rope_dims & 1)) { err = "rope_dims must be even and <= D"; return false; }
    if (p.interleaved != 0 && p.interleaved != 1) { err = "interleaved must be 0 or 1"; return false; }
    if (p.pos_offset < 0 || p.pos_offset > p.max_seq || p.S > p.max_seq - p.pos_offset) { err = "slots past max_seq"; return false; }
    if (!std::isfinite(p.log2_theta)) { err = "log2_theta must be finite"; return false; }
    if (p.B == 0 || p.S == 0) return true;
    const uint64_t H = (uint64_t)p.Hq + 2ull * (uint64_t)p.Hkv;
    uint64_t tokens = 0, items = 0, sz = 0;
    // the kernel indexes tokens and per-token items in 32-bit ints, element offsets in size_t
    if (!product_within({(uint64_t)p.B, (uint64_t)p.S}, (uint64_t)INT32_MAX, tokens) || tokens > kMaxGridX ||
        !product_within({H, (uint64_t)p.D}, (uint64_t)INT32_MAX, items) ||
        !product_within({tokens, H, (uint64_t)p.D}, (uint64_t)INT64_MAX / 2, sz) ||
        !product_within({(uint64_t)p.B, (uint64_t)p.Hkv, (uint64_t)p.max_seq, (uint64_t)p.D}, (uint64_t)INT64_MAX / 2, sz)) {
        err = "extent overflow"; return false;
    }
    if (!qkv || !q || !k_cache || !v_cache) { err = "null buffer"; return false; }
    if (!aligned_to(qkv, 2) || !aligned_to(q, 2) || !aligned_to(k_cache, 2) || !aligned_to(v_cache, 2)) {
        err = "fp16 buffers must be 2 B aligned"; return false;
    }
    QkvRopeParams pp = p;
    void* args[] = {(void*)&qkv, (void*)&q, (void*)&k_cache, (void*)&v_cache, (void*)&pp};
    return launch_checked(fn, dim3((unsigned)tokens), dim3(128), 0, stream, args, err);
}

size_t gqa_scratch_bytes(const GqaDecodeParams& p, int D) {
    uint64_t rows = 0;
    if (p.B < 0 || p.Hq < 0 || p.n_splits < 0 || D <= 0 ||
        !product_within({(uint64_t)p.B, (uint64_t)p.Hq, (uint64_t)p.n_splits}, (uint64_t)INT64_MAX / 1024, rows)) return SIZE_MAX;
    return p.n_splits > 1 ? (size_t)(rows * ((uint64_t)D * 4 + 8)) : 0;
}

bool launch_gqa_decode(CUfunction decode, CUfunction combine, int D, const void* Q, const void* K, const void* V,
                       void* Out, void* scratch, size_t scratch_bytes, GqaDecodeParams p, cudaStream_t stream,
                       std::string& err) {
    constexpr int kTile = 64;   // GQA_TILE
    if (!decode) { err = "null kernel"; return false; }
    if (D != 64 && D != 128) { err = "D must be 64 or 128"; return false; }
    if (p.B < 0 || p.Hq <= 0 || p.Hkv <= 0 || p.Hq % p.Hkv != 0) { err = "need Hq, Hkv > 0 and Hq % Hkv == 0"; return false; }
    const int G = p.Hq / p.Hkv;
    if (G > 16) { err = "group size Hq / Hkv must be <= 16"; return false; }
    if (p.max_seq <= 0 || p.Skv < 0 || p.Skv > p.max_seq) { err = "need 0 <= Skv <= max_seq"; return false; }
    if (!std::isfinite(p.scale_log2)) { err = "scale_log2 must be finite"; return false; }
    if (p.B == 0) return true;
    if (p.n_splits <= 0) { err = "n_splits must be >= 1"; return false; }
    if (p.split_len == 0) p.split_len = p.Skv == 0 ? 0 : (p.Skv + p.n_splits - 1) / p.n_splits;
    if (p.split_len < 0 || (uint64_t)p.n_splits * (uint64_t)p.split_len < (uint64_t)p.Skv) {
        err = "splits do not cover the context"; return false;
    }
    if ((uint64_t)p.n_splits > kMaxGridX || (uint64_t)p.Hkv > kMaxGridYZ || (uint64_t)p.B > kMaxGridYZ ||
        (uint64_t)p.Hq > kMaxGridX) { err = "grid too large"; return false; }
    uint64_t sz = 0;
    if (!product_within({(uint64_t)p.B, (uint64_t)p.Hkv, (uint64_t)p.max_seq, (uint64_t)D}, (uint64_t)INT64_MAX / 2, sz) ||
        !product_within({(uint64_t)p.B, (uint64_t)p.Hq, (uint64_t)D}, (uint64_t)INT64_MAX / 2, sz)) { err = "extent overflow"; return false; }
    if (!Q || !K || !V || !Out) { err = "null buffer"; return false; }
    if (!aligned_to(K, 16) || !aligned_to(V, 16)) { err = "K / V caches must be 16 B aligned (128-bit streaming loads)"; return false; }
    if (!aligned_to(Q, 2) || !aligned_to(Out, 4)) { err = "Q must be 2 B and Out 4 B aligned"; return false; }
    const size_t need = gqa_scratch_bytes(p, D);
    if (p.n_splits > 1) {
        if (!combine) { err = "n_splits > 1 needs the combine kernel"; return false; }
        if (need == SIZE_MAX || !scratch || scratch_bytes < need || !aligned_to(scratch, 8)) { err = "scratch missing, short or misaligned"; return false; }
    }
    const unsigned smem = (unsigned)(kTile * (2 * D + 8) * 2 + G * (D + kTile) * 4);
    if (smem > 48u * 1024u) { err = "shared memory above 48 KB"; return false; }
    float* part_o = static_cast<float*>(scratch);
    float* part_ml = part_o ? part_o + (size_t)p.B * p.Hq * p.n_splits * D : nullptr;
    void* args[] = {(void*)&Q, (void*)&K, (void*)&V, (void*)&Out, (void*)&part_o, (void*)&part_ml, (void*)&p};
    if (!launch_checked(decode, dim3((unsigned)p.n_splits, (unsigned)p.Hkv, (unsigned)p.B), dim3(32u * (unsigned)G), smem, stream, args, err))
        return false;
    if (p.n_splits == 1) return true;
    int Dv = D;
    void* cargs[] = {(void*)&part_o, (void*)&part_ml, (void*)&Out, (void*)&p, (void*)&Dv};
    return launch_checked(combine, dim3((unsigned)p.Hq, (unsigned)p.B), dim3((unsigned)D), 0, stream, cargs, err);
}

void CnnFa2::load(CUmodule mod) {
    auto opt = [&](const char* name, CUfunction& dst) {
        if (cuModuleGetFunction(&dst, mod, name) != CUDA_SUCCESS) dst = nullptr;
    };
    opt("cnn_fa2_hd32_f16", hd32);
    opt("cnn_fa2_hd48_f16", hd48);
    opt("cnn_fa2_hd64_f16", hd64);
    opt("cnn_fa2_hd80_f16", hd80);
    opt("cnn_fa2_hd96_f16", hd96);
    opt("cnn_fa2_hd128_f16", hd128);
    opt("cnn_fa2_hd160_f16", hd160);
    opt("cnn_fa2_generic_f16", generic);
}

void CnnFa2::run(Context& ctx, const void* Q, const void* K, const void* V, void* Out,
                 int B, int Sq, int Sk, int H, int Hkv, int Dh, int is_causal, float scale) const {
    CUfunction fn = nullptr;
    if (Dh <= 32)       fn = hd32;
    else if (Dh <= 48)  fn = hd48;
    else if (Dh <= 64)  fn = hd64;
    else if (Dh <= 80)  fn = hd80;
    else if (Dh <= 96)  fn = hd96;
    else if (Dh <= 128) fn = hd128;
    else if (Dh <= 160) fn = hd160;
    void* args[] = { &Q, &K, &V, &Out, &B, &Sq, &Sk, &H, &Hkv, &Dh, &is_causal, &scale };
    if (fn) {
        launch_kernel(ctx, fn, (unsigned)((Sq + 63) / 64), (unsigned)H, (unsigned)B, 128, 1, 1, 0, args);
    } else if (generic) {
        launch_kernel(ctx, generic, (unsigned)((Sq + 3) / 4), (unsigned)H, (unsigned)B, 128, 1, 1, 0, args);
    }
}

} // namespace tfcuda

// =========================================================================
// Shared C Probe ABI
// =========================================================================
extern "C" {

const char* tf_cuda_core_device_name(void) {
    static thread_local std::string name_buf;
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt <= 0) {
        name_buf.clear();
        return name_buf.c_str();
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        name_buf.clear();
        return name_buf.c_str();
    }
    name_buf = prop.name;
    return name_buf.c_str();
}

int tf_cuda_core_sm_version(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt <= 0) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 0;
    return prop.major * 10 + prop.minor;
}

#ifndef TF_LEFT_OUT
#define TF_LEFT_OUT ""
#endif
const char* tf_cuda_core_left_out(void) {
    return TF_LEFT_OUT;
}

int tf_cuda_core_has_bf16(void) {
    return tf_cuda_core_sm_version() >= 80 ? 1 : 0;
}

int tf_cuda_core_check_device_span(unsigned long long ptr, unsigned long long bytes, unsigned long long align,
                                   unsigned long long stream, int expected_device, char* err_buf, int err_buf_len) {
    tfcuda::DeviceSpan span;
    std::string err;
    bool ok = tfcuda::make_device_span((uintptr_t)ptr, (size_t)bytes, (size_t)align, (uintptr_t)stream, expected_device, span, err);
    if (!ok && err_buf && err_buf_len > 0) std::snprintf(err_buf, (size_t)err_buf_len, "%s", err.c_str());
    return ok ? 1 : 0;
}

int tf_cuda_core_validate_tfw(const char* tfw_path, char* err_buf, int err_buf_len) {
    if (err_buf && err_buf_len > 0) err_buf[0] = '\0';
    std::string err;
    struct stat st {};
    if (!tfw_path || tfw_path[0] == '\0') {
        err = "Null or empty .tfw path";
    } else if (::stat(tfw_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = std::string("Cannot stat .tfw file: ") + tfw_path;
    } else if (tfcuda::validate_tfw_manifest(std::string(tfw_path) + ".json", (size_t)st.st_size, err)) {
        return 1;
    }
    if (err_buf && err_buf_len > 0) std::snprintf(err_buf, (size_t)err_buf_len, "%s", err.c_str());
    return 0;
}

int tf_cuda_core_probe_cuda(void) {
    tfcuda::Context ctx;
    if (!tfcuda::init_context(ctx, 0, 1)) return 0;
    tfcuda::destroy_context(ctx);
    return 1;
}

const char* tf_cuda_core_resolve_shader(const char* filename, const char* engine_or_null) {
    static thread_local std::string resolved_buf;
    resolved_buf = tfcuda::resolve_shader_path(
        filename ? filename : "",
        engine_or_null ? engine_or_null : "");
    return resolved_buf.c_str();
}

int tf_cuda_core_compile_cuh_files(
    const char** paths,
    int count,
    const char** extra_opts,
    int opt_count,
    char* err_buf,
    int err_buf_len)
{
    auto set_err = [&](const std::string& msg) {
        if (err_buf && err_buf_len > 0) {
            std::snprintf(err_buf, (size_t)err_buf_len, "%s", msg.c_str());
        }
    };
    if (!paths || count <= 0) {
        set_err("No shader paths provided");
        return 0;
    }
    std::string combined;
    for (int i = 0; i < count; ++i) {
        if (!paths[i]) { set_err("Null shader path"); return 0; }
        std::string txt;
        if (!tfcuda::read_text_file(paths[i], txt)) {
            set_err(std::string("Failed to read shader: ") + paths[i]);
            return 0;
        }
        combined += txt;
        combined += "\n";
    }
    std::vector<std::string> opts;
    for (int i = 0; i < opt_count; ++i) {
        if (extra_opts && extra_opts[i]) opts.emplace_back(extra_opts[i]);
    }
    tfcuda::Context ctx;
    if (!tfcuda::init_context(ctx, 0, 1)) {
        set_err(ctx.last_error);
        return 0;
    }
    CUmodule mod = tfcuda::compile_or_load_module(ctx, "probe_compile", combined, opts, false);
    bool ok = (mod != nullptr);
    if (!ok) set_err(ctx.last_error);
    tfcuda::destroy_context(ctx);
    return ok ? 1 : 0;
}

void tf_cuda_core_set_autotune(int enabled) {
    tfcuda::g_autotune_override.store(enabled ? 1 : 0);
}

int tf_cuda_core_get_autotune(void) {
    return tfcuda::autotune_setting(false) ? 1 : 0;
}

} // extern "C"

#define TF_PYWATCH(name) tf_cuda_core_pywatch_##name
#include "tf_pywatch.h"

namespace {

static const char* kFpHashKernelSrc = R"CUDA(
extern "C" {

__device__ __forceinline__ unsigned long long fp_mix64(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x | 1ULL;
}

__device__ __forceinline__ unsigned int fp_load_u32_unaligned(const unsigned char* p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8)
         | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

// A piece of a tensor: words first .. first + words of the tensor with this seed, and its last bytes.
struct FpPiece {
    unsigned long long ptr, first, seed;
    unsigned int words, tail, quads, unused;  // quads: sum four words at a time, as a tensor of 4096 bytes and more
};

// Block b hashes pieces starts[b] .. starts[b + 1], together about as many bytes as any other block.
// Which block reads a word does not matter for the sums, only the position of the word does.
__global__ void tf_fp_hash_v2(
    const FpPiece* __restrict__ pieces, const unsigned int* __restrict__ starts, unsigned long long* __restrict__ out)
{
    unsigned long long a0 = 0ULL, a1 = 0ULL, a2 = 0ULL;
    const unsigned int tid = threadIdx.x, dim = blockDim.x;
    auto word = [&](unsigned long long w, unsigned long long at) {
        const unsigned long long m = w * fp_mix64(at);
        a0 += m;
        a1 += w * fp_mix64(at ^ 0x517cc1b727220a95ULL);
        a2 ^= m ^ (w << 32);
    };
    const unsigned int last = starts[blockIdx.x + 1];
    for (unsigned int k = starts[blockIdx.x]; k < last; ++k) {
        const FpPiece p = pieces[k];
        const unsigned char* raw = reinterpret_cast<const unsigned char*>(p.ptr);
        const unsigned long long base = p.first + p.seed;
        unsigned int done = 0u;
        if ((p.ptr & 15ULL) == 0ULL && p.quads) {
            const uint4* from = reinterpret_cast<const uint4*>(raw);
            const unsigned int quads = p.words >> 2;
            // All loads of a round go out before the first sum waits for one.
            for (unsigned int i = tid; i < quads; i += 8u * dim) {
                uint4 v[8];
#pragma unroll
                for (unsigned int u = 0u; u < 8u; ++u) v[u] = i + u * dim < quads ? from[i + u * dim] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (unsigned int u = 0u; u < 8u; ++u) {  // a word of zeros adds nothing to any sum
                    const unsigned long long at = base + ((unsigned long long)(i + u * dim) << 2);
                    const unsigned long long w0 = v[u].x, w1 = v[u].y, w2 = v[u].z, w3 = v[u].w;
                    const unsigned long long m0 = w0 * fp_mix64(at), m1 = w1 * fp_mix64(at + 1ULL);
                    const unsigned long long m2 = w2 * fp_mix64(at + 2ULL), m3 = w3 * fp_mix64(at + 3ULL);
                    a0 += m0 + m1 + m2 + m3;
                    a1 += w0 * fp_mix64(at ^ 0x517cc1b727220a95ULL) + w1 * fp_mix64((at + 1ULL) ^ 0x517cc1b727220a95ULL)
                        + w2 * fp_mix64((at + 2ULL) ^ 0x517cc1b727220a95ULL) + w3 * fp_mix64((at + 3ULL) ^ 0x517cc1b727220a95ULL);
                    a2 ^= (m0 ^ (w0 << 32)) + (m1 ^ (w1 << 32)) + (m2 ^ (w2 << 32)) + (m3 ^ (w3 << 32));
                }
            }
            done = quads << 2;
        }
        const bool aligned = (p.ptr & 3ULL) == 0ULL;
        for (unsigned int i = done + tid; i < p.words; i += dim)
            word(aligned ? reinterpret_cast<const unsigned int*>(raw)[i] : fp_load_u32_unaligned(raw + ((unsigned long long)i << 2)), base + i);
        if (p.tail && tid == 0u) {
            unsigned int w = 0u;
            for (unsigned int b = 0u; b < p.tail; ++b) w |= (unsigned int)raw[((unsigned long long)p.words << 2) + b] << (b * 8u);
            word(w, base + p.words);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 ^= __shfl_down_sync(0xffffffffu, a2, off);
    }
    __shared__ unsigned long long s0[8];
    __shared__ unsigned long long s1[8];
    __shared__ unsigned long long s2[8];
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5;
    if (lane == 0u) { s0[warp] = a0; s1[warp] = a1; s2[warp] = a2; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        unsigned long long t0 = 0ULL, t1 = 0ULL, t2 = 0ULL;
        const unsigned int nw_blk = (blockDim.x + 31u) >> 5;
        for (unsigned int k = 0u; k < nw_blk; ++k) { t0 += s0[k]; t1 += s1[k]; t2 ^= s2[k]; }
        atomicAdd(&out[0], t0);
        atomicAdd(&out[1], t1);
        atomicXor(&out[2], t2);
    }
}

}
)CUDA";

struct FpKernelState {
    std::mutex mu;
    std::map<int, CUfunction> by_device;  // never unloaded, because live fingerprints hold them
};

static FpKernelState& fp_kernel_state() {
    static FpKernelState s;
    return s;
}

// A driver older than the compiler refuses its PTX (CUDA_ERROR_UNSUPPORTED_PTX_VERSION) but runs its binaries of the same major
// version. Without this kernel every check adds up the weights in PyTorch, which takes far longer than a step of a decoder.
static bool fp_compile(int chip, bool binary, std::vector<char>& code) {
    nvrtcProgram prog = nullptr;
    if (nvrtcCreateProgram(&prog, kFpHashKernelSrc, "tf_fp_hash_v2.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) return false;
    const std::string arch = std::string("--gpu-architecture=") + (binary ? "sm_" : "compute_") + std::to_string(chip);
    const char* opts[] = { arch.c_str(), "--std=c++17" };
    size_t size = 0;
    bool ok = nvrtcCompileProgram(prog, 2, opts) == NVRTC_SUCCESS &&
              (binary ? nvrtcGetCUBINSize(prog, &size) : nvrtcGetPTXSize(prog, &size)) == NVRTC_SUCCESS && size > 0;
    if (ok) {
        code.assign(size + 1, 0);
        ok = (binary ? nvrtcGetCUBIN(prog, code.data()) : nvrtcGetPTX(prog, code.data())) == NVRTC_SUCCESS;
    }
    nvrtcDestroyProgram(&prog);
    return ok;
}

static CUfunction ensure_fp_kernel() {
    auto& st = fp_kernel_state();
    std::lock_guard<std::mutex> lock(st.mu);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    if (const auto found = st.by_device.find(dev); found != st.by_device.end()) return found->second;
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return nullptr;
    }
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    for (const bool binary : {true, false}) {  // PTX only for a card that the compiler does not know yet
        std::vector<char> code;
        if (fp_compile(maj * 10 + min, binary, code) && cuModuleLoadData(&mod, code.data()) == CUDA_SUCCESS) break;
        mod = nullptr;
    }
    if (!mod) return nullptr;
    if (cuModuleGetFunction(&fn, mod, "tf_fp_hash_v2") != CUDA_SUCCESS) {
        cuModuleUnload(mod);
        return nullptr;
    }
    st.by_device[dev] = fn;
    return fn;
}

// The same fields as FpPiece in the kernel source.
struct FpPiece {
    unsigned long long ptr, first, seed;
    unsigned int words, tail, quads, unused;
};

// One check in flight: where the kernel adds up, and where the host reads the sums.
struct FpSlot {
    unsigned long long* d_out = nullptr;
    unsigned long long* h_out = nullptr;
    cudaEvent_t done = nullptr;
    bool busy = false;

    ~FpSlot() {
        if (busy) cudaEventSynchronize(done);  // the copy still writes to h_out
        if (done) cudaEventDestroy(done);
        if (d_out) cudaFree(d_out);
        if (h_out) cudaFreeHost(h_out);
    }
};

struct CudaFingerprint {
    FpPiece* d_pieces = nullptr;
    unsigned int* d_starts = nullptr;
    unsigned int grid = 1;
    unsigned long long expected[3] = {0ULL, 0ULL, 0ULL};
    CUfunction fn = nullptr;
    std::mutex mu;                               // guards slots and their busy flags
    std::vector<std::unique_ptr<FpSlot>> slots;  // as many as checks were in flight at once

    ~CudaFingerprint() {
        slots.clear();
        if (d_pieces) cudaFree(d_pieces);
        if (d_starts) cudaFree(d_starts);
    }
};

// Blocks of about 32 KiB: enough bytes in flight to hide the latency of memory, and enough blocks to
// fill a card also for a small model. Tensors of 16-byte alignment are cut at whole groups of four words.
static void fp_cut(const unsigned long long* ptrs, const unsigned long long* nbytes, int count,
                   std::vector<FpPiece>& pieces, std::vector<unsigned int>& starts) {
    constexpr unsigned long long BLOCK = 32768ULL, LEAST = 4096ULL;
    unsigned long long room = BLOCK;
    starts.push_back(0u);
    for (int t = 0; t < count; ++t) {
        const unsigned long long ptr = ptrs[t], nb = nbytes[t];
        if (!ptr || !nb) continue;
        const unsigned long long seed = (unsigned long long)(t + 1) * 0x9e3779b97f4a7c15ULL;
        const bool quads = nb >= LEAST && (ptr & 15ULL) == 0ULL;
        for (unsigned long long at = 0ULL; at < nb;) {
            if (room < std::min(nb - at, LEAST)) {
                starts.push_back((unsigned int)pieces.size());
                room = BLOCK;
            }
            const unsigned long long take = nb - at <= room ? nb - at : room & ~15ULL;
            const bool ends = at + take == nb;
            pieces.push_back({ptr + at, at >> 2, seed, (unsigned int)(take >> 2), ends ? (unsigned int)(nb & 3ULL) : 0u, quads, 0u});
            at += take;
            room -= std::min(room, std::max(take, 256ULL));  // a tiny tensor costs more than its bytes
        }
    }
    starts.push_back((unsigned int)pieces.size());
}

static void fp_release(CudaFingerprint* fp, size_t i) {
    std::lock_guard<std::mutex> lock(fp->mu);
    fp->slots[i]->busy = false;
}

// Queues the hash behind the work that the stream already has. Returns the slot + 1, or 0.
static unsigned long long fp_start(CudaFingerprint* fp, cudaStream_t st) {
    if (!fp || !fp->fn) return 0ULL;
    size_t i = 0;
    FpSlot* slot = nullptr;
    {
        std::lock_guard<std::mutex> lock(fp->mu);
        while (i < fp->slots.size() && fp->slots[i]->busy) ++i;
        if (i == fp->slots.size()) {
            auto fresh = std::make_unique<FpSlot>();
            if (cudaMalloc(&fresh->d_out, 3 * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMallocHost(&fresh->h_out, 3 * sizeof(unsigned long long)) != cudaSuccess ||
                cudaEventCreateWithFlags(&fresh->done, cudaEventDisableTiming) != cudaSuccess) {
                return 0ULL;
            }
            fp->slots.push_back(std::move(fresh));
        }
        slot = fp->slots[i].get();
        slot->busy = true;
    }
    void* args[] = {&fp->d_pieces, &fp->d_starts, &slot->d_out};
    const bool ok = cudaMemsetAsync(slot->d_out, 0, 3 * sizeof(unsigned long long), st) == cudaSuccess &&
        cuLaunchKernel(fp->fn, fp->grid, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(st), args, nullptr) == CUDA_SUCCESS &&
        cudaMemcpyAsync(slot->h_out, slot->d_out, 3 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
        cudaEventRecord(slot->done, st) == cudaSuccess;
    if (ok) return i + 1;
    cudaStreamSynchronize(st);  // part of it may be queued, and the slot is used again
    fp_release(fp, i);
    return 0ULL;
}

static bool fp_finish(CudaFingerprint* fp, unsigned long long ticket, unsigned long long out_h[3]) {
    FpSlot* slot = nullptr;
    {
        std::lock_guard<std::mutex> lock(fp->mu);
        if (!ticket || ticket > fp->slots.size() || !fp->slots[ticket - 1]->busy) return false;
        slot = fp->slots[ticket - 1].get();
    }
    const bool ok = cudaEventSynchronize(slot->done) == cudaSuccess;
    if (ok) std::copy(slot->h_out, slot->h_out + 3, out_h);
    fp_release(fp, ticket - 1);
    return ok;
}

} // namespace

extern "C" {

unsigned long long tf_cuda_core_fp_create(
    const unsigned long long* ptrs, const unsigned long long* nbytes, int count, unsigned long long stream)
{
    if (!ptrs || !nbytes || count <= 0) return 0ULL;
    CUfunction fn = ensure_fp_kernel();
    if (!fn) return 0ULL;
    std::vector<FpPiece> pieces;
    std::vector<unsigned int> starts;
    fp_cut(ptrs, nbytes, count, pieces, starts);
    if (pieces.empty()) return 0ULL;
    auto fp = std::make_unique<CudaFingerprint>();
    fp->fn = fn;
    fp->grid = (unsigned int)(starts.size() - 1);
    const size_t piece_bytes = pieces.size() * sizeof(FpPiece), start_bytes = starts.size() * sizeof(unsigned int);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (cudaMalloc(&fp->d_pieces, piece_bytes) != cudaSuccess || cudaMalloc(&fp->d_starts, start_bytes) != cudaSuccess ||
        cudaMemcpyAsync(fp->d_pieces, pieces.data(), piece_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(fp->d_starts, starts.data(), start_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return 0ULL;
    }
    if (!fp_finish(fp.get(), fp_start(fp.get(), st), fp->expected)) return 0ULL;
    return reinterpret_cast<unsigned long long>(fp.release());
}

unsigned long long tf_cuda_core_fp_start(unsigned long long handle, unsigned long long stream) {
    return fp_start(reinterpret_cast<CudaFingerprint*>(static_cast<uintptr_t>(handle)),
                    reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)));
}

int tf_cuda_core_fp_finish(unsigned long long handle, unsigned long long ticket) {
    if (!handle) return -1;
    auto* fp = reinterpret_cast<CudaFingerprint*>(static_cast<uintptr_t>(handle));
    unsigned long long got[3] = {0ULL, 0ULL, 0ULL};
    if (!fp_finish(fp, ticket, got)) return -1;
    return std::equal(got, got + 3, fp->expected) ? 1 : 0;
}

int tf_cuda_core_fp_check(unsigned long long handle, unsigned long long stream) {
    return tf_cuda_core_fp_finish(handle, tf_cuda_core_fp_start(handle, stream));
}

void tf_cuda_core_fp_free(unsigned long long handle) {
    if (handle) delete reinterpret_cast<CudaFingerprint*>(static_cast<uintptr_t>(handle));
}

} // extern "C"
