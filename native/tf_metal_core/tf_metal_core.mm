// SPDX-License-Identifier: MIT
// tinyfused reusable bare-Metal core implementation (ObjC++).
#import "tf_metal_core.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <pwd.h>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace tfmetal {

namespace {

bool file_exists(const std::string& p) {
    if (p.empty()) return false;
    struct stat st {};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string parent_dir(const std::string& path) {
    auto slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

bool detect_bf16(id<MTLDevice> dev) {
    if (!dev) return false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
    if (@available(macOS 14.0, *)) {
        return [dev supportsFamily:MTLGPUFamilyApple9] ? true : false;
    }
#endif
    return false;
}

bool detect_metal4() {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        return true;
    }
    return false;
#else
    return [[NSProcessInfo processInfo] operatingSystemVersion].majorVersion >= 26;
#endif
}

} // namespace

std::string dylib_dir() {
    Dl_info info {};
    if (dladdr(reinterpret_cast<const void*>(&dylib_dir), &info) != 0 && info.dli_fname != nullptr) {
        return parent_dir(std::string(info.dli_fname));
    }
    return ".";
}

std::string resolve_shader_path(
    const char* provided_path,
    const char* filename,
    const char* engine_subdir
) {
    if (provided_path && provided_path[0] != '\0') {
        std::string direct(provided_path);
        if (file_exists(direct)) return direct;
    }
    if (!filename || filename[0] == '\0') {
        return provided_path ? std::string(provided_path) : std::string();
    }

    const std::string fname(filename);
    std::vector<std::string> candidates;

    if (const char* env_dir = std::getenv("TF_METAL_SHADER_DIR")) {
        if (env_dir[0] != '\0') {
            candidates.push_back(std::string(env_dir) + "/" + fname);
            if (engine_subdir && engine_subdir[0] != '\0') {
                candidates.push_back(std::string(env_dir) + "/" + engine_subdir + "/" + fname);
            }
        }
    }

    const std::string base = dylib_dir();
    // Installed wheel layout: tinyfused_metal/_libs/libtf_*_metal.dylib + tinyfused_metal/_shaders/*.metal
    candidates.push_back(base + "/../_shaders/" + fname);
    candidates.push_back(base + "/shaders/" + fname);
    candidates.push_back(base + "/" + fname);
    candidates.push_back(base + "/../shaders/" + fname);
    candidates.push_back(base + "/../tf_metal_core/" + fname);
    if (engine_subdir && engine_subdir[0] != '\0') {
        candidates.push_back(base + "/../_shaders/" + engine_subdir + "/" + fname);
        candidates.push_back(base + "/engines/" + engine_subdir + "/" + fname);
    }

    // Editable repo checkout layout:
    //   packages/tinyfused-metal/src/tinyfused_metal/_libs/ -> repo root is 5 parents up
    std::string repo_root = base;
    for (int i = 0; i < 5; ++i) {
        repo_root = parent_dir(repo_root);
        candidates.push_back(repo_root + "/native/tf_metal_core/" + fname);
        if (engine_subdir && engine_subdir[0] != '\0') {
            candidates.push_back(repo_root + "/native/metal/engines/" + engine_subdir + "/" + fname);
        }
    }

    for (const auto& cand : candidates) {
        if (file_exists(cand)) {
            char resolved_buf[PATH_MAX];
            if (realpath(cand.c_str(), resolved_buf) != nullptr) {
                return std::string(resolved_buf);
            }
            return cand;
        }
    }
    return provided_path ? std::string(provided_path) : (base + "/../_shaders/" + fname);
}

bool read_text_file(const std::string& path, std::string& out, std::string& err) {
    std::ifstream f(path);
    if (!f.good()) {
        err = "Cannot open shader file: " + path;
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool add_shaders(std::string& source, std::initializer_list<const char*> shared, std::string& err, const std::string& first) {
    std::string all;
    if (!first.empty() && !read_text_file(first, all, err)) return false;
    all += "\n";
    for (const char* name : shared) {
        std::string text, near;
        if (!first.empty()) near = first.substr(0, first.find_last_of('/') + 1) + name;
        if (!read_text_file(resolve_shader_path(near.c_str(), name), text, err)) return false;
        all += text + "\n";
    }
    source = all + source;
    return true;
}

namespace {

// Parses a manifest number as an exact non-negative integer byte count.
bool manifest_uint(id v, unsigned long long& out) {
    if (![v isKindOfClass:[NSNumber class]]) return false;
    NSNumber* n = (NSNumber*)v;
    if (CFGetTypeID((__bridge CFTypeRef)n) == CFBooleanGetTypeID()) return false;
    if (CFNumberIsFloatType((__bridge CFNumberRef)n)) {
        double d = [n doubleValue];
        if (!std::isfinite(d) || d < 0.0 || d != std::floor(d) || d >= 18446744073709551616.0) return false;
        out = (unsigned long long)d;
        return true;
    }
    if ([n compare:@0] == NSOrderedAscending) return false;  // sign-safe for values > INT64_MAX
    out = [n unsignedLongLongValue];
    return true;
}

bool check_tensor_table(NSDictionary* table, const char* table_name, size_t file_size, std::string& err) {
    for (id key in table) {
        id entry = table[key];
        std::string k = [key isKindOfClass:[NSString class]] ? std::string([(NSString*)key UTF8String]) : "?";
        unsigned long long off = 0, nbytes = 0;
        bool ok = false;
        if ([entry isKindOfClass:[NSNumber class]]) {
            ok = manifest_uint(entry, off);
        } else if ([entry isKindOfClass:[NSDictionary class]]) {
            NSDictionary* d = (NSDictionary*)entry;
            ok = manifest_uint(d[@"offset"], off);
            if (ok && d[@"nbytes"] != nil) ok = manifest_uint(d[@"nbytes"], nbytes);
        }
        if (!ok) {
            err = std::string(".tfw.json ") + table_name + "['" + k +
                  "'] must be a non-negative integer offset (or {offset, nbytes})";
            return false;
        }
        // Overflow-safe: off + nbytes <= file_size, and a tensor must start inside the file.
        if (off >= file_size || nbytes > file_size - off) {
            err = std::string(".tfw.json ") + table_name + "['" + k + "'] out of bounds: offset " +
                  std::to_string(off) + " + nbytes " + std::to_string(nbytes) + " > file size " +
                  std::to_string(file_size);
            return false;
        }
    }
    return true;
}

} // namespace

bool validate_tfw_manifest(const std::string& json_path, size_t file_size, std::string& err) {
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
        if (!data) {
            err = "Cannot read .tfw.json manifest: " + json_path;
            return false;
        }
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![root isKindOfClass:[NSDictionary class]]) {
            err = "Invalid .tfw.json manifest (not a JSON object): " + json_path;
            return false;
        }
        NSDictionary* r = (NSDictionary*)root;
        if (r[@"total_bytes"] != nil) {
            unsigned long long total = 0;
            if (!manifest_uint(r[@"total_bytes"], total)) {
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
        for (NSString* name in @[@"offsets", @"tensors"]) {
            id t = r[name];
            if (t == nil) continue;
            if (![t isKindOfClass:[NSDictionary class]]) {
                err = std::string(".tfw.json '") + [name UTF8String] + "' must be a JSON object";
                return false;
            }
            has_table = true;
            if (!check_tensor_table((NSDictionary*)t, [name UTF8String], file_size, err)) return false;
        }
        if (!has_table) {
            err = ".tfw.json has no 'offsets' or 'tensors' table: " + json_path;
            return false;
        }
        return true;
    }
}

namespace {
std::mutex g_archive_dir_mu;
std::string g_archive_dir;  // set by tf_metal_core_set_archive_dir()

std::string home_dir() {
    if (const char* h = std::getenv("HOME"); h && h[0] == '/') return h;
    if (const struct passwd* pw = getpwuid(getuid()); pw && pw->pw_dir && pw->pw_dir[0] == '/')
        return pw->pw_dir;
    return "";
}

// Same rule as Python's default_cache_dir("metal_cache") for libraries loaded
// without tinyfused's loader: $TINYFUSED_CACHE_DIR, else $XDG_CACHE_HOME or
// ~/.cache, then tinyfused/tfw.
std::string default_archive_dir() {
    if (const char* o = std::getenv("TINYFUSED_CACHE_DIR"); o && o[0]) {
        std::string base = o;
        if (base[0] == '~') base = home_dir() + base.substr(1);
        return base + "/metal_cache";
    }
    std::string root;
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && x[0] == '/') {
        root = x;
    } else {
        std::string home = home_dir();
        if (home.empty()) return "";
        root = home + "/.cache";
    }
    return root + "/tinyfused/tfw/metal_cache";
}

bool make_dirs(const std::string& path) {
    for (size_t pos = 1; pos <= path.size(); ++pos) {
        if (pos != path.size() && path[pos] != '/') continue;
        std::string part = path.substr(0, pos);
        if (mkdir(part.c_str(), 0700) != 0 && errno != EEXIST) return false;
    }
    return true;
}
} // namespace

std::string archive_cache_path(const std::string& file_name) {
    if (file_name.empty() || file_name.find('/') != std::string::npos) return "";
    // While Metal checks every access of a shader, reading an archive that was written without the check ends the process.
    if (const char* checks = std::getenv("MTL_SHADER_VALIDATION"); checks && *checks && std::strcmp(checks, "0") != 0) return "";
    std::string dir;
    {
        std::lock_guard<std::mutex> lock(g_archive_dir_mu);
        dir = g_archive_dir;
    }
    if (dir.empty()) dir = default_archive_dir();
    if (dir.empty() || !make_dirs(dir)) return "";
    // The leaf must be a real directory (not a symlink) owned by us, private to us.
    struct stat st {};
    if (lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != getuid()) return "";
    if ((st.st_mode & 0077) != 0 && chmod(dir.c_str(), 0700) != 0) return "";
    return dir + "/" + file_name;
}

static thread_local void (*while_waiting)() = nullptr;

void wait_until_done(id<MTLCommandBuffer> cb, bool last) {
    if (!cb) return;
    if (last && while_waiting) std::exchange(while_waiting, nullptr)();
#if defined(__arm64__)
    static const bool sleep = std::getenv("TF_METAL_SLEEP") != nullptr;
    static std::atomic_flag awake = ATOMIC_FLAG_INIT; // one thread holds the clock up for all
    if (!sleep && !awake.test_and_set(std::memory_order_acquire)) {
        // WFE stops the core for about a microsecond, until the next event of the timer. That takes a tenth of the energy of a loop.
        // In a pass of more than a second, the milliseconds that this saves are not worth it any more.
        const uint64_t end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + NSEC_PER_SEC;
        while (cb.status < MTLCommandBufferStatusCompleted && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < end) __builtin_arm_wfe();
        awake.clear(std::memory_order_release);
    }
#endif
    [cb waitUntilCompleted];
}

bool cb_failed(id<MTLCommandBuffer> cb, std::string& err) {
    if (!cb) {
        err = "Metal command buffer is nil";
        return true;
    }
    if (cb.status == MTLCommandBufferStatusError || cb.error != nil) {
        NSError* e = cb.error;
        err = std::string("Metal command buffer failed: ") +
              (e ? std::string([[e localizedDescription] UTF8String]) : "unknown GPU error");
        return true;
    }
    return false;
}

bool cb_chain_failed(id<MTLCommandBuffer> last, std::vector<id<MTLCommandBuffer>>& earlier, std::string& err) {
    bool failed = false;
    for (id<MTLCommandBuffer> c : earlier) {
        if (cb_failed(c, err)) { failed = true; break; }
    }
    earlier.clear();
    if (!failed) failed = cb_failed(last, err);
    return failed;
}

namespace {
// a * b * ... in 64 bits; false on overflow past `limit`.
bool mul_within(std::initializer_list<uint64_t> f, uint64_t limit, uint64_t& out) {
    uint64_t v = 1;
    for (uint64_t n : f) {
        if (n != 0 && v > limit / n) return false;
        v *= n;
    }
    out = v;
    return v <= limit;
}
bool holds(id<MTLBuffer> b, uint64_t bytes) { return b != nil && (uint64_t)[b length] >= bytes; }
} // namespace

bool encode_residual_norm(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                          id<MTLBuffer> x, id<MTLBuffer> residual, id<MTLBuffer> w, id<MTLBuffer> b,
                          id<MTLBuffer> h, id<MTLBuffer> y, const FusedNormParams& p) {
    uint64_t n = 0;
    if (!enc || !pso || p.M <= 0 || p.D <= 0 || !(p.eps >= 0.0f)) return false;
    if (!mul_within({(uint64_t)p.M, (uint64_t)p.D}, (uint64_t)INT64_MAX / 4, n)) return false;
    const uint64_t row = (uint64_t)p.D * 4;
    if (!holds(x, n * 4) || !holds(residual, n * 4) || !holds(h, n * 4) || !holds(y, n * 2) || !holds(w, row)) return false;
    if (p.has_bias && !holds(b, row)) return false;
    const NSUInteger tpg = std::min<NSUInteger>(p.D >= 768 ? 256 : 128, [pso maxTotalThreadsPerThreadgroup]);
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:residual offset:0 atIndex:1];
    [enc setBuffer:w offset:0 atIndex:2];
    [enc setBuffer:(p.has_bias ? b : w) offset:0 atIndex:3];   // bound but never read without bias
    [enc setBuffer:h offset:0 atIndex:4];
    [enc setBuffer:y offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    return true;
}

bool encode_qkv_rope_scatter(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                             id<MTLBuffer> qkv, id<MTLBuffer> q, id<MTLBuffer> k_cache, id<MTLBuffer> v_cache,
                             const QkvRopeParams& p) {
    if (!enc || !pso || p.B < 0 || p.S < 0 || p.Hq <= 0 || p.Hkv <= 0 || p.D <= 0 || p.max_seq <= 0) return false;
    if (p.rope_dims < 0 || p.rope_dims > p.D || (p.rope_dims & 1) || (p.interleaved != 0 && p.interleaved != 1)) return false;
    if (p.pos_offset < 0 || p.pos_offset > p.max_seq || p.S > p.max_seq - p.pos_offset) return false;
    if (!std::isfinite(p.log2_theta)) return false;
    if (p.B == 0 || p.S == 0) return true;
    const uint64_t H = (uint64_t)p.Hq + 2ull * (uint64_t)p.Hkv;
    uint64_t tokens = 0, n_qkv = 0, n_q = 0, n_cache = 0, threads = 0;
    // the kernel indexes tokens, heads and units in 32-bit ints and element offsets in size_t
    if (!mul_within({(uint64_t)p.B, (uint64_t)p.S}, INT32_MAX, tokens) || H > INT32_MAX) return false;
    if (!mul_within({tokens, H, (uint64_t)p.D}, (uint64_t)INT64_MAX / 2, n_qkv) ||
        !mul_within({tokens, (uint64_t)p.Hq, (uint64_t)p.D}, (uint64_t)INT64_MAX / 2, n_q) ||
        !mul_within({(uint64_t)p.B, (uint64_t)p.Hkv, (uint64_t)p.max_seq, (uint64_t)p.D}, (uint64_t)INT64_MAX / 2, n_cache))
        return false;
    if (!holds(qkv, n_qkv * 2) || !holds(q, n_q * 2) || !holds(k_cache, n_cache * 2) || !holds(v_cache, n_cache * 2)) return false;
    const bool vec4 = ((p.D | p.rope_dims) & 3) == 0;
    const uint64_t units = vec4 ? (uint64_t)p.D / 4 : (uint64_t)p.rope_dims / 2 + (uint64_t)(p.D - p.rope_dims);
    if (!mul_within({units, H, tokens}, UINT32_MAX, threads)) return false;
    // one threadgroup = all heads of a token where they fit in 256 threads (shares the token's rows in cache)
    const NSUInteger maxt = std::min<NSUInteger>(256, [pso maxTotalThreadsPerThreadgroup]);
    const NSUInteger tx = (NSUInteger)std::min<uint64_t>(units, maxt);
    const NSUInteger ty = (NSUInteger)std::max<uint64_t>(1, std::min<uint64_t>(H, maxt / tx));
    [enc setComputePipelineState:pso];
    [enc setBuffer:qkv offset:0 atIndex:0];
    [enc setBuffer:q offset:0 atIndex:1];
    [enc setBuffer:k_cache offset:0 atIndex:2];
    [enc setBuffer:v_cache offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)units, (NSUInteger)H, (NSUInteger)tokens) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
    return true;
}

bool init_context(Context& ctx, const std::string& msl_source, const std::string& archive_path) {
    return init_context(ctx, msl_source, archive_path, MathMode::Fast);
}

bool init_context(Context& ctx, const std::string& msl_source, const std::string& archive_path, MathMode math) {
    @autoreleasepool {
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) {
            ctx.last_error = "MTLCreateSystemDefaultDevice returned nil";
            return false;
        }
        ctx.device_name = std::string([[ctx.device name] UTF8String]);
        ctx.queue = [ctx.device newCommandQueue];
        if (!ctx.queue) {
            ctx.last_error = "Failed to create MTLCommandQueue";
            return false;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            opts.mathMode = math == MathMode::Precise ? MTLMathModeSafe : MTLMathModeFast;
            if (math == MathMode::Precise)
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = math == MathMode::Fast;
#pragma clang diagnostic pop
        }
#else
        opts.fastMathEnabled = math == MathMode::Fast;
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
            ctx.has_metal4 = true;
        } else if (@available(macOS 15.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
            ctx.has_metal4 = false;
        } else if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
            ctx.has_metal4 = false;
        } else {
            opts.languageVersion = MTLLanguageVersion3_0;
            ctx.has_metal4 = false;
        }
#elif defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if ([[NSProcessInfo processInfo] operatingSystemVersion].majorVersion >= 26) {
            opts.languageVersion = (MTLLanguageVersion)(4u << 16);
            ctx.has_metal4 = true;
        } else if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
            ctx.has_metal4 = false;
        } else {
            opts.languageVersion = MTLLanguageVersion3_0;
            ctx.has_metal4 = false;
        }
#else
        if ([[NSProcessInfo processInfo] operatingSystemVersion].majorVersion >= 26) {
            opts.languageVersion = (MTLLanguageVersion)(4u << 16);
            ctx.has_metal4 = true;
        } else {
            opts.languageVersion = MTLLanguageVersion3_0;
            ctx.has_metal4 = false;
        }
#endif

        ctx.has_bf16 = detect_bf16(ctx.device);
        opts.preprocessorMacros = @{ @"TF_HAS_BF16": ctx.has_bf16 ? @1 : @0 };

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:msl_source.c_str()];
        if (!src) {
            ctx.last_error = "MSL source is not valid UTF-8";
            return false;
        }
        ctx.lib = [ctx.device newLibraryWithSource:src options:opts error:&err];
        if (!ctx.lib) {
            ctx.last_error = err ? std::string([[err localizedDescription] UTF8String])
                                 : "Unknown MSL compile error";
            return false;
        }

        // Open or create persistent MTLBinaryArchive for instant warm PSO loading
        ctx.archive_path = archive_path;
        ctx.archive_dirty = false;
        if (!archive_path.empty()) {
            MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
            NSString* ap = [NSString stringWithUTF8String:archive_path.c_str()];
            if ([[NSFileManager defaultManager] fileExistsAtPath:ap]) {
                bdesc.url = [NSURL fileURLWithPath:ap];
            }
            NSError* aerr = nil;
            ctx.archive = [ctx.device newBinaryArchiveWithDescriptor:bdesc error:&aerr];
            if (!ctx.archive) {
                // Corrupt or mismatched GPU/OS archive — start fresh
                bdesc.url = nil;
                ctx.archive = [ctx.device newBinaryArchiveWithDescriptor:bdesc error:nil];
            }
        }
        return true;
    }
}

void save_archive(Context& ctx) {
    @autoreleasepool {
        if (!ctx.archive || !ctx.archive_dirty || ctx.archive_path.empty()) return;
        // Unique, exclusively created temp file in the (private) cache dir, then atomic
        // rename: concurrent writers can never tear or clobber each other's archive.
        std::string tmpl = ctx.archive_path + ".XXXXXX";
        std::vector<char> tmp(tmpl.begin(), tmpl.end());
        tmp.push_back('\0');
        int fd = mkstemp(tmp.data());
        if (fd < 0) return;
        close(fd);
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp.data()]];
        NSError* err = nil;
        if ([ctx.archive serializeToURL:url error:&err] &&
            rename(tmp.data(), ctx.archive_path.c_str()) == 0) {
            ctx.archive_dirty = false;
        } else {
            unlink(tmp.data());
        }
    }
}

void destroy_context(Context& ctx) {
    @autoreleasepool {
        save_archive(ctx);
        ctx.archive = nil;
        ctx.lib = nil;
        ctx.queue = nil;
        ctx.device = nil;
    }
}

bool mmap_weights(Context& ctx, const std::string& path, MappedWeights& out, bool prefetch) {
    @autoreleasepool {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            ctx.last_error = "open() failed for weights: " + path;
            return false;
        }
        struct stat st {};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            ctx.last_error = "fstat() failed or empty weights: " + path;
            return false;
        }
        size_t page = (size_t)getpagesize();
        size_t raw_size = (size_t)st.st_size;
        {
            std::string verr;
            if (!validate_tfw_manifest(path + ".json", raw_size, verr)) {
                close(fd);
                ctx.last_error = verr;
                return false;
            }
        }
        size_t aligned = (raw_size + page - 1) & ~(page - 1);
        void* ptr = mmap(nullptr, aligned, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            close(fd);
            ctx.last_error = "mmap() failed for weights: " + path;
            return false;
        }
        if (prefetch) {
            madvise(ptr, raw_size, MADV_WILLNEED);
        }

        id<MTLBuffer> buf = [ctx.device newBufferWithBytesNoCopy:ptr
                                                          length:aligned
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
        if (!buf) {
            munmap(ptr, aligned);
            close(fd);
            ctx.last_error = "newBufferWithBytesNoCopy failed";
            return false;
        }
        out.ptr = ptr;
        out.size = aligned;
        out.raw_size = raw_size;
        out.fd = fd;
        out.buf = buf;
        return true;
    }
}

void unmap_weights(MappedWeights& w) {
    @autoreleasepool {
        w.buf = nil;
        if (w.ptr && w.ptr != MAP_FAILED) munmap(w.ptr, w.size);
        if (w.fd >= 0) close(w.fd);
        w.ptr = nullptr;
        w.size = 0;
        w.raw_size = 0;
        w.fd = -1;
    }
}

id<MTLComputePipelineState> make_pipeline(
    Context& ctx,
    NSString* fn_name,
    const int* int_consts,
    int n_int_consts,
    const bool* bool_consts,
    int n_bool_consts,
    int bool_base_idx,
    int int_base_idx
) {
    @autoreleasepool {
        NSError* err = nil;
        id<MTLFunction> fn = nil;
        if (n_int_consts > 0 || n_bool_consts > 0) {
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            for (int i = 0; i < n_int_consts; ++i) {
                [cv setConstantValue:&int_consts[i]
                                type:MTLDataTypeInt
                             atIndex:(NSUInteger)(int_base_idx + i)];
            }
            for (int i = 0; i < n_bool_consts; ++i) {
                [cv setConstantValue:&bool_consts[i]
                                type:MTLDataTypeBool
                             atIndex:(NSUInteger)(bool_base_idx + i)];
            }
            fn = [ctx.lib newFunctionWithName:fn_name constantValues:cv error:&err];
        } else {
            fn = [ctx.lib newFunctionWithName:fn_name];
        }
        if (!fn) {
            ctx.last_error = "MTLFunction not found: " + std::string([fn_name UTF8String]);
            return nil;
        }
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        if (ctx.archive) {
            desc.binaryArchives = @[ctx.archive];
        }
        id<MTLComputePipelineState> pso = [ctx.device newComputePipelineStateWithDescriptor:desc
                                                                                    options:MTLPipelineOptionNone
                                                                                 reflection:nil
                                                                                      error:&err];
        if (!pso) {
            ctx.last_error = "PSO failed for " + std::string([fn_name UTF8String]) + ": " +
                             (err ? std::string([[err localizedDescription] UTF8String]) : "unknown");
            return nil;
        }
        if (ctx.archive) {
            if ([ctx.archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) {
                ctx.archive_dirty = true;
            }
        }
        return pso;
    }
}

namespace {
struct Bf12PackParams {
    int N;
    int K;
    int esc_cap;
    int exact;  // 1: never round, make an escape instead
};

struct Bf12RawEsc {
    int row;
    uint16_t col;
    uint16_t val_bits;
};

static inline NSUInteger align256(NSUInteger v) {
    return (v + 255u) & ~255u;
}

constexpr int kEscCap = 4096;

// Weights that the 12-bit planes cannot hold: exponent 16 and more, or a bit in the lower mantissa.
// Stops soon after `cap`, so a matrix of an FP16 checkpoint costs almost nothing.
size_t count_bf12_escapes(const uint16_t* bits, size_t count, size_t cap) {
    constexpr size_t kBlock = 4096;
    size_t escapes = 0;
    for (size_t at = 0; at < count && escapes <= cap; at += kBlock) {
        const size_t end = std::min(count, at + kBlock);
        for (size_t i = at; i < end; ++i) escapes += (bits[i] & 0x4007u) != 0;
    }
    return escapes;
}
} // namespace

bool pack_bf12_pool(
    Context& ctx,
    id<MTLComputePipelineState> pso_pack,
    id<MTLBuffer> src_weights,
    const std::vector<Bf12Spec>& specs,
    Bf12Policy policy,
    Bf12Pool& out
) {
    @autoreleasepool {
        destroy_bf12_pool(out);
        if (!ctx.device || !ctx.queue || !pso_pack || !src_weights || specs.empty()) {
            return false;
        }
        if (const char* dis = std::getenv("TF_METAL_DISABLE_BF12")) {
            if (dis[0] == '1') {
                out.mats.resize(specs.size());
                out.ready = true;
                return true;
            }
        }

        const size_t n_mats = specs.size();
        const bool exact = policy == Bf12Policy::Exact;
        const auto* source = static_cast<const char*>(src_weights.contents);
        if (exact && !source) return false;
        std::vector<size_t> escapes(n_mats, 0);  // Exact only: counted here, compared with the kernel below
        out.mats.resize(n_mats);

        NSUInteger tot_hi8 = 0;
        NSUInteger tot_lo4 = 0;
        for (size_t i = 0; i < n_mats; ++i) {
            const auto& sp = specs[i];
            auto& m = out.mats[i];
            m.N = sp.N;
            m.K = sp.K;
            if (sp.N <= 0 || sp.K <= 0 || (sp.K & 7) != 0) {
                m.valid = false;
                continue;
            }
            if (exact) {
                escapes[i] = count_bf12_escapes(reinterpret_cast<const uint16_t*>(source + sp.src_off),
                                                (size_t)sp.N * (size_t)sp.K, kEscCap);
                if (escapes[i] > (size_t)kEscCap) continue;
            }
            m.hi8_off = tot_hi8;
            m.lo4_off = tot_lo4;
            tot_hi8 += align256((NSUInteger)sp.N * (NSUInteger)sp.K);
            tot_lo4 += align256((NSUInteger)sp.N * (NSUInteger)(sp.K >> 1));
            m.valid = true;
        }
        if (tot_hi8 == 0 || tot_lo4 == 0) {
            out.ready = true;
            return true;
        }

        out.b_hi8 = [ctx.device newBufferWithLength:tot_hi8 options:MTLResourceStorageModePrivate];
        out.b_lo4 = [ctx.device newBufferWithLength:tot_lo4 options:MTLResourceStorageModePrivate];
        if (!out.b_hi8 || !out.b_lo4) {
            destroy_bf12_pool(out);
            return false;
        }

        id<MTLBuffer> b_cnt = [ctx.device newBufferWithLength:std::max<size_t>(n_mats * sizeof(uint32_t), 16)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_raw = [ctx.device newBufferWithLength:n_mats * (size_t)kEscCap * sizeof(Bf12RawEsc)
                                                      options:MTLResourceStorageModeShared];
        if (!b_cnt || !b_raw) {
            destroy_bf12_pool(out);
            return false;
        }
        std::memset(b_cnt.contents, 0, n_mats * sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_pack];
        for (size_t i = 0; i < n_mats; ++i) {
            const auto& sp = specs[i];
            const auto& m = out.mats[i];
            if (!m.valid) continue;
            Bf12PackParams pp { sp.N, sp.K, kEscCap, exact ? 1 : 0 };
            NSUInteger pairs = (NSUInteger)sp.N * (NSUInteger)(sp.K >> 1);
            [enc setBuffer:src_weights offset:sp.src_off atIndex:0];
            [enc setBuffer:out.b_hi8 offset:m.hi8_off atIndex:1];
            [enc setBuffer:out.b_lo4 offset:m.lo4_off atIndex:2];
            [enc setBuffer:b_cnt offset:(NSUInteger)(i * sizeof(uint32_t)) atIndex:3];
            [enc setBuffer:b_raw offset:(NSUInteger)(i * (size_t)kEscCap * sizeof(Bf12RawEsc)) atIndex:4];
            [enc setBytes:&pp length:sizeof(pp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (cb.error) {
            destroy_bf12_pool(out);
            return false;
        }

        const uint32_t* cnts = (const uint32_t*)b_cnt.contents;
        const Bf12RawEsc* raw_all = (const Bf12RawEsc*)b_raw.contents;
        std::vector<int32_t> csr_ptr;
        std::vector<uint16_t> csr_col;
        std::vector<uint16_t> csr_val;

        for (size_t i = 0; i < n_mats; ++i) {
            auto& m = out.mats[i];
            if (!m.valid) continue;
            uint32_t c = cnts[i];
            if (exact && c != escapes[i]) {
                // The kernel rounded a weight that it should have kept.
                m.valid = false;
                continue;
            }
            if (c == 0) {
                m.n_esc = 0;
                continue;
            }
            if ((int)c > kEscCap) {
                // Too many outliers (>4096) — gracefully fall back to raw FP16 for this matrix!
                m.valid = false;
                m.n_esc = 0;
                continue;
            }
            const Bf12RawEsc* base = raw_all + i * (size_t)kEscCap;
            std::vector<Bf12RawEsc> sorted(base, base + c);
            std::sort(sorted.begin(), sorted.end(), [](const Bf12RawEsc& a, const Bf12RawEsc& b) {
                return (a.row != b.row) ? (a.row < b.row) : (a.col < b.col);
            });

            // Align sub-buffer offsets to 256 bytes
            while ((csr_ptr.size() * sizeof(int32_t)) & 255u) csr_ptr.push_back(0);
            while ((csr_col.size() * sizeof(uint16_t)) & 255u) csr_col.push_back(0);
            while ((csr_val.size() * sizeof(uint16_t)) & 255u) csr_val.push_back(0);

            m.esc_ptr_off = csr_ptr.size() * sizeof(int32_t);
            m.esc_col_off = csr_col.size() * sizeof(uint16_t);
            m.esc_val_off = csr_val.size() * sizeof(uint16_t);
            m.n_esc = (int)c;

            size_t p_base = csr_ptr.size();
            csr_ptr.resize(p_base + (size_t)m.N + 1, 0);
            int cur = 0;
            for (int r = 0; r < m.N; ++r) {
                csr_ptr[p_base + (size_t)r] = cur;
                while (cur < (int)c && sorted[(size_t)cur].row == r) {
                    csr_col.push_back(sorted[(size_t)cur].col);
                    csr_val.push_back(sorted[(size_t)cur].val_bits);
                    ++cur;
                }
            }
            csr_ptr[p_base + (size_t)m.N] = cur;
        }

        if (csr_ptr.empty()) csr_ptr.push_back(0);
        if (csr_col.empty()) csr_col.push_back(0);
        if (csr_val.empty()) csr_val.push_back(0);

        out.b_esc_ptr = [ctx.device newBufferWithBytes:csr_ptr.data()
                                                length:std::max<size_t>(csr_ptr.size() * sizeof(int32_t), 16)
                                               options:MTLResourceStorageModeShared];
        out.b_esc_col = [ctx.device newBufferWithBytes:csr_col.data()
                                                length:std::max<size_t>(csr_col.size() * sizeof(uint16_t), 16)
                                               options:MTLResourceStorageModeShared];
        out.b_esc_val = [ctx.device newBufferWithBytes:csr_val.data()
                                                length:std::max<size_t>(csr_val.size() * sizeof(uint16_t), 16)
                                               options:MTLResourceStorageModeShared];
        if (!out.b_esc_ptr || !out.b_esc_col || !out.b_esc_val) {
            destroy_bf12_pool(out);
            return false;
        }
        out.ready = true;
        return true;
    }
}

void bf12_pool_stats(const Bf12Pool& pool, int* out) {
    out[0] = out[2] = 0;
    out[1] = (int)pool.mats.size();
    for (const auto& m : pool.mats) {
        if (!m.valid) continue;
        ++out[0];
        out[2] += m.n_esc;
    }
}

void destroy_bf12_pool(Bf12Pool& pool) {
    @autoreleasepool {
        pool.b_hi8 = nil;
        pool.b_lo4 = nil;
        pool.b_esc_ptr = nil;
        pool.b_esc_col = nil;
        pool.b_esc_val = nil;
        pool.mats.clear();
        pool.ready = false;
    }
}

static bool m4_env_disabled() {
    const char* v = std::getenv("TF_METAL_DISABLE_M4");
    return v && v[0] == '1' && v[1] == '\0';
}

static inline bool m4_epi_is_paired(int epi) {
    return epi == M4_EPI_GLU || epi == M4_EPI_SWIGLU ||
           epi == M4_EPI_GEGLU_TANH || epi == M4_EPI_GEGLU_EXACT;
}

struct M4Tile { int m, n, simdgroups, splits; };

// The tile that wastes the fewest rows, weighted by its cost per row: every row of tiles reads W again,
// which older GPUs without a cache for it (before Apple9) pay for more. Weights measured on M1 and M3 Pro.
static M4Tile m4_tile(bool apple9, int M, int N, int K, bool allow_split) {
    // Few rows leave the GPU short of threadgroups; cutting K into parts gives it more.
    const bool split = allow_split && N <= 1024 && (K >= 2048 ? M <= 190 : K >= 512 && M <= 50);
    if (!split && M > 50 && N <= 768 && K <= 768) return { 32, 32, 4, 1 };
    struct Option { M4Tile tile; float cost[2]; };
    static constexpr Option options[] = {
        { {  8, 32, 1, 1 }, { 1.30f, 1.10f } },
        { { 16, 16, 1, 1 }, { 1.10f, 1.00f } },
        { { 24, 16, 1, 1 }, { 1.05f, 1.10f } },
        { { 32, 16, 1, 1 }, { 1.00f, 1.00f } },
        { { 64, 16, 2, 1 }, { 0.90f, 0.92f } },
    };
    M4Tile best = {};
    float best_cost = INFINITY;
    for (const Option& o : options) {
        if (split ? o.tile.m > 16 : o.tile.m > 32 && M <= 64) break;
        const float cost = o.cost[apple9] * float((M + o.tile.m - 1) / o.tile.m * o.tile.m);
        if (cost < best_cost) { best_cost = cost; best = o.tile; }
    }
    if (split) best.splits = 4;
    return best;
}

BlockTile block_tile(bool apple9, int M, int N, int K, bool paired, bool fp32) {
    const size_t outputs = (size_t)(paired ? 2 * N : N), x = (size_t)M * K, w = outputs * K;
    if (M <= 8 || K % 16) return {};
    if (apple9) {
        if (fp32) return { 3, 2, K % 32 ? 2 : 4, 1, false };
        // For the other numbers of rows the older tiles are as fast.
        if (K % 32) return K >= 256 && M <= 96 ? BlockTile{ 4, 2, 2, 4, false } : K < 256 && M > 700 ? BlockTile{ 4, 2, 2, 1, false } : BlockTile{};
        // The older tiles compute the rows of a whole tile. Where 64 divides the rows, nothing is lost by that.
        if (M > 300) return M % 64 ? BlockTile{ 4, 2, 4, 1, false } : BlockTile{};
        return { 2, 2, 4, M <= 200 && K >= 256 ? 4 : 1, false };
    }
    if (std::min(x, w) > (fp32 ? 2200000 : 4500000)) return {}; // no cache holds X or W
    const bool down = (size_t)M < outputs;                      // the larger of the two is read once
    if (fp32 && M > 1100) return {}; // Apple's own product takes many rows as fast
    if (fp32) return { 3, paired ? 2 : 4, 2, 1, down };
    if (K % 32) return { 4, 2, 2, M <= 48 && K >= 256 ? 4 : 1, down };
    if (M <= 48 && K >= 256) return { 2, 2, 4, 4, down };
    if (M <= 160 || w <= 200000) return { 2, 2, 4, 1, down };
    if (down && !paired) return { 2, 3, 4, 1, true };
    return { 3, 2, 4, 1, down };
}

bool dispatch_blocks(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, const BlockTile& t, int M, int N, bool paired) {
    if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < (NSUInteger)(32 * t.parts)) return false;
    const int wide = paired ? 8 : 8 * t.outputs, high = 8 * t.rows;
    const NSUInteger across = (NSUInteger)((N + wide - 1) / wide), deep = (NSUInteger)((M + high - 1) / high);
    [enc setComputePipelineState:pso];
    [enc setThreadgroupMemoryLength:t.parts > 1 ? (NSUInteger)(t.parts * t.rows * t.outputs * 256) : 16 atIndex:0];
    [enc dispatchThreadgroups:t.down ? MTLSizeMake(deep, across, 1) : MTLSizeMake(across, deep, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)(32 * t.parts), 1, 1)];
    return true;
}

bool M4Gemm::init(const Context& parent_ctx) {
    @autoreleasepool {
        ready = false;
        if (!parent_ctx.has_metal4 || !parent_ctx.device || m4_env_disabled()) {
            return false;
        }
        std::string path = resolve_shader_path(nullptr, "tf_metal4_gemm.metal", "");
        if (path.empty()) return false;
        std::string src, own;
        std::string err;
        if (!read_text_file(path.substr(0, path.find_last_of('/') + 1) + "tf_metal_blocks.metal", src, err) || !read_text_file(path, own, err)) return false;
        src += "\n" + own;

        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : src) { h ^= c; h *= 1099511628211ULL; }
        char hex[20];
        snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);
        std::string arch = archive_cache_path(std::string("m4_gemm_") + hex + ".metallib");
        if (!init_context(m4_ctx, src, arch)) {
            return false;
        }
        if (!m4_ctx.has_metal4) {
            destroy_context(m4_ctx);
            return false;
        }
        ready = true;
        return true;
    }
}

void M4Gemm::save_archive() {
    if (ready) tfmetal::save_archive(m4_ctx);
}

void M4Gemm::destroy() {
    @autoreleasepool {
        if (ready) {
            tfmetal::save_archive(m4_ctx);
        }
        pso_cache.clear();
        splitk_scratch = nil;
        splitk_cap_bytes = 0;
        if (ready) {
            destroy_context(m4_ctx);
            ready = false;
        }
    }
}

bool M4Gemm::encode(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> X, NSUInteger x_off,
    id<MTLBuffer> W, NSUInteger w_off,
    id<MTLBuffer> bias, NSUInteger b_off, bool has_bias,
    id<MTLBuffer> out, NSUInteger out_off,
    int M, int N, int K,
    int epi,
    float scale,
    bool bias_f16,
    bool allow_splitk)
{
    if (!ready || !enc || M <= 0 || N <= 0 || K <= 0) return false;
    if (fp32) bias_f16 = false;

    // m4_gemm_rows is made for one number of rows, the other kernels for all.
    auto get_pso = [&](const char* name, bool use_bias, int rows = 0, int loads = 0, bool down = false, bool two = false) -> id<MTLComputePipelineState> {
        std::string key = std::string(name) + "/" + std::to_string(epi) + (use_bias ? "b" : "") + (bias_f16 ? "h" : "") + (down ? "d" : "") + (two ? "t" : "");
        if (rows) key += "/" + std::to_string(rows) + "x" + std::to_string(loads);
        auto it = pso_cache.find(key);
        if (it != pso_cache.end()) return it->second;
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        int32_t c_epi = (int32_t)epi;
        bool c_hb = use_bias;
        bool c_bf16 = bias_f16;
        [cv setConstantValue:&c_epi type:MTLDataTypeInt atIndex:0];
        [cv setConstantValue:&c_hb type:MTLDataTypeBool atIndex:1];
        [cv setConstantValue:&c_bf16 type:MTLDataTypeBool atIndex:2];
        [cv setConstantValue:&down type:MTLDataTypeBool atIndex:5];
        [cv setConstantValue:&two type:MTLDataTypeBool atIndex:6];
        if (rows) {
            [cv setConstantValue:&rows type:MTLDataTypeInt atIndex:3];
            [cv setConstantValue:&loads type:MTLDataTypeInt atIndex:4];
        }
        NSError* err = nil;
        NSString* ns_name = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [m4_ctx.lib newFunctionWithName:ns_name constantValues:cv error:&err];
        if (!fn) return nil;
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        if (m4_ctx.archive) desc.binaryArchives = @[m4_ctx.archive];
        id<MTLComputePipelineState> pso = [m4_ctx.device newComputePipelineStateWithDescriptor:desc
                                                                                       options:MTLPipelineOptionNone
                                                                                    reflection:nil
                                                                                         error:&err];
        if (!pso) return nil;
        if (m4_ctx.archive) {
            NSError* aerr = nil;
            if ([m4_ctx.archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                m4_ctx.archive_dirty = true;
            }
        }
        pso_cache[key] = pso;
        return pso;
    };

    struct M4Params { int M, N, K; float scale; };
    M4Params params{ M, N, K, scale };
    id<MTLBuffer> bias_or_any = has_bias && bias ? bias : out;
    const NSUInteger bias_off = has_bias && bias ? b_off : 0;

    // 8 rows of 512 values are the only ones that a tile takes faster (M1).
    if (!fp32 && M <= 8 && K % 128 == 0 && !(M == 8 && K == 512) && (x_off | w_off) % 8 == 0) {
        id<MTLComputePipelineState> pso = get_pso("m4_gemm_rows", has_bias, M, K % 512 == 0 ? 4 : K % 256 == 0 ? 2 : 1);
        if (!pso) return false;
        [enc setComputePipelineState:pso];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:W offset:w_off atIndex:1];
        [enc setBuffer:bias_or_any offset:bias_off atIndex:2];
        [enc setBuffer:out offset:out_off atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(m4_epi_is_paired(epi) ? N : (N + 1) / 2), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return true;
    }

    const bool paired = m4_epi_is_paired(epi), apple9 = [m4_ctx.device supportsFamily:MTLGPUFamilyApple9];
    const BlockTile t = blocks && x_off % (fp32 ? 8 : 4) == 0 ? block_tile(apple9, M, N, K, paired, fp32) : BlockTile{};
    if (t.rows) {
        char name[48];
        snprintf(name, sizeof(name), "m4_gemm_blocks_%s_%dx%dx%d_%d", fp32 ? "float" : "half", t.rows, t.outputs, t.unit, t.parts);
        const bool wide_out = fp32 || epi == M4_EPI_RESIDUAL || epi == M4_EPI_FLOAT, two = N % 2 == 0 && out_off % (wide_out ? 8 : 4) == 0;
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:W offset:w_off atIndex:1];
        [enc setBuffer:bias_or_any offset:bias_off atIndex:2];
        [enc setBuffer:out offset:out_off atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        if (dispatch_blocks(enc, get_pso(name, has_bias, 0, 0, t.down, two), t, M, N, paired)) return true;
    }
    if (fp32) return false;

    const size_t part_bytes = (size_t)(paired ? 2 : 1) * (size_t)M * (size_t)N * sizeof(float);
    M4Tile tile = m4_tile(apple9, M, N, K, allow_splitk);
    if (tile.splits > 1 && tile.splits * part_bytes > splitk_cap_bytes) {
        const NSUInteger bytes = std::max<NSUInteger>(tile.splits * part_bytes, 1024 * 1024);
        if (id<MTLBuffer> scratch = [m4_ctx.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate]) {
            splitk_scratch = scratch;
            splitk_cap_bytes = bytes;
        } else {
            tile = m4_tile(apple9, M, N, K, false);
        }
    }
    const bool split = tile.splits > 1;
    char name[48];
    snprintf(name, sizeof(name), split ? "m4_gemm_splitk4_%dx%d_%d" : "m4_gemm_%dx%d_%d", tile.m, tile.n, tile.simdgroups);
    id<MTLComputePipelineState> pso = get_pso(name, has_bias && !split);
    id<MTLComputePipelineState> pso_reduce = split ? get_pso("m4_gemm_splitk4_reduce", has_bias) : nil;
    if (!pso || (split && !pso_reduce)) return false;

    [enc setComputePipelineState:pso];
    [enc setBuffer:X offset:x_off atIndex:0];
    [enc setBuffer:W offset:w_off atIndex:1];
    if (split) {
        [enc setBuffer:splitk_scratch offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
    } else {
        [enc setBuffer:bias_or_any offset:bias_off atIndex:2];
        [enc setBuffer:out offset:out_off atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + tile.n - 1) / tile.n), (NSUInteger)((M + tile.m - 1) / tile.m),
                                          (NSUInteger)tile.splits)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)(32 * tile.simdgroups), 1, 1)];
    if (split) {
        [enc setComputePipelineState:pso_reduce];
        [enc setBuffer:splitk_scratch offset:0 atIndex:0];
        [enc setBuffer:bias_or_any offset:bias_off atIndex:1];
        [enc setBuffer:out offset:out_off atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    return true;
}

} // namespace tfmetal

extern "C" {

void tf_metal_core_set_archive_dir(const char* dir) {
    std::lock_guard<std::mutex> lock(tfmetal::g_archive_dir_mu);
    tfmetal::g_archive_dir = (dir && dir[0] == '/') ? dir : "";
}

const char* tf_metal_core_device_name() {
    // Computed once; never rewritten, so returned pointers stay valid across threads.
    static const std::string cached_name = [] {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            return dev ? std::string([[dev name] UTF8String]) : std::string();
        }
    }();
    return cached_name.c_str();
}

int tf_metal_core_has_bf16() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return tfmetal::detect_bf16(dev) ? 1 : 0;
    }
}

int tf_metal_core_has_metal4() {
    @autoreleasepool {
        return tfmetal::detect_metal4() ? 1 : 0;
    }
}

int tf_metal_core_probe_metal() {
    @autoreleasepool {
        tfmetal::Context ctx;
        const std::string probe_msl =
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void tf_probe_noop(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "    if (i == 0) x[0] = x[0] + 1.0f;\n"
            "}\n";
        if (!tfmetal::init_context(ctx, probe_msl)) {
            return 0;
        }
        id<MTLComputePipelineState> pso = tfmetal::make_pipeline(ctx, @"tf_probe_noop");
        int ok = (pso != nil) ? 1 : 0;
        tfmetal::destroy_context(ctx);
        return ok;
    }
}

const char* tf_metal_core_resolve_shader(const char* filename, const char* engine_subdir) {
    static thread_local std::string resolved;
    resolved = tfmetal::resolve_shader_path(nullptr, filename, engine_subdir);
    return resolved.c_str();
}

int tf_metal_core_compile_msl_files(const char* const* paths, int n_paths, char* err_buf, int err_cap) {
    @autoreleasepool {
        if (err_buf && err_cap > 0) err_buf[0] = '\0';
        if (!paths || n_paths <= 0) {
            if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "No MSL paths provided");
            return 0;
        }
        std::string combined;
        std::string read_err;
        for (int i = 0; i < n_paths; ++i) {
            std::string part;
            if (!paths[i] || !tfmetal::read_text_file(paths[i], part, read_err)) {
                if (err_buf && err_cap > 0) {
                    snprintf(err_buf, (size_t)err_cap, "%s",
                             read_err.empty() ? "Null shader path" : read_err.c_str());
                }
                return 0;
            }
            if (!combined.empty()) combined.push_back('\n');
            combined += part;
        }
        tfmetal::Context ctx;
        bool ok = tfmetal::init_context(ctx, combined);
        if (!ok && err_buf && err_cap > 0) {
            snprintf(err_buf, (size_t)err_cap, "%s", ctx.last_error.c_str());
        }
        tfmetal::destroy_context(ctx);
        return ok ? 1 : 0;
    }
}

int tf_metal_core_validate_tfw(const char* tfw_path, char* err_buf, int err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    std::string err;
    struct stat st {};
    if (!tfw_path || tfw_path[0] == '\0') {
        err = "Null or empty .tfw path";
    } else if (stat(tfw_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = std::string("Cannot stat .tfw file: ") + tfw_path;
    } else if (tfmetal::validate_tfw_manifest(std::string(tfw_path) + ".json", (size_t)st.st_size, err)) {
        return 1;
    }
    if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "%s", err.c_str());
    return 0;
}

} // extern "C"

#define TF_PYWATCH(name) tf_metal_core_pywatch_##name
#include "../common/tf_pywatch.h"

#include "../common/tf_lists.h"
#include "tf_photo_host.h"

extern "C" {

// Resizes, crops and normalizes photos in host memory (tfphoto::Call). 0: written. 1: nothing was written, since the libraries of the
// host might round a weight the other way. -1: an error, described in err_buf.
int tf_metal_core_photos(const void* calls, int n, char* err_buf, int err_cap) {
    static tfphoto::HostPhotos photos;
    std::string err;
    const int state = photos.run(static_cast<const tfphoto::Call*>(calls), n, err);
    if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "%s", err.c_str());
    return state;
}

// Nested Python lists of the FP16 numbers in `values` (see tf_lists.h). The caller holds the lock of the interpreter.
void* tf_metal_core_list(const void* python, void* const* floats, const uint16_t* values, const int64_t* shape, int dims) {
    return tfphoto::list_of(*static_cast<const tfphoto::Interpreter*>(python), floats, values, shape, dims);
}

// The same numbers written into lists of that shape that exist already. 0: nothing was written, since the lists are others.
int tf_metal_core_write_lists(const void* python, void* const* floats, const uint16_t* values, const int64_t* shape, int dims, void* list) {
    std::vector<void**> rows;
    if (!tfphoto::rows_of(*static_cast<const tfphoto::Interpreter*>(python), list, shape, dims, rows)) return 0;
    const int64_t size = shape[dims - 1], count = (int64_t)rows.size(), some = std::max<int64_t>(1, (1 << 15) / std::max<int64_t>(size, 1));
    void*** const at = rows.data();
    dispatch_apply((size_t)((count + some - 1) / some), DISPATCH_APPLY_AUTO, ^(size_t part) {
        for (int64_t r = (int64_t)part * some; r < std::min(count, ((int64_t)part + 1) * some); ++r) tfphoto::write_row(floats, values + r * size, size, at[r]);
    });
    return 1;
}

// Copies a few bytes out of a buffer that host and GPU share, such as the storage of an MPS tensor. 0: it is not one, nothing was copied.
int tf_metal_core_read(void* buffer, uint64_t offset, uint64_t bytes, void* to) {
    id<MTLBuffer> from = (__bridge id<MTLBuffer>)buffer;
    if (from.storageMode != MTLStorageModeShared || offset + bytes > from.length) return 0;
    std::memcpy(to, static_cast<const char*>(from.contents) + offset, bytes);
    return 1;
}

// What the host does as soon as the next call of this thread has sent the GPU everything. nullptr: nothing.
void tf_metal_core_while_waiting(void (*work)()) { tfmetal::while_waiting = work; }

} // extern "C"
