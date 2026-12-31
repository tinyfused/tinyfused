// SPDX-License-Identifier: MIT
// Tells in microseconds whether a PyTorch model is still the one that was packed.
//
// The core of each backend includes this file once, with its own prefix for the exported functions:
//   #define TF_PYWATCH(name) tf_metal_core_pywatch_##name
#pragma once

#ifndef TF_PYWATCH
#error "define TF_PYWATCH(name) before this file"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <sys/types.h>
#include <vector>

// =========================================================================
// Official PEP 699 CPython 3.12+ dict/type watcher & fast tensor validator
// Resolved purely via dlsym(RTLD_DEFAULT, ...) — zero Python.h dependency,
// zero struct-offset assumptions, called under the GIL via ctypes.PyDLL.
// =========================================================================
namespace {
using PyDictWatchCb_t = int (*)(int, void*, void*, void*);
using PyTypeWatchCb_t = int (*)(void*);

struct PyWatchApi {
    int (*dict_add_watcher)(PyDictWatchCb_t) = nullptr;
    int (*dict_watch)(int, void*) = nullptr;
    int (*type_add_watcher)(PyTypeWatchCb_t) = nullptr;
    int (*type_watch)(int, void*) = nullptr;
    ssize_t (*list_size)(void*) = nullptr;
    void* (*list_get_item)(void*, ssize_t) = nullptr;
    void (*dec_ref)(void*) = nullptr;
    void* (*err_occurred)(void) = nullptr;
    void (*err_clear)(void) = nullptr;
    void* (*generic_get_dict)(void*, void*) = nullptr;
    void* (*obj_type)(void*) = nullptr;
    void* (*call_one_arg)(void*, void*) = nullptr;
    int (*rich_compare_bool)(void*, void*, int) = nullptr;
    void* (*type_get_slot)(void*, int) = nullptr;
    unsigned long (*type_get_flags)(void*) = nullptr;
    ssize_t (*set_size)(void*) = nullptr;
    void* (*function_get_code)(void*) = nullptr;
    int dict_wid = -1;
    int type_wid = -1;
    int ready = 0; // 0=uninit, 1=ok, -1=unavailable
};

static PyWatchApi g_pyw;
static std::atomic<unsigned long long> g_pyw_gen{1};

static int pyw_dict_cb(int, void*, void*, void*) {
    g_pyw_gen.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

static int pyw_type_cb(void*) {
    g_pyw_gen.fetch_add(1, std::memory_order_relaxed);
    return 0;
}
} // namespace

extern "C" {

int TF_PYWATCH(init)(void) {
    if (g_pyw.ready != 0) return g_pyw.ready > 0 ? 1 : 0;
    auto sym = [](const char* n) { return dlsym(RTLD_DEFAULT, n); };
    g_pyw.dict_add_watcher = reinterpret_cast<decltype(g_pyw.dict_add_watcher)>(sym("PyDict_AddWatcher"));
    g_pyw.dict_watch       = reinterpret_cast<decltype(g_pyw.dict_watch)>(sym("PyDict_Watch"));
    g_pyw.type_add_watcher = reinterpret_cast<decltype(g_pyw.type_add_watcher)>(sym("PyType_AddWatcher"));
    g_pyw.type_watch       = reinterpret_cast<decltype(g_pyw.type_watch)>(sym("PyType_Watch"));
    g_pyw.list_size        = reinterpret_cast<decltype(g_pyw.list_size)>(sym("PyList_Size"));
    g_pyw.list_get_item    = reinterpret_cast<decltype(g_pyw.list_get_item)>(sym("PyList_GetItem"));
    g_pyw.dec_ref          = reinterpret_cast<decltype(g_pyw.dec_ref)>(sym("Py_DecRef"));
    g_pyw.err_occurred     = reinterpret_cast<decltype(g_pyw.err_occurred)>(sym("PyErr_Occurred"));
    g_pyw.err_clear        = reinterpret_cast<decltype(g_pyw.err_clear)>(sym("PyErr_Clear"));
    g_pyw.generic_get_dict = reinterpret_cast<decltype(g_pyw.generic_get_dict)>(sym("PyObject_GenericGetDict"));
    g_pyw.obj_type         = reinterpret_cast<decltype(g_pyw.obj_type)>(sym("PyObject_Type"));
    g_pyw.call_one_arg     = reinterpret_cast<decltype(g_pyw.call_one_arg)>(sym("PyObject_CallOneArg"));
    g_pyw.rich_compare_bool = reinterpret_cast<decltype(g_pyw.rich_compare_bool)>(sym("PyObject_RichCompareBool"));
    g_pyw.type_get_slot    = reinterpret_cast<decltype(g_pyw.type_get_slot)>(sym("PyType_GetSlot"));
    g_pyw.type_get_flags   = reinterpret_cast<decltype(g_pyw.type_get_flags)>(sym("PyType_GetFlags"));
    g_pyw.set_size         = reinterpret_cast<decltype(g_pyw.set_size)>(sym("PySet_Size"));
    g_pyw.function_get_code = reinterpret_cast<decltype(g_pyw.function_get_code)>(sym("PyFunction_GetCode"));

    if (!g_pyw.dict_add_watcher || !g_pyw.dict_watch || !g_pyw.type_add_watcher || !g_pyw.type_watch ||
        !g_pyw.list_size || !g_pyw.list_get_item || !g_pyw.dec_ref || !g_pyw.err_occurred || !g_pyw.err_clear ||
        !g_pyw.generic_get_dict || !g_pyw.obj_type) {
        g_pyw.ready = -1;
        return 0;
    }
    g_pyw.dict_wid = g_pyw.dict_add_watcher(pyw_dict_cb);
    if (g_pyw.dict_wid < 0) {
        if (g_pyw.err_occurred()) g_pyw.err_clear();
        g_pyw.ready = -1;
        return 0;
    }
    g_pyw.type_wid = g_pyw.type_add_watcher(pyw_type_cb);
    if (g_pyw.type_wid < 0) {
        if (g_pyw.err_occurred()) g_pyw.err_clear();
        g_pyw.ready = -1;
        return 0;
    }
    g_pyw.ready = 1;
    return 1;
}

unsigned long long TF_PYWATCH(gen)(void) {
    return g_pyw_gen.load(std::memory_order_relaxed);
}

int TF_PYWATCH(dict)(void* dict_obj) {
    if (g_pyw.ready != 1 || !dict_obj) return 0;
    if (g_pyw.dict_watch(g_pyw.dict_wid, dict_obj) != 0) {
        if (g_pyw.err_occurred()) g_pyw.err_clear();
        return 0;
    }
    return 1;
}

int TF_PYWATCH(type)(void* type_obj) {
    if (g_pyw.ready != 1 || !type_obj) return 0;
    if (g_pyw.type_watch(g_pyw.type_wid, type_obj) != 0) {
        if (g_pyw.err_occurred()) g_pyw.err_clear();
        return 0;
    }
    return 1;
}

int TF_PYWATCH(check_vars)(void* modules_list, void* types_list, void* vars_list) {
    if (g_pyw.ready != 1 || !modules_list || !types_list || !vars_list) return -1;
    const ssize_t n = g_pyw.list_size(modules_list);
    if (n < 0 || g_pyw.list_size(types_list) != n || g_pyw.list_size(vars_list) != n) {
        if (g_pyw.err_occurred()) g_pyw.err_clear();
        return -1;
    }
    for (ssize_t i = 0; i < n; ++i) {
        void* m = g_pyw.list_get_item(modules_list, i);
        void* t = g_pyw.obj_type(m);
        if (!t) { g_pyw.err_clear(); return -1; }
        bool ok_t = (t == g_pyw.list_get_item(types_list, i));
        g_pyw.dec_ref(t);
        if (!ok_t) return 0;
        void* d = g_pyw.generic_get_dict(m, nullptr);
        if (!d) { g_pyw.err_clear(); return -1; }
        bool ok_d = (d == g_pyw.list_get_item(vars_list, i));
        g_pyw.dec_ref(d);
        if (!ok_d) return 0;
    }
    return 1;
}

// Fast tensor property check using direct tp_descr_get (for getset_descriptor) + PyObject_CallOneArg (for method_descriptor).
// Zero list allocs, zero MRO lookups, zero method-wrapper tuple allocs.
// Returns: 2 = all 7 match, 1 = layout (0..4) matches but ptr/version (5..6) changed, 0 = layout mismatch, -1 = fallback.
int TF_PYWATCH(check_tensors)(
    void* tensors_list, void* types_list, void* fns_list, void* expected_lists)
{
    if (g_pyw.ready != 1 || !g_pyw.call_one_arg || !g_pyw.rich_compare_bool || !g_pyw.type_get_slot ||
        !tensors_list || !types_list || !fns_list || !expected_lists) {
        return -1;
    }
    const ssize_t n = g_pyw.list_size(tensors_list);
    if (n < 0 || g_pyw.list_size(types_list) != n ||
        g_pyw.list_size(fns_list) != 7 || g_pyw.list_size(expected_lists) != 7) {
        if (g_pyw.err_occurred()) g_pyw.err_clear();
        return -1;
    }
    using DescrGetFn = void* (*)(void*, void*, void*);
    constexpr int kPyTpDescrGet = 54; // Official CPython Limited ABI slot Py_tp_descr_get (since 3.4)
    void* fns[7];
    void* exps[7];
    DescrGetFn dget[7] = {};
    for (int k = 0; k < 7; ++k) {
        fns[k] = g_pyw.list_get_item(fns_list, k);
        exps[k] = g_pyw.list_get_item(expected_lists, k);
        if (!fns[k] || !exps[k] || g_pyw.list_size(exps[k]) != n) {
            if (g_pyw.err_occurred()) g_pyw.err_clear();
            return -1;
        }
        // Indices 0 (shape), 2 (dtype), 4 (requires_grad), 6 (_version) are getset_descriptors.
        if ((k & 1) == 0) {
            void* ft = g_pyw.obj_type(fns[k]);
            if (!ft) { g_pyw.err_clear(); return -1; }
            dget[k] = reinterpret_cast<DescrGetFn>(g_pyw.type_get_slot(ft, kPyTpDescrGet));
            g_pyw.dec_ref(ft);
            if (!dget[k]) {
                if (g_pyw.err_occurred()) g_pyw.err_clear();
                return -1;
            }
        }
    }
    bool changed = false;
    for (ssize_t i = 0; i < n; ++i) {
        void* x = g_pyw.list_get_item(tensors_list, i);
        void* xt = g_pyw.obj_type(x);
        if (!xt) { g_pyw.err_clear(); return -1; }
        const bool same_t = (xt == g_pyw.list_get_item(types_list, i));
        if (!same_t) { g_pyw.dec_ref(xt); return 0; }
        for (int k = 0; k < 5; ++k) {
            void* v = dget[k] ? dget[k](fns[k], x, xt) : g_pyw.call_one_arg(fns[k], x);
            if (!v) { g_pyw.dec_ref(xt); g_pyw.err_clear(); return -1; }
            void* exp = g_pyw.list_get_item(exps[k], i);
            const int eq = (v == exp) ? 1 : g_pyw.rich_compare_bool(v, exp, 2); // Py_EQ == 2
            g_pyw.dec_ref(v);
            if (eq < 0) { g_pyw.dec_ref(xt); g_pyw.err_clear(); return -1; }
            if (eq == 0) { g_pyw.dec_ref(xt); return 0; }
        }
        if (!changed) {
            for (int k = 5; k < 7; ++k) {
                void* v = dget[k] ? dget[k](fns[k], x, xt) : g_pyw.call_one_arg(fns[k], x);
                if (!v) { g_pyw.dec_ref(xt); g_pyw.err_clear(); return -1; }
                void* exp = g_pyw.list_get_item(exps[k], i);
                const int eq = (v == exp) ? 1 : g_pyw.rich_compare_bool(v, exp, 2);
                g_pyw.dec_ref(v);
                if (eq < 0) { g_pyw.dec_ref(xt); g_pyw.err_clear(); return -1; }
                if (eq == 0) { changed = true; break; }
            }
        }
        g_pyw.dec_ref(xt);
    }
    return changed ? 1 : 2;
}

} // extern "C"

namespace {

struct TensorLayoutProbe {
    std::atomic<int> state{0}; // 0=not calibrated, 1=ok
    int off_thp_borrow = -1;
    int off_thp_impl = -1;
    int off_ss = -1;             // TensorImpl::sizes_and_strides_ (size_t ndim + int64_t[10])
    int off_storage_offset = -1; // TensorImpl::storage_offset_ (int64_t)
    int off_storage = -1;        // TensorImpl::storage_ (StorageImpl*)
    int off_storage_data = -1;   // StorageImpl::data_ptr_.ptr_ (void*)
    int off_version = -1;        // TensorImpl::version_counter_ (VersionCounter*)
    int off_ver_u32 = -1;        // VersionCounter::version_ (atomic<uint32_t>)
    int off_dtype = -1;          // TensorImpl::data_type_ (uint16_t)
    int off_key_set = -1;        // TensorImpl::key_set_ (uint64_t)
    int off_autograd_meta = -1;  // TensorImpl::autograd_meta_ (AutogradMetaInterface*)
    int off_req_grad = -1;       // AutogradMeta::requires_grad_ (uint8_t)
    int off_extra_meta = -1;     // TensorImpl::extra_meta_ (void*)
};

static TensorLayoutProbe g_tprobe;

static inline bool is_plausible_ptr(uintptr_t v) {
    return v >= 0x10000ULL && (v & 7ULL) == 0ULL;
}

template <typename T>
static inline T rd_at(const void* base, int off) {
    T v{};
    std::memcpy(&v, static_cast<const char*>(base) + off, sizeof(T));
    return v;
}

struct FastTensorEntry {
    void* pyobj;
    void* expected_type;
    void* expected_impl;
    void* expected_storage;
    void* expected_data_ptr;
    void* expected_ver_ptr;
    void* expected_autograd_meta;
    int64_t expected_storage_offset;
    uint64_t expected_key_set;
    uint32_t expected_ver;
    uint16_t expected_dtype;
    uint8_t expected_ndim;
    uint8_t expected_req_grad;
    uint8_t has_ver;
    int64_t expected_ss[10];
};

struct FastTensorWatch {
    std::vector<FastTensorEntry> entries;
};

constexpr size_t kFetchAhead = 4; // tensors or layers

// What the watchers do not report about the layers of one model. The caller keeps all of these objects alive.
struct ModelWatch {
    struct Layer {
        const char* object;
        const void* type;
        const void* attributes;
    };
    struct Method {
        void* function;
        const void* code;
    };
    std::vector<Layer> layers;
    std::vector<void*> lists; // without items
    std::vector<void*> sets;
    std::vector<Method> methods;
};

constexpr int kObjectType = 8;                     // PyObject::ob_type
constexpr int kManagedDict = -24;                  // MANAGED_DICT_OFFSET, for a type with the flag below
constexpr unsigned long kFlagManagedDict = 1UL << 4; // Py_TPFLAGS_MANAGED_DICT

static bool match_ss_3_5_7(const void* impl, int off) {
    int64_t ss[11];
    std::memcpy(ss, static_cast<const char*>(impl) + off, sizeof(ss));
    return ss[0] == 3 && ss[1] == 3 && ss[2] == 5 && ss[3] == 7 && ss[6] == 35 && ss[7] == 7 && ss[8] == 1;
}

static bool match_ss_2_4(const void* impl, int off) {
    int64_t ss[11];
    std::memcpy(ss, static_cast<const char*>(impl) + off, sizeof(ss));
    return ss[0] == 2 && ss[1] == 2 && ss[2] == 4 && ss[6] == 4 && ss[7] == 1;
}

} // namespace

extern "C" {

// Live-calibrates PyTorch THPVariable / TensorImpl / StorageImpl / VersionCounter / AutogradMeta offsets from 14
// throwaway CPU probe tensors. Zero hardcoded offsets. Returns 0 if any single probe is ambiguous. The caller may try again
// with other tensors: the true offsets match every time, a second match comes from what else is in memory near them.
int TF_PYWATCH(calibrate_tensors)(
    void* probes_list, unsigned long long ptr0, unsigned long long ptr_f32, int basicsize)
{
    if (g_tprobe.state.load(std::memory_order_acquire) == 1) return 1;
    if (g_pyw.ready != 1 || !probes_list || g_pyw.list_size(probes_list) != 14 || basicsize < 32 || basicsize > 128) {
        return 0;
    }
    void* p[14];
    for (int i = 0; i < 14; ++i) {
        p[i] = g_pyw.list_get_item(probes_list, i);
        if (!p[i]) return 0;
    }
    // Probe indices: 0=t0(3,5,7 f16), 1=t_view, 2=t_shape2(2,4 f16), 3=t_off13, 4=t_off29,
    // 5=t_f32, 6=t_i64, 7=t_v5, 8=t_v11, 9=t_neg, 10=t_rg1_a, 11=t_rg1_b, 12=t_rg0_a, 13=t_rg0_b.
    int off_thp_borrow = -1, off_thp_impl = -1, off_ss = -1, hits = 0;
    for (int o = 16; o <= basicsize - 8; o += 8) {
        uintptr_t u0 = rd_at<uintptr_t>(p[0], o);
        uintptr_t uv = rd_at<uintptr_t>(p[1], o);
        uintptr_t u2 = rd_at<uintptr_t>(p[2], o);
        if (!is_plausible_ptr(u0) || !is_plausible_ptr(uv) || !is_plausible_ptr(u2) || u0 == uv || u0 == u2) continue;
        // PyTorch <=2.9 uses MaybeOwned<Tensor> (borrow flag == 0 at o-8, impl at o==24);
        // PyTorch >=2.10 stores Tensor directly (impl at o==16, no borrow flag).
        int borrow_o = (o >= 24 && rd_at<uint64_t>(p[0], o - 8) == 0ULL) ? (o - 8) : -1;
        if (o >= 24 && borrow_o < 0) continue;
        for (int so = 32; so <= 112; so += 8) {
            if (match_ss_3_5_7((const void*)u0, so) && match_ss_3_5_7((const void*)uv, so) && match_ss_2_4((const void*)u2, so)) {
                off_thp_borrow = borrow_o;
                off_thp_impl = o;
                off_ss = so;
                ++hits;
            }
        }
    }
    if (hits != 1) return 0;
    auto get_impl = [&](int idx) -> const void* { return rd_at<const void*>(p[idx], off_thp_impl); };
    const void* im[14];
    for (int i = 0; i < 14; ++i) {
        if (off_thp_borrow >= 0 && rd_at<uint64_t>(p[i], off_thp_borrow) != 0ULL) {
            return 0;
        }
        im[i] = get_impl(i);
        if (!is_plausible_ptr(reinterpret_cast<uintptr_t>(im[i]))) return 0;
    }
    const int ptr_hi = off_ss - 8; // Exclude pyobj_slot_ (the 8 bytes immediately before sizes_and_strides_)
    const int tail_lo = off_ss + 88;
    const int tail_hi = off_ss + 120; // Strictly inside TensorImpl tail (storage_offset_, numel_, data_type_, key_set_)

    // 1. storage_offset_ (0 on t0, 13 on t_off13, 29 on t_off29)
    int off_so = -1, so_hits = 0;
    for (int o = tail_lo; o <= tail_hi - 8; o += 8) {
        if (rd_at<int64_t>(im[0], o) == 0 && rd_at<int64_t>(im[3], o) == 13 && rd_at<int64_t>(im[4], o) == 29) {
            off_so = o; ++so_hits;
        }
    }
    if (so_hits != 1) return 0;

    // 2. storage_ & storage->data_ptr_
    int off_st = -1, off_st_data = -1, st_hits = 0;
    for (int o = 16; o < ptr_hi; o += 8) {
        uintptr_t s0 = rd_at<uintptr_t>(im[0], o);
        uintptr_t sv = rd_at<uintptr_t>(im[1], o);
        uintptr_t sf = rd_at<uintptr_t>(im[5], o);
        if (!is_plausible_ptr(s0) || s0 != sv || !is_plausible_ptr(sf) || s0 == sf) continue;
        for (int d = 8; d <= 48; d += 8) {
            if (rd_at<uint64_t>((const void*)s0, d) == (uint64_t)ptr0 &&
                rd_at<uint64_t>((const void*)sf, d) == (uint64_t)ptr_f32) {
                off_st = o; off_st_data = d; ++st_hits;
                break; // take DataPtr::ptr_ (first occurrence in StorageImpl)
            }
        }
    }
    if (st_hits != 1) return 0;

    // 3. version_counter_ & version_ u32 (0 on t0, 5 on t_v5, 11 on t_v11)
    int off_ver = -1, off_ver_u32 = -1, ver_hits = 0;
    for (int o = 16; o < ptr_hi; o += 8) {
        if (o == off_st) continue;
        uintptr_t v0 = rd_at<uintptr_t>(im[0], o);
        uintptr_t v5 = rd_at<uintptr_t>(im[7], o);
        uintptr_t v11 = rd_at<uintptr_t>(im[8], o);
        if (!is_plausible_ptr(v0) || !is_plausible_ptr(v5) || !is_plausible_ptr(v11)) continue;
        if (v0 == v5 || v5 == v11 || v0 == v11) continue;
        for (int u = 8; u <= 28; u += 4) {
            if (rd_at<uint32_t>((const void*)v0, u) == 0u &&
                rd_at<uint32_t>((const void*)v5, u) == 5u &&
                rd_at<uint32_t>((const void*)v11, u) == 11u) {
                off_ver = o; off_ver_u32 = u; ++ver_hits;
            }
        }
    }
    if (ver_hits != 1) return 0;

    // 4. data_type_ (uint16_t: differs across f16, f32, i64, same across t0 and t_view)
    int off_dt = -1, dt_hits = 0;
    for (int o = tail_lo; o <= tail_hi - 2; o += 2) {
        uint16_t d0 = rd_at<uint16_t>(im[0], o);
        uint16_t dv = rd_at<uint16_t>(im[1], o);
        uint16_t df = rd_at<uint16_t>(im[5], o);
        uint16_t di = rd_at<uint16_t>(im[6], o);
        if (d0 == dv && d0 != df && df != di && d0 != di) {
            off_dt = o; ++dt_hits;
        }
    }
    if (dt_hits != 1) return 0;

    // 5. key_set_ (uint64_t: single-bit difference between t0 and t_neg)
    int off_ks = -1, ks_hits = 0;
    for (int o = tail_lo; o <= tail_hi - 8; o += 8) {
        uint64_t k0 = rd_at<uint64_t>(im[0], o);
        uint64_t kv = rd_at<uint64_t>(im[1], o);
        uint64_t kn = rd_at<uint64_t>(im[9], o);
        uint64_t diff = k0 ^ kn;
        if (k0 == kv && diff != 0ULL && (diff & (diff - 1ULL)) == 0ULL) {
            off_ks = o; ++ks_hits;
        }
    }
    if (ks_hits != 1) return 0;

    // 6. autograd_meta_ & AutogradMeta::requires_grad_
    int off_am = -1, off_rg = -1, am_hits = 0;
    for (int o = 16; o < ptr_hi; o += 8) {
        if (o == off_st || o == off_ver) continue;
        uintptr_t a0 = rd_at<uintptr_t>(im[0], o);
        uintptr_t a1a = rd_at<uintptr_t>(im[10], o);
        uintptr_t a1b = rd_at<uintptr_t>(im[11], o);
        uintptr_t a0a = rd_at<uintptr_t>(im[12], o);
        uintptr_t a0b = rd_at<uintptr_t>(im[13], o);
        if (a0 != 0ULL) continue;
        if (!is_plausible_ptr(a1a) || !is_plausible_ptr(a1b) || !is_plausible_ptr(a0a) || !is_plausible_ptr(a0b)) continue;
        int rg_hits = 0, cand_rg = -1;
        for (int b = 0; b < 256; ++b) {
            if (rd_at<uint8_t>((const void*)a1a, b) == 1u &&
                rd_at<uint8_t>((const void*)a1b, b) == 1u &&
                rd_at<uint8_t>((const void*)a0a, b) == 0u &&
                rd_at<uint8_t>((const void*)a0b, b) == 0u) {
                cand_rg = b; ++rg_hits;
            }
        }
        if (rg_hits == 1) { off_am = o; off_rg = cand_rg; ++am_hits; }
    }
    if (am_hits != 1) return 0;

    // 7. extra_meta_ sits right between autograd_meta_ and version_counter_ (verified null on all probes)
    int off_em = (off_ver - off_am == 16) ? (off_am + 8) : -1;
    if (off_em < 0) return 0;
    for (int i = 0; i < 14; ++i) {
        if (rd_at<uintptr_t>(im[i], off_em) != 0ULL) return 0;
    }

    g_tprobe.off_thp_borrow     = off_thp_borrow;
    g_tprobe.off_thp_impl       = off_thp_impl;
    g_tprobe.off_ss             = off_ss;
    g_tprobe.off_storage_offset = off_so;
    g_tprobe.off_storage        = off_st;
    g_tprobe.off_storage_data   = off_st_data;
    g_tprobe.off_version        = off_ver;
    g_tprobe.off_ver_u32        = off_ver_u32;
    g_tprobe.off_dtype          = off_dt;
    g_tprobe.off_key_set        = off_ks;
    g_tprobe.off_autograd_meta  = off_am;
    g_tprobe.off_req_grad       = off_rg;
    g_tprobe.off_extra_meta     = off_em;
    g_tprobe.state.store(1, std::memory_order_release);
    return 1;
}

unsigned long long TF_PYWATCH(make_tensor_watch)(void* tensors_list, void* types_list) {
    if (g_pyw.ready != 1 || g_tprobe.state.load(std::memory_order_acquire) != 1 || !tensors_list || !types_list) return 0ULL;
    const ssize_t n = g_pyw.list_size(tensors_list);
    if (n <= 0 || g_pyw.list_size(types_list) != n) {
        if (g_pyw.err_occurred()) g_pyw.err_clear();
        return 0ULL;
    }
    auto* watch = new FastTensorWatch();
    watch->entries.resize((size_t)n);
    const auto& pr = g_tprobe;
    for (ssize_t i = 0; i < n; ++i) {
        void* x = g_pyw.list_get_item(tensors_list, i);
        void* xt = g_pyw.list_get_item(types_list, i);
        if (!x || !xt || rd_at<void*>(x, 8) != xt) { delete watch; return 0ULL; }
        if (pr.off_thp_borrow >= 0 && rd_at<uint64_t>(x, pr.off_thp_borrow) != 0ULL) { delete watch; return 0ULL; }
        void* impl = rd_at<void*>(x, pr.off_thp_impl);
        if (!is_plausible_ptr(reinterpret_cast<uintptr_t>(impl))) { delete watch; return 0ULL; }
        if (rd_at<void*>(impl, pr.off_extra_meta) != nullptr) { delete watch; return 0ULL; }
        uint64_t ndim = rd_at<uint64_t>(impl, pr.off_ss);
        if (ndim > 5ULL) { delete watch; return 0ULL; }
        void* storage = rd_at<void*>(impl, pr.off_storage);
        void* ver_ptr = rd_at<void*>(impl, pr.off_version);
        if (!is_plausible_ptr(reinterpret_cast<uintptr_t>(storage))) {
            delete watch; return 0ULL;
        }
        if (ver_ptr != nullptr && !is_plausible_ptr(reinterpret_cast<uintptr_t>(ver_ptr))) {
            delete watch; return 0ULL;
        }
        void* am = rd_at<void*>(impl, pr.off_autograd_meta);
        auto& e = watch->entries[(size_t)i];
        e.pyobj = x;
        e.expected_type = xt;
        e.expected_impl = impl;
        e.expected_storage = storage;
        e.expected_data_ptr = rd_at<void*>(storage, pr.off_storage_data);
        e.expected_ver_ptr = ver_ptr;
        e.has_ver = ver_ptr != nullptr ? 1u : 0u;
        e.expected_ver = ver_ptr
            ? __atomic_load_n(reinterpret_cast<const uint32_t*>(static_cast<const char*>(ver_ptr) + pr.off_ver_u32), __ATOMIC_RELAXED)
            : 0u;
        e.expected_autograd_meta = am;
        e.expected_req_grad = am ? rd_at<uint8_t>(am, pr.off_req_grad) : 0u;
        e.expected_storage_offset = rd_at<int64_t>(impl, pr.off_storage_offset);
        e.expected_dtype = rd_at<uint16_t>(impl, pr.off_dtype);
        e.expected_key_set = rd_at<uint64_t>(impl, pr.off_key_set);
        e.expected_ndim = (uint8_t)ndim;
        std::memcpy(e.expected_ss, static_cast<const char*>(impl) + pr.off_ss + 8, sizeof(e.expected_ss));
    }
    return reinterpret_cast<unsigned long long>(watch);
}

int TF_PYWATCH(check_tensor_watch)(unsigned long long handle) {
    if (!handle || g_tprobe.state.load(std::memory_order_acquire) != 1) return -1;
    const auto* watch = reinterpret_cast<const FastTensorWatch*>(handle);
    const auto& pr = g_tprobe;
    const size_t n = watch->entries.size();
    const FastTensorEntry* entries = watch->entries.data();
    const int first = std::min({pr.off_storage, pr.off_autograd_meta, pr.off_extra_meta, pr.off_version, pr.off_ss});
    const int last = std::max({pr.off_storage_offset + 7, pr.off_dtype + 1, pr.off_key_set + 7, pr.off_ss + 87});
    for (size_t i = 0; i < n; ++i) {
        const FastTensorEntry& e = entries[i];
        if (i + kFetchAhead < n) {
            // Between two calls much of this leaves the caches. The recorded addresses are asked for together, since following the
            // pointers of one tensor after another would wait for every line. An address that is no longer in use does no harm here.
            const FastTensorEntry& f = entries[i + kFetchAhead];
            const char* impl = static_cast<const char*>(f.expected_impl);
            __builtin_prefetch(static_cast<const char*>(f.pyobj) + 8);
            for (int o = first; o < last; o += 64) __builtin_prefetch(impl + o);
            __builtin_prefetch(impl + last);
            __builtin_prefetch(static_cast<const char*>(f.expected_storage) + pr.off_storage_data);
            if (f.has_ver) __builtin_prefetch(static_cast<const char*>(f.expected_ver_ptr) + pr.off_ver_u32);
            if (f.expected_autograd_meta) __builtin_prefetch(static_cast<const char*>(f.expected_autograd_meta) + pr.off_req_grad);
        }
        const char* x = static_cast<const char*>(e.pyobj);
        if (rd_at<void*>(x, 8) != e.expected_type) return -1;
        if (pr.off_thp_borrow >= 0 && rd_at<uint64_t>(x, pr.off_thp_borrow) != 0ULL) return -1;
        const char* impl = static_cast<const char*>(rd_at<void*>(x, pr.off_thp_impl));
        if (impl != e.expected_impl) return -1;
        if (rd_at<void*>(impl, pr.off_extra_meta) != nullptr) return -1;
        if (rd_at<uint64_t>(impl, pr.off_ss) != (uint64_t)e.expected_ndim) return -1;
        if (rd_at<int64_t>(impl, pr.off_storage_offset) != e.expected_storage_offset) return -1;
        if (rd_at<uint16_t>(impl, pr.off_dtype) != e.expected_dtype) return -1;
        if (rd_at<uint64_t>(impl, pr.off_key_set) != e.expected_key_set) return -1;
        void* am = rd_at<void*>(impl, pr.off_autograd_meta);
        if (am != e.expected_autograd_meta) return -1;
        if (am && rd_at<uint8_t>(am, pr.off_req_grad) != e.expected_req_grad) return -1;
        void* st = rd_at<void*>(impl, pr.off_storage);
        if (st != e.expected_storage) return -1;
        if (rd_at<void*>(st, pr.off_storage_data) != e.expected_data_ptr) return -1;
        const char* vp = static_cast<const char*>(rd_at<void*>(impl, pr.off_version));
        if (vp != e.expected_ver_ptr) return -1;
        if (e.has_ver) {
            uint32_t v = __atomic_load_n(reinterpret_cast<const uint32_t*>(vp + pr.off_ver_u32), __ATOMIC_RELAXED);
            if (v != e.expected_ver) return -1;
        }
        if (e.expected_ndim > 0) {
            const int64_t* ss = reinterpret_cast<const int64_t*>(impl + pr.off_ss + 8);
            for (uint8_t d = 0; d < e.expected_ndim; ++d) {
                if (ss[d] != e.expected_ss[d] || ss[5 + d] != e.expected_ss[5 + d]) return -1;
            }
        }
    }
    return 2;
}

void TF_PYWATCH(free_tensor_watch)(unsigned long long handle) {
    if (handle) delete reinterpret_cast<FastTensorWatch*>(handle);
}

// Notes the class and the dictionary of attributes of every layer, the lists and sets that are empty, and the code of every function.
// Where the class and the dictionary lie in an object is not taken for granted: each one is compared with what Python itself returned.
// Returns 0 if one of them lies elsewhere, and then check_vars and the comparisons in Python remain.
unsigned long long TF_PYWATCH(make_model_watch)(
    void* layers, void* types, void* attributes, void* lists, void* sets, void* functions, void* codes)
{
    if (g_pyw.ready != 1 || !g_pyw.type_get_flags || !g_pyw.set_size || !g_pyw.function_get_code ||
        !layers || !types || !attributes || !lists || !sets || !functions || !codes) {
        return 0ULL;
    }
    const ssize_t n = g_pyw.list_size(layers), n_lists = g_pyw.list_size(lists), n_sets = g_pyw.list_size(sets);
    const ssize_t n_functions = g_pyw.list_size(functions);
    if (n < 0 || n_lists < 0 || n_sets < 0 || n_functions < 0 || g_pyw.list_size(types) != n ||
        g_pyw.list_size(attributes) != n || g_pyw.list_size(codes) != n_functions) {
        if (g_pyw.err_occurred()) g_pyw.err_clear();
        return 0ULL;
    }
    auto watch = std::make_unique<ModelWatch>();
    for (ssize_t i = 0; i < n; ++i) {
        const char* object = static_cast<const char*>(g_pyw.list_get_item(layers, i));
        void* type = g_pyw.list_get_item(types, i);
        const void* own = g_pyw.list_get_item(attributes, i);
        if (rd_at<void*>(object, kObjectType) != type || !(g_pyw.type_get_flags(type) & kFlagManagedDict) ||
            rd_at<void*>(object, kManagedDict) != own) {
            return 0ULL;
        }
        watch->layers.push_back({object, type, own});
    }
    for (ssize_t i = 0; i < n_lists; ++i) watch->lists.push_back(g_pyw.list_get_item(lists, i));
    for (ssize_t i = 0; i < n_sets; ++i) watch->sets.push_back(g_pyw.list_get_item(sets, i));
    for (ssize_t i = 0; i < n_functions; ++i) {
        watch->methods.push_back({g_pyw.list_get_item(functions, i), g_pyw.list_get_item(codes, i)});
    }
    return reinterpret_cast<unsigned long long>(watch.release());
}

// Returns 1 if no watched dictionary or class was written since `gen`, and all that both handles noted is as it was.
// 0 says only that somebody has to look closer.
int TF_PYWATCH(check_model_watch)(unsigned long long handle, unsigned long long tensors, unsigned long long gen) {
    if (!handle || !tensors || g_pyw_gen.load(std::memory_order_relaxed) != gen) return 0;
    const auto& watch = *reinterpret_cast<const ModelWatch*>(handle);
    const size_t n = watch.layers.size();
    for (size_t i = 0; i < n; ++i) {
        if (i + 2 * kFetchAhead < n) {
            const char* next = watch.layers[i + 2 * kFetchAhead].object;
            __builtin_prefetch(next + kManagedDict);
            __builtin_prefetch(next + kObjectType);
        }
        const auto& layer = watch.layers[i];
        if (rd_at<const void*>(layer.object, kObjectType) != layer.type ||
            rd_at<const void*>(layer.object, kManagedDict) != layer.attributes) {
            return 0;
        }
    }
    const auto empty = [](const std::vector<void*>& containers, ssize_t (*size)(void*)) {
        const size_t count = containers.size();
        for (size_t i = 0; i < count; ++i) {
            if (i + 2 * kFetchAhead < count) __builtin_prefetch(static_cast<const char*>(containers[i + 2 * kFetchAhead]) + kObjectType);
            if (size(containers[i]) != 0) return false;
        }
        return true;
    };
    if (!empty(watch.lists, g_pyw.list_size) || !empty(watch.sets, g_pyw.set_size)) return 0;
    for (const auto& method : watch.methods) {
        if (g_pyw.function_get_code(method.function) != method.code) return 0;
    }
    return TF_PYWATCH(check_tensor_watch)(tensors) == 2 ? 1 : 0;
}

void TF_PYWATCH(free_model_watch)(unsigned long long handle) {
    if (handle) delete reinterpret_cast<ModelWatch*>(handle);
}

} // extern "C"
