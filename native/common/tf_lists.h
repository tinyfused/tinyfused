// SPDX-License-Identifier: MIT
// Nested Python lists of floats from FP16 numbers. The lists point at floats that exist already, one for each FP16
// number, so no float is made and only the lists are filled.
//
// This library does not depend on Python. The caller holds the lock of its interpreter and passes the functions in.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tfphoto {

struct Interpreter {
    void* (*new_list)(ptrdiff_t);              // PyList_New
    int (*set_item)(void*, ptrdiff_t, void*);  // PyList_SetItem, which takes the reference over
    void (*incref)(void*);                     // Py_IncRef
    void (*decref)(void*);                     // Py_DecRef
    int64_t items;                             // bytes from a list to the address of its items, 0 where nobody knows
    int64_t counted;                           // whether somebody counts the references to the floats; not to immortal ones
};

inline void write_row(void* const* floats, const uint16_t* values, int64_t size, void** items) {
    for (int64_t i = 0; i < size; ++i) items[i] = floats[values[i]];
}

// Adds the items of the innermost of nested lists, one after the other. False where the lists have another shape, or where their items
// cannot be written like this. They hold floats that nobody counts, so nothing is released when others take their place.
inline bool rows_of(const Interpreter& py, void* list, const int64_t* shape, int dims, std::vector<void**>& rows) {
    const char* start = static_cast<const char*>(list);
    if (!py.items || py.counted || *reinterpret_cast<const int64_t*>(start + py.items - 8) != shape[0]) return false;  // the size lies in front
    void** items = *reinterpret_cast<void** const*>(start + py.items);
    if (dims == 1) { rows.push_back(items); return true; }
    for (int64_t i = 0; i < shape[0]; ++i)
        if (!rows_of(py, items[i], shape + 1, dims - 1, rows)) return false;
    return true;
}

// Writes the numbers into nested lists of this shape that exist already. False: nothing was written.
inline bool write_lists(const Interpreter& py, void* const* floats, const uint16_t* values, const int64_t* shape, int dims, void* list) {
    std::vector<void**> rows;
    if (!rows_of(py, list, shape, dims, rows)) return false;
    for (void** row : rows) {
        write_row(floats, values, shape[dims - 1], row);
        values += shape[dims - 1];
    }
    return true;
}

// A new reference, or nullptr with the exception of the interpreter set. Moves ``at`` behind what it has read.
inline void* list_of(const Interpreter& py, void* const* floats, const uint16_t*& at, const int64_t* shape, int dims) {
    const int64_t size = shape[0];
    void* list = py.new_list((ptrdiff_t)size);
    if (!list) return nullptr;
    // A new list has no items yet, so nothing has to be released for those that are written.
    void** items = py.items && size ? *reinterpret_cast<void***>(static_cast<char*>(list) + py.items) : nullptr;
    const auto put = [&](int64_t i, void* item) {
        if (items) items[i] = item;
        else py.set_item(list, (ptrdiff_t)i, item);
    };
    if (dims > 1) {
        for (int64_t i = 0; i < size; ++i) {
            void* inner = list_of(py, floats, at, shape + 1, dims - 1);
            if (!inner) { py.decref(list); return nullptr; }
            put(i, inner);
        }
        return list;
    }
    if (items && !py.counted) {
        write_row(floats, at, size, items);
    } else {
        for (int64_t i = 0; i < size; ++i) {
            void* one = floats[at[i]];
            if (py.counted) py.incref(one);
            put(i, one);
        }
    }
    at += size;
    return list;
}

}  // namespace tfphoto
