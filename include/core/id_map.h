#ifndef GIGAVECTOR_GV_ID_MAP_H
#define GIGAVECTOR_GV_ID_MAP_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "core/memory.h"
#include "core/utils.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GV_ID_MAP_NONE SIZE_MAX

typedef struct {
    uint64_t key;
    size_t val;
} GV_IdMapSlot;

typedef struct {
    GV_IdMapSlot *slots;
    size_t cap;
    size_t count;
} GV_IdMap;

typedef struct {
    const char *key;
    void *val;
    uint32_t hash;
} GV_TermMapSlot;

typedef struct {
    GV_TermMapSlot *slots;
    size_t cap;
    size_t count;
} GV_TermMap;

/** @brief Release an id map's slots and reset it to empty. */
static inline void gv_id_map_free(GV_IdMap *m) {
    gv_free(m->slots);
    m->slots = NULL;
    m->cap = 0;
    m->count = 0;
}

/** @brief Return the value mapped to @p key, or GV_ID_MAP_NONE when absent. */
static inline size_t gv_id_map_get(const GV_IdMap *m, uint64_t key) {
    if (m->cap == 0) return GV_ID_MAP_NONE;
    size_t mask = m->cap - 1;
    for (size_t i = (size_t)gv_mix64(key) & mask;; i = (i + 1) & mask) {
        if (m->slots[i].val == GV_ID_MAP_NONE) return GV_ID_MAP_NONE;
        if (m->slots[i].key == key) return m->slots[i].val;
    }
}

/** @brief Rehash @p m into @p ncap slots (a power of two above count); returns 0, or -1 on OOM. */
static inline int gv_id_map_resize(GV_IdMap *m, size_t ncap) {
    GV_IdMapSlot *ns = (GV_IdMapSlot *)gv_alloc(ncap * sizeof(GV_IdMapSlot));
    if (!ns) return -1;
    for (size_t i = 0; i < ncap; i++) ns[i].val = GV_ID_MAP_NONE;
    for (size_t i = 0; i < m->cap; i++) {
        if (m->slots[i].val == GV_ID_MAP_NONE) continue;
        size_t j = (size_t)gv_mix64(m->slots[i].key) & (ncap - 1);
        while (ns[j].val != GV_ID_MAP_NONE) j = (j + 1) & (ncap - 1);
        ns[j] = m->slots[i];
    }
    gv_free(m->slots);
    m->slots = ns;
    m->cap = ncap;
    return 0;
}

/** @brief Size @p m so @p n entries fit without growing (later puts cannot fail); returns 0 or -1. */
static inline int gv_id_map_reserve(GV_IdMap *m, size_t n) {
    size_t ncap = m->cap ? m->cap : 16;
    while (n * 4 > ncap * 3) ncap <<= 1;
    return ncap == m->cap ? 0 : gv_id_map_resize(m, ncap);
}

/** @brief Map @p key to @p val (inserting or overwriting); returns 0, or -1 on OOM. */
static inline int gv_id_map_put(GV_IdMap *m, uint64_t key, size_t val) {
    if ((m->count + 1) * 4 > m->cap * 3 &&
        gv_id_map_resize(m, m->cap ? m->cap * 2 : 16) != 0) {
        return -1;
    }
    size_t mask = m->cap - 1;
    size_t i = (size_t)gv_mix64(key) & mask;
    while (m->slots[i].val != GV_ID_MAP_NONE && m->slots[i].key != key) i = (i + 1) & mask;
    if (m->slots[i].val == GV_ID_MAP_NONE) m->count++;
    m->slots[i].key = key;
    m->slots[i].val = val;
    return 0;
}

/** @brief Remove @p key if present, backward-shifting the probe run behind it. */
static inline void gv_id_map_remove(GV_IdMap *m, uint64_t key) {
    if (m->cap == 0) return;
    size_t mask = m->cap - 1;
    size_t i = (size_t)gv_mix64(key) & mask;
    while (m->slots[i].val != GV_ID_MAP_NONE && m->slots[i].key != key) i = (i + 1) & mask;
    if (m->slots[i].val == GV_ID_MAP_NONE) return;
    for (size_t j = (i + 1) & mask; m->slots[j].val != GV_ID_MAP_NONE; j = (j + 1) & mask) {
        size_t home = (size_t)gv_mix64(m->slots[j].key) & mask;
        if (((j - home) & mask) >= ((j - i) & mask)) {
            m->slots[i] = m->slots[j];
            i = j;
        }
    }
    m->slots[i].val = GV_ID_MAP_NONE;
    m->count--;
}

/** @brief Release a term map's slots (the keys and values stay owned by the caller). */
static inline void gv_term_map_free(GV_TermMap *m) {
    gv_free(m->slots);
    m->slots = NULL;
    m->cap = 0;
    m->count = 0;
}

/** @brief Return the value stored under @p key (whose hash_str is @p hash), or NULL. */
static inline void *gv_term_map_get(const GV_TermMap *m, const char *key, uint32_t hash) {
    if (m->cap == 0) return NULL;
    size_t mask = m->cap - 1;
    for (size_t i = hash & mask; m->slots[i].key; i = (i + 1) & mask) {
        if (m->slots[i].hash == hash && strcmp(m->slots[i].key, key) == 0) return m->slots[i].val;
    }
    return NULL;
}

/** @brief Insert absent @p key (owned by @p val's lifetime) under @p hash; returns 0, or -1 on OOM. */
static inline int gv_term_map_insert(GV_TermMap *m, const char *key, uint32_t hash, void *val) {
    if ((m->count + 1) * 4 > m->cap * 3) {
        size_t ncap = m->cap ? m->cap * 2 : 64;
        GV_TermMapSlot *ns = (GV_TermMapSlot *)gv_calloc(ncap, sizeof(GV_TermMapSlot));
        if (!ns) return -1;
        for (size_t i = 0; i < m->cap; i++) {
            if (!m->slots[i].key) continue;
            size_t j = m->slots[i].hash & (ncap - 1);
            while (ns[j].key) j = (j + 1) & (ncap - 1);
            ns[j] = m->slots[i];
        }
        gv_free(m->slots);
        m->slots = ns;
        m->cap = ncap;
    }
    size_t i = hash & (m->cap - 1);
    while (m->slots[i].key) i = (i + 1) & (m->cap - 1);
    m->slots[i].key = key;
    m->slots[i].hash = hash;
    m->slots[i].val = val;
    m->count++;
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif
