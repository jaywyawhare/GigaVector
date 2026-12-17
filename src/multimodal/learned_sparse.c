/**
 * @file learned_sparse.c
 * @brief Learned sparse vector index implementation (SPLADE, BGE-M3 sparse).
 *
 * Inverted index with float-weighted posting lists and optional WAND
 * (Weighted AND) optimization for efficient top-k retrieval.  Scoring is
 * a dot product over shared non-zero token dimensions.
 *
 * All public functions are protected by a pthread_rwlock_t.
 */

#include "multimodal/learned_sparse.h"
#include "core/memory.h"
#include "core/heap.h"
#include "core/utils.h"
#include "core/atomic_file.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <float.h>
#include <pthread.h>

#define GV_LS_MAGIC       "GV_LSPA"
#define GV_LS_MAGIC_LEN   7
#define GV_LS_VERSION     1

#define GV_LS_INITIAL_DOC_CAPACITY      64
#define GV_LS_INITIAL_POSTING_CAPACITY  16

/**
 * @brief A single entry in a posting list: (doc_id, weight).
 */
typedef struct {
    size_t doc_id;
    float  weight;
} GV_LSPosting;

/**
 * @brief Posting list for a single vocabulary token.
 *
 * Postings are stored in a sorted array (by doc_id, ascending).
 * When WAND is enabled, block-level maximum weights are maintained
 * for pruning during search.
 */
typedef struct {
    GV_LSPosting *postings;
    size_t        count;
    size_t        capacity;

    /* WAND block-level max weights.  block_maxw[i] is the maximum weight
     * among postings in the range [i * block_size, (i+1) * block_size). */
    float  *block_maxw;
    size_t  block_maxw_count;
    size_t  block_maxw_capacity;
    float   max_weight;
} GV_LSPostingList;

/**
 * @brief Per-document metadata.
 */
typedef struct {
    size_t entry_count;         /**< Number of non-zero entries. */
    int    deleted;             /**< Non-zero when logically deleted. */
} GV_LSDocMeta;

/**
 * @brief Full learned sparse index state (opaque to callers).
 */
struct GV_LearnedSparseIndex {
    GV_LearnedSparseConfig config;

    GV_LSPostingList *posting_lists;

    GV_LSDocMeta *docs;
    size_t        doc_count;
    size_t        doc_capacity;

    size_t active_docs;         /**< Non-deleted document count. */
    size_t total_postings;      /**< Sum of all posting list lengths. */
    size_t total_entry_count;   /**< Sum of entry_count across active docs. */

    pthread_rwlock_t rwlock;
};

/**
 * @brief Append a posting to a posting list, maintaining doc_id sort order.
 *
 * New documents are always appended with ascending doc_ids during insertion,
 * so we append at the end.
 */
static int ls_posting_append(GV_LSPostingList *pl, size_t doc_id, float weight,
                                size_t block_size) {
    if (pl->count > 0 && pl->postings[pl->count - 1].doc_id == doc_id) {
        float w = pl->postings[pl->count - 1].weight += weight;
        if (w > pl->max_weight) pl->max_weight = w;
        if (block_size > 0 && pl->block_maxw && w > pl->block_maxw[(pl->count - 1) / block_size]) {
            pl->block_maxw[(pl->count - 1) / block_size] = w;
        }
        return 0;
    }
    if (pl->count >= pl->capacity) {
        size_t new_cap = pl->capacity == 0 ? GV_LS_INITIAL_POSTING_CAPACITY
                                           : pl->capacity * 2;
        GV_LSPosting *new_arr = (GV_LSPosting *)gv_realloc(
            pl->postings, new_cap * sizeof(GV_LSPosting));
        if (!new_arr) return -1;
        pl->postings = new_arr;
        pl->capacity = new_cap;
    }

    size_t block_idx = block_size > 0 ? pl->count / block_size : 0;
    if (block_size > 0 && block_idx >= pl->block_maxw_capacity) {
        size_t new_cap = pl->block_maxw_capacity == 0 ? 8 : pl->block_maxw_capacity * 2;
        while (new_cap <= block_idx) new_cap *= 2;

        float *new_bm = (float *)gv_realloc(pl->block_maxw, new_cap * sizeof(float));
        if (!new_bm) return -1;

        for (size_t i = pl->block_maxw_capacity; i < new_cap; i++) {
            new_bm[i] = 0.0f;
        }
        pl->block_maxw = new_bm;
        pl->block_maxw_capacity = new_cap;
    }

    pl->postings[pl->count].doc_id = doc_id;
    pl->postings[pl->count].weight = weight;
    pl->count++;
    if (weight > pl->max_weight) pl->max_weight = weight;

    if (block_size > 0) {
        if (block_idx >= pl->block_maxw_count) {
            pl->block_maxw_count = block_idx + 1;
        }

        if (weight > pl->block_maxw[block_idx]) {
            pl->block_maxw[block_idx] = weight;
        }
    }

    return 0;
}

/**
 * @brief Free a posting list's internal arrays.
 */
static void ls_posting_list_free(GV_LSPostingList *pl) {
    gv_free(pl->postings);
    gv_free(pl->block_maxw);
    pl->postings = NULL;
    pl->block_maxw = NULL;
    pl->count = 0;
    pl->capacity = 0;
    pl->block_maxw_count = 0;
    pl->block_maxw_capacity = 0;
    pl->max_weight = 0.0f;
}

typedef struct {
    float  dist;
    size_t idx;
} GV_LSHeapItem;

GV_MIN_HEAP_DEFINE(ls_heap, GV_LSHeapItem)

typedef struct {
    uint32_t token_id;
    float    query_weight;
    const GV_LSPostingList *pl;
    size_t   cursor;            /**< Current position in posting list. */
    float    max_contribution;  /**< query_weight * global_max_weight for this term. */
} GV_LSWandCursor;

/**
 * @brief Get the current doc_id a cursor points to, or SIZE_MAX if exhausted.
 */
static size_t ls_cursor_doc(const GV_LSWandCursor *c) {
    if (c->cursor >= c->pl->count) return SIZE_MAX;
    return c->pl->postings[c->cursor].doc_id;
}

/**
 * @brief Advance cursor to the first posting with doc_id >= target.
 */
static void ls_cursor_advance_to(GV_LSWandCursor *c, size_t target,
                                     size_t block_size) {
    if (c->cursor >= c->pl->count) return;

    if (block_size > 0 && c->pl->block_maxw != NULL) {
        size_t block_idx = c->cursor / block_size;
        while (block_idx < c->pl->block_maxw_count) {
            size_t block_end_pos = (block_idx + 1) * block_size;
            if (block_end_pos > c->pl->count) {
                block_end_pos = c->pl->count;
            }
            if (block_end_pos > 0 &&
                c->pl->postings[block_end_pos - 1].doc_id < target) {
                c->cursor = block_end_pos;
                block_idx++;
                continue;
            }
            break;
        }
    }

    while (c->cursor < c->pl->count &&
           c->pl->postings[c->cursor].doc_id < target) {
        c->cursor++;
    }
}

/* Keep cursors sorted by current doc_id (ascending). WAND re-sorts every
 * iteration, but num_cursors == query terms (small) and only a few cursors move
 * each step, so insertion sort beats a full qsort and avoids its call overhead. */
static void ls_cursor_sort(GV_LSWandCursor *c, size_t n) {
    for (size_t i = 1; i < n; i++) {
        GV_LSWandCursor key = c[i];
        size_t kd = ls_cursor_doc(&key);
        size_t j = i;
        while (j > 0 && ls_cursor_doc(&c[j - 1]) > kd) {
            c[j] = c[j - 1];
            j--;
        }
        c[j] = key;
    }
}

static int ls_search_wand(const GV_LearnedSparseIndex *idx,
                              const GV_LSSparseEntry *query, size_t query_count,
                              float min_score, size_t k,
                              GV_LearnedSparseResult *results) {
    GV_LSWandCursor *cursors = (GV_LSWandCursor *)gv_calloc(
        query_count, sizeof(GV_LSWandCursor));
    if (!cursors) return -1;

    size_t num_cursors = 0;
    for (size_t i = 0; i < query_count; i++) {
        uint32_t tid = query[i].token_id;
        if (tid >= idx->config.vocab_size) continue;

        const GV_LSPostingList *pl = &idx->posting_lists[tid];
        if (pl->count == 0) continue;

        float global_max = pl->max_weight;
        if (global_max <= 0.0f) continue;

        cursors[num_cursors].token_id       = tid;
        cursors[num_cursors].query_weight   = query[i].weight;
        cursors[num_cursors].pl             = pl;
        cursors[num_cursors].cursor         = 0;
        cursors[num_cursors].max_contribution = query[i].weight * global_max;
        num_cursors++;
    }

    if (num_cursors == 0) {
        gv_free(cursors);
        return 0;
    }

    GV_LSHeapItem *heap = (GV_LSHeapItem *)gv_alloc(k * sizeof(GV_LSHeapItem));
    if (!heap) {
        gv_free(cursors);
        return -1;
    }
    size_t heap_size = 0;

    size_t block_size = idx->config.wand_block_size;

    while (1) {
        ls_cursor_sort(cursors, num_cursors);

        while (num_cursors > 0 &&
               ls_cursor_doc(&cursors[num_cursors - 1]) == SIZE_MAX) {
            num_cursors--;
        }
        if (num_cursors == 0) break;

        float threshold = min_score;
        if (heap_size >= k && heap[0].dist > threshold) {
            threshold = heap[0].dist;
        }

        /* Find the pivot: the smallest prefix of sorted cursors whose
         * cumulative max_contribution exceeds the threshold. */
        float upper_bound = 0.0f;
        size_t pivot = 0;
        for (pivot = 0; pivot < num_cursors; pivot++) {
            upper_bound += cursors[pivot].max_contribution;
            if (upper_bound > threshold) break;
        }

        if (pivot >= num_cursors) break;

        size_t pivot_doc = ls_cursor_doc(&cursors[pivot]);
        if (pivot_doc == SIZE_MAX) break;

        size_t first_doc = ls_cursor_doc(&cursors[0]);

        if (first_doc == pivot_doc) {
            if (!idx->docs[pivot_doc].deleted) {
                float score = 0.0f;
                for (size_t c = 0; c < num_cursors; c++) {
                    if (ls_cursor_doc(&cursors[c]) != pivot_doc) break;
                    score += cursors[c].query_weight *
                             cursors[c].pl->postings[cursors[c].cursor].weight;
                }

                if (score >= min_score) {
                    ls_heap_push(heap, &heap_size, k, (GV_LSHeapItem){score, pivot_doc});
                }
            }

            for (size_t c = 0; c < num_cursors; c++) {
                if (ls_cursor_doc(&cursors[c]) != pivot_doc) break;
                cursors[c].cursor++;
            }
        } else {
            for (size_t c = 0; c < pivot; c++) {
                if (ls_cursor_doc(&cursors[c]) < pivot_doc) {
                    ls_cursor_advance_to(&cursors[c], pivot_doc, block_size);
                }
            }
        }
    }

    int n = (int)heap_size;
    for (int i = n - 1; i >= 0; i--) {
        results[i].doc_index = heap[0].idx;
        results[i].score     = heap[0].dist;

        heap[0] = heap[heap_size - 1];
        heap_size--;
        if (heap_size > 0) {
            ls_heap_sift_down(heap, heap_size, 0);
        }
    }

    gv_free(heap);
    gv_free(cursors);
    return n;
}

typedef struct {
    size_t doc_id;
    float  score;
} GV_LSAccum;

/** @brief Exhaustive term-at-a-time dot product into an open-addressing table sized by the touched postings, then top-k. */
static int ls_search_accumulate(const GV_LearnedSparseIndex *idx,
                                    const GV_LSSparseEntry *query,
                                    size_t query_count,
                                    float min_score, size_t k,
                                    GV_LearnedSparseResult *results) {
    size_t total_postings = 0;
    for (size_t q = 0; q < query_count; q++) {
        if (query[q].token_id < idx->config.vocab_size)
            total_postings += idx->posting_lists[query[q].token_id].count;
    }
    if (total_postings == 0) return 0;

    size_t cap = 16;
    while (cap < total_postings * 2) cap <<= 1;
    const size_t mask = cap - 1;
    GV_LSAccum *tab = (GV_LSAccum *)gv_alloc(cap * sizeof(GV_LSAccum));
    GV_LSHeapItem *heap = (GV_LSHeapItem *)gv_alloc(k * sizeof(GV_LSHeapItem));
    if (!tab || !heap) {
        gv_free(tab);
        gv_free(heap);
        return -1;
    }
    for (size_t i = 0; i < cap; i++) tab[i].doc_id = SIZE_MAX;

    for (size_t q = 0; q < query_count; q++) {
        uint32_t tid = query[q].token_id;
        if (tid >= idx->config.vocab_size) continue;

        const GV_LSPostingList *pl = &idx->posting_lists[tid];
        float qw = query[q].weight;

        for (size_t p = 0; p < pl->count; p++) {
            size_t doc_id = pl->postings[p].doc_id;
            if (doc_id >= idx->doc_count || idx->docs[doc_id].deleted) continue;
            size_t h = (size_t)gv_mix64(doc_id) & mask;
            while (tab[h].doc_id != SIZE_MAX && tab[h].doc_id != doc_id) h = (h + 1) & mask;
            if (tab[h].doc_id == SIZE_MAX) {
                tab[h].doc_id = doc_id;
                tab[h].score = 0.0f;
            }
            tab[h].score += qw * pl->postings[p].weight;
        }
    }

    size_t heap_size = 0;
    for (size_t i = 0; i < cap; i++) {
        if (tab[i].doc_id != SIZE_MAX && tab[i].score >= min_score) {
            ls_heap_push(heap, &heap_size, k, (GV_LSHeapItem){tab[i].score, tab[i].doc_id});
        }
    }

    int n = (int)heap_size;
    for (int i = n - 1; i >= 0; i--) {
        results[i].doc_index = heap[0].idx;
        results[i].score     = heap[0].dist;

        heap[0] = heap[heap_size - 1];
        heap_size--;
        if (heap_size > 0) {
            ls_heap_sift_down(heap, heap_size, 0);
        }
    }

    gv_free(heap);
    gv_free(tab);
    return n;
}

static const GV_LearnedSparseConfig DEFAULT_CONFIG = {
    .vocab_size      = 30522,
    .max_nonzeros    = 256,
    .use_wand        = 1,
    .wand_block_size = 128
};

void ls_config_init(GV_LearnedSparseConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_LearnedSparseIndex *ls_create(const GV_LearnedSparseConfig *config) {
    GV_LearnedSparseConfig cfg = config ? *config : DEFAULT_CONFIG;

    if (cfg.vocab_size == 0)      cfg.vocab_size      = 30522;
    if (cfg.max_nonzeros == 0)    cfg.max_nonzeros    = 256;
    if (cfg.wand_block_size == 0) cfg.wand_block_size = 128;

    GV_LearnedSparseIndex *idx = (GV_LearnedSparseIndex *)gv_calloc(
        1, sizeof(GV_LearnedSparseIndex));
    if (!idx) return NULL;

    idx->config = cfg;

    idx->posting_lists = (GV_LSPostingList *)gv_calloc(
        cfg.vocab_size, sizeof(GV_LSPostingList));
    if (!idx->posting_lists) {
        gv_free(idx);
        return NULL;
    }

    idx->doc_capacity = GV_LS_INITIAL_DOC_CAPACITY;
    idx->docs = (GV_LSDocMeta *)gv_calloc(idx->doc_capacity, sizeof(GV_LSDocMeta));
    if (!idx->docs) {
        gv_free(idx->posting_lists);
        gv_free(idx);
        return NULL;
    }

    idx->doc_count       = 0;
    idx->active_docs     = 0;
    idx->total_postings  = 0;
    idx->total_entry_count = 0;

    if (pthread_rwlock_init(&idx->rwlock, NULL) != 0) {
        gv_free(idx->docs);
        gv_free(idx->posting_lists);
        gv_free(idx);
        return NULL;
    }

    return idx;
}

void ls_destroy(GV_LearnedSparseIndex *idx) {
    if (!idx) return;

    if (idx->posting_lists) {
        for (size_t i = 0; i < idx->config.vocab_size; i++) {
            ls_posting_list_free(&idx->posting_lists[i]);
        }
        gv_free(idx->posting_lists);
    }

    gv_free(idx->docs);
    pthread_rwlock_destroy(&idx->rwlock);
    gv_free(idx);
}

int ls_insert(GV_LearnedSparseIndex *idx, const GV_LSSparseEntry *entries,
                 size_t count) {
    if (!idx || !entries || count == 0) return -1;
    if (count > idx->config.max_nonzeros) return -1;

    pthread_rwlock_wrlock(&idx->rwlock);

    if (idx->doc_count >= idx->doc_capacity) {
        size_t new_cap = idx->doc_capacity * 2;
        GV_LSDocMeta *new_docs = (GV_LSDocMeta *)gv_realloc(
            idx->docs, new_cap * sizeof(GV_LSDocMeta));
        if (!new_docs) {
            pthread_rwlock_unlock(&idx->rwlock);
            return -1;
        }
        memset(new_docs + idx->doc_capacity, 0,
               (new_cap - idx->doc_capacity) * sizeof(GV_LSDocMeta));
        idx->docs = new_docs;
        idx->doc_capacity = new_cap;
    }

    size_t doc_id = idx->doc_count;
    size_t block_size = idx->config.use_wand ? idx->config.wand_block_size : 0;

    for (size_t i = 0; i < count; i++) {
        uint32_t tid = entries[i].token_id;
        if (tid >= idx->config.vocab_size) continue;
        if (entries[i].weight <= 0.0f) continue;

        size_t before = idx->posting_lists[tid].count;
        if (ls_posting_append(&idx->posting_lists[tid], doc_id,
                                  entries[i].weight, block_size) != 0) {
            for (size_t j = 0; j < i; j++) {
                uint32_t rt = entries[j].token_id;
                if (rt >= idx->config.vocab_size) continue;
                GV_LSPostingList *rl = &idx->posting_lists[rt];
                while (rl->count > 0 && rl->postings[rl->count - 1].doc_id == doc_id) {
                    rl->count--;
                    idx->total_postings--;
                }
            }
            pthread_rwlock_unlock(&idx->rwlock);
            return -1;
        }
        idx->total_postings += idx->posting_lists[tid].count - before;
    }

    idx->docs[doc_id].entry_count = count;
    idx->docs[doc_id].deleted     = 0;

    idx->doc_count++;
    idx->active_docs++;
    idx->total_entry_count += count;

    pthread_rwlock_unlock(&idx->rwlock);
    return (int)doc_id;
}

int ls_delete(GV_LearnedSparseIndex *idx, size_t doc_id) {
    if (!idx) return -1;

    pthread_rwlock_wrlock(&idx->rwlock);

    if (doc_id >= idx->doc_count || idx->docs[doc_id].deleted) {
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }

    idx->docs[doc_id].deleted = 1;
    idx->active_docs--;
    idx->total_entry_count -= idx->docs[doc_id].entry_count;

    pthread_rwlock_unlock(&idx->rwlock);
    return 0;
}

int ls_search(const GV_LearnedSparseIndex *idx, const GV_LSSparseEntry *query,
                 size_t query_count, size_t k, GV_LearnedSparseResult *results) {
    if (!idx || !query || query_count == 0 || k == 0 || !results) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    if (idx->active_docs == 0) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
        return 0;
    }

    int n;
    if (idx->config.use_wand) {
        n = ls_search_wand(idx, query, query_count, 0.0f, k, results);
    } else {
        n = ls_search_accumulate(idx, query, query_count, 0.0f, k, results);
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return n;
}

int ls_search_with_threshold(const GV_LearnedSparseIndex *idx,
                                const GV_LSSparseEntry *query, size_t query_count,
                                float min_score, size_t k,
                                GV_LearnedSparseResult *results) {
    if (!idx || !query || query_count == 0 || k == 0 || !results) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    if (idx->active_docs == 0) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
        return 0;
    }

    int n;
    if (idx->config.use_wand) {
        n = ls_search_wand(idx, query, query_count, min_score, k, results);
    } else {
        n = ls_search_accumulate(idx, query, query_count, min_score, k,
                                     results);
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return n;
}

int ls_get_stats(const GV_LearnedSparseIndex *idx,
                    GV_LearnedSparseStats *stats) {
    if (!idx || !stats) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);

    stats->doc_count      = idx->active_docs;
    stats->total_postings = idx->total_postings;
    stats->avg_doc_length = idx->active_docs > 0
        ? (double)idx->total_entry_count / (double)idx->active_docs
        : 0.0;

    size_t vocab_used = 0;
    for (size_t i = 0; i < idx->config.vocab_size; i++) {
        if (idx->posting_lists[i].count > 0) {
            vocab_used++;
        }
    }
    stats->vocab_used = vocab_used;

    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);
    return 0;
}

size_t ls_count(const GV_LearnedSparseIndex *idx) {
    if (!idx) return 0;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);
    size_t count = idx->active_docs;
    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);

    return count;
}

/** @brief Serialize @p idx (caller holds the read lock); returns 0, or -1 on a write error. */
static int ls_write(const GV_LearnedSparseIndex *idx, FILE *fp) {
    if (fwrite(GV_LS_MAGIC, 1, GV_LS_MAGIC_LEN, fp) != GV_LS_MAGIC_LEN) return -1;
    if (write_u32(fp, GV_LS_VERSION) != 0) return -1;

    if (write_u64(fp, (uint64_t)idx->config.vocab_size) != 0) return -1;
    if (write_u64(fp, (uint64_t)idx->config.max_nonzeros) != 0) return -1;
    if (write_u32(fp, (uint32_t)idx->config.use_wand) != 0) return -1;
    if (write_u64(fp, (uint64_t)idx->config.wand_block_size) != 0) return -1;

    if (write_u64(fp, (uint64_t)idx->doc_count) != 0) return -1;

    for (size_t i = 0; i < idx->doc_count; i++) {
        if (write_u64(fp, (uint64_t)idx->docs[i].entry_count) != 0) return -1;
        if (write_u32(fp, (uint32_t)idx->docs[i].deleted) != 0) return -1;
    }

    uint64_t non_empty_count = 0;
    for (size_t i = 0; i < idx->config.vocab_size; i++) {
        if (idx->posting_lists[i].count > 0) non_empty_count++;
    }
    if (write_u64(fp, non_empty_count) != 0) return -1;

    for (size_t i = 0; i < idx->config.vocab_size; i++) {
        const GV_LSPostingList *pl = &idx->posting_lists[i];
        if (pl->count == 0) continue;

        if (write_u32(fp, (uint32_t)i) != 0) return -1;
        if (write_u64(fp, (uint64_t)pl->count) != 0) return -1;

        for (size_t j = 0; j < pl->count; j++) {
            if (write_u64(fp, (uint64_t)pl->postings[j].doc_id) != 0) return -1;
            if (write_f32(fp, pl->postings[j].weight) != 0) return -1;
        }
    }
    return 0;
}

int ls_save(const GV_LearnedSparseIndex *idx, const char *path) {
    if (!idx || !path) return -1;

    GV_AtomicFile af;
    FILE *fp = gv_atomic_open(&af, path);
    if (!fp) return -1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&idx->rwlock);
    int ok = ls_write(idx, fp) == 0;
    pthread_rwlock_unlock((pthread_rwlock_t *)&idx->rwlock);

    return gv_atomic_commit(&af, ok);
}

GV_LearnedSparseIndex *ls_load(const char *path) {
    if (!path) return NULL;

    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;

    char magic[GV_LS_MAGIC_LEN];
    if (fread(magic, 1, GV_LS_MAGIC_LEN, fp) != GV_LS_MAGIC_LEN ||
        memcmp(magic, GV_LS_MAGIC, GV_LS_MAGIC_LEN) != 0) {
        fclose(fp);
        return NULL;
    }

    uint32_t version = 0;
    if (read_u32(fp, &version) != 0 || version != GV_LS_VERSION) {
        fclose(fp);
        return NULL;
    }

    uint64_t vocab_size = 0, max_nonzeros = 0, wand_block_size = 0;
    uint32_t use_wand = 0;
    if (read_u64(fp, &vocab_size) != 0)      { fclose(fp); return NULL; }
    if (read_u64(fp, &max_nonzeros) != 0)    { fclose(fp); return NULL; }
    if (read_u32(fp, &use_wand) != 0)        { fclose(fp); return NULL; }
    if (read_u64(fp, &wand_block_size) != 0) { fclose(fp); return NULL; }

    GV_LearnedSparseConfig cfg;
    cfg.vocab_size      = (size_t)vocab_size;
    cfg.max_nonzeros    = (size_t)max_nonzeros;
    cfg.use_wand        = (int)use_wand;
    cfg.wand_block_size = (size_t)wand_block_size;

    uint64_t doc_count_raw = 0;
    if (read_u64(fp, &doc_count_raw) != 0 || doc_count_raw > UINT64_MAX / 12 ||
        !gv_file_has_bytes(fp, doc_count_raw * 12)) { fclose(fp); return NULL; }

    GV_LearnedSparseIndex *idx = ls_create(&cfg);
    if (!idx) { fclose(fp); return NULL; }

    size_t doc_count = (size_t)doc_count_raw;
    if (doc_count > 0) {
        while (idx->doc_capacity < doc_count) {
            size_t new_cap = idx->doc_capacity * 2;
            GV_LSDocMeta *new_docs = (GV_LSDocMeta *)gv_realloc(
                idx->docs, new_cap * sizeof(GV_LSDocMeta));
            if (!new_docs) {
                ls_destroy(idx);
                fclose(fp);
                return NULL;
            }
            memset(new_docs + idx->doc_capacity, 0,
                   (new_cap - idx->doc_capacity) * sizeof(GV_LSDocMeta));
            idx->docs = new_docs;
            idx->doc_capacity = new_cap;
        }
    }

    idx->doc_count         = doc_count;
    idx->active_docs       = 0;
    idx->total_entry_count = 0;
    for (size_t i = 0; i < doc_count; i++) {
        uint64_t ec = 0;
        uint32_t del = 0;
        if (read_u64(fp, &ec) != 0 || read_u32(fp, &del) != 0) {
            ls_destroy(idx);
            fclose(fp);
            return NULL;
        }
        idx->docs[i].entry_count = (size_t)ec;
        idx->docs[i].deleted     = (int)del;
        if (!del) {
            idx->active_docs++;
            idx->total_entry_count += (size_t)ec;
        }
    }

    uint64_t non_empty_count = 0;
    if (read_u64(fp, &non_empty_count) != 0) {
        ls_destroy(idx);
        fclose(fp);
        return NULL;
    }

    size_t block_size = cfg.use_wand ? cfg.wand_block_size : 0;
    idx->total_postings = 0;

    for (uint64_t t = 0; t < non_empty_count; t++) {
        uint32_t tid = 0;
        uint64_t pcount = 0;
        if (read_u32(fp, &tid) != 0 || read_u64(fp, &pcount) != 0) {
            ls_destroy(idx);
            fclose(fp);
            return NULL;
        }

        if ((size_t)tid >= cfg.vocab_size) {
            ls_destroy(idx);
            fclose(fp);
            return NULL;
        }

        for (uint64_t p = 0; p < pcount; p++) {
            uint64_t did = 0;
            float    w   = 0.0f;
            if (read_u64(fp, &did) != 0 || read_f32(fp, &w) != 0) {
                ls_destroy(idx);
                fclose(fp);
                return NULL;
            }
            const GV_LSPostingList *cur = &idx->posting_lists[tid];
            if ((size_t)did >= idx->doc_count ||
                (cur->count > 0 && cur->postings[cur->count - 1].doc_id > (size_t)did)) {
                ls_destroy(idx);
                fclose(fp);
                return NULL;
            }

            size_t before = cur->count;
            if (ls_posting_append(&idx->posting_lists[tid], (size_t)did, w,
                                      block_size) != 0) {
                ls_destroy(idx);
                fclose(fp);
                return NULL;
            }
            idx->total_postings += cur->count - before;
        }
    }

    fclose(fp);
    return idx;
}
