#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/index/hnsw_bulk.h"
#include "../../src/index/hnsw_internal.h"
#include "../test_tmp.h"
#include "core/utils.h"
#include "schema/vector.h"
#include "storage/database.h"
#include "storage/db_internal.h"

#define CHECK(c, m) do { if (!(c)) { printf("FAIL: %s (line %d)\n", (m), __LINE__); return 1; } } while (0)

enum { DIM = 50, ROWS = 12000, EXTRA = 1500, QUERIES = 100, K = 10 };

static float g_rows[ROWS + EXTRA][DIM];
static float g_queries[QUERIES][DIM];
static uint32_t g_seed = 12345;

static float noise(void) {
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) s += (float)gv_xorshift32(&g_seed) / 4294967296.0f - 0.5f;
    return s;
}

/** @brief Clustered rows of uneven length, every fifth one an exact copy of one of 40 rows. */
static void make_rows(void) {
    static float centre[60][DIM];
    for (size_t c = 0; c < 60; ++c)
        for (size_t j = 0; j < DIM; ++j) centre[c][j] = noise();
    for (size_t i = 0; i < ROWS + EXTRA + QUERIES; ++i) {
        float *v = i < ROWS + EXTRA ? g_rows[i] : g_queries[i - ROWS - EXTRA];
        const float *c = centre[gv_xorshift32(&g_seed) % 60];
        float len = 1.0f + 0.3f * noise();
        for (size_t j = 0; j < DIM; ++j) v[j] = (c[j] + 0.7f * noise()) * len;
        if (i < ROWS && i >= 40 && i % 5 == 0) memcpy(v, g_rows[gv_xorshift32(&g_seed) % 40], sizeof(g_rows[0]));
    }
}

/** @brief Mean recall of @p ix over QUERIES rows at @p qs against a scan of the @p n at @p rows, counting distances up to @p slack worse as hits. */
static double recall_of(void *ix, const float *rows, size_t n, const float *qs, GV_DistanceType metric, float slack) {
    size_t hits = 0;
    static float d[ROWS + EXTRA];
    for (size_t q = 0; q < QUERIES; ++q) {
        float best[K];
        size_t got = 0;
        gv_distance_rows(qs + q * DIM, rows, n, DIM, metric, d);
        for (size_t i = 0; i < n; ++i) {
            if (got == K && d[i] >= best[K - 1]) continue;
            size_t j = got < K ? got++ : K - 1;
            for (; j > 0 && best[j - 1] > d[i]; --j) best[j] = best[j - 1];
            best[j] = d[i];
        }
        GV_Vector v = {DIM, (float *)qs + q * DIM, NULL};
        GV_SearchResult r[K];
        int m = gv_hnsw_search(ix, &v, K, r, metric, NULL, NULL);
        for (int i = 0; i < m; ++i) hits += d[r[i].id] <= best[K - 1] + slack;
        gv_search_results_free(r, m > 0 ? (size_t)m : 0);
    }
    return (double)hits / (QUERIES * K);
}

/** @brief Recall of @p ix over the first @p n rows. */
static double recall(void *ix, size_t n, GV_DistanceType metric) {
    return recall_of(ix, g_rows[0], n, g_queries[0], metric, 1e-4f);
}

/** @brief Nodes of @p ix a walk from the entry point down all levels cannot reach. */
static size_t unreached(const GV_HNSWIndex *ix) {
    uint8_t *seen = calloc(ix->count, 1);
    size_t *queue = malloc(ix->count * sizeof(size_t)), n = 0;
    seen[ix->entry_point] = 1;
    queue[n++] = ix->entry_point;
    for (size_t at = 0; at < n; ++at) {
        for (size_t lv = 0; lv <= ix->nodes[queue[at]].level; ++lv) {
            const int32_t *nb = gv_hnsw_nb_begin(ix, queue[at], lv);
            for (size_t j = 0; j < gv_hnsw_max_nb(ix, lv) && nb[j] >= 0; ++j) {
                if (seen[nb[j]]) continue;
                seen[nb[j]] = 1;
                queue[n++] = (size_t)nb[j];
            }
        }
    }
    size_t lost = 0;
    for (size_t i = 0; i < ix->count; ++i) lost += !seen[i] && !ix->nodes[i].deleted;
    free(seen);
    free(queue);
    return lost;
}

/** @brief 1 when every list of @p ix holds valid neighbours of its level, distinct but for free slots that repeat the first. */
static int well_formed(const GV_HNSWIndex *ix) {
    for (size_t i = 0; i < ix->count; ++i) {
        for (size_t lv = 0; lv <= ix->nodes[i].level; ++lv) {
            const int32_t *nb = gv_hnsw_nb_begin(ix, i, lv);
            size_t mx = gv_hnsw_max_nb(ix, lv), n = 0;
            while (n < mx && nb[n] >= 0) ++n;
            for (size_t j = 0; j < mx; ++j) {
                if (j >= n) {
                    if (nb[j] >= 0) return 0;
                    continue;
                }
                if ((size_t)nb[j] >= ix->count || (size_t)nb[j] == i || ix->nodes[nb[j]].level < lv) return 0;
                for (size_t k = 1; k < j; ++k)
                    if (nb[k] == nb[j] && nb[j] != nb[0]) return 0;
            }
        }
    }
    return 1;
}

static void *new_index(GV_DistanceType metric, size_t efc) {
    GV_HNSWConfig cfg = {.M = 16, .efConstruction = efc, .efSearch = 100, .distance_type = metric};
    return gv_hnsw_create(DIM, &cfg, NULL);
}

static int test_kernels(void) {
    enum { STRIDE = 96, NB = 24 };
    static uint8_t a[3 * STRIDE], b[NB * STRIDE];
    int32_t want[3 * NB], got[3 * NB];
    for (int round = 0; round < 2; ++round) {
        for (size_t i = 0; i < sizeof(a); ++i) a[i] = round ? 127 : (uint8_t)(gv_xorshift32(&g_seed) & 127u);
        for (size_t i = 0; i < sizeof(b); ++i) b[i] = round ? 127 : (uint8_t)(gv_xorshift32(&g_seed) & 127u);
        const uint8_t *rows[3] = {a, a + STRIDE, a + 2 * STRIDE};
        gv_bulk_dots_plain(rows, b, NB, STRIDE, want);
        gv_bulk_dots()(rows, b, NB, STRIDE, got);
        CHECK(memcmp(want, got, sizeof(want)) == 0, "kernels agree");
    }
    return 0;
}

static int test_build(GV_DistanceType metric) {
    GV_HNSWIndex *ix = new_index(metric, 200);
    CHECK(ix, "build: create");
    for (size_t i = 0; i < ROWS; ++i) CHECK(soa_storage_add(ix->soa_storage, g_rows[i], NULL) == i, "build: rows");
    CHECK(gv_hnsw_build_parallel(ix, 4) == 0, "build: runs");
    CHECK(gv_hnsw_unlinked_count(ix) == 0 && gv_hnsw_link_floor(ix) == ROWS, "build: all linked");
    CHECK(well_formed(ix), "build: lists are well formed");
    CHECK(unreached(ix) == 0, "build: every node can be reached");
    size_t top = 0;
    for (size_t i = 0; i < ROWS; ++i) top = ix->nodes[i].level > top ? ix->nodes[i].level : top;
    CHECK(ix->nodes[ix->entry_point].level == top, "build: entry point on the top level");
    double r = recall(ix, ROWS, metric);
    printf("metric %d: recall %.3f\n", (int)metric, r);
    CHECK(r >= 0.97, "build: recall");
    for (size_t i = ROWS; i < ROWS + EXTRA; ++i) CHECK(gv_hnsw_insert_raw(ix, g_rows[i], DIM) == 0, "build: later rows link");
    CHECK(gv_hnsw_unlinked_count(ix) == 0 && well_formed(ix) && recall(ix, ROWS + EXTRA, metric) >= 0.97, "build: later rows are found");
    gv_hnsw_destroy(ix);
    return 0;
}

static int test_plan_refuses(void) {
    CHECK(gv_hnsw_bulk_plan(NULL) == NULL, "plan: no index");
    GV_HNSWIndex *few = new_index(GV_DISTANCE_EUCLIDEAN, 200), *taxi = new_index(GV_DISTANCE_MANHATTAN, 200),
                 *slow = new_index(GV_DISTANCE_EUCLIDEAN, 2000);
    CHECK(few && taxi && slow, "plan: create");
    size_t slot;
    for (size_t i = 0; i < ROWS; ++i) {
        GV_Vector v = {DIM, g_rows[i], NULL};
        if (i < 1000) CHECK(gv_hnsw_insert_deferred(few, &v, &slot) == 0, "plan: few");
        CHECK(gv_hnsw_insert_deferred(taxi, &v, &slot) == 0 && gv_hnsw_insert_deferred(slow, &v, &slot) == 0, "plan: rows");
    }
    CHECK(gv_hnsw_bulk_plan(few) == NULL, "plan: small sets are linked one by one");
    CHECK(gv_hnsw_bulk_plan(taxi) == NULL, "plan: other metrics are linked one by one");
    CHECK(gv_hnsw_bulk_plan(slow) == NULL, "plan: a very large efConstruction is linked one by one");
    gv_hnsw_destroy(few);
    gv_hnsw_destroy(taxi);
    gv_hnsw_destroy(slow);
    return 0;
}

/** @brief Rows changed, deleted and added while a job runs, and a job dropped half way. */
static int test_changes_meanwhile(void) {
    GV_HNSWIndex *ix = new_index(GV_DISTANCE_EUCLIDEAN, 200);
    size_t slot;
    for (size_t i = 0; i < ROWS; ++i) {
        GV_Vector v = {DIM, g_rows[i], NULL};
        CHECK(gv_hnsw_insert_deferred(ix, &v, &slot) == 0 && slot == i, "meanwhile: rows");
        if (i < 2000) CHECK(gv_hnsw_link_vector(ix, i) == 0, "meanwhile: some rows are linked already");
    }
    for (int whole = 0; whole < 2; ++whole) {
        GV_HNSWBulk *job = gv_hnsw_bulk_plan(ix);
        GV_HNSWBulkLane *lane = gv_hnsw_bulk_open(job);
        CHECK(job && lane, "meanwhile: job");
        int rc = GV_BULK_WORK;
        for (size_t step = 0; (whole || step < 60) && (rc = gv_hnsw_bulk_fetch(lane)) > 0; ++step) {
            (void)gv_hnsw_bulk_crunch(lane);
            if (!whole || step != 60) continue;
            CHECK(gv_hnsw_update(ix, 5000, g_rows[ROWS], DIM) == 0 && gv_hnsw_update(ix, 7, g_rows[ROWS + 1], DIM) == 0, "meanwhile: update");
            CHECK(gv_hnsw_delete(ix, 6000) == 0 && gv_hnsw_delete(ix, 8) == 0, "meanwhile: delete");
            for (size_t i = ROWS; i < ROWS + EXTRA; ++i) {
                GV_Vector v = {DIM, g_rows[i], NULL};
                CHECK(gv_hnsw_insert_deferred(ix, &v, &slot) == 0, "meanwhile: insert");
                if (i % 2) CHECK(gv_hnsw_link_vector(ix, slot) == 0, "meanwhile: link");
            }
        }
        CHECK(whole ? rc == GV_BULK_DONE : gv_hnsw_unlinked_count(ix) == ROWS - 2000, "meanwhile: end");
        gv_hnsw_bulk_close(lane);
        gv_hnsw_bulk_free(job);
    }
    CHECK(ix->nodes[5000].link_state == GV_HNSW_PENDING, "meanwhile: a changed row is left for a later link");
    CHECK(gv_hnsw_unlinked_count(ix) == EXTRA / 2 + 1, "meanwhile: only new and changed rows are left");
    CHECK(gv_hnsw_link_vectors(ix, NULL, 0, 4) == 0 && gv_hnsw_unlinked_count(ix) == 0, "meanwhile: the rest");
    CHECK(well_formed(ix) && unreached(ix) <= ROWS / 100, "meanwhile: graph");
    memcpy(g_rows[5000], g_rows[ROWS], sizeof(g_rows[0]));
    memcpy(g_rows[7], g_rows[ROWS + 1], sizeof(g_rows[0]));
    CHECK(recall(ix, ROWS + EXTRA, GV_DISTANCE_EUCLIDEAN) >= 0.96, "meanwhile: recall");
    gv_hnsw_destroy(ix);
    return 0;
}

/** @brief Index over @p n rows of @p rows, none linked yet. */
static GV_HNSWIndex *pending_index(GV_DistanceType metric, const float *rows, size_t n) {
    GV_HNSWIndex *ix = new_index(metric, 200);
    size_t slot;
    for (size_t i = 0; ix && i < n; ++i) {
        GV_Vector v = {DIM, (float *)rows + i * DIM, NULL};
        if (gv_hnsw_insert_deferred(ix, &v, &slot) != 0) return NULL;
    }
    return ix;
}

/** @brief 1 when a search for @p q returns node @p want. */
static int finds(void *ix, const float *q, size_t want) {
    GV_SearchResult r[K];
    GV_Vector v = {DIM, (float *)q, NULL};
    int n = gv_hnsw_search(ix, &v, K, r, GV_DISTANCE_EUCLIDEAN, NULL, NULL), hit = 0;
    for (int i = 0; i < n; ++i) hit |= r[i].id == want;
    gv_search_results_free(r, n > 0 ? (size_t)n : 0);
    return hit;
}

/** @brief One very large column must not make different rows look like copies. */
static int test_large_column(void) {
    static float keep[ROWS + EXTRA + QUERIES];
    for (size_t i = 0; i < ROWS + EXTRA + QUERIES; ++i) {
        float *v = i < ROWS + EXTRA ? g_rows[i] : g_queries[i - ROWS - EXTRA];
        keep[i] = v[0];
        v[0] = 1e9f;
    }
    GV_HNSWIndex *ix = pending_index(GV_DISTANCE_EUCLIDEAN, g_rows[0], ROWS);
    CHECK(ix && gv_hnsw_link_vectors(ix, NULL, 0, 4) == 0, "column: one by one");
    double slow = recall(ix, ROWS, GV_DISTANCE_EUCLIDEAN);
    gv_hnsw_destroy(ix);
    ix = pending_index(GV_DISTANCE_EUCLIDEAN, g_rows[0], ROWS);
    GV_HNSWBulk *job = gv_hnsw_bulk_plan(ix);
    CHECK(job && gv_hnsw_bulk_run(job, 4) == 0, "column: job");
    gv_hnsw_bulk_free(job);
    double fast = recall(ix, ROWS, GV_DISTANCE_EUCLIDEAN);
    printf("one column at 1e9: recall %.3f one by one, %.3f in bulk\n", slow, fast);
    CHECK(fast >= slow - 0.03, "column: recall");
    gv_hnsw_destroy(ix);
    for (size_t i = 0; i < ROWS + EXTRA + QUERIES; ++i) (i < ROWS + EXTRA ? g_rows[i] : g_queries[i - ROWS - EXTRA])[0] = keep[i];
    return 0;
}

/** @brief The copies of a row that changes while a job runs must stay findable. */
static int test_changed_copy(void) {
    static float rows[ROWS][DIM];
    enum { GROUPS = 100, COPIES = 8 };
    for (size_t i = 0; i < ROWS; ++i)
        for (size_t j = 0; j < DIM; ++j) rows[i][j] = i < GROUPS * COPIES && i >= GROUPS ? rows[i % GROUPS][j] : noise();
    for (size_t at = 1; at < 5; at += 3) {
        GV_HNSWIndex *ix = pending_index(GV_DISTANCE_EUCLIDEAN, rows[0], ROWS);
        CHECK(ix, "copies: create");
        GV_HNSWBulk *job = gv_hnsw_bulk_plan(ix);
        GV_HNSWBulkLane *lane = gv_hnsw_bulk_open(job);
        CHECK(job && lane, "copies: job");
        size_t kept[GROUPS];
        for (size_t g = 0; g < GROUPS; ++g) {
            kept[g] = g;
            for (size_t i = g; i < GROUPS * COPIES; i += GROUPS)
                if (ix->nodes[i].level > ix->nodes[kept[g]].level) kept[g] = i;
        }
        for (size_t step = 0; gv_hnsw_bulk_fetch(lane) > 0; ++step) {
            (void)gv_hnsw_bulk_crunch(lane);
            for (size_t g = 0; step == at * 20 && g < GROUPS; ++g)
                CHECK(gv_hnsw_update(ix, kept[g], g_rows[ROWS + g], DIM) == 0, "copies: update");
        }
        gv_hnsw_bulk_close(lane);
        gv_hnsw_bulk_free(job);
        CHECK(gv_hnsw_link_vectors(ix, NULL, 0, 4) == 0 && gv_hnsw_unlinked_count(ix) == 0, "copies: the rest");
        size_t lost = 0;
        for (size_t g = 0; g < GROUPS; ++g) {
            size_t copy = kept[g] == g ? g + GROUPS : g;
            lost += !finds(ix, rows[g], copy) || !finds(ix, g_rows[ROWS + g], kept[g]);
        }
        printf("copies: step %zu, %zu groups lost, %zu nodes cannot be reached\n", at * 20, lost, unreached(ix));
        CHECK(lost == 0 && unreached(ix) == 0, "copies: found");
        gv_hnsw_destroy(ix);
    }
    return 0;
}

/** @brief The entry row changing while a job runs must be linked where it now belongs. */
static int test_changed_entry(void) {
    for (size_t at = 1; at < 400; at += 171) {
        GV_HNSWIndex *ix = pending_index(GV_DISTANCE_EUCLIDEAN, g_rows[0], ROWS);
        CHECK(ix, "entry: create");
        GV_HNSWBulk *job = gv_hnsw_bulk_plan(ix);
        GV_HNSWBulkLane *lane = gv_hnsw_bulk_open(job);
        CHECK(job && lane, "entry: job");
        size_t top = 0, step = 0;
        for (size_t i = 1; i < ROWS; ++i) top = ix->nodes[i].level > ix->nodes[top].level ? i : top;
        for (; gv_hnsw_bulk_fetch(lane) > 0; ++step) {
            (void)gv_hnsw_bulk_crunch(lane);
            if (step == at) CHECK(gv_hnsw_update(ix, top, g_rows[ROWS], DIM) == 0, "entry: update");
        }
        gv_hnsw_bulk_close(lane);
        gv_hnsw_bulk_free(job);
        CHECK(step > at && gv_hnsw_link_vectors(ix, NULL, 0, 4) == 0 && gv_hnsw_unlinked_count(ix) == 0, "entry: the rest");
        float d;
        const int32_t *nb = gv_hnsw_nb_begin(ix, top, 0);
        size_t nearby = 0;
        GV_SearchResult r[K];
        GV_Vector v = {DIM, g_rows[ROWS], NULL};
        int n = gv_hnsw_search(ix, &v, K, r, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        CHECK(n == K, "entry: search");
        for (size_t j = 0; j < gv_hnsw_max_nb(ix, 0) && nb[j] >= 0; ++j) {
            gv_distance_rows(g_rows[ROWS], g_rows[nb[j]], 1, DIM, GV_DISTANCE_EUCLIDEAN, &d);
            nearby += d <= r[K - 1].distance;
        }
        gv_search_results_free(r, (size_t)n);
        CHECK(nearby > 0 && finds(ix, g_rows[ROWS], top) && well_formed(ix) && unreached(ix) == 0, "entry: linked to its new neighbours");
        gv_hnsw_destroy(ix);
    }
    return 0;
}

/** @brief A lane may still hold a unit when a compaction frees the index. */
static int test_index_gone(void) {
    GV_HNSWIndex *ix = pending_index(GV_DISTANCE_DOT_PRODUCT, g_rows[0], ROWS);
    CHECK(ix, "gone: create");
    GV_HNSWBulk *job = gv_hnsw_bulk_plan(ix);
    GV_HNSWBulkLane *lane = gv_hnsw_bulk_open(job);
    CHECK(job && lane, "gone: job");
    for (size_t step = 0; step < 80; ++step) {
        CHECK(gv_hnsw_bulk_fetch(lane) == GV_BULK_WORK, "gone: work");
        if (step < 60) (void)gv_hnsw_bulk_crunch(lane);
    }
    gv_hnsw_destroy(ix);
    CHECK(gv_hnsw_bulk_crunch(lane) == 1, "gone: crunch");
    gv_hnsw_bulk_close(lane);
    gv_hnsw_bulk_free(job);
    return 0;
}

/** @brief With @p share of 1000 rows scaled by @p scale a job ends, plans no other for them, and all rows get linked. */
static int check_scaled(GV_DistanceType metric, float scale, size_t share) {
    static float rows[ROWS][DIM];
    uint32_t seed = 77;
    for (size_t i = 0; i < ROWS; ++i) {
        float s = i <= QUERIES || gv_xorshift32(&seed) % 1000 < share ? scale : 1.0f;
        for (size_t j = 0; j < DIM; ++j) rows[i][j] = g_rows[i][j] * s;
    }
    GV_HNSWIndex *ix = pending_index(metric, rows[0], ROWS);
    CHECK(ix, "scaled: create");
    GV_HNSWBulk *job = gv_hnsw_bulk_plan(ix);
    CHECK(job, "scaled: job");
    (void)gv_hnsw_bulk_run(job, 4);
    gv_hnsw_bulk_free(job);
    size_t left = gv_hnsw_unlinked_count(ix);
    CHECK(gv_hnsw_bulk_plan(ix) == NULL, "scaled: no second job");
    CHECK(gv_hnsw_link_vectors(ix, NULL, 0, 4) == 0 && gv_hnsw_unlinked_count(ix) == 0 && well_formed(ix), "scaled: all linked");
    double r = recall_of(ix, rows[0], ROWS, rows[1], metric, 0.0f);
    printf("metric %d, %zu of 1000 rows scaled by %g: %zu left out, their recall %.3f\n", (int)metric, share, (double)scale, left, r);
    fflush(stdout);
    CHECK(scale > 1.0f || r >= 0.95, "scaled: recall");
    gv_hnsw_destroy(ix);
    return 0;
}

static int test_scaled(void) {
    return check_scaled(GV_DISTANCE_EUCLIDEAN, 1e25f, 1000) || check_scaled(GV_DISTANCE_EUCLIDEAN, 1e25f, 100) ||
           check_scaled(GV_DISTANCE_EUCLIDEAN, 1e-18f, 100) || check_scaled(GV_DISTANCE_COSINE, 1e-19f, 100);
}

/** @brief A row growing beyond what codes hold while a job runs stops the job instead of leaving its lanes waiting. */
static int test_overflow_meanwhile(void) {
    GV_HNSWIndex *ix = pending_index(GV_DISTANCE_EUCLIDEAN, g_rows[0], ROWS);
    CHECK(ix, "overflow: create");
    GV_HNSWBulk *job = gv_hnsw_bulk_plan(ix);
    GV_HNSWBulkLane *lane = gv_hnsw_bulk_open(job);
    CHECK(job && lane, "overflow: job");
    float big[DIM];
    int rc;
    for (size_t step = 0; (rc = gv_hnsw_bulk_fetch(lane)) == GV_BULK_WORK; ++step) {
        (void)gv_hnsw_bulk_crunch(lane);
        for (size_t i = 0; step == 46 && i < ROWS; ++i) {
            for (size_t j = 0; j < DIM; ++j) big[j] = g_rows[i][j] * 1e25f;
            CHECK(gv_hnsw_update(ix, i, big, DIM) == 0, "overflow: update");
        }
    }
    CHECK(rc == GV_BULK_FAILED, "overflow: the job stops");
    gv_hnsw_bulk_close(lane);
    gv_hnsw_bulk_free(job);
    gv_hnsw_destroy(ix);
    return 0;
}

/** @brief Very large values in a database: waiting, compacting, saving and replaying the log all end. */
static int test_large_values(void) {
    static float rows[ROWS][DIM];
    char path[256], links[320];
    for (size_t i = 0; i < ROWS; ++i)
        for (size_t j = 0; j < DIM; ++j) rows[i][j] = g_rows[i][j] * (i < ROWS / 10 ? 1.0f : 1e25f);
    gv_test_make_temp_path(path, sizeof(path), "bulk_large", ".db");
    snprintf(links, sizeof(links), "%s.wal.links", path);
    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db && db_add_vectors(db, rows[0], ROWS, DIM) == 0 && db_wait_indexed(db) == 0, "large: load");
    CHECK(db_delete_vector_by_index(db, 5) == 0 && db_compact_now(db) == 0, "large: compact");
    CHECK(db_wait_indexed(db) == 0 && gv_hnsw_unlinked_count(db->hnsw_index) == 0, "large: linked");
    db_close(db);
    (void)remove(links);
    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db && db_wait_indexed(db) == 0 && db->count == ROWS - 1, "large: reopen from the log");
    CHECK(gv_hnsw_unlinked_count(db->hnsw_index) == 0 && db_save(db, path) == 0, "large: save");
    db_close(db);
    gv_test_remove_db(path);
    (void)remove(links);
    return 0;
}

static int g_stop;

/** @brief Search, insert and delete while the linker works. */
static void *traffic(void *arg) {
    GV_Database *db = arg;
    for (size_t i = 0; !__atomic_load_n(&g_stop, __ATOMIC_ACQUIRE); ++i) {
        GV_SearchResult r[K];
        int n = db_search(db, g_queries[i % QUERIES], K, r, GV_DISTANCE_EUCLIDEAN);
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < a; ++b)
                if (r[a].id == r[b].id) printf("FAIL: a row came back twice\n"), exit(1);
        gv_search_results_free(r, n > 0 ? (size_t)n : 0);
        if (i < EXTRA && db_add_vector(db, g_rows[ROWS + i], DIM) != 0) printf("FAIL: insert\n"), exit(1);
        if (i % 50 == 0) (void)db_delete_vector_by_index(db, ROWS + i / 50);
    }
    return NULL;
}

static int test_database(void) {
    char path[256], links[320];
    gv_test_make_temp_path(path, sizeof(path), "bulk_db", ".db");
    snprintf(links, sizeof(links), "%s.wal.links", path);
    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db && db_add_vectors(db, g_rows[0], ROWS, DIM) == 0, "db: load");
    pthread_t th[2];
    for (int t = 0; t < 2; ++t) CHECK(pthread_create(&th[t], NULL, traffic, db) == 0, "db: thread");
    CHECK(db_wait_indexed(db) == 0, "db: wait");
    CHECK(db_compact(db) == 0, "db: compaction while serving");
    __atomic_store_n(&g_stop, 1, __ATOMIC_RELEASE);
    for (int t = 0; t < 2; ++t) pthread_join(th[t], NULL);
    CHECK(db_wait_indexed(db) == 0 && gv_hnsw_unlinked_count(db->hnsw_index) == 0, "db: linked");
    CHECK(well_formed(db->hnsw_index) && unreached(db->hnsw_index) <= ROWS / 100, "db: graph");
    db_close(db);
    (void)remove(links);
    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db != NULL, "db: reopen from the log");
    db_close(db);
    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db && db_wait_indexed(db) == 0 && well_formed(db->hnsw_index) && unreached(db->hnsw_index) <= ROWS / 100, "db: graph after reopen");
    db_close(db);
    gv_test_remove_db(path);
    (void)remove(links);
    return 0;
}

static int test_builds(void) {
    return test_build(GV_DISTANCE_EUCLIDEAN) || test_build(GV_DISTANCE_COSINE) || test_build(GV_DISTANCE_DOT_PRODUCT);
}

/** @brief Run every test, or only those named on the command line. */
int main(int argc, char **argv) {
    static const struct { const char *name; int (*run)(void); } tests[] = {
        {"kernels", test_kernels}, {"builds", test_builds}, {"plan", test_plan_refuses}, {"changes", test_changes_meanwhile},
        {"column", test_large_column}, {"copy", test_changed_copy}, {"entry", test_changed_entry}, {"gone", test_index_gone},
        {"scaled", test_scaled}, {"overflow", test_overflow_meanwhile}, {"large", test_large_values}, {"database", test_database}};
    make_rows();
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
        int named = argc < 2;
        for (int a = 1; a < argc; ++a) named |= strcmp(argv[a], tests[i].name) == 0;
        if (named && tests[i].run() != 0) return 1;
    }
    printf("all passed\n");
    return 0;
}
