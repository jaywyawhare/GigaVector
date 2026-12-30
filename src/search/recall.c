#include "search/recall.h"
#include "search/distance.h"
#include "storage/db_index_ops.h"
#include "core/memory.h"

#include <pthread.h>
#include <stdint.h>
#include <string.h>

int db_evaluate_recall(const GV_Database *db, const float *queries, size_t nq,
                       size_t dim, size_t k, GV_DistanceType metric,
                       GV_RecallReport *out) {
    if (!db || !queries || !out || nq == 0 || k == 0 || dim == 0) return -1;
    if (!db->soa_storage || dim != db->dimension) return -1;
    size_t n = db_count(db);
    if (n == 0) return -1;
    if (k > n) k = n;
    if (nq > SIZE_MAX / k) return -1;

    size_t slots = nq * k;
    GV_SearchResult *gt = (GV_SearchResult *)gv_alloc(slots * sizeof(GV_SearchResult));
    GV_SearchResult *ann = (GV_SearchResult *)gv_alloc(slots * sizeof(GV_SearchResult));
    int *gc = (int *)gv_alloc(nq * sizeof(int));
    int *ac = (int *)gv_alloc(nq * sizeof(int));
    int rc = -1;
    if (!gt || !ann || !gc || !ac) goto done;
    memset(gt, 0, slots * sizeof(GV_SearchResult));
    memset(ann, 0, slots * sizeof(GV_SearchResult));

    GV_DbSearchSpec exact;
    db_search_spec_init(&exact, db, metric);
    exact.materialize = 0;
    exact.exhaustive = 1;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int src = db_search_scan_locked(db, queries, nq, k, gt, &exact, gc);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    if (src > 0) {
        for (size_t q = 0; q < nq; q++) {
            gc[q] = db_search_spec(db, queries + q * dim, k, gt + q * k, &exact);
            if (gc[q] < 0) goto done;
        }
    } else if (src < 0) {
        goto done;
    }

    if (db_search_batch_ids(db, queries, nq, k, ann, metric, ac) < 0) goto done;

    double acc = 0.0;
    for (size_t q = 0; q < nq; q++) {
        int gn = gc[q], an = ac[q];
        size_t hit = 0;
        for (int i = 0; i < gn; i++)
            for (int j = 0; j < an; j++)
                if (ann[q * k + (size_t)j].id == gt[q * k + (size_t)i].id) { hit++; break; }
        acc += gn ? (double)hit / (double)gn : 0.0;
    }

    out->recall = acc / (double)nq;
    out->queries = nq;
    out->k = k;
    rc = 0;
done:
    gv_free(gt);
    gv_free(ann);
    gv_free(gc);
    gv_free(ac);
    return rc;
}
