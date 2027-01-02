#include "search/recall.h"
#include "search/distance.h"
#include "storage/db_index_ops.h"
#include "core/memory.h"

#include <pthread.h>
#include <stdint.h>

#define GV_RECALL_GROUP 16u  /**< Queries answered per hold of the read lock. */

int db_evaluate_recall(const GV_Database *db, const float *queries, size_t nq,
                       size_t dim, size_t k, GV_DistanceType metric,
                       GV_RecallReport *out) {
    if (!db || !queries || !out || nq == 0 || k == 0 || dim == 0) return -1;
    if (!db->soa_storage || dim != db->dimension) return -1;
    size_t n = db_count(db);
    if (n == 0) return -1;
    if (k > n) k = n;
    if (k > SIZE_MAX / GV_RECALL_GROUP / sizeof(GV_SearchResult)) return -1;

    GV_SearchResult *gt = (GV_SearchResult *)gv_alloc(GV_RECALL_GROUP * k * sizeof(GV_SearchResult));
    GV_SearchResult *ann = (GV_SearchResult *)gv_alloc(GV_RECALL_GROUP * k * sizeof(GV_SearchResult));
    int gc[GV_RECALL_GROUP], ac[GV_RECALL_GROUP];
    int rc = gt && ann ? 0 : -1;

    GV_DbSearchSpec exact;
    db_search_spec_init(&exact, db, metric);
    exact.materialize = 0;
    exact.exhaustive = 1;

    double acc = 0.0;
    for (size_t at = 0, m; rc == 0 && at < nq; at += m) {
        const float *qd = queries + at * dim;
        m = nq - at < GV_RECALL_GROUP ? nq - at : GV_RECALL_GROUP;
        pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
        rc = db_search_scan_locked(db, qd, m, k, gt, &exact, gc);
        pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
        if (rc > 0) {
            rc = 0;
            for (size_t q = 0; q < m && rc == 0; q++) {
                gc[q] = db_search_spec(db, qd + q * dim, k, gt + q * k, &exact);
                if (gc[q] < 0) rc = -1;
            }
        }
        if (rc == 0 && db_search_batch_ids(db, qd, m, k, ann, metric, ac) < 0) rc = -1;
        for (size_t q = 0; q < m && rc == 0; q++) {
            size_t hit = 0;
            for (int i = 0; i < gc[q]; i++)
                for (int j = 0; j < ac[q]; j++)
                    if (ann[q * k + (size_t)j].id == gt[q * k + (size_t)i].id) { hit++; break; }
            acc += gc[q] ? (double)hit / (double)gc[q] : 0.0;
        }
    }

    gv_free(gt);
    gv_free(ann);
    if (rc != 0) return -1;
    out->recall = acc / (double)nq;
    out->queries = nq;
    out->k = k;
    return 0;
}
