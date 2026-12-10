#include "search/recall.h"
#include "search/distance.h"
#include "storage/db_index_ops.h"
#include "core/memory.h"

int db_evaluate_recall(const GV_Database *db, const float *queries, size_t nq,
                       size_t dim, size_t k, GV_DistanceType metric,
                       GV_RecallReport *out) {
    if (!db || !queries || !out || nq == 0 || k == 0 || dim == 0) return -1;
    if (!db->soa_storage || dim != db->dimension) return -1;
    size_t n = db_count_locked(db);
    if (n == 0) return -1;
    if (k > n) k = n;

    GV_SearchResult *gt = (GV_SearchResult *)gv_alloc(k * sizeof(GV_SearchResult));
    GV_SearchResult *ann = (GV_SearchResult *)gv_alloc(k * sizeof(GV_SearchResult));
    if (!gt || !ann) { gv_free(gt); gv_free(ann); return -1; }

    GV_DbSearchSpec exact;
    db_search_spec_init(&exact, db, metric);
    exact.materialize = 0;
    exact.exhaustive = 1;

    double acc = 0.0;
    for (size_t q = 0; q < nq; q++) {
        const float *qd = queries + q * dim;
        int gn = db_search_spec(db, qd, k, gt, &exact);
        int an = db_search_ids(db, qd, k, ann, metric);
        if (gn < 0 || an < 0) { gv_free(gt); gv_free(ann); return -1; }

        size_t hit = 0;
        for (int i = 0; i < gn; i++)
            for (int j = 0; j < an; j++)
                if (ann[j].id == gt[i].id) { hit++; break; }
        acc += gn ? (double)hit / (double)gn : 0.0;
    }

    gv_free(gt); gv_free(ann);
    out->recall = acc / (double)nq;
    out->queries = nq;
    out->k = k;
    return 0;
}
