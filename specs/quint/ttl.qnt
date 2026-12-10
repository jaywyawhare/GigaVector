// -*- mode: quint ---
//
// ttl.qnt — model of TTL expiry (src/admin/ttl.c).
//
// `ttl_cleanup_expired` cannot hold the TTL lock while it deletes: module
// locks and `db` locks are never held together (docs/lock_ordering.md). It
// used to collect expired indices under mgr->mutex, release it, and delete
// them without re-checking, so a concurrent `ttl_set` (extension) or
// `ttl_remove` in that gap was ignored and the vector was deleted anyway.
//
// The fix makes collection a CLAIM: under mgr->mutex every expired entry is
// marked `expiring`, and `ttl_set` / `ttl_remove` refuse to touch a claimed
// entry. After the lock is dropped the claimed vectors are deleted; a delete
// that fails releases its claim so the next pass retries it.
//
// db_delete_vector_by_index is tombstone-based (no compaction or renumbering),
// so indices in a claimed batch stay valid.

module ttl_proto {
  const VECTORS: Set[int]
  const MAX_TIME: int

  var now: int
  // vector -> absolute expiry time. Absent = no TTL set.
  var expireAt: int -> int
  var hasTtl: Set[int]
  // Vectors still present in the database.
  var alive: Set[int]
  var pendingDelete: Set[int]

  action init = all {
    now' = 0,
    expireAt' = Map(),
    hasTtl' = Set(),
    alive' = VECTORS,
    pendingDelete' = Set(),
  }

  /// ttl_set_absolute is allowed: the vector is live and not claimed by a cleanup.
  def canSetTtl(v: int): bool = alive.contains(v) and not(pendingDelete.contains(v))

  /// ttl_remove is allowed: the vector has a TTL and is not claimed by a cleanup.
  def canRemoveTtl(v: int): bool = hasTtl.contains(v) and not(pendingDelete.contains(v))

  /// ttl_set_absolute: refused while a cleanup has claimed the entry.
  action setTtl(v: int, t: int): bool = all {
    canSetTtl(v),
    expireAt' = expireAt.put(v, t),
    hasTtl' = hasTtl.union(Set(v)),
    now' = now, alive' = alive, pendingDelete' = pendingDelete,
  }

  /// ttl_remove: refused while a cleanup has claimed the entry.
  action removeTtl(v: int): bool = all {
    canRemoveTtl(v),
    hasTtl' = hasTtl.exclude(Set(v)),
    expireAt' = expireAt, now' = now, alive' = alive, pendingDelete' = pendingDelete,
  }

  action tick = all {
    now < MAX_TIME,
    now' = now + 1,
    expireAt' = expireAt, hasTtl' = hasTtl, alive' = alive, pendingDelete' = pendingDelete,
  }

  /// Phase 1 of ttl_cleanup_expired: claim every expired, unclaimed entry
  /// under mgr->mutex, then drop the lock.
  action cleanupClaim = all {
    val expired = hasTtl.filter(v => and {
      alive.contains(v),
      not(pendingDelete.contains(v)),
      expireAt.get(v) <= now,
    })
    all {
      expired.size() > 0,
      pendingDelete' = pendingDelete.union(expired),
      now' = now, expireAt' = expireAt, hasTtl' = hasTtl, alive' = alive,
    }
  }

  /// Phase 2: a claimed vector is deleted and its entry removed.
  action cleanupApply(v: int): bool = all {
    pendingDelete.contains(v),
    alive' = alive.exclude(Set(v)),
    hasTtl' = hasTtl.exclude(Set(v)),
    pendingDelete' = pendingDelete.exclude(Set(v)),
    now' = now, expireAt' = expireAt,
  }

  /// Phase 2, failure path: the delete failed, so the claim is released and
  /// the entry stays for the next pass.
  action cleanupFail(v: int): bool = all {
    pendingDelete.contains(v),
    pendingDelete' = pendingDelete.exclude(Set(v)),
    now' = now, expireAt' = expireAt, hasTtl' = hasTtl, alive' = alive,
  }

  action step = any {
    tick,
    cleanupClaim,
    nondet v = VECTORS.oneOf()
    nondet t = 0.to(MAX_TIME).oneOf()
    setTtl(v, t),
    nondet v = VECTORS.oneOf()
    removeTtl(v),
    nondet v = VECTORS.oneOf()
    cleanupApply(v),
    nondet v = VECTORS.oneOf()
    cleanupFail(v),
  }

  // ---- invariants ---------------------------------------------------------

  /// A vector is deleted only if its CURRENT TTL says it has expired: nothing
  /// can extend or drop a TTL between the claim and the delete.
  val noPrematureExpiry: bool =
    pendingDelete.forall(v =>
      hasTtl.contains(v) and expireAt.get(v) <= now)

  /// A vector with no TTL at all is never queued for deletion.
  val noTtllessDeletion: bool =
    pendingDelete.forall(v => hasTtl.contains(v))

  /// Only live vectors are ever claimed.
  val claimsAreLive: bool = pendingDelete.subseteq(alive)

  val safety: bool = and { noPrematureExpiry, noTtllessDeletion, claimsAreLive }
}

module ttl {
  import ttl_proto(VECTORS = Set(1, 2), MAX_TIME = 4).*

  /// A vector expires and is claimed; extending its TTL before the delete lands
  /// is refused.
  run extendDuringCleanupTest =
    init
      .then(setTtl(1, 1))
      .then(tick)
      .then(cleanupClaim)
      .expect(and { pendingDelete == Set(1), noPrematureExpiry })
      .expect(not(canSetTtl(1)))
      .then(cleanupApply(1))
      .expect(and { not(alive.contains(1)), safety })

  /// The same window with ttl_remove: refused while claimed.
  run removeDuringCleanupTest =
    init
      .then(setTtl(2, 1))
      .then(tick)
      .then(cleanupClaim)
      .expect(not(canRemoveTtl(2)))
      .expect(noTtllessDeletion)

  /// A failed delete releases the claim, after which the TTL can change again.
  run failedDeleteReleasesClaimTest =
    init
      .then(setTtl(1, 1))
      .then(tick)
      .then(cleanupClaim)
      .then(cleanupFail(1))
      .expect(and { alive.contains(1), pendingDelete == Set() })
      .then(setTtl(1, 4))
      .expect(safety)
}
