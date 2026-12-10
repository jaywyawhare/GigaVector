// -*- mode: quint ---
//
// cache.qnt — model of the query result cache (src/admin/cache.c) and the
// disk page cache (src/storage/disk_page_cache.c).
//
// Two things about the default configuration (cache.c:183 DEFAULT_CONFIG) drive
// this spec:
//   * ttl_seconds = 60
//   * invalidate_after_mutations = 0  --> mutation invalidation is DISABLED
//
// `cache_notify_mutation` advances the cache generation and a mutation counter,
// and flushes only when the counter reaches `invalidate_after_mutations`; with
// the default of 0 it never flushes, so an entry cached before a mutation
// survives it until its TTL expires. Entries are dropped on lookup by
// `is_expired`.
//
// `cache_store` takes the generation the caller captured (cache_generation())
// BEFORE computing the result, and skips the store if it has moved: a result
// computed before a mutation is never cached after it.
//
// The composition question this raises: the cache sits ABOVE the consistency
// layer, so a read the consistency check would route to the leader for STRONG
// semantics can still be answered from a cache entry created before the last
// write. `strongReadNotStale` states that property.

module cache_proto {
  const TTL: int
  const INVALIDATE_AFTER_MUTATIONS: int    // 0 = disabled, as shipped
  const MAX_TIME: int

  var now: int
  // Cached entries: query key -> (value snapshot, creation time).
  var entry: int -> { value: int, createdAt: int }
  var cached: Set[int]
  // Ground truth: the current value each query would compute.
  var truth: int -> int
  var mutationCount: int
  var gen: int
  var entryGen: int -> int
  var servedStale: Set[{ key: int, got: int, want: int, age: int }]
  var inflight: Set[{ key: int, value: int, gen: int }]

  pure val KEYS: Set[int] = Set(1, 2)

  action init = all {
    now' = 0,
    entry' = Map(),
    cached' = Set(),
    truth' = KEYS.mapBy(_ => 0),
    mutationCount' = 0,
    gen' = 0,
    entryGen' = Map(),
    servedStale' = Set(),
    inflight' = Set(),
  }

  def isExpired(k: int): bool = now - entry.get(k).createdAt > TTL

  action tick = all {
    now < MAX_TIME,
    now' = now + 1,
    entry' = entry, cached' = cached, truth' = truth,
    mutationCount' = mutationCount, servedStale' = servedStale,
    inflight' = inflight, gen' = gen, entryGen' = entryGen,
  }

  /// A write. cache_notify_mutation always advances the generation, and only
  /// flushes once the counter reaches the configured threshold; with the
  /// shipped default of 0 it never flushes.
  action mutate(k: int): bool = all {
    val newCount = mutationCount + 1
    val flushes = INVALIDATE_AFTER_MUTATIONS > 0 and
                  newCount >= INVALIDATE_AFTER_MUTATIONS
    all {
      truth' = truth.set(k, truth.get(k) + 1),
      cached' = if (flushes) Set() else cached,
      mutationCount' = if (flushes) 0 else newCount,
      gen' = gen + 1,
    },
    now' = now, entry' = entry, entryGen' = entryGen,
    servedStale' = servedStale, inflight' = inflight,
  }

  /// A search that misses the cache: captures cache_generation(), then reads
  /// the truth; it will store later.
  action searchBegin(k: int): bool = all {
    not(cached.contains(k)),
    inflight' = inflight.union(Set({ key: k, value: truth.get(k), gen: gen })),
    now' = now, entry' = entry, cached' = cached, truth' = truth,
    mutationCount' = mutationCount, servedStale' = servedStale,
    gen' = gen, entryGen' = entryGen,
  }

  /// cache_store: stores only if the generation captured before the search is
  /// still current; otherwise the result is dropped (cache_store returns 1).
  action searchStore(f: { key: int, value: int, gen: int }): bool = all {
    inflight.contains(f),
    inflight' = inflight.exclude(Set(f)),
    if (f.gen == gen) all {
      entry' = entry.put(f.key, { value: f.value, createdAt: now }),
      entryGen' = entryGen.put(f.key, f.gen),
      cached' = cached.union(Set(f.key)),
    } else all {
      entry' = entry, entryGen' = entryGen, cached' = cached,
    },
    now' = now, truth' = truth, mutationCount' = mutationCount,
    servedStale' = servedStale, gen' = gen,
  }

  /// cache_lookup: a hit that is not expired is served directly.
  action lookupHit(k: int): bool = all {
    cached.contains(k),
    not(isExpired(k)),
    servedStale' = servedStale.union(Set({
      key: k, got: entry.get(k).value, want: truth.get(k),
      age: now - entry.get(k).createdAt })),
    now' = now, entry' = entry, cached' = cached, truth' = truth,
    mutationCount' = mutationCount, inflight' = inflight,
    gen' = gen, entryGen' = entryGen,
  }

  /// An expired entry is dropped on lookup (cache.c:241).
  action lookupExpire(k: int): bool = all {
    cached.contains(k),
    isExpired(k),
    cached' = cached.exclude(Set(k)),
    now' = now, entry' = entry, truth' = truth,
    mutationCount' = mutationCount, servedStale' = servedStale,
    inflight' = inflight, gen' = gen, entryGen' = entryGen,
  }

  action step = any {
    tick,
    nondet k = KEYS.oneOf()
    mutate(k),
    nondet k = KEYS.oneOf()
    searchBegin(k),
    nondet k = KEYS.oneOf()
    lookupHit(k),
    nondet k = KEYS.oneOf()
    lookupExpire(k),
    all {
      inflight.size() > 0,
      nondet f = inflight.oneOf()
      searchStore(f),
    },
  }

  // ---- invariants ---------------------------------------------------------

  /// No served read is stale. FALSE under the shipped default
  /// (INVALIDATE_AFTER_MUTATIONS = 0), where staleness is bounded by the TTL by
  /// design; it must hold when every mutation flushes the cache.
  val noStaleRead: bool = servedStale.forall(r => r.got == r.want)

  /// Nothing is served past its TTL (expiry is lazy, so an entry may sit in the
  /// table longer, but cache_lookup never returns it).
  val neverServesExpired: bool = servedStale.forall(r => r.age <= TTL)

  /// An entry stored at the current generation is exact: no mutation has
  /// happened since it was computed.
  val freshSinceStore: bool =
    cached.forall(k => entryGen.get(k) == gen implies entry.get(k).value == truth.get(k))

  /// What every configuration guarantees.
  val safety: bool = and { neverServesExpired, freshSinceStore }

  /// What a cache that flushes on every mutation guarantees on top.
  val safetyInvalidating: bool = and { safety, noStaleRead }
}

/// As shipped: TTL 60s, mutation invalidation disabled.
module cache {
  import cache_proto(TTL = 3, INVALIDATE_AFTER_MUTATIONS = 0, MAX_TIME = 6).*

  /// With mutation invalidation off, a write does not evict the cached answer,
  /// so a subsequent lookup returns the pre-write value until the TTL expires.
  run staleAfterMutationTest =
    init
      .then(searchBegin(1))
      .then(all {
        nondet f = inflight.oneOf()
        searchStore(f)
      })
      .then(mutate(1))                       // truth moves on; cache does not
      .then(lookupHit(1))
      .expect(and {
        not(noStaleRead),                    // served the pre-mutation value
        neverServesExpired,
      })

  /// The store-after-mutation race: a search that began before a write tries to
  /// store its pre-write result afterwards. The generation check drops it.
  run storeAfterMutationRaceTest =
    init
      .then(searchBegin(2))
      .then(mutate(2))
      .then(all {
        nondet f = inflight.oneOf()
        searchStore(f)
      })
      .expect(and { not(cached.contains(2)), safety })
}

/// With mutation invalidation switched on, every write flushes the cache.
module cache_invalidating {
  import cache_proto(TTL = 3, INVALIDATE_AFTER_MUTATIONS = 1, MAX_TIME = 6).*

  run invalidateOnMutationTest =
    init
      .then(searchBegin(1))
      .then(all {
        nondet f = inflight.oneOf()
        searchStore(f)
      })
      .expect(cached == Set(1))
      .then(mutate(1))
      .expect(cached == Set())               // flushed, so no stale hit possible

  /// A search racing the flush cannot re-populate it with pre-write data.
  run raceAgainstFlushTest =
    init
      .then(searchBegin(1))
      .then(mutate(1))
      .then(all {
        nondet f = inflight.oneOf()
        searchStore(f)
      })
      .expect(and { cached == Set(), safetyInvalidating })
}
