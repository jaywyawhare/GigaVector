# CBMC harnesses

Bounded model checking of the C itself -- Tier 2 of `docs/formal_verification_plan.md`.

These target pure, bounded, adversarially-fed code: bitmap algebra and byte
parsers. They upgrade "no crash on the corpus we tried" (libFuzzer) to "no
undefined behaviour for any input up to bound N".

## Running

CBMC is not required to build the tree. Every `cbmc` target skips cleanly when
it is absent, and `make cbmc-smoke` compiles every harness with the host
compiler and runs it concretely -- a cheap check that keeps the harnesses from
bit-rotting.

```sh
# record: run every harness, write outcomes + CBMC version to results.json
# (install the pinned CBMC 6.11.0 and z3 5.1.0 first, as CI does)
make cbmc                 # CBMC_JOBS=4 runs harnesses in parallel
make cbmc CBMC_ONLY=crypto   # re-record just the matching harnesses

# gate: re-check only the harnesses results.json records as PROVED (~5 min;
# also the manual "Formal (deep)" workflow)
make cbmc-gate

# compile + concrete run, no cbmc needed
make cbmc-smoke
```

Each harness runs under a time bound (`CBMC_TIMEOUT`, default 300 s) and an
address-space bound (`CBMC_MEMORY_MB`, default 4096); hitting either records it
as INTRACTABLE instead of taking the whole run down.

The gate fails when a recorded proof no longer holds, when a harness has no
recorded outcome, or when `results.json` was recorded with a different CBMC
than the one running. After changing a harness, the code it covers, or the
pinned CBMC, rerun `make cbmc` and commit `results.json`.

List `specs/cbmc/cbmc_alloc_stub.c` in `CBMC-SOURCES`, never
`src/core/memory.c`: the real allocator dispatches into `gv_tcalloc`, which
CBMC either cannot see (unconstrained pointers) or has to model in full.

## Harnesses

| File | Target | Property |
|---|---|---|
| `harness_id_bitmap.c` | `src/core/id_bitmap.c` | AND/OR commutativity and definition, add/remove/contains agreement across container promotion, clone fidelity, serialize->deserialize identity |
| `harness_wal_record.c` | `wal_apply_record_buffer` | memory safety for an arbitrary byte string (same entry point as `tests/fuzz/fuzz_wal_apply.c`) |

Each harness compiles in two modes. Under `__CPROVER` it uses `nondet_*` inputs
and `__CPROVER_assume` bounds; otherwise it falls back to concrete values so it
still builds and runs as an ordinary test.
