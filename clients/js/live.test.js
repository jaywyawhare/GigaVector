import { test } from "node:test";
import assert from "node:assert/strict";
import { GigaVector, GigaVectorError } from "./index.js";

const url = process.env.GV_URL;
const opts = { skip: url ? false : "GV_URL not set" };
const client = () => new GigaVector(url, { apiKey: process.env.GV_API_KEY });

test("live: health", opts, async () => {
  const h = await client().health();
  assert.equal(h.status, "healthy");
});

test("live: add, search, stats", opts, async () => {
  const c = client();
  const before = (await c.stats()).total_vectors ?? 0;
  const ids = [];
  for (const v of [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]) {
    const r = await c.addVector(v, { tag: "live" });
    assert.equal(r.success, true);
    ids.push(r.indices[0]);
  }
  const hits = await c.search([0.9, 0.1, 0, 0], 2);
  assert.equal(hits.length, 2);
  assert.equal(hits[0].index, ids[0]);
  assert.equal(hits[0].metadata.tag, "live");
  assert.ok(hits[0].distance <= hits[1].distance);
  const after = await c.stats();
  assert.equal(after.total_vectors, before + 3);
});

test("live: bad request surfaces as GigaVectorError", opts, async () => {
  await assert.rejects(client().search([1, 2], 1), GigaVectorError);
});
