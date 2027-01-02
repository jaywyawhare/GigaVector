import { test } from "node:test";
import assert from "node:assert/strict";
import { Distance, GigaVector, GigaVectorError } from "./index.js";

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

test("live: a collection searches by its metric", opts, async () => {
  const c = client();
  const made = await c.createCollection("jsm", { dimension: 4, metric: Distance.Cosine });
  try {
    assert.equal(made.metric, Distance.Cosine);
    const docs = c.collection("jsm");
    await docs.addVector([9, 9, 0, 0]);
    await docs.addVector([1, 0, 0, 0]);
    assert.ok((await docs.search([1, 1, 0, 0], 1))[0].distance < 1e-5);
  } finally {
    await c.dropCollection("jsm");
  }
});

test("live: ids, collections, filters, text and listing", opts, async () => {
  const c = client();
  await c.createCollection("js", { dimension: 4, index: "flat", text_field: "body" });
  const docs = c.collection("js");
  try {
    const odd = "a/b?c d#%e";
    const wrote = await docs.upsert([
      { id: odd, data: [1, 0, 0, 0], metadata: { body: "red fox", n: 1 } },
      { id: "b", data: [0, 1, 0, 0], metadata: { body: "blue whale", n: 2 } },
      { id: "c", data: [0, 0, 1, 0], metadata: { body: "red whale", n: 3 } },
    ]);
    assert.equal(wrote.created, 3);
    assert.equal((await docs.get(odd)).id, odd);
    await assert.rejects(c.get(odd), (e) => e.status === 404);
    await docs.update(odd, { metadata: { n: 9 } });
    assert.equal((await docs.search([1, 0, 0, 0], 1))[0].metadata.n, "9");
    const filtered = await docs.search([1, 0, 0, 0], 3, Distance.Euclidean, { filter: { n: "2" } });
    assert.deepEqual(filtered.map((h) => h.id), ["b"]);
    assert.equal((await docs.searchBatch([[1, 0, 0, 0], [0, 1, 0, 0]], 1))[1][0].id, "b");
    assert.equal((await docs.searchText("whale")).length, 2);
    assert.match((await docs.searchText("wha", 1, { prefix: "last", highlight: true }))[0].highlight, /<em>whale<\/em>/);
    assert.equal((await docs.searchHybrid([0, 0, 1, 0], "whale", 1))[0].id, "c");
    const seen = [];
    for await (const row of docs.scroll({ limit: 2 })) seen.push(row.id);
    assert.deepEqual(seen.sort(), [odd, "b", "c"].sort());
    assert.deepEqual(await docs.delete({ ids: ["b", "zz"] }), { deleted: 1, missing: ["zz"] });
    assert.equal((await docs.delete({ filter: 'body == "red whale"' })).deleted, 1);
    assert.equal((await docs.fetchVectors([odd, "c"])).missing[0], "c");
    assert.equal((await docs.sql("SELECT * FROM t WHERE n = 9")).row_count, 1);
    assert.equal((await c.describeCollection("js")).vector_count, 1);
  } finally {
    await c.dropCollection("js");
  }
  assert.ok(!(await c.listCollections()).some((x) => x.name === "js"));
});
