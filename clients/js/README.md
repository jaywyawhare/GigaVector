# GigaVector JavaScript/TypeScript client

Zero-dependency client for the GigaVector HTTP API (uses global `fetch`; Node ≥ 18, browsers, Deno, Bun). TypeScript types included (`index.d.ts`).

```js
import { GigaVector, Distance } from "gigavector";

const c = new GigaVector("http://localhost:6969", { apiKey: "secret" });
await c.upsert([{ id: "doc-1", data: [1, 0, 0, 0], metadata: { tag: "a" } }]);
const hits = await c.search([1, 0, 0, 0], 5, Distance.Cosine, { filter: 'tag == "a"' });
// hits: [{ index, id, distance, metadata }]

await c.createCollection("docs", { dimension: 4, text_field: "body" });
const docs = c.collection("docs"); // the same methods, inside one collection
await docs.searchHybrid([1, 0, 0, 0], "red fox", 5);
for await (const row of docs.scroll()) console.log(row.id);
```

Keep `id`, not `index`: the server renumbers rows when it reclaims deleted ones. [`clients/openapi.json`](../openapi.json) describes every route.

Auth is sent as the `X-API-Key` header. Run tests with `npm test` (`node --test`, mock server, no C server needed). Set `GV_URL` (and `GV_API_KEY`) to also run `live.test.js` against a real server; `make clients-test` at the repository root does that for you.
