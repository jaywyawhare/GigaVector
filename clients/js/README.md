# GigaVector JavaScript/TypeScript client

Zero-dependency client for the GigaVector HTTP API (uses global `fetch`; Node ≥ 18, browsers, Deno, Bun). TypeScript types included (`index.d.ts`).

```js
import { GigaVector, Distance } from "gigavector";

const c = new GigaVector("http://localhost:6969", { apiKey: "secret" });
await c.addVector([1, 0, 0, 0], { tag: "a" });
const hits = await c.search([1, 0, 0, 0], 5, Distance.Cosine);
// hits: [{ index, distance, metadata }]
```

Auth is sent as the `X-API-Key` header. Run tests with `npm test` (`node --test`, mock server, no C server needed). Set `GV_URL` (and `GV_API_KEY`) to also run `live.test.js` against a real server; `make clients-test` at the repository root does that for you.
