/**
 * JavaScript/TypeScript client for the GigaVector HTTP (REST) API.
 * Uses the global `fetch` (Node >= 18, browsers, Deno, Bun).
 */

export const Distance = Object.freeze({
  Euclidean: "euclidean",
  Cosine: "cosine",
  DotProduct: "dot_product",
  Manhattan: "manhattan",
  Hamming: "hamming",
  Jaccard: "jaccard",
});

/** Error thrown for non-2xx responses. */
export class GigaVectorError extends Error {
  constructor(status, code, message) {
    super(`gigavector: ${status} ${code ?? ""}: ${message ?? ""}`.trim());
    this.name = "GigaVectorError";
    this.status = status;
    this.code = code;
  }
}

const quote = encodeURIComponent;
const collectionPath = (name) => `/collections/${quote(name)}`;

/** A server's main database, or one collection of it: see `collection()`. */
export class GigaVector {
  /**
   * @param {string} baseURL e.g. "http://localhost:8080"
   * @param {{apiKey?: string, fetch?: typeof fetch, collection?: string}} [opts]
   */
  constructor(baseURL, opts = {}) {
    this.baseURL = baseURL.replace(/\/$/, "");
    this._scope = opts.collection === undefined ? "" : collectionPath(opts.collection);
    this.apiKey = opts.apiKey;
    this._fetch = opts.fetch ?? globalThis.fetch;
  }

  async _request(method, path, body) {
    const headers = {};
    let payload;
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
      payload = JSON.stringify(body);
    }
    if (this.apiKey) headers["X-API-Key"] = this.apiKey;

    const resp = await this._fetch(this.baseURL + path, { method, headers, body: payload });
    const text = await resp.text();
    const data = text ? JSON.parse(text) : null;
    if (!resp.ok) {
      throw new GigaVectorError(resp.status, data?.error, data?.message);
    }
    return data;
  }

  /** @returns {Promise<{status: string, vector_count: number}>} */
  health() {
    return this._request("GET", "/health");
  }

  /** The same client working inside collection `name`. */
  collection(name) {
    return new GigaVector(this.baseURL, { apiKey: this.apiKey, fetch: this._fetch, collection: name });
  }

  /** @param {object} spec {dimension, index?, text_field?, max_vectors?, max_memory_bytes?} */
  createCollection(name, spec) {
    return this._request("PUT", collectionPath(name), spec);
  }

  async listCollections() {
    return (await this._request("GET", "/collections")).collections;
  }

  describeCollection(name) {
    return this._request("GET", collectionPath(name));
  }

  dropCollection(name) {
    return this._request("DELETE", collectionPath(name));
  }

  _data(method, path, body) {
    return this._request(method, this._scope + path, body);
  }

  /** Insert a single vector with optional metadata and string id. */
  addVector(data, metadata, id) {
    const body = { data, id };
    if (metadata && Object.keys(metadata).length) body.metadata = metadata;
    return this._data("POST", "/vectors", body);
  }

  /** Insert many items `{id?, data, metadata?}`; an id that exists fails that item. */
  add(items) {
    return this._data("POST", "/vectors", { vectors: items });
  }

  /** Insert items, replacing the rows that already have their ids. */
  upsert(items) {
    return this._data("POST", "/vectors/upsert", { vectors: items });
  }

  get(id) {
    return this._data("GET", `/vectors/id/${quote(id)}`);
  }

  /** Read many ids at once: `{vectors, missing}`. */
  fetchVectors(ids, options = {}) {
    return this._data("POST", "/vectors/get", { ids, ...options });
  }

  /** @param {{data?: number[], metadata?: object}} change */
  update(id, change) {
    return this._data("PUT", `/vectors/id/${quote(id)}`, change);
  }

  /** Delete by ids or by filter: `delete({ids})` or `delete({filter})`. */
  delete({ ids, filter }) {
    return this._data("POST", "/vectors/delete", { ids, filter });
  }

  /** One page of rows; pass its `next_cursor` as `cursor` to get the next one. */
  list(options = {}) {
    return this._data("POST", "/vectors/list", options);
  }

  /** Every row, page by page. */
  async *scroll(options = {}) {
    let cursor;
    do {
      const page = await this.list({ ...options, cursor });
      yield* page.vectors;
      cursor = page.next_cursor;
    } while (cursor);
  }

  /** k-NN search by `distance`, or the metric of the collection when left out; `options` holds filter, ef_search, nprobe, include_vectors, include_metadata, autocut. */
  async search(query, k, distance = undefined, options = {}) {
    const res = await this._data("POST", "/search", { ...options, query, k, distance });
    return res.results ?? [];
  }

  /** One list of hits per query. */
  async searchBatch(queries, k, distance = undefined, options = {}) {
    return (await this._data("POST", "/search/batch", { ...options, queries, k, distance })).results;
  }

  /** BM25 search over the text field of the database; `options`: filter, prefix, fuzzy, phrase, highlight. */
  async searchText(query, k = 10, options = {}) {
    return (await this._data("POST", "/search/text", { ...options, query, k })).results;
  }

  /** Vector and text search fused; `options` also takes the ones of searchText but phrase, and fusion, *_weight, rrf_k, candidates. */
  async searchHybrid(query, text, k = 10, options = {}) {
    return (await this._data("POST", "/search/hybrid", { ...options, query, text, k })).results;
  }

  sql(query) {
    return this._data("POST", "/sql", { query });
  }

  stats() {
    return this._data("GET", "/stats");
  }
}

export default GigaVector;
