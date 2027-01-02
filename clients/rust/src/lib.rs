//! Official Rust client for the [GigaVector](https://github.com/jaywyawhare/GigaVector)
//! REST API.
//!
//! The client is dependency-free (standard library only) and maintains a
//! bounded pool of keep-alive TCP connections, so repeated requests reuse
//! sockets instead of reconnecting on every call - connection pooling at the
//! protocol level.
//!
//! ```no_run
//! use gigavector::{Client, Distance, Item};
//!
//! let client = Client::new("http://localhost:8080").unwrap();
//! client.upsert(&[Item::new("doc-1", &[0.1, 0.2, 0.3, 0.4]).metadata("tag", "red")]).unwrap();
//! let hits = client.search(&[0.1, 0.2, 0.3, 0.4], 5, Distance::Euclidean).unwrap();
//! for h in hits {
//!     println!("id={:?} distance={} metadata={:?}", h.id, h.distance, h.metadata);
//! }
//!
//! client.create_collection("docs", 4, &[]).unwrap();
//! let docs = client.collection("docs"); // the same methods, inside one collection
//! docs.delete(&["doc-1"]).unwrap();
//! ```

mod http;
mod json;

pub use json::Json;

use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use http::ConnectionPool;

/// Errors returned by the client.
#[derive(Debug)]
pub enum Error {
    /// Malformed base URL.
    BadUrl(String),
    /// Network/IO failure.
    Io(String),
    /// Response could not be parsed as the expected shape.
    Parse(String),
    /// HTTP-level protocol violation.
    Protocol(String),
    /// Non-2xx HTTP status; carries the status code and server message.
    Http(u16, String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadUrl(s) => write!(f, "bad url: {}", s),
            Error::Io(s) => write!(f, "io error: {}", s),
            Error::Parse(s) => write!(f, "parse error: {}", s),
            Error::Protocol(s) => write!(f, "protocol error: {}", s),
            Error::Http(code, msg) => write!(f, "http {}: {}", code, msg),
        }
    }
}

impl std::error::Error for Error {}

/// Distance metric for searches and collections. Serialized to the wire string the server expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Distance {
    Euclidean,
    Cosine,
    DotProduct,
    Manhattan,
}

impl Distance {
    pub fn as_str(self) -> &'static str {
        match self {
            Distance::Euclidean => "euclidean",
            Distance::Cosine => "cosine",
            Distance::DotProduct => "dot_product",
            Distance::Manhattan => "manhattan",
        }
    }
}

/// One search hit.
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// Row number; the server changes it when it reclaims deleted rows, so keep `id`.
    pub index: u64,
    pub id: Option<String>,
    pub distance: f32,
    /// Fused or BM25 score of a text or hybrid hit.
    pub score: Option<f32>,
    /// Matching part of the text, when the search asked for `highlight`.
    pub highlight: Option<String>,
    pub data: Option<Vec<f32>>,
    pub metadata: BTreeMap<String, String>,
}

/// Database statistics (`GET /stats`).
#[derive(Debug, Clone)]
pub struct Stats {
    pub vector_count: u64,
    pub dimension: u64,
}

/// A row to write under a string id.
#[derive(Debug, Clone)]
pub struct Item {
    pub id: String,
    pub data: Vec<f32>,
    pub metadata: BTreeMap<String, String>,
}

impl Item {
    pub fn new(id: &str, data: &[f32]) -> Item {
        Item { id: id.to_string(), data: data.to_vec(), metadata: BTreeMap::new() }
    }
    pub fn metadata(mut self, key: &str, value: &str) -> Item {
        self.metadata.insert(key.to_string(), value.to_string());
        self
    }
}

/// A row read by id or from a listing.
#[derive(Debug, Clone)]
pub struct Row {
    pub index: u64,
    pub id: Option<String>,
    pub data: Option<Vec<f32>>,
    pub metadata: BTreeMap<String, String>,
}

/// One page of a listing; `next` continues it and is `None` after the last row.
#[derive(Debug, Clone)]
pub struct Page {
    pub rows: Vec<Row>,
    pub next: Option<String>,
}

/// A pooled GigaVector REST client for a server's main database, or for one
/// collection of it (see [`Client::collection`]).
#[derive(Clone)]
pub struct Client {
    scope: String,
    host: String,
    port: u16,
    api_key: Option<String>,
    pool: Arc<ConnectionPool>,
}

impl Client {
    /// Create a client for `base_url` (e.g. `"http://localhost:8080"`), with a
    /// default idle-connection cap of 8 and no socket timeout.
    pub fn new(base_url: &str) -> Result<Client, Error> {
        Client::builder(base_url).build()
    }

    /// Start configuring a client.
    pub fn builder(base_url: &str) -> ClientBuilder {
        ClientBuilder {
            base_url: base_url.to_string(),
            api_key: None,
            max_idle: 8,
            timeout: None,
        }
    }

    /// Number of currently pooled idle connections.
    pub fn pooled_connections(&self) -> usize {
        self.pool.idle_count()
    }

    fn request(&self, method: &str, path: &str, body: Option<Json>) -> Result<Json, Error> {
        let payload = body.map(|b| b.to_string()).unwrap_or_default();
        let bytes = payload.into_bytes();

        let idempotent = method == "GET" || method == "HEAD";
        let req =
            http::build_request(method, &self.host, self.port, path, self.api_key.as_deref(), &bytes);
        let (mut stream, mut reused) = self.pool.checkout_reused()?;
        loop {
            if let Err(e) = stream.write_all(&req).and_then(|_| stream.flush()) {
                if reused {
                    stream = self.pool.connect()?;
                    reused = false;
                    continue;
                }
                return Err(Error::Io(e.to_string()));
            }

            let resp = match http::read_response(&mut stream) {
                Ok(r) => r,
                Err(e) => {
                    if reused && idempotent {
                        stream = self.pool.connect()?;
                        reused = false;
                        continue;
                    }
                    return Err(e);
                }
            };

            if resp.keep_alive {
                self.pool.checkin(stream);
            }

            let parsed = if resp.body.trim().is_empty() {
                Json::Null
            } else {
                Json::parse(&resp.body).map_err(Error::Parse)?
            };

            if !(200..300).contains(&resp.status) {
                let msg = parsed
                    .get("message")
                    .and_then(|m| m.as_str())
                    .or_else(|| parsed.get("error").and_then(|m| m.as_str()))
                    .unwrap_or("request failed")
                    .to_string();
                return Err(Error::Http(resp.status, msg));
            }
            return Ok(parsed);
        }
    }

    /// `GET /health` - returns the raw JSON (status + vector_count).
    pub fn health(&self) -> Result<Json, Error> {
        self.request("GET", "/health", None)
    }

    /// The same client working inside collection `name`; it shares the connection pool.
    pub fn collection(&self, name: &str) -> Client {
        Client { scope: collection_path(name), ..self.clone() }
    }

    /// `PUT /collections/{name}`; `options` such as `("text_field", Json::Str("body".into()))` or
    /// `("metric", Json::Str("cosine".into()))`, the distance the index is built for.
    pub fn create_collection(&self, name: &str, dimension: usize, options: &[(&str, Json)]) -> Result<Json, Error> {
        let body = object(&[("dimension", Json::Num(dimension as f64))], options);
        self.request("PUT", &collection_path(name), Some(body))
    }

    /// `GET /collections` - the names of the collections this key may read.
    pub fn list_collections(&self) -> Result<Vec<String>, Error> {
        let v = self.request("GET", "/collections", None)?;
        let all = v.get("collections").and_then(|a| a.as_array()).unwrap_or(&[]);
        Ok(all.iter().filter_map(|c| text_of(c, "name")).collect())
    }

    /// `DELETE /collections/{name}`.
    pub fn drop_collection(&self, name: &str) -> Result<(), Error> {
        self.request("DELETE", &collection_path(name), None).map(|_| ())
    }

    fn data(&self, method: &str, path: &str, body: Option<Json>) -> Result<Json, Error> {
        self.request(method, &format!("{}{}", self.scope, path), body)
    }

    /// `POST /vectors/upsert` - insert items, replacing the rows that already have their ids.
    /// Returns how many rows were new; an item the server refuses is an error.
    pub fn upsert(&self, items: &[Item]) -> Result<u64, Error> {
        let rows = items
            .iter()
            .map(|it| {
                let md = it.metadata.iter().map(|(k, v)| (k.clone(), Json::Str(v.clone()))).collect();
                object(
                    &[("id", Json::Str(it.id.clone())), ("data", floats_to_json(&it.data)), ("metadata", Json::Obj(md))],
                    &[],
                )
            })
            .collect();
        let v = self.data("POST", "/vectors/upsert", Some(object(&[("vectors", Json::Arr(rows))], &[])))?;
        if let Some(e) = v.get("errors").and_then(|a| a.as_array()).and_then(|a| a.first()) {
            return Err(Error::Protocol(text_of(e, "error").unwrap_or_default()));
        }
        Ok(number_of(&v, "created"))
    }

    /// `GET /vectors/id/{id}`; `None` when no row has the id.
    pub fn get(&self, id: &str) -> Result<Option<Row>, Error> {
        match self.data("GET", &format!("/vectors/id/{}", quote(id)), None) {
            Ok(v) => Ok(Some(parse_row(&v))),
            Err(Error::Http(404, msg)) if msg == "Vector not found" => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// `POST /vectors/delete` by id; returns how many rows were deleted.
    pub fn delete(&self, ids: &[&str]) -> Result<u64, Error> {
        let ids = ids.iter().map(|s| Json::Str(s.to_string())).collect();
        self.data("POST", "/vectors/delete", Some(object(&[("ids", Json::Arr(ids))], &[])))
            .map(|v| number_of(&v, "deleted"))
    }

    /// `POST /vectors/delete` by filter expression; returns how many rows were deleted.
    pub fn delete_where(&self, filter: &str) -> Result<u64, Error> {
        self.data("POST", "/vectors/delete", Some(object(&[("filter", Json::Str(filter.into()))], &[])))
            .map(|v| number_of(&v, "deleted"))
    }

    /// `POST /vectors/list` - one page of rows; pass the last page's `next` as `cursor`.
    pub fn list(&self, limit: usize, cursor: Option<&str>) -> Result<Page, Error> {
        let mut body = vec![("limit", Json::Num(limit as f64))];
        if let Some(c) = cursor {
            body.push(("cursor", Json::Str(c.to_string())));
        }
        let v = self.data("POST", "/vectors/list", Some(object(&body, &[])))?;
        let rows = v.get("vectors").and_then(|a| a.as_array()).unwrap_or(&[]).iter().map(parse_row).collect();
        Ok(Page { rows, next: text_of(&v, "next_cursor") })
    }

    /// `POST /search` with more fields, such as `("filter", Json::Str(..))` or `("ef_search", Json::Num(..))`.
    pub fn search_with(
        &self,
        query: &[f32],
        k: usize,
        distance: Distance,
        options: &[(&str, Json)],
    ) -> Result<Vec<SearchResult>, Error> {
        let fixed = [
            ("query", floats_to_json(query)),
            ("k", Json::Num(k as f64)),
            ("distance", Json::Str(distance.as_str().to_string())),
        ];
        parse_results(&self.data("POST", "/search", Some(object(&fixed, options)))?)
    }

    /// `POST /search/text` - BM25 search over the configured text field.
    pub fn search_text(&self, query: &str, k: usize, options: &[(&str, Json)]) -> Result<Vec<SearchResult>, Error> {
        let fixed = [("query", Json::Str(query.to_string())), ("k", Json::Num(k as f64))];
        parse_results(&self.data("POST", "/search/text", Some(object(&fixed, options)))?)
    }

    /// `POST /search/hybrid` - vector and text search fused.
    pub fn search_hybrid(
        &self,
        query: &[f32],
        text: &str,
        k: usize,
        options: &[(&str, Json)],
    ) -> Result<Vec<SearchResult>, Error> {
        let fixed = [
            ("query", floats_to_json(query)),
            ("text", Json::Str(text.to_string())),
            ("k", Json::Num(k as f64)),
        ];
        parse_results(&self.data("POST", "/search/hybrid", Some(object(&fixed, options)))?)
    }

    /// `GET /stats`.
    pub fn stats(&self) -> Result<Stats, Error> {
        let v = self.data("GET", "/stats", None)?;
        Ok(Stats {
            vector_count: number_of(&v, "total_vectors"),
            dimension: number_of(&v, "dimension"),
        })
    }

    /// `POST /vectors` - insert a single vector with optional metadata.
    /// Returns the assigned vector index.
    pub fn add_vector(&self, data: &[f32], metadata: &[(&str, &str)]) -> Result<u64, Error> {
        let mut obj = BTreeMap::new();
        obj.insert("data".to_string(), floats_to_json(data));
        if !metadata.is_empty() {
            let mut m = BTreeMap::new();
            for (k, val) in metadata {
                m.insert(k.to_string(), Json::Str(val.to_string()));
            }
            obj.insert("metadata".to_string(), Json::Obj(m));
        }
        let resp = self.data("POST", "/vectors", Some(Json::Obj(obj)))?;
        resp.get("indices")
            .and_then(|a| a.as_array())
            .and_then(|a| a.first())
            .and_then(|n| n.as_f64())
            .map(|n| n as u64)
            .ok_or_else(|| Error::Protocol("insert response has no index".into()))
    }

    /// `POST /search` - k-NN search.
    pub fn search(&self, query: &[f32], k: usize, distance: Distance) -> Result<Vec<SearchResult>, Error> {
        self.search_with(query, k, distance, &[])
    }

    /// `POST /search/range` - all vectors within `radius`.
    pub fn range_search(
        &self,
        query: &[f32],
        radius: f32,
        max_results: usize,
        distance: Distance,
    ) -> Result<Vec<SearchResult>, Error> {
        let fixed = [
            ("query", floats_to_json(query)),
            ("radius", Json::Num(radius as f64)),
            ("max_results", Json::Num(max_results as f64)),
            ("distance", Json::Str(distance.as_str().to_string())),
        ];
        parse_results(&self.data("POST", "/search/range", Some(object(&fixed, &[])))?)
    }

    /// `POST /save` - queue a snapshot to `path` below the server's data directory.
    pub fn save(&self, path: &str) -> Result<(), Error> {
        self.request("POST", "/save", Some(object(&[("filepath", Json::Str(path.to_string()))], &[]))).map(|_| ())
    }
}

/// Builder for [`Client`].
pub struct ClientBuilder {
    base_url: String,
    api_key: Option<String>,
    max_idle: usize,
    timeout: Option<Duration>,
}

impl ClientBuilder {
    /// Send `X-API-Key` on every request.
    pub fn api_key(mut self, key: &str) -> Self {
        self.api_key = Some(key.to_string());
        self
    }
    /// Maximum idle connections kept in the pool (default 8).
    pub fn max_idle_connections(mut self, n: usize) -> Self {
        self.max_idle = n;
        self
    }
    /// Per-socket read/write timeout.
    pub fn timeout(mut self, d: Duration) -> Self {
        self.timeout = Some(d);
        self
    }

    pub fn build(self) -> Result<Client, Error> {
        let (host, port) = parse_base_url(&self.base_url)?;
        Ok(Client {
            scope: String::new(),
            pool: Arc::new(ConnectionPool::new(host.clone(), port, self.max_idle, self.timeout)),
            host,
            port,
            api_key: self.api_key,
        })
    }
}

fn floats_to_json(data: &[f32]) -> Json {
    Json::Arr(data.iter().map(|&x| Json::Num(x as f64)).collect())
}

fn parse_results(resp: &Json) -> Result<Vec<SearchResult>, Error> {
    let arr = match resp.get("results").and_then(|r| r.as_array()) {
        Some(a) => a,
        None => return Ok(Vec::new()),
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Row { index, id, data, metadata } = parse_row(item);
        let score = item.get("score").and_then(|d| d.as_f64()).map(|d| d as f32);
        let distance = item.get("distance").and_then(|d| d.as_f64()).unwrap_or(0.0) as f32;
        out.push(SearchResult { index, id, distance, score, highlight: text_of(item, "highlight"), data, metadata });
    }
    Ok(out)
}

fn parse_row(item: &Json) -> Row {
    let data = item
        .get("data")
        .and_then(|d| d.as_array())
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<f32>>());
    let mut metadata = BTreeMap::new();
    if let Some(Json::Obj(m)) = item.get("metadata") {
        for (k, v) in m {
            if let Some(s) = v.as_str() {
                metadata.insert(k.clone(), s.to_string());
            }
        }
    }
    Row { index: number_of(item, "index"), id: text_of(item, "id"), data, metadata }
}

fn text_of(v: &Json, key: &str) -> Option<String> {
    v.get(key).and_then(|s| s.as_str()).map(str::to_string)
}

fn number_of(v: &Json, key: &str) -> u64 {
    v.get(key).and_then(|n| n.as_f64()).unwrap_or(0.0) as u64
}

/// An object of `options` and `fixed` fields; `fixed` wins.
fn object(fixed: &[(&str, Json)], options: &[(&str, Json)]) -> Json {
    Json::Obj(options.iter().chain(fixed).map(|(k, v)| (k.to_string(), v.clone())).collect())
}

fn collection_path(name: &str) -> String {
    format!("/collections/{}", quote(name))
}

/// Percent-encode one path segment.
fn quote(part: &str) -> String {
    let mut out = String::with_capacity(part.len());
    for b in part.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// Parse `http://host:port` (or `host:port`, `host`) into (host, port).
fn parse_base_url(url: &str) -> Result<(String, u16), Error> {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let authority = rest.split('/').next().unwrap_or(rest);
    if authority.is_empty() {
        return Err(Error::BadUrl(url.to_string()));
    }
    if let Some((host, port)) = authority.rsplit_once(':') {
        let port: u16 = port
            .parse()
            .map_err(|_| Error::BadUrl(format!("invalid port in {}", url)))?;
        Ok((host.to_string(), port))
    } else {
        Ok((authority.to_string(), 8080))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_url_parsing() {
        assert_eq!(parse_base_url("http://localhost:8080").unwrap(), ("localhost".into(), 8080));
        assert_eq!(parse_base_url("https://db.example.com:443/x").unwrap(), ("db.example.com".into(), 443));
        assert_eq!(parse_base_url("127.0.0.1:9000").unwrap(), ("127.0.0.1".into(), 9000));
        assert_eq!(parse_base_url("myhost").unwrap(), ("myhost".into(), 8080));
        assert!(parse_base_url("http://host:notaport").is_err());
    }

    #[test]
    fn distance_strings() {
        assert_eq!(Distance::Euclidean.as_str(), "euclidean");
        assert_eq!(Distance::DotProduct.as_str(), "dot_product");
    }

    #[test]
    fn builds_add_vector_payload() {
        let mut obj = BTreeMap::new();
        obj.insert("data".to_string(), floats_to_json(&[1.0, 2.5]));
        let mut m = BTreeMap::new();
        m.insert("tag".to_string(), Json::Str("red".to_string()));
        obj.insert("metadata".to_string(), Json::Obj(m));
        assert_eq!(Json::Obj(obj).to_string(), r#"{"data":[1,2.5],"metadata":{"tag":"red"}}"#);
    }

    #[test]
    fn parses_search_results() {
        let resp = Json::parse(
            r#"{"results":[{"distance":0.25,"data":[1,0],"metadata":{"tag":"red"}},
                          {"distance":1.5,"data":[0,1],"metadata":{}}],"count":2}"#,
        )
        .unwrap();
        let hits = parse_results(&resp).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].distance, 0.25);
        assert_eq!(hits[0].data.as_ref().unwrap(), &vec![1.0, 0.0]);
        assert_eq!(hits[0].metadata.get("tag").unwrap(), "red");
        assert!(hits[1].metadata.is_empty());
    }

    #[test]
    fn path_segments_are_encoded() {
        assert_eq!(quote("a/b c?\u{e9}"), "a%2Fb%20c%3F%C3%A9");
        let c = Client::new("http://localhost:1").unwrap().collection("../x");
        assert_eq!(c.scope, "/collections/..%2Fx");
    }

    #[test]
    fn empty_results_ok() {
        let resp = Json::parse(r#"{"count":0}"#).unwrap();
        assert!(parse_results(&resp).unwrap().is_empty());
    }
}
