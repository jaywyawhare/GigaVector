# GigaVector Rust client (REST)

An idiomatic, **dependency-free** Rust client for the GigaVector REST API. It
speaks HTTP/1.1 and JSON using only the standard library, and keeps a bounded
pool of **keep-alive TCP connections** so repeated calls reuse sockets instead
of reconnecting - connection pooling at the protocol level.

## Requirements

- Rust 1.70+ (stable). No third-party crates.
- A running GigaVector REST server (see the project server docs).

## Usage

```rust
use gigavector::{Client, Distance};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Default pool: up to 8 idle keep-alive connections.
    let client = Client::new("http://localhost:6969")?;

    let id = client.add_vector(&[0.1, 0.2, 0.3, 0.4], &[("tag", "red")])?;
    println!("inserted at index {id}");

    let hits = client.search(&[0.1, 0.2, 0.3, 0.4], 5, Distance::Euclidean)?;
    for h in hits {
        println!("index={} distance={} metadata={:?}", h.index, h.distance, h.metadata);
    }

    let stats = client.stats()?;
    println!("{} vectors, dim {}", stats.vector_count, stats.dimension);
    Ok(())
}
```

### Configuration

```rust
use std::time::Duration;
use gigavector::Client;

let client = Client::builder("http://localhost:6969")
    .api_key("secret")               // sent as X-API-Key
    .max_idle_connections(32)        // pool cap (default 8)
    .timeout(Duration::from_secs(5)) // per-socket read/write timeout
    .build()?;
```

## API

| Method | REST endpoint |
| --- | --- |
| `health()` | `GET /health` |
| `stats()` | `GET /stats` |
| `add_vector(data, metadata)` returns the new index | `POST /vectors` |
| `search(query, k, distance)` | `POST /search` |
| `range_search(query, radius, max, distance)` | `POST /search/range` |
| `save(path)` | `POST /save` |

`Distance` is one of `Euclidean`, `Cosine`, `DotProduct`, `Manhattan`.

Errors surface as the `gigavector::Error` enum (`Http`, `Io`, `Parse`,
`Protocol`, `BadUrl`).

## Connection pooling

Each request checks an idle connection out of the pool (or opens a new one),
sends the request with `Connection: keep-alive`, reads the response, and - when
the server keeps the connection open - returns it to the pool for reuse. A
connection whose response body was cut short or had no framing is never pooled.
When a stale pooled socket fails, the request is retried once on a fresh
connection only if it could not have reached the server (the write failed) or
the method is idempotent (GET/HEAD), so inserts are never sent twice.
`client.pooled_connections()` reports the current idle count.

## Testing

```sh
cargo test     # unit tests (JSON, HTTP framing, pool) - no server needed
cargo clippy   # lint-clean
GV_URL=http://localhost:18080 GV_API_KEY=key cargo test   # also run tests/live.rs
```

`make clients-test` at the repository root starts a throwaway server and runs the
live tests for this client and the JavaScript one.
