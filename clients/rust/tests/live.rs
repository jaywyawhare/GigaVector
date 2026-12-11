//! Runs against a live gvserver when GV_URL is set; skipped otherwise.

use gigavector::{Client, Distance};

fn client() -> Option<Client> {
    let url = std::env::var("GV_URL").ok()?;
    let mut b = Client::builder(&url);
    if let Ok(key) = std::env::var("GV_API_KEY") {
        b = b.api_key(&key);
    }
    Some(b.build().expect("client"))
}

#[test]
fn live_add_search_stats() {
    let Some(c) = client() else { return };
    let before = c.stats().unwrap().vector_count;
    let first = c.add_vector(&[0.0, 0.0, 0.0, 9.0], &[("tag", "rust")]).unwrap();
    let second = c.add_vector(&[0.0, 1.0, 0.0, 0.0], &[]).unwrap();
    assert_eq!(second, first + 1);
    let stats = c.stats().unwrap();
    assert_eq!(stats.vector_count, before + 2);
    assert_eq!(stats.dimension, 4);
    let hits = c.search(&[0.0, 0.0, 0.0, 9.0], 1, Distance::Euclidean).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].index, first);
    assert_eq!(hits[0].metadata.get("tag").map(String::as_str), Some("rust"));
}
