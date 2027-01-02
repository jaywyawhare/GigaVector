//! Runs against a live gvserver when GV_URL is set; skipped otherwise.

use gigavector::{Client, Distance, Error, Item, Json};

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

#[test]
fn live_ids_and_collections() {
    let Some(c) = client() else { return };
    let made = c
        .create_collection("rs", 4, &[("text_field", Json::Str("body".into())), ("metric", Json::Str("cosine".into()))])
        .unwrap();
    assert_eq!(made.get("metric").and_then(|m| m.as_str()), Some("cosine"));
    let docs = c.collection("rs");
    let odd = "a/b?c d#%e";
    let items = [
        Item::new(odd, &[1.0, 0.0, 0.0, 0.0]).metadata("body", "red fox"),
        Item::new("b", &[0.0, 1.0, 0.0, 0.0]).metadata("body", "blue whale"),
        Item::new("c", &[0.0, 0.0, 1.0, 0.0]).metadata("body", "red whale"),
    ];
    assert_eq!(docs.upsert(&items).unwrap(), 3);
    assert_eq!(docs.upsert(&items[..1]).unwrap(), 0);
    assert_eq!(docs.get(odd).unwrap().unwrap().data.unwrap(), items[0].data);
    assert!(docs.get("none").unwrap().is_none());
    let filter = [("filter", Json::Str("body == \"blue whale\"".into()))];
    let hits = docs.search_with(&[1.0, 0.0, 0.0, 0.0], 3, Distance::Euclidean, &filter).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id.as_deref(), Some("b"));
    assert_eq!(docs.search_text("whale", 5, &[]).unwrap().len(), 2);
    let best = docs.search_hybrid(&[0.0, 0.0, 1.0, 0.0], "whale", 1, &[]).unwrap();
    assert_eq!(best[0].id.as_deref(), Some("c"));
    let first = docs.list(2, None).unwrap();
    let rest = docs.list(2, first.next.as_deref()).unwrap();
    assert_eq!((first.rows.len(), rest.rows.len(), rest.next), (2, 1, None));
    assert_eq!(docs.delete(&[odd, "none"]).unwrap(), 1);
    assert_eq!(docs.delete_where("body == \"red whale\"").unwrap(), 1);
    assert!(c.list_collections().unwrap().contains(&"rs".to_string()));
    c.drop_collection("rs").unwrap();
    assert!(matches!(docs.get("b"), Err(Error::Http(404, _))));
}
