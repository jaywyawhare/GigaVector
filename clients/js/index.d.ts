export type DistanceMetric =
  | "euclidean"
  | "cosine"
  | "dot_product"
  | "manhattan"
  | "hamming"
  | "jaccard";

export const Distance: {
  Euclidean: "euclidean";
  Cosine: "cosine";
  DotProduct: "dot_product";
  Manhattan: "manhattan";
  Hamming: "hamming";
  Jaccard: "jaccard";
};

export interface Health {
  status: string;
  vector_count: number;
}

export interface AddResponse {
  success: boolean;
  inserted: number;
  failed: number;
  indices: (number | null)[];
  errors: { item: number; id?: string; error: string }[];
}

export type UpsertResponse = Omit<AddResponse, "inserted"> & { upserted: number; created: number };

export type Metadata = Record<string, string | number | boolean>;
/** An expression such as `color == "red" AND price < 10`, or fields that must be equal. */
export type Filter = string | Metadata;

export interface Item {
  id?: string;
  data: number[];
  metadata?: Metadata;
}

export interface Row {
  index: number;
  id?: string;
  data?: number[];
  metadata?: Record<string, string>;
}

export interface Page {
  vectors: Row[];
  count: number;
  next_cursor: string | null;
}

export interface ShapeOptions {
  filter?: Filter;
  include_vectors?: boolean;
  include_metadata?: boolean;
}

export interface SearchOptions extends ShapeOptions {
  ef_search?: number;
  nprobe?: number;
}

export interface MatchOptions {
  prefix?: "off" | "last" | "star";
  fuzzy?: 0 | 1 | 2 | "auto";
  highlight?: boolean | { pre_tag?: string; post_tag?: string; max_length?: number; escape_html?: boolean };
}

export interface TextOptions extends ShapeOptions, MatchOptions {
  phrase?: boolean;
}

export interface HybridOptions extends SearchOptions, MatchOptions {
  distance?: DistanceMetric;
  fusion?: "rrf" | "linear" | "dbsf";
  vector_weight?: number;
  text_weight?: number;
  rrf_k?: number;
  candidates?: number;
}

export interface CollectionSpec {
  dimension: number;
  index?: string;
  /** What the index is built for and searches without a distance use; default "euclidean". */
  metric?: DistanceMetric;
  text_field?: string | null;
  max_vectors?: number;
  max_memory_bytes?: number;
}

export type Collection = CollectionSpec & { name: string; vector_count?: number; memory_bytes?: number };

export interface SearchResult {
  index: number;
  id?: string;
  distance: number;
  data?: number[];
  metadata: Record<string, string>;
}

export type ScoredResult = Row & { score: number; distance?: number; text_score?: number; highlight?: string };

export interface GigaVectorOptions {
  apiKey?: string;
  fetch?: typeof fetch;
  collection?: string;
}

export class GigaVectorError extends Error {
  status: number;
  code?: string;
}

export class GigaVector {
  constructor(baseURL: string, opts?: GigaVectorOptions);
  health(): Promise<Health>;
  collection(name: string): GigaVector;
  createCollection(name: string, spec: CollectionSpec): Promise<Collection>;
  listCollections(): Promise<Collection[]>;
  describeCollection(name: string): Promise<Collection>;
  dropCollection(name: string): Promise<{ success: boolean; dropped: string }>;
  addVector(data: number[], metadata?: Metadata | null, id?: string): Promise<AddResponse>;
  add(items: Item[]): Promise<AddResponse>;
  upsert(items: (Item & { id: string })[]): Promise<UpsertResponse>;
  get(id: string): Promise<Row>;
  fetchVectors(ids: string[], options?: Omit<ShapeOptions, "filter">): Promise<{ vectors: Row[]; missing: string[] }>;
  update(id: string, change: { data?: number[]; metadata?: Metadata }): Promise<{ success: boolean }>;
  delete(which: { ids: string[] } | { filter: Filter }): Promise<{ deleted: number; missing: string[] }>;
  list(options?: ShapeOptions & { limit?: number; cursor?: string }): Promise<Page>;
  scroll(options?: ShapeOptions & { limit?: number }): AsyncGenerator<Row>;
  search(query: number[], k: number, distance?: DistanceMetric,
         options?: SearchOptions & { autocut?: number }): Promise<SearchResult[]>;
  searchBatch(queries: number[][], k: number, distance?: DistanceMetric,
              options?: SearchOptions): Promise<SearchResult[][]>;
  searchText(query: string, k?: number, options?: TextOptions): Promise<ScoredResult[]>;
  searchHybrid(query: number[], text: string, k?: number, options?: HybridOptions): Promise<ScoredResult[]>;
  sql(query: string): Promise<Record<string, unknown>>;
  stats(): Promise<Record<string, unknown>>;
}

export default GigaVector;
