"""Graph algorithms over a GraphDB or the graph below a KnowledgeGraph."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, Iterable, Optional, Sequence

from ._errors import GigaVectorError, _reason
from ._ffi import ffi, lib

CData = Any


class NodeSimilarity(IntEnum):
    """Neighbourhood measures between two nodes."""

    JACCARD = 0
    COSINE = 1
    COMMON_NEIGHBORS = 2
    ADAMIC_ADAR = 3
    RESOURCE_ALLOCATION = 4
    PREFERENTIAL_ATTACHMENT = 5


@dataclass(frozen=True)
class GraphPath:
    node_ids: list[int]
    edge_ids: list[int]
    total_weight: float


_PAIR = {
    NodeSimilarity.JACCARD: "graph_jaccard_similarity",
    NodeSimilarity.COSINE: "graph_cosine_neighborhood",
    NodeSimilarity.COMMON_NEIGHBORS: "graph_common_neighbors",
    NodeSimilarity.ADAMIC_ADAR: "graph_adamic_adar",
    NodeSimilarity.RESOURCE_ALLOCATION: "graph_resource_allocation",
    NodeSimilarity.PREFERENTIAL_ATTACHMENT: "graph_preferential_attachment",
}


def _take_path(path: CData, cycle: bool = False) -> GraphPath:
    """Copy a C path and free it; a cycle's length counts its nodes, any other path's its edges."""
    try:
        n = path.length
        nodes = ffi.unpack(path.node_ids, n if cycle else n + 1) if path.node_ids != ffi.NULL else []
        edges = ffi.unpack(path.edge_ids, n) if n and path.edge_ids != ffi.NULL else []
        return GraphPath(nodes, edges, path.total_weight)
    finally:
        lib.gv_graph_free_path(path)


def _ids(nodes: Iterable[int]) -> tuple[CData, int]:
    values = list(nodes)
    return ffi.new("uint64_t[]", values), len(values)


class GraphAlgorithms:
    """Algorithms shared by GraphDB and GraphView; ``_g`` is the C graph.

    Results map node ids to scores or labels. ``weighted`` uses edge weights, ``directed`` follows edge
    direction. Nothing here changes the graph, and an empty graph gives an empty result.
    """

    _g: CData

    def _run(self, name: str, ctype: str, *args: Any) -> CData:
        out = ffi.new(ctype)
        if getattr(lib, name)(self._g, *args, out) != 0:
            raise GigaVectorError(_reason(f"{name} failed"))
        return out

    def _empty(self) -> bool:
        return lib.gv_graph_node_count(self._g) == 0

    def _scores(self, name: str, *args: Any) -> dict[int, float]:
        if self._empty():
            return {}
        return self._take_scores(self._run(name, "GV_GraphNodeScores *", *args))

    @staticmethod
    def _take_scores(out: CData) -> dict[int, float]:
        try:
            n = out.count
            return dict(zip(ffi.unpack(out.node_ids, n), ffi.unpack(out.scores, n))) if n else {}
        finally:
            lib.graph_node_scores_free(out)

    def _labels(self, name: str, *args: Any) -> dict[int, int]:
        if self._empty():
            return {}
        out = self._run(name, "GV_GraphNodeLabels *", *args)
        try:
            n = out.count
            return dict(zip(ffi.unpack(out.node_ids, n), ffi.unpack(out.labels, n))) if n else {}
        finally:
            lib.graph_node_labels_free(out)

    def betweenness_centrality(self, weighted: bool = False, directed: bool = True,
                               pivots: Optional[int] = None) -> dict[int, float]:
        """Betweenness of every node; ``pivots`` estimates it from that many sources, for large graphs."""
        if pivots is not None:
            return self._scores("graph_betweenness_centrality_approx", weighted, directed, pivots)
        return self._scores("graph_betweenness_centrality", weighted, directed)

    def closeness_centrality(self, weighted: bool = False, directed: bool = True) -> dict[int, float]:
        return self._scores("graph_closeness_centrality", weighted, directed)

    def harmonic_centrality(self, weighted: bool = False, directed: bool = True) -> dict[int, float]:
        return self._scores("graph_harmonic_centrality", weighted, directed)

    def eigenvector_centrality(self, max_iterations: int = 100, tolerance: float = 1e-6) -> dict[int, float]:
        return self._scores("graph_eigenvector_centrality", max_iterations, tolerance)

    def degree_centrality(self, mode: str = "total") -> dict[int, float]:
        """Degree over the number of other nodes; ``mode`` is ``total``, ``in`` or ``out``."""
        return self._scores("graph_degree_centrality", ("total", "in", "out").index(mode))

    def pagerank_all(self, iterations: int = 20, damping: float = 0.85) -> dict[int, float]:
        """PageRank of every node in one run."""
        return self._scores("graph_pagerank_all", iterations, damping)

    def personalized_pagerank(self, sources: Iterable[int], iterations: int = 20,
                              damping: float = 0.85) -> dict[int, float]:
        """PageRank whose random jumps land on ``sources`` only."""
        return self._scores("graph_personalized_pagerank", *_ids(sources), iterations, damping)

    def article_rank(self, iterations: int = 20, damping: float = 0.85) -> dict[int, float]:
        return self._scores("graph_article_rank", iterations, damping)

    def hits(self, iterations: int = 100, tolerance: float = 1e-8) -> tuple[dict[int, float], dict[int, float]]:
        """Hub and authority scores of every node."""
        if self._empty():
            return {}, {}
        hubs = ffi.new("GV_GraphNodeScores *")
        authorities = self._run("graph_hits", "GV_GraphNodeScores *", iterations, tolerance, hubs)
        return self._take_scores(hubs), self._take_scores(authorities)

    def khop_reachable(self, sources: Iterable[int], hops: int, directed: bool = True) -> set[int]:
        """Nodes within ``hops`` edges of any source, the sources included."""
        scores = self._scores("graph_khop_reachable", *_ids(sources), hops, directed)
        return {node for node, reached in scores.items() if reached}

    def spread_activation(self, seeds: Iterable[int], iterations: int = 3, decay: float = 0.5,
                          directed: bool = True, weighted: bool = True) -> dict[int, float]:
        """Activation of every node after it spreads from ``seeds`` along edges for ``iterations`` rounds."""
        return self._scores("graph_spread_activation", *_ids(seeds), iterations, decay, directed, weighted)

    def label_propagation(self, max_iterations: int = 20) -> dict[int, int]:
        return self._labels("graph_label_propagation", max_iterations)

    def louvain(self, max_passes: int = 10) -> dict[int, int]:
        """Community of every node by Louvain modularity."""
        return self._labels("graph_louvain", max_passes)

    def leiden(self, max_levels: int = 10) -> dict[int, int]:
        """Community of every node by Leiden, whose communities are always connected."""
        return self._labels("graph_leiden", max_levels)

    def triangle_count(self) -> tuple[dict[int, int], int]:
        """Triangles through every node, and the number in the whole graph."""
        if self._empty():
            return {}, 0
        out, total = ffi.new("GV_GraphNodeScores *"), ffi.new("uint64_t *")
        if lib.graph_triangle_count(self._g, out, total) != 0:
            raise GigaVectorError(_reason("graph_triangle_count failed"))
        return {node: int(n) for node, n in self._take_scores(out).items()}, total[0]

    def kcore(self) -> dict[int, int]:
        """Core number of every node."""
        return self._labels("graph_kcore")

    def strongly_connected_components(self) -> dict[int, int]:
        return self._labels("graph_strongly_connected_components")

    def coloring(self) -> dict[int, int]:
        """Greedy colouring in which neighbours never share a colour."""
        return self._labels("graph_coloring")

    def maximal_independent_set(self) -> set[int]:
        """Nodes of a greedy maximal set without edges between them."""
        return {node for node, chosen in self._scores("graph_maximal_independent_set").items() if chosen}

    def single_source_shortest_path(self, source: int, weighted: bool = True,
                                    directed: bool = True) -> dict[int, float]:
        """Distance from ``source`` to every node, infinite where unreachable."""
        return self._scores("graph_single_source_shortest_path", source, weighted, directed)

    def astar(self, source: int, target: int,
              heuristic: Optional[Callable[[int, int], float]] = None) -> Optional[GraphPath]:
        """Cheapest path, or None. ``heuristic(node, target)`` must never exceed the remaining distance."""
        failure: list[BaseException] = []

        def estimate(node: int, goal: int, _user: CData) -> float:
            try:
                return 0.0 if failure else float(heuristic(node, goal))
            except BaseException as e:
                failure.append(e)
                return 0.0

        callback = ffi.callback("GV_GraphHeuristic", estimate) if heuristic is not None else ffi.NULL
        path = ffi.new("GV_GraphPath *")
        found = _take_path(path) if lib.graph_astar(self._g, source, target, callback, ffi.NULL, path) == 0 else None
        if failure:
            raise failure[0]
        return found

    def find_cycle(self) -> Optional[list[int]]:
        """Node ids along one directed cycle, or None when the graph has none."""
        if self._empty():
            return None
        acyclic, path = ffi.new("int *"), ffi.new("GV_GraphPath *")
        if lib.graph_detect_cycle(self._g, acyclic, path) != 0:
            raise GigaVectorError(_reason("graph_detect_cycle failed"))
        return None if acyclic[0] else _take_path(path, cycle=True).node_ids

    def minimum_spanning_forest(self) -> tuple[list[int], float]:
        """Edge ids of a minimum spanning forest and their total weight."""
        if self._empty():
            return [], 0.0
        out = self._run("graph_minimum_spanning_forest", "GV_GraphEdgeSet *")
        try:
            return ffi.unpack(out.edge_ids, out.count) if out.count else [], out.total_weight
        finally:
            lib.graph_edge_set_free(out)

    def max_flow(self, source: int, sink: int) -> float:
        """Largest flow from ``source`` to ``sink`` with edge weights as capacities."""
        flow = lib.graph_max_flow(self._g, source, sink)
        if flow < 0:
            raise GigaVectorError(_reason("graph_max_flow failed"))
        return flow

    def similarity(self, a: int, b: int, measure: NodeSimilarity = NodeSimilarity.JACCARD) -> float:
        """Similarity of the neighbourhoods of two nodes."""
        return getattr(lib, _PAIR[NodeSimilarity(measure)])(self._g, a, b)

    def most_similar(self, node: int, k: int = 10,
                     measure: NodeSimilarity = NodeSimilarity.JACCARD) -> dict[int, float]:
        """Up to ``k`` nodes with the most similar neighbourhoods, best first."""
        return self._scores("graph_topk_similar", node, int(measure), k)

    def fastrp(self, dimension: int = 128, iterations: int = 3, weights: Optional[Sequence[float]] = None,
               seed: int = 42) -> dict[int, list[float]]:
        """FastRP embedding of every node, ready to be stored in a Database."""
        if weights is not None and len(weights) != iterations:
            raise ValueError("weights needs one value per iteration")
        if self._empty():
            return {}
        scale = ffi.new("double[]", list(weights)) if weights is not None else ffi.NULL
        out = self._run("graph_fastrp", "GV_GraphEmbeddings *", dimension, iterations, scale, seed)
        try:
            n, dim = out.count, out.dim
            return {out.node_ids[i]: ffi.unpack(out.vectors + i * dim, dim) for i in range(n)}
        finally:
            lib.graph_embeddings_free(out)

    def node2vec_walks(self, walks_per_node: int = 10, length: int = 80, p: float = 1.0, q: float = 1.0,
                       seed: int = 42) -> list[list[int]]:
        """Biased random walks from every node; walks that hit a dead end are shorter."""
        if self._empty():
            return []
        walks, count, width = ffi.new("uint64_t **"), ffi.new("size_t *"), ffi.new("size_t *")
        if lib.graph_node2vec_walks(self._g, walks_per_node, length, p, q, seed, walks, count, width) != 0:
            raise GigaVectorError(_reason("graph_node2vec_walks failed"))
        try:
            step = width[0]
            return [[n for n in ffi.unpack(walks[0] + i * step, step) if n] for i in range(count[0])]
        finally:
            lib.gv_free(walks[0])


class GraphView(GraphAlgorithms):
    """Read-only view of the graph below a KnowledgeGraph: entities are nodes, relations are edges."""

    def __init__(self, knowledge_graph: Any) -> None:
        self._kg = knowledge_graph

    @property
    def _g(self) -> CData:
        if self._kg._closed:
            raise RuntimeError("knowledge graph is closed")
        return lib.kg_graph(self._kg._kg)

    @property
    def node_count(self) -> int:
        return lib.gv_graph_node_count(self._g)

    @property
    def edge_count(self) -> int:
        return lib.gv_graph_edge_count(self._g)
