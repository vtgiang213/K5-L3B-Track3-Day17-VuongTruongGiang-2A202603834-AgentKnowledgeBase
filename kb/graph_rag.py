"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import ENTITY_TYPES, canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    question_norm = canon(question)
    typed_labels: dict[str, list[str]] = {}
    for node, data in g.nodes(data=True):
        if data.get("type") not in {"Symbol", *ENTITY_TYPES}:
            continue
        label = canon(data.get("label", ""))
        if label:
            typed_labels.setdefault(label, []).append(node)

    matched: list[str] = []
    occupied: list[tuple[int, int]] = []
    # A longer label claims its span first: "map mode" should not also seed "map".
    for label in sorted(typed_labels, key=lambda value: (-len(value), value)):
        if len(label.split()) == 1 and len(label) < 4:
            continue
        pattern = re.compile(rf"(?<![\w]){re.escape(label)}(?![\w])", re.IGNORECASE)
        spans = [m.span() for m in pattern.finditer(question_norm)]
        if not spans:
            continue
        fresh_spans = [span for span in spans if not any(
            span[0] < end and start < span[1] for start, end in occupied
        )]
        if fresh_spans:
            matched.extend(typed_labels[label])
            occupied.extend(fresh_spans)

    # BM25 page seeds preserve recall for paraphrased questions with no named entity.
    retriever = get_retriever()
    for index, _score in retriever.bm25.top(tokenize(question), k_pages):
        chunk = retriever.chunks[index]
        page_id = f"page:{chunk['slug']}"
        if page_id in g:
            matched.append(page_id)
    return list(dict.fromkeys(matched))


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seeds = list(dict.fromkeys(node for node in start if node in g))
    seed_set = set(seeds)
    visited = set(seeds)
    traversed: list[tuple] = []
    edge_ids: set[tuple] = set()
    queue = deque((node, 0) for node in seeds)

    while queue:
        node, depth = queue.popleft()
        if depth >= max(0, hops):
            continue
        if node not in seed_set and g.degree(node) > HUB_DEGREE:
            continue

        if g.is_multigraph():
            incident = list(g.out_edges(node, keys=True, data=True)) + list(
                g.in_edges(node, keys=True, data=True)
            )
            for u, v, key, data in incident:
                edge_id = (u, v, key)
                neighbor = v if u == node else u
                if data.get("relation") in SKIP_RELATIONS:
                    continue
                if edge_id not in edge_ids:
                    edge_ids.add(edge_id)
                    traversed.append((u, v, data))
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
        else:
            incident = list(g.out_edges(node, data=True)) + list(g.in_edges(node, data=True))
            for u, v, data in incident:
                edge_id = (u, v)
                neighbor = v if u == node else u
                if data.get("relation") in SKIP_RELATIONS:
                    continue
                if edge_id not in edge_ids:
                    edge_ids.add(edge_id)
                    traversed.append((u, v, data))
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))

    return visited, traversed


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    question_tokens = set(tokenize(question))
    keep_relations = {"RELATED", "LINKS_TO", "MENTIONS"}
    facts = [(u, v, data) for u, v, data in edges
             if data.get("layer") == "llm" or data.get("relation") in keep_relations]
    facts.sort(key=lambda edge: (-_edge_score(edge[2], question_tokens, g, edge[0], edge[1]),
                                 str(edge[2].get("source", "")), edge[2].get("relation", ""),
                                 edge[0], edge[1]))
    facts = facts[:MAX_FACTS]

    fact_lines = []
    page_counts: Counter[str] = Counter()
    for u, v, data in facts:
        relation = data.get("relation", "RELATED")
        source = data.get("source", "")
        cited_pages = []
        if source and f"page:{source}" in nodes:
            cited_pages.append(source)
        for endpoint in (u, v):
            if endpoint.startswith("page:") and endpoint[5:] not in cited_pages:
                cited_pages.append(endpoint[5:])
        if cited_pages:
            page_counts.update(cited_pages)
            citation = ", ".join(cited_pages)
        else:
            citation = str(source or "unknown source")
        line = f"{_label(g, u)} -[{relation}]-> {_label(g, v)} [{citation}]"
        evidence = str(data.get("evidence", "")).replace("\n", " ").strip()
        if evidence:
            line += f' "{evidence}"'
        fact_lines.append(line)

    reached_pages = {node[5:] for node in nodes
                     if node.startswith("page:") and node in g and g.nodes[node].get("type") == "Page"}
    retriever = get_retriever()
    ranked_chunks = [(retriever.chunks[index], score)
                     for index, score in retriever.bm25.top(tokenize(question), len(retriever.chunks))]
    best_chunk_by_page: dict[str, dict] = {}
    bm25_page_rank: dict[str, int] = {}
    for rank, (chunk, _score) in enumerate(ranked_chunks):
        slug = chunk["slug"]
        bm25_page_rank.setdefault(slug, rank)
        if slug in reached_pages:
            best_chunk_by_page.setdefault(slug, chunk)
    pages = sorted(best_chunk_by_page,
                   key=lambda slug: (-page_counts[slug], bm25_page_rank.get(slug, len(ranked_chunks)), slug))[:MAX_PAGES]
    passage_lines = [f"[{slug}] {best_chunk_by_page[slug]['text']}" for slug in pages]

    sections = []
    if fact_lines:
        sections.append("Graph facts:\n" + "\n".join(fact_lines))
    if passage_lines:
        sections.append("Source passages:\n" + "\n\n".join(passage_lines))
    return "\n\n".join(sections), pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
