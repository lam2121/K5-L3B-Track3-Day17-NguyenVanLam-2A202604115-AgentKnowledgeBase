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
import json
import re
from collections import deque
from functools import lru_cache

import networkx as nx

from . import config, llm
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import canon, load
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
    q_canon = canon(question)
    by_lbl: dict[str, list[str]] = {}
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Page", "Section", "Object"):
            continue
        lbl = canon(d.get("label", ""))
        if not lbl or (" " not in lbl and len(lbl) < 4):
            continue
        by_lbl.setdefault(lbl, []).append(n)

    out: list[str] = []
    seen: set[str] = set()
    remaining = q_canon
    for lbl in sorted(by_lbl, key=lambda s: (-len(s), s)):
        pat = rf"(?<![a-z0-9.]){re.escape(lbl)}(?![a-z0-9.])"
        if re.search(pat, remaining):
            for n in sorted(by_lbl[lbl]):
                if n not in seen:
                    seen.add(n)
                    out.append(n)
            remaining = re.sub(pat, " ", remaining)

    for chunk in get_retriever().search(question, k_pages):
        pid = f"page:{chunk['slug']}"
        if pid in g and pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seed_set = {n for n in start if n in g}
    visited: set[str] = set(seed_set)
    edges_out: list[tuple] = []
    seen_edges: set[tuple] = set()
    queue = deque((n, 0) for n in start if n in g)

    while queue:
        cur, depth = queue.popleft()
        if depth >= hops:
            continue
        if depth > 0 and g.degree(cur) > HUB_DEGREE and cur not in seed_set:
            continue
        incident = list(g.out_edges(cur, keys=True, data=True)) + list(g.in_edges(cur, keys=True, data=True))
        for u, v, k, d in incident:
            if d.get("relation") in SKIP_RELATIONS:
                continue
            ek = (u, v, k)
            if ek not in seen_edges:
                seen_edges.add(ek)
                edges_out.append((u, v, d))
            nbr = v if u == cur else u
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, depth + 1))

    return visited, edges_out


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
    q_toks = set(tokenize(question))
    kept = [
        (u, v, d) for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in ("RELATED", "LINKS_TO", "MENTIONS")
    ]
    kept.sort(key=lambda e: -_edge_score(e[2], q_toks, g, e[0], e[1]))
    top_facts = kept[:MAX_FACTS]

    fact_lines: list[str] = []
    page_hits: dict[str, int] = {}
    for n in nodes:
        if n.startswith("page:"):
            page_hits.setdefault(n[5:], 0)

    for u, v, d in top_facts:
        src = d.get("source", "")
        if d.get("layer") == "llm":
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}] "{d.get("evidence", "")}"')
        else:
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}]')
        cited: set[str] = set()
        if src and f"page:{src}" in nodes:
            cited.add(src)
        if u.startswith("page:"):
            cited.add(u[5:])
        if v.startswith("page:"):
            cited.add(v[5:])
        for slug in cited:
            page_hits[slug] = page_hits.get(slug, 0) + 1

    retriever = get_retriever()
    bm_scores = retriever.bm25.scores(tokenize(question))
    best_by_page: dict[str, tuple[float, str]] = {}
    for chunk, score in zip(retriever.chunks, bm_scores):
        slug = chunk["slug"]
        if slug not in page_hits:
            continue
        prev = best_by_page.get(slug)
        if prev is None or score > prev[0]:
            best_by_page[slug] = (score, chunk["text"])

    ranked_pages = [
        s for s, _ in sorted(
            page_hits.items(),
            key=lambda kv: (-kv[1], -best_by_page.get(kv[0], (0.0, ""))[0], kv[0]),
        )
    ][:MAX_PAGES]

    passages = [f"[{slug}] {best_by_page[slug][1]}" for slug in ranked_pages if slug in best_by_page]
    parts: list[str] = []
    if fact_lines:
        parts.append("Facts:\n" + "\n".join(fact_lines))
    if passages:
        parts.append("Passages:\n" + "\n\n".join(passages))
    return "\n\n".join(parts), ranked_pages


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


# --------------------------------------------------------------- global summaries
COMMUNITIES_FILE = config.OUT / "community_summaries.json"

COMMUNITY_SYSTEM = """You summarize one knowledge-graph community of the Graph Nexus JavaScript SDK.
Write 5-10 concise bullet points covering its main features, APIs/options, defaults, constraints,
interactions and any contradictions across sources.
Rules:
- Use ONLY the provided graph nodes and edges.
- Preserve exact API names, option names and parameter values.
- End every bullet with the source page slug(s) in square brackets, e.g. [graph-nexus-features-graph-centrality]."""

MAP_SYSTEM = """You extract relevant points from one Graph Nexus community summary to answer a question.
Reply with one JSON object and nothing else:
{"score": <integer 0-100>, "points": "<relevant facts with [slug] citations; empty string if score == 0>"}"""


def build_community_summaries(g=None, seed: int = 42, force: bool = False) -> list[dict]:
    """Partition the knowledge graph with Louvain and summarize each community (fast tier)."""
    if not force and COMMUNITIES_FILE.exists():
        return json.loads(COMMUNITIES_FILE.read_text(encoding="utf-8"))
    g = g or graph()
    comms = sorted(nx.community.louvain_communities(g.to_undirected(), seed=seed), key=len, reverse=True)

    jobs = []
    for idx, nodes in enumerate(comms):
        pages = sorted(n[5:] for n in nodes if n.startswith("page:"))
        entities = sorted(d.get("label", n) for n, d in g.nodes(data=True)
                          if n in nodes and not n.startswith(("page:", "section:")))
        internal, boundary = [], []
        seen_e = set()
        for u, v, d in g.edges(data=True):
            if d.get("layer") != "llm":
                continue
            if u not in nodes and v not in nodes:
                continue
            line = f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)} [{d.get("source", "")}] "{d.get("evidence", "")}"'
            if line in seen_e:
                continue
            seen_e.add(line)
            (internal if (u in nodes and v in nodes) else boundary).append(line)
        edge_lines = (internal + boundary)[:80]
        prompt = (
            f"Community C{idx:02d} ({len(nodes)} nodes)\n"
            f"Pages ({len(pages)}): {', '.join(pages) or 'none'}\n"
            f"Entities/Symbols ({len(entities)}): {', '.join(entities[:80]) or 'none'}\n\n"
            f"Semantic edges ({len(edge_lines)}):\n" + ("\n".join(edge_lines) or "(none)")
        )
        jobs.append((f"C{idx:02d}", len(nodes), pages, prompt))

    def _summarize(job):
        cid, n_nodes, pages, prompt = job
        text = llm.chat(prompt, system=COMMUNITY_SYSTEM, tier="fast", max_tokens=2048).strip()
        return {"id": cid, "nodes": n_nodes, "pages": pages, "summary": text}

    out = llm.pmap(_summarize, jobs)
    COMMUNITIES_FILE.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def global_answer(question: str, top_k: int = 5) -> dict:
    """Microsoft GraphRAG Global Search (map-reduce over Louvain community summaries)."""
    comms = build_community_summaries()

    def _map(c: dict) -> tuple[int, dict, str]:
        prompt = (
            f"Question: {question}\n\n"
            f"Community {c['id']} (pages: {', '.join(c['pages']) or 'none'}):\n"
            f"{c['summary']}\n\nReturn JSON only:"
        )
        reply = llm.chat(prompt, system=MAP_SYSTEM, tier="fast", max_tokens=1024)
        raw = llm.parse_json(reply, default={})
        if not isinstance(raw, dict):
            raw = {}
        try:
            score = max(0, min(100, int(float(raw.get("score", 0)))))
        except (TypeError, ValueError):
            score = 0
        points = str(raw.get("points") or "").strip()
        return score, c, points

    mapped = [item for item in llm.pmap(_map, comms) if item[0] > 0 and item[2]]
    mapped.sort(key=lambda item: (-item[0], item[1]["id"]))
    kept = mapped[:top_k]

    context = "\n\n".join(f"[{c['id']}, score={sc}] {pts}" for sc, c, pts in kept)
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    if not cited:
        cited = [s for _, c, _ in kept for s in c["pages"]]
    pages = list(dict.fromkeys(cited))
    ans = generate(question, context) if context else "The documentation does not cover this."
    return {
        "answer": ans,
        "pages": pages,
        "communities": [(c["id"], sc) for sc, c, _ in kept],
        "context_tokens": llm.approx_tokens(context),
    }


def eval_global_aggregation() -> None:
    """Build community summaries if needed and evaluate global search on aggregation questions."""
    from . import benchmark

    llm.reset_usage()
    comms = build_community_summaries()
    u_idx = llm.reset_usage()
    print(f"Community summaries: {len(comms)} communities | calls={u_idx.calls}, "
          f"in={u_idx.input_tokens}, out={u_idx.output_tokens}, cost=${u_idx.cost_usd():.4f}")

    agg_qs = [q for q in benchmark.load_questions() if q["type"] == "aggregation"]
    scores = []
    for q in agg_qs:
        llm.reset_usage()
        out = global_answer(q["question"])
        u_q = llm.reset_usage()
        verdict = benchmark.judge(q, out["answer"])
        llm.reset_usage()
        rec = benchmark.page_recall(out["pages"], q["gold_pages"])
        scores.append(verdict["score"])
        print(f"\n[{q['id']}] score={verdict['score']} recall={rec} communities={out['communities']} "
              f"calls={u_q.calls} in={u_q.input_tokens} out={u_q.output_tokens} cost=${u_q.cost_usd():.4f}")
        print(f"  reason: {verdict['reason']}")
        print(f"  answer: {out['answer']}")
    print(f"\nGlobal search accuracy on aggregation (n={len(agg_qs)}): {100 * sum(scores) / len(scores):.0f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--global", dest="use_global", action="store_true")
    ap.add_argument("--global-eval", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    elif args.global_eval:
        eval_global_aggregation()
    elif args.use_global:
        q = " ".join(args.question) or "Which of the centrality measures documented by Nexus take link direction into account, and which one ignores it?"
        out = global_answer(q)
        print(out["answer"], "\n\ncommunities:", out["communities"], "\npages:", ", ".join(out["pages"]))
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
