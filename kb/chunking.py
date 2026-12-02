"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """One chunk per section, text prefixed with its breadcrumb.

    Rules:
      * A heading line (`## Foo`) starts a new section. Lines inside ``` code fences are
        never headings (code comments often start with '#').
      * The breadcrumb is the page title followed by the *current* H2/H3/... path, e.g.
        "Combos > Arrangements > Lens". The H1 is the page title, do not repeat it.
      * Skip sections whose body (without the breadcrumb) is empty.
      * If a section is longer than `max_chars`, split it on blank lines into pieces of at
        most ~max_chars, each piece keeping the same breadcrumb.
      * Chunk text = breadcrumb + "\\n\\n" + body. Use _chunk() to build the dict.
    """
    out: list[dict] = []
    heading_path: list[tuple[int, str]] = []
    section_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_size = 0
    max_chars = max(1, max_chars)

    def breadcrumb() -> str:
        return " > ".join([page["title"], *(text for _, text in heading_path)])

    def flush_section() -> None:
        """Emit non-empty section text, grouping whole paragraphs under max_chars."""
        nonlocal section_lines
        body = "\n".join(section_lines).strip()
        section_lines = []
        if not body:
            return

        # Split only at blank lines outside fenced code. This keeps a code example
        # intact even when it contains blank lines of its own.
        paragraphs: list[str] = []
        current: list[str] = []
        fenced = False
        active_char = ""
        active_size = 0
        for line in body.splitlines():
            fence = _FENCE.match(line)
            if fence:
                marker = fence.group(1)
                if not fenced:
                    fenced = True
                    active_char, active_size = marker[0], len(marker)
                elif marker[0] == active_char and len(marker) >= active_size:
                    fenced = False
            if not fenced and not line.strip():
                paragraph = "\n".join(current).strip()
                if paragraph:
                    paragraphs.append(paragraph)
                current = []
            else:
                current.append(line)
        paragraph = "\n".join(current).strip()
        if paragraph:
            paragraphs.append(paragraph)

        pieces: list[str] = []
        current_piece = ""
        for paragraph in paragraphs:
            candidate = f"{current_piece}\n\n{paragraph}" if current_piece else paragraph
            if current_piece and len(candidate) > max_chars:
                pieces.append(current_piece)
                current_piece = paragraph
            else:
                current_piece = candidate
        if current_piece:
            pieces.append(current_piece)

        crumb = breadcrumb()
        for piece in pieces:
            out.append(_chunk(page, len(out), crumb, f"{crumb}\n\n{piece}"))

    lines = page["markdown"].splitlines()
    for line in lines:
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)
            if not in_fence:
                in_fence = True
                fence_char, fence_size = marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_size:
                in_fence = False

        heading = None if in_fence else _HEADING.match(line)
        if not heading:
            section_lines.append(line)
            continue

        flush_section()
        level = len(heading.group(1))
        text = heading.group(2).strip()
        if level == 1:
            # H1 names the page; the page title is already the breadcrumb root.
            heading_path.clear()
        else:
            heading_path = [(n, value) for n, value in heading_path if n < level]
            heading_path.append((level, text))

    flush_section()
    return out


def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
