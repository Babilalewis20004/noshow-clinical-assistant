"""Turn a fetched HTML page into text chunks."""

from __future__ import annotations

from bs4 import BeautifulSoup

_BLOCKS = ["h1", "h2", "h3", "h4", "p", "li"]
_DROP = ["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]


def extract_blocks(html: str) -> list[tuple[str, str]]:
    """Pull readable text blocks from a page.

    Args:
        html: Page HTML.

    Returns:
        ``(section heading, text)`` pairs in page order. The heading is the most recent
        h1-h4 above the block.
    """
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_DROP):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    section = ""
    out: list[tuple[str, str]] = []
    for el in root.find_all(_BLOCKS):
        text = " ".join(el.get_text(" ", strip=True).split())
        if not text:
            continue
        if el.name.startswith("h"):
            section = text
            continue
        out.append((section, text))
    return out


def chunk_blocks(
    blocks: list[tuple[str, str]], max_chars: int = 900, overlap_blocks: int = 1
) -> list[tuple[str, str]]:
    """Group consecutive blocks into chunks of about ``max_chars`` characters.

    Args:
        blocks: Output of :func:`extract_blocks`.
        max_chars: Soft size limit per chunk (a single longer block is kept whole).
        overlap_blocks: Number of trailing blocks repeated at the start of the next chunk.

    Returns:
        ``(section, text)`` chunks; the section is that of the chunk's first block.
    """
    chunks: list[tuple[str, str]] = []
    cur: list[tuple[str, str]] = []
    size = 0
    for blk in blocks:
        if cur and size + len(blk[1]) > max_chars:
            chunks.append((cur[0][0], " ".join(t for _, t in cur)))
            cur = cur[-overlap_blocks:] if overlap_blocks else []
            size = sum(len(t) for _, t in cur)
        cur.append(blk)
        size += len(blk[1])
    if cur and (not chunks or len(cur) > overlap_blocks):
        chunks.append((cur[0][0], " ".join(t for _, t in cur)))
    return chunks
