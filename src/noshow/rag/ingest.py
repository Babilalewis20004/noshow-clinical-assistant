"""Build the local guidance index: ``python -m noshow.rag.ingest --accept-nice-terms``.

Fetches each page in :data:`noshow.rag.sources.SOURCES` politely (robots.txt respected, one
attempt per page, a delay between requests, no retries on blocks) and stores chunks in
ChromaDB. If a page cannot be fetched, it is reported and skipped; save the page's HTML as
``<id>.html`` in a folder and pass ``--html-dir`` to supply it manually. The fetched text is
never written anywhere except the local, gitignored index.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib import robotparser

import httpx

from noshow.rag.chunking import chunk_blocks, extract_blocks
from noshow.rag.settings import RagSettings
from noshow.rag.sources import SOURCES, TERMS_NOTICE, Source
from noshow.rag.store import GuidanceStore

USER_AGENT = "noshow-portfolio-ingest/1.0 (educational project; respects robots.txt)"
DELAY_SECONDS = 2.0
MANIFEST_NAME = "ingest_manifest.json"

Fetcher = Callable[[Source], str]


class FetchError(RuntimeError):
    """A page could not be fetched politely."""


def make_fetcher(client: httpx.Client | None = None, delay: float = DELAY_SECONDS) -> Fetcher:
    """Create a polite fetcher.

    Args:
        client: Optional ``httpx.Client`` (used by tests).
        delay: Seconds to wait between requests.

    Returns:
        A function that returns a page's HTML or raises :class:`FetchError`. It checks
        robots.txt once per host, never retries, and treats 401/403/429/5xx as blocks.
    """
    http = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=30.0
    )
    robots: dict[str, robotparser.RobotFileParser | None] = {}
    last = [0.0]

    def wait() -> None:
        gap = delay - (time.monotonic() - last[0])
        if gap > 0:
            time.sleep(gap)
        last[0] = time.monotonic()

    def fetch(source: Source) -> str:
        host = "/".join(source.url.split("/")[:3])
        if host not in robots:
            rp = robotparser.RobotFileParser()
            wait()
            try:
                r = http.get(f"{host}/robots.txt")
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                    robots[host] = rp
                else:
                    robots[host] = None
            except httpx.HTTPError as exc:
                raise FetchError(f"robots.txt unreachable ({exc.__class__.__name__})") from exc
        rp = robots[host]
        if rp is not None and not rp.can_fetch(USER_AGENT, source.url):
            raise FetchError("disallowed by robots.txt")
        wait()
        try:
            resp = http.get(source.url)
        except httpx.HTTPError as exc:
            raise FetchError(f"request failed ({exc.__class__.__name__})") from exc
        if resp.status_code != 200:
            raise FetchError(f"HTTP {resp.status_code}")
        return resp.text

    return fetch


def ingest(
    store: GuidanceStore,
    fetch: Fetcher,
    sources: tuple[Source, ...] = SOURCES,
    html_dir: Path | None = None,
) -> dict:
    """Rebuild the index from the source pages.

    Args:
        store: Destination store; it is reset first, but only if at least one page loads.
        fetch: Page fetcher.
        sources: Pages to index.
        html_dir: Optional folder holding manually saved ``<id>.html`` files, used before
            fetching.

    Returns:
        A manifest dict (retrieval time, per-source status and chunk counts; no page text).
    """
    entries, batches = [], []
    for src in sources:
        manual = html_dir / f"{src.id}.html" if html_dir else None
        try:
            if manual and manual.exists():
                html, how = manual.read_text(encoding="utf-8"), "manual file"
            else:
                html, how = fetch(src), "fetched"
        except FetchError as exc:
            entries.append({"id": src.id, "url": src.url, "status": f"not fetched: {exc}"})
            continue
        chunks = chunk_blocks(extract_blocks(html))
        if not chunks:
            entries.append({"id": src.id, "url": src.url, "status": "no text extracted"})
            continue
        batches.append((src, chunks))
        entries.append({"id": src.id, "url": src.url, "status": how, "chunks": len(chunks)})
    if batches:
        store.reset()
        for src, chunks in batches:
            store.add(
                [f"{src.id}-{i:04d}" for i in range(len(chunks))],
                [text for _, text in chunks],
                [{"title": src.title, "url": src.url, "section": sec} for sec, _ in chunks],
            )
    return {
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": entries,
        "total_chunks": store.count(),
        "note": "Illustrative corpus. Page text is not stored in this manifest.",
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Arguments (defaults to ``sys.argv``).

    Returns:
        0 if every page was indexed, 1 if any page was skipped or none could be indexed.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--accept-nice-terms",
        action="store_true",
        help="confirm you have read NICE's terms and that your use is permitted",
    )
    ap.add_argument("--html-dir", type=Path, help="folder of manually saved <id>.html pages")
    args = ap.parse_args(argv)
    print(TERMS_NOTICE, file=sys.stderr)
    if not args.accept_nice_terms:
        print(
            "\nRefusing to fetch: pass --accept-nice-terms after reading the above.",
            file=sys.stderr,
        )
        return 1
    settings = RagSettings.from_env()
    store = GuidanceStore.from_settings(settings)
    manifest = ingest(store, make_fetcher(), html_dir=args.html_dir)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    (settings.chroma_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    skipped = [e for e in manifest["sources"] if "chunks" not in e]
    for e in manifest["sources"]:
        print(f"{e['id']}: {e['status']}" + (f" ({e['chunks']} chunks)" if "chunks" in e else ""))
    for e in skipped:
        print(
            f"Could not index {e['id']} ({e['status']}). Save {e['url']} as <id>.html "
            "and re-run with --html-dir to supply it manually.",
            file=sys.stderr,
        )
    return 1 if skipped or manifest["total_chunks"] == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
