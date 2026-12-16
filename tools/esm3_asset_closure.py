#!/usr/bin/env python3
"""Bounded, immutable ESM3 asset acquisition and validation helpers.

The downloader writes only beneath the caller-provided task-local directory.
It requires a pre-authorized immutable URL and validates every response range,
the final byte count, and the final SHA-256 before the path is consumable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from urllib.parse import urlparse, parse_qs
from pathlib import Path
from urllib.request import Request, urlopen, HTTPRedirectHandler, build_opener

IMMUTABLE_URL = "https://huggingface.co/biohub/esm3-sm-open-v1/resolve/47f0545b2b6daf26a93439a3cd610f4f7f3d5478/data/weights/esm3_sm_open_v1.pth"
CDN_PATH_PREFIXES = {
    # No CDN path is admitted until a bounded probe authenticates the exact
    # repository/revision/object route.  In particular, '/' and broad prefixes
    # are never authorization boundaries.
}
SIGNED_QUERY_KEYS = {"Expires", "Key-Pair-Id", "Signature", "X-Amz-Algorithm", "X-Amz-Credential", "X-Amz-Date", "X-Amz-Expires", "X-Amz-Signature", "X-Amz-SignedHeaders", "X-Amz-Security-Token", "x-id", "X-Xet-Signed-Range"}


def _single_header(headers, name: str):
    """Return one header value, rejecting missing or repeated fields."""
    values = headers.get_all(name) if hasattr(headers, "get_all") else None
    if values is None:
        value = headers.get(name)
        return [] if value is None else [value]
    return list(values)


def _authenticate_transport_headers(headers, expected_length: int) -> None:
    encodings = _single_header(headers, "Content-Encoding")
    if len(encodings) > 1 or (encodings and encodings[0] != "identity"):
        raise ValueError("unexpected Content-Encoding")
    lengths = _single_header(headers, "Content-Length")
    if len(lengths) != 1:
        raise ValueError("missing or repeated Content-Length")
    value = lengths[0]
    if not isinstance(value, str) or re.fullmatch(r"[0-9]+", value) is None:
        raise ValueError("malformed Content-Length")
    if int(value) != expected_length:
        raise ValueError("Content-Length mismatch")


def ranges(size: int, chunk: int):
    if size <= 0 or chunk <= 0:
        raise ValueError("size and chunk must be positive")
    return [(start, min(start + chunk, size) - 1) for start in range(0, size, chunk)]


def validate(path: Path, size: int, digest: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError("asset path is not a regular file")
    if path.stat().st_size != size:
        raise ValueError(f"size mismatch: {path.stat().st_size} != {size}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"sha256 mismatch: {h.hexdigest()} != {digest}")


def _authorize_final(url: str, initial: str = IMMUTABLE_URL) -> None:
    u, i = urlparse(url), urlparse(initial)
    if u.scheme != "https" or u.username or u.password or i.scheme != "https":
        raise ValueError("redirect must be credential-free HTTPS")
    if url == initial:
        if u.query or u.fragment or (u.hostname, u.path) != (i.hostname, i.path):
            raise ValueError("immutable URL substitution")
        return
    host = (u.hostname or "").lower()
    prefixes = CDN_PATH_PREFIXES.get(host)
    if not prefixes or not any(u.path.startswith(p) for p in prefixes):
        raise ValueError(f"unexpected final CDN host/path: {host}{u.path}")
    if u.fragment or not u.query:
        raise ValueError("unsigned CDN redirect")
    query = parse_qs(u.query, keep_blank_values=True)
    if any(k not in SIGNED_QUERY_KEYS for k in query) or any(len(v) != 1 for v in query.values()):
        raise ValueError("unexpected redirect query parameter")


class _ImmutableRedirects(HTTPRedirectHandler):
    def __init__(self, initial: str):
        self.initial = initial
        self.seen = []

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _authorize_final(newurl, self.initial)
        if self.seen and (urlparse(newurl).hostname or "").lower() != (urlparse(self.seen[-1]).hostname or "").lower():
            raise ValueError("redirect host substitution")
        self.seen.append(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str, destination: Path, size: int, digest: str, chunk: int, retries: int = 2) -> None:
    if url != IMMUTABLE_URL:
        raise ValueError("URL must be the exact immutable checkpoint URL")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_symlink():
            raise ValueError("refusing symlink destination")
        if destination.stat().st_size > size:
            raise ValueError("existing file exceeds authorized size")
    opener = build_opener(_ImmutableRedirects(url))
    with destination.open("r+b" if destination.exists() else "w+b") as out:
        for start, end in ranges(size, chunk):
            last = None
            for attempt in range(retries + 1):
                try:
                    response = opener.open(Request(url, headers={"Range": f"bytes={start}-{end}"}), timeout=10)
                    break
                except Exception as exc:
                    last = exc
                    if attempt == retries:
                        raise RuntimeError(f"range {start}-{end} transport failed after {retries + 1} attempts: {exc}") from exc
            _authorize_final(response.geturl(), url)
            content_range = response.headers.get("Content-Range", "")
            expected = f"bytes {start}-{end}/{size}"
            if response.status != 206 or content_range != expected:
                raise ValueError(f"range authentication failed: {response.status} {content_range!r}")
            _authenticate_transport_headers(response.headers, end - start + 1)
            payload = response.read(end - start + 1)
            if len(payload) != end - start + 1:
                raise ValueError("truncated range response")
            out.seek(0, 2)
            existing_end = min(out.tell(), end + 1)
            if existing_end > start:
                out.seek(start)
                overlap = out.read(existing_end - start)
                if overlap != payload[: existing_end - start]:
                    raise ValueError("pre-existing partial range authentication failed")
            if existing_end >= end + 1:
                continue
            out.seek(start)
            if existing_end > start:
                out.seek(existing_end)
                out.write(payload[existing_end - start :])
            else:
                out.write(payload)
        out.truncate(size)
    validate(destination, size, digest)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("size", type=int)
    plan.add_argument("--chunk", type=int, default=64 * 1024 * 1024)
    check = sub.add_parser("validate")
    check.add_argument("path", type=Path)
    check.add_argument("size", type=int)
    check.add_argument("sha256")
    dl = sub.add_parser("download")
    dl.add_argument("destination", type=Path)
    dl.add_argument("--size", type=int, default=2803646068)
    dl.add_argument("--sha256", default="5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9")
    # The domestic mirror's proven transport path accepts 1 MiB ranges.
    dl.add_argument("--chunk", type=int, default=1024 * 1024)
    dl.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps({"ranges": ranges(args.size, args.chunk)}))
    elif args.command == "validate":
        validate(args.path, args.size, args.sha256)
        print("validated")
    else:
        download(IMMUTABLE_URL, args.destination, args.size, args.sha256, args.chunk, args.retries)
        print("downloaded and validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
