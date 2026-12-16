"""Standard-library hostile coverage for immutable ESM3 acquisition."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import esm3_asset_closure as a


class Resp:
    status = 206
    def __init__(self, start, end, total, payload, url=a.IMMUTABLE_URL, header_mode="ok"):
        self.headers = Headers({"Content-Range": f"bytes {start}-{end}/{total}"})
        length = len(payload)
        if header_mode == "false-length": self.headers.add("Content-Length", "999")
        elif header_mode == "missing-length": pass
        elif header_mode == "repeated-length":
            self.headers.add("Content-Length", str(length)); self.headers.add("Content-Length", str(length))
        elif header_mode == "malformed-length": self.headers.add("Content-Length", "1.5")
        else: self.headers.add("Content-Length", str(length))
        if header_mode == "gzip": self.headers.add("Content-Encoding", "gzip")
        elif header_mode == "deflate": self.headers.add("Content-Encoding", "deflate")
        elif header_mode == "br": self.headers.add("Content-Encoding", "br")
        elif header_mode == "repeated-encoding":
            self.headers.add("Content-Encoding", "identity"); self.headers.add("Content-Encoding", "identity")
        elif header_mode == "malformed-encoding": self.headers.add("Content-Encoding", "Identity")
        elif header_mode == "identity": self.headers.add("Content-Encoding", "identity")
        self.payload, self.url = payload, url
    def read(self, n=-1): return self.payload if n < 0 else self.payload[:n]
    def geturl(self): return self.url


class Headers(dict):
    def add(self, key, value): self.setdefault(key, []).append(value)
    def get(self, key, default=None):
        values = super().get(key)
        if values is None: return default
        return values[0] if isinstance(values, list) else values
    def get_all(self, key, default=None):
        values = super().get(key)
        if values is None: return default
        return list(values) if isinstance(values, list) else [values]


class Opener:
    def __init__(self, data, mode="ok", url=a.IMMUTABLE_URL): self.data, self.mode, self.url = data, mode, url
    def open(self, req, timeout=10):
        start, end = map(int, req.headers["Range"].split("=")[1].split("-"))
        payload = self.data[start:end + 1]
        if self.mode == "truncated": payload = payload[:-1]
        response_end = end + 1 if self.mode == "overlap" else end
        return Resp(start, response_end, len(self.data), payload, self.url, self.mode)


class AssetClosureTests(unittest.TestCase):
    def run_download(self, data, mode="ok", existing=None, url=a.IMMUTABLE_URL):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "asset"
            if existing is not None: path.write_bytes(existing)
            with patch.object(a, "build_opener", lambda _: Opener(data, mode, url)):
                a.download(a.IMMUTABLE_URL, path, len(data), hashlib.sha256(data).hexdigest(), 2)
            return path.read_bytes()

    def test_partial_reuse_and_corruption(self):
        data = b"abcdef"
        self.assertEqual(self.run_download(data, existing=b"ab"), data)
        with self.assertRaisesRegex(ValueError, "partial range"):
            self.run_download(data, existing=b"zz")

    def test_transport_header_hostile_matrix(self):
        data = b"abcdef"
        for mode in ("false-length", "missing-length", "repeated-length", "malformed-length",
                     "gzip", "deflate", "br", "repeated-encoding", "malformed-encoding"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.run_download(data, mode=mode)
        self.assertEqual(self.run_download(data, mode="identity"), data)

    def test_range_and_redirect_controls(self):
        for mode in ("overlap", "truncated"):
            with self.assertRaises(ValueError): self.run_download(b"abcdef", mode=mode)
        for host in ("cdn-lfs-us-1.hf.co", "cas-bridge.xethub.hf.co"):
            for path in ("/", "/evil", "/%2e%2e/evil", "//repos/x", "/Repos/x"):
                with self.assertRaises(ValueError): a._authorize_final(f"https://{host}{path}?Expires=1")
        with self.assertRaises(ValueError): a._authorize_final("https://evil.example/x")
        with self.assertRaises(ValueError): a._authorize_final("https://cdn-lfs.huggingface.co/repos/x?Expires=1&Expires=2")
        with self.assertRaises(ValueError): a._authorize_final("https://cdn-lfs.huggingface.co/repos/x?bad=1")
        with self.assertRaises(ValueError): a._authorize_final("https://cdn-lfs.huggingface.co/repos/x")
        with self.assertRaises(ValueError): a._authorize_final("https://cdn-lfs.huggingface.co/repos/x?Expires=1#x")

    def test_isolated_regular_file_controls(self):
        data = b"abcdef"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); target = root / "target"; target.write_bytes(b"x")
            link = root / "link"; link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "symlink"):
                a.download(a.IMMUTABLE_URL, link, len(data), hashlib.sha256(data).hexdigest(), 2)
            oversize = root / "oversize"; oversize.write_bytes(b"1234567")
            with self.assertRaisesRegex(ValueError, "exceeds"):
                a.download(a.IMMUTABLE_URL, oversize, len(data), hashlib.sha256(data).hexdigest(), 2)
            wrong = root / "wrong"; wrong.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "sha256"): a.validate(wrong, len(data), "0" * 64)


if __name__ == "__main__": unittest.main()
