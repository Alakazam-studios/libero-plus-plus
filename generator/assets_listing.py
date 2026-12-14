# ABOUTME: Writes assets_listing.json, the central directory of the LIBERO-Plus assets.zip that unused_pool.py and
# ABOUTME: build.py read to fetch single scene XMLs from the pinned zip by HTTP range (unused_pool.fetch_member).
"""The listing's byte offsets are the ones the range reads use, so it must come from the pinned assets.zip (Hugging
Face Sylvest/LIBERO-plus at dd2bd61b, 6,395,849,578 bytes). By default it is read from that URL by range requests
(a few requests, no 6.4 GB download); --zip takes a local copy of the same file instead.

    python assets_listing.py --out $LPP_POOL_DIR/assets_listing.json [--zip assets.zip]
"""

import argparse
import io
import json
import urllib.request
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unused_pool as up


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, one HTTP range request per read."""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        data = up.http_range(self.url, self.pos, end - 1)
        self.pos += len(data)
        return data


def remote_size(url):
    """The file size, from the Content-Range of a one-byte range read."""
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Range"].rsplit("/", 1)[1])


def listing(source):
    """One entry per member: name, local header offset, compressed size, compression method."""
    with zipfile.ZipFile(source) as z:
        return [
            {"name": i.filename, "off": i.header_offset, "csz": i.compress_size, "meth": i.compress_type}
            for i in z.infolist()
        ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="a local copy of the pinned assets.zip (default: read the pinned URL)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    source = args.zip or RangeFile(up.ASSETS_URL, remote_size(up.ASSETS_URL))
    entries = listing(source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(entries) + "\n")
    print(f"wrote {args.out} ({len(entries)} members)")


if __name__ == "__main__":
    main()
