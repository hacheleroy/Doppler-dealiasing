"""Read-only cached byte ranges from the public Resolve Stroke phantom."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import urllib.request

URL = (
    "https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/"
    "resolvestroke/phantom_flow/phantom_flow.hdf5"
)
SIZE = 5250744320
BLOCK = 4 * 1024**2


class RangeReader:
    def __init__(self, path):
        self.pos = 0
        self.path = Path(path)
        self.path.mkdir(exist_ok=True, parents=True)

    def chunk(self, i):
        lo, hi = i * BLOCK, min(SIZE, (i + 1) * BLOCK)
        p = self.path / f"flow-{i}.bin"
        if not p.exists() or p.stat().st_size != hi - lo:
            for n in range(3):
                try:
                    req = urllib.request.Request(URL, headers={"Range": f"bytes={lo}-{hi-1}"})
                    with urllib.request.urlopen(req, timeout=70) as stream:
                        if stream.headers.get("Content-Range") != f"bytes {lo}-{hi-1}/{SIZE}":
                            raise ValueError("Unexpected server range")
                        b = stream.read(hi - lo)
                        if len(b) != hi - lo:
                            raise ValueError("Short download")
                    p.write_bytes(b)
                    break
                except Exception:
                    if n == 2:
                        raise
                    time.sleep(2)
        return p

    def warm(self, start, end):
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(self.chunk, range(start // BLOCK, (end - 1) // BLOCK + 1)))

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, SIZE][whence] + offset
        return self.pos

    def read(self, n):
        out = []
        end = min(self.pos + n, SIZE)
        while self.pos < end:
            i, off = divmod(self.pos, BLOCK)
            count = min(BLOCK - off, end - self.pos)
            with self.chunk(i).open("rb") as f:
                f.seek(off)
                out.append(f.read(count))
            self.pos += count
        return b"".join(out)

    def flush(self):
        pass
