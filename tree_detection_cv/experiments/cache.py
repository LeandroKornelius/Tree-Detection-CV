"""On-disk cache of stage results (compressed .npz with a JSON info record)."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

Arrays = dict[str, np.ndarray]
Compute = Callable[[], tuple[Arrays, dict[str, Any]]]


class StageCache:
    """Stores {name: array} + info per (stage, key). `root=None` disables caching (all in memory)."""

    def __init__(self, root: str | Path | None) -> None:
        self.root = Path(root) if root is not None else None
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, stage: str, key: str) -> Path:
        assert self.root is not None
        return self.root / stage / f"{key}.npz"

    def get(self, stage: str, key: str, compute: Compute) -> tuple[Arrays, dict[str, Any]]:
        """Returns the cached result, or computes, stores and returns it."""
        if self.root is None:
            return compute()
        path = self._path(stage, key)
        if path.exists():
            cached = self._read(path)
            if cached is not None:
                return cached
        arrays, info = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        # atomic write: parallel workers may compute the same key
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
        os.close(fd)
        np.savez_compressed(tmp, __info__=np.array(json.dumps(info, default=str)), **arrays)
        self._publish(tmp, path)
        return arrays, info

    @staticmethod
    def _read(path: Path, attempts: int = 5):
        """Cached record, or None if it cannot be read (being replaced, or truncated)."""
        for i in range(attempts):
            try:
                with np.load(path, allow_pickle=False) as z:
                    arrays = {k: z[k] for k in z.files if k != "__info__"}
                    info = json.loads(str(z["__info__"]))
                return arrays, info
            except PermissionError:                  # Windows: another worker is replacing it
                time.sleep(0.05 * (i + 1))
            except (OSError, ValueError, KeyError, EOFError):
                return None                          # corrupt: recompute and overwrite
        return None

    @staticmethod
    def _publish(tmp: str, path: Path, attempts: int = 10) -> None:
        """os.replace with retries. On Windows the replace fails while another process has the
        target open (a worker reading the same key); when the target already exists, another
        worker has written the same result (same key = same inputs), so ours is dropped."""
        for i in range(attempts):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if path.exists():
                    break
                time.sleep(0.05 * (i + 1))
        try:
            os.remove(tmp)
        except OSError:
            pass

    def has(self, stage: str, key: str) -> bool:
        return self.root is not None and self._path(stage, key).exists()
