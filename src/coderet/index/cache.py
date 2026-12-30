"""Vector cache keyed by the exact text that was embedded.

The key hashes everything that changes a vector: model id and revision, the role prompt, the
length limit, the precision, and the exact embedded text (path, kind, name and code). It is
deliberately NOT the syntax-tree hash of a unit: that hash ignores comments and the file path,
so a comment edit or a file move would silently reuse a stale vector.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import numpy as np

from coderet.config import ModelSpec


def vector_key(spec: ModelSpec, role: str, text: str, precision: str = "fp32") -> str:
    prompt = spec.document_prompt if role == "document" else spec.query_prompt
    h = hashlib.sha256()
    h.update(f"{spec.hf_id}@{spec.revision}|{role}|{spec.max_seq_length}|{precision}|".encode())
    h.update(prompt.encode())
    h.update(b"\x00")
    h.update(text.encode())
    return h.hexdigest()[:32]


def _record(dim: int) -> np.dtype:
    return np.dtype([("key", "V16"), ("vec", "<f4", (dim,))])


class VectorCache:
    """key -> float32 vector, persisted as append-only files of fixed-size (key, vector) records.

    Every writer appends to a file of its own, so ``save`` costs only what is new, a crash loses at most the
    record being written, and two processes sharing the directory cannot corrupt each other's vectors.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self._vectors: dict[str, np.ndarray] = {}
        self._unsaved: list[str] = []
        self._writer = uuid.uuid4().hex
        # files written before the append-only format: read, never modified
        keys_path, vec_path = self.directory / "keys.json", self.directory / "vectors.npy"
        if keys_path.exists() and vec_path.exists():
            keys, mat = json.loads(keys_path.read_text()), np.load(vec_path)
            if len(keys) == mat.shape[0]:
                self._vectors.update(zip(keys, mat, strict=True))
        for path in sorted(self.directory.glob("*.vec")):  # <dim>-<writer>.vec
            rows = np.fromfile(path, _record(int(path.name.split("-")[0])))  # a torn last record is not read
            self._vectors.update(zip((k.tobytes().hex() for k in rows["key"]), rows["vec"], strict=True))

    def __len__(self) -> int:
        return len(self._vectors)

    def get(self, key: str) -> np.ndarray | None:
        return self._vectors.get(key)

    def put(self, key: str, vec: np.ndarray) -> None:
        self._vectors[key] = np.asarray(vec, dtype="float32")
        self._unsaved.append(key)

    def save(self) -> None:
        """Append the vectors added since the last call."""
        if not self._unsaved:
            return
        dim = len(self._vectors[self._unsaved[0]])
        rows = np.zeros(len(self._unsaved), _record(dim))
        rows["key"] = [np.void(bytes.fromhex(k)) for k in self._unsaved]
        rows["vec"] = [self._vectors[k] for k in self._unsaved]
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / f"{dim}-{self._writer}.vec").open("ab") as f:
            f.write(rows.tobytes())
        self._unsaved.clear()
