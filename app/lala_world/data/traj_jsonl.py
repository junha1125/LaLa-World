"""Episode JSONL for multi-frame training. One line = one episode:
{dataset, id, frames: [F frame refs], actions_<field>: [F - window texts], ...}. A frame ref is an image path,
"<mp4>#<frame index>" or "<tar>#<offset>+<size>" (frames.py), relative to the data root unless absolute.

A sample is a target transition u -> u + window with d context frames at u - window*(d-1), ..., u and
their chunk texts; d ~ U{1..min(clip_len-1, u//window+1)} (deterministic on the val split).
"""

import json
import zlib

import numpy as np
import torch
from torch.utils.data import Dataset

from app.lala_world.data.frames import data_root, load_frames
from app.lala_world.data.pair_jsonl import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MEAN,
    DEFAULT_STD,
    VAL_MOD,
    default_transform,
    is_val_id,
)

WINDOW = 5  # frames per action chunk; rope / granular / droid / openvid use window 1


class TrajJsonlDataset(Dataset):
    def __init__(
        self,
        jsonl_path,
        split="train",
        image_size=DEFAULT_IMAGE_SIZE,
        mean=DEFAULT_MEAN,
        std=DEFAULT_STD,
        transform=None,
        val_mod=VAL_MOD,
        domain_prefix=False,
        action_field="actions_semantic_no_proprio",
        clip_len=4,
        window_stride=1,
        window=WINDOW,
        max_samples=None,
        subsample_seed=0,
        root=None,
    ):
        if split not in ("train", "val", "all"):
            raise ValueError(f"split must be train|val|all, got {split!r}")
        if clip_len < 2 or window_stride < 1 or window < 1:
            raise ValueError("clip_len >= 2, window_stride >= 1 and window >= 1 are required")
        records = []
        with open(jsonl_path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if split != "all" and is_val_id(r["id"], val_mod) != (split == "val"):
                    continue
                texts, frames = r[action_field], r["frames"]
                if len(texts) != len(frames) - window:
                    raise ValueError(f"{r['id']}: {len(frames)} frames but {len(texts)} chunk texts")
                dataset = r.get("dataset", "unknown")
                records.append({"dataset": dataset, "id": r["id"], "frames": frames, "texts": texts})
        if not records:
            raise ValueError(f"no records for split={split!r} in {jsonl_path}")
        self.jsonl_path = str(jsonl_path)
        self.split = split
        self.records = records
        self.domain_prefix = bool(domain_prefix)
        self.action_field = action_field
        self.clip_len = int(clip_len)
        self.window_stride = int(window_stride)
        self.window = int(window)
        self.transform = transform if transform is not None else default_transform(image_size, mean, std)
        self.root = root if root is not None else data_root(jsonl_path)
        rec_idx, starts = [], []
        for k, r in enumerate(records):
            n = len(r["texts"])
            rec_idx.append(np.full((len(range(0, n, window_stride)),), k, dtype=np.int32))
            starts.append(np.arange(0, n, window_stride, dtype=np.int32))
        self._rec_idx = np.concatenate(rec_idx)
        self._start = np.concatenate(starts)
        if max_samples is not None and 0 < max_samples < len(self._start):
            rng = np.random.default_rng(subsample_seed)
            keep = np.sort(rng.choice(len(self._start), int(max_samples), replace=False))
            self._rec_idx, self._start = self._rec_idx[keep], self._start[keep]
            used = np.unique(self._rec_idx)
            remap = np.full(len(records), -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            self._rec_idx = remap[self._rec_idx]
            self.records = [records[k] for k in used.tolist()]

    def __len__(self):
        return len(self._start)

    def _depth(self, rec_id, u):
        d_max = min(self.clip_len - 1, u // self.window + 1)
        if d_max == 1:
            return 1
        if self.split == "val":
            return 1 + zlib.crc32(f"{rec_id}/{u:06d}".encode("utf-8")) % d_max
        return int(torch.randint(1, d_max + 1, ()).item())

    def __getitem__(self, i):
        r = self.records[self._rec_idx[i]]
        u = int(self._start[i])
        d = self._depth(r["id"], u)
        starts = range(u - self.window * (d - 1), u + 1, self.window)
        refs = [r["frames"][s] for s in starts] + [r["frames"][u + self.window]]
        try:
            imgs = [self.transform(im) for im in load_frames(refs, self.root)]
        except Exception as e:
            raise RuntimeError(f"failed to load frames for id={r['id']}: {refs}") from e
        prefix = f"[{r['dataset']}] " if self.domain_prefix else ""
        return {
            "frames": imgs[:-1],
            "action": [prefix + r["texts"][s] for s in starts],
            "target": imgs[-1],
            "meta": {"dataset": r["dataset"], "id": f"{r['id']}/{u:06d}"},
        }
