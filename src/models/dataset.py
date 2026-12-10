"""学習・評価に使う画像の一覧と、Dataset。

1枚 = (会社, ページ番号, 表示)。分割はページ単位（同じページの3表示は同じ分割に入る）。
入力の大きさ（configs/experiment.yaml の model.input）:
  main    : 縦横比を保ち、1 CSS px = 1 画素（スマホ 390x844、パソコン 1280x800）
  control : 224x224 に縮める（VisualPhishNet と同じ。先行研究と揃えた対照）
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.augment import logo_ops
from src.common import OTHER, ROOT, VIEWS, brands, class_names

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def build_items(session: str, data_root: Path | None = None) -> list[dict]:
    data_root = data_root or ROOT / "data"
    boxes_file = data_root / "annotations" / f"logo_boxes_{session}.json"
    boxes = json.loads(boxes_file.read_text(encoding="utf-8")) if boxes_file.exists() else {}
    names = class_names()
    items = []
    for b in brands():
        for p in b["pages"]:
            key = f"{b['key']}/{p['id']:02d}"
            d = data_root / "raw" / session / b["key"] / f"{p['id']:02d}"
            for vk, v in VIEWS.items():
                f = d / v["file"]
                if f.exists():
                    items.append(
                        {
                            "path": str(f),
                            "label": names.index(b["key"]),
                            "brand": b["key"],
                            "page": key,
                            "fold": p["fold"],
                            "type": p["type"],
                            "view": vk,
                            "boxes": boxes.get(key, {}).get(vk, []),
                        }
                    )
    # 対象外：data/raw/<撮影回>/other/<サイト>/ 。分割は data/splits/others_<撮影回>.csv（site,fold）
    other_root = data_root / "raw" / session / OTHER
    split = data_root / "splits" / f"others_{session}.csv"
    if other_root.exists() and split.exists():
        folds = dict(line.split(",")[:2] for line in split.read_text().splitlines()[1:] if line)
        for d in sorted(other_root.iterdir()):
            if d.name not in folds:
                continue
            for vk, v in VIEWS.items():
                f = d / v["file"]
                if f.exists():
                    items.append(
                        {
                            "path": str(f),
                            "label": names.index(OTHER),
                            "brand": OTHER,
                            "page": f"{OTHER}/{d.name}",
                            "fold": int(folds[d.name]),
                            "type": "other",
                            "view": vk,
                            "boxes": [],
                        }
                    )
    return items


def target_size(view: str, mode: str) -> tuple[int, int]:
    """(幅, 高さ)"""
    if mode == "control":
        return 224, 224
    v = VIEWS[view]
    return v["w"], v["h"]


class ScreenDataset(Dataset):
    def __init__(
        self,
        items: list[dict],
        mode: str = "main",
        condition: str = "no_aug",
        train: bool = False,
        eval_op: str | None = None,
        seed: int = 0,
        p: float = 0.5,
    ):
        self.items, self.mode, self.condition, self.train = items, mode, condition, train
        self.eval_op, self.p = eval_op, p
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def load(self, i: int) -> np.ndarray:
        it = self.items[i]
        img = cv2.imread(it["path"])  # BGR
        if img is None:
            raise FileNotFoundError(it["path"])
        boxes = [list(b) for b in it["boxes"]]
        # 加工は撮影した解像度のまま行い、そのあとで入力の大きさにする
        if self.train:
            img = logo_ops.train_augment(img, boxes, self.condition, self.rng, self.p)
        elif self.eval_op:
            for b in boxes:
                logo_ops.apply(img, b, self.eval_op, 0.5)
        w, h = target_size(it["view"], self.mode)
        if img.shape[1] != w or img.shape[0] != h:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return img

    def __getitem__(self, i: int):
        img = self.load(i)
        x = (img[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD
        if self.train:  # 明るさとコントラストを少しだけ変える（全条件共通）
            x = x * self.rng.uniform(0.9, 1.1) + self.rng.uniform(-0.1, 0.1)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), self.items[i]["label"], i


class SizeGroupedBatchSampler(Sampler):
    """同じ大きさの画像だけで1バッチを作る（スマホとパソコンで大きさが違うため）。
    バッチの枚数は、画素数の上限 batch_pixels から決める。"""

    def __init__(self, items: list[dict], mode: str, batch_pixels: int, shuffle: bool, seed: int = 0):
        self.groups: dict[tuple[int, int], list[int]] = {}
        for i, it in enumerate(items):
            self.groups.setdefault(target_size(it["view"], mode), []).append(i)
        self.batch_pixels, self.shuffle, self.rng = batch_pixels, shuffle, random.Random(seed)

    def _batches(self) -> list[list[int]]:
        out = []
        for (w, h), idx in self.groups.items():
            idx = idx[:]
            if self.shuffle:
                self.rng.shuffle(idx)
            bs = max(1, self.batch_pixels // (w * h))
            out += [idx[k : k + bs] for k in range(0, len(idx), bs)]
        if self.shuffle:
            self.rng.shuffle(out)
        return out

    def __iter__(self):
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())
