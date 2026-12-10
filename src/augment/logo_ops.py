"""ロゴの加工（画像の上で行う版）。

学習中の加工と、学習中の簡易な評価に使う。評価本番の加工（7通り）は MHTML の CSS で作る（#9）。

- remove: ロゴの枠を、枠のすぐ外側の色（中央値）で塗る
- shrink: ロゴを縮めて、枠の中の同じ位置（左上寄せ・縦は中央）に置き直す。空いた所は remove と同じ色で塗る
ランダムに隠す加工（対照）は、同じ大きさ・同じ操作を、ロゴと重ならないランダムな位置に行う。
"""

from __future__ import annotations

import random

import numpy as np


def border_color(img: np.ndarray, box: list[int], ring: int = 4) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = max(x0 - ring, 0), max(y0 - ring, 0), min(x1 + ring, w), min(y1 + ring, h)
    outer = img[Y0:Y1, X0:X1].reshape(-1, img.shape[2]).astype(np.float32)
    mask = np.ones((Y1 - Y0, X1 - X0), bool)
    mask[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0] = False
    px = outer[mask.reshape(-1)]
    if len(px) == 0:
        px = outer
    return np.median(px, axis=0).astype(img.dtype)


def remove(img: np.ndarray, box: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = border_color(img, box)
    return img


def shrink(img: np.ndarray, box: list[int], scale: float) -> np.ndarray:
    import cv2

    x0, y0, x1, y1 = box
    patch = img[y0:y1, x0:x1].copy()
    bw, bh = x1 - x0, y1 - y0
    nw, nh = max(1, int(bw * scale)), max(1, int(bh * scale))
    small = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA)
    remove(img, box)
    oy = y0 + (bh - nh) // 2
    img[oy : oy + nh, x0 : x0 + nw] = small
    return img


def apply(img: np.ndarray, box: list[int], op: str, scale: float = 0.5) -> np.ndarray:
    if op == "remove":
        return remove(img, box)
    if op == "shrink":
        return shrink(img, box, scale)
    raise ValueError(op)


def random_box_like(
    box: list[int], shape: tuple[int, int], avoid: list[list[int]], rng: random.Random, tries: int = 50
) -> list[int] | None:
    """box と同じ大きさで、avoid（ロゴ）と重ならないランダムな位置の枠。"""
    h, w = shape
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw >= w or bh >= h:
        return None
    for _ in range(tries):
        x, y = rng.randint(0, w - bw), rng.randint(0, h - bh)
        cand = [x, y, x + bw, y + bh]
        if not any(cand[0] < a[2] and a[0] < cand[2] and cand[1] < a[3] and a[1] < cand[3] for a in avoid):
            return cand
    return None


def train_augment(
    img: np.ndarray,
    boxes: list[list[int]],
    condition: str,
    rng: random.Random,
    p: float = 0.5,
    scale_range: tuple[float, float] = (0.3, 0.8),
) -> np.ndarray:
    """学習条件ごとの加工。logo_aug と random_erase は、操作・確率・大きさをそろえ、位置だけを変える。"""
    if condition == "no_aug" or not boxes:
        return img
    if rng.random() >= p:
        return img
    op = rng.choice(["remove", "shrink"])
    scale = rng.uniform(*scale_range)
    for b in boxes:
        target = b if condition == "logo_aug" else random_box_like(b, img.shape[:2], boxes, rng)
        if target is not None:
            apply(img, target, op, scale)
    return img
