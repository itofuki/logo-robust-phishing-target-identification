"""試走：公開データ（Ji ら 2025, Zenodo, CC BY 4.0）で学習・評価の全工程が動くかを確かめる。

注意：ブランドごとに画面が1枚しかないため、学習と評価に同じ画面の切り出し違いを使う。
      数字は性能の評価ではなく、プログラムの動作確認としてだけ使う。

流れ
1. 正規ログイン画面（110ブランドから N 社）とロゴの位置ラベル（YOLO 形式）を読む
2. 1枚の画面から、切り出し位置・拡大率・色を変えた画像を作る
3. 学習条件を3つ用意する：加工なし／ロゴを消す加工（ロゴ位置を周囲の色で塗りつぶす）／ランダムに隠す加工
4. EfficientNet-B0（ImageNet 学習済み）を追加学習する
5. 評価画像（ロゴあり／ロゴを消したもの）で正解率を出す
6. 加工の見本画像を保存する（目視確認用）

使い方: .venv/bin/python scripts/trial_ji_benign.py --brands 10 --epochs 3
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "public" / "ji2025" / "extracted" / "crawl_benign"
OUT = ROOT / "outputs" / "trial_ji_benign"
IMG = 224


def load_pages(n_brands: int, seed: int) -> list[dict]:
    pages = []
    for d in sorted(SRC.iterdir()):
        labs = list(d.glob("*-login.txt"))
        if not (d / "login.png").exists() or not labs:
            continue
        boxes = []
        for line in labs[0].read_text().splitlines():
            p = line.split()
            if len(p) == 5 and p[0] == "1":  # 1 = Logo
                boxes.append(tuple(float(v) for v in p[1:]))
        if boxes:
            pages.append({"brand": d.name, "path": d / "login.png", "logos": boxes})
    random.Random(seed).shuffle(pages)
    return sorted(pages[:n_brands], key=lambda p: p["brand"])


def read_small(path: Path, width: int = 1280) -> np.ndarray:
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    return cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


def logo_rects(img: np.ndarray, logos) -> list[tuple[int, int, int, int]]:
    h, w = img.shape[:2]
    rects = []
    for cx, cy, bw, bh in logos:
        x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        rects.append((max(0, x0), max(0, y0), int(bw * w) + 1, int(bh * h) + 1))
    return rects


def remove_logo(img: np.ndarray, rects) -> np.ndarray:
    """ロゴの位置を周囲の色で埋める（Telea 法）。"""
    mask = np.zeros(img.shape[:2], np.uint8)
    for x, y, w, h in rects:
        pad = 4
        mask[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad] = 255
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)


def random_erase_like(img: np.ndarray, rects, rng: random.Random) -> np.ndarray:
    """ロゴと同じ大きさの矩形を、ランダムな位置で埋める（対照条件）。"""
    out = img.copy()
    H, W = img.shape[:2]
    mask = np.zeros(img.shape[:2], np.uint8)
    for _, _, w, h in rects:
        x, y = rng.randint(0, max(0, W - w)), rng.randint(0, max(0, H - h))
        mask[y : y + h, x : x + w] = 255
    return cv2.inpaint(out, mask, 5, cv2.INPAINT_TELEA)


def random_view(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """切り出し位置と拡大率を変えて、正方形に縮小する。"""
    H, W = img.shape[:2]
    side = int(min(H, W) * rng.uniform(0.6, 1.0))
    x = rng.randint(0, W - side)
    y = rng.randint(0, max(0, min(H - side, int(H * 0.2))))
    crop = img[y : y + side, x : x + side]
    return cv2.resize(crop, (IMG, IMG), interpolation=cv2.INTER_AREA)


class Views(Dataset):
    def __init__(self, pages, n_per_page, condition, seed, train=True, logo_removed=False):
        self.items = []
        rng = random.Random(seed)
        jitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.02) if train else None
        for label, p in enumerate(pages):
            img = read_small(p["path"])
            rects = logo_rects(img, p["logos"])
            for _ in range(n_per_page):
                src = img
                if logo_removed:
                    src = remove_logo(img, rects)
                elif condition == "logo_aware" and rng.random() < 0.5:
                    src = remove_logo(img, rects)
                elif condition == "random_erase" and rng.random() < 0.5:
                    src = random_erase_like(img, rects, rng)
                self.items.append((random_view(src, rng), label))
        self.tf = transforms.Compose(
            [
                transforms.ToPILImage(),
                *([jitter] if jitter else []),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        bgr, label = self.items[i]
        return self.tf(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), label


def build_model(n_classes: int) -> nn.Module:
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    return m


def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += (pred == y).sum().item()
            total += len(y)
    return correct / total


def save_examples(pages, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    for p in pages[:3]:
        img = read_small(p["path"])
        rects = logo_rects(img, p["logos"])
        boxed = img.copy()
        for x, y, w, h in rects:
            cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 0, 255), 3)
        row = [
            cv2.resize(v, (640, int(img.shape[0] * 640 / img.shape[1])))
            for v in (boxed, remove_logo(img, rects), random_erase_like(img, rects, rng))
        ]
        cv2.imwrite(str(outdir / f"{p['brand']}_box_removed_randomerase.png"), np.vstack(row))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brands", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--train-per-page", type=int, default=60)
    ap.add_argument("--test-per-page", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pages = load_pages(args.brands, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    save_examples(pages, OUT / "examples")

    test_logo = DataLoader(Views(pages, args.test_per_page, "none", 999, train=False), batch_size=32)
    test_nologo = DataLoader(
        Views(pages, args.test_per_page, "none", 999, train=False, logo_removed=True), batch_size=32
    )
    results = {"device": device, "brands": [p["brand"] for p in pages], "args": vars(args), "conditions": {}}
    for cond in ("none", "logo_aware", "random_erase"):
        t0 = time.time()
        train = DataLoader(Views(pages, args.train_per_page, cond, args.seed), batch_size=32, shuffle=True)
        model = build_model(len(pages)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        loss_fn = nn.CrossEntropyLoss()
        for _ep in range(args.epochs):
            model.train()
            for x, y in train:
                opt.zero_grad()
                loss = loss_fn(model(x.to(device)), y.to(device))
                loss.backward()
                opt.step()
        acc_logo, acc_nologo = evaluate(model, test_logo, device), evaluate(model, test_nologo, device)
        results["conditions"][cond] = {
            "acc_with_logo": acc_logo,
            "acc_logo_removed": acc_nologo,
            "seconds": round(time.time() - t0, 1),
            "max_gpu_mem_MB": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None,
        }
        print(cond, results["conditions"][cond], flush=True)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT / "results.json")


if __name__ == "__main__":
    main()
