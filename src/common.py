"""共通の設定と、撮影データの置き方。

撮影データは、自動・手作業とも次の形にそろえる（手作業は src/capture/ingest_manual.py で変換）。
  data/raw/<撮影回>/<会社>/<番号2桁>/
    mobile_390_top.png            スマホ 390px の先頭（780x1688、DPR 2）
    mobile_390_one_screen_down.png スマホ 390px の1画面下
    desktop_1280_top.png          パソコン 1280px の先頭（1280x800、DPR 1）
    page.mhtml                    スマホ表示の MHTML（ロゴの位置を求める）
    desktop_1280.mhtml            パソコン表示の MHTML
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]

# 学習・評価に使う3つの表示（configs/experiment.yaml の capture.use_views と同じ）
VIEWS: dict[str, dict[str, Any]] = {
    "m390_top": {
        "file": "mobile_390_top.png",
        "mhtml": "page.mhtml",
        "w": 390,
        "h": 844,
        "dpr": 2,
        "scroll": 0,
        "mobile": True,
    },
    "m390_down": {
        "file": "mobile_390_one_screen_down.png",
        "mhtml": "page.mhtml",
        "w": 390,
        "h": 844,
        "dpr": 2,
        "scroll": 844,
        "mobile": True,
    },
    "d1280_top": {
        "file": "desktop_1280_top.png",
        "mhtml": "desktop_1280.mhtml",
        "w": 1280,
        "h": 800,
        "dpr": 1,
        "scroll": 0,
        "mobile": False,
    },
}
OTHER = "other"  # 対象外のクラス名


def load_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def brands() -> list[dict]:
    out = yaml.safe_load((ROOT / "configs/brands.yaml").read_text(encoding="utf-8"))["targets"]
    for b in out:
        for p in b["pages"]:
            p["id"] = int(str(p["id"]))  # YAML 1.1 で 08・09 が文字列になるのを防ぐ
    return out


def class_names() -> list[str]:
    return [b["key"] for b in brands()] + [OTHER]


def page_dir(session: str, brand: str, pid: int) -> Path:
    return ROOT / "data" / "raw" / session / brand / f"{pid:02d}"
