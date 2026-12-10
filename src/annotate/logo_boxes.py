"""ロゴの位置（矩形）を求める。

12/4 追加：開き直した画面と実際に撮った画面がずれることがあるため（例：撮影時にヘッダーが隠れていた）、
求めた枠の中身を実際の画面と照合し、ずれていれば位置を直し、写っていなければ「ロゴなし」とする。

保存済みの MHTML を、ネットワークを遮断して撮影時と同じ幅で開き、configs/brands.yaml の logo_selectors に
当たる要素の位置を取る（サイトにはアクセスしない）。1画面下の表示は、同じだけスクロールしてから取る
（追従するヘッダーのロゴも拾える）。座標は画像の画素（DPR を掛けた値）で保存する。

出力: data/annotations/logo_boxes_<撮影回>.json（git 管理外）
      data/annotations/logo_boxes_<撮影回>_check.png（ロゴの枠を描いた縮小一覧。目視確認用）
使い方: .venv/bin/python -m src.annotate.logo_boxes --session capture1
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from src.common import ROOT, VIEWS, brands, page_dir

RECTS_JS = """
s => [...document.querySelectorAll(s)].map(e => {
  const r = e.getBoundingClientRect();
  const st = getComputedStyle(e);
  return {x: r.left, y: r.top, w: r.width, h: r.height,
          visible: st.visibility !== 'hidden' && st.display !== 'none' && r.width > 0 && r.height > 0};
})
"""


def clip(r: dict, vw: int, vh: int) -> list[float] | None:
    x0, y0 = max(r["x"], 0), max(r["y"], 0)
    x1, y1 = min(r["x"] + r["w"], vw), min(r["y"] + r["h"], vh)
    if not r["visible"] or x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return [x0, y0, x1, y1]


def boxes_for(browser, mhtml, view: dict, selectors: list[str]) -> tuple[list[list[int]], np.ndarray]:
    """MHTML を開き直した画面でのロゴの枠（画像の画素）と、その画面の画像を返す。"""
    ctx = browser.new_context(
        viewport={"width": view["w"], "height": view["h"]},
        device_scale_factor=view["dpr"],
        is_mobile=view["mobile"],
        has_touch=view["mobile"],
    )
    ctx.route("**/*", lambda r: r.continue_() if r.request.url.startswith("file://") else r.abort())
    try:
        page = ctx.new_page()
        page.goto(mhtml.resolve().as_uri(), wait_until="load", timeout=30000)
        page.wait_for_timeout(500)
        if view["scroll"]:
            page.evaluate(f"window.scrollTo(0, {view['scroll']})")
            page.wait_for_timeout(300)
        rects = page.evaluate(RECTS_JS, ", ".join(selectors))
        shot = cv2.imdecode(np.frombuffer(page.screenshot(animations="disabled"), np.uint8), cv2.IMREAD_COLOR)
    finally:
        ctx.close()
    if shot is None:
        raise RuntimeError("画面の画像を読めない")
    out = []
    for r in rects:
        c = clip(r, view["w"], view["h"])
        if c:
            out.append([round(v * view["dpr"]) for v in c])
    # 入れ子の要素（枠と中の画像）で同じ場所が重なるときは、外側だけを残す
    out.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    keep: list[list[int]] = []
    for b in out:
        if not any(k[0] <= b[0] and k[1] <= b[1] and k[2] >= b[2] and k[3] >= b[3] for k in keep):
            keep.append(b)
    return keep, shot


MATCH_OK = 0.8  # 正規化相互相関。これ以上なら同じロゴとみなす


def verify(box: list[int], render: np.ndarray, live: np.ndarray) -> tuple[list[int] | None, str, float]:
    """開き直した画面のロゴを、実際に撮った画面と照らし合わせる。
    同じ位置で一致 → そのまま／別の位置で一致 → 位置を直す／どこにも無い → 写っていない（None）。"""
    x0, y0, x1, y1 = box
    tpl = cv2.cvtColor(render[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY)
    if tpl.size == 0 or tpl.std() < 3 or tpl.shape[0] > img.shape[0] or tpl.shape[1] > img.shape[1]:
        return None, "判定できない（無地または大きすぎる）", 0.0
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    same = float(res[y0, x0]) if y0 < res.shape[0] and x0 < res.shape[1] else -1.0
    if same >= MATCH_OK:
        return box, "一致", same
    _, best, _, (bx, by) = cv2.minMaxLoc(res)
    if best >= MATCH_OK:
        return [bx, by, bx + (x1 - x0), by + (y1 - y0)], "位置を修正", float(best)
    return None, "実際の画面に写っていない", float(max(same, best))


def check_sheet(session: str, result: dict, path) -> None:
    tiles = []
    for key, views in sorted(result.items()):
        brand, pid = key.split("/")
        cols = []
        for vk, v in VIEWS.items():
            f = page_dir(session, brand, int(pid)) / v["file"]
            img = cv2.imread(str(f)) if f.exists() else None
            if img is None:
                img = np.full((v["h"] * v["dpr"], v["w"] * v["dpr"], 3), 200, np.uint8)
            for b in views.get(vk, []):
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), max(3, img.shape[1] // 200))
            img = img[: img.shape[0] // 3] if vk != "d1280_top" else img[: img.shape[0] // 2]  # 上の方だけ
            cols.append(cv2.resize(img, (200, int(img.shape[0] * 200 / img.shape[1]))))
        h = max(c.shape[0] for c in cols)
        cols = [np.vstack([c, np.full((h - c.shape[0], 200, 3), 255, np.uint8)]) for c in cols]
        row = np.hstack(cols)
        cv2.putText(row, key, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        tiles.append(row)
    w = max(t.shape[1] for t in tiles)
    per_col = 20
    columns = []
    for i in range(0, len(tiles), per_col):
        col = np.vstack([np.vstack([t, np.full((6, w, 3), 255, np.uint8)]) for t in tiles[i : i + per_col]])
        columns.append(col)
    hmax = max(c.shape[0] for c in columns)
    sheet = np.hstack([np.vstack([c, np.full((hmax - c.shape[0], w, 3), 255, np.uint8)]) for c in columns])
    cv2.imwrite(str(path), sheet)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="capture1")
    args = ap.parse_args()
    result: dict[str, dict[str, list[list[int]]]] = {}
    missing: list[str] = []
    log: list[dict] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for b in brands():
            for p in b["pages"]:
                d = page_dir(args.session, b["key"], p["id"])
                if not d.exists():
                    continue
                key = f"{b['key']}/{p['id']:02d}"
                result[key] = {}
                for vk, v in VIEWS.items():
                    m = d / v["mhtml"]
                    if not m.exists():
                        missing.append(f"{key} {vk}: MHTML なし")
                        continue
                    cand, render = boxes_for(browser, m, v, b["logo_selectors"])
                    live = cv2.imread(str(d / v["file"]))
                    kept = []
                    for box in cand:
                        fixed, status, score = verify(box, render, live) if live is not None else (box, "画像なし", 0)
                        log.append({"page": key, "view": vk, "box": box, "status": status, "score": round(score, 3)})
                        if fixed:
                            kept.append(fixed)
                    result[key][vk] = kept
                    if vk == "m390_top" and not kept:
                        missing.append(f"{key} {vk}: ロゴが見つからない")
        browser.close()
    out = ROOT / "data" / "annotations" / f"logo_boxes_{args.session}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    check_sheet(args.session, result, out.with_name(out.stem + "_check.png"))
    out.with_name(out.stem + "_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter

    print("照合の結果:", dict(Counter(x["status"] for x in log)))
    for x in log:
        if x["status"] != "一致":
            print(f"  {x['page']} {x['view']}: {x['status']}（{x['score']}）")
    n = sum(len(v) for r in result.values() for v in r.values())
    print(f"{len(result)} ページ、ロゴの枠 {n} 個 → {out}")
    for m in missing:
        print("  注意:", m)


if __name__ == "__main__":
    main()
