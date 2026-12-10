"""本番の撮影（自動のページ）。configs/brands.yaml の method: auto のページを撮る。

1ページにつき2回アクセスする（12/4 の試行で、MHTML を別の幅で開き直すと崩れたため変更）。
  1回目：スマホ。読み込み後に MHTML を保存し、再読み込みせずに幅だけを 414・390・375px に変えて、先頭・1画面下を撮る
  2回目：パソコン 1280px で先頭を撮る（先行研究と揃えた対照）。MHTML も保存
MHTML は、後でロゴを消した画面を作るときに使う。
撮影記録は data/manifest.csv に追記する（画像は data/raw/<撮影回>/ 、git 管理外）。

守ること：robots.txt を実ブラウザで確認し、禁止・取得不可なら撮らない。同じホストへは間隔をあける。
          ログインしない・入力しない。4xx/5xx はそのページを撮らずに記録だけ残す。
使い方: .venv/bin/python -I scripts/capture_pages.py --session capture1 [--brand brand_c] [--limit 1]
       パソコン表示だけ撮り直す: --brand brand_b --redo-desktop brand_b/08 brand_b/09
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import time
import urllib.parse
import urllib.robotparser
from pathlib import Path

import yaml
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
UA_MOBILE = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1"
)
HEIGHT = {414: 896, 390: 844, 375: 812, 1280: 800}
MANIFEST = ROOT / "data" / "manifest.csv"
FIELDS = [
    "session",
    "brand",
    "no",
    "type",
    "fold",
    "method",
    "url",
    "final_url",
    "http_status",
    "accessed_at",
    "access_ua",
    "view",
    "width",
    "height",
    "dpr",
    "position",
    "render",
    "file",
    "sha256",
    "note",
]

_last: dict[str, float] = {}
_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}


def wait_host(url: str, interval: float) -> None:
    host = urllib.parse.urlsplit(url).netloc
    rest = interval - (time.time() - _last.get(host, 0))
    if rest > 0:
        time.sleep(rest)
    _last[host] = time.time()


def robots_ok(ctx, url: str, interval: float) -> tuple[bool, str]:
    p = urllib.parse.urlsplit(url)
    if p.netloc not in _robots:
        r_url = f"{p.scheme}://{p.netloc}/robots.txt"
        wait_host(r_url, interval)
        try:
            r = ctx.request.get(r_url, timeout=20000)
            body = r.text() if r.status == 200 else ""
            if r.status == 404:
                rp = urllib.robotparser.RobotFileParser()
                rp.parse([])
            elif r.status == 200 and "<html" not in body[:500].lower():
                rp = urllib.robotparser.RobotFileParser()
                rp.parse(body.splitlines())
            else:
                rp = None
        except Exception:  # noqa: BLE001
            rp = None
        _robots[p.netloc] = rp
    rp = _robots[p.netloc]
    if rp is None:
        return False, "robots.txt を取得できない"
    return (True, "許可") if rp.can_fetch("*", url) else (False, "robots.txt で禁止")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_manifest(rows: list[dict]) -> None:
    new = not MANIFEST.exists()
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def rerender(browser, mhtml: Path, outdir: Path, widths_m, positions, widths_d) -> list[dict]:
    """MHTML を通信遮断で開き直して7通りの表示を撮る。"""
    views = [(w, pos, "mobile") for w in widths_m for pos in positions] + [(w, "top", "desktop") for w in widths_d]
    out = []
    for w, pos, kind in views:
        h = HEIGHT.get(w, int(w * 2.16))
        dpr = 2 if kind == "mobile" else 1
        ctx = browser.new_context(
            viewport={"width": w, "height": h},
            device_scale_factor=dpr,
            is_mobile=kind == "mobile",
            has_touch=kind == "mobile",
            user_agent=UA_MOBILE if kind == "mobile" else None,
            locale="ja-JP",
        )
        ctx.route("**/*", lambda r: r.continue_() if r.request.url.startswith("file://") else r.abort())
        page = ctx.new_page()
        name = f"{kind}_{w}_{pos}.png"
        note = ""
        try:
            page.goto(mhtml.resolve().as_uri(), wait_until="load", timeout=30000)
            page.wait_for_timeout(800)
            if pos == "one_screen_down":
                page.evaluate(f"window.scrollTo(0, {h})")
                page.wait_for_timeout(400)
            page.screenshot(path=str(outdir / name), timeout=20000, animations="disabled")
        except Exception as e:  # noqa: BLE001
            note = f"再描画の失敗: {type(e).__name__}"
        finally:
            ctx.close()
        f = outdir / name
        out.append(
            {
                "view": kind,
                "width": w,
                "height": h,
                "dpr": dpr,
                "position": pos,
                "render": "mhtml_rerender",
                "file": str(f.relative_to(ROOT)) if f.exists() else "",
                "sha256": sha256(f) if f.exists() else "",
                "note": note,
            }
        )
    return out


def settle(page) -> None:
    try:
        page.wait_for_load_state("networkidle", timeout=15000)
    except Exception:  # noqa: BLE001
        pass
    page.wait_for_timeout(2000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="capture1")
    ap.add_argument("--brand")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument(
        "--redo-desktop",
        nargs="*",
        default=[],
        help="パソコン表示だけ撮り直すページ（例: brand_b/08 brand_b/09）。撮影記録には新しい行を足す",
    )
    args = ap.parse_args()

    brands = yaml.safe_load((ROOT / "configs/brands.yaml").read_text(encoding="utf-8"))["targets"]
    cap = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))["capture"]
    jobs = []
    for b in brands:
        if args.brand and b["key"] != args.brand:
            continue
        for p in b["pages"]:
            p["id"] = int(str(p["id"]))
            if p["method"] == "auto":
                jobs.append((b["key"], p))
    # 会社を交互に並べ、同じホストへの間隔を自然にあける
    by_brand: dict[str, list] = {}
    for k, p in jobs:
        by_brand.setdefault(k, []).append(p)
    order = []
    while any(by_brand.values()):
        for k in list(by_brand):
            if by_brand[k]:
                order.append((k, by_brand[k].pop(0)))
    if args.limit:
        order = order[: args.limit]

    base = ROOT / "data" / "raw" / args.session
    summary = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        live = browser.new_context(
            viewport={"width": 390, "height": 844},
            device_scale_factor=2,
            is_mobile=True,
            has_touch=True,
            user_agent=UA_MOBILE,
            locale="ja-JP",
            timezone_id="Asia/Tokyo",
        )
        desk = browser.new_context(
            viewport={"width": 1280, "height": 800}, device_scale_factor=1, locale="ja-JP", timezone_id="Asia/Tokyo"
        )
        for i, (key, p) in enumerate(order, 1):
            outdir = base / key / f"{p['id']:02d}"
            common = {
                "session": args.session,
                "brand": key,
                "no": p["id"],
                "type": p["type"],
                "fold": p["fold"],
                "method": "auto",
                "url": p["url"],
                "access_ua": "iPhone Safari (390px)",
            }
            if args.redo_desktop and f"{key}/{p['id']:02d}" in args.redo_desktop:
                pass  # パソコン表示だけ撮り直す（下で処理）
            elif (outdir / "page.mhtml").exists():
                print(f"[{i}/{len(order)}] skip（撮影済み） {key} {p['id']:02d}", flush=True)
                continue
            ok, why = robots_ok(live, p["url"], args.interval)
            if not ok:
                append_manifest([{**common, "note": why}])
                summary.append((key, p["id"], why))
                print(f"[{i}/{len(order)}] {key} {p['id']:02d} {why}", flush=True)
                continue
            outdir.mkdir(parents=True, exist_ok=True)
            row = {**common, "accessed_at": dt.datetime.now().isoformat(timespec="seconds")}
            rows, err = [], None
            redo = bool(args.redo_desktop and f"{key}/{p['id']:02d}" in args.redo_desktop)
            # 1回目のアクセス：スマホ。幅だけを変えて3幅×2位置を撮る（再読み込みはしない）
            page = live.new_page()
            if not redo:
                wait_host(p["url"], args.interval)
            try:
                if redo:
                    raise StopIteration
                resp = page.goto(p["url"], wait_until="domcontentloaded", timeout=45000)
                row["http_status"] = resp.status if resp else ""
                row["final_url"] = page.url
                if resp is not None and resp.status >= 400:
                    err = f"HTTP {resp.status}（撮らない）"
                else:
                    settle(page)
                    cdp = live.new_cdp_session(page)
                    (outdir / "page.mhtml").write_text(
                        cdp.send("Page.captureSnapshot", {"format": "mhtml"})["data"], encoding="utf-8"
                    )
                    (outdir / "meta.json").write_text(
                        json.dumps({**row, "title": page.title(), "name": p["name"]}, ensure_ascii=False, indent=1),
                        encoding="utf-8",
                    )
                    for w in cap["mobile_widths"]:
                        h = HEIGHT[w]
                        page.set_viewport_size({"width": w, "height": h})
                        page.evaluate("window.scrollTo(0, 0)")
                        page.wait_for_timeout(1200)
                        for pos in cap["mobile_positions"]:
                            if pos == "one_screen_down":
                                page.evaluate(f"window.scrollTo(0, {h})")
                                page.wait_for_timeout(700)
                            f = outdir / f"mobile_{w}_{pos}.png"
                            page.screenshot(path=str(f), timeout=20000, animations="disabled")
                            rows.append(
                                {
                                    **row,
                                    "view": "mobile",
                                    "width": w,
                                    "height": h,
                                    "dpr": 2,
                                    "position": pos,
                                    "render": "live_resize",
                                    "file": str(f.relative_to(ROOT)),
                                    "sha256": sha256(f),
                                }
                            )
            except StopIteration:
                pass
            except Exception as e:  # noqa: BLE001
                err = f"取得の失敗: {type(e).__name__}: {str(e)[:120]}"
            finally:
                page.close()
            if err:
                append_manifest([{**row, "note": err}])
                summary.append((key, p["id"], err))
                print(f"[{i}/{len(order)}] {key} {p['id']:02d} {err}", flush=True)
                continue
            # 2回目のアクセス：パソコン（先行研究と揃えた対照）
            for w in cap["desktop_widths"]:
                drow = {
                    **row,
                    "access_ua": f"Chromium desktop ({w}px)",
                    "accessed_at": dt.datetime.now().isoformat(timespec="seconds"),
                }
                dpage = desk.new_page()
                wait_host(p["url"], args.interval)
                try:
                    resp = dpage.goto(p["url"], wait_until="domcontentloaded", timeout=45000)
                    drow["http_status"] = resp.status if resp else ""
                    drow["final_url"] = dpage.url
                    settle(dpage)
                    # 12/4 追加：読み込み後に自動でスクロールするページがあるため、先頭に戻してから撮る
                    dpage.evaluate("window.scrollTo(0, 0)")
                    dpage.wait_for_timeout(1200)
                    f = outdir / f"desktop_{w}_top.png"
                    dpage.screenshot(path=str(f), timeout=20000, animations="disabled")
                    cdp = desk.new_cdp_session(dpage)
                    (outdir / f"desktop_{w}.mhtml").write_text(
                        cdp.send("Page.captureSnapshot", {"format": "mhtml"})["data"], encoding="utf-8"
                    )
                    rows.append(
                        {
                            **drow,
                            "view": "desktop",
                            "width": w,
                            "height": HEIGHT[w],
                            "dpr": 1,
                            "position": "top",
                            "render": "live",
                            "file": str(f.relative_to(ROOT)),
                            "sha256": sha256(f),
                        }
                    )
                except Exception as e:  # noqa: BLE001
                    rows.append({**drow, "view": "desktop", "width": w, "note": f"取得の失敗: {type(e).__name__}"})
                finally:
                    dpage.close()
            append_manifest(rows)
            bad = [r for r in rows if r.get("note")]
            summary.append((key, p["id"], "OK" if not bad else f"一部失敗 {len(bad)}"))
            print(f"[{i}/{len(order)}] {key} {p['id']:02d} OK ({row.get('http_status')}) {p['name']}", flush=True)
        browser.close()
    print("summary:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
