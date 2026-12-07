**日本語** | [English](README.en.md)

# ロゴの欠落や変化を想定した国内ブランド偽サイトのなりすまし先特定

大学の授業「人工知能応用 最終実践」（2026年度後期）の研究のコードです。**研究は進行中です。**

## 背景

偽サイト（フィッシングサイト）は本物の画面を丸ごと複製するため、見た目だけでは本物か偽物かを判別できません。そこで画像を使う検知では、画面から「どの会社のふりをしているか」を当て、その会社の正規の URL かどうかを照合します。

この「会社を当てる」手がかりには、主にロゴが使われます。Ji ら [2] が評価した主要な7方式のうち、5方式がロゴを使う方式でした。ところが、ロゴを消した画面では、Phishpedia [1] が偽サイトを見つけられた割合は 67.7% から 11.4% に下がると報告されています [2]。また、偽装件数の多い国内の5社のうち4社は、既存手法の公開登録データにロゴがありません（筆者が確認）。

## 目的

国内5社（A〜E社）の画面で、**ロゴが消えた・変わった画面の会社を、「ロゴを狙った加工」で学習した画像分類器がどこまで当てられるか**を、ロゴ照合やランダムに隠す学習と比べて明らかにします。

## 方法

- **入力：** スマホ表示（390px 幅の先頭と1画面下）とパソコン表示（1280px 幅の先頭）の画面画像
- **モデル：** EfficientNet-B0 [3]（ImageNet で学習済みの重み、torchvision）を、自分で撮った画面で追加学習します。外部の API は使いません。
- **出力：** A〜E社、または「対象外」。偽物かどうかは、出力した会社と URL のドメインの照合で決めます。
- **学習の3条件：**
  1. 加工なし
  2. ロゴを狙った加工（ロゴの位置を消す・縮める）
  3. ランダムに隠す（2 と同じ大きさ・確率で、ロゴ以外の場所を隠す）
- **評価：** 別の日に撮った画面のロゴを、縮小・除去・ぼかし・色の置換・約1年前の版に変えて当てられるかを調べます。指標はマクロ F1 と、対象外の画面を誤って対象の会社と判定する率です。

## 進み具合（2026-12-07 時点）

- 公開データ [2] を使った試走で、ロゴの消去 → 学習（3条件） → 評価の全工程が動くことを確認しました（`outputs/trial_ji_benign/results.json`）。この数字は動作確認のためのもので、性能の評価ではありません。
- 撮影は、対象120ページのうち自動で撮れる65ページが済み、残りは手作業で保存中です。
- 学習と評価は、撮影が終わってから始めます。

## 構成

```
configs/
  experiment.yaml          実験の条件（入力の大きさ、学習の条件、評価の加工など）
  brands.example.yaml      対象ブランドの設定の見本（社名・URL は伏せている）
scripts/
  capture_pages.py         公式サイトの公開ページを撮る（robots.txt を守る）
  trial_ji_benign.py       公開データでの試走
src/
  common.py                共通の設定と、撮影データの置き方
  annotate/logo_boxes.py   保存した画面からロゴの位置を求め、実際の画面と照らし合わせて確かめる
  augment/logo_ops.py      ロゴを消す・縮める加工と、ランダムに隠す対照の加工
  models/dataset.py        学習・評価に使う画像の読み込み
```

## 使い方

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/playwright install chromium
cp configs/brands.example.yaml configs/brands.yaml   # 実際の会社の値に書き換える
```

撮影した画像は含めていないため、このリポジトリだけでは学習と評価は動きません。

## データの扱い

- 撮影するのは、ログイン前の公開画面だけです。ログインも入力もしません。robots.txt で禁止されたページは自動では撮りません。
- 偽サイトには接続しません。
- 撮影した画面は情報解析だけに使い（著作権法第30条の4）、公開・再配布しません。そのため、画像・撮影記録・実在の会社の設定は、このリポジトリに含めていません。
- 発表資料と、このリポジトリでは、対象の会社を A〜E社と表記しています。

## 参考文献

1. Y. Lin ほか, "Phishpedia: A Hybrid Deep Learning Based Approach to Visually Identify Phishing Webpages," USENIX Security 2021. https://www.usenix.org/conference/usenixsecurity21/presentation/lin
2. F. Ji ほか, "Evaluating the Effectiveness and Robustness of Visual Similarity-based Phishing Detection Models," USENIX Security 2025. https://www.usenix.org/conference/usenixsecurity25/presentation/ji
3. M. Tan, Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML 2019, PMLR 97, pp. 6105–6114. https://proceedings.mlr.press/v97/tan19a.html

試走には、Ji ら [2] が Zenodo で公開しているデータ（CC BY 4.0）を使いました。データそのものは含めていません。

対象の5社は、JPCERT/CC「phishurl-list」https://github.com/JPCERTCC/phishurl-list の偽装件数から選びました。

## ライセンス

コードは MIT ライセンスです（`LICENSE`）。試走に使った公開データ [2] は、元の CC BY 4.0 に従います。
