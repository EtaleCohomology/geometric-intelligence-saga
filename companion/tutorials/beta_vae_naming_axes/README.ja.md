[English](./README.md) | [日本語](./README.ja.md)

# β を大きくすると、潜在空間の軸に意味は宿るのか？

Qiita の記事「β を大きくすると、潜在空間の軸に意味は宿るのか？ ── 少しのラベルで β-VAE の軸に人間の言葉の名前を付ける実験」（https://qiita.com/etale_cohomology/items/25f9846dc25c76934cf1）のコードです。

次の5つの実験を行います。

- `unsup`：ラベルなしで β を変え、情報量と、軸のそろい方（並び）を比べる（乱数の種を5通り）
- `naming`：20件のラベルで、β-VAE の軸に、あとから名前を付ける
- `semi`：20件のラベルを、学習の中に組み込む（半教師つき）
- `human`：人間のラベルが、データを作った要因と重ならないとき
- `geometry`：β と、復元の誤差、使われている軸の数、復号器のヤコビ行列の最小特異値（潜在空間の定規）

## 資料

📄 [beta_vae_naming_axes_JA.pdf](./beta_vae_naming_axes_JA.pdf)（日本語、22ページ。Qiitaの記事「β を大きくすると、潜在空間の軸に意味は宿るのか？ ── 少しのラベルで β-VAE の軸に人間の言葉の名前を付ける実験」を、画像を入れてPDFにしたもの。記事は https://qiita.com/etale_cohomology/items/25f9846dc25c76934cf1 ）

## 実行方法

    pip install -r code/requirements.txt
    python code/gi_beta_vae_labels_jax.py            # すべての実験（CPU で約7分）
    python code/gi_beta_vae_labels_jax.py geometry   # 1つの実験だけ

数値はすべて架空のデータでの結果です。考え方を確かめるための教材です。

## 著者

Étale Cohomology

## ライセンス

License: Creative Commons Attribution 4.0 International (CC BY 4.0)
