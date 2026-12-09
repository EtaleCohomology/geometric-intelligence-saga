[English](./README.md) | [日本語](./README.ja.md)

# Strategic Manifold を、数学の多様体として確かめる（GI理論）

Qiita の記事「Gluzman氏の Strategic Manifold は、数学の多様体と言えるか？ ── 経営環境多様体の道具で、論考12本の式と数値を確かめる」（https://qiita.com/etale_cohomology/items/8aacdc88da220b502ab9 ）のコードです。

次の4つの実験を行います。

- `exp_factor`：安定性の式の指数の項 e^(1−K) が、K が0〜1のとき1〜e にしか動かないこと。S の K への反応の内訳
- `recheck`：Gluzman 氏の論考の値を、論考の式で計算し直す（ガイア、Venezuela の論考の値、h の向き、ハンニバル型の近似）
- `rank_vs_sv`：雑音のある行列で、整数の階数はすぐに満階数に跳び、実効的な階数は少しずつ変わること。共有された現実の指標 ρ の正規化
- `two_uses`：同じヤコビ行列の2つの使い方（平衡点の安定性と、定規 JᵀJ）

## 資料

📄 [strategic_manifold_math_checks_JA.pdf](./strategic_manifold_math_checks_JA.pdf)（日本語、59ページ。Qiitaの記事「Gluzman氏の Strategic Manifold は、数学の多様体と言えるか？ ── 経営環境多様体の道具で、論考12本の式と数値を確かめる」を、画像を入れてPDFにしたもの。記事は https://qiita.com/etale_cohomology/items/8aacdc88da220b502ab9 ）

## 実行方法

    pip install -r code/requirements.txt
    python code/gi_manifold_checks_jax.py            # すべての実験
    python code/gi_manifold_checks_jax.py recheck    # 1つの実験だけ

`recheck` の中の Gluzman 氏の論考の値は、論考からの引用です。それ以外の数値は、すべて架空のものです。考え方を確かめるための教材です。

## 著者

Étale Cohomology

## ライセンス

License: Creative Commons Attribution 4.0 International (CC BY 4.0)
