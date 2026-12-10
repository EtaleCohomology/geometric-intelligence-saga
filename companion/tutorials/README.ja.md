[English](./README.md) | [日本語](./README.ja.md)

# チュートリアル

ジオメトリック・インテリジェンス(GI)理論を新規読者に紹介する教育資料。

## 目的

本ディレクトリのチュートリアルは、データサイエンス一般に親しみのある読者と、GI理論Volume 1・2で用いられる数学的機構との橋渡しをする入門資料である。
高校数学を前提とし、必要な微分幾何学の語彙(リーマン計量、Lie微分、測地線、最適制御)を、比喩、具体例、Python実装の断片を通じて構築する。

本チュートリアルはVolume 1・2の代替ではない。読者が本理論に取り組むための準備を整え、また概念をすばやく参照するためのリファレンスとしても機能する。

## 収録内容

はじめて読む方は、次の順番をお勧めします：
vae_to_socioeconomic_map/ → reading_current_position_shape/ → gi_theory_introduction_JA.pdf → gi_metrics_and_manifolds_overview_JA.pdf → gi_practice_materials/ → deciding_how_to_move/ → building_map_from_real_data/ → kgi_kpi_and_existing_metrics/ → labels_give_meaning_to_vae/ → expert_coordinates_and_data_map/ → fisher_metric_on_expert_coordinates/ → beta_vae_naming_axes/ → strategic_manifold_math_checks/

周辺の研究分野の全体像は、geometric_data_science_structure/ を参照。

### `vae_to_socioeconomic_map/`

**VAEの潜在空間を「社会経済分析の地図」に変えるには？ ―― リーマン計量を導入するための3つの条件**

Qiitaの連載「ジオメトリック・インテリジェンス」の第1回の記事（2026年3月10日公開、2026年11月1日全面改訂）。

以下を扱う:

- VAEの仕組みと、潜在空間が確率分布として作られる理由（β-VAEとディスエンタングルメントを含む）
- 社会経済データの潜在空間を、そのまま「地図」として使えない理由
- 潜在空間にリーマン計量（定規）を当ててよいかを確かめる3つの条件と、なめらかさ
- 業界・政策領域ごとのデータの制約と、条件を満たすための試行錯誤（架空のケーススタディより）

日本語のみ（現時点）。約27ページ。本ディレクトリの最初に読む資料として推奨する。

### `reading_current_position_shape/`

**社会経済の地図で「いま立っている場所」のかたちを読む ―― 曲率とモース理論で、地形の「崖」と「峠」を見つける**

Qiitaの連載「ジオメトリック・インテリジェンス」の第2回の記事（2026年11月5日公開）。

以下を扱う:

- リーマン計量で測る本当の近さと、スカラー曲率の符号の読み方
- モース理論：谷底・峠・山頂、退化した臨界点、転換点（回復の遅れの早期警戒の指標を含む）
- パーシステント・ホモロジー、Mapper、層と、広く使われている分析手法（UMAP、クラスタリング、異常検知、VaR）との違い
- TDA と GI理論の違い
- 答えが分かっている形で、3つの条件、曲率、臨界点を確かめるPythonのコード（JAX）

日本語のみ（現時点）。約50ページ、コード付き。本ディレクトリで2番目に読む資料として推奨する。
### `deciding_how_to_move/`

**社会経済の地図の上で「どう動くか」を決める**

Qiitaの連載「ジオメトリック・インテリジェンス」の第3回の記事のコード。

以下を扱う:

- 条件に合格した地図の上で、最も無理のない道筋（測地線）を選ぶ方法
- 施策の順番の効果（Lie括弧）
- 施策を流れへの介入として扱う方法（Neural ODE、最適制御）と、道筋の確からしさの確かめ方
- 丘のある地形の測地線、縦列駐車のLie括弧、Neural ODEで流れと地形の骨組みを学び直す、3つの実験のPythonのコード（JAX）

日本語のみ（現時点）。コード付き。

### `building_map_from_real_data/`

**本物の社会経済データから「地図」を作るまでの道のり**

Qiitaの連載「ジオメトリック・インテリジェンス」の第4回の記事のコード。

以下を扱う:

- 地図に入れるデータを、分析の問いから逆算して選ぶ考え方
- 実データの問題（名寄せ、粒度、単位、欠測、外れ値、更新の遅れと改定、構造の変化、外に出せないデータ）と手当て
- 3つの条件のどれに落ちたかで、原因の見当をつけて直す方法
- 答えが分かっている形を、わざと乱れたデータに変え、前処理の違いが3つの条件をどう変えるかを確かめるPythonのコード（JAX）

日本語のみ（現時点）。コード付き。

### `kgi_kpi_and_existing_metrics/`

**速度計と地形 ── 地図から得た経営インテリジェンスと、既存の指標を並べて読む**

Qiitaの連載「Geometric Intelligence論への招待」の第5回の記事のコード。

以下を扱う:

- 既存の指標（VaR、期待ショートフォール、KRI）と、地図から得た経営インテリジェンス（崖までの近さ）を、架空のデータで並べて読む
- 「早く気づける」かの確かめ（当たり・見逃し・空振り・先行期間。学習に使っていない期間で評価）
- 架空の会社「エタール重工株式会社」の、経営会議の1枚の数値
- 記事の図を描くコード

日本語のみ（現時点）。コード付き。

### `gi_theory_introduction_JA.pdf`

**高校数学既修者向けGI理論入門**

自己完結型の入門資料。以下を扱う:

- 第1章: VAE、pullback計量、可微分多様体の構成
- 第2章: GI理論が経営者・政策決定者に提供する10の具体的な気づき
- 第3章: 物理・化学・工学がこの数学を100年間使ってきた事実
- 第4章: なぜ社会経済データではこのアプローチが今まで利用できなかったか
- 第5章: 代替となる数学的枠組み(情報幾何学、最適輸送、拡散幾何学、ニューラルODE、GPLVM)
- 第6章: PyTorch、torchdiffeq、pydiffmap、POT等を用いたPython実装例

日本語のみ(現時点)。約48ページ。

### `gi_metrics_and_manifolds_overview_JA.pdf`

**GI理論の産業適用で関係する可能性が高い、複数の計量概念・多様体概念の全体像の整理**

研修教育用の並列解説書。高校数学レベルの読者向けの「基礎編」と、学部レベルの読者向けの「発展編」を並べて解説する。以下を扱う:

- 第1章: 多様体と地図（可微分構造、GI理論で要求される滑らかさ、接空間）
- 第2章: リーマン計量とその一般化（引き戻し計量、正定値性とフルランク条件、接続と曲率）
- 第3章: フィンスラー計量とランダー計量（風のある空間の距離、ツェルメロの航法問題）
- 第4章: H¹コホモロジー（穴と経路、ジグザグ・パーシステンス）
- 第5章: 測地線の数学
- 第6章: 最適制御（ハミルトニアン、随伴変数、ポントリャーギンの最大原理）
- 第7章: シリーズで使われる他の幾何（シンプレクティック幾何、ワイル幾何、情報幾何学、双曲幾何、Sub-Riemannian幾何、最適輸送理論）

日本語のみ（現時点）。約31ページ。

### `gi_practice_materials/`

**GI理論 実践教材（4本）**

ケーススタディ・ノベル（業界別、政策領域別）を素材に、データから多様体を作り（品質チェックリスト）、その上で分析し、パイプラインの正しさを関係者に示すまでの流れを、作品を横断して整理した教材。品質チェックリストの教材（簡略版・詳細版）、完成した多様体の上での分析の教材、説明責任の教材の4本を収録する。

日本語のみ（現時点）。各教材の内容は、フォルダ内のREADMEを参照。

### `labels_give_meaning_to_vae/`

**ラベルで VAE の潜在空間に意味を与える ── 半教師つき・条件つき VAE の代表的な4本の論文**

Qiitaの記事（公開済み。https://qiita.com/etale_cohomology/items/9ed6f64695c65ccfcc80 ）のコード。

以下を扱う:

- ラベルを使わずに学習した潜在空間の軸に、ふつう意味がない理由（Locatelloほか、2019年）
- 少しのラベルで軸に意味を与える代表的な論文（半教師つきVAE、潜在制約、条件つき部分空間VAE、回帰のためのVAE）と、意味の方向
- ラベルの数を変えたときの、情報量と並びの比較。同時に学習する方法と、後から条件づける方法の比較
- 架空のデータで確かめるPythonのコード（JAX）

日本語のみ（現時点）。コード付き。

### `expert_coordinates_and_data_map/`

**【GI理論 番外編】専門家の座標と、データの地図をつなぐ ── Gluzman 氏の戦略多様体を、ジオメトリック・インテリジェンスに取り込む**

Qiitaの記事（2026年12月10日公開。https://qiita.com/etale_cohomology/items/6f67607e5dd66ffcb326 ）のコード。

以下を扱う:

- 人間の専門家が意味を決めた座標（Gluzman 氏の Strategic Manifold の4つの軸）を、VAEで作ったデータの地図につなぐ2つの方法
- 専門家の座標の上の引き戻し計量（定規）、最小特異値、測地線、曲率
- 少ない事例では写像を直線から始める理由、事例ごとの残りを持つ方法（方法２＋）、言葉の段階の座標
- 立方体の角の扱い（測る座標で見かけが変わること）
- Gluzman 氏の4つの軸の意味の、分野ごとの違いと、先行研究と後続研究の調査
- Gluzman 氏の安定と不安定の議論を GI理論に取り込む手順と、状態の境目までの距離の計算
- 架空のデータで確かめるPythonのコード（JAX）

日本語のみ（現時点）。コード付き。

記事のPDF（日本語、71ページ）：[expert_coordinates_and_data_map_JA.pdf](./expert_coordinates_and_data_map/expert_coordinates_and_data_map_JA.pdf)

### `fisher_metric_on_expert_coordinates/`

**【GI理論 番外編】Gluzman氏の定規（計量）のないStrategic Manifoldは、GI理論の経営環境多様体に組み込めるか？ ── フィッシャー計量で人間の専門家の座標を測る**

Qiitaの記事（2026年11月16日公開。https://qiita.com/etale_cohomology/items/7c083c3021b0b826c892 ）のコード。

以下を扱う:

- 専門家の座標の上の、2つの定規（データの動きで測る引き戻し計量と、結果の確率で測るフィッシャー計量）
- 結果が1つの二値だけなら、フィッシャー計量は1つの方向にしか長さを測れないこと（階数が1）
- 2つの定規が食い違う向きを、データの地図が見落としている向きとして読む方法
- 安定性の式 Σ の形を、入れ子のモデルの比較（尤度比検定）で確かめる方法
- 架空のデータで確かめるPythonのコード（JAX）

日本語のみ（現時点）。コード付き。

記事のPDF（日本語、99ページ）：[fisher_metric_on_expert_coordinates_JA.pdf](./fisher_metric_on_expert_coordinates/fisher_metric_on_expert_coordinates_JA.pdf)

### `beta_vae_naming_axes/`

**β を大きくすると、潜在空間の軸に意味は宿るのか？ ── 少しのラベルで β-VAE の軸に人間の言葉の名前を付ける実験**

Qiitaの記事（公開済み。https://qiita.com/etale_cohomology/items/25f9846dc25c76934cf1 ）のコード。

以下を扱う:

- ラベルを使わずに β を変えたときの、情報量と軸の並びの比較
- 20個のラベルで、β-VAE の軸に後から名前を付ける方法と、ラベルを学習に入れる方法（半教師つき）
- 人間のラベルが、データを生んだ要因と一致しないとき
- β と、再構成の誤差、使われる軸の数、デコーダのヤコビ行列の最小特異値（潜在空間の定規）の関係
- 架空のデータで確かめるPythonのコード（JAX）

日本語のみ（現時点）。コード付き。

記事のPDF（日本語、22ページ）：[beta_vae_naming_axes_JA.pdf](./beta_vae_naming_axes/beta_vae_naming_axes_JA.pdf)

### `strategic_manifold_math_checks/`

**Gluzman氏の Strategic Manifold は、数学の多様体と言えるか？ ── 経営環境多様体の道具で、論考12本の式と数値を確かめる**

Qiitaの記事（公開済み。https://qiita.com/etale_cohomology/items/8aacdc88da220b502ab9 ）のコード。

以下を扱う:

- 安定性の式の指数の項 e^(1−K) の幅と、式の K への反応
- Gluzman 氏の論考の値を、論考の式で計算し直す方法
- 整数の階数と、特異値・実効的な階数。共有された現実の指標 ρ の正規化
- 同じヤコビ行列の2つの使い方（平衡点の安定性と、定規 JᵀJ）
- Pythonのコード（JAX）

日本語のみ（現時点）。コード付き。

記事のPDF（日本語、59ページ）：[strategic_manifold_math_checks_JA.pdf](./strategic_manifold_math_checks/strategic_manifold_math_checks_JA.pdf)

### `geometric_data_science_structure/`

**Geometric Data Science の構造論 ─ 9 領域・相互作用・未解決問題**

Qiitaの記事（公開済み。https://qiita.com/etale_cohomology/items/d6c0d9b38e05ba1251d8 ）のPDF。

以下を扱う:

- Geometric Data Science の9つの研究領域を、4つの観点（空間構造、対称性、関係構造、学習力学）で分けたもの
- 領域ごとの短いコード例
- 領域どうしの相互作用の図と、領域ごとの未解決問題

日本語のみ（現時点）。約25ページ。GI理論の周りの研究分野の全体像を知る資料として使える。

記事のPDF（日本語、25ページ）：[geometric_data_science_structure_JA.pdf](./geometric_data_science_structure/geometric_data_science_structure_JA.pdf)

## ライセンス

CC BY 4.0。

## 連絡先

etalecohomology2026@proton.me

