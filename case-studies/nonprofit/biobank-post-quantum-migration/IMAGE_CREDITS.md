# Image Credits — 「二次元の影」

本作品「二次元の影」に含まれる画像（計59点）の作り方を、透明に開示する。

## 画像生成AIで生成した画像（37点）

Google Gemini により、Étale Cohomology の指示のもとで生成した。

- キャラクター肖像：14点
  - メリディアン・ジオメトリック・インテリジェンス社：リーム・ストリーム、リルル先生、倉田教授、リン、カイト、ユキ、早瀬 千夏、橘 龍司、プリヤ・ナーヤル
  - 外部の協力者：長谷部 健
  - セヴァーン生命試料財団：マーガレット・エリソン博士、オーウェン・プライス、ヘレン・カー
  - ハルシオン・アイソジェニー社：ギャレス・ライル
- 表紙と場面の挿絵：21点
- 本文の概念図：2点（nj_04b_genus_and_theorems.jpg、nj_04c_prime_clocks.jpg）

すべての登場人物は架空の存在であり、実在の人物との類似は偶然である。場面の中の図、表、ホワイトボードの絵は模式的なもので、実際の計算の値ではない。

## Python で描いた本文の概念図（11点）

本文の概念図のうち11点は、式から計算した曲線、点、平行四辺形などを、Python（Pillow、OpenCV、Matplotlib）で描いた。背景の部屋の絵と、一部の図の下地には、画像生成AIで生成した画像を使った。「イメージ図」と書いた図（nj_07c_abelian_surface.jpg、nj_07d_split_answer_check.jpg）の中の２次元の形は、説明のための模式的な絵で、実際の形そのものではない。

- nj_04d_circle_secret.jpg、nj_04g_elliptic_curve_worlds.jpg、nj_04h_three_elliptic_curves.jpg、nj_04i_complex_tori.jpg、nj_04j_curves_over_F3.jpg、nj_04k_point_counts_bsd.jpg、nj_04m_phone_screen_text.jpg、nj_04n_shape_tools_vs_curve.jpg、nj_07b_torus_split.jpg、nj_07c_abelian_surface.jpg、nj_07d_split_answer_check.jpg

## Python（Matplotlib）で描いた計算の図（11点）

計算の結果を示す図は、Python（Matplotlib）で描いた。描くコードは code/figures/ にある。網の目の図（nj_py10）は、説明のために作った架空のデータである。

- nj_py01_circle_points.jpg：円の点の数と、素数を４で割った余り
- nj_py02_hasse_bound.jpg：ハッセの定理の範囲
- nj_py03_point_addition.jpg：５の時計の楕円曲線の点の足し算
- nj_py04_diffie_hellman.jpg：ディフィーとヘルマンの方法と離散対数
- nj_py05_three_curves.jpg：３つの楕円曲線の平行四辺形と j 不変量
- nj_py06_isogeny_mod11.jpg：11 の時計の、次数２の同種写像
- nj_py07_frobenius.jpg：フロベニウス写像の α と β
- nj_py08_ramanujan_graph.jpg：ラマヌジャン・グラフは、すぐに混ざる
- nj_py09_mlkem_3329.jpg：17 の累乗と 3329
- nj_py10_crypto_network.jpg：媒介中心性と切断点（架空の網の目）
- nj_py11_quasi_monte_carlo.jpg：ハルトン列と準モンテカルロ法

## メタデータ

すべての画像から、撮影情報、編集ソフトの情報、生成の来歴の情報などのメタデータを取り除いた。
