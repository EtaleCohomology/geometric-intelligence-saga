# Image Credits — 「持ちこたえる多様体」

本作品「持ちこたえる多様体」（コーダ「丸の中の濃淡」を含む）に含まれる画像（計81点）の作り方を、透明に開示する。

## 画像生成AIで生成した画像（55点）

Google Gemini により、Étale Cohomology の指示のもとで生成した。

- キャラクター肖像：8点
  - メリディアン・ジオメトリック・インテリジェンス社：リーム・ストリーム、倉田教授、リン、カイト、ユキ、ソフィア・メルカトル、橘 龍司
  - 外部の協力者：長谷部 健
- 表紙と場面の挿絵・概念図：43点
- コーダ「丸の中の濃淡」の場面：4点（cr_ex01、cr_ex02、cr_ex03、cr_ex05）

すべての登場人物は架空の存在であり、実在の人物との類似は偶然である。概念図の中の図形や曲線の形は模式的なもので、実際の計算の値ではない。

## Python（Pillow）で描いた図（16点）

数や位置や文字を正確に描く必要がある図は、Python の画像処理ライブラリ Pillow で描いた。数値は、物語の中の架空の数値か、説明のために作った架空のデータである。

- cr_02b_two_circles.jpg：GI 理論の丸と、サイバーレジリエンスエンジニアリングの丸（画像生成AIの図を Pillow で描き直したもの）
- cr_02d_scope_and_price_circles.jpg：お客様との最初の面談で使う比較図
- cr_04c_functions_vs_goals.jpg：６つの機能と４つの目標
- cr_04d_csf_and_sp800160_meet.jpg：サイバーセキュリティフレームワーク 2.0 と SP 800-160 第２巻の出会う場所
- cr_06c_menger_log_paths.jpg：記録の通り道とメンガーの定理
- cr_06d_percolation.jpg：パーコレーション
- cr_06e_hubs.jpg：線の多い点
- cr_06f_drum_spectrum.jpg：太鼓の響き方とラプラシアンの固有値
- cr_07a_silence_on_sheaf.jpg：層の上の沈黙
- cr_07c_zero_ambiguity.jpg：０の２つの意味
- cr_ex_slide1〜6：コーダ「丸の中の濃淡」の発表のスライド６枚

## Python（Matplotlib）で描いた図（10点）

計算の結果を示す図は、Python（Matplotlib）で描いた。描くコードは code/figures/ にある。

- cr_py01_silence_consistency_radius.jpg：沈黙と整合性の半径
- cr_py02_menger_paths.jpg：点を共有しない道の数
- cr_py03_fiedler_mincut.jpg：フィードラー値と最小カット
- cr_py04_percolation.jpg：でたらめな取り除きと、線の多い点からの取り除き
- cr_py05_stackelberg_inspection.jpg：点検の確率の配分
- cr_py06_pomdp_rebuild.jpg：作り直す時期のしきい値
- cr_py07_bayesnet_silence.jpg：原因の確からしさの更新
- cr_py08_kaplan_meier.jpg：戻るまでの時間の推定
- cr_py09_interdependent_cascade.jpg：頼り合う網の連鎖
- cr_py10_input_output.jpg：産業連関の波及

## 画像のファイル形式とメタデータ

公開にあたり、すべての画像を JPEG 形式にそろえ、撮影情報（EXIF）、XMP、コメント、画像の出どころの記録（C2PA）などの付加情報を取り除いた。
