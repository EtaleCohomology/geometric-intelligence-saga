# 非営利組織編 — 二次元の影

**── 楕円曲線と、正直な暗号の地図**

ジオメトリック・インテリジェンス ケーススタディ・ノベル

## あらすじ

2041年1月、英国ブリストルの生体試料バンク、セヴァーン生命試料財団。外部監査の報告書の一行に、理事長のエリソン博士は顔色を変える。8年前に「量子計算機への耐性が、数学的に証明された」という触れ込みで導入した鍵交換の製品が、どの公開の標準にも入っていない。財団があずかる約30万人分のゲノムは、提供者だけでなく、その子や孫の情報でもある。

メリディアン・ジオメトリック・インテリジェンス社のリーム、リン、カイト、ユキは、財団のどこでどの暗号が使われているかを網の目として洗い出し、製品の外で古い方式のまま通信していた「忘れられた分析機器」を見つける。外部の数学顧問の長谷部は、契約と輸出管理の手続きを経て製品の仕様書を読み、その方式が、2022年に純粋な数学の定理によって一夜にして崩れた SIDH と同じ形であることに気づく。２つの楕円曲線を組にした２次元の形の上で、秘密の道が影のように浮かび上がったのだった。

メリディアン社は、暗号の数学そのものには GI 理論を当てはめない。網の目の数学で移行の順番を決め、「数論が保証すること、保証しないこと」の表を理事会に出す。表のいちばん下の「安全だと証明された、実用の暗号」の欄は、空のままだった。

本書は、『ジオメトリック・インテリジェンス』理論（第1巻・第2巻）を企業や政府機関で経営施策や政策の立案に役立てるための使用方法を、ケース・スタディ・ストーリー形式で示すことを目的とする。

ケース・スタディ・ストーリー中に登場する数学とデータ処理・データ解析技術・人工知能技術は、すべて実在するものである。なお、ケース・スタディのストーリー展開は架空の物語であり、登場する人物・組織も架空の存在である。セヴァーン生命試料財団とハルシオン・アイソジェニー社は架空の組織で、実在の機関が作中で架空の事業をすることはない。本作は、攻撃の手順と、攻撃のためのコードを書かない。

## 想定読者

- 量子計算機に備えた暗号の移行を担当する、情報セキュリティの責任者と技術者
- 研究機関、医療機関、財団などで、長期間守るべきデータをあずかる人
- 暗号製品の売り文句を、数学の言葉で読み解きたい人
- 数論と数論幾何学が、実社会のどこで使われ、どこで使えないかを知りたい学生と研究者
- 数学を使ったコンサルティングや分析の報告書を書く人、読む人

## 登場する数学と手法

数論と数論幾何学、種数（モーデルの定理、ファルティングスの定理、ハッセ＝ミンコフスキーの定理、ジーゲルの定理）、有限体、円の点の数と平方剰余、楕円曲線（定義、j 不変量、複素トーラス、余りの世界のなめらかさ）、L 関数（ディリクレの L 関数、楕円曲線の L 関数、バーチ＝スウィンナートン＝ダイアー予想）、エタール・コホモロジーとフロベニウス写像、ハッセの定理と余りの世界のリーマン予想（ヴェイユ、ドリーニュ）、ディフィー＝ヘルマンの鍵の共有と離散対数問題、楕円曲線の点の足し算、同種写像とヴェルーの公式、超特異楕円曲線の同種写像グラフ（ラマヌジャン・グラフ、スペクトル・ギャップ）、SIDH、アーベル曲面と分解（split）、Kani の定理と、Castryck と Decru、Maino ら、Robert の公開論文の結論、格子暗号（誤差つき学習問題）と Regev の結びつき、ハイブリッド、ML-KEM の素数 3329 と数論変換、モスカの不等式、媒介中心性と切断点、有向非巡回グラフとクリティカル・パス、準モンテカルロ法（ファン・デル・コルプト列、ハルトン列、ソボル列）、種数２の曲線のヤコビ多様体

## ファイル構成

| ファイル | 内容 |
|---------|------|
| ja/00_story_main.pdf | 本編（144ページ） |
| ja/01_casestudy_GI_theory_mapping.pdf | 補助文書01：本編の場面と、GI 理論・手引書の対応。GI 理論を使ったところと、使わなかったところ |
| ja/02_mathematics.pdf | 補助文書02：本編で使われた数学の解説 |
| ja/03_python_scripts.pdf | 補助文書03：計算を再現するコード11本の全文と実行の結果 |
| ja/04_domain_knowledge.pdf | 補助文書04：実務の知識。暗号の洗い出し、移行の優先順位、標準と期限、製品の「証明された」の読み方、英国の手続き、報告書の言葉 |
| ja/05_character_growth.pdf | 補助文書05：登場人物の成長 |
| code/figures/ | 計算と図のコード（11本）と、共通の設定 jpfont.py |
| code/requirements.txt | 必要なライブラリ |
| images/characters/ | 登場人物の肖像画（14点）。[一覧](images/characters/README.md) |
| images/scenes/ | 表紙と場面の挿絵（21点）。[一覧](images/scenes/README.md) |
| images/concepts/ | 本文の概念図（13点）。[一覧](images/concepts/README.md) |
| images/figures/ | Python で描いた計算の図（11点）。[一覧](images/figures/README.md) |

## コードの実行

    pip install -r code/requirements.txt
    cd code/figures
    python nj_py01_circle_points.py

ほかのコードも、同じように実行する。各コードは、本編の数値を assert 文で確認してから図を描く。第3章と第8章の網の目のコードは、本編の数値を使わず、同じ考え方を示すための架空の小さな網の目を使う。図の日本語は、Noto Sans CJK JP のフォントで描く。

## 画像について

肖像画と場面の画像、概念図の一部は、画像生成AIにより生成されたものである。概念図の多くと、計算の結果を示す図は、Python で描いたものである。詳細は [IMAGE_CREDITS.md](IMAGE_CREDITS.md) を参照。画像の一覧は、[すべての画像](images/README.md)、[登場人物](images/characters/README.md)、[場面](images/scenes/README.md)、[概念図](images/concepts/README.md)、[図](images/figures/README.md) のページで見られる。

## 参考文献（本編で取り上げた論文）

- Wouter Castryck, Thomas Decru, "An Efficient Key Recovery Attack on SIDH", EUROCRYPT 2023, LNCS 14008, pp. 423–447. https://doi.org/10.1007/978-3-031-30589-4_15 （ePrint 2022/975）
- Luciano Maino, Chloe Martindale, Lorenz Panny, Giacomo Pope, Benjamin Wesolowski, "A Direct Key Recovery Attack on SIDH", EUROCRYPT 2023, LNCS 14008, pp. 448–471. https://doi.org/10.1007/978-3-031-30589-4_16 （ePrint 2022/1026）
- Damien Robert, "Breaking SIDH in Polynomial Time", EUROCRYPT 2023, LNCS 14008, pp. 472–503. （ePrint 2022/1038）
- Ernst Kani, "The number of curves of genus two with elliptic differentials", Journal für die reine und angewandte Mathematik 485 (1997), pp. 93–122. https://eudml.org/doc/183547

## 関連作品

- 社内・自主研究編「十一の点検」: [../../meridian_in_house/eleven-checks/](../../meridian_in_house/eleven-checks/)
- 社内・自主研究編「中華麺の多様体」: [../../meridian_in_house/ramen-manifold/](../../meridian_in_house/ramen-manifold/)
- ジオメトリック・インテリジェンス Vol.1: [theory/Vol1/](../../../theory/Vol1/)
- ジオメトリック・インテリジェンス Vol.2: [theory/Vol2/](../../../theory/Vol2/)

## ライセンス

License: Creative Commons Attribution 4.0 International (CC BY 4.0)

## 著者

Étale Cohomology
