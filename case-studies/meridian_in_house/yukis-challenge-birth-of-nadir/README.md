# 社内・自主研究編 — ひとりで立つ三週間

**── ユキの階層多様体（Yuki's Challenge: Birth of Nadir）**

ジオメトリック・インテリジェンス ケーススタディ・ノベル

## あらすじ

2039年の夏、ロンドン。メリディアン・ジオメトリック・インテリジェンス社の先輩のリンとカイトが、３週間の出張で留守にする。そのあいだ、若手アナリストのユキは、東京の研修で学んだ財務の計画（FP&A）とリスクの管理（ERM）の連携に、経営環境多様体を組み込む新しい仕組みをひとりで考えて提案する。

最初の提案では、CEO のリーム・ストリーム、シニアアドバイザーの倉田教授、主席科学顧問のリルル先生の問いに、ほとんど答えられない。「誰のどの判断が変わるの？」。それでもユキは、問いを書き写し、１人ずつ相談し、同僚のジュリアン・フェネリーと指摘し合いながら、案を組み直していく。

その先で、経営環境多様体を「上の多様体」と「リスク間の相互関係の網の目」の２階層に分ける理論が生まれ、Scrum チーム Nadir が誕生する。

本書は、『ジオメトリック・インテリジェンス』理論（第1巻・第2巻）を企業や政府機関で経営施策や政策の立案に役立てるための使用方法を、ケース・スタディ・ストーリー形式で示すことを目的とする。

ケース・スタディ・ストーリー中に登場する数学とデータ処理・データ解析技術・人工知能技術は、すべて実在するものである。なお、ケース・スタディのストーリー展開は架空の物語であり、登場する人物・組織も架空の存在である。物語の現在は 2039年だが、制度と数字は、2026年12月の時点の調べにもとづいて書いた。

## 想定読者

- 企業の FP&A（財務の計画と分析）と ERM（全社的リスク管理）の担当者、CFO と CRO
- データサイエンティスト・機械学習エンジニア
- 層、グラフの数学、因果推論をデータ解析に応用したい研究者と学生
- 若手のアナリストと、若手に仕事を任せる管理職

## 登場する数学と手法

階層ベイズモデルと引き寄せ（縮小推定）、99.5% VaR と期待ショートフォール、セル層（cellular sheaf）と層のラプラシアン、制限写像の学習、予測の調整（forecast reconciliation、OLS と MinT）と、その幾何の見方（斜めの射影）、多様体の上の混合効果モデル、同業他社の事業部による引き寄せと過去の検証、CFO と CRO の表のあいだの新しい欄、「戻らない日数」と連続超過の確率、てこ比（leverage）、パールの因果の梯子（観察、介入、反実仮想）、不変性の仮定、CD-NOD と KCI 検定、ICP、IRM、ルーカス批判、因果の深層生成モデル（Deep SCM、CITRIS、CEVAE ほか）、グルツマンの４つの軸と RAROC、確からしさの言葉（ICD 203）

## ファイル構成

| ファイル | 内容 |
|---------|------|
| ja/00_story_main.pdf | 本編（200ページ） |
| ja/01_casestudy_GI_theory_mapping.pdf | 補助文書01：本編の場面と、GI 理論の対応 |
| ja/02_mathematics.pdf | 補助文書02：本編で使われた数学の解説 |
| ja/03_python_scripts.pdf | 補助文書03：計算を再現するコード11本の全文と実行の結果 |
| ja/04_domain_knowledge.pdf | 補助文書04：分野の知識。企業の運用、論文、先行研究、出典 |
| ja/05_character_growth.pdf | 補助文書05：メリディアン社の登場人物の成長 |
| ja/06_character_relationships.pdf | 補助文書06：人物相関図と、物語の中の日付 |
| ja/07_related_stories.pdf | 補助文書07：公開済みのほかのケーススタディ・ストーリーとの関係 |
| code/ | 計算のコード（11本） |
| code/requirements.txt | 必要なライブラリ |
| images/characters/ | 登場人物の肖像画（11点）。[一覧](images/characters/README.md) |
| images/scenes/ | 表紙と裏表紙、場面の挿絵、概念図（63点）。[一覧](images/scenes/README.md) |

## コードの実行

    pip install -r code/requirements.txt
    cd code
    python yk_py01_hierarchical_shrinkage.py

ほかのコードも、同じように実行する。各コードは、本編の数値を計算し直して表示する。計算に使う数値は、物語の中の架空の数値か、説明のために作った架空のデータである。

## 画像について

肖像画、場面の画像、概念図は、画像生成AIにより生成されたものである。詳細は [IMAGE_CREDITS.md](IMAGE_CREDITS.md) を参照。画像の一覧は、[すべての画像](images/README.md)、[登場人物](images/characters/README.md)、[場面と概念図](images/scenes/README.md) のページで見られる。

## 関連作品

- 社内・自主研究編「十一の点検」: [../eleven-checks/](../eleven-checks/)
- 社内・自主研究編「中華麺の多様体」: [../ramen-manifold/](../ramen-manifold/)
- 社内・自主研究編「持ちこたえる多様体」: [../withstanding-manifold/](../withstanding-manifold/)
- 政府編「Eight Eyes の接続」: [../../government/eight-eyes-connection/](../../government/eight-eyes-connection/)
- ジオメトリック・インテリジェンス Vol.1: [theory/Vol1/](../../../theory/Vol1/)
- ジオメトリック・インテリジェンス Vol.2: [theory/Vol2/](../../../theory/Vol2/)

## ライセンス

License: Creative Commons Attribution 4.0 International (CC BY 4.0)

## 著者

Étale Cohomology
