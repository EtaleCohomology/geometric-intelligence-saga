# 社内編（東京研修） — 遠回りの一か月

**── The Long Way Round**

ジオメトリック・インテリジェンス ケーススタディ・ノベル

## あらすじ

2039年５月の終わりから６月の半ばまで、メリディアン・ジオメトリック・インテリジェンス社のユキとカイトは、東京都港区三田の研修の会社で、ERM（全社的リスク管理）と FP&A（財務計画と分析）の連携を学ぶ。会社が抱えるリスクの数字が変わったら、その日のうちに財務の見通しに反映させ、経営の舵を切り直す。そのために、組織と、基幹システムと、現場の仕事の順番をどうつなぐか。

ユキは、組織の設計と、部署のあいだの連携と、人の観察を学ぶ。カイトは、２つの基幹システムをつなぐ方法を学び、「型の検査は通るのに、数字が合わない」という現場の困りごとに出会う。

カイトは、入社してから初めて、隣の席にリンがいない暮らしを続ける。朝、目を覚ますたびに覚える「なにかが欠けた感じ」。その正体に気づくまでの１か月が、本作のもう１つの筋である。題名の「遠回り」は、地図の上の測地線の言葉から取った。

本書は、『ジオメトリック・インテリジェンス』理論（第1巻・第2巻）を企業や政府機関で経営施策や政策の立案に役立てるための使用方法を、ケース・スタディ・ストーリー形式で示すことを目的とする。

ケース・スタディ・ストーリー中に登場する数学とデータ処理・データ解析技術・人工知能技術は、すべて実在するものである。なお、ケース・スタディのストーリー展開は架空の物語であり、登場する人物・組織も架空の存在である。物語の現在は 2039年だが、制度と数字は、2026年12月の時点の調べにもとづいて書いた。

## 想定読者

- 企業の FP&A と ERM の担当者、CFO と CRO
- 経営企画、内部監査、リスク管理の部署の方
- 基幹システムをつなぐエンジニア、BI エンジニア、スクラムチームのプロダクトオーナー
- 若手の社員を研修に送り出す管理職

## 登場する考え方と手法

CRO と CFO の常設の場、反映日数と WSJF、IRR と NPV、リスク考慮後収益率（RAROC）と経済資本、資本の２つの意味（量とコスト）、リスクアペタイトと KRI、P10・P50・P90 の予算とドライバー、ローリング予測、型の検査と依存型、一周の点検（離散的なホロノミー）とセルラー層、VaR とその限界、ストレステストとリバース・ストレステスト、キャッシュフロー・アット・リスク、２つの基幹システムをつなぐ４つの方法、SIEM と３つの見張り、報告・連絡・相談、心理的安全性、財務３表の依存関係のグラフ（DAG）、曲がった地形の上でリスク考慮後収益率の分母を測る考え方、測地線

## ファイル構成

| ファイル | 内容 |
|---------|------|
| ja/00_story_main.pdf | 本編（153ページ） |
| ja/01_casestudy_GI_theory_mapping.pdf | 補助文書01：本編の場面と、GI 理論の対応 |
| ja/02_mathematics.pdf | 補助文書02：本編で使われた数と考え方の解説 |
| ja/03_python_scripts.pdf | 補助文書03：計算を再現するコード10本の全文と実行の結果 |
| ja/04_domain_knowledge.pdf | 補助文書04：分野の知識。制度、歴史、研修の教材の記事、出典 |
| ja/05_character_growth.pdf | 補助文書05：登場人物の成長 |
| ja/06_character_relationships.pdf | 補助文書06：人物相関図と、物語の中の日付 |
| ja/07_related_stories.pdf | 補助文書07：公開済みのほかのケーススタディ・ストーリーとの関係 |
| code/ | 計算のコード（10本） |
| code/requirements.txt | 必要なライブラリ |
| images/characters/ | 登場人物の肖像画（12点）。[一覧](images/characters/README.md) |
| images/scenes/ | 表紙、場面の挿絵、概念図（68点）。[一覧](images/scenes/README.md) |

## コードの実行

    pip install -r code/requirements.txt
    cd code
    python ta_py01_irr_npv.py

ほかのコードも、同じように実行する。各コードは、本編の数値を計算し直して表示する。計算に使う数値は、物語の中の架空の数値か、説明のために作った架空のデータである。

## 画像について

肖像画、場面の画像、概念図は、画像生成AIにより生成されたものである。詳細は [IMAGE_CREDITS.md](IMAGE_CREDITS.md) を参照。画像の一覧は、[すべての画像](images/README.md)、[登場人物](images/characters/README.md)、[場面と概念図](images/scenes/README.md) のページで見られる。

## 関連作品

- 社内・自主研究編「メリディアン社への来訪者」: [../visitor-to-meridian/](../visitor-to-meridian/)
- 社内・自主研究編「ひとりで立つ三週間」: [../yukis-challenge-birth-of-nadir/](../yukis-challenge-birth-of-nadir/)
- 社内・自主研究編「中華麺の多様体」: [../ramen-manifold/](../ramen-manifold/)
- 政府編「Eight Eyes の接続」: [../../government/eight-eyes-connection/](../../government/eight-eyes-connection/)
- 人物の設定: [../../character-profiles/](../../character-profiles/)
- 人物の関係: [../../character-relationships/](../../character-relationships/)
- ジオメトリック・インテリジェンス Vol.1: [theory/Vol1/](../../../theory/Vol1/)
- ジオメトリック・インテリジェンス Vol.2: [theory/Vol2/](../../../theory/Vol2/)

## ライセンス

License: Creative Commons Attribution 4.0 International (CC BY 4.0)

## 著者

Étale Cohomology
