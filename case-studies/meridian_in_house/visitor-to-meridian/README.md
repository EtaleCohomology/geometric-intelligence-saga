# 社内編 — メリディアン社への来訪者

**── 曲がった地図と、平らな物差し（Visitor to Meridian）**

ジオメトリック・インテリジェンス ケーススタディ・ノベル

## あらすじ

2039年４月、ロンドン。メリディアン・ジオメトリック・インテリジェンス社を、３日間、１人の来訪者が訪れる。アンナ・ヴァルギース。主席科学顧問のリルル先生のケンブリッジの同期で、保険数理の道へ進み、いまはロンドンと東京に事務所を持つコンサルティング会社を率いている。専門は、全社的リスク管理（ERM）と財務計画と分析（FP&A）を、組織と基幹システムの両方でつなぐことである。

リルル先生の「曲がった地図」（GI 理論）と、アンナの「平らな物差し」（金額で測るリスクと財務の指標）の、30年来の友好的な論争が、会議室で再び始まる。2008年の金融危機、リスクマトリックスの欠陥、表計算の１つのセルの誤り、LTCM と SVB。カイトは部署から部署への数字の「一周」を取り違え、リンは師の本の誤りを本人の前で正し、ビデオ会議の数学者の長谷部さんは、経済の均衡そのものが多様体になり、その折れ目で均衡が消えることを語る。

最終日、アナリストのユキは、幅を持った数字を経営会議でどう読み、どう決めるかの答えを、経営会議の画面と報告書の形で提案する。

本書は、『ジオメトリック・インテリジェンス』理論（第1巻・第2巻）を企業や政府機関で経営施策や政策の立案に役立てるための使用方法を、ケース・スタディ・ストーリー形式で示すことを目的とする。

ケース・スタディ・ストーリー中に登場する数学とデータ処理・データ解析技術・人工知能技術は、すべて実在するものである。なお、ケース・スタディのストーリー展開は架空の物語であり、登場する人物・組織も架空の存在である。物語の現在は 2039年だが、制度と数字は、2026年12月の時点の調べにもとづいて書いた。

## 想定読者

- 企業の FP&A（財務計画と分析）と ERM（全社的リスク管理）の担当者、CFO と CRO
- 経営会議に報告を出すアナリストと、報告を受けて判断する管理職
- アジャイル（Scrum）で仕事を進める組織のプロダクトオーナー
- データサイエンティスト・機械学習エンジニア
- 層、均衡多様体、予測の答え合わせの数学を実務に応用したい研究者と学生

## 登場する数学と手法

曲率と安定（測地線の近づき方と離れ方、断面曲率とスカラー曲率）、一周したときのずれ（離散的なホロノミー）と倍率の対数、セルラー層（cellular sheaf）と１次のコホモロジー、型の検査と依存型、メカニズムデザイン（誘因両立性、個人合理性、耐共謀性）と比較制度分析、均衡多様体と臨界の集合（ドブリュー、バラスコ、マス＝コレル）、折れ目と判別式、カタストロフ理論とその批判、臨界減速とその限界、ICD 203 の発生確率の言葉と確信度、区間スコア（interval score）、ブライアスコア（Brier score）と較正、WSJF と幅の伝わり方、DML、MC ドロップアウト、SHAP、リスクマトリックスの欠陥、VaR と期待ショートフォール、RAROC と経済資本、プロシクリカリティとカウンターシクリカル・バッファー、ストレステストとレジリエンス・エンジニアリング

## ファイル構成

| ファイル | 内容 |
|---------|------|
| ja/00_story_main.pdf | 本編（109ページ） |
| ja/01_casestudy_GI_theory_mapping.pdf | 補助文書01：本編の場面と、GI 理論の対応 |
| ja/02_mathematics.pdf | 補助文書02：本編で使われた数学の解説 |
| ja/03_python_scripts.pdf | 補助文書03：計算を再現するコード10本の全文と実行の結果 |
| ja/04_domain_knowledge.pdf | 補助文書04：分野の知識。実在の出来事、論文、制度、出典 |
| ja/05_character_growth.pdf | 補助文書05：メリディアン社の登場人物の成長 |
| ja/06_character_relationships.pdf | 補助文書06：人物相関図と、物語の中の日付 |
| ja/07_related_stories.pdf | 補助文書07：公開済みのほかのケーススタディ・ストーリーとの関係 |
| code/ | 計算のコード（10本） |
| code/requirements.txt | 必要なライブラリ |
| images/characters/ | 登場人物の肖像画（13点）。[一覧](images/characters/README.md) |
| images/scenes/ | 表紙、場面の挿絵、概念図（40点）。[一覧](images/scenes/README.md) |

## コードの実行

    pip install -r code/requirements.txt
    cd code
    python vs_py01_holonomy_log.py

ほかのコードも、同じように実行する。各コードは、本編の数値を計算し直して表示する。計算に使う数値は、物語の中の架空の数値か、説明のために作った架空のデータである。

## 画像について

肖像画、場面の画像、概念図は、画像生成AIにより生成されたものである。詳細は [IMAGE_CREDITS.md](IMAGE_CREDITS.md) を参照。画像の一覧は、[すべての画像](images/README.md)、[登場人物](images/characters/README.md)、[場面と概念図](images/scenes/README.md) のページで見られる。

## 関連作品

- 社内・自主研究編「ひとりで立つ三週間」: [../yukis-challenge-birth-of-nadir/](../yukis-challenge-birth-of-nadir/)
- 社内・自主研究編「持ちこたえる多様体」: [../withstanding-manifold/](../withstanding-manifold/)
- 政府編「敵の多様体」: [../../government/china-tianwang-dual-manifold/](../../government/china-tianwang-dual-manifold/)
- 政府編「Eight Eyes の接続」: [../../government/eight-eyes-connection/](../../government/eight-eyes-connection/)
- 企業編「光稜の巡回差」: [../../corporate/semiconductor-equipment-industry-2/](../../corporate/semiconductor-equipment-industry-2/)
- ジオメトリック・インテリジェンス Vol.1: [theory/Vol1/](../../../theory/Vol1/)
- ジオメトリック・インテリジェンス Vol.2: [theory/Vol2/](../../../theory/Vol2/)

## ライセンス

License: Creative Commons Attribution 4.0 International (CC BY 4.0)

## 著者

Étale Cohomology
