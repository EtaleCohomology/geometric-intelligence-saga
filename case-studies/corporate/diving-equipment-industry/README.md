# ダイビング機器業界編 — 濁った帰り道

**── 六つの窓で、地図は誰の判断を変えるのか（The Silted Way Back）──**

ジオメトリック・インテリジェンス ケーススタディ・ノベル

## あらすじ

2040年７月、ロンドン。ユキが２週間の休暇を取っているあいだに、リン・カイト・ジュリアン・アルジュンの４人は名古屋のダイブコンピューターの会社「潮見マリン」の仕事を、自分たちで取ってくる。身元の確認・制裁の名簿の照合・暴力団排除条例・稟議書・利益相反の確認。リームは、最後に契約書に署名するだけだった。

休暇から戻ったユキは、自分の２階層アーキテクチャの部分を無償の試験運用にすると提案する。「まだ検証していない手法に、値札は付けられません」。名古屋大学の泉谷さんが話してくれた、水中の音・深さと色・洞窟の行きと帰りの３つの話から、４人は５つの案を作る。流れのある経営環境の地図・一度出た市場に戻る２つの境目・自分が巻き上げた砂・うわさの出どころ・報告が上がるたびに消える赤。

分析を１つ終えるたびに、ユキは潮見社長に、判断が変わったかどうかを聞いて記録する。やがて、うわさは売上を下げた原因ではなく、冷たい水の中で実際に起きていた不具合の知らせだったことが分かる。そしてその先に、消されていた検査の記録があった。

本書は、『ジオメトリック・インテリジェンス』理論（第1巻・第2巻）を企業や政府機関で経営施策や政策の立案に役立てるための使用方法を、ケース・スタディ・ストーリー形式で示すことを目的とする。

ケース・スタディ・ストーリー中に登場する数学とデータ処理・データ解析技術は、すべて実在するものである。なお、ケース・スタディのストーリー展開は架空の物語であり、登場する人物・組織も架空の存在である。

## 想定読者

- データサイエンティスト・機械学習エンジニア・BI エンジニア
- 分析の結果を、お客様の判断に届く形で報告する人と、その報告を読む人
- 因果推論・最適制御・リアルオプション・ネットワーク上の拡散・セルラー層に関心のある人
- 新しいお客様の身元の確認・制裁の照合・GRC・製品安全の実務に関心のある人

## 登場する数学と手法

確からしさと確信度（ICD 203）、編集距離と株のつながりのグラフ、ランダース型の計量とツェルメロの航行問題、ポントリャーギンの最大原理と最適制御、ディキシットの参入と撤退（価値の一致と滑らかな接続）、リアルオプションとヒステリシス、自由境界問題、交絡と裏口の道、因果探索、一時的な影響と恒久的な影響、時刻ごとの計量の族と三角不等式、均衡多様体の折れ目とゾンネンシャイン＝マンテル＝ドブリューの定理、多様体の特異点と写像の特異点論、引き戻し計量、マルコフ性と状態の拡張、座屈・分岐・極限点（コイター）、拡散の出どころの推定（PTV の推定法）、データ処理不等式と不良設定問題、セルラー層と層ラプラシアン、ホロノミー、接続ラプラシアンと平行移動、Gluzman さんの安定指標、反実仮想の３つの手順とストリング図、バナッハの不動点定理、自己励起点過程と分岐比、極値理論、有向グラフの上の層、新聞売り子問題、依存型と定理証明（Haskell・Idris・Agda・Lean・Rocq）、関手的データ移行、WSJF

## ファイル構成

| ファイル | 内容 |
|---------|------|
| ja/00_story_main_reduced_image_quality.pdf | 本編（１つのファイル。画像の画質を少し下げたもの） |
| ja/00_story_main_full_quality_part1_prologue_to_ch06.pdf | 本編の前半（まえがき・登場人物・序章〜第6章。元の画質のまま） |
| ja/00_story_main_full_quality_part2_ch07_to_epilogue.pdf | 本編の後半（第7章〜終章。元の画質のまま） |
| ja/01_casestudy_GI_theory_mapping.pdf | 補助文書01：本編の場面と GI 理論の対応。５つの案と６つの窓 |
| ja/02_mathematics.pdf | 補助文書02：本編で使われた数学の解説と計算の例 |
| ja/03_python_scripts.pdf | 補助文書03：計算を再現するコードの全文と実行の結果 |
| ja/04_domain_knowledge.pdf | 補助文書04：身元の確認と制裁の照合／暴力団排除条例／ダイブコンピューターとダイビングの安全／製品事故の報告と自主回収／英国の付加価値税と高級品の規制／英国の保安の審査／スクラム／アルゴ座／酒蔵 |
| ja/05_character_growth.pdf | 補助文書05：登場人物の成長 |
| ja/06_character_relationships.pdf | 補助文書06：人物相関図と、物語の中の日付 |
| ja/07_related_stories.pdf | 補助文書07：公開済みのほかのケーススタディ・ストーリーとの関係 |
| code/ | 計算のコード（10本） |
| code/requirements.txt | 必要なライブラリ |
| images/characters/ | 登場人物の肖像画（19点）。[一覧](images/characters/README.md) |
| images/scenes/ | 表紙・場面の挿絵・概念図（157点）。[一覧](images/scenes/README.md) |

### 本編の PDF が３つある理由

本編は、元の画質のままでは約33MB あり、GitHub の画面からアップロードできる１ファイルの大きさ（25MB）を超えます。そのため、次の３つのファイルを置いています。中身の文章は、どれも同じです。

| ファイル | 中身 | こんなときに |
|:--|:--|:--|
| 00_story_main_reduced_image_quality.pdf | 本編の全339ページを、１つのファイルにしたもの。画像の縦と横の画素の数は変えず、JPEG の画質だけを、人の目ではほとんど分からない程度に下げた（約25.5MB） | 本編を１つのファイルで読みたいとき |
| 00_story_main_full_quality_part1_prologue_to_ch06.pdf | 元の画質のまま、表紙から第6章の終わりまで（1〜180ページ） | 挿絵を元の画質で見たいとき |
| 00_story_main_full_quality_part2_ch07_to_epilogue.pdf | 元の画質のまま、第7章から終章まで（181〜339ページ） | 同上 |

## コードの実行

    pip install -r code/requirements.txt
    cd code
    python nk_py02_synthetic_causal.py

ほかのコードも、同じように実行する。データは、答えを先に決めて作った架空のデータか、説明のための数である。nk_py01_randers_zermelo.py は、CPU で20秒ほどかかる。

## 画像について

肖像画と場面の画像は、画像生成AIにより生成されたものである。詳細は [IMAGE_CREDITS.md](IMAGE_CREDITS.md) を参照。画像の一覧は、[すべての画像](images/README.md)、[登場人物](images/characters/README.md)、[場面](images/scenes/README.md) のページで見られる。

## 関連作品

- 社内・自主研究編「濁った帰り道」（ディオスクロイの試験運用の記録として、同じ作品を置いています）: [../../meridian_in_house/the-silted-way-back/](../../meridian_in_house/the-silted-way-back/)
- 社内・自主研究編「四人で引く線」: [../../meridian_in_house/four-draw-the-line/](../../meridian_in_house/four-draw-the-line/)
- 社内・自主研究編「ひとりで立つ三週間」: [../../meridian_in_house/yukis-challenge-birth-of-nadir/](../../meridian_in_house/yukis-challenge-birth-of-nadir/)
- 社内・自主研究編「量化子の消去」: [../../meridian_in_house/quantifier-elimination/](../../meridian_in_house/quantifier-elimination/)
- 社内・自主研究編「メリディアン社への来訪者」: [../../meridian_in_house/visitor-to-meridian/](../../meridian_in_house/visitor-to-meridian/)
- 社内・自主研究編「遠回りの一か月」: [../../meridian_in_house/the-long-way-round/](../../meridian_in_house/the-long-way-round/)
- 社内・自主研究編「分水嶺上の経営判断」: [../../meridian_in_house/decisions-on-the-watershed/](../../meridian_in_house/decisions-on-the-watershed/)
- ジオメトリック・インテリジェンス Vol.1: [theory/Vol1/](../../../theory/Vol1/)
- ジオメトリック・インテリジェンス Vol.2: [theory/Vol2/](../../../theory/Vol2/)

## ライセンス

License: Creative Commons Attribution 4.0 International (CC BY 4.0)

## 著者

Étale Cohomology
