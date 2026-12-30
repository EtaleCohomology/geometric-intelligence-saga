# Geometric Intelligence Saga

**ジオメトリック・インテリジェンス（GI）理論の理論書・解説書・論文・ケーススタディ・ノベルを集めたリポジトリ**

[English summary](#english-summary)

## このリポジトリについて

ジオメトリック・インテリジェンス（Geometric Intelligence。GI）理論は、微分幾何学と多様体の数学を使って、企業の経営意思決定や政府機関の政策立案・政策判断を支える枠組みです。企業や政府機関を取り巻く経営環境や政策環境にまつわるデータから、なめらかに曲がった空間（可微分多様体に計量を入れたリーマン多様体）の形状を数学的に推定し、その上で、経営環境や政策環境を数理的に解析し、経営目標や政策目的を達成するために、制約条件のもとで最適と評価される施策を絞り込むための数理解析を行います。

具体的には、企業や政府機関を取り巻く経営環境や政策環境にまつわるデータを、変分オートエンコーダ（VAE）に入力し、VAEの潜在空間に計量（距離を定義するための物差し（尺度））を定義するために、VAEのデコーダから引き戻し計量を作ります。VAEの潜在空間に計量を与えることで、経営環境や政策環境を反映していると推定される可微分多様体上で、一般相対性理論などの物理学や工学で行われているのと同じ手法を使って、曲率・測地線・リー括弧・リー微分・最適制御・微分形式・ホッジ分解・テンソル代数の演算などを、計算します。

こうした計算を行うことで、企業や政府機関を取り巻く経営環境や政策環境に関する気づき（insights）を得て、取るべき経営施策・政策施策を絞り込むための施策効果シミュレーションを行ったり、同じ施策・政策の組み合わせ（政策パッケージ等）でも、どの施策・政策を先に実行するのか、施策の実行順序によって予想される施策効果・政策効果が変わる可能性が高いのか（リー括弧）、施策の効果がたどる道筋によって変わるのか（ホッジ分解）など、企業や政府機関の意思決定者が、経営判断や政策判断を行う上で、拠り所となりうるインテリジェンスを引き出すことが可能となります。

このリポジトリには、次のものを置いています。

- 理論の論文（第1巻・第2巻）
- 理論を実務で使うための解説書（Companion）
- 理論を社会科学と人文学に当てはめた論文
- 第3巻に向けた研究ノート
- 理論の使い方を物語の形で示すケーススタディ・ノベルと、その補助資料・コード・画像
- データ分析と可視化の研修教材

## フォルダの構成

| フォルダ | 中身 |
|:--|:--|
| [theory/](theory/) | GI 理論の論文。第1巻（数学的な基盤と GI のパイプライン）と第2巻（深層強化学習のためのリーマン多様体型 World Models）を、日本語と英語で収録 |
| [companion/](companion/) | 理論書の解説書（Companion）第1巻・第2巻（日本語）。データの準備から多様体の構成まで（第1巻）と、因果推論・不確かさ・説明可能性・検証・安全性への拡張（第2巻）。例題とチュートリアルも収録 |
| [papers/](papers/) | 応用論文。計量社会科学・アナール学派の感性の歴史・宗教音楽・歴史学の方法論に、GI 理論を当てはめたもの。日本語・英語・フランス語など複数の言語で収録 |
| [research/](research/) | 第3巻に向けた研究ノート。数学的な枠組みの比較、Python による試作、関連研究の調査。進行中の作業のため、予告なく更新する |
| [case-studies/](case-studies/) | GI ケーススタディ・ノベル。架空のコンサルティング会社「メリディアン・ジオメトリック・インテリジェンス社」が、企業・政府・非営利組織・個人の依頼に GI 理論で応える物語。作品ごとに、本編・補助資料・計算のコード・画像を収録 |
| [gallery/](gallery/) | ケーススタディの登場人物の画集。テーマ別の画集（PDF）と、登場人物ごとの肖像画 |
| [tools/](tools/) | データ分析と可視化の研修教材。Tableau による可視化から、Python による分析、多様体の上の計算へと順に学ぶ |
| [assets/](assets/) | メリディアン社と Scrum チーム Nadir のロゴ |
| [LICENSE](LICENSE) | ライセンス（CC BY 4.0） |

## ケーススタディ・ノベル

[case-studies/](case-studies/) の作品は、領域ごとにフォルダを分けています。

| フォルダ | 領域 |
|:--|:--|
| [corporate/](case-studies/corporate/) | 企業編（繊維・建設・半導体製造装置・ヘッジファンド・プライベート・エクイティなど） |
| [government/](case-studies/government/) | 政府編（日本の経済安全保障・英国の国家レジリエンス・８か国のインテリジェンス統合など） |
| [nonprofit/](case-studies/nonprofit/) | 非営利組織編 |
| [private-clients/](case-studies/private-clients/) | 個人・一族編 |
| [meridian_in_house/](case-studies/meridian_in_house/) | 社内・自主研究編。メリディアン社が自らの発意で取り組む物語 |
| [side-stories/](case-studies/side-stories/) | サイドストーリー（番外編） |
| [character-relationships/](case-studies/character-relationships/)・[character-profiles/](case-studies/character-profiles/)・[timeline/](case-studies/timeline/)・[business-settings/](case-studies/business-settings/) | 人物相関図・人物設定・年表・会社の設定 |

１つの作品のフォルダには、ふつう次のものが入っています。

| ファイル・フォルダ | 中身 |
|:--|:--|
| ja/00_story_main.pdf | 本編 |
| ja/01_〜07_ の PDF | 補助資料（GI 理論との対応・数学篇・Python のコード・分野の知識・登場人物の成長・人物相関図・ほかの作品との関係） |
| code/ | 本文と補助資料の数を計算する Python のコード |
| images/ | 登場人物の肖像画と、場面の挿絵・概念図 |
| README.md、IMAGE_CREDITS.md | 作品の説明と、画像の作り方 |

作品によって、補助資料の数やファイルの名前が少し違います。それぞれのフォルダの README.md を見てください。

ケーススタディの物語と登場人物、組織は、すべて架空です。物語の中に出てくる数学とデータ解析の技術は、すべて実在します。画像は画像生成 AI で作ったもので、作り方は各作品の IMAGE_CREDITS.md に書いてあります。

## どこから読むか

- **理論を知りたい方：** [theory/](theory/) の論文から読んでください
- **理論を実務で使いたい方：** [companion/](companion/) の解説書と、[case-studies/](case-studies/) のケーススタディが入り口になります
- **物語から入りたい方：** [case-studies/](case-studies/) の README.md に、作品の一覧があります
- **データ分析を基礎から学びたい方：** [tools/](tools/) の教材を、Step 1 から順に進めてください

## ライセンス

License: Creative Commons Attribution 4.0 International (CC BY 4.0)

リポジトリ全体に適用します。詳しくは [LICENSE](LICENSE) を見てください。

## 著者

Étale Cohomology

---

## English summary

This repository collects the theory, companion volumes, applied papers, research notes and case-study novels of **Geometric Intelligence (GI)**, a differential-geometric framework for decision-making on data-driven Riemannian manifolds. The manifold is built from the pullback metric of a VAE decoder, and curvature, geodesics, Lie derivatives and optimal control are computed on it.

| Folder | Contents |
|:--|:--|
| [theory/](theory/) | GI theory papers, Vol. 1 and Vol. 2 (Japanese and English) |
| [companion/](companion/) | Companion volumes to the theory (Japanese), with examples and tutorials |
| [papers/](papers/) | Applied papers in the social sciences and humanities (several languages) |
| [research/](research/) | Research notes toward Vol. 3 (work in progress) |
| [case-studies/](case-studies/) | Case-study novels (Japanese) with supplementary documents, Python code and images |
| [gallery/](gallery/) | Illustrations of the characters in the case studies |
| [tools/](tools/) | Training materials for data analysis and visualisation |
| [assets/](assets/) | Logos |

All characters and organisations in the case studies are fictional. The mathematics and data-analysis techniques used in them are real. Images were generated with AI.

License: CC BY 4.0. Author: Étale Cohomology.
