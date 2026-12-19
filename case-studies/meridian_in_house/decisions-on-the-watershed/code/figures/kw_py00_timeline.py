import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
fp='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(fp)
plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
# rows: (y_start, y_end, lane, text, highlight)
# lanes: 0 = ユキ, 1 = リンとカイト, 2 = 全員・ほか
ev=[
 (0,0.95,2,'４月25日〜28日\n『メリディアン社への来訪者』【公開済】※1\nアンナの来社\n長谷部さんが均衡の話をする',False),
 (1.15,2.1,3,'５月22日〜６月19日\n『遠回りの一か月』【公開済】※2\nユキとカイトの東京研修\n（FP&A と ERM の連携を学ぶ）',False),
 (2.3,3.1,1,'６月19日\n『遠回りの一か月』【公開済】※2\nリンとカイトの交際が始まる',False),
 (3.3,5.8,1,'７月25日〜８月19日\n本作\n\n７月25日（序章）\n勉強会をリームに提案\n\n８月１日〜19日\n倉田教授から力学系を学ぶ\n（ヒステリシス）',True),
 (6.1,7.8,0,'８月20日〜９月９日\n『ひとりで立つ三週間』【公開済】※3\nユキがひとりで\n２階層アーキテクチャを\n提案する',False),
 (6.1,7.8,1,'８月20日〜９月９日\n『海峡の分水嶺』\n東南アジア出張\nFP&A と ERM の数字が\nかみ合わない会社を調べる',False),
 (8.0,9.15,3,'９月15日　『量化子の消去』\n水野と日本銀行・内閣府経済社会総合研究所の方が来訪。\n多様体を使う経済学の均衡理論モデルとデータに基づく実証経済研究との橋渡しを議論\n（データに基づくメリディアンの経営環境多様体とのつなげ方も論議）',False),
 (9.35,10.3,0,'12月７日\n『ひとりで立つ三週間』【公開済】※3\n２階層アーキテクチャの結果の報告\nジュリアンが因果推論と反実仮想を提案',False),
 (10.5,11.45,3,'2039年12月23日〜遅くとも2040年秋　新しい作品（題は未定）\nユキ、ジュリアン、リン、カイトの自主研究\n因果推論・反実仮想と、経済学の均衡多様体の２本の柱を\n１つの研究として進め、リームに報告する',False),
 (11.65,12.6,3,'2040年７月〜８月　『濁った帰り道』\nダイブコンピューターの会社の案件\n２階層アーキテクチャを、これまでの経営環境多様体と並べて試験運用\n（成果が出なくても顧客への価値に障りはない付属的な実験）',False),
 (12.8,13.55,3,'研究の報告のあと（時期は未定）　新しい作品２（題は未定）\n同じ会社の当時のデータと現在のデータで\n２本の柱を載せた経営環境多様体を試す PoC',False),
 (13.75,14.65,3,'2041年\n『Eight Eyes の接続』【公開済】※4 で\n８か国に提案した新しい機能を\n民間企業の案件で実験的に試す（リームの経営判断）',False),
]
fig,ax=plt.subplots(figsize=(8.5,18.3),dpi=150)
W=[2.6,2.6]; X=[0.2,3.0]  # lane x
ax.set_xlim(0,5.8); ax.set_ylim(16.9,-0.9); ax.axis('off')
ax.text(1.5,-0.55,'ユキ',ha='center',fontsize=14,weight='bold',color='#1f4e79')
ax.text(2.9,-0.15,'（両方にかかる出来事は横いっぱいの枠）',ha='center',fontsize=9,color='#777777')
ax.text(4.3,-0.55,'リンとカイト',ha='center',fontsize=14,weight='bold',color='#7b2c2c')
ax.plot([2.9,2.9],[-0.3,14.75],color='#cccccc',lw=1,ls='--',zorder=0)
for y0,y1,lane,t,hi in ev:
    if lane==0: x,w=X[0],W[0]
    elif lane==1: x,w=X[1],W[1]
    elif lane==2: x,w=X[0],5.4
    else: x,w=X[0],5.4
    fc='#ffe9a8' if hi else ('#e8f0f8' if lane in (0,) else '#f8e8e8' if lane==1 else '#eeeeee')
    ec='#c08a00' if hi else '#888888'
    ax.add_patch(FancyBboxPatch((x,y0),w,y1-y0,boxstyle='round,pad=0.02,rounding_size=0.08',fc=fc,ec=ec,lw=2.5 if hi else 1,zorder=2))
    ax.text(x+w/2,(y0+y1)/2,t,ha='center',va='center',fontsize=12 if hi else 10.5,weight='bold' if hi else 'normal',linespacing=1.45,zorder=3)
ax.annotate('',xy=(0.08,14.7),xytext=(0.08,-0.3),arrowprops=dict(arrowstyle='->',color='#555555',lw=1.5))
ax.text(0.02,7.0,'時の流れ',rotation=90,va='center',ha='right',fontsize=10,color='#555555')
base='https://github.com/EtaleCohomology/geometric-intelligence-saga/tree/main/case-studies/'
notes=[('※1','社内編『メリディアン社への来訪者』',base+'meridian_in_house/visitor-to-meridian'),
('※2','社内編（東京研修）『遠回りの一か月』',base+'meridian_in_house/the-long-way-round'),
('※3','社内・自主研究編『ひとりで立つ三週間』',base+'meridian_in_house/yukis-challenge-birth-of-nadir'),
('※4','政府編『Eight Eyes の接続』',base+'government/eight-eyes-connection')]
ax.text(0.2,15.0,'【公開済】の作品（GitHub で公開しているケーススタディ・ストーリー）',fontsize=10,weight='bold',va='top')
for k,(m,t,u) in enumerate(notes):
    ax.text(0.2,15.4+k*0.38,f'{m}　{t}',fontsize=9.5,va='top')
    ax.text(0.45,15.4+k*0.38+0.18,u,fontsize=7.0,va='top',color='#1f4e79')
fig.tight_layout()
fig.savefig('kw_timeline.png',dpi=150)
