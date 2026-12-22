import io
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
BG='#dfe3e8';T='#1b2a3a';D='#5b6b7a';L='#0a7fa8';OR='#e0661b';BL='#2f6fd6';AC='#c98200';W='#f4f6f8'
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,16); ax.set_ylim(0,9); ax.axis('off')
def box(x,y,w,h,ec,fc=W,lw=2.5,r=0.18):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw))
def arr(p,q,c,both=False,lw=3):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='<|-|>' if both else '-|>',mutation_scale=26,color=c,lw=lw))
ax.text(8,8.55,'３社で、１つの組み合わせ',ha='center',va='center',fontsize=32,fontweight='bold',color=T)
ax.text(8,8.0,'リーム「必要なら、ほかのグローバル企業のエンジニアとも組むわ」',ha='center',va='center',fontsize=19,color=D)
# client
box(4.6,1.85,6.8,5.45,T,fc='#eef1f4',lw=3)
ax.text(8,6.95,'クライアント企業',ha='center',fontsize=22,fontweight='bold',color=T)
xs=[4.78,6.43,8.08,9.73]; W1=1.5
sub=[('ERM\n基幹システム',BL),('FP&A\n基幹システム',OR),('地政学脅威\nインテリジェンス',AC),('SIEM/SOAR\n統合情報システム',D)]
for x,(t,c) in zip(xs,sub):
    box(x,5.2,W1,1.3,c,lw=2.5)
    ax.text(x+W1/2,5.85,t,ha='center',va='center',fontsize=12.5,color=T,linespacing=1.3)
ax.plot([xs[0]+0.1,xs[2]+W1-0.1],[4.95,4.95],color=D,lw=1.5)
ax.text((xs[0]+xs[2]+W1)/2,4.75,'ファーグラス社などが提供',ha='center',va='center',fontsize=13,color=D)
ax.plot([xs[3]+0.1,xs[3]+W1-0.1],[4.95,4.95],color=D,lw=1.5)
ax.text(xs[3]+W1/2,4.75,'グローバル企業',ha='center',va='center',fontsize=13,color=D)
box(5.6,2.35,4.8,1.3,L,fc='#d7ecf3',lw=3)
ax.text(8,3.0,'ERM×FP&A 統合データ基盤',ha='center',va='center',fontsize=20,fontweight='bold',color=T)
for x in xs: arr((x+W1/2,4.55),(x+W1/2+(8-(x+W1/2))*0.3,3.68),L,lw=2)
# Anna
box(0.35,3.1,3.6,2.3,L)
ax.text(2.15,4.85,'アンナの会社',ha='center',fontsize=20,fontweight='bold',color=T)
ax.text(2.15,3.85,'モンスーン・ブリッジ・\nパートナーズ社\n客先に常駐して組み込む',ha='center',va='center',fontsize=14.5,color=D,linespacing=1.35)
arr((3.95,3.6),(5.58,3.0),L)
# global engineers
box(0.35,6.0,3.6,1.15,AC)
ax.text(2.15,6.575,'グローバル企業の\nエンジニア',ha='center',va='center',fontsize=16,color=T,linespacing=1.25)
arr((2.15,5.98),(2.15,5.42),AC,both=True)
ax.text(2.35,5.7,'協業',fontsize=15,color=AC,va='center')
arr((3.97,6.6),(4.75,6.1),AC,both=True)
# Meridian
box(12.05,3.1,3.6,2.3,BL)
ax.text(13.85,4.85,'メリディアン社',ha='center',fontsize=20,fontweight='bold',color=T)
ax.text(13.85,3.85,'経営環境多様体の地図\nダッシュボードと\n経営指南レポート',ha='center',va='center',fontsize=14.5,color=D,linespacing=1.35)
arr((10.42,3.0),(12.03,3.6),BL)
ax.text(11.6,2.95,'API 連携で\nデータを受け取る',ha='left',va='top',fontsize=13.5,color=BL)
# Takano
box(4.4,0.3,7.2,1.15,OR)
ax.text(8,0.875,'高野さんの会社：組織設計と人財教育（ERM×FP&A×スクラム）',ha='center',va='center',fontsize=15.5,color=T)
arr((8,1.47),(8,1.83),OR)
ax.text(13.85,1.6,'クライアントには\n３社の役割を\nパッケージで提案する',ha='center',va='center',fontsize=14,color=D,linespacing=1.35)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('tw_SEC15_three_firm_package.jpg',quality=95)
