import io
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f] or [f for f in fm.findSystemFonts() if 'NotoSansCJK' in f]
fm.fontManager.addfont(fp[0]); plt.rcParams['font.family']=fm.FontProperties(fname=fp[0]).get_name()
BG='#0d1b2a'; G='#7fe3ff'; GOLD='#ffc861'; T='#e8f1f8'; D='#8aa3b8'; OR='#ff9f5a'; BL='#5aa0ff'
fig,ax=plt.subplots(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG); ax.set_facecolor(BG); ax.axis('off')
ax.set_xlim(0,16); ax.set_ylim(0,9); plt.subplots_adjust(0,0,1,1)
ax.text(8,8.55,'同じ階の、反対の端　２つの部門が見ている場所',ha='center',va='center',color=T,fontsize=25,fontweight='bold')
# floor corridor
ax.add_patch(FancyBboxPatch((1.2,6.45),13.6,0.5,boxstyle='round,pad=0,rounding_size=0.2',fc='#13263a',ec=D,lw=1))
ax.text(8,6.7,'32階の廊下',ha='center',va='center',color=D,fontsize=13)
for x,col,name,who in [(0.4,OR,'財務の部門','CFO タンさん'),(13.1,BL,'リスク管理の部門','CRO ピライさん')]:
    ax.add_patch(FancyBboxPatch((x,6.05),2.5,1.3,boxstyle='round,pad=0.05,rounding_size=0.15',fc=BG,ec=col,lw=2.5))
    ax.text(x+1.25,6.95,name,ha='center',va='center',color=col,fontsize=15)
    ax.text(x+1.25,6.45,who,ha='center',va='center',color=T,fontsize=13)
# quotes about each other
def bubble(x,y,w,h,txt,col,tail):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08,rounding_size=0.15',fc='#13263a',ec=col,lw=1.5))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',color=T,fontsize=13.5,linespacing=1.5)
    ax.plot([tail[0],tail[2]],[tail[1],tail[3]],color=col,lw=1.5)
bubble(0.4,4.15,7.0,1.25,'タンさん：「リスク管理部門は、いつも最悪の場合を見ます。\nそれが、あの人たちの仕事ですから」',OR,(1.65,5.4,1.65,6.0))
bubble(8.6,4.15,7.0,1.25,'ピライさん：「経営企画と財務を所管する部門は、\nいつも明るい場合を見ます。それが、あの人たちの仕事ですから」',BL,(14.35,5.4,14.35,6.0))
# scale
y0=2.0; xs={80:2.5,85:6.25,100:13.5}
ax.annotate('',xy=(14.6,y0),xytext=(1.6,y0),arrowprops=dict(arrowstyle='-|>',color=T,lw=1.4))
ax.text(14.6,y0-0.75,'売上（規制導入前＝100）',ha='right',va='top',color=D,fontsize=12)
for v,x in xs.items():
    ax.plot([x,x],[y0-0.12,y0+0.12],color=T,lw=1.4); ax.text(x,y0-0.25,str(v),ha='center',va='top',color=T,fontsize=15)
# gazes: finance -> 100 (bright), risk -> 80 (worst)
ax.add_patch(FancyArrowPatch((4.0,4.05),(13.3,3.15),arrowstyle='-|>',mutation_scale=24,color=OR,lw=2.5,connectionstyle='arc3,rad=0.12'))
ax.text(13.5,2.75,'明るい場合：100に戻る',color=OR,fontsize=15,ha='center')
ax.add_patch(FancyArrowPatch((12.0,4.05),(2.7,3.15),arrowstyle='-|>',mutation_scale=24,color=BL,lw=2.5,connectionstyle='arc3,rad=-0.12'))
ax.text(2.5,2.75,'最悪の場合：80のまま',color=BL,fontsize=15,ha='center')
for w,a in [(30,0.10),(18,0.2)]: ax.plot(xs[85],y0,'o',ms=w,color=GOLD,alpha=a)
ax.plot(xs[85],y0,'o',ms=12,color=GOLD)
ax.text(xs[85],1.05,'実際の売上 85\nどちらの部門も見ていない、あいだの場所',ha='center',va='top',color=GOLD,fontsize=14.5,linespacing=1.4)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('tw_SEC10_two_departments.jpg',quality=95)
