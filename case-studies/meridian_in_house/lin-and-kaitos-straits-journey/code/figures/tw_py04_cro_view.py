import io
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f] or [f for f in fm.findSystemFonts() if 'NotoSansCJK' in f]
fm.fontManager.addfont(fp[0]); plt.rcParams['font.family']=fm.FontProperties(fname=fp[0]).get_name()
BG='#0d1b2a'; G='#7fe3ff'; GOLD='#ffc861'; T='#e8f1f8'; D='#8aa3b8'; BL='#5aa0ff'; OR='#ff9f5a'
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.5,0.955,'CRO ピライさんの見方　文面は戻っても、契約は戻らない',ha='center',color=T,fontsize=25,fontweight='bold')
X0,X1=2037.75,2041.8
def lane(y,h):
    ax=fig.add_axes([0.17,y,0.78,h]); ax.set_facecolor(BG); ax.set_xlim(X0,X1); ax.axis('off'); return ax
# shared year ticks
yrs=[2038,2039,2040,2041]
# lane 1: regulation text
a1=lane(0.77,0.10); a1.set_ylim(0,1)
fig.text(0.155,0.82,'規制の文面',ha='right',va='center',color=T,fontsize=17)
a1.plot([X0,2038],[0.8,0.8],color=G,lw=3); a1.plot([2038,2038],[0.8,0.2],color=G,lw=3)
a1.plot([2038,2039],[0.2,0.2],color=OR,lw=3); a1.plot([2039,2039],[0.2,0.8],color=G,lw=3); a1.plot([2039,X1],[0.8,0.8],color=G,lw=3)
a1.text(2038.5,0.38,'A国の輸出許可の規則',ha='center',color=OR,fontsize=13)
a1.text(2039.08,0.6,'去年の終わり：元の簡素な形に戻った',ha='left',va='top',color=G,fontsize=13)
# lane 2: contracts
a2=lane(0.56,0.17); a2.set_ylim(-0.1,1.15)
fig.text(0.155,0.655,'取引先の契約',ha='right',va='center',color=T,fontsize=17)
starts=[2038.15,2038.35,2038.6]
for i,s0 in enumerate(starts):
    a2.add_patch(FancyBboxPatch((s0,0.72-i*0.27),3.0,0.17,boxstyle='round,pad=0,rounding_size=0.05',fc=BL,ec='none',alpha=0.55))
a2.text(2038.15,1.05,'規制のあいだに、取引先は別の国の仕入れ先と、３年間の新しい契約を結んだ',ha='left',va='center',color=BL,fontsize=13)
a2.text(2039.3,-0.08,'文面が戻っても、契約は続く（３年たつまで戻らない）',ha='left',va='bottom',color=T,fontsize=13)
# lane 3: sales
a3=fig.add_axes([0.17,0.12,0.78,0.40]); a3.set_facecolor(BG); a3.set_xlim(X0,X1); a3.set_ylim(70,108)
for sp in a3.spines.values(): sp.set_visible(False)
a3.tick_params(colors=D,labelsize=12); a3.set_yticks([80,85,100]); a3.set_xticks([2038,2039,2040,2041]); a3.set_xticklabels(['2038年','2039年','2040年','2041年'],color=T,fontsize=13)
for yv in [80,85,100]: a3.axhline(yv,color=D,lw=0.6,alpha=0.35)
fig.text(0.155,0.32,'東南アジア\nでの売上\n（規制導入前\n＝100）',ha='right',va='center',color=T,fontsize=15)
for w,al in [(10,0.08),(6,0.15)]: a3.plot([X0,2038,2038.25,2039],[100,100,80,80],color=G,lw=w,alpha=al)
a3.plot([X0,2038,2038.25,2039],[100,100,80,80],color=G,lw=3)
a3.plot([2039,2041.7],[80,80],color=BL,lw=3,ls=(0,(6,4)))
a3.text(2041.7,78.3,'リスク管理部門の見方：80のまま',ha='right',va='top',color=BL,fontsize=15)
a3.plot([2039,2039.25],[80,85],color=T,lw=3); a3.plot(2039.25,85,'o',ms=11,color=T)
a3.text(2039.3,86.2,'今年の第１四半期の実際：85',ha='left',va='bottom',color=T,fontsize=15)
a3.annotate('',xy=(2039.25,84.6),xytext=(2039.25,80.4),arrowprops=dict(arrowstyle='<->',color=GOLD,lw=2))
a3.text(2039.5,94,'この５は、どこから？\n（ピライさん「運が良かっただけでしょう」）',ha='left',va='center',color=GOLD,fontsize=14)
a3.text(2038.0,101.5,'100',ha='center',va='bottom',color=G,fontsize=14)
a3.text(2038.62,78.5,'80',ha='center',va='top',color=G,fontsize=14)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('tw_SEC09_cro_view.jpg',quality=95)
