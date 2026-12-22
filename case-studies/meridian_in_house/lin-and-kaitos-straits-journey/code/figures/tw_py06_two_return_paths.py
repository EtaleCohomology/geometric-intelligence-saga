import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f] or [f for f in fm.findSystemFonts() if 'NotoSansCJK' in f]
fm.fontManager.addfont(fp[0]); plt.rcParams['font.family']=fm.FontProperties(fname=fp[0]).get_name()
BG='#dfe3e8'; G='#0a7fa8'; GOLD='#c98200'; T='#1b2a3a'; D='#5b6b7a'; OR='#e0661b'; BL='#2f6fd6'
fig,ax=plt.subplots(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG); ax.set_facecolor(BG); plt.subplots_adjust(0.07,0.15,0.97,0.80)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_xlim(-0.3,3.05); ax.set_ylim(71,106)
ax.set_xticks([0,1,2]); ax.set_xticklabels(['規制導入前','規制発動中','規制緩和後'],color=T,fontsize=24)
ax.set_yticks([80,85,100]); ax.tick_params(colors=D,labelsize=20,length=0)
for y in [80,85,100]: ax.axhline(y,color='#9aa5b1',lw=0.8,alpha=0.6)
ax.axhline(72,color=T,lw=1.5)
ax.plot([0,1],[100,80],color=G,lw=3.5); ax.plot([0,1],[100,80],'o',ms=11,color=G)
ax.text(0,101.3,'100',ha='center',color=G,fontsize=24); ax.text(0.93,79.2,'80',ha='right',va='top',color=G,fontsize=24)
ax.plot([1,2],[80,100],color=OR,lw=3,ls=(0,(6,4))); ax.plot(2,100,'o',ms=12,color=OR)
ax.plot([1,2],[80,80],color=BL,lw=3,ls=(0,(6,4))); ax.plot(2,80,'o',ms=12,color=BL)
ax.plot([1,2],[80,85],color=T,lw=3.5); ax.plot(2,85,'o',ms=13,color=T)
ax.text(2.07,100,'財務部門の見通し　100',va='center',color=OR,fontsize=24)
ax.text(2.07,85,'実際の売上　85',va='center',color=T,fontsize=24)
ax.text(2.07,80,'リスク管理部門の見方　80',va='center',color=BL,fontsize=24)
ax.add_patch(FancyArrowPatch((1.93,85.4),(1.93,99.6),arrowstyle='<|-|>',mutation_scale=20,color=OR,lw=2))
ax.text(1.93,102.6,'100引く85で、15だけ上にずれる',ha='right',va='center',color=OR,fontsize=21)
ax.add_patch(FancyArrowPatch((1.93,80.4),(1.93,84.6),arrowstyle='<|-|>',mutation_scale=16,color=BL,lw=2))
ax.text(2.07,76.9,'85引く80で、５だけ下にずれる',ha='left',va='center',color=BL,fontsize=21)
fig.text(0.5,0.94,'財務部門とリスク管理部門　ずれの向きが逆',ha='center',color=T,fontsize=35,fontweight='bold')
fig.text(0.5,0.875,'リン：「同じ四半期の、同じ売上なのに、ずれの向きが逆ね」',ha='center',color=D,fontsize=22)
fig.text(0.5,0.035,'東南アジアでの売上（規制導入前＝100）',ha='center',color=D,fontsize=20)
buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0)
im=Image.open(buf).convert('RGB'); Image.frombytes(im.mode,im.size,im.tobytes()).save('tw_SEC02_two_return_paths.jpg',quality=95)
