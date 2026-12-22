import io
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch
from PIL import Image
fp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
BG='#dfe3e8';T='#1b2a3a';D='#5b6b7a';L='#0a7fa8';OR='#e0661b';BL='#2f6fd6';AC='#c98200'
def save(fig,name):
    buf=io.BytesIO(); fig.savefig(buf,format='png',facecolor=BG); buf.seek(0); im=Image.open(buf).convert('RGB')
    Image.frombytes(im.mode,im.size,im.tobytes()).save(name,quality=95)
# SEC18 quarterly deviations
q=['2037年\n第３','2037年\n第４','2038年\n第１','2038年\n第２','2038年\n第３','2038年\n第４','2039年\n第１','2039年\n第２']
state=['緩和後','緩和後','発動中','発動中','緩和後','緩和後','発動中','緩和後']
fpa=[11,9,1,-1,13,10,0,15]; erm=[-6,-4,1,-1,-7,-5,1,-5]
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.5,0.93,'規制が緩和されるたびに、ずれは逆の向きに出る',ha='center',fontsize=30,fontweight='bold',color=T)
fig.text(0.5,0.875,'リン「２つの部門は、別々の帰り道を仮定している」',ha='center',fontsize=19,color=D)
ax=fig.add_axes([0.09,0.2,0.86,0.6]); ax.set_facecolor(BG)
x=np.arange(8); w=0.36
for i,s in enumerate(state):
    if s=='緩和後': ax.axvspan(i-0.5,i+0.5,color='#c9d3dc',zorder=0)
ax.bar(x-w/2,fpa,w,color=OR,label='財務部門の見通し − 実際の売上',zorder=2)
ax.bar(x+w/2,erm,w,color=BL,label='リスク管理部門の見方 − 実際の売上',zorder=2)
ax.axhline(0,color=T,lw=1.5)
for i,(a,b) in enumerate(zip(fpa,erm)):
    ax.text(i-w/2,a+(0.6 if a>=0 else -1.6),f'{a:+d}',ha='center',fontsize=15,color=OR)
    ax.text(i+w/2,b+(0.6 if b>=0 else -1.6),f'{b:+d}',ha='center',fontsize=15,color=BL)
    ax.text(i,-10.6,'規制緩和後' if state[i]=='緩和後' else '規制発動中',ha='center',fontsize=13,color=D)
ax.set_xticks(x); ax.set_xticklabels([s+'四半期' for s in q],fontsize=14,color=T)
ax.set_ylim(-11.5,18); ax.set_ylabel('ずれ（売上の単位）',fontsize=17,color=T)
ax.tick_params(axis='y',labelsize=14,colors=T)
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.legend(fontsize=16,loc='upper left',frameon=False)
fig.text(0.98,0.03,'数は説明のための架空の数',ha='right',fontsize=13,color=D)
save(fig,'tw_SEC18_quarterly_gaps.jpg')
# SEC19 replicator
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor(BG)
fig.text(0.5,0.93,'報復措置の広がりと、分かれ目',ha='center',fontsize=32,fontweight='bold',color=T)
fig.text(0.5,0.875,'x の増え方 ＝ x(1 − x)(4x − 2)',ha='center',fontsize=21,color=D)
ax=fig.add_axes([0.1,0.2,0.84,0.6]); ax.set_facecolor(BG)
xs=np.linspace(0,1,400); f=xs*(1-xs)*(4*xs-2)
ax.plot(xs,f,color=L,lw=4); ax.axhline(0,color=T,lw=1.5)
for xv,c in [(0.4,BL),(0.6,OR)]:
    y=xv*(1-xv)*(4*xv-2); ax.plot([xv],[y],'o',ms=16,color=c,mec=T,mew=1.5)
    ax.text(xv+0.02,y,f'x ＝ {xv}　増え方 {y:+.3f}',ha='left',va='center',fontsize=18,color=c)
ax.plot([0.5],[0],'o',ms=18,color='white',mec=T,mew=2.5)
ax.text(0.5,0.022,'分かれ目 0.5',ha='center',fontsize=19,color=T,fontweight='bold')
for a,b,c in [(0.47,0.08,BL),(0.53,0.92,OR)]:
    ax.add_patch(FancyArrowPatch((a,-0.012),(b,-0.012),arrowstyle='-|>',mutation_scale=30,color=c,lw=3))
ax.text(0.27,-0.06,'半分より少なければ\n報復措置は減っていく',ha='center',fontsize=17,color=BL)
ax.text(0.73,0.04,'半分より多ければ\nほかの国も続く',ha='center',fontsize=17,color=OR)
ax.set_xlim(0,1); ax.set_ylim(-0.22,0.22)
ax.set_xlabel('報復措置を取っている国の割合 x',fontsize=19,color=T,labelpad=10)
ax.set_ylabel('x の増え方',fontsize=19,color=T)
ax.tick_params(labelsize=15,colors=T)
for s in ['top','right']: ax.spines[s].set_visible(False)
fig.text(0.98,0.03,'形は候補。数は説明のための架空の数',ha='right',fontsize=13,color=D)
save(fig,'tw_SEC19_retaliation_threshold.jpg')
print(0.6*0.4*0.4, 0.4*0.6*(-0.4))
