"""Draw the public benchmark with Matplotlib. Input columns are percentages."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

def plot(source, target):
    with open(source, encoding='utf-8-sig') as f:
        records=list(csv.DictReader(f))
    fonts={f.name for f in fm.fontManager.ttflist}
    cn=next((v for v in ['Noto Sans CJK SC','Noto Sans CJK JP','Microsoft YaHei','SimHei','PingFang SC','Source Han Sans SC','WenQuanYi Zen Hei'] if v in fonts),None)
    if not cn: raise RuntimeError("Install a Chinese font (e.g. Noto Sans CJK SC) first.")
    mpl.rcParams.update({'font.family':['Liberation Sans' if 'Liberation Sans' in fonts else 'Arial',cn],'font.size':11,'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False})
    pal=['#c8cbd0','#f3c170','#b09bce','#7ba9d2','#4fa793','#ce474b']
    labels=['节点级 F1','有向边 F1','序列 Dice','整链完全匹配率']
    cols=['节点F1','有向边F1','序列Dice','整链完全匹配率']
    fig,axes=plt.subplots(2,2,figsize=(10.6,6.35),sharex=True,sharey=True)
    fig.subplots_adjust(left=.145,right=.956,bottom=.093,top=.91,hspace=.36,wspace=.16)
    for ax,k,label in zip(axes.flat,cols,labels):
        ax.set_axisbelow(True);ax.grid(axis='x',color='#d9d9d9',lw=.65,ls=(0,(3,3)))
        vals=[float(r[k]) for r in records]
        bars=ax.barh(range(6),vals,color=pal,height=.61,edgecolor='#41454b',lw=.45)
        ax.set(yticks=list(range(6)),yticklabels=[r['方法'].replace('本文方法','Agent Skills') for r in records],ylim=(5.6,-.6),xlim=(0,108),xticks=range(0,101,20))
        ax.tick_params(axis='both',length=0,pad=5,labelsize=11.3,labelbottom=True)
        ax.spines[['top','right']].set_visible(False);ax.spines[['left','bottom']].set_linewidth(.65)
        ax.set_title(label+'（%）',loc='left',fontsize=13,pad=8)
        for i,(bar,v) in enumerate(zip(bars,vals)):
            ax.text(v+1.65,i,f'{v:.2f}',ha='left',va='center',fontsize=10.8,color='#922728' if i==5 else '#242a2d',weight='bold' if i==5 else 'regular')
    Path(target).parent.mkdir(parents=True,exist_ok=True)
    for ext in ('svg','png','pdf'):
        fig.savefig(str(target)+'.'+ext,facecolor='white',dpi=300,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
if __name__=='__main__':
    base=Path(__file__).resolve().parents[1]
    plot(base/'evals'/'benchmark.csv',base/'figures'/'accuracy')
