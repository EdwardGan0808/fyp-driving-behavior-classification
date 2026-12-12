"""Regenerate display figures using ONLY the checked-in aggregate metrics."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def main():
    runs=json.loads((ROOT/'results/aggregate_metrics.json').read_text())['runs']
    folder=ROOT/'results/figures';folder.mkdir(exist_ok=True)
    names=['Acceleration','Braking','Turning baseline','Turning balanced']
    x=np.arange(4);fig,ax=plt.subplots(figsize=(10,5))
    a=ax.bar(x-.18,[r['reported_accuracy'] for r in runs],.36,label='Reported accuracy',color='#3b6f8e')
    f=ax.bar(x+.18,[r['classification_report']['macro_avg']['f1'] for r in runs],.36,label='Macro F1',color='#bd7843')
    ax.bar_label(a,fmt='%.4f',fontsize=9);ax.bar_label(f,fmt='%.4f',fontsize=9)
    ax.set(xticks=x,xticklabels=names,ylim=(0,1.12),ylabel='Score',title='Historical aggregate results — evaluation caveats apply')
    ax.legend(loc='lower left');fig.text(.5,.01,'Not an independent test benchmark. See docs/EXPERIMENTS.md.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(folder/'metrics.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,9))
    for ax,r,title in zip(axes.flat,runs,names):
        cm=np.array(r['confusion_matrix']);im=ax.imshow(cm/cm.sum(axis=1,keepdims=True),vmin=0,vmax=1,cmap='Blues')
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]/cm[i].sum()>.6 else 'black')
        ax.set(title=title,xlabel='Predicted anonymous class',ylabel='True anonymous class',xticks=[0,1,2],yticks=[0,1,2])
    fig.suptitle('Historical confusion matrices — counts; row-normalized shading')
    fig.tight_layout(rect=(0,.03,1,.96));fig.text(.5,.015,'Aggregate counts only; no samples, source mappings or identifiers.',ha='center',fontsize=9)
    fig.savefig(folder/'confusion_matrices.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
