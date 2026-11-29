"""Build assignment charts from supplied datasets and computed evidence only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
TIM = ROOT / 'models/timestamped-loads'
SIM = ROOT / 'models/simulated-loads'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titleweight':'bold','savefig.dpi':210})
BLUE, TEAL, ORANGE = '#234a70','#287d88','#b56b2a'

def save(fig, path):
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(path.relative_to(ROOT))

def main():
    records = pd.read_csv(TIM/'data/processed/recordings.csv')
    workbook = pd.read_excel(SIM/'data/workbook/source.xlsx',sheet_name='Dataset_with_timestamp')
    fig, ax = plt.subplots(1,2,figsize=(10,3.5))
    counts=records.load.value_counts().reindex(['R','I','RC','RLC'])
    bars=ax[0].bar(counts.index,counts.values,color=BLUE)
    ax[0].bar_label(bars,padding=3);ax[0].set_ylim(0,420);ax[0].set_ylabel('Recordings')
    ax[0].set_title('A   Timestamped appliance records')
    counts=workbook.circuit.value_counts().reindex(['R','L','C','RL','RC','LC','RLC'])
    bars=ax[1].bar(counts.index,counts.values,color=TEAL)
    ax[1].bar_label(bars,padding=3);ax[1].set_ylim(0,2900);ax[1].set_ylabel('Simulated load rows')
    ax[1].set_title('B   Workbook circuit labels')
    fig.tight_layout(w_pad=3)
    save(fig,TIM/'outputs/assignment_dataset_balance.png')
    for root,name,column,n in [(TIM,'measurement_group','measurement',12),(SIM,'feature','feature',12)]:
        frame=pd.read_csv(root/f'outputs/assignment_{name}_ranking.csv').head(n).iloc[::-1]
        labels=frame[column].str.replace('_',' ',regex=False)
        fig,ax=plt.subplots(figsize=(9,4.7))
        ax.barh(labels,frame.mean_macro_f1_drop,color=BLUE if root==TIM else TEAL)
        ax.errorbar(frame.mean_macro_f1_drop,np.arange(n),xerr=frame.sd_macro_f1_drop,fmt='none',ecolor='#63717a',elinewidth=1,capsize=2)
        ax.axvline(0,color='#777777',linewidth=.7);ax.set_xlabel('Mean validation macro F1 drop   error bars show SD')
        ax.set_title('A   Measurement groups' if root==TIM else 'B   Retained workbook features')
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        fig.tight_layout();save(fig,root/'outputs/assignment_feature_ranking.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    values=pd.read_csv(SIM/'outputs/assignment_model_feature_values.csv')
    for behaviour,color in [('CC',BLUE),('CP',ORANGE),('CZ',TEAL)]:
        candidates=workbook.index[(workbook.behaviour==behaviour)&(workbook.circuit=='R')&(workbook.index<8400)]
        desired={'CC':0,'CP':-1,'CZ':1}[behaviour]
        index=(values.loc[candidates,'current_voltage_exponent']-desired).abs().idxmin()
        row=workbook.loc[index]
        voltage=np.array([row.V_L0,row.V_L1,row.Vrms,row.V_L3])/row.Vrms
        for ax,prefix,nominal in [(axes[0],'I','Irms'),(axes[1],'P','P')]:
            y=np.array([row[f'{prefix}_L0'],row[f'{prefix}_L1'],row[nominal],row[f'{prefix}_L3']])/row[nominal]
            ax.plot(voltage,y,'o-',color=color,label=f'{behaviour}  {row.sample_id}',markersize=4)
    for ax,title in zip(axes,['Current response','Real power response']):
        ax.set_title(title);ax.set_xlabel('Voltage / nominal voltage');ax.set_ylabel('Response / nominal response')
        ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.15)
    fig.tight_layout(w_pad=3);save(fig,SIM/'outputs/assignment_voltage_response.png')
    fig,ax=plt.subplots(figsize=(10,6.4));ax.set_xlim(0,10);ax.set_ylim(0,7);ax.axis('off')
    def box(x,y,width,height,title,body,color):
        ax.add_patch(FancyBboxPatch((x,y),width,height,boxstyle='round,pad=0.08,rounding_size=0.08',facecolor='#f2f5f7',edgecolor=color,linewidth=1.2))
        ax.text(x+width/2,y+height-.22,title,ha='center',va='top',fontsize=11,weight='bold',color=color)
        ax.text(x+width/2,y+height/2-.12,body,ha='center',va='center',fontsize=10,linespacing=1.4)
    def arrow(x1,y1,x2,y2):
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',color='#46535e',lw=1.3))
    ax.text(.15,6.8,'A   Timestamped appliance task',weight='bold',fontsize=13,color=BLUE)
    box(.15,5.05,2.7,1.35,'Supplied windows','23 measurement channels\n209,554 windows',BLUE)
    box(3.65,5.05,2.7,1.35,'Recording features','8 summaries per channel\n184 values per record',BLUE)
    box(7.15,5.05,2.7,1.35,'Training preprocessing','Median imputation\n64 availability flags',BLUE)
    arrow(2.95,5.72,3.55,5.72);arrow(6.45,5.72,7.05,5.72)
    box(3.65,3.2,2.7,1.15,'Extra Trees','400 randomized trees\n248 fitted inputs',BLUE)
    box(7.15,3.2,2.7,1.15,'Single target','R   I   RC   RLC\nAverage class probabilities',BLUE)
    arrow(8.5,4.95,5,4.45);arrow(6.45,3.78,7.05,3.78)
    ax.text(.15,2.7,'B   Simulated workbook task',weight='bold',fontsize=13,color=TEAL)
    box(.15,.9,2.7,1.35,'Supplied row','19 original inputs\nFour voltage levels',TEAL)
    box(3.65,.9,2.7,1.35,'Feature pipeline','7 row-local additions\n26 fitted inputs',TEAL)
    box(7.15,.9,2.7,1.35,'Two boosted estimators','Behaviour: CC, CP, CZ\nCircuit: R, L, C, RL, RC, LC, RLC',TEAL)
    arrow(2.95,1.57,3.55,1.57);arrow(6.45,1.57,7.05,1.57)
    ax.text(5,.25,'House groups for A and forward dates for B determine development validation.\nPreprocessing is fitted on each training fold. Evaluation rows stay outside ranking.',ha='center',fontsize=10,color='#35434e')
    fig.tight_layout();save(fig,SIM/'outputs/assignment_architecture.png')

if __name__=='__main__':
    main()
