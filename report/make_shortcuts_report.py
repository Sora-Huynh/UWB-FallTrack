"""Build the step-04 bilingual report from saved notebook tables.
Run: python report/make_shortcuts_report.py
Requires numpy, pandas, matplotlib and XeLaTeX. No raw radar data required.
To refresh results, run notebook 04 first, then add --refresh-notebook.
"""
from pathlib import Path
import argparse, io, json, subprocess, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'report'
DATA=REPORT/'shortcuts_results'
TASKS=['fall_vs_adl','fall_vs_clean_background','pre_fall_vs_adl']
COLORS=['#246b91','#d58432','#7e719b','#377956']
MODELS=['position','energy_total','energy_per_radar','position_plus_energy']
LABELS={
'en': {'tasks':['Fall vs ADL','Fall vs selected background','Pre-fall vs ADL'], 'models':['Position','Total energy','Per-radar energy','Position + total energy'], 'distance':'Distance in centroid space (pooled-bin units)', 'auc':'Mean held-out-stream AUC', 'improvement':'Paired AUC change: combined minus total energy', 'stream':'Held-out training stream'},
'vi': {'tasks':['Ngã / sinh hoạt','Ngã / nền được chọn','Trước ngã / sinh hoạt'], 'models':['Vị trí','Năng lượng tổng','Năng lượng từng radar','Vị trí + năng lượng tổng'], 'distance':'Khoảng cách trong không gian trọng tâm (đơn vị bin gộp)', 'auc':'AUC trung bình trên các luồng giữ lại', 'improvement':'Chênh lệch AUC ghép cặp: kết hợp trừ năng lượng tổng', 'stream':'Luồng train giữ lại để đánh giá'}}
ACT={
'fall':('Fall reference','Ngã tham chiếu'), 'Mettre_des_chaussures':('Putting on shoes','Mang giày'), 'Faire_menage':('Housekeeping','Dọn dẹp'), 'Lire_livre':('Reading','Đọc sách'), 'Prendre_medicaments':('Taking medication','Uống thuốc'), 'Manger':('Eating','Ăn'), 'Utiliser_ordinateur':('Using a computer','Dùng máy tính'), 'Boire':('Drinking','Uống'), 'Marcher':('Walking','Đi bộ'), 'Dormir':('Sleeping','Ngủ'), 'Laver_mains':('Washing hands','Rửa tay'), 'Laver_dents':('Brushing teeth','Đánh răng'), 'Faire_the':('Making tea','Pha trà'), 'Faire_pates':('Cooking pasta','Nấu mì'), 'Enfiler_une_veste':('Putting on a jacket','Mặc áo khoác'), 'Faire_vaisselle':('Washing dishes','Rửa chén')}

def refresh():
 n=json.loads((ROOT/'notebooks/confusion_analysis/04_shortcuts.ipynb').read_text(encoding='utf-8'))
 cells=[c for c in n['cells'] if c['cell_type']=='code']
 if any(c.get('execution_count') is None or any(o['output_type']=='error' for o in c.get('outputs',[])) for c in cells):
  raise ValueError('Notebook 04 must be executed successfully before refreshing.')
 for name,i,j in [('proximity',8,3),('fall_vs_adl',10,1),('fall_vs_clean_background',10,4),('pre_fall_vs_adl',10,7),('paired',11,1),('activities',11,2),('pre_fall_support',13,0),('rank_checks',15,0)]:
  t=pd.read_html(io.StringIO(''.join(n['cells'][i]['outputs'][j]['data']['text/html'])))[0]
  if isinstance(t.columns,pd.MultiIndex):t.columns=[b if not b.startswith('Unnamed') else a for a,b in t.columns]
  t.loc[:,[not str(c).startswith('Unnamed') for c in t.columns]].to_csv(DATA/f'{name}.csv',index=False)

def esc(s):return str(s).replace('_',r'\_')
def tables(lang):
 folder=REPORT/f'shortcuts_tables_{lang}';folder.mkdir(exist_ok=True)
 header=('Task & Model & AUC & SD & Min & Max' if lang=='en' else 'Bài toán & Mô hình & AUC & SD & Nhỏ nhất & Lớn nhất')
 rows=[]
 for k,task in enumerate(TASKS):
  t=pd.read_csv(DATA/f'{task}.csv').set_index('model')
  for j,m in enumerate(MODELS):
   v=t.loc[m];rows.append(f"{LABELS[lang]['tasks'][k] if j==0 else ''} & {LABELS[lang]['models'][j]} & {v.macro_auc:.4f} & {v.sd_auc:.4f} & {v.min_auc:.4f} & {v.max_auc:.4f} \\\\")
  if k<2:rows.append(r'\midrule')
 (folder/'all_auc.tex').write_text(r'\begin{tabularx}{\linewidth}{YYrrrr}\toprule'+'\n'+header+r' \\ \midrule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule\end{tabularx}',encoding='utf-8')
 s=pd.read_csv(DATA/'pre_fall_support.csv');rows=[f"{esc(v.stream_id)} & {v.sampled_frames} & {v.represented_segments} & {v.approx_seconds:.1f} \\\\" for v in s.itertuples()]
 header='Stream & Samples & Segments & Seconds' if lang=='en' else 'Luồng & Số mẫu & Số đoạn & Giây'
 (folder/'support.tex').write_text(r'\begin{tabularx}{\linewidth}{Yrrr}\toprule'+'\n'+header+r' \\ \midrule'+'\n'+'\n'.join(rows)+'\n'+r'\midrule '+('Total' if lang=='en' else 'Tổng')+f' & {s.sampled_frames.sum()} & {s.represented_segments.sum()} & {s.approx_seconds.sum():.1f}'+r' \\ \bottomrule\end{tabularx}',encoding='utf-8')

def figures(lang):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
 folder=REPORT/'figures'/f'shortcuts_{lang}';folder.mkdir(parents=True,exist_ok=True)
 t=pd.read_csv(DATA/'proximity.csv'); y=np.arange(len(t))
 fig,ax=plt.subplots(figsize=(9,6.2)); ax.barh(y,t['mean'],xerr=t['std'],color=[COLORS[3]]+[COLORS[0]]*(len(t)-1),alpha=.85,error_kw={'elinewidth':1,'capsize':2})
 ax.set_yticks(y,[ACT[g][lang=='vi']+f'  (n={int(n)})' for g,n in zip(t.group,t.streams)]);ax.invert_yaxis();ax.set_xlabel(LABELS[lang]['distance']);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(folder/'01_centroid_proximity.png');plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4.3)); y=np.arange(3)
 for j,m in enumerate(MODELS):
  vals=[pd.read_csv(DATA/f'{task}.csv').set_index('model').loc[m] for task in TASKS]
  ax.errorbar([v.macro_auc for v in vals],y+(j-1.5)*.14,xerr=[v.sd_auc for v in vals],fmt='o',color=COLORS[j],label=LABELS[lang]['models'][j],capsize=3,markersize=5)
 ax.set_yticks(y,LABELS[lang]['tasks']);ax.invert_yaxis();ax.set_xlim(.65,1.01);ax.set_xlabel(LABELS[lang]['auc']);ax.grid(axis='x',alpha=.18);ax.legend(loc='lower left',fontsize=9,ncol=2);ax.set_ylim(2.6,-.5);fig.tight_layout();fig.savefig(folder/'02_loso_auc.png');plt.close(fig)
 p=pd.read_csv(DATA/'paired.csv');fig,ax=plt.subplots(figsize=(9,3.0))
 ax.errorbar(p.mean_delta,y,xerr=p.sd_delta,fmt='o',color=COLORS[3],capsize=4);ax.axvline(0,color='.5',ls='--',lw=1)
 ax.set_yticks(y,[f"{s} ({n}/13)" for s,n in zip(LABELS[lang]['tasks'],p.streams_improved)]);ax.invert_yaxis();ax.set_xlabel(LABELS[lang]['improvement']);ax.grid(axis='x',alpha=.18);fig.tight_layout();fig.savefig(folder/'03_paired_gain.png');plt.close(fig)
 t=pd.read_csv(DATA/'rank_checks.csv');fig,ax=plt.subplots(figsize=(9,3.7))
 for j,task in enumerate(TASKS):
  d=t[t.task==task].sort_values('stream_id');ax.plot(np.arange(13),d.auc_rank,'o-',label=LABELS[lang]['tasks'][j],color=COLORS[j],ms=4,lw=1)
 ax.set_xticks(np.arange(13),[f'{i:02}' for i in range(13)]);ax.set_ylim(.5,1.02);ax.set_ylabel('AUC');ax.set_xlabel(LABELS[lang]['stream']);ax.grid(alpha=.18);ax.legend(fontsize=9,loc='lower left');fig.tight_layout();fig.savefig(folder/'04_position_by_stream.png');plt.close(fig)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--refresh-notebook',action='store_true');p.add_argument('--figures-only',action='store_true');args=p.parse_args()
 if args.refresh_notebook:refresh()
 for lang in ['en']:
  tables(lang);figures(lang)
  if not args.figures_only:
   if shutil.which('xelatex') is None:raise RuntimeError('Install XeLaTeX to compile PDFs, or use --figures-only.')
   build=ROOT/'output'/'shortcuts_build'/lang;build.mkdir(parents=True,exist_ok=True)
   for _ in range(2):
    subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error',f'-output-directory={build}',f'shortcuts_standalone_{lang}.tex'],cwd=REPORT,check=True,stdout=subprocess.DEVNULL)
   dest=ROOT/'output'/'pdf'/f'shortcuts_{lang}.pdf';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(build/f'shortcuts_standalone_{lang}.pdf',dest);print(dest)
