"""Regenerate publication figures from the released CSV files. No inference or code execution."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
R=Path(__file__).resolve().parents[1]; D=R/'data'; F=R/'figures'; F.mkdir(exist_ok=True)
q=pd.read_csv(D/'quantization_tournament.csv'); c=pd.read_csv(D/'context_matrix.csv'); e=pd.read_csv(D/'evalplus_scores.csv'); r=pd.read_csv(D/'reasoning_summary.csv'); p=pd.read_csv(D/'evalplus_task_pairs.csv')
models=['UD-IQ3_XXS','UD-IQ4_XS']; cols=['#146D77','#D27A3B']; kvs=['q8_0','q4_0','q4_1','f16']; kcols=['#146D77','#3C66A2','#D27A3B','#8D659E']; labels=['64K','96K','128K','192K','256K']; contexts=[65536,98304,131072,196608,262144]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':'#25364A','text.color':'#142B3C','axes.edgecolor':'#C5D1D7','xtick.color':'#425466','ytick.color':'#425466','figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.grid':False,'legend.frameon':False,'svg.fonttype':'none'})
def chart(title,subtitle,foot,size=(10,5.7)):
 fig,ax=plt.subplots(figsize=size);fig.subplots_adjust(left=.12,right=.96,bottom=.23,top=.77)
 fig.text(.055,.94,title,fontsize=19,weight='bold',va='top');fig.text(.055,.855,subtitle,fontsize=10.5,color='#526676',va='top');fig.text(.055,.055,foot,fontsize=9,color='#526676',va='bottom',wrap=True);return fig,ax
def save(fig,name):
 for ext in ('png','svg'):fig.savefig(F/f'{name}.{ext}',dpi=220,facecolor='white')
 plt.close(fig)
def grid(ax):ax.grid(axis='y',alpha=.2,color='#78909C');ax.set_axisbelow(True)
# 01 quantization
fig,ax=chart('Four quantization configurations on NVIDIA L4','Reported median decode throughput (tokens/s), initial vs selected profile','Selected profiles differ in context, CPU expert offload and MTP draft. These are configuration comparisons, not a controlled quantization-only experiment.')
x=np.arange(len(q)); w=.35
for vals,shift,color,lab in [(q.standard_tps,-w/2,'#9BAAB5','Initial, MTP off'),(q.final_tps,w/2,cols[0],'Selected profile')]:
 bars=ax.bar(x+shift,vals,w,color=color,label=lab);ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=10)
ax.set_xticks(x,[m.removeprefix('UD-') for m in q.model]);ax.set_ylim(0,88);ax.set_ylabel('Decode tokens/s');ax.legend(loc='upper right');grid(ax);save(fig,'01_quantization_speed')
# 02 headroom
fig,ax=chart('Memory headroom separates the finalists','Selected tournament configuration, measured GPU memory (MiB)','Nominal GPU: 24 GB; available memory in these snapshots totals 22,564 MiB. A CPU embedding-tensor override was used; no claim of full GPU residency.')
ax.barh(np.arange(len(q)),q.used_vram_mib/1024,color='#537688',label='Used');ax.barh(np.arange(len(q)),q.free_vram_mib/1024,left=q.used_vram_mib/1024,color='#B5DCCF',label='Free')
for i,row in q.iterrows(): ax.text(row.used_vram_mib/2048,i,f'{row.used_vram_mib/1024:.2f}',ha='center',va='center',color='white',weight='bold');ax.text(22.3,i,f'{row.free_vram_mib/1024:.2f} free',ha='left',va='center',fontsize=9)
ax.set_yticks(range(len(q)),[m.removeprefix('UD-') for m in q.model]);ax.invert_yaxis();ax.set_xlim(0,26);ax.set_xlabel('GPU memory (GiB)');ax.legend(loc='lower center',bbox_to_anchor=(.5,-.28),ncol=2);save(fig,'02_vram_headroom')
# 03 eval accuracy
fig,ax=chart('Coding accuracy: close, not equivalent','EvalPlus 0.3.1 | 50 HumanEval + 50 MBPP tasks per model | one completion each','Plus results require passing base and extended tests. The pooled 84% vs 86% is not an official full-dataset leaderboard score.')
vals=[]
for m in models:
 a=e[e.model==m].set_index('dataset');vals.append([a.loc['humaneval','base_accuracy'],a.loc['humaneval','plus_accuracy'],a.loc['mbpp','base_accuracy'],a.loc['mbpp','plus_accuracy'],a.plus_pass.sum()])
x=np.arange(5)
for j,v in enumerate(vals):
 b=ax.bar(x+(j-.5)*w,v,w,color=cols[j],label=models[j].removeprefix('UD-'));ax.bar_label(b,fmt='%.0f',padding=3,fontsize=10)
ax.set_xticks(x,['HumanEval','HumanEval+','MBPP','MBPP+','Pooled Plus']);ax.set_ylim(0,116);ax.set_ylabel('Tasks passed (%)');ax.legend(loc='upper right',ncol=2);grid(ax);save(fig,'03_evalplus_accuracy')
# 04 paired outcome
fig,ax=chart('Only four of 100 paired tasks disagree','Exact McNemar test: p = 0.625 | paired difference: +2 percentage points for IQ4','Failure to reject equality is not proof of equivalence. One deterministic completion per task; fixed 100-task subset.')
counts=[int((p.iq3_plus&p.iq4_plus).sum()),int((~p.iq3_plus&~p.iq4_plus).sum()),int((p.iq3_plus&~p.iq4_plus).sum()),int((~p.iq3_plus&p.iq4_plus).sum())]
bars=ax.barh(range(4),counts,color=['#146D77','#8998A5','#3C66A2','#D27A3B']);ax.bar_label(bars,padding=5,fontsize=12,weight='bold');ax.set_yticks(range(4),['Both pass','Both fail','Only IQ3 passes','Only IQ4 passes']);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Tasks');fig.subplots_adjust(left=.24);save(fig,'04_paired_outcomes')
# 05 fit matrix
fig,ax=chart('Context capacity is not reasoning quality','40 configurations | 27 completed, 5 below headroom threshold, 8 CUDA OOM','Completed = three workloads ran with at least 1,024 MiB reserve at initial check. All 27 failed the original strict reasoning gate. Blank values are not zero.',(10,7))
mat=[]; yl=[]
for m in models:
 for k in kvs:
  yl.append(m.removeprefix('UD-')+' / '+k);mat.append([{'success':2,'insufficient_headroom':1,'oom':0}[c[(c.model==m)&(c.kv==k)&(c.context==v)].iloc[0].status] for v in contexts])
ax.imshow(mat,cmap=ListedColormap(['#D5DDE3','#F3D4A7','#B5DCCF']),vmin=0,vmax=2,aspect='auto');ax.set_yticks(range(8),yl);ax.set_xticks(range(5),labels);ax.set_xlabel('Allocated context capacity (tokens)');fig.subplots_adjust(left=.25,bottom=.24)
for i in range(8):
 for j in range(5): ax.text(j,i,['OOM','LOW','RUN'][mat[i][j]],ha='center',va='center',fontsize=11,weight='bold')
ax.axhline(3.5,color='white',lw=4);ax.legend(handles=[Patch(facecolor='#B5DCCF',label='Completed'),Patch(facecolor='#F3D4A7',label='Low headroom'),Patch(facecolor='#D5DDE3',label='OOM')],loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3,fontsize=9);save(fig,'05_context_fit_matrix')
# 06 headroom by context
for metric,name,title,ylabel,foot in [('free_vram_mib','06_iq3_context_memory','IQ3: more context, less headroom','Free GPU memory (MiB)','Only completed cells are plotted. The 1,024 MiB reserve is a study threshold, not a universal safe-memory guarantee.'),('decode_tps','07_iq3_context_decode','IQ3: long-context decode throughput','Decode tokens/s','Single long decode workload per cell; no uncertainty bars. Variation includes output and speculative acceptance effects.'),('prefill_seconds','08_iq3_context_prefill','IQ3: cold prompt processing dominates at scale','Retrieval prefill time (seconds)','Retrieval prompts occupy roughly 94% of allocated capacity. This is cold prefill time, not cached-agent latency.')]:
 fig,ax=chart(title,'UD-IQ3_XXS | MTP draft 2 | four KV formats | completed cells only',foot)
 for k,col in zip(kvs,kcols):
  t=c[(c.model==models[0])&(c.kv==k)&(c.status=='success')].sort_values('context');ax.plot(t.context/1024,t[metric],marker='o',lw=2.3,label=k,color=col)
 ax.set_xticks(np.array(contexts)/1024,labels);ax.set_xlabel('Allocated context');ax.set_ylabel(ylabel);ax.set_ylim(bottom=0);grid(ax)
 if metric=='free_vram_mib':ax.axhline(1024,ls='--',color='#8695A3',lw=1.3,label='Reserve threshold')
 ax.legend(ncol=2,loc='best');save(fig,name)
# 09 MTP latency
fig,ax=chart('MTP helps short requests most in this workload','IQ3 | thinking disabled | three repeated task types per input length','Latency includes prefill and decode. No warm-cache test or variance estimate; small differences at long inputs are not conclusive.')
for mtp,col in [(0,'#8998A5'),(2,cols[0])]:
 t=r[(r.model==models[0])&(r.mtp==mtp)&(~r.thinking_requested)].sort_values('target_tokens');ax.plot(t.target_tokens/1024,t.mean_latency,marker='o',lw=2.5,label=f'MTP {"off" if mtp==0 else "draft 2"}',color=col)
ax.set_xscale('log',base=2);ax.set_xticks([4,16,32,64,128],['4K','16K','32K','64K','128K']);ax.set_ylim(bottom=0);ax.set_ylabel('Mean request latency (s)');ax.set_xlabel('Target input length');ax.legend(loc='upper left');grid(ax);save(fig,'09_mtp_latency')
# 10 shareable square summary
fig=plt.figure(figsize=(9,9),facecolor='#F5F8FA');fig.text(.08,.94,'QWEN4 / SINGLE GPU STUDY',fontsize=13,weight='bold',color='#146D77');fig.text(.08,.885,'256K context on a\n24 GB NVIDIA L4',fontsize=31,weight='bold',va='top',color='#142B3C');fig.text(.08,.745,'IQ3 vs IQ4: measured trade-offs, not a universal leaderboard',fontsize=12,color='#526676')
for x,y,head,sub in [(.08,.61,'246,524','Longest retrieval input (tokens)'),(.55,.61,'81 / 81','Markers recovered; 27 runs'),(.08,.41,'84% / 86%','IQ3 / IQ4 pooled EvalPlus subset'),(.55,.41,'72.47 / 72.17','Selected median decode tok/s')]:
 fig.text(x,y,head,fontsize=27,weight='bold',color='#146D77');fig.text(x,y-.045,sub,fontsize=10.5,color='#526676')
fig.add_artist(plt.Line2D([.08,.92],[.30,.30],transform=fig.transFigure,color='#C5D1D7'))
fig.text(.08,.26,'What the results do not prove',fontsize=15,weight='bold');fig.text(.08,.218,'• Only 100 paired coding tasks; McNemar p = 0.625.\n• 256K allocation is not 256K reasoning validation.\n• Follow-up: 108 runs across only three numeric tasks.',fontsize=12,va='top',linespacing=1.6);fig.text(.08,.055,'Exploratory benchmark  |  llama.cpp CUDA  |  December 2026',fontsize=10,color='#526676');save(fig,'10_social_summary')
print('Generated',len(list(F.glob('*.png'))),'PNG and',len(list(F.glob('*.svg'))),'SVG figures.')
