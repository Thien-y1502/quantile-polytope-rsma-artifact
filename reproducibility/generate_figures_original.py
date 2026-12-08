"""Regenerate C009 publication figures from the supplied frozen results only.
No simulator calls, retraining, or experimental changes occur.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parent
fd = ROOT / 'figure_data'
# Read ONLY the frozen source copies shipped inside this ZIP.
# No absolute user paths, source rewriting, or experiment execution.
u = pd.read_csv(fd / 'upgrade_episodes.csv')
s = pd.read_csv(fd / 'synthetic_episodes.csv')
slots = pd.read_csv(fd / 'upgrade_slots.csv')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'axes.linewidth':0.8,'pdf.fonttype':42,'svg.fonttype':'none','savefig.pad_inches':.06})
blue='#1f77b4'; orange='#dd8452'; green='#26826b'; violet='#8b62a9'; black='#30343b'; gray='#7b8089'
colors={'verified_learned':blue,'exact_robust_dpp':orange,'nonrobust_dpp':gray,'ppo_raw':violet,'ppo_verified':green}
labels={'verified_learned':'Verified warm start','exact_robust_dpp':'Exact reduced-grid DPP','nonrobust_dpp':'Point-quantile DPP','ppo_raw':'PPO without verification','ppo_verified':'PPO with verification'}
styles={'verified_learned':'o','exact_robust_dpp':'s','nonrobust_dpp':'^','ppo_raw':'D','ppo_verified':'v'}
reg=['nominal','shift','traffic_burst','combined']; reglab=['Nominal','Channel shift','Traffic burst','Combined']

def save(name):
    plt.savefig(ROOT/'figures'/(name+'.pdf'),bbox_inches='tight',metadata={'Title':name,'Author':'Scientific figure; source is frozen C009 results'})
    plt.savefig(ROOT/'figures'/(name+'.svg'),bbox_inches='tight');plt.close()

# 1 conceptual process: no invented quantities
fig,ax=plt.subplots(figsize=(7.0,2.5));ax.set_xlim(0,14);ax.set_ylim(0,5);ax.axis('off')
xs=[.05,3.0,6.0,9.0,11.65];ws=[2.35,2.35,2.35,2.20,2.3];ts=[('Past blocks','quantile + margin'),('Feasible set','affine constraints'),('Proposer','queue-dependent'),('Verifier','residual test'),('Action','accept / fallback')]
for x,w,(a,b) in zip(xs,ws,ts):
 ax.add_patch(FancyBboxPatch((x,2.25),w,1.32,boxstyle='round,pad=0.08',linewidth=.9,edgecolor=black,facecolor='#f5f7f9'))
 ax.text(x+w/2,3.08,a,ha='center',va='center',fontsize=9.7)
 ax.text(x+w/2,2.68,b,ha='center',va='center',fontsize=8,color=gray)
for i in range(4):
 x0=xs[i]+ws[i]+.08;x1=xs[i+1]-.08
 ax.add_patch(FancyArrowPatch((x0,2.92),(x1,2.92),arrowstyle='-|>',mutation_scale=9,lw=1,color=black))
ax.annotate('rejection',xy=(10.1,2.17),xytext=(10.1,1.52),fontsize=8,ha='center',color=black,arrowprops={'arrowstyle':'->','lw':.8})
ax.text(7.65,.89,'Exact reduced solver   →   verify fallback   →   execute',fontsize=9,ha='center',bbox={'boxstyle':'round,pad=.32','fc':'#edf4fa','ec':blue,'lw':.7})
ax.add_patch(FancyArrowPatch((10.1,1.36),(10.85,1.36),arrowstyle='-|>',mutation_scale=8,lw=.8,color=blue))
ax.text(7,4.35,'Information available before the decision; true evaluation gain is hidden',ha='center',fontsize=9,color=gray)
save('F1_decision_flow')
# 2 safety polytope p0-p1 at fixed p2 baseline; computed constraints
k0=0.90659669846;k1=0.90659817873;thc=.12;thi=.16;xi=.1
p0min=thc/k0
xx=np.linspace(.0,.35,350)
p1min=thi/k0+xi*xx/k0
p2min=thi/k1+xi*xx/k1
up=1-xx-p2min
fig,ax=plt.subplots(figsize=(4.45,3.05));ax.fill_between(xx,p1min,up,where=(xx>=p0min)&(up>=p1min),color=blue,alpha=.23,label='Feasible section')
ax.plot(xx,p1min,color=blue,label='Private-stream lower bound');ax.plot(xx,up,color=orange,label='Power/simplex upper bound');ax.axvline(p0min,color=gray,ls='--',label='Common-stream lower bound')
ax.set(xlim=(.05,.34),ylim=(.11,.8),xlabel='Common power $p_c$',ylabel='Private power $p_1$');ax.legend(fontsize=7.2,loc='upper right');ax.grid(alpha=.15)
save('F2_polytope')
# 3 synthetic regime trade-off
fig,ax=plt.subplots(figsize=(6.85,2.95))
for meth in ['verified_learned','exact_robust_dpp','nonrobust_dpp']:
 d=s[s.method==meth].groupby('regime').outage_rate.mean().reindex(reg)
 ax.plot(range(4),d.values,marker=styles[meth],lw=1.9,label=labels[meth],color=colors[meth])
ax.set(xticks=range(4),xticklabels=reglab,ylabel='Mean user-slot outage fraction',ylim=(-.015,.34));ax.grid(alpha=.17);ax.legend(fontsize=8,loc='upper left',ncol=2)
save('F3_synthetic_outage')
# 4 upgrade regime matching no raw in outage performance plot because unsafe
fig,ax=plt.subplots(figsize=(6.7,2.95))
for meth in ['verified_learned','exact_robust_dpp','ppo_verified']:
 d=u[u.method==meth].groupby('regime').outage_rate.mean().reindex(reg)
 ax.plot(range(4),d,marker=styles[meth],lw=2,ls='-' if meth!='ppo_verified' else '--',label=labels[meth],color=colors[meth])
ax.set(xticks=range(4),xticklabels=reglab,ylabel='Mean user-slot outage fraction',ylim=(-.013,.23));ax.grid(alpha=.18);ax.legend(fontsize=8,loc='upper left')
save('F4_umi_outage')
# 5 certification vs observed outage (one marker per method)
fig,ax=plt.subplots(figsize=(4.45,3.35))
for meth in ['verified_learned','exact_robust_dpp','ppo_raw','ppo_verified']:
 d=u[u.method==meth];x=d.certificate_violation.mean();y=d.outage_rate.mean()
 ax.scatter([x],[y],marker=styles[meth],s=76,color=colors[meth],label=labels[meth],zorder=3)
ax.axvline(.01,ls='--',lw=.9,color=gray);ax.set(xlim=(-.055,1.1),ylim=(-.006,.14),xlabel='Certificate violation fraction',ylabel='Mean user-slot outage fraction');ax.legend(fontsize=7,loc='upper center');ax.grid(alpha=.18)
save('F5_validity_outage')
# 6 solver count with dots and line only comparable counts
fig,ax=plt.subplots(figsize=(5.4,2.8))
order=['verified_learned','exact_robust_dpp','ppo_raw','ppo_verified'];d=u.groupby('method').mean_lp_calls.mean()
ax.scatter(range(4),[d[m] for m in order],s=75,c=[colors[m] for m in order]);
for x,m in enumerate(order):ax.plot([x,x],[0,d[m]],lw=1.2,color=colors[m]);ax.text(x,d[m]+.6,f'{d[m]:.0f}',ha='center',fontsize=8)
ax.set(xticks=range(4),xticklabels=['Verified\nwarm start','Reduced-grid\nDPP','PPO raw','PPO\nverified'],ylim=(0,25.5),ylabel='Counted solver / verifier calls per slot');ax.grid(axis='y',alpha=.17)
save('F6_solver_burden')
# 7 episode-level paired outages
pvt=u.pivot(index='episode_seed',columns='method',values='outage_rate').sort_index()
fig,ax=plt.subplots(figsize=(5.6,3.0));xs=np.arange(len(pvt))
ax.vlines(xs,0,pvt.exact_robust_dpp.values,color=orange,alpha=.5,lw=1.4)
ax.scatter(xs,pvt.exact_robust_dpp.values,c=orange,s=27,marker='s',label='Reduced-grid DPP')
ax.scatter(xs,np.zeros(len(pvt)),color=blue,s=16,marker='o',label='Verified warm start')
ax.set(xlabel='Evaluation episode (sorted by seed)',ylabel='Episode mean user-slot outage',ylim=(-.013,.27),xticks=np.arange(0,len(pvt),2));ax.legend(fontsize=8);ax.grid(axis='y',alpha=.16)
save('F7_episode_outage')
# 8 queue and delivered service on upgrade; no false full network backlog: use available only
fig,ax=plt.subplots(figsize=(5.7,3.1));
for meth in ['verified_learned','exact_robust_dpp','ppo_raw','ppo_verified']:
 d=u[u.method==meth]
 ax.scatter([d.mean_queue.mean()],[d.outage_rate.mean()],s=80,marker=styles[meth],color=colors[meth],label=labels[meth])
ax.set(xlabel='Mean aggregate queue per episode',ylabel='Mean user-slot outage fraction',xlim=(-.000025,.00043),ylim=(-.008,.125));ax.grid(alpha=.15);ax.legend(fontsize=7.8)
save('F8_queue_outage')
# 9 mathematical thresholds
fig,ax=plt.subplots(figsize=(4.8,2.6));tau=np.linspace(.1,.23,150)
ax.plot(tau,np.log2(1+tau),color=blue,lw=2,label='$r=\\log_2(1+\\tau)$')
ax.axhline(.22,color=orange,ls='--',label='Evaluation rate target $0.22$')
ax.axvline(.16,color=gray,ls=':',label='Certificate threshold $0.16$')
ax.scatter([.16],[np.log2(1.16)],color=blue,s=30)
ax.set(xlabel='Private SINR threshold $\\tau$',ylabel='Rate (bits/s/Hz)',ylim=(.13,.3));ax.legend(fontsize=8);ax.grid(alpha=.17)
save('F9_rate_threshold')
print('generated',len(list((ROOT/'figures').glob('*.pdf'))),'vector PDF figures')
