#!/usr/bin/env python3
"""Regenerate publication plots, paired statistics and LaTeX from trial CSVs."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.style.use(ROOT/'scripts/publication.mplstyle')
COLORS={'DQLCT':'#B13D37','DTCWT':'#176D9C','Wavelet':'#48835F','RawCC':'#6C7074','GCC_PHAT':'#A36A00'}
LABELS={'DQLCT':'DQLCT','DTCWT':'DTCWT','Wavelet':'DWT (db4)','RawCC':'Raw CC','GCC_PHAT':'GCC-PHAT'}
STYLES={'DQLCT':'-','DTCWT':'--','Wavelet':'-.','RawCC':':','GCC_PHAT':(0,(3,1,1,1))}
MARKERS={'DQLCT':'o','DTCWT':'s','Wavelet':'^','RawCC':'x','GCC_PHAT':'d'}

def load(path):
    grouped=defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            key=(r['method'],float(r['snr_db']));trial=int(r['trial'])
            if trial in grouped[key]: raise ValueError(f'Duplicate trial in {path}: {key}, {trial}')
            grouped[key][trial]={k:float(v) for k,v in r.items() if k not in ('method','trial')}
    sets={tuple(sorted(v)) for v in grouped.values()}
    if len(sets)!=1: raise ValueError(f'Unmatched trial IDs in {path}')
    return grouped

def values(data,method,snr,metric):
    return np.array([r[metric] for _,r in sorted(data[method,snr].items())])

def mean(data,method,snr,metric='rmse'):
    return float(values(data,method,snr,metric).mean())

MAIN={kind:load(OUT/f'{kind}_results.csv') for kind in ('nwave','chirp')}
SNRS=sorted({s for m,s in MAIN['nwave']})
EXPECTED={'DQLCT','ScalarLCT','StaticQFT','SoftDQLCT','DTCWT','Wavelet','RawCC','GCC_PHAT'}
for kind, data in MAIN.items():
    if {m for m,s in data} != EXPECTED or len(data)!=88 or any(len(v)!=100 for v in data.values()):
        raise ValueError(f'{kind}: publication requires all eight methods at 11 SNRs, 100 trials each; run sonic_boom paper 100')
fig,axes=plt.subplots(2,2,figsize=(7.0,3.8),sharex=True,sharey='col')
for row,kind in enumerate(MAIN):
    for col,metric in enumerate(('rmse','tdoa_error')):
        ax=axes[row,col]
        methods=['DQLCT','DTCWT','Wavelet'] if col==0 else list(COLORS)
        for method in methods:
            ys=np.array([mean(MAIN[kind],method,s,metric) for s in SNRS])
            ci=np.array([1.96*values(MAIN[kind],method,s,metric).std(ddof=1)/np.sqrt(len(values(MAIN[kind],method,s,metric))) for s in SNRS])
            ax.plot(SNRS,ys,color=COLORS[method],marker=MARKERS[method],ls=STYLES[method],markersize=3,
                    lw=1.4 if method=='DQLCT' else 1.0,label=LABELS[method])
            ax.fill_between(SNRS,np.maximum(ys-ci,1e-4),ys+ci,color=COLORS[method],alpha=.09)
        ax.set_yscale('log');ax.grid(True);ax.set_axisbelow(True)
        ax.set_ylim((1,100) if col==0 else (.04,300))
        ax.set_yticks([1,10,100] if col==0 else [.1,1,10,100])
        ax.set_title(f"({chr(97+row*2+col)}) {'N-wave' if kind=='nwave' else 'Chirp'}",loc='left')
        ax.set_ylabel('RMSE (Pa)' if col==0 else 'Delay MAE (samples)')
        ax.set_xticks([-15,-10,-5,0,5,10])
        if row: ax.set_xlabel('Input SNR (dB)')
handles,labels=axes[0,1].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.52,1.015),handlelength=2.2,columnspacing=1.4)
fig.tight_layout(rect=(0,0,1,.95),h_pad=.9,w_pad=1.2)
for ext in ('pdf','png'): fig.savefig(FIG/f'fig_results_combined.{ext}',dpi=400)
plt.close(fig)

summary={}
for path in sorted(OUT.glob('*results.csv'))+sorted(OUT.glob('varied_*.csv')):
    if path.name not in {'nwave_results.csv','chirp_results.csv'} and not path.name.startswith('varied_'): continue
    data=load(path);stats={}
    for (method,snr),trials in data.items():
        vals=values(data,method,snr,'rmse')
        stats[f'{method}@{snr:g}']={
            'n':len(vals),'rmse_mean':float(vals.mean()),
            'rmse_ci95_halfwidth':float(1.96*vals.std(ddof=1)/np.sqrt(len(vals))),
            'delay_mae':mean(data,method,snr,'tdoa_error'),
            'delay_within_one_sample':float(np.mean(values(data,method,snr,'tdoa_error')<1)),
            'active_fraction':float(np.mean(values(data,method,snr,'chirp_beta')!=0)),
            'elapsed_ms':mean(data,method,snr,'elapsed_sec')*1000,
            'snr_gain':float(np.mean([10*np.log10(r['signal_power']/r['rmse']**2)-snr for r in trials.values()]))}
    summary[path.stem]=stats

# Paired bootstrap confidence intervals, preserving matched trial IDs.
rng=np.random.default_rng(81723)
comparisons=[]
for kind,data in MAIN.items():
    for snr in SNRS:
        a=values(data,'DQLCT',snr,'rmse')
        for baseline in ('DTCWT','Wavelet','ScalarLCT','StaticQFT','SoftDQLCT'):
            b=values(data,baseline,snr,'rmse');diff=b-a
            draws=rng.integers(0,len(a),(10000,len(a)))
            ci=np.quantile(diff[draws].mean(axis=1),[.025,.975])
            p=1. if np.allclose(diff,0,atol=1e-12,rtol=0) else float(wilcoxon(diff).pvalue)
            comparisons.append({'waveform':kind,'snr':snr,'baseline':baseline,'delta_rmse':float(diff.mean()),
                'ci95':ci.tolist(),'wilcoxon_p':p})
# Holm adjustment across the full reported family, including null comparisons.
order=sorted(range(len(comparisons)),key=lambda i:comparisons[i]['wilcoxon_p']);prev=0
for rank,i in enumerate(order):
    prev=max(prev,min(1.,(len(order)-rank)*comparisons[i]['wilcoxon_p']))
    comparisons[i]['holm_p']=prev
summary['paired_comparisons']=comparisons
summary['provenance']={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted(OUT.glob('*.csv')) if path.stem in summary}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

# One data row; each cell reports RMSE with 95% CI and delay MAE below it.
d=MAIN['chirp'];cells=[]
for method in ('ScalarLCT','StaticQFT','DQLCT'):
    st=summary['chirp_results'][f'{method}@0']
    rmse_text=f"{st['rmse_mean']:.2f}"; delay_text=f"{st['delay_mae']:.3f}"
    if method=='DQLCT': rmse_text=r'\mathbf{'+rmse_text+'}'
    if method=='ScalarLCT': delay_text=r'\mathbf{'+delay_text+'}'
    cells.append(r'\shortstack{$'+rmse_text+f"\\pm {st['rmse_ci95_halfwidth']:.2f}"+r'$\\$'+delay_text+'$}')
(OUT/'ablation_table.tex').write_text(r'''\begin{table}[t]
\centering
\caption{Matched chirp ablation at $0$ dB (100 trials). Cells give mean RMSE $\pm$ 95\% CI half-width (Pa), then delay MAE (samples). Bold marks the lowest mean for each metric.}
\label{tab:ablation}
\smallskip
\setlength{\tabcolsep}{4pt}
\begin{tabular}{ccc}
\toprule
Scalar LCT & Static QFT & Adaptive DQLCT \\
\midrule
'''+ ' & '.join(cells)+r''' \\
\bottomrule
\end{tabular}
\end{table}
''')
# Structured-noise table: one column per waveform, paired DQLCT / DTCWT.
rows=[]
for noise in ('white','pink','wind'):
    cells=[]
    for kind in ('nwave','chirp'):
        st=summary[f'varied_{kind}_{noise}'];cells.append(f"{st['DQLCT@0']['rmse_mean']:.2f} / {st['DTCWT@0']['rmse_mean']:.2f}")
    rows.append(noise.capitalize()+' & '+' & '.join(cells)+r' \\')
(OUT/'robustness_table.tex').write_text(r'''\begin{table}[t]
\centering
\caption{Varied transients at $0$ dB (100 trials per cell). Entries are DQLCT / DTCWT mean RMSE (Pa).}
\label{tab:robustness}
\smallskip
\begin{tabular}{lcc}
\toprule
Noise & N-wave & Chirp \\
\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule
\end{tabular}
\end{table}
''')
# Macros eliminate manual copying of numerical results into the manuscript.
macros={}
paired=next(c for c in comparisons if c['waveform']=='chirp' and c['snr']==0 and c['baseline']=='DTCWT')
macros['ChirpMidPairedDifference']=f"{paired['delta_rmse']:.2f}"
macros['ChirpMidPairedLower']=f"{paired['ci95'][0]:.2f}"
macros['ChirpMidPairedUpper']=f"{paired['ci95'][1]:.2f}"
for kind,prefix in [('nwave','Nwave'),('chirp','Chirp')]:
    for snr,tag in [(-15,'Low'),(0,'Mid'),(10,'High')]:
        for method,short in [('DQLCT','Dq'),('DTCWT','Dt'),('Wavelet','Dw'),('StaticQFT','Qft'),('ScalarLCT','Scalar'),('SoftDQLCT','Soft'),('RawCC','Cc'),('GCC_PHAT','Phat')]:
            st=summary[f'{kind}_results'][f'{method}@{snr}']
            macros[prefix+tag+short+'Rmse']=f"{st['rmse_mean']:.2f}"
            macros[prefix+tag+short+'Delay']=f"{st['delay_mae']:.3f}"
            if method=='DQLCT':macros[prefix+tag+'Gain']=f"{st['snr_gain']:.2f}"
        a=mean(MAIN[kind],'DQLCT',snr)
        for baseline,short in [('DTCWT','Dt'),('StaticQFT','Qft'),('ScalarLCT','Scalar')]:
            macros[prefix+tag+short+'Reduction']=f"{100*(1-a/mean(MAIN[kind],baseline,snr)):.1f}"
(OUT/'paper_numbers.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n')
print('Saved benchmark figure, summary.json, paired CIs, Holm tests and LaTeX tables.')
