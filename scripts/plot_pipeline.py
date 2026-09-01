#!/usr/bin/env python3
"""Publication illustration of the fixed C++ trial exported by sonic_boom paper."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(ROOT / 'scripts/publication.mplstyle')
s = np.genfromtxt(ROOT / 'output/pipeline_samples.csv', delimiter=',', names=True)
f = np.genfromtxt(ROOT / 'output/pipeline_spectrum.csv', delimiter=',', names=True)
n, length = len(s), len(f)
time, bins = s['time_ms'], np.arange(-length // 2, length // 2)
mag, gain, sigma = f['magnitude'], f['gain'], f['noise_sigma'][0]
local = np.sqrt((np.roll(mag**2, 1) + mag**2 + np.roll(mag**2, -1)) / 3)
cutoff = np.sqrt(16 * sigma**2 * n / length)
red, blue, gray = '#B13D37', '#176D9C', '#969A9D'
fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.15), layout='constrained')
fig.get_layout_engine().set(w_pad=0.015, h_pad=0.025, wspace=0.04, hspace=0.05)

ax = axes[0, 0]
ax.plot(time, s['clean1'], color=blue, lw=.85, label='Sensor 1')
ax.plot(time, s['clean2'], color=red, lw=.75, ls='--', label='Sensor 2')
ax.set(title='(a) Clean sensor pair', ylabel='Pressure (Pa)', ylim=(-112, 112), yticks=[-100, 0, 100])
ax.legend(loc='upper right', frameon=True, edgecolor='none', facecolor='white', framealpha=.9,
          borderpad=.15, handlelength=1.4, labelspacing=.15)

ax = axes[0, 1]
ax.plot(time, s['noisy1'], color=gray, lw=.45)
limit = 50 * np.ceil(np.max(np.abs(s['noisy1'])) / 50)
ax.set(title='(b) Noisy sensor 1', ylabel='Pressure (Pa)', ylim=(-limit, limit), yticks=[-limit, 0, limit])

ax = axes[0, 2]
ax.plot(bins, np.fft.fftshift(local), color=blue, lw=.8, label=r'$\sqrt{E[m]}$')
ax.axhline(cutoff, color=red, ls='--', lw=.85, label=r'$\sqrt{2v}$')
ax.set(title='(c) Local-energy decision', ylabel='Local norm (Pa)', ylim=(0, 1.12 * local.max()))
ax.legend(loc='upper left', frameon=False, borderpad=.15, handlelength=1.4, labelspacing=.15)

ax = axes[1, 0]
ax.plot(bins, np.fft.fftshift(mag), color=gray, lw=.65, label='Before')
ax.plot(bins, np.fft.fftshift(mag * gain), color=red, lw=.8, ls='--', label='After')
ax.set(title='(d) Coefficient magnitudes', ylabel='Magnitude (Pa)', ylim=(0, 1.12 * mag.max()))
ax.legend(loc='upper left', frameon=False, borderpad=.15, handlelength=1.4, labelspacing=.15)

ax = axes[1, 1]
ax.plot(time, s['clean1'], color=blue, lw=.85, label='Clean')
ax.plot(time, s['denoised1'], color=red, lw=.8, ls='--', label='Recovered')
ax.set(title='(e) Reconstruction', ylabel='Pressure (Pa)', ylim=(-112, 112), yticks=[-100, 0, 100])
ax.legend(loc='upper right', frameon=True, edgecolor='none', facecolor='white', framealpha=.9,
          borderpad=.15, handlelength=1.4, labelspacing=.15)

ax = axes[1, 2]
residual = s['denoised1'] - s['clean1']
limit = 5 * np.ceil(np.max(np.abs(residual)) / 5)
ax.plot(time, residual, color=red, lw=.7)
ax.axhline(0, color='.4', lw=.4, zorder=0)
ax.set(title='(f) Reconstruction error', ylabel='Error (Pa)', ylim=(-limit, limit), yticks=[-limit, 0, limit])

for index, ax in enumerate(axes.ravel()):
    ax.set_title(ax.get_title(), loc='left', pad=5)
    ax.set_title('', loc='center')
    ax.set_axisbelow(True)
    ax.grid(True)
    if index in (2, 3):
        ax.set(xlabel='Centered transform bin', xlim=(-length / 2, length / 2), xticks=[-500, 0, 500])
    else:
        ax.set(xlabel='Time (ms)', xlim=(time[0], time[-1]), xticks=[0, 20, 40])

out = ROOT / 'output/figures'
out.mkdir(exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(out / f'fig_pipeline.{ext}', dpi=400)
plt.close(fig)
rmse = lambda x: np.sqrt(np.mean((x - s['clean1'])**2))
print(f"Actual C++ trial: beta={f['chirp_beta'][0]:g}, RMSE {rmse(s['noisy1']):.3f} -> {rmse(s['denoised1']):.3f} Pa; {np.count_nonzero(gain)} / {length} gains nonzero")
(ROOT / 'output/pipeline_numbers.tex').write_text(
    f"\\newcommand{{\\IllustrationBeta}}{{{f['chirp_beta'][0]:g}}}\n"
    f"\\newcommand{{\\IllustrationNoisy}}{{{rmse(s['noisy1']):.2f}}}\n"
    f"\\newcommand{{\\IllustrationRmse}}{{{rmse(s['denoised1']):.2f}}}\n")
