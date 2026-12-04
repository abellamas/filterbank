"""Respuesta en magnitud de las bandas de 1/3 de octava (sr=48000) con el SOS real de cada banda."""
import io, contextlib, os, shutil, sys
import numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import sosfreqz
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from filterbank.filterbank import FilterBank, _G

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'],
                     'mathtext.fontset': 'stix', 'font.size': 9, 'text.usetex': False})
with contextlib.redirect_stdout(io.StringIO()):
    fb = FilterBank(sr=48000, bands='1/3', fmin=20, fmax=20000)

fig, ax = plt.subplots(figsize=(6.69, 2.6))
f = np.geomspace(10, 24000, 4000)
fe = dict(zip(fb.center_freqs_nominal, fb.center_freqs_exact))
for g in fb._groups:
    for fn in g['freqs']:
        fv = f[f < g['sr_work'] / 2]           # solo hasta Nyquist del sr de trabajo
        h = np.abs(sosfreqz(g['filters'][fn], fv, fs=g['sr_work'])[1])
        y = 20 * np.log10(np.maximum(h, 1e-12))
        if fn == 1000:
            f1k, y1k = fv, y
        else:
            ax.semilogx(fv, y, lw=0.8, color='C0')
ax.semilogx(f1k, y1k, lw=1.6, color='navy', zorder=3, label='1 kHz band')

# Máscara clase 1 (1 kHz), Tabla 1 escalada a 1/3 (fórmula 9), interpolación lineal en log f (rectas en eje log)
K = (_G ** (1 / 6) - 1) / (_G ** .5 - 1)
eps = 1e-6
PTS = [(0, .4, .4), (1/8, .4, .5), (1/4, .4, .7), (3/8, .4, 1.4), (.5 - eps, .4, 5.3),
       (.5 + eps, -1.2, None), (1, -16.6, None), (2, -40.5, None), (3, -60, None), (4, -70, None)]
fm = fe[1000]
om = lambda e: 1 + K * (_G ** e - 1)
fu = [fm / om(e) for e, _, _ in PTS][::-1] + [fm * om(e) for e, _, _ in PTS]
yu = [u for _, u, _ in PTS][::-1] + [u for _, u, _ in PTS]
ax.plot(fu, np.maximum(yu, -80), '--', color='tab:red', lw=0.9, zorder=4,
        label='IEC 61260-1 class 1 limits (1 kHz)')
P = PTS[:5]   # límite inferior solo en la banda de paso
ax.plot([fm / om(e) for e, _, _ in P][::-1] + [fm * om(e) for e, _, _ in P],
        [-l for _, _, l in P][::-1] + [-l for _, _, l in P], '--', color='tab:red', lw=0.9, zorder=4)
ax.axhline(-3, color='k', ls='--', lw=0.6, label='−3 dB')
ax.set(xlim=(16, 22400), ylim=(-80, 5), xlabel='Frequency [Hz]', ylabel='Magnitude [dB]')
# Eje x con frecuencias nominales (ISO 266): mayores = octavas rotuladas, menores = resto de tercios sin rótulo
oct_f = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
third_f = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000,
           1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000]
ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(oct_f))
ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(
    [f'{v/1000:g}k' if v >= 1000 else f'{v:g}' for v in oct_f]))
ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator([v for v in third_f if v not in oct_f]))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.grid(True, which='major', axis='x', lw=0.4, alpha=0.7)
ax.grid(True, which='minor', axis='x', lw=0.2, alpha=0.3)
ax.grid(True, which='major', axis='y', lw=0.3, alpha=0.6)
ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=3, frameon=False, fontsize=8)
fig.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, 'filterbank_response.png')
fig.savefig(out, dpi=300, bbox_inches='tight')
fig_dir = os.path.join(here, '..', '..', 'TP1_ACOUSTIC_SOUND_POWER', 'Figures')
if os.path.isdir(fig_dir):
    shutil.copy(out, os.path.join(fig_dir, 'filterbank_respuesta.png'))
