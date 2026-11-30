"""Respuesta en magnitud de las bandas de 1/3 de octava (sr=48000) con el SOS real de cada banda."""
import io, contextlib, os, shutil, sys
import numpy as np
import matplotlib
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
        ax.semilogx(fv, 20 * np.log10(np.maximum(h, 1e-12)), lw=0.7, color='C0')

# Máscara clase 1 (1 kHz): atenuación mínima de la Tabla 1 escalada a 1/3 (fórmula 9)
K = (_G ** (1 / 6) - 1) / (_G ** .5 - 1)
pts = [(.5 + 1e-6, 1.2), (1, 16.6), (2, 40.5), (3, 60), (4, 70)]
fm = fe[1000]
fx = [fm * (1 + K * (_G ** e - 1)) ** s for s in (-1, 1) for e, _ in pts]
ax.semilogx(fx[:5][::-1] + fx[5:], [-a for _, a in pts][::-1] + [-a for _, a in pts],
            '.', color='gray', ms=3, label='Máscara clase 1 (1 kHz)')
ax.axhline(-3, color='k', ls='--', lw=0.6, label='−3 dB')
ax.set(xlim=(10, 24000), ylim=(-80, 5), xlabel='Frecuencia [Hz]', ylabel='Magnitud [dB]')
ax.grid(True, which='both', lw=0.3, alpha=0.6)
ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=8)
fig.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, 'filterbank_response.png')
fig.savefig(out, dpi=300, bbox_inches='tight')
fig_dir = os.path.join(here, '..', '..', 'TP1_ACOUSTIC_SOUND_POWER', 'Figures')
if os.path.isdir(fig_dir):
    shutil.copy(out, os.path.join(fig_dir, 'filterbank_respuesta.png'))
