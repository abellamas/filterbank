"""Chequeo IEC 61260-1:2014 clase 1 de FilterBank 1/3 de octava (sr=48000). Uso: python check_iec61260.py"""
import io, contextlib, os, sys
import numpy as np
from scipy.signal import sosfreqz
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from filterbank.filterbank import FilterBank, _G

SR, B = 48000, 3
# Tabla 1 clase 1 (octava): (exponente de G, min dB, max dB); 1/2-eps y 1/2+eps con signo de eps
PTS = [(0, -.4, .4), (1/8, -.4, .5), (1/4, -.4, .7), (3/8, -.4, 1.4), (.5 - 1e-6, -.4, 5.3),
       (.5 + 1e-6, 1.2, np.inf), (1, 16.6, np.inf), (2, 40.5, np.inf), (3, 60, np.inf), (4, 70, np.inf)]
K = (_G ** (1 / (2 * B)) - 1) / (_G ** .5 - 1)      # fórmula (9)
omega_h = lambda e: 1 + K * (_G ** e - 1)

with contextlib.redirect_stdout(io.StringIO()):
    fb = FilterBank(sr=SR, bands='1/3', fmin=20, fmax=20000)
fe = dict(zip(fb.center_freqs_nominal, fb.center_freqs_exact))
print(f"{'fc nom':>7} {'sr_work':>8} {'margen[dB]':>11} {'dB':>6}  ignorados")
for g in fb._groups:
    for fn in g['freqs']:
        sos, fs, fm = g['filters'][fn], g['sr_work'], fe[fn]
        att = lambda f: -20 * np.log10(np.abs(sosfreqz(sos, [f], fs=fs)[1][0]))
        margin, skipped = np.inf, []
        for e, lo, hi in PTS:
            for f in (fm * omega_h(e), fm / omega_h(e)):
                if f > 0.95 * fs / 2: skipped.append(f"{f:.0f}"); continue
                if f < 1e-3 * fm: continue
                a = att(f); margin = min(margin, a - lo, hi - a)
        assert margin >= 0, f"{fn} Hz: viola máscara ({margin:.2f} dB)"
        f = np.geomspace(fm / 1000, min(fm * 1000, fs / 2 * .9999), 200001)
        H2 = np.abs(sosfreqz(sos, f, fs=fs)[1]) ** 2
        Be = np.trapezoid(H2, np.log(f / fm)); Br = np.log(_G) / B
        dB = 10 * np.log10(Be / Br)
        assert abs(dB) <= 0.4, f"{fn} Hz: dB={dB:.2f}"
        print(f"{fn:>7} {fs:>8} {margin:>11.2f} {dB:>6.2f}  {','.join(skipped)}")

# Tono 94 dB SPL, 1 kHz
t = np.arange(10 * SR) / SR
fr, lv = fb.leq(np.sqrt(2) * 20e-6 * 10 ** (94 / 20) * np.sin(2 * np.pi * 1000 * t))
assert abs(lv[list(fr).index(1000)] - 94) <= 0.1, lv
# Ruido blanco: leq_global vs suma FFT en el mismo rango (bordes 1ra y última banda)
x = np.random.default_rng(0).standard_normal(10 * SR) * 0.1
X = np.abs(np.fft.rfft(x)) ** 2 / len(x) ** 2 * 2; ff = np.fft.rfftfreq(len(x), 1 / SR)
m = (ff >= fb.center_freqs_exact[0] / fb._edge) & (ff < fb.center_freqs_exact[-1] * fb._edge)
ref = 10 * np.log10(X[m].sum() / 20e-6 ** 2)
assert abs(fb.leq_global(x) - ref) <= 0.5, (fb.leq_global(x), ref)
print("OK")
