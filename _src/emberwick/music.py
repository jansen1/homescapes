"""Original gramophone waltz for Emberwick Tower: harp, celesta and soft strings, synthesised from scratch (no samples)."""
import numpy as np, subprocess, wave
from scipy.signal import fftconvolve, butter, sosfilt
SR = 44100; BPM = 84; BEAT = 60 / BPM; BAR = 3 * BEAT; NB = 64
TOTAL = NB * BAR; N = int((TOTAL + 6) * SR)
rs = np.random.RandomState(4)
hz = lambda m: 440.0 * 2 ** ((m - 69) / 12)
L = np.zeros(N); R = np.zeros(N)
def put(sig, t, pan=0.0, gain=1.0):
    i = int(t * SR); n = min(len(sig), N - i)
    if n <= 0: return
    l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
    L[i:i + n] += sig[:n] * gain * l; R[i:i + n] += sig[:n] * gain * r

def harp(m, dur=3.2, vel=1.0):
    f = hz(m); n = int(dur * SR); t = np.arange(n) / SR; out = np.zeros(n)
    p = 0.23 + 0.05 * rs.rand()
    for k in range(1, 15):
        fk = f * k * (1 + 0.00012 * k * k)
        if fk > 9000: break
        a = np.sin(k * np.pi * p) / k ** 1.15
        d = 0.75 + 0.42 * k + f / 900.0
        out += a * np.exp(-t * d) * np.sin(2 * np.pi * fk * t + rs.rand() * 0.3)
    att = np.minimum(1, t / 0.004)
    thump = np.exp(-t * 90) * np.sin(2 * np.pi * f * 0.5 * t) * 0.25
    return (out * att + thump) * vel * 0.5

def celesta(m, dur=2.6, vel=1.0):
    f = hz(m); n = int(dur * SR); t = np.arange(n) / SR
    out = np.sin(2 * np.pi * f * t) * np.exp(-t * 2.4) + 0.42 * np.sin(2 * np.pi * f * 2.0 * t) * np.exp(-t * 4.0) + 0.22 * np.sin(2 * np.pi * f * 4.07 * t) * np.exp(-t * 9) + 0.12 * np.sin(2 * np.pi * f * 6.3 * t) * np.exp(-t * 16)
    return out * np.minimum(1, t / 0.003) * vel * 0.32

def strings(m, dur, vel=1.0):
    f = hz(m); n = int((dur + 1.6) * SR); t = np.arange(n) / SR; out = np.zeros(n)
    vib = 1 + 0.0035 * np.sin(2 * np.pi * 5.1 * t + rs.rand() * 6) * np.minimum(1, t / 0.8)
    for det in (-0.045, 0.0, 0.05):
        ph = 2 * np.pi * np.cumsum(f * 2 ** (det / 12) * vib) / SR + rs.rand() * 6
        for k in range(1, 9):
            if f * k > 5200: break
            out += np.sin(k * ph) / k ** 1.5 * (1.0 if k > 1 else 0.8)
    env = np.minimum(1, t / 0.9) ** 1.5 * np.minimum(1, np.maximum(0, (dur + 1.5 - t) / 1.5)) ** 1.5
    return out * env * vel * 0.085

PC = {'D': (2, 6, 9), 'G': (7, 11, 2), 'A': (9, 1, 4), 'Bm': (11, 2, 6), 'Em': (4, 7, 11), 'F#m': (6, 9, 1), 'Gm': (7, 10, 2)}
def chord(name):
    base = name.split('/')[0].replace('7', ''); r, th, fi = PC[base]
    bass = r if '/' not in name else {'A': 9, 'F#': 6}[name.split('/')[1]]
    lo = lambda pc: 36 + pc if pc >= 2 else 48 + pc
    b = lo(bass); root = lo(r)
    up = lambda pc, above: above + ((pc - above) % 12)
    r3 = up(r, 48); t3 = up(th, r3); f3 = up(fi, r3)
    return dict(bass=b, f2=up(fi, b), r3=r3, t3=t3, f3=f3, r4=r3 + 12, t4=t3 + 12, sev=up(7, r3) if '7' in name else None)
A_ch = ['D', 'D/F#', 'G', 'A', 'Bm', 'G', 'Em', 'A', 'D', 'Bm', 'G', 'D/A', 'Em', 'A7', 'D', 'D']
B_ch = ['Bm', 'Bm', 'F#m', 'F#m', 'G', 'D', 'Em', 'A', 'Bm', 'G', 'D', 'A', 'G', 'Gm', 'D', 'A']
CH = A_ch + B_ch + A_ch + A_ch
D5, E5, Fs5, G5, A5, B5, Cs5, B4, Bb5 = 74, 76, 78, 79, 81, 83, 73, 71, 82
A_mel = [[(Fs5, 2), (A5, 1)], [(D5, 3)], [(B4, 1), (D5, 1), (G5, 1)], [(E5, 3)], [(Fs5, 2), (D5, 1)], [(B4, 2), (D5, 1)], [(E5, 1), (G5, 1), (Fs5, 1)], [(E5, 2), (Cs5, 1)],
         [(D5, 1), (Fs5, 1), (A5, 1)], [(B5, 2), (A5, 1)], [(G5, 1), (Fs5, 1), (E5, 1)], [(Fs5, 3)], [(G5, 2), (E5, 1)], [(Cs5, 1), (E5, 1), (G5, 1)], [(Fs5, 2), (E5, 1)], [(D5, 3)]]
B_mel = [[(D5, 1), (Fs5, 1), (B5, 1)], [(A5, 2), (Fs5, 1)], [(Cs5, 1), (Fs5, 1), (A5, 1)], [(Fs5, 3)], [(G5, 2), (B5, 1)], [(A5, 2), (Fs5, 1)], [(G5, 1), (Fs5, 1), (E5, 1)], [(E5, 3)],
         [(D5, 1), (Fs5, 1), (B5, 1)], [(B5, 2), (G5, 1)], [(A5, 1), (Fs5, 1), (D5, 1)], [(Cs5, 2), (E5, 1)], [(D5, 1), (G5, 1), (B5, 1)], [(Bb5, 2), (G5, 1)], [(A5, 3)], [(A5, 1), (G5, 1), (E5, 1)]]
MEL = A_mel + B_mel + A_mel + A_mel
hum = lambda: (rs.rand() - 0.5) * 0.018
for b in range(NB):
    t0 = b * BAR + 1.0; c = chord(CH[b]); sec = b // 16
    last = b == NB - 1
    # harp accompaniment
    if sec in (0, 3): pat = [('bass', 0, 1.0), ('f2', 0.5, 0.55), ('r3', 1, 0.7), ('t3', 1.5, 0.55), ('f3', 2, 0.65), ('t3', 2.5, 0.5)]
    elif sec == 1: pat = [('bass', 0, 1.0), ('r3', 0.5, 0.5), ('f3', 1, 0.7), ('t4', 1.5, 0.55), ('f3', 2, 0.6), ('r3', 2.5, 0.5)]
    else: pat = [('bass', 0, 1.0), ('f2', 1 / 3, 0.5), ('r3', 2 / 3, 0.55), ('t3', 1, 0.7), ('f3', 4 / 3, 0.55), ('r4', 5 / 3, 0.6), ('t4', 2, 0.65), ('f3', 7 / 3, 0.5), ('t3', 8 / 3, 0.45)]
    if last: pat = [('bass', 0, 1.0), ('f2', 0.5, 0.6), ('r3', 1.0, 0.65), ('t3', 1.6, 0.6), ('f3', 2.3, 0.6), ('r4', 3.1, 0.7)]
    for (k, bt, v) in pat:
        m = c[k]; put(harp(m, 3.6 if k == 'bass' else 2.6, v * (0.8 + 0.2 * rs.rand())), t0 + bt * BEAT + hum(), pan=(m - 55) / 40.0, gain=0.55)
    if c['sev'] and sec != 3: put(harp(c['sev'] + 12, 2.2, 0.4), t0 + 2.5 * BEAT, 0.2, 0.5)
    # strings
    sv = [0.0, 0.9, 1.0, 0.45][sec] if not (sec == 0 and b < 8) else 0.0
    if sv > 0:
        for k, pn in (('r3', -0.5), ('f3', 0.0), ('t4', 0.45)): put(strings(c[k], BAR, sv), t0, pn, 0.9)
        if sec == 2: put(strings(c['bass'] + 12, BAR, sv * 0.8), t0, -0.2, 0.8)
    # melody
    bt = 0.0
    for (m, d) in MEL[b]:
        tt = t0 + bt * BEAT + hum()
        if sec in (0, 2, 3): put(celesta(m, 1.2 + d * 0.7, 0.9 if sec != 3 else 0.75), tt, 0.25, 1.0)
        if sec in (1, 2): put(harp(m - (0 if sec == 1 else 12), 2.0 + d * 0.6, 0.95), tt, -0.15, 0.62)
        if sec == 3 and d >= 2: put(celesta(m + 12, 1.6, 0.35), tt + BEAT, 0.5, 1.0)
        bt += d
    if sec == 2 and b % 2 == 1:      # little celesta run-ups in the third section
        for i, m in enumerate([c['r4'], c['t4'], c['f3'] + 12, c['r4'] + 12]): put(celesta(m, 1.0, 0.4), t0 + (1.5 + i * 0.375) * BEAT, 0.6, 1.0)
# reverb
ir_n = int(2.4 * SR); tt = np.arange(ir_n) / SR
def ir(seed):
    r = np.random.RandomState(seed).randn(ir_n) * np.exp(-tt * 2.6); r[: int(0.012 * SR)] = 0
    return sosfilt(butter(2, 4200, 'low', fs=SR, output='sos'), r) * 0.05
wetL = fftconvolve(L, ir(1))[:N]; wetR = fftconvolve(R, ir(2))[:N]
L = L + 0.9 * wetL; R = R + 0.9 * wetR
# gramophone voicing: gentle band-limit, slow wow, soft saturation, a few quiet crackles
sos = butter(2, [130, 6200], 'band', fs=SR, output='sos')
def wow(x):
    n = np.arange(len(x)); d = 18 * np.sin(2 * np.pi * 0.55 * n / SR) + 6 * np.sin(2 * np.pi * 1.3 * n / SR)
    return np.interp(n + d, n, x)
out = []
for ch in (L, R):
    y = wow(sosfilt(sos, ch)); out.append(y)
L, R = out
peak = max(np.abs(L).max(), np.abs(R).max()); L = np.tanh(L / peak * 1.5) / np.tanh(1.5); R = np.tanh(R / peak * 1.5) / np.tanh(1.5)
for k in range(int(TOTAL * 1.1)):
    i = rs.randint(SR, N - SR); a = 0.02 + 0.03 * rs.rand(); n_ = int(SR * 0.0015); e = np.exp(-np.arange(n_) / n_ * 5) * a * rs.choice([-1, 1]); pn = rs.rand()
    L[i:i + n_] += e * pn; R[i:i + n_] += e * (1 - pn)
# make the loop seamless: fold the tail (ring-out of the last bar) onto the start, loop length = whole bars
loopN = int(round(TOTAL * SR)); s0 = int(1.0 * SR)
L2 = L[s0:s0 + loopN].copy(); R2 = R[s0:s0 + loopN].copy()
tailL = L[s0 + loopN:]; tailR = R[s0 + loopN:]; k = min(len(tailL), loopN)
L2[:k] += tailL[:k]; R2[:k] += tailR[:k]
st = np.stack([L2, R2], 1); st = st / np.abs(st).max() * 0.82
with wave.open('out/music.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st * 32767).astype(np.int16).tobytes())
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', 'out/music.wav', '-codec:a', 'libmp3lame', '-b:a', '128k', '../site/emberwick/a/music.mp3'], check=True)
print('music', round(loopN / SR, 1), 's')
