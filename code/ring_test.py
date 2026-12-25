"""Which part of the field stirs the stars? Same stars in the disc plane, but driven only by selected parts of the recorded field force.
m0 = round part (breathing), m1 = sloshing, m2 = oval part."""
import numpy as np
from model import v2_visible

PARTS = {'only_round': ('m0',), 'round_and_sloshing': ('m0', 'm1'), 'round_and_oval': ('m0', 'm2')}


def load(path):
    d = np.load(path)
    F = np.fft.rfft(d['ring'], axis=3) / 32                  # time, (radial, azimuthal), radius, m
    F[..., 1:] *= 2
    return d, F[..., :5]


def orbits(F, parts, stars=1200, seed=5, sub=4):
    """radial velocities during the last Gyr of 4 Gyr; the time-averaged round force always acts"""
    nt = len(F); dt = 4 / .9778 / nt; h = dt / sub
    A = np.zeros_like(F); m0 = F[:, 0, :, 0].real.mean(0); A[:, 0, :, 0] = m0
    if 'm0' in parts: A[:, 0, :, 0] = F[:, 0, :, 0].real
    for m in (1, 2, 3, 4):
        if f'm{m}' in parts: A[..., m] = F[..., m]
    g = np.random.default_rng(seed); r0 = 25 * (.12 + .86 * g.random(stars)**.75); a = 2 * np.pi * g.random(stars)
    rr = np.arange(1, F.shape[2] + 1.); v = np.sqrt(np.maximum(v2_visible(r0) - np.interp(r0, rr, m0) * r0, 0))
    x, y, vx, vy = r0 * np.cos(a), r0 * np.sin(a), -v * np.sin(a), v * np.cos(a); out = []
    for i in range(nt):
        for _ in range(sub):
            x = x + vx * h / 2; y = y + vy * h / 2; r = np.hypot(x, y)
            k = np.clip(r - 1, 0, len(rr) - 1.001); j = k.astype(int); q = (k - j)[:, None]; e = ((x + 1j * y) / r)[:, None]**np.arange(5)
            fr, fp = [((A[i, c, j] * (1 - q) + A[i, c, j + 1] * q) * e).real.sum(1) for c in (0, 1)]; fr = fr - v2_visible(r) / r
            vx = vx + h * (fr * x - fp * y) / r; vy = vy + h * (fr * y + fp * x) / r; x = x + vx * h / 2; y = y + vy * h / 2
        if i >= nt * 3 // 4 and i % 8 == 0:
            r = np.hypot(x, y); out.append((x * vx + y * vy) / r)
    return r0, np.array(out)
