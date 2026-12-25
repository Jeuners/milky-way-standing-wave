"""Shared model. Units: kpc, km/s, solar masses; 1 kpc/(km/s) = 0.9778 Gyr.

Field equation (Schroedinger-Poisson), nu = hbar/m:
    i d(psi)/dt = -nu/2 Laplace(psi) + (Phi_field + Phi_visible)/nu psi,   Laplace(Phi_field) = 4 pi G |psi|^2
"""
import numpy as np
from scipy.linalg import solve_banded, eigh_tridiagonal

G = 4.30091e-6
GYR = 0.9778
M_FIELD = 1.05e-24                      # mass of the field particle in eV
M_HOLE, M_BULGE, A_BULGE, M_DISC, A_DISC = 4.3e6, 1e10, 0.4, 5e10, 3.3

# Eilers et al. 2019: v = 229.0 - 1.7 (R - 8.122), rounded
EILERS = np.array([[5, 234], [8, 229], [11, 224], [14, 219], [17, 214], [20, 209], [24, 202]], float)
# selection from Table 1 of Ou et al. (arXiv:2303.12838)
OU = np.array([[8.19, 232.83], [9.23, 230.47], [10.24, 229.37], [11.23, 227.09], [12.23, 226.9], [13.22, 224.95],
               [14.22, 222.13], [15.24, 218.25], [16.24, 218.3], [17.21, 219.56], [18.23, 214.62], [19.22, 208.48],
               [20.22, 202.97], [21.22, 200.2], [22.27, 196.79], [23.4, 192.49], [25.02, 191.48], [27.31, 172.98]])
# Jiao et al. (arXiv:2309.00048)
JIAO = np.array([[9.5, 221.75], [10.5, 223.32], [11.5, 220.72], [12.5, 222.92], [13.5, 224.16], [14.5, 221.6],
                 [15.5, 218.79], [16.5, 216.38], [17.5, 213.48], [18.5, 209.17], [19.5, 206.25], [20.5, 202.54],
                 [21.5, 197.56], [22.5, 197.0], [23.5, 191.62], [24.5, 187.12], [25.5, 181.44], [26.5, 175.68]])


def nu(m=M_FIELD):
    return 6.582120e-16 * 2.99792458e5**2 / m / 3.0856776e16


def v2_visible(r):
    return (G * M_HOLE / r + G * M_BULGE * r * r / (r * r + A_BULGE**2)**1.5
            + G * M_DISC * r * r / (r * r + A_DISC**2)**1.5)


def phi_visible(r):
    return -G * (M_BULGE / np.hypot(r, A_BULGE) + M_DISC / np.hypot(r, A_DISC) + M_HOLE / r)


def deviation(data, v):
    """root mean square relative deviation in per cent"""
    return 100 * np.sqrt(np.mean((v(data[:, 0]) / data[:, 1] - 1)**2))


class Sphere:
    """Spherically symmetric solver for u = r psi (|u|^2 = mass per kpc), many runs at once (columns)."""

    def __init__(self, L=400., N=1000, dt=.0025, m=M_FIELD, edge=.75):
        self.L, self.N, self.dt, self.nu = L, N, dt, nu(m)
        self.dr = L / (N + 1)
        self.r = self.dr * np.arange(1, N + 1)
        self.B = phi_visible(self.r)[:, None]
        # edge=None: reflecting boundary (control only)
        s = 0 * self.r if edge is None else np.where(self.r > edge * L, ((self.r - edge * L) / ((1 - edge) * L))**2 * 60, 0)
        self.D = np.exp(-.5 * dt * s)[:, None]             # absorbing boundary
        self.k = .25 * self.nu * dt / self.dr**2
        self.ab = np.zeros((3, N), complex)
        self.ab[0, 1:] = self.ab[2, :-1] = -1j * self.k
        self.ab[1] = 1 + 2j * self.k

    def potential(self, p):
        q = (p.real**2 + p.imag**2) * self.dr
        R = self.r[:, None]
        M = np.cumsum(q, 0) - q / 2
        x = q / R
        return -G * (M / R + np.cumsum(x[::-1], 0)[::-1] - x / 2), M

    def step(self, p, P):
        dt, k = self.dt, self.k
        p = p * np.exp(-.5j * dt * (P + self.B) / self.nu) * self.D
        q = (1 - 2j * k) * p
        q[1:] += 1j * k * p[:-1]
        q[:-1] += 1j * k * p[1:]
        p = solve_banded((1, 1), self.ab, q, check_finite=False)
        P, M = self.potential(p)
        return p * np.exp(-.5j * dt * (P + self.B) / self.nu) * self.D, P, M

    def start(self, M, W, U, seed):
        """Gaussian field of width W; a fraction U of the mass sits in 12 random modes."""
        r, g = self.r, np.random.default_rng(200 + seed)
        b = r * np.exp(-r * r / 2 / W**2)
        x = sum((g.normal() + 1j * g.normal()) * np.cos(j * np.pi * r / (1.875 * W)) for j in range(1, 13)) * b
        x *= np.sqrt(np.sum(b**2) / np.sum(abs(x)**2))
        u = np.sqrt(1 - U) * b + np.sqrt(U) * x
        return u * np.sqrt(M * 1e9 / (np.sum(abs(u)**2) * self.dr))

    def ground_state(self, M):
        r, dr, n = self.r, self.dr, self.nu
        P = -G * M * 1e9 / np.hypot(r, 8)
        for _ in range(400):
            w, v = eigh_tridiagonal(n * n / dr**2 + P + self.B[:, 0], -.5 * n * n / dr**2 * np.ones(self.N - 1),
                                    select='i', select_range=(0, 0))
            u = np.abs(v[:, 0])
            u *= np.sqrt(M * 1e9 / (np.sum(u * u) * dr))
            Pn = self.potential(u[:, None] + 0j)[0][:, 0]
            if np.max(abs(Pn - P)) < 1e-7 * np.max(abs(Pn)):
                break
            P = .5 * (P + Pn)
        return u


def evolve(starts, T=13.3, T_stars=4., frozen=False, stars=500, **kw):
    """Evolves all initial states (M, W, U, seed) and follows test stars through the last T_stars Gyr."""
    K = Sphere(**kw)
    r, dt = K.r, K.dt
    p = np.stack([K.start(*s) for s in starts], 1)
    P, M = K.potential(p)
    n = int(T / dt / GYR)
    ir = np.searchsorted(r, 110)
    H = []
    for i in range(n):
        p, P, M = K.step(p, P)
        if i * dt * GYR > T - T_stars and i % 8 == 0:
            H.append(M[:ir].astype(np.float32))
    H = np.array(H)
    mean = H[len(H) // 2:].mean(0)
    if frozen:
        H = np.repeat(H.mean(0)[None], len(H), 0)
        mean = H[0]
    out = []
    h, sub = dt / 2, 16
    for j, s in enumerate(starts):
        v = lambda x: np.sqrt(v2_visible(x) + G * np.interp(x, r[:ir], mean[:, j]) / x)
        a8 = np.array([np.interp(8, r[:ir], q[:, j]) for q in H])
        g = np.random.default_rng(5)
        r0 = 25 * (.12 + .86 * g.random(stars)**.75)
        a = 2 * np.pi * g.random(stars)
        x, y, vx, vy = r0 * np.cos(a), r0 * np.sin(a), -v(r0) * np.sin(a), v(r0) * np.cos(a)
        for i in range(len(H) - 1):
            for q in range(sub):
                x, y = x + vx * h / 2, y + vy * h / 2
                z, w = np.hypot(x, y), (q + .5) / sub
                f = -(v2_visible(z) + G * np.interp(z, r[:ir], H[i][:, j] * (1 - w) + H[i + 1][:, j] * w) / z) / z**2 * h
                vx, vy = vx + f * x, vy + f * y
                x, y = x + vx * h / 2, y + vy * h / 2
        z = np.hypot(x, y)
        out.append(dict(mass_1e9=s[0], width_kpc=s[1], disorder=s[2], seed=s[3], L=K.L, N=K.N, dt=dt,
                        dev_eilers=deviation(EILERS, v), dev_ou=deviation(OU, v), dev_jiao=deviation(JIAO, v),
                        M25_1e9=np.interp(25, r[:ir], mean[:, j]) / 1e9, v50=float(v(50.)),
                        M50_total_1e9=float(v(50.))**2 * 50 / G / 1e9,
                        fluct_M8=a8.std() / a8.mean(), sigma_r=float(np.sqrt(np.mean(((x * vx + y * vy) / z)**2))),
                        held_percent=100 * float(np.mean(z < 1.5 * r0))))
    return out
