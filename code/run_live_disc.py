"""Disc of stars with mass: like run_3d_moving.py --visible moving, but during the last 4 Gyr part of the disc consists of star particles.
They attract each other (own grid, isolated boundary), the field and the core, and are attracted by both. The core (bulge, black hole and the
rigid rest of the disc, standing for gas) is one rigid body; everything is computed in its frame.
--kind mass   the wave moves freely (default)      --kind calm   comparison: the wave is frozen to its mean spherical profile, core fixed
Usage: run_live_disc.py shape mass_1e9 width disorder seed n box [dt] [--kind K] [--stars N] [--q Q] [--grid kpc] [--star-seed S] [--live share]
Prints RESULT {json}. The field before the stars get mass is stored in ../results/raw/prelude_*.npz and reused.
On an NVIDIA GPU under WSL set XLA_FLAGS=--xla_gpu_enable_command_buffer= (otherwise XLA hung in our runs)."""
import os, sys, time, json, numpy as np, jax, jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates
import jaxion
from model import G, M_FIELD
os.makedirs('../results/raw', exist_ok=True); a = sys.argv[1:]
def opt(n, d):
    if n in a: i = a.index(n); v = a[i+1]; del a[i:i+2]; return type(d)(v)
    return d
LIVE, H, SS, KIND, NS, Q0 = opt('--live', .7), opt('--grid', .5), opt('--star-seed', 5), opt('--kind', 'mass'), opt('--stars', 200000), opt('--q', 1.2)
shape, Mt, W, U, seed, n, BOX = a[0], float(a[1])*1e9, float(a[2]), float(a[3]), int(a[4]), int(a[5]), float(a[6])
DT = float(a[7]) if len(a) > 7 else .005
T, GY, SUB, NT = 13.3, .9778, 6, 40000   # NT: stars whose path is recorded for the spread
MG, MB, AD, BD = 5e10, 1e10+4.3e6, 2.4, .9; MD, MR = MG*LIVE, MG*(1-LIVE)   # live disc, rigid rest
dx = BOX/n; ax = ((np.arange(n)+.5)*dx-BOX/2).astype(np.float32); X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij'); R = np.sqrt(X*X+Y*Y+Z*Z)
F32 = lambda q: jnp.asarray(q, jnp.float32)
def phi_core(x, y, z): s = x*x+y*y+z*z; return -G*(1e10/np.sqrt(s+.16)+4.3e6/np.sqrt(s+.01))
def phi_disc(x, y, z): return -G*MG/np.sqrt(x*x+y*y+(AD+np.sqrt(z*z+BD*BD))**2)
def acc_core(p): s = (p*p).sum(0); return -(G*1e10/(s+.16)**1.5+G*4.3e6/(s+.01)**1.5)*p+(acc_disc(p)*(MR/MG) if MR else 0.)
def acc_disc(p):
    x, y, z = p; w = jnp.sqrt(z*z+BD*BD); D = G*MG/(x*x+y*y+(AD+w)**2)**1.5
    return jnp.stack([-D*x, -D*y, -D*(AD+w)/w*z])
# initial field as in run_3d_moving.py
g = np.random.default_rng(seed); el = (1, 1, 1) if shape == 'disc' else (1.25, 1., .8) if shape == 'oval' else tuple(float(q) for q in shape.split(','))
b0 = np.exp(-((X/el[0])**2+(Y/el[1])**2+(Z/el[2])**2)/2/W**2); p = b0.astype(np.complex64)
if U > 0:
    q = np.zeros_like(p)
    for _ in range(40):
        d = g.normal(size=3); d /= np.linalg.norm(d); kk = d*np.pi*g.uniform(1, 12)/(1.875*W)
        q += (g.normal()+1j*g.normal())*np.exp(1j*(kk[0]*X+kk[1]*Y+kk[2]*Z+g.uniform(0, 6.283)))
    q *= b0; q *= np.sqrt(np.sum(b0**2)/np.sum(np.abs(q)**2)); p = np.sqrt(1-U)*p+np.sqrt(U)*q
p = (p*np.sqrt(Mt/(np.sum(np.abs(p)**2)*dx**3))).astype(np.complex64)
KV = [F32(2*np.pi*np.fft.fftfreq(n, dx)[(slice(None),)+(None,)*(2-j)]) for j in range(3)]; K2 = sum(k*k for k in KV)
grad = lambda P: jnp.stack([jnp.fft.ifftn(1j*k*Pk).real for Pk in [jnp.fft.fftn(P)] for k in KV])
V_CORE, V_ALL = F32(phi_core(X, Y, Z)+phi_disc(X, Y, Z)*(MR/MG)), F32(phi_core(X, Y, Z)+phi_disc(X, Y, Z)); XYZ = F32(np.stack([X, Y, Z]))
edge = BOX/2; sponge = F32(np.minimum(np.where(R > .75*edge, ((R-.75*edge)/(.25*edge))**2*20, 0), 60))
bins = np.arange(0, edge, 2.); nb = len(bins); ri = jnp.asarray(np.minimum((R/2).astype(int), nb).ravel()); w8 = F32(np.clip((8+dx/2-R)/dx, 0, 1))
# --- grid of the disc: +-32 kpc in x and y, +-8 kpc in z, doubled so that no mirror images act
NX, NZ, EPS = round(64/H), round(16/H), H/2
gi = lambda m: np.minimum(np.arange(2*m), 2*m-np.arange(2*m))*H
gx, gy, gz = np.meshgrid(gi(NX), gi(NX), gi(NZ), indexing='ij'); GREEN = jnp.fft.rfftn(F32(-G/np.sqrt(gx**2+gy**2+gz**2+EPS**2)))
OFF = F32([NX/2, NX/2, NZ/2])[:, None]; TOP = F32([NX, NX, NZ])[:, None]
def cic(size, c, m, wrap):
    """mass on a grid, cloud in cell"""
    i = jnp.floor(c).astype(int); f = c-i; r = jnp.zeros(size, jnp.float32); s = jnp.array(size)[:, None]
    for o in np.ndindex(2, 2, 2):
        o = np.array(o)[:, None]; w = jnp.prod(jnp.where(o == 1, f, 1-f), 0); j = i+o; j = jnp.mod(j, s) if wrap else j
        r = r.at[tuple(j)].add(w*m)
    return r
def inside(x): c = x/H+OFF-.5; return c, jnp.all((c >= 1) & (c <= TOP-3), 0)
def disc(x, m):
    """acceleration of the disc on its grid, and the mass on that grid"""
    c, ok = inside(x); r = cic((2*NX, 2*NX, 2*NZ), jnp.where(ok, c, 1.), m*ok, False); P = jnp.fft.irfftn(jnp.fft.rfftn(r)*GREEN, s=r.shape)[:NX, :NX, :NZ]
    return -jnp.stack([(jnp.roll(P, -1, j)-jnp.roll(P, 1, j))/(2*H) for j in range(3)]), m*ok.sum()
lin = lambda F, c: jnp.stack([map_coordinates(q, c, order=1, mode='nearest') for q in F])
def acc_stars(x, A, Mg): c, ok = inside(x); return jnp.where(ok, lin(A, c), -G*Mg*x/((x*x).sum(0)+9.)**1.5)   # outside the grid: point mass
fc = lambda x: (x+BOX/2)/dx-.5

def segment(t0, t1, psi, stars=None, c0=np.zeros(6), every=10, calm=None):
    par = {'physics': {'hydro': False, 'particles': False, 'cosmology': False, 'quantum': True, 'gravity': True, 'external_potential': True},
           'domain': {'box_size': BOX, 'resolution_base': n, 'resolution_multiplier': 1}, 'quantum': {'m_22': M_FIELD/1e-22},
           'output': {'save': False, 'num_checkpoints': 1}, 'time': {'start': t0/GY, 'end': t1/GY, 'safety_factor': 1.}}
    sim = jaxion.Simulation(par); par['time']['safety_factor'] = DT/(sim.m_per_hbar/6*dx*dx); sim = jaxion.Simulation(par)
    nt = sim.nt; S = sim.state; S['psi'] = jnp.asarray(psi); S['V_ext'] = V_ALL; S['i'] = jnp.array(0); S['m8'] = jnp.zeros(nt); S['pro'] = jnp.zeros(nb+1); S['c'] = F32(c0)
    live = stars is not None; m = MD/NS if live else 0.; MV = MB+MR if live else MB+MG; Vk = V_CORE if live else V_ALL; GV = grad(Vk)
    if live: S['mom'] = jnp.zeros((nt, 3, 3)); S['st'] = F32(stars); S['track'] = jnp.zeros((nt//every+1, 6, NT), jnp.float32)
    def drift(s, k_sq, dt):
        s['psi'] = s['psi']*jnp.exp(-dt*sponge); rho = jnp.abs(s['psi'])**2; i_ = s['i']
        ac = jnp.zeros(3) if calm is not None else jnp.stack([jnp.sum(rho*q) for q in GV])*dx**3/MV; Vs = 0.
        if live:
            Vs = jnp.fft.ifftn(-4*jnp.pi*G*jnp.fft.fftn(cic((n, n, n), fc(s['st'][:3]), m, True)/dx**3)/jnp.where(K2 == 0, jnp.inf, K2)).real; af = ac
            s['track'] = s['track'].at[i_//every].set(s['st'][:, :NT])
            gr = calm if calm is not None else -grad(sim._calc_grav_potential(s, k_sq)); h = dt/SUB; x, v = s['st'][:3], s['st'][3:]; ac = jnp.zeros(3)
            for _ in range(SUB):   # own gravity of the disc and recoil of the core in every substep
                x = x+v*h/2; B = acc_core(x); A, Mg = disc(x, m); aj = af-(m*B.sum(1)/(MB+MR) if calm is None else 0.); ac = ac+aj/SUB
                v = v+h*(B+acc_stars(x, A, Mg)+lin(gr, fc(x))-aj[:, None]); x = x+v*h/2
            s['st'] = jnp.concatenate([x, v])
        u = s['c'][3:]+dt*ac; s['c'] = F32(jnp.concatenate([s['c'][:3]+dt*u, u])); s['V_ext'] = F32(Vk+Vs+jnp.tensordot(ac, XYZ, 1))
        s['m8'] = s['m8'].at[i_].set(jnp.sum(rho*w8)*dx**3); s['pro'] = s['pro']+jnp.bincount(ri, rho.ravel(), length=nb+1)*dx**3/nt
        if live: s['mom'] = s['mom'].at[i_].set(jnp.stack([(MB+MR)*s['c'][3:], m*(s['st'][3:]+s['c'][3:, None]).sum(1),
            jnp.stack([jnp.sum((jnp.conj(s['psi'])*jnp.fft.ifftn(1j*k*jnp.fft.fftn(s['psi']))).imag) for k in KV])*dx**3/sim.m_per_hbar+rho.sum()*dx**3*s['c'][3:]]))
        s['i'] = i_+1; return s
    sim.custom_kick = lambda s, V, dt: s; sim.custom_drift = drift; sim.run(); return sim.state, nt

def initial_stars(gr):
    """stars after Miyamoto and Nagai (to 28 kpc), in equilibrium with the mean forces, spread from Toomre's Q0"""
    g = np.random.default_rng(SS); rr = np.linspace(.05, 28, 560); zz = np.linspace(-5, 5, 201); RR, ZZ = np.meshgrid(rr, zz, indexing='ij'); w = np.sqrt(ZZ**2+BD**2)
    ro = BD**2*MD/4/np.pi*(AD*RR**2+(AD+3*w)*(AD+w)**2)/(RR**2+(AD+w)**2)**2.5/w**3; ma = (ro*RR).ravel(); k = g.choice(ma.size, NS, p=ma/ma.sum())
    r = RR.ravel()[k]+.05*(g.random(NS)-.5); z = ZZ.ravel()[k]+.05*(g.random(NS)-.5); f = 2*np.pi*g.random(NS); x = np.stack([r*np.cos(f), r*np.sin(f), z])
    Sig = ro.sum(1); Sig = Sig/np.sum(Sig*rr*2*np.pi*(rr[1]-rr[0]))*MD
    A, Mg = disc(F32(x), MD/NS); q = np.arange(16)*np.pi/8; ps = F32(np.stack([np.outer(rr, np.cos(q)), np.outer(rr, np.sin(q)), 0*np.outer(rr, q)]).reshape(3, -1))
    def radial(F): F = np.array(F).reshape(3, len(rr), 16); return -(F[0]*np.cos(q)+F[1]*np.sin(q)).mean(1)
    smooth = lambda y: np.convolve(np.pad(y, 10, 'edge'), np.ones(21)/21, 'valid')
    vc2 = smooth(np.maximum(rr*(radial(acc_core(ps))+radial(acc_stars(ps, A, Mg))+radial(lin(gr, fc(ps)))), 100.)); Om = np.sqrt(vc2)/rr; ka = np.sqrt(np.maximum(smooth(2*Om/rr*np.gradient(rr*rr*Om, rr)), Om**2*.5))
    sR = np.minimum(Q0*3.36*G*Sig/ka, .35*np.sqrt(vc2)); dl = np.gradient(np.log(smooth(Sig*sR**2)), np.log(rr)); vm = np.sqrt(np.maximum(vc2+sR**2*(1-ka**2/4/Om**2+dl), .2*vc2)); i = lambda y: np.interp(r, rr, y)
    zf = np.array(-(acc_core(F32(x))+acc_stars(F32(x), A, Mg)+lin(gr, fc(F32(x))))[2]*F32(z)); b = np.digitize(r, np.arange(1, 28)); sz = np.array([np.sqrt(max(zf[b == j].mean(), 1.)) for j in range(28)])[b]
    vr = i(sR)*g.normal(size=NS); vt = i(vm)+i(sR*ka/2/Om)*g.normal(size=NS); vz = np.minimum(sz, 60)*g.normal(size=NS)
    return np.concatenate([x, [vr*np.cos(f)-vt*np.sin(f), vr*np.sin(f)+vt*np.cos(f), vz]]).astype(np.float32)
RB = [5, 7, 9, 11, 13]
def measure(s):
    r = np.hypot(s[0], s[1]); vr = (s[0]*s[3]+s[1]*s[4])/r; f = np.arctan2(s[1], s[0]); return [vr[(r >= lo) & (r < hi)].std() for lo, hi in zip(RB[:-1], RB[1:])], abs(np.exp(2j*f[r < 5]).mean())
t00 = time.time(); steps = lambda t: max(1, round(t/DT)); PRE = f'../results/raw/prelude_{shape}_{Mt/1e9:.0f}_{W:.0f}_{U}_{seed}_{n}_{BOX:.0f}_{DT}.npz'
if not os.path.exists(PRE):
    s1, _ = segment(0, T-6, p); s2, _ = segment(T-6, T-4, s1['psi'], c0=s1['c'])
    tmp = PRE.replace('prelude', f'tmp{os.getpid()}'); np.savez(tmp, psi=np.array(s2['psi']), c=np.array(s2['c']), pro=np.array(s2['pro'])); os.replace(tmp, PRE)
s2 = np.load(PRE); fr = np.linspace(0, edge*1.8, 2000); fm = np.interp(fr, np.r_[0, bins+2], np.r_[0, np.cumsum(s2['pro'][:nb])]); fm = np.where(fr < 6, np.interp(6, fr, fm)*(fr/6)**3, fm) if dx > 3 else fm
mean_field = F32(np.stack([-G*np.interp(R, fr, fm)/np.maximum(R, dx/2)**3*q for q in (X, Y, Z)]))   # mean spherical field: start speeds, --kind calm
st0 = initial_stars(mean_field); s3, n3 = segment(T-4, T, s2['psi'], st0, c0=np.array(s2['c']), every=steps(.01), calm=mean_field if KIND == 'calm' else None)
end = np.array(s3['st']); assert np.isfinite(end).all(); M = [measure(q) for q in np.array(s3['track'])[:n3//steps(.01)]]; sg = np.array([q[0] for q in M]); A2 = np.array([q[1] for q in M]); mo = np.array(s3['mom']).sum(1); m8 = np.array(s3['m8'])
lz = lambda q: float((q[0].astype(float)*q[4]-q[1].astype(float)*q[3]).mean())
print('RESULT', json.dumps(dict(kind=KIND, shape='oval' if shape == 'oval' else 'round', mass_1e9=Mt/1e9, width_kpc=W, disorder=U, seed=seed, star_seed=SS, n=n, dt=DT, stars=NS, disc_grid=round(H, 3), live=LIVE, q=Q0, sigma_r_start=[round(float(q), 1) for q in sg[0]],
      sigma_r=[round(float(q), 1) for q in sg[-100:].mean(0)], bar_end=round(float(A2[-100:].mean()), 3), fluct_M8=round(float(m8.std()/m8.mean()), 3), momentum_error=round(float(np.abs(mo-mo[0]).max()/(MB+MG+Mt)), 3), Lz_change_percent=round(100*(lz(end)/lz(st0)-1), 2), seconds=round(time.time()-t00))), flush=True)
