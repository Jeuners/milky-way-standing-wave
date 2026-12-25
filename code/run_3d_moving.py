"""Full 3D runs with Jaxion (Mocz, https://github.com/JaxionProject/jaxion): field, gravity and time step come from Jaxion,
absorbing boundary, visible matter and test stars are attached as a custom drift. Same initial fields and stars as run_3d.py.
--visible fixed   visible matter cannot move (as in version 1.1)
--visible moving  visible matter moves as a rigid body and is pulled by the field (action = reaction). Computed in the frame
                  of the disc: field and stars also feel the inertial acceleration -a(t)
Usage: run_3d_moving.py shape mass_1e9 width disorder seed n box [dt] [--visible fixed|moving]; shape: disc, oval or axes like 1.5,1,.7
Prints RESULT {json}; writes ../results/raw/*.npz (stars, mass profile, field force on rings in the disc plane)"""
import sys, time, json, numpy as np, jax, jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates
import os, jaxion
os.makedirs('../results/raw', exist_ok=True)
from model import G, M_FIELD, v2_visible, deviation, EILERS, OU, JIAO
a = sys.argv[1:]; MOD = 'fixed'
if '--visible' in a: i = a.index('--visible'); MOD = a[i+1]; del a[i:i+2]
kind, Mt, W, U, seed, n, BOX = a[0], float(a[1])*1e9, float(a[2]), float(a[3]), int(a[4]), int(a[5]), float(a[6])
DT = float(a[7]) if len(a) > 7 else .005
T, GY, NS, SUB = 13.3, .9778, 1200, 6
dx = BOX/n; ax = ((np.arange(n)+.5)*dx-BOX/2).astype(np.float32); X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij'); R = np.sqrt(X*X+Y*Y+Z*Z)
sph = kind == 'sphere'; b_ = 0. if sph else .9; a_ = 3.3-b_
def phiv(x, y, z):
    q = x*x+y*y; s = q+z*z; d = (s+3.3**2) if sph else q+(a_+np.sqrt(z*z+b_*b_))**2
    return -G*(1e10/np.sqrt(s+.4**2)+5e10/np.sqrt(d)+4.3e6/np.sqrt(s+.01))
def acc(p):
    x, y, z = p; q = x*x+y*y; s = q+z*z; A = G*1e10/(s+.16)**1.5+G*4.3e6/(s+.01)**1.5
    if sph: return -(A+G*5e10/(s+3.3**2)**1.5)*p
    w = jnp.sqrt(z*z+b_*b_); D = G*5e10/(q+(a_+w)**2)**1.5
    return jnp.stack([-(A+D)*x, -(A+D)*y, -(A+D*(a_+w)/w)*z])
# initial field as in run_3d.py
g = np.random.default_rng(seed); el = (1, 1, 1) if kind in ('sphere', 'disc') else (1.25, 1., .8) if kind == 'oval' else tuple(float(q) for q in kind.split(','))
b0 = np.exp(-((X/el[0])**2+(Y/el[1])**2+(Z/el[2])**2)/2/W**2); p = b0.astype(np.complex64)
if U > 0:
    q = np.zeros_like(p)
    for _ in range(40):
        d = g.normal(size=3); d /= np.linalg.norm(d); kk = d*np.pi*g.uniform(1, 12)/(1.875*W)
        q += (g.normal()+1j*g.normal())*np.exp(1j*(kk[0]*X+kk[1]*Y+kk[2]*Z+g.uniform(0, 6.283)))
    q *= b0; q *= np.sqrt(np.sum(b0**2)/np.sum(np.abs(q)**2)); p = np.sqrt(1-U)*p+np.sqrt(U)*q
p = (p*np.sqrt(Mt/(np.sum(np.abs(p)**2)*dx**3))).astype(np.complex64)
kv = [2*np.pi*np.fft.fftfreq(n, dx)[(slice(None),)+(None,)*(2-j)] for j in range(3)]; NU = 6.582120e-16*2.99792458e5**2/M_FIELD/3.0856776e16
Vk = jnp.asarray(np.fft.fftn(phiv(X, Y, Z)), jnp.complex64); KV = [jnp.asarray(k, jnp.float32) for k in kv]; MV = 6e10+4.3e6; V0 = jnp.asarray(phiv(X, Y, Z), jnp.float32); GV = [jnp.fft.ifftn(1j*k*Vk).real.astype(jnp.float32) for k in KV]
NR, NP = 60, 32; pr = np.arange(1, NR+1.)[:, None]; pa = 2*np.pi*np.arange(NP)/NP; ring = jnp.asarray(np.stack([pr*np.cos(pa), pr*np.sin(pa), 0*pr*pa]), jnp.float32)
edge = BOX/2; sp = jnp.asarray(np.minimum(np.where(R > .75*edge, ((R-.75*edge)/(.25*edge))**2*20, 0), 60), jnp.float32)
bins = np.arange(0, edge, 2.); nb = len(bins); ri = jnp.asarray(np.minimum((R/2).astype(int), nb).ravel())
w8 = jnp.asarray(np.clip((8+dx/2-R)/dx, 0, 1), jnp.float32); w25 = jnp.asarray(np.clip((25+dx/2-R)/dx, 0, 1), jnp.float32)

def segment(t0, t1, psi, stars=None, dt_goal=None, c0=np.zeros(6)):
    """one time segment (Gyr); records M8, M25 and the mass profile, follows stars if given"""
    dt_goal = dt_goal or DT
    par = {'physics': {'hydro': False, 'particles': False, 'cosmology': False, 'quantum': True, 'gravity': True, 'external_potential': True},
           'domain': {'box_size': BOX, 'resolution_base': n, 'resolution_multiplier': 1}, 'quantum': {'m_22': M_FIELD/1e-22},
           'output': {'save': False, 'num_checkpoints': 1}, 'time': {'start': t0/GY, 'end': t1/GY, 'safety_factor': 1.}}
    sim = jaxion.Simulation(par); par['time']['safety_factor'] = dt_goal/(sim.m_per_hbar/6*dx*dx); sim = jaxion.Simulation(par)
    nt = sim.nt; S = sim.state; S['psi'] = jnp.asarray(psi); S['V_ext'] = jnp.asarray(phiv(X, Y, Z), jnp.float32)
    S['i'] = jnp.array(0); S['m8'] = jnp.zeros(nt); S['m25'] = jnp.zeros(nt); S['pro'] = jnp.zeros(nb+1)
    S['c'] = jnp.asarray(c0, jnp.float32); S['cs'] = jnp.zeros((nt, 6))
    if stars is not None: S['st'] = jnp.asarray(stars, jnp.float32); S['ring'] = jnp.zeros((nt, 2, NR, NP), jnp.float32)
    def drift(s, k_sq, dt):
        s['psi'] = s['psi']*jnp.exp(-dt*sp); rho = jnp.abs(s['psi'])**2; i_ = s['i']; W8, W25, RI = w8, w25, ri; ac = jnp.zeros(3)
        if MOD == 'moving':
            ac = jnp.stack([jnp.sum(rho*q) for q in GV])*dx**3/MV; u = s['c'][3:]+dt*ac; s['c'] = jnp.concatenate([s['c'][:3]+dt*u, u]).astype(jnp.float32); s['cs'] = s['cs'].at[i_].set(s['c'])
            s['V_ext'] = (V0+ac[0]*X+ac[1]*Y+ac[2]*Z).astype(jnp.float32)
        s['m8'] = s['m8'].at[s['i']].set(jnp.sum(rho*W8)*dx**3); s['m25'] = s['m25'].at[s['i']].set(jnp.sum(rho*W25)*dx**3)
        s['pro'] = s['pro']+jnp.bincount(RI, rho.ravel(), length=nb+1)*dx**3/nt; s['i'] = s['i']+1
        if 'st' in s:
            P = sim._calc_grav_potential(s, k_sq); gr = [(jnp.roll(P, -1, j)-jnp.roll(P, 1, j))/(2*dx) for j in range(3)]; h = dt/SUB; x, v = s['st'][:3], s['st'][3:]
            C = (ring+BOX/2)/dx-.5; fx, fy = [-map_coordinates(q, C, order=1, mode='nearest')-ac[j] for j, q in enumerate(gr[:2])]
            ca, sa = jnp.asarray(np.cos(pa), jnp.float32), jnp.asarray(np.sin(pa), jnp.float32); s['ring'] = s['ring'].at[i_].set(jnp.stack([fx*ca+fy*sa, -fx*sa+fy*ca]))
            for _ in range(SUB):
                x = x+v*h/2; c = (x+BOX/2)/dx-.5
                v = v+h*(acc(x)-ac[:, None]-jnp.stack([map_coordinates(q, c, order=1, mode='nearest') for q in gr])); x = x+v*h/2
            s['st'] = jnp.concatenate([x, v])
        return s
    sim.custom_kick = lambda s, V, dt: s; sim.custom_drift = drift
    sim.run(); return sim.state, nt
t00 = time.time()
s1, n1 = segment(0, T-6, p)
s2, n2 = segment(T-6, T-4, s1['psi'], c0=s1['c'])
gs = np.random.default_rng(5); r0 = 25*(.12+.86*gs.random(NS)**.75); an = 2*np.pi*gs.random(NS)
prof2 = np.array(s2['pro'][:nb]); vc = lambda r, m: np.sqrt(v2_visible(r)+G*np.interp(r, bins+2, np.cumsum(m))/r); v0 = vc(r0, prof2)
st = np.array([r0*np.cos(an), r0*np.sin(an), 0*r0, -v0*np.sin(an), v0*np.cos(an), 0*r0])
c2 = np.array(s2['c']); s3, n3 = segment(T-4, T, s2['psi'], st, c0=c2)
prof = (prof2*2+np.array(s3['pro'][:nb])*4)/6; f = lambda r: vc(r, prof); st = np.array(s3['st']); z = np.hypot(st[0], st[1]); vr = (st[0]*st[3]+st[1]*st[4])/z; m8 = np.array(s3['m8'])
out = dict(shape=kind, mass_1e9=Mt/1e9, width_kpc=W, disorder=U, seed=seed, n=n, box_kpc=BOX, dt=DT, dev_eilers=deviation(EILERS, f), dev_ou=deviation(OU, f), dev_jiao=deviation(JIAO, f),
           M25_1e9=float(np.mean(s3['m25']))/1e9, v50=float(f(50.)), fluct_M8=float(m8.std()/m8.mean()), sigma_r=float(np.sqrt(np.mean(vr**2))), sigma_z=float(np.sqrt(np.mean(st[5]**2))), held_percent=100*float(np.mean(z < 1.5*r0)))
out['sigma_r_by_start_radius'] = {f'{lo}-{hi}': round(float(np.sqrt(np.mean(vr[(r0 >= lo) & (r0 < hi)]**2))), 1) for lo, hi in ((3, 7), (7, 10), (10, 15), (15, 25))}
CS = np.concatenate([np.array(q['cs']) for q in (s1, s2, s3)]); out['visible'] = MOD; out['centre_v_rms'] = round(float(np.sqrt((CS[-n3:, 3:]**2).sum(1).mean())), 2)
out['seconds'] = round(time.time()-t00); print('RESULT', json.dumps(out), flush=True)
np.savez(f'../results/raw/{kind}_{Mt/1e9:.0f}_{W:.0f}_{U}_{seed}_{n}_{DT}_{MOD}.npz', m8=m8, cs=CS, ring=np.array(s3['ring']), prof2=prof2, st=st, prof=prof, bins=bins, r0=r0, vr=vr, z=z, t=T-4+np.arange(len(m8))*4/len(m8))
