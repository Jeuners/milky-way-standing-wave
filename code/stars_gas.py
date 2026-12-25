"""Do stars and gas damp the wave? Spherical shells with angular momentum as live matter; gas loses radial motion (time tau).
Initial field: 400e9 solar masses, 80 kpc, 20 % disorder. Writes ../results/stars_gas.csv"""
import sys,time,numpy as np
from scipy.linalg import solve_banded
from model import nu,G
v=nu();N=1000;L=400.;dr=L/(N+1);r=dr*np.arange(1,N+1);dt=.0025;T=13.3;S=int(T/dt/.9778);k=.25*v*dt/dr**2
W=np.where(r>300,((r-300)/100)**2*60,0);D=np.exp(-.5*dt*W);ab=np.zeros((3,N),complex);ab[0,1:]=-1j*k;ab[2,:-1]=-1j*k;ab[1]=1+2j*k
def run(live,gasM,tau,U=.2,seed=1,ns=2500,Mw0=4e11,sub=16):
    g=np.random.default_rng(200+seed);b0=r*np.exp(-r*r/2/80**2);x=sum((g.normal()+1j*g.normal())*np.cos(j*np.pi*r/150) for j in range(1,13))*b0
    x*=np.sqrt(np.sum(b0**2)/np.sum(abs(x)**2));p=np.sqrt(1-U)*b0+np.sqrt(U)*x;p=p*np.sqrt(Mw0/(np.sum(abs(p)**2)*dr))
    # disc shells follow the enclosed mass of the 3.3 kpc profile (60e9 total incl. bulge)
    u=.12+(np.arange(ns)+.5)/ns*.85;s=3.3*np.sqrt(u**(2/3)/(1-u**(2/3)));m=np.full(ns,5e10*.85/ns);gas=g.permutation(ns)<ns*gasM/4.25e10
    fix=lambda x:G*(4.3e6*x/np.sqrt(x*x+.01)+1e10*x**3/(x*x+.16)**1.5+(6e9*x**3/(x*x+1)**1.5 if live else 5e10*x**3/(x*x+3.3**2)**1.5))
    def field(p,s):
        q=abs(p)**2*dr;Mw=np.cumsum(q)-q/2
        o=np.argsort(s);cm=np.empty(ns);cm[o]=np.cumsum(m[o])-m[o]/2
        hb=np.bincount(np.clip((s/dr-.5).astype(int),0,N-1),m,N) if live else 0
        Md=(np.cumsum(hb)-hb/2) if live else 5e10*r**3/(r*r+3.3**2)**1.5
        A=q+(hb if live else 0)
        Ph=-G*((Mw+(Md if live else 0))/r+np.cumsum((A/r)[::-1])[::-1]-A/r/2)-G*(1e10/np.hypot(r,.4)+4.3e6/r)+(-G*6e9/np.hypot(r,1) if live else -G*5e10/np.hypot(r,3.3))
        return Ph,Mw,cm
    P,Mw,cm=field(p,s)
    if not live:cm=cm*0;m=m*1e-9
    Lz=np.sqrt((G*(np.interp(s,r,Mw)+cm)+fix(s))*s);w=np.zeros(ns);tr=[];late=None;E=0
    for i in range(S):
        t=i*dt*.9778
        p=p*np.exp(-.5j*dt*P/v)*D;q=(1-2j*k)*p;q[1:]+=1j*k*p[:-1];q[:-1]+=1j*k*p[1:];p=solve_banded((1,1),ab,q,check_finite=False)
        s=np.maximum(s,.05)
        for _ in range(sub):
            h=dt/sub;a=Lz**2/s**3-(G*(np.interp(s,r,Mw)+cm)+fix(s))/s**2;w+=a*h
            if tau: f=np.exp(-h*.9778/tau);E+=np.sum(m[gas]*w[gas]**2)*(1-f*f)/2;w[gas]*=f
            s=s+w*h;b=s<.05;s[b]=.1-s[b];w[b]=-w[b]
        P,Mw,cm=field(p,s);p=p*np.exp(-.5j*dt*P/v)*D
        if t>9.3 and late is None: # fresh cold tracers, as in the earlier test
            ma=Mw.copy();n0=600;gg=np.random.default_rng(5);s0=25*(.12+.86*gg.random(n0)**.75);late=1;Mt=lambda x:G*np.interp(x,r,Mw)+fix(x)+G*np.interp(x,np.sort(s),np.cumsum(m));mean=np.mean(mm[-400:],0);sg=np.sort(s);cg=np.cumsum(m)
            l0=np.sqrt((G*np.interp(s0,r,mean)+fix(s0)+G*np.interp(s0,sg,cg))*s0);x0=s0.copy();w0=np.zeros(n0)
        if late:
            sg=np.sort(s)
            for _ in range(8):
                h=dt/8;w0+=(l0**2/x0**3-(G*np.interp(x0,r,Mw)+fix(x0)+G*np.interp(x0,sg,cg))/x0**2)*h;x0=np.abs(x0+w0*h)+1e-6
        if i%5==0:
            if i==0:mm=[]
            mm.append(Mw.copy())
    M=np.array(mm);n1=len(M);f=lambda x:np.array([np.interp(x,r,q) for q in M]);a8=f(8);a25=f(25);q=lambda z,a,b:z[int(a*n1):int(b*n1)].std()/z[int(a*n1):int(b*n1)].mean()
    Z.append((int(live),gasM/1e9,tau,Mw0/1e9,sub,*(f'{y:.3f}' for y in(q(a8,.15,.38),q(a8,.38,.7),q(a8,.7,1))),f'{np.sqrt(np.mean(w0**2)):.1f}',f'{100*np.mean(x0<1.5*s0):.0f}',f'{E/(6e10*2e4):.2f}'))
Z=[]
for a in (dict(live=True,gasM=0,tau=0,Mw0=1e6),dict(live=False,gasM=0,tau=0),dict(live=True,gasM=0,tau=0),dict(live=True,gasM=1e10,tau=.1),dict(live=True,gasM=3e10,tau=.1)):run(**a)
import csv
with open('../results/stars_gas.csv','w') as f:
    w_=csv.writer(f);w_.writerow('live,gas_1e9,tau_gyr,initial_field_1e9,substeps,fluct_M8_2to5,fluct_M8_5to9,fluct_M8_9to13,sigma_r_new_stars,held_percent,radiated_relative'.split(','));w_.writerows(Z)
