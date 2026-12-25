"""Full 3D calculation (Fourier split-step) without spherical symmetry, flat disc, test stars during the last 4 Gyr.
Usage: python run_3d.py shape(sphere|disc|oval) mass_1e9 width_kpc disorder seed grid_points box_kpc [--header]
Prints one CSV line. shape: field starts round (sphere, disc) or oval; with "sphere" the visible matter is round as well."""
import sys,time,numpy as np
from scipy import fft as F
from scipy.ndimage import map_coordinates
from model import nu,G,v2_visible,deviation,EILERS,OU,JIAO
kind=sys.argv[1];Mt=float(sys.argv[2])*1e9;W=float(sys.argv[3]);U=float(sys.argv[4]);seed=int(sys.argv[5]);n=int(sys.argv[6]);BOX=float(sys.argv[7]);T=13.3
v=nu();dx=BOX/n;ax=((np.arange(n)+.5)*dx-BOX/2).astype(np.float32);X,Y,Z=np.meshgrid(ax,ax,ax,indexing='ij');R=np.sqrt(X*X+Y*Y+Z*Z)
sph=kind=='sphere';b_=.0 if sph else .9;a_=3.3-b_
def phiv(x,y,z):
    q=x*x+y*y;s=q+z*z;d=(s+3.3**2) if sph else q+(a_+np.sqrt(z*z+b_*b_))**2
    return -G*(1e10/np.sqrt(s+.4**2)+5e10/np.sqrt(d)+4.3e6/np.sqrt(s+.01))
def acc(x,y,z):
    q=x*x+y*y;s=q+z*z;A=G*1e10/(s+.16)**1.5+G*4.3e6/(s+.01)**1.5
    if sph:D=G*5e10/(s+3.3**2)**1.5;return -(A+D)*x,-(A+D)*y,-(A+D)*z
    w=np.sqrt(z*z+b_*b_);D=G*5e10/(q+(a_+w)**2)**1.5;return -(A+D)*x,-(A+D)*y,-(A+D*(a_+w)/w)*z
B=phiv(X,Y,Z).astype(np.float32);k=2*np.pi*np.fft.fftfreq(n,dx).astype(np.float32);kz=2*np.pi*np.fft.rfftfreq(n,dx).astype(np.float32)
K2=k[:,None,None]**2+k[None,:,None]**2+k[None,None,:]**2;Kr=k[:,None,None]**2+k[None,:,None]**2+kz[None,None,:]**2;Kr[0,0,0]=1
g=np.random.default_rng(seed);el=(1,1,1) if kind in('sphere','disc') else (1.25,1.,.8)
b0=np.exp(-((X/el[0])**2+(Y/el[1])**2+(Z/el[2])**2)/2/W**2);p=b0.astype(np.complex64)
if U>0:
    q=np.zeros_like(p)
    for _ in range(40):
        d=g.normal(size=3);d/=np.linalg.norm(d);kk=d*np.pi*g.uniform(1,12)/(1.875*W);q+=(g.normal()+1j*g.normal())*np.exp(1j*(kk[0]*X+kk[1]*Y+kk[2]*Z+g.uniform(0,6.283)))
    q*=b0;q*=np.sqrt(np.sum(b0**2)/np.sum(np.abs(q)**2));p=np.sqrt(1-U)*p+np.sqrt(U)*q
p*=np.sqrt(Mt/(np.sum(np.abs(p)**2)*dx**3));p=p.astype(np.complex64)
dt=.005;edge=BOX/2;sp=np.where(R>.75*edge,((R-.75*edge)/(.25*edge))**2*20,0);D=np.exp(-dt/2*np.minimum(sp,60)).astype(np.float32);kin=np.exp(-.5j*v*K2*dt).astype(np.complex64)
bins=np.arange(0,edge,2.);ri=np.minimum((R/2).astype(int),len(bins)).ravel()
def pot():
    rho=(p.real**2+p.imag**2);return F.irfftn(-4*np.pi*G*F.rfftn(rho)/Kr,s=(n,)*3).astype(np.float32),rho
P,rho=pot();P0off=0;S=int(T/.9778/dt);H=[];TT=[];t0=time.time();st=None;Ts=T-4
for s in range(S):
    h=np.exp(-.5j*dt/v*(P+B)).astype(np.complex64)*D;p*=h;p=F.ifftn(F.fftn(p,overwrite_x=True)*kin,overwrite_x=True);P,rho=pot();p*=np.exp(-.5j*dt/v*(P+B)).astype(np.complex64)*D
    t=(s+1)*dt*.9778
    if s%4==0:
        # smooth sphere masses about the galaxy centre
        H.append([float(np.sum(rho*np.clip((r0+dx/2-R)/dx,0,1))*dx**3) for r0 in(8,15,25,50)]+[float(rho.max())]);TT.append(t)
        if t>T-6:
            m=np.bincount(ri,rho.ravel(),len(bins)+1)[:len(bins)]*dx**3;pro=m if 'pro' not in globals() else pro+m;npro=1 if 'npro' not in globals() else npro+1
    if t>Ts:
        if st is None:
            c=np.cumsum(pro/npro);ns=1200;gs=np.random.default_rng(5);r0=25*(.12+.86*gs.random(ns)**.75);an=2*np.pi*gs.random(ns)
            vc=lambda r:np.sqrt(v2_visible(r)+G*np.interp(r,bins+2,c)/r)
            v0=vc(r0);st=np.array([r0*np.cos(an),r0*np.sin(an),0*r0,-v0*np.sin(an),v0*np.cos(an),0*r0])
            if kind=='sphere':fr=0
        gr=[(np.roll(P,-1,i)-np.roll(P,1,i))/(2*dx) for i in range(3)]
        m=6;hh=dt/m
        for _ in range(m):
            st[:3]+=st[3:]*hh/2;c3=(st[:3]+BOX/2)/dx-.5;f=[-map_coordinates(q,c3,order=1,mode='nearest') for q in gr];A=acc(*st[:3])
            for i in range(3):st[3+i]+=(f[i]+A[i])*hh
            st[:3]+=st[3:]*hh/2
H=np.array(H);TT=np.array(TT);L=H[TT>T-4]/1e9;z=np.hypot(st[0],st[1]);vr=(st[0]*st[3]+st[1]*st[4])/z;c=np.cumsum(pro/npro)
f=lambda r:np.sqrt(v2_visible(r)+G*np.interp(r,bins+2,c)/r)
z_=dict(shape=kind,mass_1e9=Mt/1e9,width_kpc=W,disorder=U,seed=seed,n=n,box_kpc=BOX,dev_eilers=deviation(EILERS,f),dev_ou=deviation(OU,f),dev_jiao=deviation(JIAO,f),M25_1e9=L[:,2].mean(),v50=float(f(50.)),fluct_M8=L[:,0].std()/L[:,0].mean(),sigma_r=float(np.sqrt(np.mean(vr**2))),sigma_z=float(np.sqrt(np.mean(st[5]**2))),held_percent=100*float(np.mean(z<1.5*r0)))
import csv,io
b=io.StringIO();w=csv.DictWriter(b,z_.keys())
if '--header' in sys.argv:w.writeheader()
w.writerow({k:round(q,4) if isinstance(q,float) else q for k,q in z_.items()});print(b.getvalue().strip(),flush=True)
