import sys, collections
import numpy as np
rows=collections.defaultdict(list)
for N in (32,60):
    for l in open(f'out/acc_N{N}.txt'):
        t=l.split()
        rows[(t[1],int(t[2]))].append([float(x) for x in t[3:]]) if False else rows[(t[1],int(t[2]))].append((int(t[3]),)+tuple(float(x) for x in t[4:]))
# row: (m, depth, grad, cat, dth, refmax, err)
variants=['float','double','ff','ff_fast','hybrid_ff','hybrid_ff_fast','hybrid_dbl']
dbins=[(200,500),(500,1000),(1000,2000),(2000,4000),(4000,5000.01)]
gbins=[(1,5),(5,25),(25,100),(100,200.01)]
def st(x):
    x=np.array(x); return (np.median(x),x.max()) if len(x) else (np.nan,np.nan)
def f(v): return f"{v:.1e}"
SIG=1e-5
for N in (32,60):
    print(f"\n### N={N}  (edges per variant: {len(rows[('double',N)])})")
    for sel,name in ((lambda c:c==2,'baroclinic stepped floor (dTheta=0.01 K)'),(lambda c:c==1,'resting stepped floor'),(lambda c:c==0,'resting same-floor (exactness gate)')):
        print(f"\n{name}: median / max error (m/s2) by depth")
        print("depth m | n | "+" | ".join(variants))
        for lo,hi in dbins:
            cells=[]
            for v in variants:
                R=[r for r in rows[(v,N)] if sel(int(r[3])) and lo<=r[1]<hi]
                cells.append("%s / %s"%tuple(map(f,st([r[6] for r in R]))))
            n=len([r for r in rows[('double',N)] if sel(int(r[3])) and lo<=r[1]<hi])
            print(f"{lo}-{int(hi)} | {n} | "+" | ".join(cells))
        if name.startswith('resting stepped') or name.startswith('baroclinic'):
            print(f"by floor gradient (m/km), all depths: median / max")
            for lo,hi in gbins:
                cells=[]
                for v in variants:
                    R=[r for r in rows[(v,N)] if sel(int(r[3])) and lo<=r[2]<hi]
                    cells.append("%s / %s"%tuple(map(f,st([r[6] for r in R]))))
                n=len([r for r in rows[('double',N)] if sel(int(r[3])) and lo<=r[2]<hi])
                print(f"{lo}-{int(hi)} | {n} | "+" | ".join(cells))
    # relative to signal 1e-5 (baroclinic)
    print("\nbaroclinic: error / 1e-5 m/s2 (median, max) by depth ; and error / own edge max|Tend|")
    for lo,hi in dbins:
        cells=[]
        for v in variants:
            R=[r for r in rows[(v,N)] if int(r[3])==2 and lo<=r[1]<hi]
            a=st([r[6]/SIG for r in R]); b=st([r[6]/r[5] for r in R])
            cells.append(f"{a[0]:.1e}/{a[1]:.1e} ; rel {b[0]:.1e}/{b[1]:.1e}")
        print(f"{lo}-{int(hi)} | "+" | ".join(cells))
    print("\nratio float/ff and ff/double median (baroclinic+resting stepped, all depths)")
    for v in variants:
        R=[r[6] for r in rows[(v,N)] if int(r[3])>0]
        print(v, "median",f(np.median(R)),"p99",f(np.percentile(R,99)),"max",f(max(R)))
