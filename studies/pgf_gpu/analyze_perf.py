import re, collections, statistics as S
data=collections.defaultdict(list)  # (what,var,N,E)->list of dict
peaks=collections.defaultdict(list)
for N in (32,60):
    for r in (1,2,3):
        for l in open(f'out/perf_N{N}_run{r}.txt'):
            if l.startswith('PEAK'):
                for k,v in re.findall(r'(\w+)=([\d.]+)',l): peaks[k].append(float(v))
            if l.startswith('RESULT'):
                t=l.split(); what=t[1]; d=dict(x.split('=') for x in t[2:])
                key=(what,d['variant'],int(d['N']),int(d['E']))
                data[key].append({k:float(v) for k,v in d.items() if k!='variant'})
print("PEAKS (3 launches):",{k:(min(v),max(v)) for k,v in peaks.items()})
Es=sorted({k[3] for k in data if k[2]==32})
def g(key,f):
    v=[x[f] for x in data[key]]; return v
def fmt(v,p=2): return f"{S.median(v):.{p}f} [{min(v):.{p}f}-{max(v):.{p}f}]"
for N in (32,60):
    Es=sorted({k[3] for k in data if k[2]==N})
    print(f"\n## N={N}: scan, median-of-20 ns per edge: median over 3 launches [min-max over launches]; per-edge-layer ps = /N*1000")
    print("E | "+" | ".join(["double","float","ff","ff_fast"]))
    for E in Es:
        row=[]
        for v in ["double","float","ff","ff_fast"]:
            row.append(fmt(g(('scan',v,N,E),'med_ns_edge'),2))
        print(f"{E} | "+" | ".join(row))
    print(f"\nmin-of-20 ns/edge (best launch)")
    for E in Es:
        print(f"{E} | "+" | ".join(f"{min(g(('scan',v,N,E),'min_ns_edge')):.2f}" for v in ["double","float","ff","ff_fast"]))
    print(f"\nspeedup vs double (median ns/edge, median over launches)")
    for E in Es:
        d=S.median(g(('scan','double',N,E),'med_ns_edge'))
        print(f"{E} | "+" | ".join(f"{d/S.median(g(('scan',v,N,E),'med_ns_edge')):.2f}x" for v in ["float","ff","ff_fast"]))
    print(f"\nGB/s (unique read+write bytes / median time); scanL2 = same kernel on a cache-resident pool (compute-only); probe = load-only streaming kernel")
    for E in Es:
        row=[]
        for v in ["double","float","ff","ff_fast"]:
            gb=S.median(g(('scan',v,N,E),'GBps_med')); l2=S.median(g(('scanL2',v,N,E),'med_ns_edge')); pr=S.median(g(('probe',v,N,E),'med_ns_edge')); sc=S.median(g(('scan',v,N,E),'med_ns_edge'))
            row.append(f"{gb:.0f} GB/s; L2-resident {l2:.2f} ns = {l2/sc*100:.0f}% of scan; probe {pr:.2f}")
        print(f"{E} | "+" | ".join(row))
    print(f"\nEOS (ff / ff_fast / double) per edge ns, 2*N cells; hybrid total = EOS + double scan")
    for E in Es:
        sc=S.median(g(('scan','double',N,E),'med_ns_edge'))
        row=[]
        for v in ["hybrid_ff","hybrid_ff_fast","hybrid_dbl"]:
            e=S.median(g(('eos_'+v,v,N,E),'med_ns_edge')); row.append(f"{v}: eos {e:.2f} + scan {sc:.2f} = {e+sc:.2f} ns ({(e+sc)/sc:.2f}x of double scan)")
        print(f"{E} | "+" | ".join(row))
