import sqlite3, sys, re, collections, bisect
db=sys.argv[1]; nsteps=int(sys.argv[2]); skip=int(sys.argv[3]) if len(sys.argv)>3 else 10
c=sqlite3.connect(db)
tabs={r[0] for r in c.execute("select name from sqlite_master where type='table'")}
K=c.execute("""select k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.registersPerThread,
 k.staticSharedMemory,k.dynamicSharedMemory,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName order by k.start""").fetchall()
def func(n):
    m=re.search(r'parallelFor\w*<\(int\)\d+, (?:void )?([A-Za-z_0-9:]+)\(',n)
    if m: return m.group(1)
    m=re.search(r'ParallelFor<(?:void )?(OMEGA::[A-Za-z_0-9:]+)',n)
    if m: return m.group(1)
    m=re.search(r'(OMEGA::[A-Za-z_0-9:]+)',n)
    return m.group(1) if m else n[:60]
def fam(f):
    p=f.split('::')
    return p[1] if len(p)>1 and p[0]=='OMEGA' else f
mem=[]
for t in ('CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'):
    if t in tabs: mem+= [(a,b,t[-6:]) for a,b in c.execute(f"select start,end from {t}")]
mem.sort()
# anchor: function launched exactly nsteps times, with largest total time
cnt=collections.defaultdict(list)
for k in K: cnt[func(k[-1])].append(k)
cands=[(sum(x[1]-x[0] for x in v),f) for f,v in cnt.items() if len(v)==nsteps]
anchor=max(cands)[1] if cands else None
A=[k[0] for k in cnt[anchor]]
print("anchor kernel:",anchor,"launches",len(A))
lo,hi=skip,len(A)-1      # windows [A[i],A[i+1]) for i in lo..hi-1
W=[(A[i],A[i+1]) for i in range(lo,hi)]
nw=len(W)
tot_wall=sum(b-a for a,b in W)
def clip(s,e,a,b): return max(0,min(e,b)-max(s,a))
ft=collections.defaultdict(float); fc=collections.defaultdict(int); fnt=collections.defaultdict(float); fnc=collections.defaultdict(int)
busy=0; kt=0; nk=0
for a,b in W:
    iv=[]
    for k in K:
        pass
starts=[k[0] for k in K]
for a,b in W:
    i0=bisect.bisect_left(starts,a); i1=bisect.bisect_left(starts,b)
    iv=[]
    for k in K[i0:i1]:
        d=clip(k[0],k[1],a,b); f=func(k[-1])
        ft[fam(f)]+=d; fc[fam(f)]+=1; fnt[f]+=d; fnc[f]+=1; kt+=d; nk+=1; iv.append((k[0],min(k[1],b)))
    iv.sort(); cur_s=cur_e=None
    for s,e in iv:
        if cur_e is None or s>cur_e:
            if cur_e is not None: busy+=cur_e-cur_s
            cur_s,cur_e=s,e
        else: cur_e=max(cur_e,e)
    if cur_e is not None: busy+=cur_e-cur_s
mt=collections.defaultdict(float); mc=collections.defaultdict(int)
for s,e,kind in mem:
    for a,b in W:
        d=clip(s,e,a,b)
        if d: mt[kind]+=d; mc[kind]+=1
step=tot_wall/nw
print(f"steady-state windows: {nw} (skipped first {skip}); mean step wall = {step/1e3:.1f} us")
print(f"GPU busy (kernel union) = {busy/nw/1e3:.1f} us/step = {100*busy/tot_wall:.1f}%   idle/gap = {100*(1-busy/tot_wall):.1f}%   kernels/step = {nk/nw:.1f}   sum kernel time/step = {kt/nw/1e3:.1f} us")
print(f"mean kernel dur = {kt/nk/1e3:.1f} us; memcpy/memset per step:", {k:(round(mt[k]/nw/1e3,1),mc[k]/nw) for k in mt})
print("\nFAMILY (class)               us/step   %step   %busy  kernels/step")
for f,t in sorted(ft.items(), key=lambda x:-x[1]):
    print(f"{f:28s} {t/nw/1e3:8.1f} {100*t/tot_wall:7.2f} {100*t/busy:7.2f} {fc[f]/nw:8.1f}")
print("\nFUNCTION                                          us/step  %step  launches/step  avg us/launch")
for f,t in sorted(fnt.items(), key=lambda x:-x[1])[:int(sys.argv[4]) if len(sys.argv)>4 else 30]:
    print(f"{f[:48]:48s} {t/nw/1e3:8.1f} {100*t/tot_wall:6.2f} {fnc[f]/nw:8.1f} {t/fnc[f]/1e3:10.1f}")
# launch config + theoretical occupancy for Eos & PressureGrad
sm=None
for t in ('TARGET_INFO_GPU',):
    if t in tabs:
        cols=[r[1] for r in c.execute(f"pragma table_info({t})")]
        if 'smCount' in cols: sm=c.execute(f"select smCount from {t}").fetchone()[0]
print("\nSM count:",sm)
seen={}
for k in K:
    f=func(k[-1])
    if fam(f) in ('Eos','PressureGrad') and f not in seen: seen[f]=k
print("EOS / PGF kernels: launch config, theoretical occupancy (2048 thr/SM, 32 blk/SM, 64K regs; smem ignored)")
for f,k in seen.items():
    thr=k[5]*k[6]*k[7]; regs=k[8]
    warps=(thr+31)//32
    regalloc=((regs*32+255)//256*256)*warps
    bl=min(32,2048//thr, 65536//regalloc)
    occ=bl*warps/64
    d=[x[1]-x[0] for x in cnt[f]]
    blocks=k[2]*k[3]*k[4]
    print(f"{f[:44]:44s} grid={blocks} blk={thr} regs={regs} smem={k[9]+k[10]} blocks/SM={bl} theor.occ={100*occ:.0f}% waves={(blocks/(bl*sm)) if sm else 0:.1f} avg={sum(d)/len(d)/1e3:.1f}us n={len(d)}")
