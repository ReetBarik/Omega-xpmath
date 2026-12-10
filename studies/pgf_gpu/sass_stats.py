import re,collections
txt=open('out/pgf_bench.sass').read()
funcs=re.split(r'\n\s*Function : ',txt)
res={}
for f in funcs[1:]:
    name=f.split('\n',1)[0]
    kind=None
    for k in ('ScanL2F','ScanF','EosF','ProbeF'):
        if k in name: kind=k
    if not kind: continue
    t='?'
    for pat,tn in (('FloatFloatFast','ff_fast'),('FloatFloat','ff'),('IdE','double'),('IfE','float')):
        if pat in name: t=tn; break
    ins=re.findall(r'/\*[0-9a-f]{4,6}\*/\s+(?:@!?U?P\w\s+)?([A-Z0-9_]+)',f)
    c=collections.Counter(i for i in ins)
    res[(kind,t)]=(len(ins),c)
print("kernel   type      static_SASS_instr  FP32(FFMA/FADD/FMUL) FP64(DFMA/DADD/DMUL) LDG STG LDL/STL(local) MUFU")
for (k,t),(L,c) in sorted(res.items()):
    fp=c['FFMA']+c['FADD']+c['FMUL']; dp=c['DFMA']+c['DADD']+c['DMUL']
    print(f"{k:8s} {t:8s} {L:6d}  FP32={fp:5d} (FFMA {c['FFMA']}) FP64={dp:4d} (DFMA {c['DFMA']})  LDG={c['LDG']} STG={c['STG']} LDL={c['LDL']} STL={c['STL']} MUFU={c['MUFU']}")
