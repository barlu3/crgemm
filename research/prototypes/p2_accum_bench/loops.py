import re,sys,collections
txt=open('bench.s').read().split('\n')
def func(V,M,NR,MB):
    name=f'__Z4gemmILi{V}ELi{M}ELi{NR}ELi{MB}EEvRK3DatPfPa'
    st=[i for i,l in enumerate(txt) if l.endswith(f'<{name}>:')][0]
    en=st+1
    while en<len(txt) and not re.match(r'^[0-9a-f]{16} <',txt[en]): en+=1
    return txt[st+1:en]
def loop(V,M,NR,MB):
    ins=[]; lab={}
    for l in func(V,M,NR,MB):
        m=re.match(r'^<(L\d+)>:',l)
        if m: lab[m.group(1)]=len(ins); continue
        m=re.match(r'^\s*[0-9a-f]+:\s+(\S+)\s*(.*)$',l)
        if m: ins.append((m.group(1),m.group(2)))
    best=None; key={0:'eor',1:'tbl'}.get(V,'sdot')
    for i,(op,args) in enumerate(ins):
        m=re.search(r'<(L\d+)>',args)
        if m and (op.startswith('b.') or op in('cbnz','cbz','tbnz','tbz','b')) and lab[m.group(1)]<=i:
            body=ins[lab[m.group(1)]:i+1]
            if any(o.startswith(key) for o,_ in body) and (best is None or len(body)<len(best)): best=body
    return best
V,M,NR,MB=map(int,sys.argv[1:5]); b=loop(V,M,NR,MB)
c=collections.Counter(o.split('.')[0] for o,_ in b)
print(f'V={V} M={M} NR={NR} MB={MB}: loop insns={len(b)} per pair-block={len(b)/(MB*NR):.2f}'); print(' ',dict(c.most_common()))
