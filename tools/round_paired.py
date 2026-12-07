#!/usr/bin/env python3
# usage: tools/round_paired.py A1.trace.jsonl,A2... B1.trace.jsonl,B2...  (same replay, same turn order)
# Paired per-turn ratio B/A of tokens per round and round-time tok/s, bootstrap 95 % CI; aggregates only.
import json,sys,math,statistics as st
# paired per-request tokens/round (aggregates only): A,B trace lists; geometric-mean ratio + bootstrap CI
def reqs(p):
    out=[];r=t=0;us=0.0;deep=False
    for l in open(p):
        d=json.loads(l)
        if 'ctx' in d: r=t=0;us=0.0; deep=len(d['ctx'])>=10000
        elif 'end' in d:
            if deep and r: out.append((r,t,us))
        elif d.get('s') in ('M','L'): r+=1;t+=len(d['t']);us+=d['us']
    return out
import random
A=[];B=[]
for a,b in zip(sys.argv[1].split(','),sys.argv[2].split(',')):
    ra,rb=reqs(a),reqs(b); assert len(ra)==len(rb),(len(ra),len(rb)); A+=ra;B+=rb
def ci(lr,name):
    random.seed(1); bs=sorted(st.mean(random.choices(lr,k=len(lr))) for _ in range(2000))
    print(f"  {name}: {100*(math.exp(st.mean(lr))-1):+.1f} % [{100*(math.exp(bs[50])-1):+.1f}, {100*(math.exp(bs[1949])-1):+.1f}]",end="")
lr=[math.log((tb/rb)/(ta/ra)) for (ra,ta,_),(rb,tb,_) in zip(A,B)]
ls=[math.log((tb/ub)/(ta/ua)) for (ra,ta,ua),(rb,tb,ub) in zip(A,B)]
print(f"n={len(lr)}",end=""); ci(lr,"tok/round"); ci(ls,"tok/s round time"); h=len(lr)//2
ci(lr[:h],"half1 tok/round"); ci(lr[h:],"half2 tok/round"); print()
sys.exit()
random.seed(1); bs=sorted(st.mean(random.choices(lr,k=len(lr))) for _ in range(2000))
same=sum(1 for (ra,ta),(rb,tb) in zip(A,B) if ta==tb)
print(f"n={len(lr)} turns, same length {same}; per-turn tok/round ratio geo-mean {100*(math.exp(st.mean(lr))-1):+.1f} % [{100*(math.exp(bs[50])-1):+.1f}, {100*(math.exp(bs[1949])-1):+.1f}]")
