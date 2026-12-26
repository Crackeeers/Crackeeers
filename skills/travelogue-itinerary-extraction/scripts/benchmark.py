"""Score paired city chains. Input is local CSV, Chinese headers, no network calls."""
import csv
from collections import defaultdict
from statistics import mean
import argparse
from pathlib import Path

def seq(value):
    return [x.strip() for x in value.split('→') if x.strip()]

def links(path):
    return {(a,b) for a,b in zip(path,path[1:]) if a!=b and '∅' not in (a,b)}

def f1(a,b):
    return 2*len(a & b)/(len(a)+len(b)) if a or b else 1.0

def score(ref,hyp):
    er,ep=links(ref),links(hyp)
    a,b=([c for c in s if c!='∅'] for s in (ref,hyp))
    dp=[0]*(1+len(b))
    for x in a:
        new=[0]
        for j,y in enumerate(b):
            new.append(dp[j]+1 if x==y else max(dp[j+1],new[-1]))
        dp=new
    dice=2*dp[-1]/(len(a)+len(b)) if a or b else 1.
    return f1(set(a),set(b)),f1(er,ep),dice,int(ref==hyp),len(er&ep),len(er)+len(ep)

def evaluate(rows):
    groups=defaultdict(dict)
    gold={}
    for row in rows:
        key,m=row['编号'].strip(),row['方法'].strip()
        a,b=seq(row['参照']),seq(row['预测'])
        if not key or not m or key in groups[m] or gold.setdefault(key,a)!=a:
            raise ValueError('Missing ID/method, duplicate pair or inconsistent reference')
        groups[m][key]=score(a,b)
    if not groups:
        raise ValueError('Empty input')
    for method,records in groups.items():
        if set(records)!=set(gold):
            raise ValueError('All methods must have the same IDs')
        cols=list(zip(*records.values()))
        totals=sum(cols[5])
        yield [method,len(records),sum(cols[3])]+[f'{100*mean(v):.4f}' for v in cols[:4]]+[f'{200*sum(cols[4])/totals:.4f}' if totals else '']

def write(inp,out):
    with Path(inp).open(encoding='utf-8-sig',newline='') as f:
        result=list(evaluate(csv.DictReader(f)))
    with Path(out).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['方法','篇数','整链匹配篇数','节点F1','有向边F1','序列Dice','整链完全匹配率','微平均边F1'])
        w.writerows(result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input_csv')
    p.add_argument('output_csv')
    a=p.parse_args()
    write(a.input_csv,a.output_csv)
