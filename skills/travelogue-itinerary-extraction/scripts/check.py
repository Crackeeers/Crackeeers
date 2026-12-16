import sys,json,csv,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def require(ok,msg):
 if not ok: raise ValueError(msg)
def scope(n,key):
 with open(root/'assets'/f'{n}.csv',encoding='utf-8-sig') as f: a=[r[key] for r in csv.DictReader(f)]
 require(len(a)==len(set(a))==n,'bad master')
 return set(a)
maps={'337':scope(337,'admin_code'),'297':scope(297,'city_code')}
require(maps['297']<=maps['337'],'master conflict')
def unique(items):
 d=dict(items);require(len(d)==len(items),'duplicate key');return d
def check(obj,views=False):
 s=obj['sources'];r=obj['result'];flags=r['flags']
 require(set(r)=={'note_id','trips','flags','status'} and isinstance(r['note_id'],str) and r['note_id'].strip(),'root')
 require(isinstance(flags,list) and all(isinstance(x,str) for x in flags),'flags')
 flags=flags.copy()
 ts=r['trips'];status=r['status']
 require(isinstance(ts,list) and ((status=='actual' and ts) or (status=='non_trip' and not ts) or (status=='review' and flags)),'status')
 def evidence(e):
  require(isinstance(e,list) and e,'missing evidence')
  for item in e:
   require(isinstance(item,list) and len(item)==2,'quote shape')
   k,v=item;require(k in s and isinstance(v,str) and v.strip() and v in s[k],'unsupported quote')
 def facts(f):
  require(isinstance(f,dict),'facts')
  for k,x in f.items():
   if x is None:continue
   if x['value'] is not None:evidence(x['evidence'])
   if x.get('conflict'):flags.append('conflict:'+k)
 def ids(a,key):
  require(isinstance(a,list),'array')
  b=[x[key] for x in a];require(all(isinstance(v,str) and v.strip() for v in b) and len(b)==len(set(b)),'bad id');return b
 ids(ts,'trip_id');out=[]
 for t in ts:
  facts(t['context']);ns=t['nodes'];keys=ids(ns,'id');require(keys or status=='review','missing nodes')
  stops=[]
  for n in ns:
   evidence(n['evidence']);facts(n.get('facts',{}));roles=n['roles']
   require(isinstance(n['place'],str) and n['place'].strip() and isinstance(roles,list) and roles and len(set(roles))==len(roles) and set(roles)<=set('origin return visit transfer lodging arrival pass unknown'.split()),'node')
   for role,quotes in n.get('role_evidence',{}).items():
    require(role in roles,'unknown role evidence');evidence(quotes)
   if len(roles)>1 and set(roles)!=set(n.get('role_evidence',{})):flags.append('role_review:'+t['trip_id']+'/'+n['id'])
   if set(roles)=={'pass'}:continue
   c=n.get('admin_code')
   if c is not None:require(re.fullmatch('[0-9]{6}',c) and n.get('mapping_basis','').strip(),'mapping')
   if c not in maps['337'] or 'unknown' in roles:flags.append('review:'+t['trip_id']+'/'+n['id'])
   stops.append((n['id'],None if 'unknown' in roles else c,'visit' in roles))
  adj=set(zip([x[0] for x in stops],[x[0] for x in stops][1:]))
  for group in ('pois','legs'):
   ids(t[group],'id')
   for a in t[group]:
    evidence(a['evidence']);facts(a.get('facts',{}))
    if group=='pois':require(a['node_id'] in keys and a['place'].strip(),'poi')
    else:require((a['from_id'],a['to_id']) in adj,'leg gap')
  rec={'trip_id':t['trip_id'],'context':t['context'],'pois':t['pois'],'legs':t['legs'],'master_chain':[dict(n,visit_order=i,in_337=n.get('admin_code') in maps['337'],in_297=n.get('admin_code') in maps['297']) for i,n in enumerate(ns,1)]}
  if not views:
   out.append(rec)
   continue
  for label,m in maps.items():
   chain=[];vis=[]
   for _,c,v in stops:
    if c not in m:chain.append(None);vis.append(None);continue
    if not chain or chain[-1]!=c:chain.append(c)
    if v:vis.append(c)
   rec[label]={'stops':chain,'visit_events':vis,'observed_edges':[[a,b] for a,b in zip(chain,chain[1:]) if a and b and a!=b],'known_visit_cities':len(set(vis)-{None})}
  out.append(rec)
 return dict(note_id=r['note_id'],status=status,flags=flags,trips=out)
if __name__=='__main__':
 failed=0
 for i,line in enumerate(open(sys.argv[1],encoding='utf-8-sig'),1):
  try:print(json.dumps(check(json.loads(line,object_pairs_hook=unique,parse_constant=lambda x:require(False,'nonfinite')),views='--views' in sys.argv),ensure_ascii=False))
  except Exception as e:failed=1;print(json.dumps(dict(line=i,error=str(e)),ensure_ascii=False),file=sys.stderr)
 sys.exit(failed)
