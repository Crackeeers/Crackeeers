"""Audit compact responses. Never remove nodes, silently rewrite quotes or invent edges."""
import json,sys,re,unicodedata
from collections import Counter
def unique(items):
 d=dict(items)
 if len(d)!=len(items):raise ValueError('duplicate key')
 return d
def clean(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s))
def locate(s,k,q):
 if not clean(q):return 'missing',''
 if q in s.get(k,''):return 'exact',k
 hits=[p for p,v in s.items() if q in v] if len(clean(q))>=5 else []
 if len(hits)==1:return 'other_segment',hits[0]
 if len(hits)>1:return 'ambiguous',''
 if clean(q) in clean(s.get(k,'')):return 'format_only',k
 return 'unsupported',''
def audit(s,t):
 flags=[];out=[];cities=[]
 for i,(city,role,k,q) in enumerate(t,1):
  state,hit=locate(s,k,q);r=set(role.split('+'));f=[]
  if state!='exact':f.append(state)
  if city in ('?','未知','不详','') or 'unknown' in r:f.append('unknown')
  if not r<=set('origin return arrival visit transfer lodging pass unknown'.split()):f.append('bad_role')
  if len(r)>1:f.append('verify_each_role')
  if 'origin' in r and i>1:f.append('stage_origin')
  if 'return' in r and i<len(t):f.append('intermediate_return')
  if 'return' in r and not re.search('回|返|归|抵家',q):f.append('return_cue')
  if 'lodging' in r and not re.search('住|宿|夜|酒店|宾馆|民宿|客栈|营地|睡|下榻',q):f.append('lodging_cue')
  if re.search('下次|计划|打算|推荐|以前|将要|明天|准备去|路过|途经|建议',q):f.append('context')
  if r!={'pass'} and (not cities or cities[-1]!=city):cities.append(city)
  out.append(dict(order=i,city=city,roles=role,segment=k,quote=q,match=state,located=hit,flags=f))
  flags.extend(f)
 if len(cities)>30:flags.append('long_chain')
 if max(Counter(cities).values(),default=0)>=3:flags.append('revisits')
 if len(cities)>=5 and len(set(cities))==2:flags.append('oscillation')
 return dict(events=out,city_view=cities,flags=sorted(set(flags)))
def reconcile(old,new,prior,report):
 """Independent comparison view only, never used to fabricate role evidence."""
 if old==new:return old,'agree'
 if new==prior and new and report['events'] and not report['flags'] and all(e['match']=='exact' for e in report['events']):
  return new,'two_pass_candidate'
 return old,'legacy_pending_review'
if __name__=='__main__':
 with open(sys.argv[1],encoding='utf-8-sig') as h:
  for line in h:
   x=json.loads(line,object_pairs_hook=unique)
   print(json.dumps(dict(note_id=x['note_id'],trips=[audit(x['sources'],t) for t in x['trips']]),ensure_ascii=False))
