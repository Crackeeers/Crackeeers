import json,sys,csv
from build import rows,norm
from check import check,unique,require
def load():
 index={}
 for r in rows('mapping'):index.setdefault(r['place'],[]).append(r)
 return index
def apply(x,index):
 r=x['result'];review=[]
 for t in r['trips']:
  for node in t['nodes']:
   name=norm(node['place']); options=index.get(name,[])
   previous=node.pop('admin_code',None);basis=node.pop('mapping_basis',None)
   if previous or basis:node['prior_mapping']=[previous,basis]
   node['mapping_candidates']=options
   status=options[0]['status'] if options else 'unmatched'
   if any(p in name for p in ['泸沽湖','青海湖']):status='boundary'
   if name=='海南':status='province_or_prefecture'
   fact=node.get('facts',{}).get('province') or {};prov=fact.get('value')
   if status=='standard' and ((previous and previous!=options[0]['code']) or (prov and not options[0]['province'].startswith(str(prov))) or fact.get('conflict')):status='conflict'
   if status=='standard':
    node['admin_code']=options[0]['code'];node['mapping_basis']='337:exact_full_name'
   else:
    review.append([r['note_id'],t['trip_id'],node['id'],node['place'],status,'|'.join(a['code'] for a in options)])
    r['flags'].append('geo:'+t['trip_id']+'/'+node['id']+':'+status)
   node['mapping_status']=status
 check(x)
 return review
if __name__=='__main__':
 idx=load()
 with open(sys.argv[1],encoding='utf-8-sig') as f,open(sys.argv[2],'x',encoding='utf8') as out,open(sys.argv[3],'x',encoding='utf-8-sig',newline='') as h:
  w=csv.writer(h);w.writerow(['note_id','trip_id','node_id','place','reason','candidates'])
  for line in f:
   x=json.loads(line,object_pairs_hook=unique,parse_constant=lambda _:require(False,'nonfinite'))
   w.writerows(apply(x,idx));out.write(json.dumps(x,ensure_ascii=False)+'\n')
