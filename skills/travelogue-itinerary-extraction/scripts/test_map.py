from map_nodes import *
from build import A
idx=load()
assert len([k for k,v in idx.items() if v[0]['status']=='standard'])==337
for k in ['鼓楼区','朝阳区','泸沽湖']:assert len(idx[k])>=2
x=json.loads((A/'examples/demo.jsonl').read_text(encoding="utf8"))
ns=x['result']['trips'][0]['nodes']
for n,p in zip(ns,['南京市','昆明市','大理白族自治州','丽江市','昆明市','南京市']):
 n.pop('admin_code');n.pop('mapping_basis');n['place']=p
assert not apply(x,idx)
y=check(x,True)['trips'][0]
assert len(y['337']['observed_edges'])==5 and len(y['297']['observed_edges'])==3 and y['297']['stops'][2] is None
for p in ['海南','大理','鼓楼区','泸沽湖','青海湖','某未知站','香格里拉市']:
 ns[2]['place']=p;assert apply(x,idx) and not ns[2].get('admin_code')
print('OK')
