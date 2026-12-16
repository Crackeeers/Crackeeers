import csv,collections,unicodedata,json
from pathlib import Path
A=Path(__file__).resolve().parents[1]/'assets'
def rows(f):
 with open(A/(f+'.csv'),encoding='utf-8-sig') as h:yield from csv.DictReader(h)
def save(name,header,values):
 with open(A/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(values)
def norm(s):return ''.join(unicodedata.normalize('NFKC',s).split())
if __name__=='__main__':
 master={r['admin_code']:r for r in rows('337')};old={r['city_code']:r['city_name_standard'] for r in rows('297')}
 assert len(master)==337 and len(old)==297 and old.keys()<=master.keys()
 extra='兴安 锡林郭勒 阿拉善 延边 大兴安岭 恩施 湘西 阿坝 甘孜 凉山 黔西南 黔东南 黔南 楚雄 红河 文山 西双版纳 大理 德宏 怒江 迪庆 阿里 临夏 甘南 海北 黄南 海南 果洛 玉树 海西 昌吉 博尔塔拉 巴音郭楞 阿克苏 克孜勒苏 喀什 和田 伊犁 塔城 阿勒泰'.split()
 assert len(extra)==len(set(master)-set(old))
 idx=collections.defaultdict(lambda:collections.defaultdict(set));alias={};unresolved=[]
 def add(x,c,src):
  if c in master and norm(x):idx[norm(x)][c].add(src)
  else:unresolved.append([x,c,src])
 for c,r in master.items():
  full=r['city_name'];short=old[c] if c in old else next(x for x in extra if full.startswith(x))
  for k in {short,full,short+'州' if r['admin_level']=='自治州' else full}:
   if k=="海南":continue
   assert k not in alias or alias[k]==c
   alias[k]=c;add(k,c,'standard' if k==full else 'short')
 for f in 'city_direct_mapping admin_backfill_mapping scenic_backfill_mapping hotel_backfill_mapping transport_mapping'.split():
  for r in rows('source/'+f):add(r['name'],alias.get(r['city_297'],r['city_297']),f)
 for r in rows('source/poi_candidates'):add(r['name'],r['code'],'qunar_candidate')
 for r in rows('source/scenic_raw_from_sheets'):
  k=r['city_raw'].strip();c=alias.get(k)
  if c and r['province'] and master[c]['province'].startswith(r['province']):add(r['scenic_name'],c,'scenic_raw')
  else:unresolved.append([r['scenic_name'],k,'scenic_raw'])
 for line in ['朝阳区 北京 长春','鼓楼区 南京 福州 开封 徐州','西湖区 杭州 南昌','市中区 济南 枣庄 乐山 内江','泸沽湖 丽江 凉山','青海湖 海南州 海北 海西','迪庆 香格里拉 香格里拉市 德钦县','甘孜 康定 康定市 稻城 稻城县 新都桥','阿坝 九寨沟 九寨沟县 若尔盖 松潘县 马尔康','大理 大理市 大理古城 洱海','西双版纳 景洪 景洪市','海西 茶卡盐湖 德令哈 格尔木','阿勒泰 喀纳斯 布尔津县','伊犁 伊宁 伊宁市 那拉提','延边 延吉 延吉市','湘西 凤凰县','恩施 恩施市','凉山 西昌 西昌市','黔东南 凯里市 西江千户苗寨']:
  a,*b=line.split()
  if a in ['朝阳区','鼓楼区','西湖区','市中区','泸沽湖','青海湖']:
   for city in b:add(a,alias[city],'review_seed')
  else:
   for place in b:add(place,alias[a],'review_seed')
 risk={norm(r['ambiguous_text']) for r in rows('source/ambiguity_rules')}|set('海南 吉林 兴安 阿里 朝阳 中山 西湖 泸沽湖 青海湖 香格里拉'.split())
 result=[];count=collections.Counter()
 for k,cs in sorted(idx.items()):
  status='multi' if len(cs)>1 else 'risk' if k in risk else 'standard' if k in alias and master[alias[k]]['city_name']==k else 'candidate'
  count[status]+=1
  for c,s in sorted(cs.items()):result.append([k,c,master[c]['city_name'],master[c]['province'],int(c in old),status,'|'.join(sorted(s))])
 header=['place','code','city','province','in_297','status','source']
 save('mapping',header,result);save('conflicts',header,[r for r in result if r[5] in ('multi','risk')]);save('unresolved',['name','raw_location','source'],unresolved)
 print(count,len(result),len(unresolved));print([(x,idx[x]) for x in ['海南','大理','大理白族自治州','泸沽湖','鼓楼区']])
