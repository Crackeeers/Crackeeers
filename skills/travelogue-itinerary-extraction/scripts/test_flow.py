from flow_audit import *
s={'P1':'从杭州出发','P2':'入住乌镇的小院','P3':'回到杭州'}
t=[['杭州','origin','P1','从杭州出发'],['嘉兴','lodging','P2','入住乌镇的小院'],['杭州','return','P3','回到杭州']]
a=audit(s,t)
assert a['city_view']==['杭州','嘉兴','杭州'] and not a['flags']
assert locate(s,'P1','入住乌镇的小院')==('other_segment','P2')
assert locate(s,'P2','入住 乌镇的小院')[0]=='format_only'
assert locate(s,'P1','返回南京')[0]=='unsupported'
assert len(audit(s,t*15)['events'])==45
assert 'oscillation' in audit(s,t*15)['flags']
assert 'return_cue' in audit(s,[['杭州','return','P1','从杭州出发']])['flags']
assert reconcile([],['杭州'],['杭州'],dict(events=[],flags=[]))[0]==[]
assert reconcile(['杭州'],[],[],dict(events=[],flags=[]))[0]==['杭州']
print('9 checks passed')
