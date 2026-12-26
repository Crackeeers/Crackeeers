from benchmark import score, links, seq, evaluate
assert seq('')==[] and seq('∅')==['∅']
assert not links(seq('甲→∅→乙'))
assert links(seq('甲→乙→甲'))=={('甲','乙'),('乙','甲')}
assert score([],[])[:4]==(1.,1.,1.,1)
assert score([],['∅'])[:4]==(1.,1.,1.,0)
assert score(['甲','乙'],['乙','甲'])[:4]==(1.,0.,0.5,0)
assert score(['甲','乙','甲'],['甲','乙'])[2]==.8
r=dict(编号='1',方法='A',参照='甲',预测='甲')
for bad in ([r,r],[r,dict(r,方法='B',参照='乙')],[r,dict(r,方法='B',编号='2')]):
    try: list(evaluate(bad))
    except ValueError: pass
    else: raise AssertionError('bad record accepted')
print('10 benchmark checks passed')
