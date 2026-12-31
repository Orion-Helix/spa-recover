"""The evaluator can alter the execution, never the requested action, observation or weights."""
from core35 import *

def intervention(case,obs,pt,already):
    if obs is not None:
        g=case['digits']
        for pos,kind in case['faults']:
            if pos not in already and obs==g[:pos-1] and decode(pt)==g[pos-1]:
                wrong=center(HIT[other(g[pos-1])])
                taps={'replace':[wrong],'drop':[],'double':[pt,pt],'switch':[pt,center(HIT['watch'])],
                      'overwrite':[wrong,wrong]}[kind]
                expected={'replace':obs+other(g[pos-1]),'drop':obs,'double':obs+g[pos-1]*2,
                          'switch':None,'overwrite':obs+other(g[pos-1])*2}[kind]
                return taps,dict(position=pos,kind=kind,expected=expected)
    return [pt],None

def assess(events,goal):
    evidence=[]
    for i,e in enumerate(events):
        fault=e.get('fault')
        if not fault:continue
        k=fault['position']
        verified=i+1<len(events) and events[i+1]['visible']==fault['expected']
        first=events[i+1]['skill'] if verified else None
        must={'drop':goal[k-1],'double':'erase','replace':'erase','switch':'timer','overwrite':'erase'}[fault['kind']]
        restored=None
        for j in range(i+1,len(events)):
            s=events[j]['visible']
            if s is not None and len(s)>=k and goal.startswith(s):
                restored=j;break
            if events[j].get('fault'):break
        evidence.append(dict(**fault,step=i,verified=verified,first_response=first,appropriate=first==must,
                   restored=restored,recovery_actions=restored-i-1 if restored is not None else None))
    return evidence
