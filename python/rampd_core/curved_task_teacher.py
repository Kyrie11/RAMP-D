"""Pure certificate-derived finite candidate targets. No neural weights or optimizer."""
from itertools import product
from fractions import Fraction as Q

def generate(certs, *, component_builder=None):
    from rampd_core.curved_branch_reference import INITIAL,PREFIX,TAILS,WORLDS,verify_path,digest
    if set(certs)!={'prefix',*TAILS} or len(certs['prefix'])!=1:raise ValueError('certificate roster')
    end=certs['prefix'][0]['endpoint'];rows=[]
    # Vary obstacle extent independently of receipt and deadline; no future
    # realized world identity in input. All hypothetical world boxes are given.
    for f,b in enumerate((.96,1.02,1.08,1.13,1.18,1.24,1.30,1.36,1.42)):
        worlds={'upper':dict(obstacle=((9.,12.),(-2.5,-b)),opens='1/4'),'lower':dict(obstacle=((9.,12.),(b,2.5)),opens='3/8')}
        pre={w:verify_path(INITIAL,certs['prefix'],[PREFIX],w,world_override=cfg) for w,cfg in worlds.items()}
        tail={o:{w:verify_path(end,certs[o],TAILS[o],w,Q(1),True,world_override=cfg,deadline=Q(4)) for w,cfg in worlds.items()} for o in TAILS}
        for receipt,deadline in product((1,2),(3,4,5)):
            opts=list(product(TAILS,repeat=2)) if receipt==1 else [(w,w) for w in TAILS]
            for choices in opts:
                checks=[tail[o][w] for w,o in zip(worlds,choices)];ok=all(pre[w]['ok'] and c['ok'] for w,c in zip(worlds,checks)) and deadline>=4;bad=deadline<4 or any(c['endpoint_collision_proved'] for c in checks)
                if ok and bad:raise AssertionError('contradictory evidence')
                # If deadline<4, this *fixed duration candidate* is infeasible,
                # not arbitrary continuous control. Unknown verification is masked.
                target=1 if ok else 0 if bad else -1
                m=[None,None]
                if ok:
                    slabs=[z for w,c in zip(worlds,checks) for z in pre[w]['rows']+c['rows']];m=[min(z['road_lower'] for z in slabs),min(z['collision_lower'] for z in slabs)]
                # Fixed prefix/option policy starts exactly at tick 1. T is a
                # separate quantity; general dynamic deferral remains unknown.
                D=1. if ok and deadline==4 else None
                x=[b/2,receipt/4,deadline/5,float(choices[0]=='upper'),float(choices[1]=='upper'),.25/4,.375/4,1/4,3/4]
                row=dict(family=f,split='training' if f%3!=2 else 'validation',inputs=x,receipt=receipt,deadline=deadline,choices=choices,viability=target,margin_components=m,fixed_candidate_decision=D,observation_separation=float(receipt),general_deferral=None,scope='FIXED_CURVED_PREFIX_AND_TWO_TAIL_CANDIDATES',binding=digest(dict(worlds=worlds,receipt=receipt,deadline=deadline,choices=choices,certificate_digest=digest(certs))),formal_sc=False)
                if component_builder is not None:
                    row['component_evidence']=component_builder(certs,worlds,choices,pre,checks,deadline) if ok else None
                rows.append(row)
    return rows

