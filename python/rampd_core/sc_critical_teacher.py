"""Finite independently verified policy-table teacher, never an online verifier.
Worlds may have multiple roles; tied witnesses are interchangeable for a token.
Do not mark all unselected worlds negative after arbitrary minimum cover.
"""
from .planning_coverage import signature
from math import isfinite


def witness_roles(rows):
    ids=tuple(rows); base=signature(rows,ids); tokens=[]
    def add(h,p,role,worlds):
        if worlds:tokens.append(dict(history=list(h),policy=p,role=role,witnesses=sorted(worlds)))
    # Include root as well as all public-prefix cells.
    for h in [()]+[h for h,_ in base[2]]:
        subset=[w for w in ids if tuple(rows[w]['history'])[:len(h)]==h]
        add(h,None,'history_coverage',subset)
        for p in base[1]:
            cells={w:rows[w]['policies'][p] for w in subset};good={w:c for w,c in cells.items() if c['verdict']=='PASS'}
            for v,role in [('FAIL','blocker'),('UNKNOWN','unresolved'),('PASS','opportunity')]:add(h,p,role,[w for w,c in cells.items() if c['verdict']==v])
            if good:
                component_sets=[set(c.get('margin_components',{})) for c in good.values()]
                if any(z!=component_sets[0] for z in component_sets):raise ValueError('component roster mismatch')
                for component in sorted(component_sets[0]):
                    vals={w:c['margin_components'][component] for w,c in good.items()}
                    vals={w:v for w,v in vals.items() if v is not None}
                    if not vals:continue
                    if any(type(v) not in (float,int) or not isfinite(v) or v<0 for v in vals.values()):raise ValueError('invalid certified margin component')
                    for fn,role in [(min,'worst'),(max,'best')]:
                        val=fn(vals.values());add(h,p,role+'_margin/'+component,[w for w,v in vals.items() if v==val])
                for field,fn,role in [('margin',min,'worst_certified_margin'),('margin',max,'best_certified_margin'),('completion',min,'earliest_completion'),('completion',max,'latest_completion')]:
                    z=fn(c[field] for c in good.values());add(h,p,role,[w for w,c in good.items() if c[field]==z])
    return dict(tokens=tokens,world_ids=list(ids),scope='FINITE_POLICY_TABLE_TEACHER_NOT_SC',formal_sc=False)


def rank_coverage(teacher,ordered,k):
    ids=teacher['world_ids'];ordered=list(ordered)
    if len(set(ordered))!=len(ordered) or set(ids)!=set(ordered) or type(k) is not int or not 1<=k<=len(ids):raise ValueError('ranking roster')
    selected=set(ordered[:k]);groups={}
    for t in teacher['tokens']:
        q=groups.setdefault(t['role'],[0,0]);q[1]+=1;q[0]+=bool(selected.intersection(t['witnesses']))
    return dict(k=k,roles={r:dict(covered=v[0],total=v[1],recall=v[0]/v[1]) for r,v in groups.items()},all_tokens_covered=all(a==b for a,b in groups.values()),formal_sc=False)
