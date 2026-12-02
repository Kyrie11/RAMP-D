"""Bounded sampled kinematic proposal with V3 first-displacement hazard.
Not a driver model, protocol implementation, continuous certificate, or hard support.
Only explicitly declared action alternatives are represented. Missing/pruned mass
is recorded, not renormalized. States are hypothetical, never logged futures.
"""
from dataclasses import dataclass, replace
from itertools import product
import math
from .reversible_response import ReversibleResponse
from ..datasets.response_path import condition_sample
from ..datasets.response_evidence import projected_gap
from ..datasets.response_clock import sampled_condition_span
import torch
import numpy as np

DT=.1
HORIZON=30
THRESHOLD=.5

@dataclass(frozen=True)
class Actor:
    x: float
    y: float
    heading: float
    v: float
    length: float=4.5
    width: float=1.8
    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.x,self.y,self.heading,self.v,self.length,self.width)) or self.v<0 or min(self.length,self.width)<=0:
            raise ValueError('actor state')
    def proxy(self):
        return dict(x=self.x,y=self.y,heading=self.heading,length=self.length,width=self.width,vx=self.v*math.cos(self.heading),vy=self.v*math.sin(self.heading),valid=True)

@dataclass(frozen=True)
class Action:
    acceleration: float
    curvature: float=0.
    weight: float=1.
    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.acceleration,self.curvature,self.weight)) or self.weight<=0 or abs(self.acceleration)>6 or abs(self.curvature)>.3:
            raise ValueError('declared motion action')


def advance(s,a):
    """Sampled constant-acceleration/curvature arc, with no reverse motion.
    No speed clipping beyond zero; stop exactly within tick if necessary.
    This is numerical proposal dynamics, not interval bicycle dynamics.
    """
    t=min(DT,s.v/(-a.acceleration)) if a.acceleration<0 else DT
    travel=s.v*t+.5*a.acceleration*t*t;v=max(0.,s.v+a.acceleration*t)
    h=s.heading+a.curvature*travel
    # midpoint sinc form stable for small curvature
    z=(h-s.heading)/2;factor=math.sin(z)/z if z else 1.
    return replace(s,x=s.x+travel*factor*math.cos(s.heading+z),y=s.y+travel*factor*math.sin(s.heading+z),heading=h,v=v)


def hit(s,anchor):return math.hypot(s.x-anchor.x,s.y-anchor.y)>=THRESHOLD


def partition_actions(s,anchor,actions,*,first_hit,probability):
    """Allocate hazard mass exactly once to feasible sampled first-hit class.
    Conditional allocation WITHIN each class is a declared action prior.
    If class absent, its mass is unrepresented (not reassigned to other class).
    Moving-at-anchor/previously-hit actors use only the action prior (p=None).
    """
    if not actions:raise ValueError('empty action roster')
    if probability is not None and (not math.isfinite(probability) or not 0<=probability<=1):raise ValueError('probability')
    groups={False:[],True:[]}
    for a in actions:
        n=advance(s,a);groups[hit(n,anchor) and not first_hit].append((n,a))
    if probability is None or first_hit:
        all_actions=groups[False]+groups[True];z=sum(a.weight for n,a in all_actions)
        return [(n,first_hit or hit(n,anchor),a.weight/z) for n,a in all_actions],0.
    out=[];lost=0.
    for b,p in ((False,1-probability),(True,probability)):
        g=groups[b]
        if not g:lost+=p;continue
        z=sum(a.weight for n,a in g)
        out.extend((n,b,p*a.weight/z) for n,a in g if p>0)
    return out,lost


def static_features(inputs):
    """Exact V3 cutoff feature order, without offline_reference access."""
    import numpy as np
    z=inputs;leads=z['leader_candidates'];q=leads[0] if leads else {};hist=z['history'];lh=q.get('history',{})
    def scaled(x,scale):return [0.,0.] if x is None else [float(np.clip(x/scale,-3,3)),1.]
    return [float(bool(leads)),float(bool(q.get('shared_lane_hypotheses'))),min(len(leads),4)/4,float(z['leader_candidates_truncated']),min(len(z['lane_hypotheses']),4)/4,float(z['lane_candidates_truncated'])]+scaled(q.get('projected_gap_m'),35)+scaled(q.get('relative_speed_mps'),10)+scaled(hist.get('stationary_age_lower_s'),3)+[float(hist.get('age_left_censored',False))]+scaled(hist.get('speed_mps'),.3)+scaled(hist.get('accel_proxy_mps2'),2)+scaled(hist.get('history_motion_m'),.5)+scaled(lh.get('speed_mps'),5)+scaled(lh.get('accel_proxy_mps2'),2)+scaled(lh.get('history_motion_m'),1)


def leader_features(paths,H=None):
    import numpy as np
    H=(len(paths[0]) if paths else 1) if H is None else H;d=np.zeros((H,48),dtype=np.float32)
    for i,vals in enumerate(paths):
        if i>=4 or len(vals)!=H:raise ValueError('leader roster')
        ages=sampled_condition_span([v['opening_proxy'] if v is not None else None for v in vals])
        for j,v in enumerate(vals):
            if v is None:continue
            def scale(x,s):return 0. if x is None else float(np.clip(x/s,-3,3))
            d[j,i*9:(i+1)*9]=[1.,float(v['related']),scale(v['gap_m'],35),scale(v['opening_m'],5),scale(v['longitudinal_speed_mps'],10),float(v['opening_proxy'] is True),float(v['opening_proxy'] is not None),ages[j]/3.,float(v['longitudinal_speed_mps'] is not None)]
    return d


class V3Checkpoint:
    """Load the actual leader-only V3 checkpoint. No signal/awareness inputs:
    the selected checkpoint was never trained for inferred awareness.
    """
    def __init__(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['kind']!='reversible_oracle' or ck['review_only'] is not True or ck['static_dim']!=25 or ck['dynamic_dim']!=48:raise ValueError('V3 review checkpoint contract')
        self.model=ReversibleResponse(25,48);self.model.load_state_dict(ck['state_dict']);self.model.eval();self.source=ck['source_sha256']
    @torch.no_grad()
    def probabilities(self,features,sequences):
        return self.model(torch.tensor(features,dtype=torch.float32),torch.as_tensor(np.asarray(sequences),dtype=torch.float32))[:,-1].sigmoid().tolist()


def footprint(s):
    from shapely.geometry import Polygon
    c,si=math.cos(s.heading),math.sin(s.heading)
    return Polygon([(s.x+c*x-si*y,s.y+si*x+c*y) for x,y in ((-s.length/2,-s.width/2),(s.length/2,-s.width/2),(s.length/2,s.width/2),(-s.length/2,s.width/2))])


def rollout(initial,inputs,actions,ego_actions,model,*,resource,external_tick,receipt_delay,beam=16,particles=None,sample_seed=7,score_only=False):
    """Fixed candidate ego control, synchronized current-state actor updates.
    Single declared protocol hypothesis (external close, occupancy-triggered
    release, delayed observation). It is a microcase, not full REA K_R.
    Conditional independence across actors within one tick is a declared
    approximation. All action alternatives (including illegal entry) remain
    possible; sampled contact never authorizes a plan. Beam is proposal only.
    """
    if type(score_only) is not bool or score_only and particles is not None:raise ValueError('score-only contract')
    ids=tuple(initial);others=[i for i in ids if i!='ego'];H=len(ego_actions)
    if 'ego' not in initial or not others or not 1<=H<=HORIZON or type(beam) is not int or beam<1 or not 0<=external_tick or receipt_delay<0 or set(actions)!=set(others) or set(inputs)-set(others):raise ValueError('world roster')
    if not resource.is_valid or resource.area<=0:raise ValueError('resource polygon')
    for i,v in inputs.items():
        if initial[i].v>=.3:raise ValueError('V3 trained only on stopped-at-anchor actors')
        ls=[q['actor_id'] for q in v['leader_candidates']]
        if len(ls)>4 or len(set(ls))!=len(ls) or i in ls or not set(ls)<=set(ids):raise ValueError('leader identities')
        for q in v['leader_candidates']:
            if not math.isclose(q['projected_gap_m'],projected_gap(initial[i].proxy(),initial[q['actor_id']].proxy()),abs_tol=1e-8,rel_tol=0):raise ValueError('anchor gap mismatch')
    static={i:static_features(v) for i,v in inputs.items()}
    state=dict(initial);root=dict(states=state,weight=1.,first={i:None for i in others},conditions={i:[] for i in inputs},trace=[],rule='OPEN',pending=(),observation='OPEN')
    if particles is not None and (type(particles) is not int or particles<1):raise ValueError('particle count')
    worlds=[root] if particles is None else [dict(root,weight=1./particles,pid=j) for j in range(particles)]
    rng=np.random.default_rng(sample_seed); uniforms=None if particles is None else rng.random((H,particles,len(others)))
    lost=0.;pruned=0.;steps=[]
    def contact(st):return {i:bool(footprint(v).intersects(resource)) for i,v in st.items()}
    for t,ego_action in enumerate(ego_actions):
        requests=[];features=[];seqs=[];prepared=[]
        for w in worlds:
            cur=w['states'];occ=contact(cur);rule=w['rule'];pending=list(w['pending']);events=[]
            # Current flow/occupancy only. No same-step circular dependency.
            if t==external_tick:rule='CLOSED';events.append('EXTERNAL_CLOSE')
            elif rule=='CLOSED' and t>external_tick+1 and not any(occ.values()):rule='OPEN';events.append('ACTUATED_RELEASE')
            if rule!=w['rule']:pending.append((t+1+receipt_delay,rule))
            cond={}
            for i,v in inputs.items():
                new=[condition_sample(initial[i].proxy(),cur[q['actor_id']].proxy(),q['projected_gap_m']) for q in v['leader_candidates']]
                cond[i]=w['conditions'][i]+[new]
                if w['first'][i] is None:
                    paths=[list(p) for p in zip(*cond[i])] if new else []
                    seq=leader_features(paths) if paths else [[0.]*48]*(t+1)
                    requests.append((len(prepared),i));features.append(static[i]);seqs.append(seq)
            prepared.append((w,cur,occ,rule,pending,events,cond))
        values=model.probabilities(features,seqs) if requests else []
        if len(values)!=len(requests) or any(not math.isfinite(x) or not 0<=x<=1 for x in values):raise ValueError('hazard roster')
        probs=dict(zip(requests,values))
        children=[]
        for j,(w,cur,occ,rule,pending,events,cond) in enumerate(prepared):
            local=[]
            for i in others:
                prev=w['first'][i] is not None
                roster=actions[i]
                if callable(roster):roster=roster(t,dict(cur)) # declared current-state proposal only
                if not roster:raise ValueError("empty action schedule")
                if isinstance(roster[0],tuple):
                    if len(roster)!=H:raise ValueError("action schedule length")
                    roster=roster[t]
                if score_only and len(roster)!=1:raise ValueError('score-only requires one action per actor and tick')
                local.append(partition_actions(cur[i],initial[i],roster,first_hit=prev,probability=None if score_only else probs.get((j,i))))
            represented=math.prod(sum(p for _,_,p in a) for a,_ in local)
            lost+=w['weight']*max(0.,1-represented)
            if particles is not None:
                if represented<=0:continue
                chosen=[]
                for ai,(opts,_) in enumerate(local):
                    z=sum(p for _,_,p in opts);u=uniforms[t,w['pid'],ai]*z;acc=0.
                    for o in opts:
                        acc+=o[2]
                        if u<acc:break
                    chosen.append(o)
                combinations=(tuple(chosen),)
            else:combinations=product(*(a for a,_ in local))
            for combo in combinations:
                mass=w['weight']*(represented if particles is not None else math.prod(p for _,_,p in combo))
                if not mass:continue
                nxt={'ego':advance(cur['ego'],ego_action),**{i:c[0] for i,c in zip(others,combo)}}
                first={i:w['first'][i] if w['first'][i] is not None else (t+1 if c[1] else None) for i,c in zip(others,combo)}
                observation=w['observation'];left=[]
                for tick,value in pending:
                    if tick<=t+1:observation=value
                    else:left.append((tick,value))
                nxtocc=contact(nxt);boxes={i:footprint(s) for i,s in nxt.items()}
                collisions=[(a,b) for k,a in enumerate(ids) for b in ids[k+1:] if boxes[a].intersects(boxes[b])]
                record=dict(tick=t+1,events=events,rule=rule,observation=observation,occupancy=nxtocc,states={i:vars(s) for i,s in nxt.items()},sampled_contacts=collisions,first=first,prior_observation=w['observation'],hazards={i:probs.get((j,i)) for i in others},actual_gaps={i:[projected_gap(cur[i].proxy(),cur[q['actor_id']].proxy()) for q in v['leader_candidates']] for i,v in inputs.items()})
                children.append(dict(states=nxt,weight=mass,first=first,conditions=cond,trace=w['trace']+[record],rule=rule,pending=tuple(left),observation=observation,pid=w.get('pid')))
        if particles is None:
            children.sort(key=lambda w:-w['weight']);pruned+=math.fsum(w['weight'] for w in children[beam:]);worlds=children[:beam]
        else:worlds=children
        mass=math.fsum(w['weight'] for w in worlds)
        if not math.isclose(mass+lost+pruned,1.,rel_tol=0,abs_tol=2e-9):raise AssertionError('probability accounting')
        steps.append(dict(tick=t+1,represented=mass,incompatible_action_mass=lost,beam_residual=pruned,worlds=len(worlds),effective_sample_size=mass**2/math.fsum(w['weight']**2 for w in worlds) if mass else 0.))
    if score_only:
        w=worlds[0];score={}
        for i in inputs:
            # Predicted first-hit conditional compatibility, NOT joint likelihood.
            score[i]=-math.fsum(math.log(max(1e-15,p if row['first'][i]==row['tick'] else 1-p)) for row in w['trace'] if (p:=row['hazards'][i]) is not None)
        return dict(scope='DECLARED_PERSISTENT_PATH_COMPATIBILITY_NOT_JOINT_PROBABILITY',first=w['first'],trace=w['trace'],response_nll=score,unknown_mass=None,formal_sc=False,online_allowed=False,hard_support_unchanged=True)
    return dict(scope='SAMPLED_DECLARED_KINEMATIC_PROPOSAL_NOT_REA_OR_SC',formal_sc=False,online_allowed=False,hard_support_unchanged=True,mass_scope='EXPLICIT_FINITE_BRANCH_SUBPROBABILITY' if particles is None else 'MONTE_CARLO_ESTIMATE_OF_DECLARED_KERNEL_NOT_SUPPORT_BOUND',unknown_mass=min(1.,lost+pruned),steps=steps,paths=[dict(weight=w['weight'],first=w['first'],trace=w['trace']) for w in worlds])
