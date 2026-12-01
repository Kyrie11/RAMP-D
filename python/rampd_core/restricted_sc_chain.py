"""Independent Post/SafeTube/Succ/Tail/Rank replay in a declared straight domain.
Uses actual Native Picard inclusion witnesses AND a proved straight invariant.
Not a general curved, disturbed, or real-road SC proof. No learned score used.
"""
from fractions import Fraction as Q
from pathlib import Path
import json, hashlib
from .continuous_corridor_reference import CorridorWorld, state, step

WORLDS=(CorridorWorld('early','5/2',3,0),CorridorWorld('late','11/2',6,2))

def require(ok,why):
    if not ok: raise ValueError(why)

def box_contains(box, lo, hi):
    return all(Q(a)<=x<=y<=Q(b) for (a,b),x,y in zip(box,lo,hi))

def replay_world(world, controls, certdir, deadline=Q(16)):
    from .certificate import replay_certificate
    certdir=Path(certdir); s=(Q(0),)*6; t=Q(0); previous=[[0.,0.]]*6; rows=[]; min_gap=None; min_road=None; contact=[]; go=None; hashes=[]
    for i,c in enumerate(controls):
        start,d,j,w=map(Q,(c['start'],c['duration'],c['jerk'],c['steering_rate']))
        require(start==t and d>0 and w==0 and abs(j)<=1,'control clock/domain')
        if j and go is None:go=t
        # Only rest WAIT followed by the fixed four-phase tail is in this domain.
        require(go is not None or s==(Q(0),)*6,'WAIT invariant')
        if go is not None:
            expected={Q(0):1,Q(2):-1,Q(4):-1,Q(6):1}
            require(t-go in expected and j==expected[t-go] and d==2,'tail control family')
        else:require(j==0,'wait control')
        f=certdir/f'{world.name}_{i}.json'; raw=f.read_bytes(); z=json.loads(raw); hashes.append(hashlib.sha256(raw).hexdigest())
        require(replay_certificate(z).ok,'Native replay failed')
        require(z['initial']==previous and z['control']==[[float(j),float(j)],[0.,0.]] and Q(float.fromhex(z['horizon_hex']))==d,'Native binding')
        require(z['params']=={'wheelbase_m':2.8,'friction_coefficient':.4,'gravity_mps2':9.80665} and z['derivative_disturbance']==[[0.,0.]]*6,'Native model domain')
        for k,seg in enumerate(z['segments']):
            a,b=(Q(*map(int,seg[n])) for n in ('start_time_exact','end_time_exact'))
            # Straight invariant follows from delta=omega=0, psi=0, py=0,
            # zero disturbance and uniqueness. Exact polynomial independent
            # of the interval integrator; v extrema at acceleration zero.
            x0=step(s,j,a); x1=step(s,j,b)
            if go is not None:require(x0==state(t+a-go) and x1==state(t+b-go),'polynomial cross-check')
            vs=[x0[3],x1[3]]
            if j and a<=-s[4]/j<=b:vs.append(step(s,j,-s[4]/j)[3])
            require(min(vs)>=0 and max(vs)<=4 and max(abs(x0[4]),abs(x1[4]))<=2,'speed/acceleration')
            lo=(x0[0],Q(0),Q(0),min(vs),min(x0[4],x1[4]),Q(0));hi=(x1[0],Q(0),Q(0),max(vs),max(x0[4],x1[4]),Q(0))
            require(box_contains(seg['tube'],lo,hi) and box_contains(seg['endpoint'],x1,x1),'analytic invariant not enclosed')
            # Rear-axle footprint [-1,3] x [-1,1]; declared road [-2,20] x [-2,2].
            rear=lo[0]-1;front=hi[0]+3;road=min(rear+2,20-front,Q(1));gap=world.other(t+a)-1-front
            # a^2 <= 4 < (mu*g)^2, lateral acceleration exactly zero.
            require(road>=0 and gap>0 and Q(2)<Q(.4)*Q(9.80665),'road/collision/friction')
            touches=rear<=10 and front>=6
            if touches:
                require(t+a>=world.opens and world.other(t+a)-1>10,'permission/capacity/clearance')
                contact.append((t+a,t+b))
            min_gap=gap if min_gap is None else min(min_gap,gap);min_road=road if min_road is None else min(min_road,road)
            rows.append(dict(control=i,substep=k,start=str(t+a),end=str(t+b),road_lower=str(road),collision_lower=str(gap),possible_contact=touches,permission_proved=not touches or t+a>=world.opens,other_clear=not touches or world.other(t+a)-1>10))
        s=step(s,j,d);t+=d;previous=z['endpoint']
        require(box_contains(previous,s,s),'endpoint binding')
    require(go is not None and t==go+8 and t<=deadline and s==(Q(16),Q(0),Q(0),Q(0),Q(0),Q(0)) and s[0]-1>10,'accepting tail')
    return dict(post_segments=len(rows),safetube=True,tail=True,arrival=str(t),go=str(go),collision_lower=str(min_gap),road_lower=str(min_road),resource_contact_outer=[str(min(a for a,b in contact)),str(max(b for a,b in contact))],native_certificate_sha256=hashes,slabs=rows)

def replay_policy(policy,worlds,deadline=Q(16),tick=Q(1,2)):
    """Recompute the COMPLETE observation partition at every WAIT node.
    No use of solver's per-world paths to establish common-control validity.
    """
    require(bool(worlds) and len({w.name for w in worlds})==len(worlds),'invalid declared world roster')
    traces={};nodes=[]
    def partition(ws,t):
        groups={}
        for w in ws:groups.setdefault(str(w.observed(t)),[]).append(w)
        return groups
    def visit(branches,ws,t,prefix,parent_rank=None):
        parts=partition(ws,t);require(set(branches)==set(parts),'incomplete or spurious public successors')
        for o,sub in parts.items():
            p=branches[o];r=p['rank'];require(type(r) is int and r>=0 and Q(p['time'])==t,'node time/rank')
            require(parent_rank is None or r<parent_rank,'nondecreasing rank')
            require(Q(p['completion_upper'])<=deadline,'completion budget')
            nodes.append(dict(time=str(t),observation=o,worlds=[w.name for w in sub],rank=r,action=p['action']))
            cs=p['controls'];require(bool(cs),'empty control')
            if p['action']=='WAIT':
                require(r>0 and Q(p['until'])==t+tick and cs==[dict(start=str(t),duration=str(tick),jerk='0',steering_rate='0')],'WAIT contract')
                child=p['branches'];require(all(Q(v['completion_upper'])<=Q(p['completion_upper']) for v in child.values()),'completion bound')
                visit(child,sub,t+tick,prefix+cs,r)
            elif p['action']=='GO':
                require(r==0 and Q(p['completion_upper'])==t+8,'accepting-tail rank')
                for w in sub:require(w.name not in traces,'duplicate world');traces[w.name]=prefix+cs
            else:raise ValueError('unknown action')
    visit(policy,list(worlds),Q(0),[]);require(set(traces)=={w.name for w in worlds},'support coverage')
    return traces,nodes

def kernel_replay(nodes,worlds,results,deadline,tick):
    """Bind the independently replayed continuous traces to existing SC kernel.
    All atoms are exact points on the proven straight WAIT invariant. The
    finite support is the explicit declaration, never a learned subset.
    """
    from .interval import Interval
    from .model import StateBounds,BicycleParameters
    from .belief import SupportAtom,BeliefCell
    from .invariant import SafeDomain,ActionWitness,AtomTransition,EvidenceVerdict,ObservationSuccessors
    from .safe_continuation import SCContract,TerminalTailCertificate,compute_sc_inner,replay_sc_inner,start_sc_execution,advance_sc_execution
    def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    wm={w.name:w for w in worlds};meta={f'n{i:03}':n for i,n in enumerate(nodes)}
    def atom(name,t):
        w=wm[name];x=w.other(t);require(Q(float(x))==x,'nonrepresentable declared atom')
        return SupportAtom(name+'@'+str(t),StateBounds.point([0.]*6),other={'front_actor_x':Interval.point(float(x))},mode={'world':name,'clock':str(t)})
    atoms={cid:tuple(atom(w,Q(n['time'])) for w in n['worlds']) for cid,n in meta.items()}
    cfg=[dict(name=w.name,opens=str(w.opens),receipt=str(w.receipt),actor_delay=str(w.actor_delay)) for w in worlds]
    ctx=SCContract(digest(cfg),digest(dict(tick=str(tick),deadline=str(deadline))),digest(dict(model='straight invariant with native witnesses',certs={w:results[w]['native_certificate_sha256'] for w in results})),digest(dict(goal=[16,0,0,0,0,0],deadline=str(deadline))),tick,max(n['rank'] for n in nodes))
    cells=[];tails=[];evidence={};tail_evidence={};action_by_id={}
    for cid,n in meta.items():
        t=Q(n['time']);actions=()
        if n['action']=='WAIT':
            transitions=[]
            for a in atoms[cid]:
                name=a.mode_dict['world'];w=wm[name];nxt=[(cc,m) for cc,m in meta.items() if Q(m['time'])==t+tick and name in m['worlds']];require(len(nxt)==1,'successor identity');cc,m=nxt[0];o=str(w.observed(t+tick));require(o==m['observation'],'successor label');b=atom(name,t+tick)
                rr=results[name];slabs=[v for v in rr['slabs'] if Q(v['start'])>=t and Q(v['end'])<=t+tick];require(bool(slabs) and Q(slabs[0]['start'])==t and Q(slabs[-1]['end'])==t+tick and all(Q(x['end'])==Q(y['start']) for x,y in zip(slabs,slabs[1:])) and all(not v['possible_contact'] and Q(v['road_lower'])>=0 and Q(v['collision_lower'])>0 for v in slabs),'WAIT safety witness coverage')
                ref=digest(dict(world=name,time=str(t),slabs=slabs,native=rr['native_certificate_sha256']));tr=AtomTransition(a.atom_id,EvidenceVerdict.PROVED,ref,(ObservationSuccessors(o,(b,)),));transitions.append(tr);evidence[(cid,a.atom_id)]=tr
            act=ActionWitness('WAIT',(0.,0.),tuple(transitions));actions=(act,);action_by_id[cid]=act
        else:
            require(all(Q(results[w]['go'])==t and Q(results[w]['arrival'])==t+8 and results[w]['tail'] for w in n['worlds']),'unproved terminal tail');ref=digest(dict(t=str(t),worlds=n['worlds'],proofs=[results[w]['native_certificate_sha256'] for w in n['worlds']]))
            tail=TerminalTailCertificate(cid,digest(dict(t=str(t),controls='fixed four-phase jerk')),ref,Q(8),ctx.protocol_digest,ctx.clock_digest,ctx.model_digest,ctx.task_digest);tails.append(tail);tail_evidence[cid]=tail
        cells.append(BeliefCell(cid,atoms[cid],actions))
    by={c.cell_id:c for c in cells}
    # These replay callbacks resolve the exact evidence already independently
    # verified from Native certificates in this invocation; no self-asserted
    # certificate flags or learned probabilities accepted.
    def ev(ec,contract):return contract==ctx and ec.cell==by.get(ec.cell.cell_id) and ec.source_atom in atoms[ec.cell.cell_id] and ec.action==action_by_id.get(ec.cell.cell_id) and ec.transition==evidence.get((ec.cell.cell_id,ec.source_atom.atom_id))
    def branch(cell,act,contract):
        if contract!=ctx or cell!=by.get(cell.cell_id) or act!=action_by_id.get(cell.cell_id):return False
        t=Q(meta[cell.cell_id]['time']);expected={a.atom_id:str(wm[a.mode_dict['world']].observed(t+tick)) for a in cell.atoms};return {tr.source_atom_id:tr.branches[0].observation for tr in act.transitions}==expected
    def terminal(cell,tail,contract):return contract==ctx and cell==by.get(cell.cell_id) and tail==tail_evidence.get(cell.cell_id)
    upper=max(float(w.other(deadline)) for w in worlds);domain=SafeDomain(StateBounds.point([0.]*6),other_bounds=(('front_actor_x',Interval(0,upper)),),allowed_modes=(('world',tuple(wm)),),required_mode_fields=('world','clock'),friction=BicycleParameters(2.8,.4))
    args=(cells,domain,ctx,tails);kw=dict(evidence_replayer=ev,branch_cover_replayer=branch,terminal_replayer=terminal);sc=compute_sc_inner(*args,**kw)
    require(replay_sc_inner(sc,*args,**kw) and all(sc.ranks.get(cid)==n['rank'] for cid,n in meta.items()),'SC kernel rank replay mismatch')
    traces={}
    for w in worlds:
        cid=next(c for c,n in meta.items() if Q(n['time'])==0 and w.name in n['worlds']);budget=start_sc_execution(sc,cid);trail=[budget.remaining_rank]
        while budget.remaining_rank:
            t=Q(meta[budget.cell_id]['time'])+tick;child=next(c for c,n in meta.items() if Q(n['time'])==t and w.name in n['worlds']);budget=advance_sc_execution(sc,budget,str(w.observed(t)),child);trail.append(budget.remaining_rank)
        traces[w.name]=trail
    return dict(result=sc.to_dict(),execution_budget_traces=traces,independent_physical_replay='native + exact straight invariant',formal_sc=False)

def run_chain(source,certdir,worlds=WORLDS,deadline=Q(16),tick=Q(1,2)):
    raw=json.loads(Path(source).read_text());p=raw['full_support']['policy'];traces,nodes=replay_policy(p,worlds,deadline,tick)
    results={w.name:replay_world(w,traces[w.name],certdir,deadline) for w in worlds}
    kernel=kernel_replay(nodes,worlds,results,deadline,tick)
    return dict(source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),status='VERIFIED_RESTRICTED_STRAIGHT_SC_CHAIN',scope='ZERO_DISTURBANCE_EXACT_STRAIGHT_INVARIANT_DECLARED_TWO_WORLD_AFFINE_ACTOR',post=True,safetube=True,succ=True,tail=True,rank=True,root_rank=max(v['rank'] for v in p.values()),nodes=nodes,worlds=results,kernel=kernel,formal_sc=False,full_joint_training_allowed=False,viability_restricted_positive=True)
