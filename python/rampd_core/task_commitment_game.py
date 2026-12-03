"""Exact declared temporal route/resource task game; no vehicle dynamics certificate.
A route choice is irreversible, safe staging WAIT is assumed, resource traversal
is a declared interval, and arrival is an explicit task acceptance condition.
No realized hidden world is available to the planner. Rational event grid is exact
for this restricted safe-wait, single-option task (not general continuous SC).
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations


def clock(x):
    if isinstance(x,bool) or not isinstance(x,(int,str,Q)): raise ValueError('exact rational clock required')
    return Q(x)

@dataclass(frozen=True)
class Route:
    name:str
    resource:str
    open:Q
    close:Q
    traversal:Q
    tail:Q
    def __post_init__(self):
        for n in ('open','close','traversal','tail'):object.__setattr__(self,n,clock(getattr(self,n)))
        if not self.name or not self.resource or self.open<0 or self.close<=self.open or self.traversal<=0 or self.tail<0:raise ValueError('route')

@dataclass(frozen=True)
class World:
    name:str
    routes:tuple
    receipt:Q|None=None
    message:str|None=None
    def __post_init__(self):
        if self.receipt is not None:object.__setattr__(self,'receipt',clock(self.receipt))
        if not self.name or not isinstance(self.routes,tuple) or not all(isinstance(r,Route) for r in self.routes) or len({r.name for r in self.routes})!=len(self.routes) or (self.receipt is None)!=(self.message is None) or self.receipt is not None and self.receipt<0:raise ValueError('world')

@dataclass(frozen=True)
class Task:
    goal:str
    deadline:Q
    allowed_routes:tuple
    def __post_init__(self):
        object.__setattr__(self,'deadline',clock(self.deadline))
        if isinstance(self.allowed_routes,(str,bytes)):raise ValueError('route roster')
        object.__setattr__(self,'allowed_routes',tuple(self.allowed_routes))
        if not self.goal or self.deadline<=0 or not self.allowed_routes or 'WAIT' in self.allowed_routes or len(set(self.allowed_routes))!=len(self.allowed_routes):raise ValueError('task')

class CommitmentGame:
    def __init__(self,worlds,task):
        self.worlds=tuple(worlds);self.task=task
        if not isinstance(task,Task) or not 1<=len(self.worlds)<=8 or len({w.name for w in self.worlds})!=len(self.worlds):raise ValueError('support')
        route_resources={}
        for w in self.worlds:
            for r in w.routes:
                if r.name in route_resources and route_resources[r.name]!=r.resource:raise ValueError('inconsistent route identity across worlds')
                route_resources[r.name]=r.resource
        # No need for arbitrary time subdivisions: only opening, observation,
        # latest legal start and deadline can change feasibility with safe waiting.
        grid={Q(0),task.deadline}
        for w in self.worlds:
            if w.receipt is not None:grid.add(w.receipt)
            for r in w.routes:grid.update((r.open,min(r.close-r.traversal,task.deadline-r.traversal-r.tail)))
        self.grid=tuple(sorted(t for t in grid if 0<=t<=task.deadline));self.root=tuple(range(len(self.worlds)))
    def observation(self,i,t):
        w=self.worlds[i];return ('SILENCE',) if w.receipt is None or t<w.receipt else ('MESSAGE',str(w.receipt),w.message)
    def groups(self,B,t):
        groups={}
        for i in B:groups.setdefault(self.observation(i,t),[]).append(i)
        return tuple(tuple(v) for _,v in sorted(groups.items()))
    def route(self,i,t,a):
        return next((r for r in self.worlds[i].routes if r.name==a and r.open<=t and t+r.traversal<=r.close and t+r.traversal+r.tail<=self.task.deadline),None)
    @lru_cache(None)
    def actions(self,B,k):
        if not B:raise ValueError('empty support')
        t=self.grid[k];ans=[a for a in self.task.allowed_routes if all(self.route(i,t,a) is not None for i in B)]
        if k+1<len(self.grid) and all(self.actions(C,k+1) for C in self.groups(B,self.grid[k+1])):ans.append('WAIT')
        return tuple(ans)
    def policy(self,B,k):
        a=self.actions(B,k)
        if not a:return None
        if a[0]!='WAIT':return {'time':str(self.grid[k]),'action':a[0]}
        return {'time':str(self.grid[k]),'action':'WAIT','until':str(self.grid[k+1]),'branches':{str(self.observation(C[0],self.grid[k+1])):self.policy(C,k+1) for C in self.groups(B,self.grid[k+1])}}
    def replay(self,i,policy):
        # Independent per-world arithmetic checks for a fixed public policy.
        t=Q(0);path=[]
        while policy is not None:
            now=Q(policy['time']);a=policy['action']
            if now!=t:return {'accepted':False,'reason':'TIME_HANDOFF'}
            path.append([str(now),a])
            if a!='WAIT':
                r=next((r for r in self.worlds[i].routes if r.name==a),None)
                if r is None or a not in self.task.allowed_routes or now<r.open or now+r.traversal>r.close or now+r.traversal+r.tail>self.task.deadline:return {'accepted':False,'reason':'ROUTE_CONSTRAINT','path':path}
                return {'accepted':True,'resource':r.resource,'clear':str(now+r.traversal),'arrival':str(now+r.traversal+r.tail),'goal':self.task.goal,'path':path}
            t=Q(policy['until'])
            if t<=now or t>self.task.deadline:return {'accepted':False,'reason':'WAIT_TIME'}
            policy=policy['branches'].get(str(self.observation(i,t)))
        return {'accepted':False,'reason':'NO_PUBLIC_POLICY','path':path}
    def solve(self,B=None):
        B=self.root if B is None else tuple(sorted(B))
        if not B or len(set(B))!=len(B) or not set(B)<=set(self.root):raise ValueError('invalid support subset')
        groups=self.groups(B,Q(0));policies={str(self.observation(C[0],Q(0))):self.policy(C,0) for C in groups};replay={self.worlds[i].name:self.replay(i,policies[str(self.observation(i,Q(0)))]) for i in B}
        viable=all(self.actions(C,0) for C in groups)
        if viable!=all(r['accepted'] for r in replay.values()):raise AssertionError('policy replay mismatch')
        return dict(viable=viable,policies=policies,replay=replay,root_actions={str(self.observation(C[0],Q(0))):list(self.actions(C,0)) for C in groups},formal_sc=False,scope='DECLARED_EXACT_TEMPORAL_TASK_NOT_NATIVE')
    def criticality(self,B=None,k=0):
        B=self.root if B is None else tuple(sorted(B))
        if not B or len(set(B))!=len(B) or not set(B)<=set(self.root):raise ValueError('invalid support subset')
        if len(self.groups(B,self.grid[k]))!=1:raise ValueError('one public information cell required')
        universe=(*self.task.allowed_routes,'WAIT');full=set(self.actions(B,k));blocked={}
        for a in universe:
            if a in full:continue
            minimal=[]
            for n in range(1,len(B)+1):
                for C in combinations(B,n):
                    if any(set(S)<=set(C) for S in minimal):continue
                    if a not in self.actions(C,k):minimal.append(C)
            blocked[a]=minimal
        # Retain at least one complete witness for each blocked action. This
        # preserves root action constraints only, not all future policies/ranks.
        feasible=[]
        for n in range(1,len(B)+1):
            for C in combinations(B,n):
                if all(any(set(S)<=set(C) for S in witness) for witness in blocked.values()) and set(self.actions(C,k))==full:feasible.append(C)
            if feasible:break
        names=lambda C:[self.worlds[i].name for i in C]
        return dict(full_actions=sorted(full),minimal_blocking_coalitions={a:[names(C) for C in v] for a,v in blocked.items()},minimum_root_constraint_covers=[names(C) for C in feasible],scope='EXACT_ROOT_ACTION_COVER_ONLY',formal_sc=False,training_allowed=False)

    def branch_deadline(self, branch_by_world):
        """Fixed safe WAIT prefix, designated irreversible branch in each world.
        D is common latest known-branch start; T separates different branch
        classes, not necessarily every hidden world. Common detour is evaluated
        by solve(), never folded into the branch-specific ICG.
        """
        if set(branch_by_world)!={w.name for w in self.worlds}:raise ValueError('branch roster')
        latest={}
        for w in self.worlds:
            route=next((r for r in w.routes if r.name==branch_by_world[w.name] and r.name in self.task.allowed_routes),None)
            d=None if route is None else min(route.close-route.traversal,self.task.deadline-route.traversal-route.tail)
            latest[w.name]=d if d is not None and d>=route.open else None
        D=min(latest.values()) if all(v is not None for v in latest.values()) else None
        pairs=[]
        for i,j in combinations(self.root,2):
            if branch_by_world[self.worlds[i].name]==branch_by_world[self.worlds[j].name]:continue
            a,b=self.worlds[i],self.worlds[j];times=sorted({Q(0)}|{w.receipt for w in (a,b) if w.receipt is not None});t=next((t for t in times if self.observation(i,t)!=self.observation(j,t)),None);pairs.append(t)
        if not pairs:raise ValueError('no distinct designated branches')
        T=max(pairs) if all(t is not None for t in pairs) else None
        fmt=lambda v:None if v is None else str(v)
        return dict(D_defer_reference=fmt(D),T_sep_reference=fmt(T),T_unbounded=T is None,ICG_reference=fmt(T-D) if T is not None and D is not None else None,ICG_positive=None if D is None else T is None or T>D,physical_margin=None,formal_sc=False,training_allowed=False,scope='FIXED_SAFE_WAIT_PREFIX_DESIGNATED_BRANCHES_ONLY')

    def independent_refined_grid(self):
        """Separate backward DP on the event grid plus rational midpoints.
        Cross-check reachability for the restricted task; not a general proof
        over continuous control or unmodelled delays.
        """
        grid=tuple(sorted(set(self.grid)|{(a+b)/2 for a,b in zip(self.grid[:-1],self.grid[1:])}));reachable={0:set(self.groups(self.root,grid[0]))}
        for k,t in enumerate(grid[1:],1):reachable[k]={C for B in reachable[k-1] for C in self.groups(B,t)}
        table={}
        for k in range(len(grid)-1,-1,-1):
            t=grid[k]
            for B in reachable[k]:
                common=set(self.task.allowed_routes)
                for i in B:
                    valid={r.name for r in self.worlds[i].routes if r.open<=t<=min(r.close-r.traversal,self.task.deadline-r.traversal-r.tail)}
                    common&=valid
                table[k,B]=bool(common) or k+1<len(grid) and all(table[k+1,C] for C in self.groups(B,grid[k+1]))
        result=all(table[0,B] for B in reachable[0]);expected=self.solve()['viable']
        if result!=expected:raise AssertionError('refined reference mismatch')
        return dict(viable=result,cells=sum(map(len,reachable.values())),grid_size=len(grid),formal_sc=False)
