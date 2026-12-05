#!/usr/bin/env python3
import sys,argparse,json,math
from fractions import Fraction as Q
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_execution import Execution
from rampd_core.curved_branch_reference import box,solve
from rampd_core.safe_continuation import SCExecutionError
import numpy as np

def plant(x,u,d,cert,*,public_samples=None):
    # Independent RK4 diagnostic (not the interval certificate generator).
    def f(z):
        px,py,psi,v,a,delta=z;return np.array([v*math.cos(psi)+d[0],v*math.sin(psi)+d[1],v/2.8*math.tan(delta),a,u[0],u[1]])
    x=np.array(x,dtype=float);initial=x.copy();dt=1/1024;points=[];j=0;segs=cert['segments']
    for i in range(1024):
        if public_samples is not None:
            # Exact 10Hz sampling of the numerical plant, not a sensor.
            t0=Q(i,1024);t1=Q(i+1,1024);k=int(t0*10)+1;sample=Q(k,10)
            if t0<sample<=t1:
                step=float(sample-t0);p1=f(x);p2=f(x+step*p1/2);p3=f(x+step*p2/2);p4=f(x+step*p3);z=x+step*(p1+2*p2+2*p3+p4)/6;tf=float(sample);z[3]=initial[3]+initial[4]*tf+.5*u[0]*tf**2;z[4]=initial[4]+u[0]*tf;z[5]=initial[5]+u[1]*tf
                jj=j
                while sample>Q(*map(int,segs[jj]['end_time_exact'])):jj+=1
                if not box(segs[jj]['tube']).contains(z):raise ValueError('10Hz numerical sample outside tube')
                public_samples[float(sample)]=z.tolist()
        k1=f(x);k2=f(x+dt*k1/2);k3=f(x+dt*k2/2);k4=f(x+dt*k3);x=x+dt*(k1+2*k2+2*k3+k4)/6;t=Q(i+1,1024)
        # Exact constant-control polynomial for a, v, delta prevents RK4
        # accumulation in these analytically solvable state coordinates.
        tf=float(t);x[3]=initial[3]+initial[4]*tf+.5*u[0]*tf**2;x[4]=initial[4]+u[0]*tf;x[5]=initial[5]+u[1]*tf
        while t>Q(*map(int,segs[j]['end_time_exact'])):j+=1
        if not box(segs[j]['tube']).contains(x):raise ValueError('sample out of tube')
        if (i+1)%32==0:points.append(x.tolist())
    return x.tolist(),points

def run(certs,out,*,worlds_override=None):
    out.mkdir(parents=True,exist_ok=False);episodes=[]
    for true_world in ('upper','lower'):
        for shift in (-1,0,1):
            x=[shift*.01,shift*.01,shift*.005,2.,0.,0.];ex=Execution(certs,x,worlds_override=worlds_override);trace=[]
            while not ex.done:
                u=ex.next_control();x,points=plant(x,(u['jerk'],u['steering_rate']),(shift*.005,-shift*.005),ex.pending);r=ex.observe(ex.time+1,x,true_world);trace.append(dict(control=u,observation=true_world,post=r,endpoint=x,samples=points))
            episodes.append(dict(world=true_world,shift=shift,trace=trace,accepted=ex.done))
    failures={}
    for name,t,obs,state in [('unknown_observation',1,'UNKNOWN',None),('stale_clock',0,'upper',None),('out_of_support',1,'upper',[99,0,0,2,0,0])]:
        ex=Execution(certs,[0,0,0,2,0,0],worlds_override=worlds_override);u=ex.next_control();x,_=plant(ex.current,(u['jerk'],u['steering_rate']),(0,0),ex.pending)
        try:ex.observe(t,state if state is not None else x,obs)
        except SCExecutionError as e:failures[name]=str(e)
        else:raise ValueError('invalid execution accepted')
        try:ex.next_control()
        except SCExecutionError:pass
        else:raise ValueError('invalidated execution continued')
    r=dict(scope='DECLARED_CURVED_OBSERVATION_CONDITIONAL_EXECUTION_RK4_DIAGNOSTIC',episodes=episodes,rejections=failures,formal_sc=False,real_simulator=False);
    if worlds_override is not None:r['worlds']=worlds_override
    (out/'summary.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--certificates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(json.loads(a.certificates.read_text()),a.output);print(len(r['episodes']),r['rejections'])
