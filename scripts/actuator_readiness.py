"""Read-only evidence and optional bounded drivetrain initialization.
The gear check is diagnostic, not a physical actuation contract.
"""
import math


def forward_gear_ready(read):
    return (type(read.get('gear')) is int and read['gear']>0
            and read.get('reverse') is False and read.get('hand_brake') is False)


def drive_initialization(step, *, max_ticks=10):
    """Engage first gear at brake hold, then release manual shift to auto.
    step(command) performs exactly one tick and returns control readback.
    Do not interleave raw control with subsequent Ackermann updates.
    """
    if type(max_ticks) is not int or not 2<=max_ticks<=20:
        raise ValueError('drive initialization tick budget')
    phase='ENGAGE_FIRST';records=[]
    for _ in range(max_ticks):
        cmd=dict(throttle=0.,brake=1.,steer=0.,hand_brake=False,reverse=False,
                 manual_gear_shift=phase=='ENGAGE_FIRST',gear=1)
        read=step(cmd);records.append(dict(phase=phase,command=cmd,readback=dict(read)))
        if forward_gear_ready(read):
            if phase=='ENGAGE_FIRST':phase='RELEASE_TO_AUTO'
            elif read.get('manual_gear_shift') is False:
                return dict(status='DRIVE_READY',records=records)
    return dict(status='DRIVE_INIT_UNRESOLVED',records=records)


def warmup_readback(frames,snapshots,*,n=None):
    """Report a measured no-motion pattern, without assigning causal blame."""
    n=len(frames) if n is None else n
    if not 0<=n<=len(frames) or len(frames)!=len(snapshots):raise ValueError('readback alignment')
    data=[]
    for f,s in zip(frames[:n],snapshots[:n]):
        if f['time_s']!=s['time_s']:raise ValueError('readback clock')
        z=next(a['state'] for a in f['actors'] if a['id']=='target')
        v=math.hypot(z[3],z[4]);r=s.get('control_readback')
        if not math.isfinite(v):raise ValueError('readback speed')
        if r is not None and (type(r['gear']) is not int or any(not math.isfinite(r[k]) or not 0<=r[k]<=1 for k in ('throttle','brake'))):raise ValueError('readback fields')
        data.append(dict(frame=s['frame'],speed_mps=v,gear=None if r is None else r['gear'],throttle=None if r is None else r['throttle'],brake=None if r is None else r['brake']))
    known=[r for r in data if r['gear'] is not None]
    neutral=bool(data) and len(known)==len(data) and all(r['gear']==0 for r in known)
    stalled=neutral and max(r['speed_mps'] for r in data)<.1 and max(r['throttle'] for r in known)>=.1
    return dict(scope='MEASURED_READBACK_NOT_CAUSAL_OR_PHYSICAL_CERTIFICATE',samples=n,readbacks=len(known),neutral_ticks=sum(r['gear']==0 for r in known),max_speed_mps=max((r['speed_mps'] for r in data),default=None),max_throttle=max((r['throttle'] for r in known),default=None),final=data[-1] if data else None,status='NEUTRAL_NO_MOTION_WITH_THROTTLE' if stalled else 'READBACK_RECORDED' if known else 'READBACK_UNAVAILABLE',physical_authorization=False)


def calibration_targets(speed,profile,*,ticks=4,rate=.25):
    """Bounded empirical setpoints. Rate is not actual acceleration.
    Triangle and pulse exercise sign reversal / settling without new controller.
    """
    if (not math.isfinite(speed) or not 1.2<=speed<=3.3 or profile not in ('hold','rise','fall','triangle','pulse') or type(ticks)!=int or not 4<=ticks<=12 or not math.isfinite(rate) or not .1<=rate<=.5):raise ValueError('calibration profile')
    out=[];delta=0.
    for i in range(1,ticks+1):
        direction={'hold':0.,'rise':1.,'fall':-1.,'triangle':1. if i<=ticks//2 else -1.,'pulse':1. if i<=ticks//3 else 0. if i<=2*ticks//3 else -1.}[profile]
        # Legacy constant ramp arithmetic remains exactly replayable.
        if profile in ('hold','rise','fall'):target=speed+direction*rate*i*.1
        else:delta+=direction*rate*.1;target=speed+delta
        if not .1<=target<=3.6:raise ValueError('calibration command outside declared proxy speed domain')
        out.append(target)
    return out
