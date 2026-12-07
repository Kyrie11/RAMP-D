"""Shared measurement and eligibility contract for the declared straight proxy.
No filtering, clipping, physical authorization, or change to the hard domain.
"""
import math

LIMITS = dict(speed_mps=[.1, 3.6], acceleration_fd_mps2=[-1., 1.],
              yaw_rad=[-.1, .1], lateral_m=[-.3, .3])


def anchor_diagnostics(frames, maps, polygons):
    if len(frames) < 2:
        raise ValueError('two measurements required')
    f, prev = frames[-1], frames[-2]
    lane = next(z for z in maps if z['kind'] == 'lane')
    o = lane['start']; dx, dy = [lane['end'][i]-o[i] for i in range(2)]
    length = math.hypot(dx, dy)
    if not math.isfinite(length) or length <= 0:
        raise ValueError('invalid lane frame')
    ux, uy = dx/length, dy/length
    def local(x, y):
        return ((x-o[0])*ux+(y-o[1])*uy, -(x-o[0])*uy+(y-o[1])*ux)
    def speed(z): return ux*z[3]+uy*z[4]
    z = next(a['state'] for a in f['actors'] if a['id']=='target')
    p = next(a['state'] for a in prev['actors'] if a['id']=='target')
    dt = f['time_s']-prev['time_s']
    if not all(math.isfinite(v) for v in [*z,*p,dt]) or dt <= 0 or min(z[5:]) <= 0:
        raise ValueError('invalid anchor measurement or clock')
    x, y = local(*z[:2]); v = speed(z); acc = (v-speed(p))/dt
    yaw = math.atan2(math.sin(z[2]-math.atan2(uy,ux)), math.cos(z[2]-math.atan2(uy,ux)))
    vals = dict(speed_mps=v, acceleration_fd_mps2=acc, yaw_rad=yaw, lateral_m=y)
    violations = {k: dict(value=value, allowed=LIMITS[k]) for k,value in vals.items()
                  if not LIMITS[k][0] <= value <= LIMITS[k][1]}
    if not polygons: raise ValueError('resource polygons required')
    first = min(local(*p)[0] for poly in polygons.values() for p in poly)
    # Exactly the existing construct() longitudinal admission test.
    headroom = first-(x+z[5]/2+.02)
    return dict(time_s=f['time_s'], dt_s=dt, projected_x=x, **vals,
                lateral_speed_mps=-uy*z[3]+ux*z[4],
                resource_headroom_m=headroom, violations=violations,
                eligible=not violations and headroom>0,
                acceleration_semantics='BACKWARD_INTERVAL_AVERAGE_PROXY')


def warmup_config(*, settle=False, max_ticks=80, spawn_distance=18., target_speed=2.5):
    if type(max_ticks) is not int or not 26<=max_ticks<=120:
        raise ValueError('warmup max ticks must be in [26,120]')
    if not math.isfinite(spawn_distance) or not 10.<=spawn_distance<=18.:
        raise ValueError('warmup spawn distance must be in [10,18]')
    if not math.isfinite(target_speed) or not 1.5<=target_speed<=3.:raise ValueError('diagnostic warmup target')
    if not settle and (max_ticks!=80 or spawn_distance!=18. or target_speed!=2.5):
        raise ValueError('custom warmup parameters require --warmup-settle')
    return dict(mode='BOUNDED_SETTLE' if settle else 'FIXED_26', min_ticks=26,
                max_ticks=max_ticks if settle else 26, stable_ticks=5 if settle else 1,
                spawn_distance_m=spawn_distance, target_speed_mps=target_speed,
                settle_speed_error_mps=.3, settle_acceleration_fd_mps2=.25,
                stop_headroom_m=.5)


def warmup_decision(frames, maps, polygons, config):
    """Pure prefix-only decision; replayable independently of CARLA or Native."""
    n=len(frames)
    if n<2: return dict(decision='CONTINUE', stable_count=0, anchor=None)
    d=anchor_diagnostics(frames,maps,polygons)
    if abs(d['dt_s']-.1)>1e-5:
        raise ValueError('unexpected warmup measurement clock')
    count=0
    if config['mode']=='BOUNDED_SETTLE':
        for j in range(n, max(1,n-config['stable_ticks']), -1):
            a=anchor_diagnostics(frames[j-2:j],maps,polygons)
            if (not a['eligible'] or abs(a['dt_s']-.1)>1e-5 or
                abs(a['speed_mps']-config['target_speed_mps'])>config['settle_speed_error_mps'] or
                abs(a['acceleration_fd_mps2'])>config['settle_acceleration_fd_mps2']): break
            count+=1
    else: count=int(d['eligible'])
    if n>=config['min_ticks'] and d['eligible'] and count>=config['stable_ticks']:
        decision='READY'
    elif config['mode']=='BOUNDED_SETTLE' and d['resource_headroom_m']<=config['stop_headroom_m']:
        decision='WARMUP_RESOURCE_HEADROOM_EXHAUSTED'
    elif n>=config['max_ticks']:
        decision='WARMUP_OUTSIDE_DECLARED_DOMAIN' if not d['eligible'] else 'WARMUP_SETTLING_UNRESOLVED'
    else: decision='CONTINUE'
    return dict(decision=decision,stable_count=count,anchor=d)
