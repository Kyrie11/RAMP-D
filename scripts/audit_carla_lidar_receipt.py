#!/usr/bin/env python3
"""Independent byte and clock audit; legacy files do not store measured stamp."""
import argparse,json,hashlib,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.public_frame_contract import lidar_public_frame

def audit(source):
    s=json.loads((source/'summary.json').read_text());rows=s['rows'];seen=set();prev=None;counts=[];measured=0
    if s['scope']!='STATIONARY_CARLA_RAW_LIDAR_NO_DETECTION_OR_REAL_WORLD_CALIBRATION' or s['cleanup_errors'] or not rows:raise ValueError('source scope/cleanup')
    for r in rows:
        frame,t=r['frame'],r['time_s']
        if type(frame)!=int or not math.isfinite(t) or prev is not None and (frame!=prev[0]+1 or abs(t-prev[1]-.05)>1e-5):raise ValueError('expected clock sequence')
        prev=(frame,t)
        if r['detected_actors'] is not None or r['visible_free_space'] is not None:raise ValueError('raw not detection')
        if r['status']!='ALIGNED_RAW_MEASUREMENT':
            if r.get('file') or r['measurement_sha256'] is not None or r['point_count'] is not None:raise ValueError('unknown frame has data')
            continue
        name=r['file']
        if Path(name).name!=name or name in seen:raise ValueError('file identity')
        seen.add(name);raw=(source/name).read_bytes()
        has_meta='measured_frame' in r and 'measured_timestamp_s' in r
        z=lidar_public_frame(expected_frame=frame,expected_time=t,frame=r['measured_frame'] if has_meta else frame,timestamp=r['measured_timestamp_s'] if has_meta else t,raw=raw)
        if z['status']!='ALIGNED_RAW_MEASUREMENT' or z['measurement_sha256']!=r['measurement_sha256'] or z['point_count']!=r['point_count']:raise ValueError('raw byte or measured-clock mismatch')
        measured+=has_meta;counts.append(z['point_count'])
    if {p.name for p in source.glob('lidar_*.bin')}!=seen:raise ValueError('raw file roster')
    return dict(scope='RAW_SENSOR_BYTE_AND_RECORDED_CLOCK_AUDIT_NOT_DETECTION',frames=len(rows),aligned_bytes=len(counts),independently_checkable_measured_clock_frames=measured,legacy_expected_clock_only=len(counts)-measured,points=sum(counts),min_points=min(counts,default=None),max_points=max(counts,default=None),detection_labels=0,free_space_labels=0,summary_sha256=hashlib.sha256((source/'summary.json').read_bytes()).hexdigest(),formal_sc=False,training_allowed=False,online_allowed=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=audit(a.source);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(d,indent=2));print(d)
