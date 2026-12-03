"""Public sensor-clock adapter. Sensor absence is not evidence of empty space.
No object detector, no hidden CARLA actor roster, no implicit support shrinkage.
"""
import hashlib,math
import numpy as np


def lidar_public_frame(*,expected_frame,expected_time,frame,timestamp,raw,clock_tolerance=1e-5):
    if type(expected_frame)!=int or expected_frame<0 or not math.isfinite(expected_time) or not math.isfinite(clock_tolerance) or clock_tolerance<0:raise ValueError('public clock')
    out=dict(frame=expected_frame,time_s=expected_time,kind='CARLA_LIDAR_RAW_SENSOR',detected_actors=None,visible_free_space=None,formal_sc=False)
    if raw is None:return dict(out,status='MISSING_SENSOR_FRAME',measurement_sha256=None,point_count=None)
    if type(frame)!=int or frame!=expected_frame or not isinstance(timestamp,(int,float)) or not math.isfinite(timestamp) or abs(timestamp-expected_time)>clock_tolerance:return dict(out,status='UNALIGNED_SENSOR_FRAME',measurement_sha256=None,point_count=None)
    if not isinstance(raw,bytes) or len(raw)%16:raise ValueError('LiDAR XYZI byte shape')
    a=np.frombuffer(raw,dtype='<f4').reshape(-1,4)
    if not np.isfinite(a).all():raise ValueError('LiDAR nonfinite')
    return dict(out,status='ALIGNED_RAW_MEASUREMENT',measurement_sha256=hashlib.sha256(raw).hexdigest(),point_count=len(a))


def update_declared_observation_support(support,relation,observation,*,channel_observed):
    """An explicit set-valued relation, not a probability or learned detector.
    Missing channel leaves support unchanged and reports UNKNOWN. A measured
    label outside all hypotheses also leaves prior support for diagnostics;
    neither result authorizes any task policy.
    """
    B=tuple(support)
    if not B or len(set(B))!=len(B) or set(relation)!=set(B) or any(not labels for labels in relation.values()):raise ValueError('observation relation roster')
    if type(channel_observed)!=bool:raise ValueError('channel flag')
    if not channel_observed:return dict(status='UNKNOWN_CHANNEL',support=B)
    child=tuple(w for w in B if observation in relation[w])
    return dict(status='UPDATED_DECLARED_RELATION' if child else 'UNKNOWN_OUTSIDE_SUPPORT',support=child or B)
