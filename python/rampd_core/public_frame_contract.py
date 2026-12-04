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
    if isinstance(support,(str,bytes)):raise ValueError("support must be a roster")
    B=tuple(support)
    if not B or len(set(B))!=len(B) or set(relation)!=set(B) or any(not isinstance(labels,(set,frozenset,list,tuple)) or not labels for labels in relation.values()):raise ValueError('observation relation roster')
    if type(channel_observed)!=bool:raise ValueError('channel flag')
    if not channel_observed:return dict(status='UNKNOWN_CHANNEL',support=B)
    child=tuple(w for w in B if observation in relation[w])
    return dict(status='UPDATED_DECLARED_RELATION' if child else 'UNKNOWN_OUTSIDE_SUPPORT',support=child or B)


def semantic_ray_hits(*,expected_frame,expected_time,frame,timestamp,raw,actor_ids,clock_tolerance=1e-5):
    """CARLA 0.9.16 semantic ray-cast teacher: positive *sampled ray hit* only.
    Raw format: 4 float32 + 2 uint32. Actor ids are offline teacher metadata.
    No hit is not an occlusion, detector negative, or free-space certificate.
    """
    ids=tuple(actor_ids)
    if not ids or len(set(ids))!=len(ids) or any(type(i)!=int or i<=0 or i>=2**32 for i in ids):raise ValueError('teacher actor roster')
    if type(expected_frame)!=int or expected_frame<0 or not math.isfinite(expected_time) or not math.isfinite(clock_tolerance) or clock_tolerance<0:raise ValueError('teacher clock')
    out=dict(frame=expected_frame,time_s=expected_time,measured_frame=frame,measured_timestamp_s=timestamp,scope='SIMULATOR_SAMPLED_RAY_HIT_POSITIVE_ONLY',detection=None,free_space=None,occlusion=None)
    unknown={str(i):None for i in ids}
    if raw is None or type(frame)!=int or frame!=expected_frame or not isinstance(timestamp,(int,float)) or not math.isfinite(timestamp) or abs(timestamp-expected_time)>clock_tolerance:return dict(out,status='UNKNOWN_FRAME',ray_hit=unknown,hit_counts=unknown,sha256=None)
    dt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('cos','<f4'),('id','<u4'),('tag','<u4')])
    if not isinstance(raw,bytes) or len(raw)%dt.itemsize:raise ValueError('semantic LiDAR format')
    a=np.frombuffer(raw,dtype=dt)
    if not all(np.isfinite(a[k]).all() for k in ('x','y','z','cos')):raise ValueError('nonfinite semantic measurement')
    counts={str(i):int((a['id']==i).sum()) for i in ids}
    return dict(out,status='ALIGNED_SEMANTIC_RAYS',ray_hit={i:True if v else None for i,v in counts.items()},hit_counts=counts,sha256=hashlib.sha256(raw).hexdigest())
