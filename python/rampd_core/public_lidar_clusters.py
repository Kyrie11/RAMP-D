"""Deterministic measurement-only cluster proposals in sensor coordinates.
Not a calibrated detector, tracker, or physical state enclosure. No IDs, labels,
or simulator actors are inputs. Unknown/missing frames never imply free space.
"""
import math
import numpy as np
from scipy.spatial import cKDTree


def cluster_points(xyz,*,radius=.8,min_points=3,roi=((0.,35.),(-8.,8.),(-2.1,1.0))):
    a=np.asarray(xyz)
    if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all() or not math.isfinite(radius) or radius<=0 or type(min_points)!=int or min_points<1 or len(roi)!=3 or any(len(v)!=2 or not all(math.isfinite(t) for t in v) or v[0]>=v[1] for v in roi):raise ValueError('measurement/cluster config')
    use=np.ones(len(a),dtype=bool)
    for k,(lo,hi) in enumerate(roi):use&=(a[:,k]>=lo)&(a[:,k]<=hi)
    ids=np.flatnonzero(use);q=a[ids];parent=list(range(len(q)))
    def root(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    if len(q):
        for i,j in cKDTree(q).query_pairs(radius):
            x,y=root(i),root(j)
            if x!=y:parent[max(x,y)]=min(x,y)
    groups={}
    for i,j in enumerate(ids):groups.setdefault(root(i),[]).append(int(j))
    out=[]
    for ii in groups.values():
        if len(ii)<min_points:continue
        x=a[ii];out.append(dict(point_indices=ii,point_count=len(ii),sample_centroid=x.mean(0).astype(float).tolist(),sample_aabb=np.stack((x.min(0),x.max(0)),axis=-1).astype(float).tolist()))
    return sorted(out,key=lambda r:r['point_indices'][0])


def lidar_cluster_frame(raw,*,frame,timestamp,expected_frame,expected_time,**cfg):
    from .public_frame_contract import lidar_public_frame
    r=lidar_public_frame(raw=raw,frame=frame,timestamp=timestamp,expected_frame=expected_frame,expected_time=expected_time)
    if r['status']!='ALIGNED_RAW_MEASUREMENT':return dict(r,clusters=None,support_update_allowed=False)
    points=np.frombuffer(raw,dtype='<f4').reshape(-1,4)[:,:3];return dict(r,clusters=cluster_points(points,**cfg),cluster_scope='MEASUREMENT_POINT_CLUSTERS_NOT_ACTOR_BOXES_OR_CLEARANCE',support_update_allowed=False)
