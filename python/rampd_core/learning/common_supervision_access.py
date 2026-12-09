"""Small shared-input adapter, not a full planner or training dataset loader.
Raw captured measurements and delivered ego messages may be consumed by all
methods. The record envelope, oracle identity, teacher labels, absolute run
frame/arm/profile and future receipts never become model features here.
"""
from fractions import Fraction as Q
import math
import numpy as np
from rampd_core.public_frame_contract import lidar_public_frame
from rampd_core.public_rule_memory import active_rule_view


def common_lidar_input(measurement, raw_bytes, *, observed_by_s, episode_origin_s):
    """Construct features from the ordinary XYZI channel only, with a cutoff.

    measured time is a capture time, not evidence of delivery; the caller must
    supply a packet already delivered by observed_by_s. No simulator actor pose,
    semantic ids, target-hit counts, or absolute frame number are returned.
    """
    t=measurement['time_s'];t0=float(episode_origin_s);cut=float(observed_by_s)
    if not all(math.isfinite(x) for x in (t,t0,cut)) or not t0<=t<=cut:
        raise ValueError('measurement outside public prefix')
    r=lidar_public_frame(expected_frame=measurement['frame'],expected_time=t,frame=measurement['measured_frame'],timestamp=measurement['measured_timestamp_s'],raw=raw_bytes)
    if r['status']!='ALIGNED_RAW_MEASUREMENT' or r['measurement_sha256']!=measurement.get('measurement_sha256'):
        raise ValueError('unaligned or changed public measurement')
    if measurement['measured_timestamp_s']>cut:raise ValueError('measurement not yet available')
    return dict(relative_time_s=float(Q(str(t))-Q(str(t0))),points_xyzi=np.frombuffer(raw_bytes,dtype='<f4').reshape(-1,4).copy())


def common_message_input(delivered_ego_messages, *, cutoff_s):
    """Only actual ego deliveries in the public prefix; no oracle schedule.
    The caller must NOT pass planned/other-agent delivery schedules as receipts.
    """
    return active_rule_view(delivered_ego_messages,cutoff_s)


def common_delivered_lidar_input(measurement, raw_bytes, *, packet_receipt_s, observed_by_s, episode_origin_s):
    """Explicit public packet arrival guard; capture time alone is insufficient.
    The receipt must be supplied by the public channel, not an oracle schedule.
    """
    capture=float(measurement['measured_timestamp_s']);arrival=float(packet_receipt_s);cut=float(observed_by_s)
    if not all(math.isfinite(x) for x in (capture,arrival,cut)) or not capture<=arrival<=cut:
        raise ValueError('packet not delivered within public prefix')
    return common_lidar_input(measurement,raw_bytes,observed_by_s=cut,episode_origin_s=episode_origin_s)
