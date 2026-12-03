"""Exact map asset identity across short and fully qualified CARLA map names."""

def map_key(name):
    if not isinstance(name,str) or not name.strip():raise ValueError('empty map identity')
    key=name.strip().replace('\\','/').rstrip('/').split('/')[-1]
    if not key or key in ('.','..'):raise ValueError('invalid map identity')
    return key


def require_map(actual,expected):
    if expected is not None and map_key(actual)!=map_key(expected):raise RuntimeError(f'REVIEW_MAP_MISMATCH expected={expected} actual={actual}')


def resolve_map(request,maps):
    # Prefer exact server ID, else unique short name. Do not confuse _Opt.
    if request in maps:return request
    matches=[m for m in maps if map_key(m)==map_key(request)]
    if len(matches)!=1:raise ValueError('requested map absent or ambiguous')
    return matches[0]
