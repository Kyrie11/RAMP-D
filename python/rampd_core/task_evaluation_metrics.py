"""Task-oriented metrics with explicit unknown/partial-oracle semantics."""

def critical_mode_recall(discovered,retained,universe,*,exhaustive=False):
    universe=set(universe);discovered=set(discovered);retained=set(retained)
    if not discovered<=universe or not retained<=universe:raise ValueError('different mode universe')
    n=len(discovered&retained);d=len(discovered)
    return dict(discovered_count=d,retained_discovered=n,discovered_recall=n/d if d else None,CMR=n/d if exhaustive and d else None,CMR_lower_bound=n/len(universe) if universe else None,exhaustive=bool(exhaustive))


def icg_sign_metrics(oracle,classified):
    if set(oracle)!=set(classified):raise ValueError('sign roster')
    allowed={'POSITIVE','NONPOSITIVE','UNKNOWN'}
    if not set(oracle.values())<=allowed or not set(classified.values())<=allowed:raise ValueError('sign category')
    known=[i for i,v in oracle.items() if v!='UNKNOWN'];resolved=[i for i in known if classified[i]!='UNKNOWN'];match=sum(oracle[i]==classified[i] for i in resolved)
    return dict(oracle_decidable=len(known),resolved=len(resolved),correct=match,ICGAcc=match/len(resolved) if resolved else None,resolution_coverage=len(resolved)/len(known) if known else None,unknown_on_decidable=len(known)-len(resolved))
