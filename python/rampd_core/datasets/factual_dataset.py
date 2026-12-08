"""Bounded pilot cache, source-bound at prepare time; no giant inventory JSON.
The cache SHA is an integrity check, not a signature or independently trusted proof.
"""
from pathlib import Path
import json, hashlib
from .split_manifest import validate_manifest, stream_records, canonical_digest
from .feature_contract import build_features


def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def prepare(manifest, output, *, horizon=10, history_steps=11, max_agents=128,max_map=256, closest_map_crop=False, reader=None, decoder=None, strict_geometry=False):
    if manifest.get('evaluation_only'):raise ValueError('evaluation-only roster cannot generate training cache')
    validate_manifest(manifest); out=Path(output); out.mkdir(parents=True,exist_ok=False)
    settings=dict(horizon=horizon,history_steps=history_steps,max_agents=max_agents,max_map=max_map)
    if closest_map_crop:settings['closest_map_crop']=True
    expected={r['scenario_id']:r for r in manifest['records']}; seen=set(); accepted=[]; rejected=[]
    paths={s:out/f'{s}.jsonl' for s in ('training','validation')}
    with paths['training'].open('x') as train, paths['validation'].open('x') as val:
        # Dependency injection is for raw-reader/protobuf unit fixtures only.
        # Even those fixtures must pass the record-byte allowlist and parser.
        kwargs={}
        if reader is not None: kwargs['reader']=reader
        if decoder is not None: kwargs['decoder']=decoder
        if strict_geometry:
            def reject_geometry(r):
                sid=r['scenario_id'];e=expected.get(sid)
                if e is None or sid in seen or r['record']!=e:raise ValueError('geometry rejection identity')
                seen.add(sid);rejected.append(dict(scenario_id=sid,split=e['split'],reason='STRICT_GEOMETRY_REJECTION',issues=r['issues']))
            kwargs['on_geometry_reject']=reject_geometry
        for record in stream_records(manifest,**kwargs):
            m=record['scene']['manifest']; sid=m['scenario_id']; e=expected.get(sid)
            if e is None or sid in seen or e['record_sha256']!=record['record_sha256'] or e['split']!=m['split'] or e['record_index']!=record['record_index'] or (Path(manifest['root'])/e['shard']).resolve()!=Path(record['source_file']).resolve(): raise ValueError('record not in audited allowlist')
            seen.add(sid)
            try: row=build_features(record,**settings)
            except ValueError as exc:
                rejected.append(dict(scenario_id=sid,split=m['split'],reason=str(exc))); continue
            row['training_allowed']=m['split']=='training'; (train if row['training_allowed'] else val).write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            accepted.append(dict(scenario_id=sid,split=m['split'],record_sha256=e['record_sha256'],**row['stats'],**row['context']))
    if seen!=set(expected): raise ValueError('allowlist not fully consumed')
    summary=dict(schema='rampd.factual_cache.v1',manifest_sha256=canonical_digest(manifest),settings=settings,accepted=accepted,rejected=rejected,files={s:file_sha(p) for s,p in paths.items()},scope='BOUNDED_PILOT_NOT_GLOBAL_SPLIT',strict_geometry_admission=bool(strict_geometry))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n'); (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not all(any(r['split']==s for r in accepted) for s in paths): raise ValueError('one split has no eligible scenes')
    return summary

def cache_metadata(directory):
    """Preflight both source file hashes and manifest roster before streaming."""
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text());summary=json.loads((directory/'summary.json').read_text());validate_manifest(manifest)
    if summary['schema']!='rampd.factual_cache.v1' or summary['manifest_sha256']!=canonical_digest(manifest):raise ValueError('cache manifest binding')
    allow={r['scenario_id']:r for r in manifest['records']};accepted=summary['accepted'];expected={r['scenario_id']:r for r in accepted}
    if len(expected)!=len(accepted) or any(sid not in allow or r['split']!=allow[sid]['split'] or r['record_sha256']!=allow[sid]['record_sha256'] for sid,r in expected.items()):raise ValueError('cache accepted identity mismatch')
    for split in ('training','validation'):
        if file_sha(directory/f'{split}.jsonl')!=summary['files'][split]:raise ValueError('cache bytes mismatch')
    return manifest,summary,expected


def iter_cache_rows(directory):
    """One scene at a time; caller must exhaust iterator before authorizing export.
    Byte digests bind the cache, not independent proof of raw observation.
    """
    directory=Path(directory);manifest,summary,expected=cache_metadata(directory);allow={r['scenario_id']:r for r in manifest['records']};seen=set()
    for split in ('training','validation'):
        count=0
        with (directory/f'{split}.jsonl').open() as f:
            for line in f:
                r=json.loads(line);sid=r['scenario_id'];e=allow.get(sid)
                if e is None or sid in seen or sid not in expected or e['record_sha256']!=r['source_digest'] or e['split']!=split or r['split']!=split or r['training_allowed'] is not (split=='training'):raise ValueError('cache split authorization failure')
                seen.add(sid);count+=1;yield split,r
        if not count:raise ValueError('empty split')
    if seen!=set(expected):raise ValueError('cache accepted roster mismatch')


def load_cache(directory, *, max_rows=1000):
    sets={s:[] for s in ('training','validation')}
    for split,r in iter_cache_rows(directory):
        if len(sets[split])>=max_rows:raise ValueError('pilot cache too large; use bounded pilot')
        sets[split].append(r)
    return sets,json.loads((Path(directory)/'summary.json').read_text())


class IndexedCacheRows:
    """Read verified JSONL rows by byte offset, not all tensors into RAM.
    Cache must be immutable during training; no multiprocess writer supported.
    Only called by load_indexed_cache after source and split checks.
    """
    def __init__(self,path,entries):
        self.path=Path(path);self.entries=tuple(entries);self.stat=self.path.stat()
    def __len__(self):return len(self.entries)
    def identities(self):return tuple(e[2] for e in self.entries)
    def __getitem__(self,i):
        if isinstance(i,slice):return [self[j] for j in range(*i.indices(len(self)))]
        off,n,identity,sha=self.entries[i]
        st=self.path.stat()
        if (st.st_size,st.st_mtime_ns,st.st_ino)!=(self.stat.st_size,self.stat.st_mtime_ns,self.stat.st_ino):raise ValueError('cache changed during training')
        with self.path.open('rb') as f:f.seek(off);raw=f.read(n)
        if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('cache row changed')
        r=json.loads(raw)
        if any(r.get(k)!=v for k,v in identity.items()):raise ValueError('cache row identity changed')
        return r


def load_indexed_cache(directory):
    directory=Path(directory);manifest,summary,expected=cache_metadata(directory);allow={r['scenario_id']:r for r in manifest['records']};seen=set();out={}
    for split in ('training','validation'):
        entries=[];p=directory/f'{split}.jsonl'
        with p.open('rb') as f:
            while True:
                off=f.tell();raw=f.readline()
                if not raw:break
                r=json.loads(raw);sid=r['scenario_id'];e=allow.get(sid);identity={k:r[k] for k in ('scenario_id','source_digest','split','training_allowed')}
                if e is None or sid in seen or sid not in expected or e['record_sha256']!=r['source_digest'] or e['split']!=split or r['split']!=split or r['training_allowed'] is not (split=='training'):raise ValueError('cache split authorization failure')
                seen.add(sid);entries.append((off,len(raw),identity,hashlib.sha256(raw).hexdigest()))
        if not entries:raise ValueError('empty split')
        if file_sha(p)!=summary['files'][split]:raise ValueError('cache changed during indexing')
        out[split]=IndexedCacheRows(p,entries)
    if seen!=set(expected):raise ValueError('cache accepted roster mismatch')
    return out,summary
