#!/usr/bin/env python3
"""Actual CTest invocation in build cwd, compatible with CMake 3.16."""
import argparse,json,re,subprocess
from pathlib import Path
EXPECTED={'interval_cpp','picard_cpp','abi_cpp'}
def parse(text):
    rows=re.findall(r'^\s*\d+/\d+\s+Test\s+#\d+:\s+(\w+)\s+\.+\s+Passed\b',text,re.M)
    if len(rows)!=3 or set(rows)!=EXPECTED or not re.search(r'100% tests passed, 0 tests failed out of 3\b',text):raise ValueError('missing or failing native tests')
    return dict(tests=3,failures=0,errors=0,skipped=0,names=sorted(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();
    if (a.output/'native_ctest.json').exists():raise ValueError('refuse existing native acceptance')
    r=subprocess.run(['ctest','--output-on-failure'],cwd=a.build,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);print(r.stdout,end='');a.output.mkdir(parents=True,exist_ok=True);(a.output/'native.log').write_text(r.stdout)
    if r.returncode:raise SystemExit(r.returncode)
    (a.output/'native_ctest.json').write_text(json.dumps(parse(r.stdout),indent=2))
