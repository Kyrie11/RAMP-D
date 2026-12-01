#!/usr/bin/env python3
"""Actual CTest in build cwd; both legacy and directory CLI, CMake >=3.16."""
import argparse,json,re,subprocess,sys
from pathlib import Path
EXPECTED={'interval_cpp','picard_cpp','abi_cpp'}
def parse(text):
    rows=re.findall(r'^\s*\d+/\d+\s+Test\s+#\d+:\s+(\w+)\s+\.+\s+Passed\b',text,re.M)
    if len(rows)!=3 or set(rows)!=EXPECTED or not re.search(r'100% tests passed, 0 tests failed out of 3\b',text):raise ValueError('native test execution incomplete or failed')
    return dict(tests=3,passed=3,failures=0,errors=0,skipped=0,names=sorted(rows))
def main():
    p=argparse.ArgumentParser();p.add_argument('legacy_build',nargs='?',type=Path);p.add_argument('--build',type=Path);p.add_argument('--log',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if (a.build is None)==(a.legacy_build is None) or (a.log is None)==(a.output is None):p.error('one build and one log/output required')
    build=a.build or a.legacy_build;log=a.log or a.output/'native.log';log.parent.mkdir(parents=True,exist_ok=True)
    report=a.output/'native_ctest.json' if a.output else None
    if report and report.exists():p.error('refuse existing native acceptance')
    def fail(message,text=''):
        log.write_text(text+'\n'+message+'\n');print(message,file=sys.stderr);return 2
    cache=build/'CMakeCache.txt'
    if not cache.is_file() or re.findall(r'^RAMPD_BUILD_TESTS:BOOL=(.*)$',cache.read_text(),re.M)!=['ON']:return fail('no configured RAMPD_BUILD_TESTS=ON')
    r=subprocess.run(['ctest','-N'],cwd=build,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    names=re.findall(r'^\s*Test\s+#\d+:\s+(\S+)\s*$',r.stdout,re.M)
    if r.returncode or len(names)!=3 or set(names)!=EXPECTED:return fail('missing mandatory native tests',r.stdout)
    r=subprocess.run(['ctest','--output-on-failure'],cwd=build,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    try:
        if r.returncode:raise ValueError('native test execution incomplete or failed')
        q=parse(r.stdout)
    except ValueError as e:return fail(str(e),r.stdout)
    log.write_text(r.stdout)
    if report:report.write_text(json.dumps(q,indent=2))
    print(json.dumps(q));return 0
if __name__=='__main__':raise SystemExit(main())
