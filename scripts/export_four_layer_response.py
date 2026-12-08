#!/usr/bin/env python3
"""Generate new supervision views of existing audited pairs; no new scenarios."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.response_four_layer import export
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--audit-receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(export(a.source,a.audit_receipt,a.output))
