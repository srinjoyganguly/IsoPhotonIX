"""Prepare or resume a sequenced same-role memory profile for the local rectilinear grating."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.finite_metric_admission import qualify, sha, protocol


def main(data,base,target,terminal=None):
    geom_a,nm_a=base
    geom_b,nm_b=target
    def native(geom,nm,role,stage,admission=None):
        stem=f'{geom}-mirror-y-{nm}nm-{role}-{stage}-gpu'
        report=data/(stem+'.json')
        telemetry=data/(stem+'-telemetry.json')
        if report.exists() or telemetry.exists():
            m=json.loads(report.read_bytes());t=json.loads(telemetry.read_bytes())
            if (m.get('terminal_control')!=terminal or m['protocol_sha256']!=sha(protocol(geom,terminal)) or sha(report)!=t['native_report_sha256']
                    or m['worker_sha256']!=sha(Path(__file__).with_name('measure_finite_metric.py'))
                    or m['grid_implementation_sha256']!=sha(Path(__file__).with_name('finite_grating_metric_grid.py'))):
                raise ValueError('An existing native metric memory record is incompatible.')
            return report,telemetry
        cmd=[sys.executable,'-m','scripts.measure_finite_metric','--geometry',geom,'--mesh-nm',str(nm),'--role',role,
             '--stage',stage,'--device','gpu','--domain','mirror-y','--output',str(data)]
        if terminal is not None:
            cmd+=['--terminal-control',terminal]
        if admission is not None:
            cmd+=['--admission',str(admission)]
        subprocess.run(cmd,check=True)
        return report,telemetry
    for role in ('reference','device'):
        begin,_=native(geom_a,nm_a,role,'plan')
        previous=None if geom_a in ('compact','ansys-compact') and nm_a==40 else data/f'{geom_a}-{nm_a}nm-{role}-admission.json'
        if previous is not None and not previous.exists():
            raise ValueError('Baseline requires prior measured resource admission.')
        step,tr=native(geom_a,nm_a,role,'probe',previous)
        fine,_=native(geom_b,nm_b,role,'plan')
        r=qualify(begin,step,tr,fine)
        dst=data/f'{geom_b}-{nm_b}nm-{role}-admission.json'
        if not dst.exists():
            dst.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        elif json.loads(dst.read_bytes())['profile']!=r['profile']:
            raise ValueError('A stored admission uses a different hardware or measurement.')
        print(role, r['profile']['required_free_mib'],r['at_profile']['free_mib'],r['fits_at_profile'],flush=True)
    return all(json.loads((data/f'{geom_b}-{nm_b}nm-{role}-admission.json').read_bytes())['fits_at_profile'] for role in ('reference','device'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--base',nargs=2,required=True,metavar=('GEOMETRY','NM'));p.add_argument('--candidate',nargs=2,required=True,metavar=('GEOMETRY','NM'))
    p.add_argument('--terminal-control',choices=('duration','lead-6um'))
    a=p.parse_args()
    if not main(a.data,(a.base[0],int(a.base[1])),(a.candidate[0],int(a.candidate[1])),a.terminal_control):
        print('The physical acquisition is withheld by the registered memory budget.')
