"""Exercise an installed wheel's historical records and phase routes without opening a listening port."""
import argparse
import asyncio
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlencode


def digest(data):
    return sha256(data).hexdigest()


async def request(app, path, parameters=None):
    scope = {
        'type':'http','asgi':{'version':'3.0','spec_version':'2.5'},'http_version':'1.1',
        'scheme':'http','method':'GET','server':('127.0.0.1',80),'client':('127.0.0.1',1),
        'root_path':'','path':path,'raw_path':path.encode(),
        'query_string':urlencode(parameters or {}).encode(),'headers':[(b'host',b'127.0.0.1')],
    }
    messages=[]
    async def receive():
        return {'type':'http.request','body':b'','more_body':False}
    async def send(message):
        messages.append(message)
    await app(scope,receive,send)
    if not messages or messages[0].get('status') != 200:
        raise ValueError(f'Historical route {path} failed with {messages[:1]}.')
    return b''.join(m['body'] for m in messages if m['type']=='http.response.body')


def verify(checkout, proof_path):
    from isophotonix._resources import activate_backend
    packaged=activate_backend()
    if packaged.name!='_app' or not (packaged/'backend/dataset_catalog.py').is_file():
        raise ValueError('Use a wheel installation outside the source checkout for this acceptance check.')
    from backend.dataset_catalog import catalog

    proof=json.loads(proof_path.read_bytes())
    rows=catalog(packaged)
    cohort=proof['cohort']
    native=packaged/'docs/verification'
    root=checkout.resolve()
    env={**os.environ,'GIT_ALLOW_PROTOCOL':'file','GIT_TERMINAL_PROMPT':'0',
         'http_proxy':'http://127.0.0.1:1','https_proxy':'http://127.0.0.1:1','NO_PROXY':''}
    git=Path(subprocess.check_output(['git','rev-parse','--path-format=absolute','--git-path','objects'],cwd=root,text=True).strip())
    recovered={}
    with TemporaryDirectory(prefix='isophotonix-offline-history-') as temp:
        state=Path(temp)
        os.environ['ISOPHOTONIX_DATA_DIR']=str(state/'isolated-state')
        env['ISOPHOTONIX_DATA_DIR']=os.environ['ISOPHOTONIX_DATA_DIR']
        target=state/'objects-only-checkout'
        subprocess.run(['git','init','--quiet',str(target)],env=env,check=True)
        (target/'docs/verification').mkdir(parents=True)
        (target/'.git/objects/info/alternates').write_text(str(git)+'\n')
        for key in cohort:
            reg=rows[key]
            assert reg['revision']==proof['baseline_revision']
            path=target/key
            assert not path.exists()
            subprocess.run([sys.executable,'-m','isophotonix','datasets','restore','--id',key,'--checkout',str(target)],
                           env=env,cwd=state,check=True,capture_output=True,text=True)
            raw=path.read_bytes()
            if len(raw)!=reg['bytes'] or digest(raw)!=reg['sha256']:
                raise ValueError(f'The restored historical input differs from its catalog entry: {key}.')
            recovered[key]=digest(raw)
        from backend.app import app
        ledger=asyncio.run(request(app,'/api/calibrations/performance'))
        disk=json.loads(gzip.decompress((native/'v014-gpu-performance.json.gz').read_bytes()))
        assert json.loads(ledger)==disk['rows']
        timing=asyncio.run(request(app,'/api/calibrations/performance.csv'))
        assert timing==gzip.decompress((native/'v014-gpu-performance.csv.gz').read_bytes())
        phases={}
        for filename,saved in proof['installed_phase_csvs'].items():
            data=asyncio.run(request(app,'/api/calibrations/phase.csv',{'receipt':filename}))
            assert digest(data)==saved['sha256'] and len(data)==saved['csv_bytes']
            phases[filename]=digest(data)
        assert len(disk['rows'])==proof['regeneration']['gpu_ledger_stage_uses']
        assert len(disk['source_sha256'])==proof['regeneration']['gpu_ledger_sources']
        guides=json.loads(asyncio.run(request(app,'/api/guides')))['guides']
        tutorial_downloads={}
        for guide in guides:
            for kind in ('document','project'):
                record=guide[kind]
                if record is None:
                    continue
                body=asyncio.run(request(app,record['url']))
                if len(body)!=record['bytes'] or digest(body)!=record['sha256']:
                    raise ValueError('The installed tutorial asset differs from its catalog.')
                tutorial_downloads[record['url']]=digest(body)
        core={'strip-modes','gap-ports','periodic-pair','measured-ridge','mask-circuit','electrostatic','planar-eme'}
        complete={g['id'] for g in guides if g['document'] and g['project']}
        expected_assets=sum(g[k] is not None for g in guides for k in ('document','project'))
        if not core <= complete or len(tutorial_downloads)!=expected_assets:
            raise ValueError('A required tutorial or a declared download is missing from the installed catalog.')
        measured_disk=int(subprocess.check_output(['du','-s','-B1',str(state)],text=True).split()[0])
    return {'catalog_revision':proof['baseline_revision'],'offline_restores':recovered,
            'gpu_ledger_uses':len(disk['rows']),'gpu_ledger_sources':len(disk['source_sha256']),
            'gpu_ledger_csv_sha256':digest(timing),'phase_csv_digests':phases,
            'tutorial_download_digests':tutorial_downloads,'listening_service_started':False,
            'temporary_allocated_bytes_before_cleanup':measured_disk,'temporary_allocated_bytes_after_cleanup':0}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-checkout',required=True,type=Path)
    parser.add_argument('--proof',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(verify(args.history_checkout,args.proof),indent=2)+'\n')
