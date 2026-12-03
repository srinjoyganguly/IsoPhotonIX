"""Check the installed mask/circuit CLI and execute its standalone Python and Jupyter comparison."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile
from qualify_fabricated_circuit import ROOT,load,save,sha


def check(state,site,wheel,receipt):
    example=ROOT/'examples/fabricated-circuit'
    cli=site/'bin/isophotonix'
    env={**os.environ,'PYTHONPATH':str(site)}
    controller=ROOT/'.local/notebook-qa/bin/python'
    with tempfile.TemporaryDirectory(prefix='isophotonix-mask-circuit-cli-') as scratch:
        work=Path(scratch)
        def execute(cmd,**kwargs):
            return subprocess.run(cmd,cwd=work,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,**kwargs)
        execute([cli,'gds','to-ports',str(example/'short_pair.gds'),'--process',str(example/'process.json'),
                 '--rules',str(example/'rules.json'),'--template',str(example/'template-r16.json'),
                 '-o','project.json','--receipt','audit.json'],env=env)
        execute([cli,'circuit','compare-direct',str(example/'measured-network.json'),str(example/'direct-two-gap.json'),
                 '-o','compare.json'],env=env)
        execute([cli,'circuit','export-comparison',str(example/'measured-network.json'),str(example/'direct-two-gap.json'),
                 '-o','replay.zip'],env=env)
        expected={'project.json':state/'cli-project.json','audit.json':state/'cli-mask.json','compare.json':state/'cli-comparison.json'}
        for k,v in expected.items():
            if load(work/k)!=load(v):raise ValueError(f'Installed {k} differs from physical campaign.')
        with zipfile.ZipFile(work/'replay.zip') as src:
            src.extractall(work)
        env.pop('PYTHONPATH',None)
        env.update(PATH=str(controller.parent)+os.pathsep+env['PATH'],JUPYTER_RUNTIME_DIR=str(work/'jupyter'),
                   IPYTHONDIR=str(work/'ipython'),MPLCONFIGDIR=str(work/'mpl'))
        python=json.loads(execute([controller,'compare.py'],env=env).stdout)
        if not python['matches_saved_result']:raise ValueError('Python compact analysis differs.')
        code=("import json,nbformat,os,sys,numpy;from nbclient import NotebookClient;from jupyter_client.kernelspec import KernelSpecManager;"
              "from pathlib import Path;"
              "p=Path('kernels/python3');p.mkdir(parents=True);"
              "p.joinpath('kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],"
              "'display_name':'IsoPhotonIX replay','language':'python'}));"
              "book=nbformat.read('compare.ipynb',as_version=4);"
              "client=NotebookClient(book,timeout=120,kernel_name='python3');"
              "client.km=client.create_kernel_manager();"
              "client.km.kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(p.parent.resolve())]);"
              "client.execute();nbformat.write(book,'executed.ipynb');print(numpy.__version__)")
        numpy_version=execute([controller,'-c',code],env=env).stdout.strip()
        cells=[r for r in load(work/'executed.ipynb')['cells'] if r['cell_type']=='code']
        output=''.join(''.join(o.get('text',[])) for cell in cells for o in cell['outputs'])
        if len(cells)!=2 or not all(c['execution_count'] for c in cells) or 'Matches the saved result: True' not in output:
            raise ValueError('Executed standalone notebook differed from published comparison.')
        report={'schema':'isophotonix-fabricated-installed-interface-v1','wheel_sha256':sha(wheel),
                'installed_cli_project_sha256':sha(work/'project.json'),'installed_cli_mask_report_sha256':sha(work/'audit.json'),
                'installed_cli_comparison_sha256':sha(work/'compare.json'),'offline_bundle_sha256':sha(work/'replay.zip'),
                'all_installed_results_match_source':True,'python':python,'notebook_cells':len(cells),
                'notebook_matches_saved':True,'numpy':numpy_version,'executed_notebook_sha256':sha(work/'executed.ipynb')}
        export=state/'published-analysis';export.mkdir(exist_ok=True)
        for name in ('replay.zip','executed.ipynb'):
            with (export/name).open('xb') as target:target.write((work/name).read_bytes())
    save(receipt,report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['state','site','wheel','receipt']:p.add_argument('--'+name,required=True,type=Path)
    args=p.parse_args();check(args.state.resolve(),args.site.resolve(),args.wheel.resolve(),args.receipt.resolve())
