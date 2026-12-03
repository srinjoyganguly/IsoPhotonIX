"""Independently run the pinned public EBeam KLayout deck and the IsoPhotonIX metric checker."""
import argparse
import hashlib
import json
import mmap
import os
import struct
from pathlib import Path
import subprocess
import urllib.request
from xml.etree import ElementTree as ET

import klayout.db as db
import klayout.rdb as rdb

from backend.mask_drc import inspect_gds

REVISION='363fbb52eefa8669100499ab531d3fe7befc4867'
UPSTREAM='https://raw.githubusercontent.com/SiEPIC/SiEPIC_EBeam_PDK/'+REVISION+'/'
DECK='klayout/EBeam/drc/SiEPIC_EBeam_DRC.lydrc'
FILES={DECK:'341bdbd7c2aa3d67643e1f549a1c6162fdf153ed4831fe2437078b653ccab38b',
       'LICENSE.md':'b8b85ca6b2c23e333309b9bd75ca1274cdc0de95e4ed973a81b8d1ac074aaa22'}
LIMITS={'Si':(1,58,68),'SiN':(4,118,118)}


def source(root):
    for key,digest in FILES.items():
        path=root/Path(key).name
        if not path.is_file():
            with urllib.request.urlopen(UPSTREAM+key,timeout=60) as stream:
                raw=stream.read()
            if hashlib.sha256(raw).hexdigest()!=digest:
                raise ValueError('Changed public PDK input.')
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Public deck or license checksum mismatch.')
    return root/Path(DECK).name


def specimens(root):
    layout=db.Layout()
    layout.dbu=.001
    top=layout.create_cell('PUBLIC_RULE_CONTROLS');rows=[]
    for name,(layer,width,space) in LIMITS.items():
        li=layout.layer(layer,0)
        for rule,minimum in [('width',width),('space',space)]:
            for delta in (-1,0,1):
                distance=minimum+delta
                x=len(rows)*5000
                if rule=='width':
                    top.shapes(li).insert(db.Box(x,0,x+1000,distance))
                else:
                    top.shapes(li).insert(db.Box(x,0,x+1000,500))
                    top.shapes(li).insert(db.Box(x,500+distance,x+1000,1000+distance))
                rows.append(dict(layer=name,rule=rule,size_nm=distance,expected=delta<0))
        # This parallelogram has two 85 degree interior angles. It challenges the
        # default angle selection independently of the orthogonal threshold controls.
        x=len(rows)*5000
        points=[(x,0),(x+1000,0),(x+1087,1000),(x+87,1000)]
        top.shapes(li).insert(db.Polygon([db.Point(u,v) for u,v in points]))
        rows.append(dict(layer=name,rule='angle',nominal_interior_degree=85.03))
    top.shapes(layout.layer(99,0)).insert(db.Box(-1000,-1000,5000*len(rows),3000))
    path=root/'optical-rule-controls.gds';layout.write(str(path))
    return path,rows


def var_path(path, windows):
    return subprocess.check_output(['wslpath','-w',str(path.resolve())],text=True).strip() if windows else str(path.resolve())


def external_version(executable):
    if executable.lower().endswith('.exe'):
        # Read the fixed Win32 VERSIONINFO signature, version and product fields.
        # The batch binary used here is a GUI-subsystem executable with no -v stdout.
        with open(executable,'rb') as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as image:
            tag=struct.pack('<II',0xfeef04bd,0x10000)
            start=image.find(tag)
            if start<0 or image.find(tag,start+1)>=0:
                raise ValueError('No unique fixed Windows binary version record.')
            hi,lo=struct.unpack_from('<II',image,start+8)
            parts=[hi>>16,hi&65535,lo>>16,lo&65535]
            return '.'.join(str(v) for v in (parts if parts[-1] else parts[:-1]))
    version=subprocess.check_output([executable,'-b','-v'],text=True,timeout=30).strip()
    if not version:
        raise ValueError('KLayout did not report its native version.')
    return version


def external(executable, deck, layout, root):
    macro=ET.fromstring(deck.read_bytes())
    content=macro.find('text')
    old='report("SiEPIC-EBeam-PDK DRC")'
    if content.text.count(old)!=1:
        raise ValueError('Cannot bind the unchanged upstream rule block to batch files.')
    content.text=content.text.replace(old,'source($audit_input)\nreport("SiEPIC-EBeam-PDK DRC", $audit_output)')
    path=root/'batch-ebeam.lydrc';ET.ElementTree(macro).write(path,encoding='utf-8',xml_declaration=True)
    out=root/'upstream.lyrdb'
    windows=executable.lower().endswith('.exe') and os.name!='nt'
    local=lambda p:var_path(p,windows)
    args=[executable,'-b','-r',local(path),'-rd','audit_input='+local(layout),'-rd','audit_output='+local(out)]
    if out.exists():raise FileExistsError('Use a fresh output directory to ensure a newly executed upstream deck.')
    attempt=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
    (root/'upstream.log').write_bytes(attempt.stdout)
    if attempt.returncode or not out.exists():
        raise ValueError('The external KLayout batch failed. Inspect its log and report file.')
    dbreport=rdb.ReportDatabase('audit')
    dbreport.load(str(out))
    records=[]
    for item in dbreport.each_item():
        name=dbreport.category_by_id(item.category_id()).name()
        if name not in ('Si_width','Si_space','SiN_width','SiN_space'):continue
        for value in item.each_value():
            if not value.is_edge_pair():raise ValueError('Expected a native edge pair.')
            box=value.edge_pair().bbox()
            records.append((int((box.center().x+1)//5),name))
    return records,out


def product(layout, *, deck_angles=False):
    # The optical test rules use only native mask dimensions. The declared vertical
    # positions materialize the GDS table and are deliberately excluded from signoff.
    mats=[{'name':name,'layer':layer,'datatype':0,'z_min_um':0.,'z_max_um':.22,
           'material':{'id':name.lower(),'name':name,'model':'constant-nk','reference_wavelength_um':1.55,'source':'Synthetic mask-audit material.','notes':'Vertical optical interpretation is outside these mask rules.','n':n,'k':0.}}
          for name,layer,n in [('Si',1,3.47),('SiN',4,2.)]]
    proc={'schema':'isophotonix-process','schema_version':1,'layers':mats}
    rules={'schema':'isophotonix-mask-rules','schema_version':1,'layers':[
      {'layer':l,'datatype':0,'min_width_um':w/1000,'min_space_um':s/1000}
      for l,w,s in LIMITS.values()]}
    if deck_angles:
        for rule in rules['layers']:
            rule.update(width_ignore_angle_deg=80.,space_ignore_angle_deg=80.)
    actual=inspect_gds(layout.read_bytes(),proc,rules,'PUBLIC_RULE_CONTROLS')
    layers={1:'Si',4:'SiN'}
    if len(actual['markers'])!=actual['total_violations']:raise ValueError('Local edge markers were truncated.')
    found=[]
    for hit in actual['markers']:
        xs=[p[0] for edge in ('first_um','second_um') for p in hit[edge]]
        found.append((int(((min(xs)+max(xs))/2+1)//5),layers[hit['layer']]+'_'+hit['rule']))
    return found,actual


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('--klayout',required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    deck=source(args.folder);layout,rows=specimens(args.folder)
    a,report=external(args.klayout,deck,layout,args.folder);b,own=product(layout)
    configured,custom=product(layout,deck_angles=True)
    for i,row in enumerate(rows):
        row['upstream_native_markers']=[rule for j,rule in a if i==j]
        row['local_native_markers']=[rule for j,rule in b if i==j]
        row['configured_native_markers']=[rule for j,rule in configured if i==j]
        row['configured_matches_external']=sorted(row['configured_native_markers'])==sorted(row['upstream_native_markers'])
        if 'expected' in row:
            tag=row['layer']+'_'+row['rule']
            row['registered_pass']=((tag in row['upstream_native_markers'])==
                                     (tag in row['local_native_markers'])==row['expected'])
    res={'upstream_revision':REVISION,'source_urls':{k:UPSTREAM+k for k in FILES},'input_sha256':FILES,
         'deck_authors':['Lukas Chrostowski','Mustafa Hammood'],'license':'MIT; Lukas Chrostowski and contributors (2016–2020).',
         'dbu_um':.001,'effective_limits_nm':{k:{'layer':l,'datatype':0,'width':w,'space':s} for k,(l,w,s) in LIMITS.items()},
         'external_report_sha256':hashlib.sha256(report.read_bytes()).hexdigest(),
         'gds_sha256':own['gds_sha256'],'local_engine':own['version'],'external_KLayout_file_version':external_version(args.klayout),'rows':rows,
         'all_configured_match':all(r['configured_matches_external'] for r in rows),'configured_rules':custom['rules'],'orthogonal_controls_pass':all(row['registered_pass'] for row in rows if 'expected' in row),
         'scope':'External batch runs the complete upstream rules after binding input and report paths. Comparison covers optical width/space on 1/0 and 4/0 for named coupons. The upstream rules use 80 degree angle selection and a 2 nm tolerance. IsoPhotonIX default selection uses 90 degrees; explicitly selected 80 degree width and space checks are scored separately. Other device-boundary, metal, enclosure and foundry rules are outside this comparison.'}
    if not res['orthogonal_controls_pass']:print('One or more threshold controls failed.')
    with args.output.open('x') as f:json.dump(res,f,indent=2,allow_nan=False);f.write('\n')
    print(res['orthogonal_controls_pass'],[(r['layer'],r['upstream_native_markers'],r['local_native_markers']) for r in rows if r['rule']=='angle'])
