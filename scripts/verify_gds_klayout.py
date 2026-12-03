"""Qualify a two-layer mask in gdstk and an independent, locally installed KLayout batch reader."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from isophotonix.gds import export_gds,import_gds


def example():
    document=json.loads((ROOT/'examples/process-mask-project.json').read_bytes())
    return document['geometry'],document['process']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--klayout',required=True,type=Path)
    p.add_argument('--receipt',required=True,type=Path)
    p.add_argument('--scratch-parent',type=Path)
    args=p.parse_args()
    geometry,stack=example()
    with tempfile.TemporaryDirectory(prefix='isophotonix-mask-',dir=args.scratch_parent) as tmp:
        folder=Path(tmp);mask=folder/'mask.gds';sidecar=folder/'identity.json'
        report=export_gds(geometry,stack,mask,sidecar_path=sidecar)
        recovered=import_gds(mask,stack,sidecar=json.loads(sidecar.read_bytes()))
        plain=import_gds(mask,stack)
        if recovered['geometry']!=geometry or plain['geometry']['components']:
            raise ValueError('Unexpected identity reconstruction.')
        mask2=folder/'second.gds'
        rep2=export_gds(plain['geometry'],stack,mask2,hierarchy=plain['hierarchy'])
        if (report['cell_count'],report['reference_count']) != (rep2['cell_count'],rep2['reference_count']):
            raise ValueError('Imported hierarchy was lost.')
        ruby=folder/'measure.rb'
        ruby.write_text("""include RBA
require 'json'
d = RBA::Layout.new
d.read($mask)
e = RBA::Layout.new
e.read($second)
top = d.top_cell
other = e.top_cell
areas, delta = {}, {}
d.layer_indexes.each do |index|
  l = d.get_info(index)
  tag = "#{l.layer}/#{l.datatype}"
  mask = RBA::Region.new(top.begin_shapes_rec(index)).merged
  match = RBA::Region.new(other.begin_shapes_rec(e.layer(l.layer, l.datatype))).merged
  areas[tag] = mask.area * d.dbu ** 2
  delta[tag] = (mask ^ match).area * d.dbu ** 2
end
v = {version: RBA::Application.instance.version, dbu_um: d.dbu, top_cell: top.name,
     cell_count: d.cells, reference_count: d.each_cell.map { |c| c.each_inst.count }.sum,
     area_um2: areas, reexport_xor_um2: delta}
File.write($receipt, JSON.generate(v))
""")
        def native(path):
            if args.klayout.suffix.lower()=='.exe':
                return subprocess.check_output(['wslpath','-w',str(path)],text=True).strip()
            return str(path)
        output=folder/'klayout.json'
        subprocess.run([str(args.klayout),'-b','-r',native(ruby),'-rd','mask='+native(mask),
                        '-rd','second='+native(mask2),'-rd','receipt='+native(output)],check=True,timeout=90)
        audit=json.loads(output.read_bytes())
        error={k:abs(v-audit['area_um2'][k]) for k,v in report['layer_areas_um2'].items()}
        tol=report['precision_um']**2
        gates={'identical_editor_scene_with_sidecar':recovered['geometry']==geometry,
               'bare_gds_has_no_fabricated_ports':not plain['geometry']['components'],
               'dbu_um_equal':audit['dbu_um']==report['precision_um'],
               'identical_pairs':set(audit['area_um2'])==set(report['layer_areas_um2']),
               'top_and_hierarchy_match':all(report[k]==audit[k] for k in ('top_cell','cell_count','reference_count')),
               'occupied_area_within_one_dbu_squared':max(error.values())<=tol,
               'independent_reexport_xor_zero':not any(audit['reexport_xor_um2'].values())}
        result={'schema':'isophotonix-gds-interoperability-v1','gdstk':report.get('gdstk_version'),'klayout':audit,
                'isophotonix':report,'max_area_error_um2':max(error.values()),'one_dbu_squared_um2':tol,
                'geometry_sha256':recovered['report'].get('geometry_sha256'),
                'stream_sha256':hashlib.sha256(mask.read_bytes()).hexdigest(),
                'reexport_stream_sha256':hashlib.sha256(mask2.read_bytes()).hexdigest(),
                'gates':gates,'passed':all(gates.values()),'case':'Two repeated, rotated strips on layer 7/3 and a separate finite-height ring and bus mask on 30/1.'}
        with args.receipt.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
        print(json.dumps(result['gates']))
        if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
