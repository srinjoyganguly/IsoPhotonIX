"""Cross actual fixed strip fields and observation grids, keeping both physical moments."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

RESOLUTIONS = (15,30,60,90,120,150)
PRINTED = np.array([0.19145485,0.35608204])
ROOT = Path(__file__).resolve().parents[1]


def edges(nodes, bounds):
    return np.r_[bounds[0], (nodes[:-1]+nodes[1:])/2, bounds[1]]


def measured(folder, n):
    receipt = json.loads((folder/f"tidy-r{n}-native.json").read_bytes())
    raw = folder/receipt["array_file"]
    if hashlib.sha256(raw.read_bytes()).hexdigest() != receipt["array_sha256"]:
        raise ValueError("A native field archive differs from its recorded digest.")
    with np.load(raw,allow_pickle=False) as archive:
        data = dict(archive)
    y,z = data["y_um"], data["z_um"]
    bounds = data["monitor_bounds_yz_um"]
    ye,ze = edges(y,bounds[0]),edges(z,bounds[1])
    weights = np.outer(np.diff(ye),np.diff(ze))
    np.testing.assert_allclose(weights,data["vendor_differential_area_um2"],rtol=1e-10,atol=1e-15)
    return dict(y=y,z=z,ye=ye,ze=ze,w=weights,field=data["electric"],area=data["native_mode_area_um2"],
                sha256=receipt["array_sha256"])


def bracket(axis, query):
    if np.min(query)<axis[0]-1e-10 or np.max(query)>axis[-1]+1e-10:
        raise ValueError("The observation would extrapolate beyond the measured field.")
    k=np.clip(np.searchsorted(axis,query)-1,0,len(axis)-2)
    return k,np.clip((query-axis[k])/(axis[k+1]-axis[k]),0,1)


def electric_at(src, dst):
    yi,wy=bracket(src['y'],dst['y'])
    zi,wz=bracket(src['z'],dst['z'])
    a=src['field'][:,:,yi,:]*(1-wy[:,None])+src['field'][:,:,yi+1,:]*wy[:,None]
    return a[:,:,:,zi]*(1-wz)+a[:,:,:,zi+1]*wz


def overlaps(target,source):
    return np.maximum(0,np.minimum(target[1:,None],source[None,1:])-np.maximum(target[:-1,None],source[None,:-1]))


def area(i,i2,w):
    return np.sum(i*w,axis=(-2,-1))**2/np.sum(i2*w,axis=(-2,-1))


def assess(folder):
    grids={n:measured(folder,n) for n in RESOLUTIONS}
    records=[]
    for n,src in grids.items():
        source_i=np.sum(abs(src['field'])**2,axis=1)
        for target,dst in grids.items():
            np.testing.assert_allclose([src['ye'][0],src['ye'][-1],src['ze'][0],src['ze'][-1]],
                                       [dst['ye'][0],dst['ye'][-1],dst['ze'][0],dst['ze'][-1]],atol=1e-11,rtol=0)
            i=np.sum(abs(electric_at(src,dst))**2,axis=1)
            sampled=area(i,i**2,dst['w'])
            ym=overlaps(dst['ye'],src['ye']);zm=overlaps(dst['ze'],src['ze'])
            iavg=(ym@source_i@zm.T)/dst['w']
            i2avg=(ym@(source_i**2)@zm.T)/dst['w']
            conservative=area(iavg,i2avg,dst['w'])
            raw=area(source_i,source_i**2,src['w'])
            np.testing.assert_allclose(conservative,raw,rtol=1e-10,atol=0)
            if n==target:
                np.testing.assert_allclose(sampled,src['area'],rtol=3e-6,atol=0)
            records.append(dict(source=n,readout=target,point_area_um2=sampled.tolist(),
                conserved_area_um2=conservative.tolist(),square_after_averaging_um2=area(iavg,iavg**2,dst['w']).tolist()))
    selected=np.array([row['point_area_um2'] for row in records if row['source'] in (120,150) and row['readout']==15])
    difference=selected/PRINTED-1
    change=abs(selected[0]/selected[1]-1)
    protocol=ROOT/'docs/verification/strip-observation-grid-protocol.json'
    return dict(protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),mode_order=['quasi-TE','quasi-TM'],
        source_sha256={k:v['sha256'] for k,v in grids.items()},printed_area_um2=PRINTED.tolist(),rows=records,
        signed_fractional_error_at_default_readout=difference.tolist(),two_source_relative_difference=change.tolist(),
        readout_alone_passes=(np.all(abs(difference)<=.01,axis=0)&(change<=.01)).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();report=assess(args.folder)
    with args.output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({k:report[k] for k in ('signed_fractional_error_at_default_readout','two_source_relative_difference','readout_alone_passes')}))
