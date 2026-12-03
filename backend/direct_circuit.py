"""Compare a collinear measured two-port circuit to an independently simulated two-port."""
import math
from numbers import Real
import numpy as np

from .compact_network import solve_circuit


def _waveguide(model):
    ports=model['ports']
    if (model['source']['kind']!='native-job' or len(ports)!=2
            or [p['outward'] for p in ports]!=['-x','+x']):
        raise ValueError('Use measured native two-port models ordered left (-x) to right (+x).')
    span=ports[1]['reference_plane_um']-ports[0]['reference_plane_um']
    if span<=0:raise ValueError('Left and right reference planes must have increasing x coordinates.')
    return ports,span


def _serial_planes(network,direct):
    by_id={i['id']:network['models'][i['model']] for i in network['instances']}
    ends=[tuple(v['endpoint']) for v in network['external_ports']]
    if len(ends)!=2 or len(network['connections'])!=len(by_id)-1:
        raise ValueError('Direct comparison requires one forward collinear two-port chain with two external planes.')
    links={}
    for edge in network['connections']:
        a,b=tuple(edge['a']),tuple(edge['b']);length=edge['length_um']
        links[a]=(b,length);links[b]=(a,length)
    point=ends[0];span=0.;visited=set();native_ports,native_span=_waveguide(direct)
    while True:
        instance,entry=point;model=by_id[instance];ports,length=_waveguide(model)
        if instance in visited or entry!=ports[0]['name']:
            raise ValueError('A collinear comparison must traverse each instance once, from its left to right port.')
        visited.add(instance);span+=length
        if model['basis_id']!=direct['basis_id']:
            raise ValueError('The direct reference has a different modal basis.')
        for port,native in zip(ports,native_ports,strict=True):
            if port['profile_id']!=native['profile_id']:
                raise ValueError('A component and direct reference use different mode cross sections, solvers or meshes.')
            for part in ('neff_real','neff_imag'):
                if not np.allclose(port[part],native[part],rtol=0,atol=1e-6):
                    raise ValueError('A component mode index differs from the direct reference.')
        exit_port=(instance,ports[1]['name'])
        if exit_port==ends[1]:break
        if exit_port not in links:raise ValueError('A serial internal connection is missing.')
        point,link=links[exit_port];span+=link
    if len(visited)!=len(by_id):raise ValueError('All circuit instances must lie on the serial optical path.')
    if not math.isclose(span,native_span,rel_tol=0,abs_tol=1e-8):
        raise ValueError(f'Total circuit reference-plane separation {span:g} µm differs from the direct device {native_span:g} µm.')
    return span


def _sample(record,i,j,k):
    return complex(record['s_real'][i][j][k],record['s_imag'][i][j][k])


def compare_direct(network, direct_model, *, power_tolerance=.035, complex_tolerance=.06,
                   phase_tolerance_rad=.12, weak_power_threshold=.02, weak_complex_tolerance=.04):
    """Evaluate signed, unfitted residuals against a direct native S matrix at matched planes.

    Power is |S|², phase is arg(S_compact S_direct*) in radians. When either power
    is at or below the weak threshold only absolute complex and power errors are tested.
    Input files are local measurement records. Physical layout equivalence beyond the
    modal cross section, plane spacing and orientation requires the original designs.
    """
    limits=_limits(power_tolerance,complex_tolerance,phase_tolerance_rad,weak_power_threshold,weak_complex_tolerance)
    pred=solve_circuit(network)
    # Exercise the same model schema, native spectral masks and basis conventions for the direct record.
    ports=direct_model.get('ports',[]) if isinstance(direct_model,dict) else []
    if not isinstance(ports,list) or len(ports)!=2 or any(not isinstance(p,dict) or 'name' not in p for p in ports):
        raise ValueError('Provide a direct two-port compact-model record.')
    direct=solve_circuit({'schema':'isophotonix-circuit','schema_version':1,'models':{'full':direct_model},
            'instances':[{'id':'device','model':'full'}],'connections':[],
            'external_ports':[{'name':name,'endpoint':['device',p['name']]} for name,p in zip(('left','right'),ports)]})
    if direct_model['source'].get('job_id') in {m['source'].get('job_id') for m in network['models'].values()}:
        raise ValueError('The direct reference must come from a separate native full-device job.')
    return compare_matrices(pred,direct,direct_model,limits,_serial_planes(network,direct_model))


def _limits(power_tolerance,complex_tolerance,phase_tolerance_rad,weak_power_threshold,weak_complex_tolerance):
    limits={'power_tolerance':power_tolerance,'complex_tolerance':complex_tolerance,
            'phase_tolerance_rad':phase_tolerance_rad,'weak_power_threshold':weak_power_threshold,
            'weak_complex_tolerance':weak_complex_tolerance}
    if any(isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v<0 for v in limits.values()):
        raise ValueError('Use finite, non-negative numerical tolerances.')
    if weak_power_threshold>1 or phase_tolerance_rad>math.pi:
        raise ValueError('Use a weak-power threshold in [0,1] and phase tolerance in [0,π] radians.')
    return limits


def compare_matrices(pred,direct,direct_model,limits,span):
    power_tolerance=limits['power_tolerance']
    complex_tolerance=limits['complex_tolerance']
    phase_tolerance_rad=limits['phase_tolerance_rad']
    weak_power_threshold=limits['weak_power_threshold']
    weak_complex_tolerance=limits['weak_complex_tolerance']
    n=len(direct['external_ports'])
    predicted_grid=np.asarray(pred['wavelength_um']);direct_grid=np.asarray(direct['wavelength_um'])
    if predicted_grid.shape!=direct_grid.shape or np.any(abs(predicted_grid-direct_grid)>4*np.spacing(np.maximum(predicted_grid,direct_grid))):
        raise ValueError('Native frequency grids differ; interpolation is unavailable.')
    rows=[]
    for i,wave in enumerate(direct['wavelength_um']):
        valid=pred['valid_bin'][i] and direct['valid_bin'][i]
        for a in range(n):
            for b in range(n):
                row=dict(wavelength_um=wave,channel=f'S{a+1}{b+1}',status='inconclusive')
                if valid:
                    x,y=_sample(pred,i,a,b),_sample(direct,i,a,b)
                    px,py=abs(x)**2,abs(y)**2
                    strong=min(px,py)>weak_power_threshold
                    phase=float(np.angle(x*y.conjugate())) if strong else None
                    diff=abs(x-y)
                    row.update(compact=[x.real,x.imag],direct=[y.real,y.imag],compact_power=px,direct_power=py,
                        signed_power_delta=px-py,complex_abs_delta=diff,signed_phase_delta_rad=phase,strong=strong,
                        power_pass=abs(px-py)<=power_tolerance,complex_pass=diff<=complex_tolerance,
                        weak_pass=None if strong else diff<=weak_complex_tolerance,
                        phase_pass=None if phase is None else abs(phase)<=phase_tolerance_rad)
                    row['status']='pass' if all(row[k] is not False for k in ('power_pass','complex_pass','weak_pass','phase_pass')) else 'fail'
                else:
                    row['reason']='; '.join(d['rows'][i]['reason'] for d in (pred,direct) if not d['valid_bin'][i])
                rows.append(row)
    def maxabs(key):
        return max((abs(r[key]) for r in rows if r.get(key) is not None),default=None)
    counts={name:sum(row['status']==name for row in rows) for name in ('pass','fail','inconclusive')}
    return {'schema':'isophotonix-direct-circuit-comparison','schema_version':1,
            'status':'fail' if counts['fail'] else 'inconclusive' if counts['inconclusive'] else 'pass',
            'reference_plane_span_um':span,'limits':limits,'direct_source':direct_model['source'],
            'component_sources':pred['source_models'],'matched_frequency_count':(counts['pass']+counts['fail'])//(n*n),
            'qualification_counts':counts,'robust_phase_count':sum(row.get('strong') is True for row in rows),
            'weak_count':sum(row.get('strong') is False for row in rows),'max_abs_delta_power':maxabs('signed_power_delta'),
            'max_abs_delta_complex':maxabs('complex_abs_delta'),'max_abs_delta_phase_rad':maxabs('signed_phase_delta_rad'),
            **{key+'_count':sum(row.get(key) is True for row in rows) for key in ('power_pass','complex_pass','phase_pass','weak_pass')},
            'rows':rows}
