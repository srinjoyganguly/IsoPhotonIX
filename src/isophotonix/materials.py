"""Create measured optical materials and inspect passive films and finite 3D fields."""
import json
from pathlib import Path
from ._resources import activate_backend
activate_backend()
from backend.material_comparison import compare_optical_tables
from backend.causal_film import example_film,example_film_heat
from backend.causal_layout import example_causal_layout,example_uniaxial_layout,probe_response
from backend.film_results import film_response
from backend.geometry_draft import evaluate_material,validate_material
from backend.project import Project, normalize_project
from backend import thermo_optic as _thermal
from backend.material_fit import ridge_from_fit, FitRequest, example_table, fit_optical_table as _fit, film_from_fit, assign_fitted_material
from backend.material_fit_export import fit_bundle, with_qualification
from backend.polarization import analyze_trace
from backend.polarization_export import bundle as _polarization_bundle

__all__=['compare_optical_tables','example_table','fit_optical_table','film_from_fit','assign_fitted_material','ridge_from_fit','fit_bundle','new_causal_film_project','read_film_result','new_film_heat_project','new_causal_layout_project','read_layout_probe','new_uniaxial_layout_project','evaluate_material','validate_material','analyze_probe_polarization','polarization_bundle','thermo_optic','thermo_optic_bundle']


def fit_optical_table(request):
    """Return the local fit, source holdouts and separately scoped transfer evidence."""
    return with_qualification(_fit(request))


def new_causal_film_project():
    return normalize_project(example_film().model_dump())


def new_film_heat_project():
    return normalize_project(example_film_heat().model_dump())


def _thermal_inputs(project, study, eta_per_k):
    doc = normalize_project(project.model_dump() if isinstance(project, Project) else project)
    if doc.material_fit or doc.material_library:
        raise ValueError('Use the synthetic heat example without fitted materials.')
    cfg = doc.compile(study).model_dump()
    example = example_film_heat().model_dump()
    if (not cfg.get('heat_flow') or any(cfg.get(k) != example[k] for k in (
            'study_type','film_object_id','wavelength_min_um','wavelength_max_um',
            'frequency_points','geometry','solver','device'))):
        raise ValueError('Use the original material heat-example film, geometry and frequency grid.')
    settings = cfg['heat_flow']
    if any(settings[k] != example['heat_flow'][k] for k in (
            'conductivity_w_m_k','front_temperature_k','rear_temperature_k')):
        raise ValueError('Use conductivity 1.4 W/(m K) and fixed 300 K faces.')
    return dict(irradiance_w_m2=settings['irradiance_w_m2'],
                wavelength_index=settings['wavelength_index'],eta_per_k=eta_per_k)


def thermo_optic(project, *, study=None, eta_per_k=.0005):
    """Compare fixed and temperature-dependent synthetic films analytically."""
    return _thermal.calculate(_thermal_inputs(project, study, eta_per_k))


def thermo_optic_bundle(project, *, study=None, eta_per_k=.0005):
    """Export portable Python, notebook, CSV profiles and reference results."""
    return _thermal.bundle(_thermal_inputs(project, study, eta_per_k))


def new_causal_layout_project():
    return normalize_project(example_causal_layout().model_dump())


def new_uniaxial_layout_project():
    return normalize_project(example_uniaxial_layout().model_dump())


def read_layout_probe(directory):
    return probe_response(Path(directory))


def analyze_probe_polarization(directory,*,plane,start_fs,stop_fs):
    return analyze_trace(read_layout_probe(directory),plane=plane,start_fs=start_fs,stop_fs=stop_fs)


def polarization_bundle(directory,*,plane,start_fs,stop_fs):
    return _polarization_bundle(read_layout_probe(directory),plane=plane,start_fs=start_fs,stop_fs=stop_fs)


def read_film_result(directory):
    return film_response(Path(directory))


def add_cli(commands):
    cmd=commands.add_parser('material',help='create a passive dispersive film or inspect actual measured spectra')
    actions=cmd.add_subparsers(dest='operation',required=True)
    new=actions.add_parser('example',help='create the canonical Lorentz-film project')
    new.add_argument('--output','-o',type=Path,required=True)
    heat=actions.add_parser('heat-example',help='create a film with measured optical absorption and steady conduction')
    heat.add_argument('--output','-o',type=Path,required=True)
    coupled=actions.add_parser('thermo-optic',help='predict synthetic heat-example feedback analytically, without Meep')
    coupled.add_argument('input',type=Path,help='editable heat-example project')
    coupled.add_argument('--study',help='select the film study ID')
    coupled.add_argument('--eta-per-k',type=float,default=.0005,help='assumed fractional pole redshift per kelvin (default 0.0005)')
    outputs=coupled.add_mutually_exclusive_group()
    outputs.add_argument('--output','-o',type=Path)
    outputs.add_argument('--bundle',type=Path,help='write portable Python and notebook ZIP')
    layout=actions.add_parser('layout-example',help='create a finite Lorentz guide with a native field probe')
    layout.add_argument('--output','-o',type=Path,required=True)
    crystal=actions.add_parser('uniaxial-example',help='create a finite guide with real dielectric tensors and a vector field probe')
    crystal.add_argument('--output','-o',type=Path,required=True)
    probe=actions.add_parser('probe',help='inspect the saved native 3D field probe')
    probe.add_argument('input',type=Path)
    probe.add_argument('--output','-o',type=Path)
    for command in ('polarization','polarization-export'):
        ellipse=actions.add_parser(command,help='fit the source-frequency ellipse of a stored three-component point probe')
        ellipse.add_argument('input',type=Path,help='completed local field run directory')
        ellipse.add_argument('--plane',choices=['xy','xz','yz'],required=True)
        ellipse.add_argument('--start-fs',type=float,required=True)
        ellipse.add_argument('--stop-fs',type=float,required=True)
        ellipse.add_argument('--output','-o',type=Path,required=command=='polarization-export')
    for operation in ('fit','fit-film','fit-export','fit-assign','fit-ridge'):
        fit = actions.add_parser(operation,help='fit a passive material from a measured optical table')
        source = fit.add_mutually_exclusive_group()
        source.add_argument('--table',type=Path,help='JSON table with name, source, wavelength_um, n and k')
        source.add_argument('--example',choices=['silicon-295K','green-300K','jellison-room-temperature'],default='silicon-295K')
        fit.add_argument('--method',choices=['fixed-dictionary','continuous-variable-projection'],default='fixed-dictionary')
        fit.add_argument('--weighting',choices=['absolute','absolute-and-relative'],default='absolute')
        fit.add_argument('--max-poles',type=int,choices=[1,2],default=2)
        fit.add_argument('--output','-o',type=Path,required=operation!='fit')
        if operation=='fit-ridge':
            fit.add_argument('--target',choices=['meep/cpu','fdtdx/cpu','fdtdx/gpu'],required=True)
            fit.add_argument('--wavelength',type=float,help='in-band vacuum wavelength in micrometres (default 0.95 if covered, otherwise the middle table sample)')
            fit.add_argument('--allow-failed-fit',action='store_true')
        if operation=='fit-assign':
            fit.add_argument('--project',type=Path,required=True,help='existing editable design')
            fit.add_argument('--solid',action='append',required=True,help='solid ID; repeat for multiple solids')
            fit.add_argument('--allow-failed-fit',action='store_true')
        if operation=='fit-film':
            fit.add_argument('--interface-sampling',choices=['native-block','tangential-cell-average'],default='native-block')
            fit.add_argument('--allow-failed-fit',action='store_true')
            fit.add_argument('--thickness',type=float,default=.35,help='film thickness in micrometres')
            fit.add_argument('--resolution',type=int,default=128,help='cells per micrometre')
            fit.add_argument('--band',type=float,nargs=2,metavar=('MIN_UM','MAX_UM'))
    compare=actions.add_parser('compare-tables',help='compare independent measurements at identical wavelengths and predict air/film/air powers')
    compare.add_argument('left',type=Path)
    compare.add_argument('right',type=Path)
    compare.add_argument('--thickness-um',type=float,default=1.)
    compare.add_argument('--k-step-left',type=float,default=0.,help='left table k reporting increment, zero for exact tabulated values')
    compare.add_argument('--k-step-right',type=float,default=0.,help='right table k reporting increment')
    choice=compare.add_mutually_exclusive_group()
    choice.add_argument('--output','-o',type=Path)
    choice.add_argument('--bundle',type=Path,help='write the two source tables, Python and an executable notebook to a new ZIP')
    inspect=actions.add_parser('spectrum',help='inspect a completed causal-film job directory')
    inspect.add_argument('input',type=Path)
    inspect.add_argument('--output','-o',type=Path)


def run_cli(args):
    if args.operation=='thermo-optic':
        from .project import read_project
        if not args.input.is_file():
            raise ValueError('Supply an editable heat-example project. Use material spectrum for completed runs.')
        project=read_project(args.input)
        options=dict(study=args.study,eta_per_k=args.eta_per_k)
        if args.bundle:
            payload=thermo_optic_bundle(project,**options)
            with args.bundle.open('xb') as stream:
                stream.write(payload)
        else:
            data=json.dumps(thermo_optic(project,**options),allow_nan=False,indent=2)+'\n'
            if args.output is None:
                print(data,end='')
            else:
                with args.output.open('x') as stream:
                    stream.write(data)
        return 0
    starters={'example':new_causal_film_project,'layout-example':new_causal_layout_project,'heat-example':new_film_heat_project,'uniaxial-example':new_uniaxial_layout_project}
    if args.operation=='compare-tables':
        from backend.project import parse_json
        tables=[]
        for path in (args.left,args.right):
            if path.stat().st_size>256*1024:raise ValueError('Limit each measured table to 256 KiB.')
            tables.append(parse_json(path.read_bytes()))
        options=dict(left=tables[0],right=tables[1],thickness_um=args.thickness_um,k_step_left=args.k_step_left,k_step_right=args.k_step_right)
        if args.bundle:
            from backend.material_comparison_export import bundle
            payload=bundle(options)
            with args.bundle.open('xb') as stream:stream.write(payload)
            return 0
        comparison=compare_optical_tables(**options)
        text=json.dumps(comparison,indent=2,allow_nan=False)+'\n'
        if args.output is None:print(text,end='')
        else:
            with args.output.open('x') as stream:stream.write(text)
        return 0
    if args.operation in ('fit','fit-film','fit-export','fit-assign','fit-ridge'):
        from .project import save_project
        from backend.project import parse_json
        if args.table is not None and args.table.stat().st_size>256*1024:
            raise ValueError('Limit measured material tables to 256 KiB.')
        table=parse_json(args.table.read_bytes()) if args.table is not None else example_table(args.example)
        inputs=FitRequest(table=table,method=args.method,weighting=args.weighting,max_poles=args.max_poles)
        if args.operation=='fit-film':
            project=film_from_fit(inputs,allow_failed_fit=args.allow_failed_fit,thickness_um=args.thickness,
                                  resolution=args.resolution,wavelengths=args.band,interface_sampling=args.interface_sampling)
            save_project(project,args.output)
        elif args.operation=='fit-ridge':
            wavelength=args.wavelength
            if wavelength is None:
                waves=inputs.table.wavelength_um
                wavelength=.95 if waves[0] <= .95 <= waves[-1] else waves[len(waves)//2]
            save_project(ridge_from_fit(inputs,target=args.target,wavelength_um=wavelength,
                                        allow_failed_fit=args.allow_failed_fit),args.output)
        elif args.operation=='fit-assign':
            from .project import read_project
            project=assign_fitted_material(read_project(args.project),inputs,args.solid,allow_failed_fit=args.allow_failed_fit)
            save_project(project,args.output)
        elif args.operation=='fit-export':
            data=fit_bundle(inputs)
            with args.output.open('xb') as stream:stream.write(data)
        else:
            data=json.dumps(fit_optical_table(inputs),indent=2,allow_nan=False)+'\n'
            if args.output is None:print(data,end='')
            else:
                with args.output.open('x') as stream:stream.write(data)
        return 0
    if args.operation in starters:
        from .project import save_project
        project=starters[args.operation]()
        save_project(project,args.output)
    else:
        if args.operation.startswith('polarization'):
            options={'plane':args.plane,'start_fs':args.start_fs,'stop_fs':args.stop_fs}
            if args.operation=='polarization-export':
                archive=polarization_bundle(args.input,**options)
                with args.output.open('xb') as stream:stream.write(archive)
                return 0
            result=analyze_probe_polarization(args.input,**options)
        else:result=read_layout_probe(args.input) if args.operation=='probe' else read_film_result(args.input)
        data=json.dumps(result,indent=2,allow_nan=False)+'\n'
        if args.output is None:print(data,end='')
        else:
            with args.output.open('x') as stream:stream.write(data)
    return 0
