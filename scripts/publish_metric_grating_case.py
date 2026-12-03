"""Publish only the verified physical observables and actual CUDA budget of a completed finite grating."""
import argparse
import fcntl
import hashlib
import os
import tempfile
import json
from pathlib import Path

from scripts.metric_native_checkpoint import sha


def publish(result, directory, acquisition_source):
    data=json.loads(result.read_bytes());source=json.loads(acquisition_source.read_bytes())
    stages={}
    for role,row in data["native"].items():
        stem=f"{data['geometry']}-mirror-y-{data['mesh_nm']}nm-{role}-run-gpu"
        report=directory/(stem+".json");archive=directory/(stem+".npz")
        telemetry_path=directory/(stem+"-telemetry.json");clock=json.loads(telemetry_path.read_bytes())
        if (row!=json.loads(report.read_bytes()) or row["raw_sha256"]!=sha(archive) or clock["native_report_sha256"]!=sha(report)
                or row["worker_sha256"]!=source["files"]["scripts/measure_finite_metric.py"]):
            raise ValueError("The signed native files, replay source or hardware measurements differ.")
        perf=row["performance"]
        if perf["platform"]!="gpu" or perf["cuda_event_elapsed_seconds"] is None or perf["steps"]!=row["executed_steps"]:
            raise ValueError("Only a completed native CUDA result can enter the measured grating table.")
        stages[role]=dict(raw_sha256=row["raw_sha256"],receipt_sha256=sha(report),telemetry_sha256=sha(telemetry_path),
                         cells=perf["cells"],shape=row["half_y_shape"],represented_shape=row["represented_shape"],
                         dt_seconds=row["dt_seconds"],steps=perf["steps"],observed_fs=perf["simulated_time_fs"],
                         compile_seconds=perf["compile_seconds"],synchronized_seconds=perf["synchronized_step_seconds"],
                         elapsed_cuda_seconds=perf["cuda_event_elapsed_seconds"],gpu=row["device_kind"],native=row["fdtdx_version"],jax=row["jax_version"],
                         global_framebuffer_peak_mib=clock["telemetry"]["global_peak_mib"],monitor_coverage=clock.get("all_native_steps_observed",False),
                         source_sha256=row["source_eh_sha256"],source_delay_sha256=row["source_delay_sha256"],permittivity_sha256=row["epsilon_sha256"],
                         window_fs=row["window_fs"],energy_and_time=row["duration"])
    if stages["device"]["source_sha256"]!=stages["reference"]["source_sha256"] or stages["device"]["source_delay_sha256"]!=stages["reference"]["source_delay_sha256"]:
        raise ValueError("Actual source and device use different injection registration.")
    result={k:data[k] for k in ("scope","geometry","mesh_nm","wavelength_um","commercial_reference_sha256","vendor_guide_power",
         "native_power","signed_power_error_pp","temporal_aperture_power_qualified","matched_vendor_power_qualified","max_last_two_guide_power_drift",
         "max_last_two_guide_phase_drift_rad","guide_time_phase_qualified","phase_anchor_qualified","max_physical_crop_power_difference",
         "max_physical_crop_s11_difference","receiver_neff","receiver_sha256","incident_field_check","accuracy_note","common_physical_planes")}
    spec=data["spectrum"]
    result.update(registered_source_tree=source["source_tree_sha256"],registered_source_git=source["git"],
                  stages=stages,s11=spec["s11"],s21=spec["s21"],return_gate=spec["weak_return_time"],
                  mesh_comparison=data.get("mesh_comparison"),commercial_complex=data.get("filed_complex_comparison"))
    return result


def write_asset(path,content):
    if path.is_file():
        if path.read_bytes()!=content:raise ValueError('Existing registered physical evidence differs: '+path.name)
        return
    with path.open('xb') as f:f.write(content)


def register(root,group,case,rows,assets):
    from backend.vendor_grating_sources import CASES,TREE
    if case not in CASES or group not in ('cases','transients','portable_replays','studio_checks','filed_receivers'):raise ValueError('Invalid measurement identity.')
    guard=Path(tempfile.gettempdir())/('isophotonix-metric-publication-'+hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:20]+'.lock')
    with guard.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        idx=root/'docs/verification/finite-fiber-metric-observations.json';index=json.loads(idx.read_bytes())
        if index['source_tree_sha256']!=TREE:raise ValueError('The observation index uses a different original operator.')
        for name,content in assets:write_asset(root/name,content)
        events=index.setdefault(group,{})
        if case in events and events[case]!=rows:raise ValueError('This bound physical observation already exists.')
        events[case]=rows
        # Existing attempts may have stopped between asset and reference publication. Only verified pairs enter the index.
        text=(json.dumps(index,indent=2,allow_nan=False)+'\n').encode()
        with tempfile.NamedTemporaryFile(dir=idx.parent,delete=False) as pending:
            pending.write(text);pending.flush();os.fsync(pending.fileno());tmp=Path(pending.name)
        os.replace(tmp,idx)


def field_asset(root,case,suffix,body):
    import gzip
    name=f'examples/metric-gratings/{case}-{suffix}.json'
    if (root/name).is_file():
        return name,body
    return name+'.gz',gzip.compress(body,compresslevel=9,mtime=0)


def register_spectrum(result,native,source,root):
    from scripts.capture_metric_strip_field import capture
    record=publish(result,native,source);g=record['geometry'];nm=record['mesh_nm'];case=f'{g}-{nm}'
    raw=native/f'{g}-mirror-y-{nm}nm-device-run-gpu.json'
    plane=capture(raw,1.55)
    if plane['source_sha256']!=record['stages']['device']['raw_sha256']:raise ValueError('Field and measurement do not share a native device.')
    r=(json.dumps(record,indent=2,allow_nan=False)+'\n').encode()
    f=(json.dumps(plane,separators=(',',':'),allow_nan=False)+'\n').encode()
    register(root,'cases',case,dict(result_sha256=hashlib.sha256(r).hexdigest(),field_sha256=hashlib.sha256(f).hexdigest()),
             [(f'docs/verification/finite-fiber-metric-{g}-{nm}nm.json',r),field_asset(root,case,'field',f)])


def register_transient(receipt,root):
    from scripts.capture_metric_transient import display
    row=json.loads(receipt.read_bytes());case=f"{row['layout']}-{row['mesh_nm']}"
    if row['role']!='device' or abs(row['completed_duration_fs']-360.)>=1:
        raise ValueError('The public comparison retains the registered 360 fs native device cut.')
    f=(json.dumps(display(receipt),separators=(',',':'),allow_nan=False)+'\n').encode()
    register(root,'transients',case,dict(export_sha256=hashlib.sha256(f).hexdigest(),state_sha256=row['native_state_sha256'],
                                     completed_steps=row['completed_steps'],detector_sample_fs=row['detector_sample_fs']),
             [field_asset(root,case,'transient',f)])


def register_filed_receiver(receipt,root):
    row=json.loads(receipt.read_bytes())
    case=f"{row['geometry']}-{row['mesh_nm']}"
    if row['geometry']!='lumerical' or row['mesh_nm'] not in (20,40):
        raise ValueError('Only the two filed curved-fiber designs have a registered alternate receiver.')
    observed=json.loads((root/f"docs/verification/finite-fiber-metric-lumerical-{row['mesh_nm']}nm.json").read_bytes())
    source=json.loads((root/'docs/verification/v012-grating-commercial-references.json').read_bytes())['lumerical']
    if row['project_sha256']!=source['project_sha256'] or row['source_archive_sha256']!=observed['stages']['device']['raw_sha256']:
        raise ValueError('Alternate receiver uses a different native field or commercial project.')
    check=row['comparison']
    if not check['filed_positive_guide_valid'] or check['filed_fiber_absolute_gauge_valid']:
        raise ValueError('Unexpected validity of the archived commercial mode.')
    register(root,'filed_receivers',case,row,[])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    r=sub.add_parser('spectrum');r.add_argument('--result',type=Path,required=True);r.add_argument('--native',type=Path,required=True)
    r.add_argument('--source',type=Path,required=True);r.add_argument('--root',type=Path,required=True)
    t=sub.add_parser('transient');t.add_argument('--receipt',type=Path,required=True);t.add_argument('--root',type=Path,required=True)
    f=sub.add_parser('filed');f.add_argument('--receipt',type=Path,required=True);f.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    if a.action=='filed':register_filed_receiver(a.receipt,a.root)
    elif a.action=='spectrum':register_spectrum(a.result,a.native,a.source,a.root)
    else:register_transient(a.receipt,a.root)
