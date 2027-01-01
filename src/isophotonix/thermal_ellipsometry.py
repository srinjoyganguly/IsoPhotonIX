"""Predict a passive film at a chosen temperature and test it against held-out tables.

Use python -m isophotonix.thermal_ellipsometry --help or call analyse() directly.
No network, device time stepping, heating law or hidden extrapolation is involved.
"""
import argparse
import cmath
from hashlib import sha256
import json
import math
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ._resources import activate_backend
from ._thermal_example import example, provenance
from ._thermal_tolerance import minimum_transmission

activate_backend()
from backend.geometry_draft import evaluate_material, validate_material
from backend.material_fit import FitLimits, OpticalTable, fit_optical_table
from backend.thin_film import film_spectrum

__all__ = ["example", "analyse", "bundle"]
MAX_BYTES = 1 << 20
LIMITS = FitLimits()
K_FLOOR = 1e-4
SLOPE_LIMITS = {"n": 1e-5, "k": 1e-6, "R": 1e-5}


class _Series(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    revision: Literal["isophotonix-ellipsometry-v1"] = Field(alias="schema")
    name: str = Field(min_length=1, max_length=64)
    source: str = Field(min_length=1, max_length=900)
    temperature_c: list[float] = Field(min_length=3, max_length=25)
    wavelength_um: list[float] = Field(min_length=11, max_length=201)
    n: list[list[float]]
    k: list[list[float]]
    thickness_um: float = Field(gt=0, le=1000)
    incident_index: float = Field(ge=.001, le=20)
    substrate_index: float = Field(ge=.001, le=20)

    @model_validator(mode="after")
    def validate_rows(self):
        if not all(s.strip() and s.isprintable() for s in (self.name,self.source)):
            raise ValueError("Give a readable name and source.")
        if not len(self.n)==len(self.k)==len(self.temperature_c):
            raise ValueError("Supply one n and k row for every temperature.")
        if any(a>=b for a,b in zip(self.temperature_c,self.temperature_c[1:])):
            raise ValueError("Temperatures must increase strictly.")
        for i in range(len(self.n)):
            self.table(i)
        return self

    def table(self, i):
        return OpticalTable(name=self.name,source=self.source,temperature_K=self.temperature_c[i]+273.15,
                            wavelength_um=self.wavelength_um,n=self.n[i],k=self.k[i])


def _json(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,
                      separators=(",",":")).encode("utf-8")


def _fit(series, i):
    result = fit_optical_table(dict(table=series.table(i).model_dump(),max_poles=2,
                                    method="continuous-variable-projection",
                                    weighting="absolute-and-relative"))
    if result["relative_k_floor"]!=K_FLOOR or result["limits"]!=LIMITS.model_dump():
        raise ValueError("Fit limits differ from those used for temperature validation.")
    return result


def _material(s, fits, temp):
    """Combine endpoint susceptibilities. No oscillator identities need to match."""
    cold, hot = [entry["material"] for entry in fits]
    fraction = (temp-s.temperature_c[0])/(s.temperature_c[-1]-s.temperature_c[0])
    if not 0<=fraction<=1:
        raise ValueError("Choose a temperature inside the supplied range.")
    poles = [dict(p,delta_epsilon=p["delta_epsilon"]*weight)
             for end,weight in ((cold,1-fraction),(hot,fraction)) if weight
             for p in end["poles"]]
    parameters = dict(model="lorentz", valid_band_um=cold["valid_band_um"],
                      reference_wavelength_um=cold["reference_wavelength_um"],poles=poles,
                      epsilon_inf=(1-fraction)*cold["epsilon_inf"]+fraction*hot["epsilon_inf"])
    key = sha256(_json([parameters,temp,s.source])).hexdigest()[:20]
    notes = (f"Static prediction at {temp:.12g} °C by permittivity interpolation between "
             f"{s.temperature_c[0]:.12g} and {s.temperature_c[-1]:.12g} °C. "
             "Use the accompanying temperature report to inspect interpolation and secant errors. "
             "This material provides no heating law.")
    if s.temperature_c[0]<temp<s.temperature_c[-1] and (
            not 0<fraction<1 or any(p["delta_epsilon"]<1e-8 for p in poles)):
        # A nonzero term can be too small for the native oscillator schema.
        # Evaluate the exact blend on the measured grid without dropping poles.
        def epsilon(sample):
            return complex(sample["fit_n"],sample["fit_k"])**2
        values = [cmath.sqrt((1-fraction)*epsilon(a)+fraction*epsilon(b))
                  for a,b in zip(fits[0]["samples"],fits[1]["samples"],strict=True)]
        parameters = dict(model="tabulated-nk",wavelength_um=s.wavelength_um,
                          n=[z.real for z in values],k=[z.imag for z in values],
                          reference_wavelength_um=cold["reference_wavelength_um"])
    label = f"{s.name} at {temp:.12g} °C"
    return validate_material(dict(parameters,id="thermal-"+key,name=label if len(label)<=80 else s.name,
                                  source=s.source,notes=notes))


def _film(s, material, thickness=None):
    return dict(material=material,thickness_um=s.thickness_um if thickness is None else thickness,
                incident_index=s.incident_index,substrate_index=s.substrate_index,
                wavelengths_um=s.wavelength_um)


def _measured(s, i):
    m = dict(model="tabulated-nk",id="input",name=s.name,source=s.source,
             notes=f"Input at {s.temperature_c[i]} °C",reference_wavelength_um=s.wavelength_um[0],
             wavelength_um=s.wavelength_um,n=s.n[i],k=s.k[i])
    return film_spectrum(_film(s,m))["samples"]


def _error(n, k, trial_n, trial_k):
    dn,dk = abs(trial_n-n),abs(trial_k-k)
    relative = dk/k if k>K_FLOOR else None
    passed = (dn<=LIMITS.max_abs_n and dk<=LIMITS.max_abs_k and
              (relative is None or relative<=LIMITS.max_relative_k))
    return dn,dk,relative,passed


def _holdouts(s, predictions):
    records = []
    for i,temp in enumerate(s.temperature_c[1:-1],1):
        h = (temp-s.temperature_c[0])/(s.temperature_c[-1]-s.temperature_c[0])
        for j,w in enumerate(s.wavelength_um):
            n,k = s.n[i][j],s.k[i][j]
            a,b = predictions[i][j]["n"],predictions[i][j]["k"]
            dn,dk,relative,passed = _error(n,k,a,b)
            linear = [(1-h)*q[0][j]+h*q[-1][j] for q in (s.n,s.k)]
            records.append(dict(temperature_c=temp,wavelength_um=w,n=n,k=k,fit_n=a,fit_k=b,
                                abs_n=dn,abs_k=dk,relative_k=relative,passed=passed,
                                linear_n=linear[0],linear_k=linear[1],linear_pass=_error(n,k,*linear)[3]))
    return records


def _secants(s, measured, predictions):
    rows = []
    for i,(start,stop) in enumerate(zip(s.temperature_c,s.temperature_c[1:])):
        for j,w in enumerate(s.wavelength_um):
            for key,limit in SLOPE_LIMITS.items():
                a,b = [(sample[i+1][j][key]-sample[i][j][key])/(stop-start)
                       for sample in (measured,predictions)]
                if not math.isfinite(a) or not math.isfinite(b):
                    raise ValueError("Temperature spacing cannot resolve a finite secant.")
                error = abs(a-b)
                ratio = error/abs(a) if abs(a)>limit else None
                rows.append(dict(start_c=start,stop_c=stop,wavelength_um=w,quantity=key,
                                 table_per_k=a,fit_per_k=b,abs_error_per_k=error,relative_error=ratio,
                                 passed=error<=limit and (ratio is None or ratio<=.15)))
    return rows


def _tolerance(s,material,samples,radius,threshold):
    if radius==0:
        return []
    lo,hi = s.thickness_um-radius/1000,s.thickness_um+radius/1000
    rows = []
    for p in samples:
        w = p["wavelength_um"]
        check = minimum_transmission(w,p["n"],p["k"],s.incident_index,s.substrate_index,lo,hi)
        witness = dict(_film(s,material,check["witness_um"]),wavelengths_um=[w])
        T = film_spectrum(witness)["samples"][0]["T"]
        if abs(check["transmission"]-T)>1e-10:
            raise ArithmeticError("Thickness witness failed application replay.")
        verdict = "unchecked"
        if threshold is not None:
            verdict = ("pass" if check["lower"]>=threshold else
                       "fail" if check["upper"]<threshold else "unresolved")
        rows.append(dict(wavelength_um=w,nominal=p["T"],**check,status=verdict))
    return rows


def _vacuum_control(s, material):
    """A separate project for the existing free-standing Meep CPU film study."""
    from backend.causal_film import FilmStudy, example_film
    from backend.project import normalize_project
    cfg = example_film().model_dump()
    low,high = material["valid_band_um"]
    cfg.update(wavelength_min_um=low,wavelength_max_um=high,resolution=320,
               interface_sampling="tangential-cell-average")
    geometry = cfg["geometry"]
    geometry.update(name="Static film in vacuum",materials=[material])
    box = geometry["objects"][0]
    n = evaluate_material(material,material["reference_wavelength_um"])["n"]
    box.update(material_id=material["id"],refractive_index=n)
    box["size"]["z"] = s.thickness_um
    return normalize_project(FilmStudy.model_validate(cfg).model_dump()).model_dump()


def _number(v):
    if type(v) not in (int,float) or not math.isfinite(v):
        raise ValueError("Settings require finite numbers.")
    return float(v)


def analyse(study, *, temperature_c=None, thickness_tolerance_nm=0., minimum_power=None,
            vacuum_control=False):
    """Fit the coldest and hottest tables, then score all intermediate temperatures.

    The optional thickness interval varies geometry only. The transmission floor
    applies at each listed wavelength at the requested temperature. The vacuum
    control, if requested and eligible, is a separate editable CPU project.
    """
    s = _Series.model_validate(study)
    source = provenance(s.model_dump(by_alias=True))
    first,last = s.temperature_c[0],s.temperature_c[-1]
    temp = (first+last)/2 if temperature_c is None else _number(temperature_c)
    radius = _number(thickness_tolerance_nm)
    if not first<=temp<=last:
        raise ValueError("Temperature prediction requires interpolation within the data.")
    if radius<0 or radius/1000>min(s.thickness_um,1000-s.thickness_um):
        raise ValueError("Keep the entire thickness interval between 0 and 1000 µm.")
    if minimum_power is not None and (radius==0 or not 0<=_number(minimum_power)<=1):
        raise ValueError("The transmission floor requires a positive tolerance and a power fraction in [0,1].")
    if type(vacuum_control) is not bool:
        raise ValueError("Use a Boolean to request a vacuum control.")
    fits = [_fit(s,i) for i in (0,-1)]
    measured = [_measured(s,i) for i in range(len(s.temperature_c))]
    predictions = [film_spectrum(_film(s,_material(s,fits,t)))["samples"] for t in s.temperature_c]
    held = _holdouts(s,predictions)
    derivatives = _secants(s,measured,predictions)
    optical = all(v["qualified"] for v in fits) and all(v["passed"] for v in held)
    thermal = all(v["passed"] for v in derivatives)
    material = _material(s,fits,temp)
    material["notes"] += " Thermal secant checks "+("passed." if thermal else "failed.")
    config = _film(s,material)
    target = film_spectrum(config)["samples"]
    intervals = _tolerance(s,material,target,radius,minimum_power)
    withheld = material["model"]!="lorentz"
    reason = ("A blended pole is below the minimum export strength of 1e-8. "
              "The spectrum uses the full permittivity blend at the listed wavelengths. "
              "Material and project exports are withheld.")
    project,refusal = None,None
    if vacuum_control:
        if withheld:
            refusal = reason
        elif optical:
            try:
                project = _vacuum_control(s,material)
            except ValueError as exc:
                refusal = str(exc)
        else:
            refusal = "The optical checks failed."
    settings = dict(temperature_c=temp,thickness_tolerance_nm=radius,
                    minimum_power=minimum_power,vacuum_control=vacuum_control)
    return dict(schema="isophotonix-temperature-analysis-v1",settings=settings,source=source,
                limits=dict(**LIMITS.model_dump(),k_floor=K_FLOOR,per_k=dict(SLOPE_LIMITS)),
                optical_passed=optical,secants_passed=thermal,endpoint_fits=fits,
                holdouts=held,secants=derivatives,spectrum=target,thickness=intervals,
                planar_film=config if optical and not withheld else None,
                vacuum_project=project,vacuum_refusal=refusal,
                **({"material_refusal":reason} if withheld else {}))


def bundle(study, **settings):
    """Return a reproducible zip of inputs, checks, plots and eligible products."""
    from ._thermal_report import archive
    return archive(study,analyse(study,**settings))


def _unique(items):
    result = {}
    for key,value in items:
        if key in result:
            raise ValueError(f"Duplicate field {key!r}.")
        result[key] = value
    return result


def _input(path):
    if not path.is_file():
        raise ValueError("Supply a JSON file.")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES:
        raise ValueError("Limit the input to one MiB.")
    return json.loads(data.decode(),object_pairs_hook=_unique)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Test a passive film across temperatures and export an offline report.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--example",action="store_true",help="use the included Wang SOI ellipsometry")
    inputs.add_argument("--input",type=Path,help="input.json from a report, or your own common-grid tables")
    parser.add_argument("--temperature-c",type=float,help="static temperature in °C, default midpoint")
    parser.add_argument("--thickness-tolerance-nm",type=float,default=0.,
                        help="half width in nm of a symmetric thickness interval")
    parser.add_argument("--minimum-power",type=float,
                        help="transmission floor from 0 to 1 across that interval at sampled wavelengths")
    parser.add_argument("--vacuum-control",action="store_true",
                        help="also prepare an eligible vacuum-surrounded Meep CPU project, without running it")
    parser.add_argument("--output","-o",type=Path,required=True,help="new report ZIP")
    args = parser.parse_args(argv)
    if args.output.suffix.lower()!=".zip" or args.output.exists():
        parser.error("Choose a new .zip destination.")
    try:
        study = example() if args.example else _input(args.input)
        result = analyse(study,temperature_c=args.temperature_c,thickness_tolerance_nm=args.thickness_tolerance_nm,
                         minimum_power=args.minimum_power,vacuum_control=args.vacuum_control)
        from ._thermal_report import archive
        data = archive(study,result)
        with args.output.open("xb") as out:
            out.write(data)
    except (ValueError,ArithmeticError,OSError,TypeError,RecursionError,np.linalg.LinAlgError) as err:
        parser.error(str(err))
    print(f"Report written to {args.output}")
    print("Static optical checks", "passed" if result["optical_passed"] else "failed, material withheld")
    print("Thermal secants", "passed" if result["secants_passed"] else "failed")
    if result["thickness"] and args.minimum_power is not None:
        for status in ("pass","fail","unresolved"):
            print("Thickness",status,sum(r["status"]==status for r in result["thickness"]))
    if result["vacuum_project"] is not None:
        print("Vacuum control prepared for Meep CPU. Check convergence before using complex amplitudes.")
    if result["vacuum_refusal"]:
        print("No vacuum control.",result["vacuum_refusal"],file=sys.stderr)
        return 1
    if result.get("material_refusal"):
        print(result["material_refusal"],file=sys.stderr)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
