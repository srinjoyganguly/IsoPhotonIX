"""Network-free inspection and replay of a temperature study."""
import csv
from hashlib import sha256
from html import escape
import io
import json
from pathlib import Path
import platform
import zipfile

import numpy as np
import pydantic


_REPLAY = '''"""Run beside the extracted files, using the same IsoPhotonIX installation."""
from hashlib import sha256
import json
from pathlib import Path
from isophotonix.thermal_ellipsometry import analyse

root = Path(__file__).resolve().parent
manifest = json.loads((root/"manifest.json").read_bytes())
for name, digest in manifest["files"].items():
    if Path(name).name != name or sha256((root/name).read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected or changed file "+name)
expected = json.loads((root/"analysis.json").read_bytes())
study = json.loads((root/"input.json").read_bytes())
actual = analyse(study, **expected["settings"])
if json.loads(json.dumps(actual, allow_nan=False)) != expected:
    raise ArithmeticError("The replay differs. Check versions and numerical environment.")
print("Exact analysis replay. Optical checks", actual["optical_passed"],
      "Thermal checks", actual["secants_passed"])
'''


_STYLE = """
*{box-sizing:border-box}html{background:#f2f5f6;color:#122f3b;font:100%/1.5 system-ui,sans-serif}
body{max-width:1080px;margin:auto;padding:clamp(12px,4vw,42px);font-variant-numeric:tabular-nums}
header{border-top:5px solid #076459;padding:20px 0}h1,h2,h3,p,figure{margin:0}
h1{font-size:clamp(1.6rem,4vw,2.4rem);line-height:1.15;margin:.4em 0}
h2{font-size:1.22rem;margin-bottom:8px}h3{font-size:1rem}p+p{margin-top:10px}
.eyebrow{letter-spacing:.11em;text-transform:uppercase;font-size:.8rem;color:#126458;font-weight:700}
.panel,article{background:white;padding:clamp(14px,2.7vw,26px);border:1px solid #d0dfe3;border-radius:14px}
section{margin-bottom:18px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}
article{min-width:0;border-top:4px solid #147466}article.bad{border-top-color:#a15315}
.ok{color:#096053}.bad{color:#884006}strong,.ok,.bad{font-weight:660}
article p,li,.muted{color:#46606a;font-weight:400}
p,code,h1,footer{overflow-wrap:anywhere}summary{cursor:pointer;font-weight:650;padding:8px 0}
:focus-visible{outline:3px solid #236fb1;outline-offset:4px}
details{margin-top:8px}.scroll{overflow-x:auto;margin:14px 0}table{border-collapse:collapse;width:100%}
th,td{padding:9px 12px;border-bottom:1px solid #d5e3e4;white-space:nowrap;text-align:right}
th{font-size:.84rem;background:#edf4f4}th:first-child,td:first-child{text-align:left}
.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:16px 0}
.legend label{display:flex;align-items:center;gap:5px;cursor:pointer;font-weight:650}
input{margin:0;accent-color:currentColor;cursor:pointer;width:1.1em;height:1.1em}
.t{color:#07695b}.r{color:#295baa}.a{color:#a54513}.low{color:#7746a2}.floor{color:#5a5360}
.plot{position:relative;height:clamp(190px,30vw,290px);margin:24px 1.7em 48px 2.6em;border-left:1px solid #aec3cb}
.plot svg{display:block;width:100%;height:100%;overflow:visible}
.plot span{position:absolute;font-size:.8rem;color:#395665;white-space:nowrap}
.y{right:calc(100% + .6em);transform:translateY(-50%)}.x{top:calc(100% + .45em);transform:translateX(-50%)}
figure:has(#t:not(:checked)) .plot .t,figure:has(#r:not(:checked)) .plot .r,
figure:has(#a:not(:checked)) .plot .a,figure:has(#low:not(:checked)) .plot .low{display:none}
figcaption{font-size:.93rem;color:#425b65}footer{font-size:.86rem}
@media(max-width:650px){.pair{grid-template-columns:1fr}.plot .minor{display:none}.legend{font-size:.9rem}}
@media(max-width:580px){
table,tbody,tr,td{display:block}thead{position:absolute;clip-path:inset(100%);width:1px;height:1px;overflow:hidden}
tr{padding:9px 0;border-bottom:1px solid #b7cdd6}
td,td:first-child{padding:2px 8px;text-align:right;white-space:normal;overflow-wrap:anywhere;border:0}
td:first-child{background:#edf4f4;font-weight:650}
td::before{content:attr(data-label);float:left;color:#395665;font-size:.9rem}
td::after{content:"";display:block;clear:both}}
@media print{html{background:white}.panel,article{break-inside:avoid}input{visibility:hidden}}
"""


def _table(headers, rows, title):
    labels = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    def cells(row):
        return "".join(f'<td data-label="{escape(k)}">{escape(str(v))}</td>'
                       for k,v in zip(headers,row,strict=True))
    body = "".join("<tr>"+cells(row)+"</tr>" for row in rows)
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{title}">'
            f'<table><thead><tr>{labels}</tr></thead><tbody>{body}</tbody></table></div>')


def _chart(d):
    samples = d["spectrum"]
    wave = [v["wavelength_um"]*1000 for v in samples]
    left,right = wave[0],wave[-1]
    traces = [(c.lower(),name,[v[c] for v in samples])
              for c,name in zip("TRA",["Transmission","Reflection","Absorption"])]
    if d["thickness"]:
        traces.append(("low","Minimum transmission",[v["lower"] for v in d["thickness"]]))
    labels,keys,lines = [],[],[]
    for j in range(5):
        y = j*25
        minor = "minor" if j%2 else ""
        labels.extend([f'<span class="y" style="top:{y}%">{1-j/4:g}</span>',
                       f'<span class="x {minor}" style="left:{y}%">{left+(right-left)*j/4:.6g}</span>'])
        lines.append(f'<path d="M0 {3*y}h1000" stroke="#d5e3e4" vector-effect="non-scaling-stroke"/>')
    for key,label,values in traces:
        keys.append(f'<label class="{key}"><input type="checkbox" id="{key}" checked>{label}</label>')
        points = " ".join(f"{1000*(x-left)/(right-left):.4f},{300*(1-y):.4f}"
                          for x,y in zip(wave,values,strict=True))
        dash = 'stroke-dasharray="7 5"' if key=="low" else ""
        lines.append(f'<polyline class="{key}" points="{points}" stroke="currentColor" {dash} '
                     'fill="none" stroke-width="2.5" vector-effect="non-scaling-stroke"/>')
    threshold = d["settings"]["minimum_power"]
    if threshold is not None:
        keys.append(f'<span class="floor">Dotted floor {threshold:g}</span>')
        lines.append(f'<path d="M0 {300*(1-threshold)}h1000" stroke="#5a5360" stroke-width="2" '
                     'vector-effect="non-scaling-stroke" stroke-dasharray="2 4"/>')
    return (f'<figure><div class="legend">{"".join(keys)}</div><div class="plot">{"".join(labels)}'
            '<svg viewBox="0 0 1000 300" preserveAspectRatio="none" role="img" '
            f'aria-label="Power fractions against vacuum wavelength">{"".join(lines)}</svg></div>'
            '<figcaption>Vacuum wavelength in nm. Power fractions use unit incident power. '
            'Lines connect samples. Exact values are in spectrum.csv.</figcaption></figure>')


def _status(value):
    return '<span class="ok">Passed</span>' if value else '<span class="bad">Failed</span>'


def _report(study, d):
    settings = d["settings"]
    c = settings["temperature_c"]
    label = f"{c:g}" if float(f"{c:g}")==c else str(c)
    h = study["thickness_um"]*1000
    held,slopes = d["holdouts"],d["secants"]
    temperatures = study["temperature_c"]
    endpoints = sum(v["held_out"] for q in d["endpoint_fits"] for v in q["samples"])
    held_count = sum(v["passed"] for v in held)
    slope_count = sum(v["passed"] for v in slopes)
    linear = sum(v["linear_pass"] for v in held)
    passes = d["optical_passed"]
    available = ("The archive includes material.json and planar-film.json." if passes else
                 "The spectrum is exploratory. Reusable material and project files are withheld.")
    if d.get("material_refusal"):
        available = escape(d["material_refusal"])
    warning = ("The secants satisfy the requested limits here." if d["secants_passed"] else
               "The model misses one or more thermal changes. Use the interval tests before inferring a response to heating.")
    parts = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>IsoPhotonIX · {escape(study['name'])}</title><style>{_STYLE}</style>
<header><div class="eyebrow">IsoPhotonIX · Temperature study</div>
<h1>{escape(study['name'])} at {label} °C</h1>
<p>{h:g} nm film · Normal incidence · Incident index {study['incident_index']:g} ·
Substrate index {study['substrate_index']:g}</p></header><main>
<section class="pair">
<article class="{'' if passes else 'bad'}"><h2>Optical constants · {_status(passes)}</h2>
<p><strong>{held_count}/{len(held)}</strong> intermediate n and k pairs passed.
Endpoint fits reserved {endpoints} wavelength samples.</p></article>
<article class="{'' if d['secants_passed'] else 'bad'}"><h2>Thermal changes · {_status(d['secants_passed'])}</h2>
<p><strong>{slope_count}/{len(slopes)}</strong> changes passed across n, k and modelled reflectance.</p></article>
</section><section class="panel"><h2>Predicted spectrum</h2>{_chart(d)}</section>"""]
    if d["thickness"]:
        rows = d["thickness"]
        worst = min(rows,key=lambda v:v["upper"])
        count = {k:sum(v["status"]==k for v in rows) for k in ("pass","fail","unresolved")}
        floor = settings["minimum_power"]
        parts.append(f"""<section class="panel"><h2>Thickness tolerance ±{settings['thickness_tolerance_nm']:g} nm</h2>
<p>The lowest transmission found is {worst['transmission']:.6f} at {worst['wavelength_um']*1000:.6g} nm
and thickness {worst['witness_um']*1000:.6g} nm. The dashed line gives the numerical lower bound.</p>""")
        if floor is not None:
            parts.append(f'<p>At a {floor:.6g} power floor, {count["pass"]} wavelengths pass, '
                         f'{count["fail"]} fail and {count["unresolved"]} are unresolved.</p>')
        parts.append("<p>Optical constants stay fixed across this continuous thickness interval. "
                     "The test covers sampled wavelengths only. Manufacturing yield remains unknown.</p>")
        tests = [[f'{row["wavelength_um"]*1000:.7g}',f'{row["nominal"]:.6f}',
                  f'{row["lower"]:.8f}',f'{row["upper"]:.8f}',f'{row["witness_um"]*1000:.7g}',
                  row["status"]] for row in rows]
        parts.append('<details><summary>Inspect wavelength decisions</summary>'+
                     _table(["λ (nm)","Nominal T","Lower","Upper","Location (nm)","Floor"],tests,
                            "Transmission by wavelength")+
                     "<p>Lower and upper bound the minimum transmission. Location is the tested thickness "
                     "giving the lowest observed model value. See thickness.csv for full precision.</p>"
                     "</details></section>")
    rows = []
    for start,stop in zip(temperatures,temperatures[1:]):
        values = [v for v in slopes if v["start_c"]==start]
        row = [f"{start:g} → {stop:g}"]
        for key in ("n","k","R"):
            flags = [v["passed"] for v in values if v["quantity"]==key]
            row.append(f"{sum(flags)}/{len(flags)}")
        rows.append(row)
    parts.append(f"""<section class="panel"><h2>Changes per kelvin</h2><p>{warning}</p>
<p>Each count compares adjacent temperatures over their actual separation.
R is calculated for this film from the supplied optical constants.</p>
{_table(["Interval (°C)","n","k","R"],rows,"Thermal changes")}
<p>Absolute tolerances per kelvin are 10⁻⁵ for n and R and 10⁻⁶ for k.
Above each tolerance in magnitude, relative error must also stay within 15%.</p></section>""")
    summary = []
    for i,temp in enumerate(temperatures):
        if i in (0,len(temperatures)-1):
            fit = d["endpoint_fits"][0 if i==0 else 1]
            err = fit["held_out_errors"]
            phase = "Endpoint fit"
            passed = "Passed" if fit["qualified"] else "Failed"
            dn,dk = err["max_abs_n"],err["max_abs_k"]
        else:
            tests = [v for v in held if v["temperature_c"]==temp]
            phase = "Held out"
            passed = f'{sum(v["passed"] for v in tests)}/{len(tests)}'
            dn,dk = [max(v[k] for v in tests) for k in ("abs_n","abs_k")]
        summary.append([f"{temp:g}",phase,passed,f"{dn:.4g}",f"{dk:.4g}"])
    parts.append(f"""<section class="panel"><h2>Interpolation checks</h2>
<p>Two passive fits at {temperatures[0]:g} and {temperatures[-1]:g} °C determine the intermediate permittivity.
Linear interpolation of the full n and k tables passed {linear}/{len(held)} intermediate pairs.</p>
{_table(["°C","Use","Result","Max |Δn|","Max |Δk|"],summary,"Optical constants")}
<p>The limits are 0.01 in n and 0.0005 in k. Above k = 0.0001, the relative k limit is 15%.</p></section>
<section class="panel"><h2>Using these results</h2><p>{available}</p>""")
    if d["vacuum_project"] is not None:
        parts.append("<p>Open vacuum-control.project.json in Studio for a separate CPU Meep simulation. "
                     "This control places vacuum on both sides of the film. "
                     "<strong>Verify convergence before using its complex amplitudes.</strong></p>")
    if d["vacuum_refusal"] and d["vacuum_refusal"]!=d.get("material_refusal"):
        parts.append(f'<p>Vacuum control unavailable. {escape(d["vacuum_refusal"])}</p>')
    parts.append(f"""<details><summary>Data and limitations</summary>
<p>{escape(study["source"])}</p>
<p>These checks describe interpolation within one series. The model assumes fixed thickness,
lossless surroundings and a uniform temperature. Thermal expansion, heating, measurement uncertainty
and transfer to another specimen require separate tests.</p></details></section>
</main><footer>IsoPhotonIX · See analysis.json for the full numerical record.</footer></html>""")
    return "".join(parts)


def _csv(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def archive(study, report):
    def encode(value):
        return json.dumps(value,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=2).encode()

    files = {"input.json":encode(study),"analysis.json":encode(report),
             "README.txt":b"""Extract the archive and open report.html locally.
Use python replay.py with the original IsoPhotonIX installation for an exact comparison.
Edit input.json in a separate copy to explore another case with
python -m isophotonix.thermal_ellipsometry --input input.json -o trial.zip
Transfer any optional settings from analysis.json explicitly.

Optical tables use micrometres, dimensionless n and k and temperatures in Celsius.
In spectrum.csv r and t are electric-field amplitudes at the entrance and exit.
R, T and A are incident-power fractions. Forward propagation uses exp(+i kz)
and time dependence exp(-i omega t). Thermal changes per kelvin use adjacent
temperatures. Empty relative errors mark tests below the applicable magnitude floor.

An eligible planar-film.json may be posted to the local /api/materials/film endpoint.
Any vacuum control project has separate surroundings. No native solver ran during
this analysis. Keep the original provenance and the numerical limitations together.
""",
             "report.html":_report(study,report).encode(),"replay.py":_REPLAY.encode()}
    for key in ("holdouts","secants","thickness"):
        if report[key]:
            files[key+".csv"] = _csv(report[key])
    fields = []
    for row in report["spectrum"]:
        values = {k:v for k,v in row.items() if k not in ("r","t")}
        for key in ("r","t"):
            values[key+"_real"],values[key+"_imag"] = row[key]
        fields.append(values)
    files["spectrum.csv"] = _csv(fields)
    if report["planar_film"]:
        files["planar-film.json"] = encode(report["planar_film"])
        files["material.json"] = encode(report["planar_film"]["material"])
    if report["vacuum_project"]:
        files["vacuum-control.project.json"] = encode(report["vacuum_project"])
    modules = ("thermal_ellipsometry","_thermal_example","_thermal_report","_thermal_tolerance")
    versions = {m:sha256(Path(__file__).with_name(m+".py").read_bytes()).hexdigest() for m in modules}
    files["manifest.json"] = encode(dict(python=platform.python_version(),numpy=np.__version__,
        pydantic=pydantic.__version__,code=versions,files={k:sha256(v).hexdigest() for k,v in files.items()}))
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,"w") as out:
        for name,data in files.items():
            out.writestr(zipfile.ZipInfo(name),data,compress_type=zipfile.ZIP_DEFLATED)
    return stream.getvalue()
