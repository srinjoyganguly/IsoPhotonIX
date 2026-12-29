"""Bundle the optical validation studies for offline Python and Jupyter inspection."""
import argparse
import csv
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
import zipfile


STUDIES = {
    "finite-fiber-transverse":"4be8624a3537d0d218421ced2f1df3f49e4d652a65bb3d53829ce390d562e63a",
    "ring-subspace":"f9ae2e42b55b801a6ac814adf5d81120c096c39dd64af7b18a41dc1ad484d927",
    "circuit-rail-transfer":"c3a0fd73ef037e2e6434f365f157730e0b80117ce9fb3a221e3e2b72844d439d",
    "circuit-rail-refinement":"8c2ba03ea45c83f0c672fe7b5dfb919296c3e4c574ef256843221f93c219c502",
    "vector-lossy-padding":"02c0ea7ebfd49f01b5583ab6b3f91fabe192c6286e4e1d52bbfb5cce7597ccf9",
    "ring-direction-check":"017bdd7ca4fb960d5bbfbbafb4c20891715290893e2327201bd4c4789b94316f",
    "ring-arm-balance":"9ca72d38e5d810acaa0b119f712ea4c008293e623279d802e0e741abcb7ed813",
    "ring-arm":"c0af31c82d6c2fe1a1f486df987f3d855641ee7d3165e893917e89980d19f9f7",
    "ring-junction":"b8c762c71c7e438b596916b39cbac2d42be12a3b7dd9ea076b6e8d0c1055e6c9",
    "finite-fiber-collection":"63fe884976f302d4b5807ba94a69dbc598af79c4e7e085038956b42cdaff809b",
    "strip-sampling-window":"5d1bf404ac92ee8b3ecbd63b764c571ca89cc703450f03b806f35af88c9c6f83",
    "silicon-reserved":"7a7ff5f71242710bdb4f1b32346ff2ca73c5ae2a1ef0d76330d3401d37b7b879",
    "vector-lossy-target":"6d05e04ec3de8d3be42c01a3bd349016750b9e9575123d5e10115fd8920ae2a5",
    "vector-lossy-interface":"0bb85d4ce750201ea13ac4f70122bfc3c5e6519976a16c1f5970f8c0f4d2dc2b",
    "circuit-rail-offset":"0efc9ffb5ceeffaac8e32542539abd73e8c2d91b06651f7029cfa14397f58b60",
    "strip-yee-readout":"791745960327dc3da0225773e3f010c534ee73a74106dd366ec8d3841e72bcdf",
    "strip-yee-boundary":"7201c8005a8d23d3f7e5072e393a49b8a97bdb4541ecb0e2331be99b39228b22",
    "silicon-transfer-295":"572d8868e1a4d03616b41d73e75b71d77c775fd3a537cd4b90663386900a7b1c",
    "tir-rotation":"8657fa4dd3de2a6172225219e9db2a18e24c51d9f61009295edbca78b90c14b7",
    "vector-lossy-origin":"88ec6e40a746d008b23c5b83d2d85fa0c8841d519861d527598fcec2ad9587ed",
    "vector-lossy-vertical":"4b88e897e9c7f36e0c3821668b807cb9ee0ab268cee9961346e205a5adccbe6e",
    "vector-lossy-balance":"bab7b38b0f14820ab94c786448c6f1b02fbdaa4e23d5aaffa8d411282049a07c",
    "circuit-rail-tensor":"8c41d5413dea307e9f226b19338be00d9eb25099c1fa58c70c61d8d015ee2cb5",
}


def verdict(passed, allowed):
    if not allowed:
        if passed:
            raise ValueError("An unavailable result cannot pass")
        return "ineligible"
    if type(passed) is not bool:
        raise ValueError("Missing decision")
    return "pass" if passed else "fail"


def ring_rows(study):
    supports = study["original_then_short_halfwidth_offset_um_c"]
    for mesh in study["records"]:
        for cut in mesh["passages"]:
            for band in cut["bands"]:
                rows = zip(supports, cut["packets"], band["windows"], strict=True)
                for index, ((width, offset), t, w) in enumerate(rows):
                    held = w.get("loaded", {})
                    yield dict(mesh=mesh["mesh"], launch=cut["launch"], angle_deg=cut["angle_deg"],
                               wave_nm=band["wave_um"]*1000, group="original" if index<9 else "short",
                               halfwidth_um_c=width, offset_um_c=offset, net=w["net"], modal_net=w["modal_net"],
                               loaded=held.get("net"), flux_error=held.get("flux_error"),
                               field_error=held.get("field_error"), trace_error=t.get("trace_error"),
                               edge_ratio=t["edge_ratio"], peak_offset_um_c=t["peak_offset_um_c"],
                               isolated=t["isolated"], loaded_isolated=t.get("loaded",{}).get("isolated"),
                               centre_clear=t["centre_clear"], flanks_clear=t["flanks_clear"],
                               joint=verdict(w["joint_pass"],w["joint_eligible"]))


def decision(code):
    return {"P":"pass","F":"fail","-":"ineligible"}[code]


def arm_rows(study):
    for mesh in study["records"]:
        for cut in mesh["passages"]:
            for wave,band in zip(study["wave_um"],cut["bands"],strict=True):
                for (h,d),packet,w in zip(study["windows"],cut["packets"],band,strict=True):
                    for i,(name,case) in enumerate(zip(study["comparisons"],w["comparisons"],strict=True)):
                        ok = case["joint_pass"]
                        predict = w["controls"][int(i>0)]
                        yield dict(mesh=mesh["mesh"],angle_deg=cut["angle"],wave_nm=wave*1000,
                                   halfwidth_um_c=h,offset_um_c=d,comparison=name,
                                   predicted_net=predict["net"],measured_net=case["net"],
                                   field_error=case["field_error"],flux_error=case["flux_error"],
                                   phase_error_rad=case["phase_error_rad"],trace_error=packet["trace"][i],
                                   numerical=verdict(case["numerical_pass"],True),
                                   joint=verdict(ok,ok is not None))


def subspace_rows(study):
    for row in study["summary"]:
        v = row["example"]
        a,b = (study["roles"][i] for i in v["pair"])
        status = row["status"]
        if (len(status)!=36 or sum(decision(k)!="ineligible" for k in status)!=row["eligible"]
                or not 0<=row["larger"]<=row["eligible"]):
            raise ValueError("Changed arm comparison masks")
        yield dict(mesh=v["mesh"],angle_deg=v["angle"],comparison=a+" vs "+b,
                   eligible=row["eligible"],complement_larger=row["larger"],
                   example_wave_nm=v["wave"]*1000,halfwidth_um_c=v["window"][0],offset_um_c=v["window"][1],
                   example_joint=decision(status[22]),example_total=v["relative"][0],
                   example_projected=v["relative"][1],example_complement=v["relative"][2],
                   **{name+"_"+side:value for name,pair in zip(study["columns"],row["bounds"],strict=True)
                      for side,value in zip(("min","max"),pair,strict=True)})


def direction_rows(study):
    for mesh in study["records"]:
        for cut in mesh["cuts"]:
            for i,(a,b) in enumerate(zip(cut["scalar"],cut["transport"],strict=True)):
                yield dict(mesh=mesh["mesh"],angle_deg=cut["angle"],role=cut["role"],
                           wave_index=i//18,window_index=i%18,scalar=decision(a),transport=decision(b))


def residual_rows(study):
    for row in study["summary"]:
        v = row["example"]
        for i,(name,ranges) in enumerate(zip(study["comparisons"],row["eligible_ranges"],strict=True)):
            mask = row["status"][i::3]
            valid = mask.count("P")+mask.count("F")
            e,h,error = ranges if valid else [(None,None)]*3
            yield dict(mesh=v["mesh"],angle_deg=v["angle"],comparison=name,eligible=valid,
                       passed=mask.count("P"),failed=mask.count("F"),ineligible=mask.count("-"),
                       min_outside_E2=e[0],max_outside_E2=e[1],min_outside_H2=h[0],max_outside_H2=h[1],
                       min_field_error=error[0],max_field_error=error[1])


def padding_rows(study):
    for row in study["cases"]:
        span,thickness=study["arms_um"][row["i"]]
        low,high=row["stages"]
        yield dict(mesh=row["r"],span_um=span,thickness_um=thickness,
                   onset_um=span/2-thickness if thickness else None,
                   full_domain=row["i"]==5,background_per_um=low["rate"],total_per_um=high["rate"],
                   increment_per_um=row["increment"],identity=verdict(row["identity"],True),
                   power_balance=verdict(low["passed"] and high["passed"],True))


def fine_rail_rows(study):
    if "bands" in study:
        bands = study["bands"]
    else:
        raw = dict(study["comparisons"])
        raw.update({"paired/"+k:v for k,v in study["cancellation_diagnostic"]["comparisons"].items()})
        bands = [dict(wavelength_um=1.55,comparisons=raw)]
    for band in bands:
        for name,row in band["comparisons"].items():
            group = ("raw" if not name.startswith("paired/") else
                     "mismatched" if "40-44" in name else "matched")
            yield dict(wave_nm=1000*band["wavelength_um"],group=group,case=name,
                       delta_rad=row["delta_rad"],limit_rad=study.get("limit_rad",.12),
                       status=verdict(row["passed"],row["delta_rad"] is not None))


def grating_rows(study):
    contrasts = ((("domain","common"),("aperture","wide")) if "wide" in study
                 else (("aperture","at_1920"),("duration","at_2520")))
    for test,key in contrasts:
        end = study[key]
        comparison = study[test]
        a,b = comparison["direct"],comparison["common_20nm"]
        w = a["weak_return"]
        for i,wave in enumerate(study["wavelength_um"]):
            power = a["power_available"][i] and b["power_available"][i]
            phase = a["phase_available"][i] and b["phase_available"][i]
            ok = end["temporal_aperture_power_qualified"][i]
            budget = power_budget(comparison,i) if "wide" in study else {}
            yield dict(test=test,wave_nm=wave*1000,guide_power=end["power"][i],**budget,
                       direct_delta_pp=a["power_delta_pp"][i],common_delta_pp=b["power_delta_pp"][i],
                       power=verdict(comparison["joint"]["power_pass"][i],power),
                       guide_phase_rad=a["guide_phase_delta_rad"][i],common_phase_rad=b["phase_delta_rad"][i],
                       phase=verdict(comparison["joint"]["phase_pass"][i],phase),
                       return_change=a["complex_return_delta_magnitude"][i],
                       amplitude=verdict(w["amplitude_pass"][i],w["amplitude_available"][i]),
                       return_phase_rad=w["phase_delta_rad"][i],
                       return_phase=verdict(w["phase_pass"][i],w["phase_available"][i]),
                       vendor_error_pp=end["vendor"]["error_pp"][i],
                       nominal=verdict(end["vendor"]["nominal"][i],ok),
                       throughout=verdict(end["vendor"]["throughout"][i],ok))


def power_budget(comparison,index):
    """Split the ratio change between incident normalisation and output power."""
    import math
    record = comparison["budget"]
    incident = record["incident_contribution_pp"][index]
    guide = record["guided_contribution_pp"][index]
    if not math.isclose(incident+guide,comparison["direct"]["power_delta_pp"][index],
                        rel_tol=0.,abs_tol=1e-11):
        raise ValueError("Grating power contributions do not sum to the signed change")
    return dict(incident_delta_pp=incident,guided_delta_pp=guide,
                incident_change=record["incident_relative_change"][index],
                guided_change=record["guided_relative_change"][index])


def rail_rows(study):
    for case,row in study["comparisons"].items():
        yield dict(case=case,delta_rad=row["delta_rad"],limit_rad=study["limit_rad"],
                   stability=verdict(row["passed"],row["delta_rad"] is not None))


def areas(study):
    for i,row in enumerate(study["rows"]):
        for j,mode in enumerate(study["polarization"]):
            ref = study["printed_area_um2"][j]
            for k,rule in enumerate(study["rule"]):
                area = row["area_um2"][0][0][j][k]
                allowed = i%2==1
                passed = study["gates"]["full_printed_pass"][i//2][0][j][k] if allowed else None
                yield dict(stage=row["stage"],mode=mode,rule=rule,printed_um2=ref,
                           integrated_um2=row["volume"][j]["area_um2"],sampled_um2=area,
                           sample_error_pct=100*(area/ref-1),printed_test=verdict(passed,allowed))


def extinction(study):
    r = study["reserved"]
    for i,wave in enumerate(r["nm"]):
        k = r["observed_nk"][i][1]
        for method in ("refined","linear"):
            pred = r[method]["predicted_nk"][i][1]
            result = dict(wave_nm=wave,method=method,observed_k=k,predicted_k=pred,
                          relative_error_pct=100*abs(k-pred)/max(k,study["relative_floor"]))
            for name,passed in zip(study["criteria"],r[method]["passes"][i],strict=True):
                result[name] = verdict(passed,True)
            yield result


def targets(study):
    for r in study["responses"]:
        yield dict(resolution=r["res"],span_um=r["span_um"],target=r["target"],
                   min_overlap=r["overlap_min"],pair_overlap=r["pair_overlap"],
                   identity=verdict(r["identity"],True),signed_leakage_per_um=r["signed_leakage_per_um"],
                   incremental_loss_per_um=r["increment_per_um"] if r["identity"] else None)


def interfaces(study):
    for name,r in study["mesh"].items():
        yield dict(material=name,identity=verdict(r["identity"],True),
                   index_change_pct=100*max(v["relative"] for v in r["index"]),
                   index_limit=verdict(all(v["passed"] for v in r["index"]),r["identity"]),
                   loss_change_pct=100*r["loss"]["relative"] if r["identity"] else None,
                   loss_limit=verdict(r["loss"]["passed"],r["identity"]))


def yee_rows(study):
    for stage in study.get("local",study.get("stages")):
        for method in ("scores","original","corrected"):
            for mode,row in stage.get(method,{}).items():
                yield dict(grid=stage["meta"]["grid"],mode=mode,method=method,
                           field_error=row["residual"]["full"]["E"],area_um2=row["areas_um2"][0],
                           reconstruction=verdict(row["passes"],True),
                           printed=verdict(row["within_printed"][0],True))


def transfer_rows(study):
    for name,row in study["transfer"].items():
        scores=row["scores"]
        for i,w in enumerate(row["nm"]):
            yield dict(fit=name,wavelength_nm=w,relative_error=scores["relative_error"][i],
                       central=verdict(all(scores["central_absolute_relative"][i]),True),
                       throughout=verdict(all(scores["both_endpoints"][i]),True))


def rotations(study):
    for v in study["comparisons"]:
        yield dict(pose=v["pose"],mesh=v["mesh"],case=v["case"],amplitude_delta=v["amplitude_delta"],
                   power_delta=v["power_delta"],optics=verdict(v["optics"],True),
                   bulk=verdict(v["gates"]["bulk_including_outer_edges"],True),
                   qualified=verdict(v["qualified"],True))


def origin_rows(study):
    for name in ("origins","mesh","truncation"):
        for c in study[name]:
            valid=c["identity"]
            yield dict(test=name,material=c.get("arm","fractional"),mesh=c.get("res","40 to 80"),
                       first=c.get("first",c.get("origin")),second=c.get("second",c.get("origin")),
                       overlap=min(c["overlaps"]),index_error=max(v["relative"] for v in c["index"]),
                       index=verdict(all(v["passed"] for v in c["index"]),valid),
                       loss_error=c["loss"]["relative"] if valid else None,
                       loss=verdict(c["loss"]["passed"],valid))


def balance_rows(study):
    for c in study["cases"]:
        for r in c["stages"]:
            yield dict(mesh=c["res"],k=r["k"],material=r["material"],stretch_y=r["stretch_yz"][0],
                       stretch_z=r["stretch_yz"][1],rate_per_um=r["index_rate"],
                       residual=r["residual"],balance=verdict(r["balance_pass"],True))


def tensor_rows(study):
    for key,v in study["cuts"].items():
        mesh,q,component,axis=key.split("/")
        yield dict(mesh=mesh,offset=q,component=component,axis=axis,sites=v["rows"],
                   max_error=v["max_error"],extent_error_um=v["extent_error_um"],check=verdict(v["passed"],True))


READERS = {
    "circuit-rail-transfer":(fine_rail_rows,110),
    "circuit-rail-refinement":(fine_rail_rows,39),
    "vector-lossy-padding":(padding_rows,15),
    "ring-direction-check":(direction_rows,648),
    "ring-subspace":(subspace_rows,18),
    "ring-arm-balance":(residual_rows,18),
    "ring-arm":(arm_rows,648),
    "strip-yee-readout":(yee_rows,6), "strip-yee-boundary":(yee_rows,10),
    "silicon-transfer-295":(transfer_rows,16), "tir-rotation":(rotations,24),
    "vector-lossy-origin":(origin_rows,166), "vector-lossy-vertical":(origin_rows,121),
    "vector-lossy-balance":(balance_rows,6), "circuit-rail-tensor":(tensor_rows,120),
    "ring-junction":(ring_rows,576), "finite-fiber-collection":(grating_rows,10),
    "finite-fiber-transverse":(grating_rows,10),
    "strip-sampling-window":(areas,40), "silicon-reserved":(extinction,14),
    "vector-lossy-target":(targets,7), "vector-lossy-interface":(interfaces,2),
    "circuit-rail-offset":(rail_rows,40),
}


def inputs(root):
    names = [key+ext for key in STUDIES for ext in (".json.gz","-protocol.json")]
    names.extend(("vector-lossy-thickness-protocol.json","silicon-reserved-input-amendment.json","circuit-rail-parity-protocol.json",
                  "circuit-rail-offset-resources.json"))
    return {name:(root/name).read_bytes() for name in names}


def tables(root):
    return decode(inputs(root))


def decode(files):
    result = {}
    for name,(generate,count) in READERS.items():
        raw = files[name+".json.gz"]
        if sha256(raw).hexdigest()!=STUDIES[name]:
            raise ValueError("Changed evidence for "+name)
        report = json.loads(gzip.decompress(raw))
        expected = ("21b5ec10a5aba020b4cfbfe963ec57a8ae9e57b06d86bf7cc75bbe3e61aa9399"
                    if name=="vector-lossy-interface" else report.get("protocol_sha256",report.get("protocol")))
        checks = {name+"-protocol.json":expected}
        if name=="vector-lossy-padding":
            checks[name+"-protocol.json"]=report["jobs"][0]["protocol"]
            checks["vector-lossy-thickness-protocol.json"]=report["extended"][0]
        if name=="silicon-reserved":
            checks["silicon-reserved-input-amendment.json"]=report["amendment_sha256"]
        if name=="circuit-rail-offset":
            checks["circuit-rail-parity-protocol.json"]=report["secondary_parity"]["protocol_sha256"]
            checks["circuit-rail-offset-resources.json"]=report["resources_sha256"]
        for filename,pin in checks.items():
            if sha256(files[filename]).hexdigest()!=pin:
                raise ValueError("Protocol mismatch for "+filename)
        rows = list(generate(report))
        if len(rows)!=count:
            raise ValueError("Incomplete measurement table")
        result[name] = rows
    return result


def render(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def notebook():
    cells = []
    def cell(kind,source):
        entry = dict(cell_type=kind,metadata={},source=source.splitlines(True))
        if kind=="code":
            entry.update(execution_count=None,outputs=[])
        cells.append(entry)
    cell("markdown", """# IsoPhotonIX · Five optical checks
Run from the extracted folder. This replays decisions from simulations and tabulated optical data.
The raw E/H archives are separate. Run `python optical_checks.py tables` to write the CSV tables to a fresh directory.
Display values are rounded after decisions. All CSVs retain the precision of the published receipts.""")
    cell("code", """from pathlib import Path
from collections import Counter
from html import escape
from IPython.display import HTML, display
from optical_checks import tables, render
def show(rows, *keys):
    keys = keys or list(rows[0])
    def fmt(x):
        if x is None:
            return '—'
        return format(x,'.7g') if isinstance(x,float) else escape(str(x))
    head = ''.join('<th>'+escape(k.replace('_',' '))+'</th>' for k in keys)
    body = ''.join('<tr>'+''.join('<td>'+fmt(row[k])+'</td>' for k in keys)+'</tr>' for row in rows)
    display(HTML('<table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table>'))
data = tables(Path.cwd())
ring = data['ring-junction']
print(Counter(r['joint'] for r in ring))""")
    cell("markdown", """## West return at the published wavelength
The central original gate has a 17 µm/c half-width. Net flux is positive counterclockwise.
Field and flux errors are fractions. A gate can be ineligible even when its sign agrees.""")
    cell("code", """west = [r for r in ring if r['launch']=='+x' and r['angle_deg']==180
        and r['wave_nm']>1550 and r['halfwidth_um_c']==17 and r['offset_um_c']==0]
show(west,'mesh','net','loaded','flux_error','field_error','trace_error','isolated','joint')""")
    cell("markdown", """## Separate collection support from duration
The first five rows widen the upper plane at 1920 fs. The next five extend it to 2520 fs.
Power differences are percentage points. Internal phase is in radians. Blank phase means unavailable.
The final columns compare only guide power against the digitized Tidy3D figure, nominally and throughout ±0.08 dB.""")
    cell("code", """bins = data['finite-fiber-collection']
show(bins,'test','wave_nm','guide_power','direct_delta_pp','common_delta_pp','power',
     'vendor_error_pp','nominal','throughout')
show(bins,'test','wave_nm','guide_phase_rad','common_phase_rad','phase','return_change',
     'amplitude','return_phase_rad','return_phase')""")
    cell("markdown", """## Does the transverse collection width explain the discrepancy?
At 2520 fs, first move the transverse absorbers with the same ±6.33 µm detector.
Then integrate out to ±7.37814 µm using those same fields. In each step change the incident power
denominator first and the guided output second. Their signed contributions sum to the change in
normalised guide power in percentage points. Only the power comparison has a vendor reference.""")
    cell("code", """lateral = data['finite-fiber-transverse']
show(lateral,'test','wave_nm','incident_delta_pp','guided_delta_pp','direct_delta_pp',
     'common_delta_pp','vendor_error_pp','nominal','throughout')
show(lateral,'test','wave_nm','power','guide_phase_rad','phase','return_change',
     'amplitude','return_phase_rad','return_phase')""")
    cell("markdown", """## Sampling a discontinuous electric field
Compare the five rules on the same quasi-TM solution, 22 layers and a 4 µm domain.
Each row uses the full aperture and a 10⁻⁶ µm interface offset. The printed area cannot select a unique rule.""")
    cell("code", """show([r for r in data['strip-sampling-window']
      if r['mode']=='quasi_TM' and r['stage']=='height22-span4'])""")
    cell("markdown", """## Silicon extinction on reserved wavelengths
These are extended-band tests. The 640 nm row comes from a supplemental transcription.
Compare the passive refined fit and linear interpolation. The last three columns report the separate gates.""")
    cell("code", """show(data['silicon-reserved'])""")
    cell("markdown", """## Lossy mode identity and mesh dependence
Incremental loss uses the extinction pair 0 and 0.001. Negative signed leakage remains a numerical warning.
The second table compares 40 and 80 cells/µm for the same strip. The fractional control uses shared interface data.""")
    cell("code", """show(data['vector-lossy-target'])
show(data['vector-lossy-interface'])""")
    cell("markdown", """## Isolated rail phase at 1550 nm over 19 µm
Range is the full span over four vertical offsets. Reflection compares the quarter-cell offsets.
Cladding and mesh differences hold the offset fixed. The rail does not qualify a network.""")
    cell("code", """rail = data['circuit-rail-offset']
print(Counter(r['stability'] for r in rail))
show(rail)""")
    cell("markdown", """## Which observations survive independent controls?
The two reconstructions differ only at the outer boundary. Compare reconstruction error and printed area separately.
The second table tests the unmodified silicon fits against Wang et al. (2013), Table 1, at 295 K.
The wafer changes after 830 nm. The last table separates optical agreement from scalar dielectric sampling.""")
    cell("code", """show(data['strip-yee-boundary'])
show(data['silicon-transfer-295'])
print(Counter((r['optics'],r['qualified']) for r in data['tir-rotation']))""")
    cell("markdown", """## Does a finer vertical mesh stabilise this strip?
Count every comparison between origins for the shared interface fractions.
The native power balance locates a negative lossless background in the two absorbing terms.
All rates are in inverse micrometres. A balanced sum does not qualify absolute loss.""")
    cell("code", """for name in ('vector-lossy-origin','vector-lossy-vertical'):
    rows = [r for r in data[name] if r['test']=='origins' and r['material']=='fractional']
    print(name, Counter((r['index'],r['loss']) for r in rows))
    show([max(rows,key=lambda r:r['index_error'])])
show(data['vector-lossy-balance'])
print('Flat-face rail tensor',Counter(r['check'] for r in data['circuit-rail-tensor']))""")
    cell("markdown", """## Can an extended arm explain the west field?
The first table retains all centre comparisons, including windows that fail pulse isolation.
The second shows the field residual outside the guide among eligible windows.
The final counts compare two ways to predict an unseen central field. Transport assumes the modal signs.
Its success cannot qualify a weak return independently.""")
    cell("code", """rows = data['ring-arm']
print(Counter(r['joint'] for r in rows))
show([r for r in rows if r['wave_nm']>1550 and r['angle_deg']==180
      and r['halfwidth_um_c']==17 and not r['offset_um_c']],
     'mesh','comparison','predicted_net','measured_net','field_error','flux_error','joint')
show([r for r in data['ring-arm-balance'] if r['angle_deg']==180 and r['comparison']=='open vs loaded'])
print(Counter((r['mesh'],r['scalar'],r['transport']) for r in data['ring-direction-check']))""")
    cell("markdown", """## What changes at the west receiver?
Divide loaded minus open signed flux by the absolute loaded flux. The extrema use only eligible windows.
The same two reciprocal straight-guide profiles define the projected part on each plane. The complementary
part includes everything they miss. It cannot by itself identify radiation. The two wavelengths and
overlapping windows share time traces. The original acceptance decisions still apply.""")
    cell("code", """show([r for r in data['ring-subspace'] if r['angle_deg']==180 and r['comparison']=='open vs loaded'],
     'mesh','eligible','complement_larger','projected_min','projected_max','complement_min','complement_max')""")
    cell("markdown", """## Absorber thickness and circuit phase
A zero extinction coefficient leaves a signed numerical background that changes sign as the layer grows.
The circuit study compares raw propagation with two matched mesh pairs and an unmatched control.
The two new wavelengths use the same time traces as 1550 nm. Pairing cannot qualify the raw circuit.""")
    cell("code", """show([r for r in data['vector-lossy-padding'] if r['mesh']==40 and r['onset_um']==1.1])
rail = data['circuit-rail-refinement']+data['circuit-rail-transfer']
print(Counter((r['wave_nm'],r['group'],r['status']) for r in rail))
show([r for r in rail if r['case'].startswith('paired/range/')])""")
    return json.dumps(dict(cells=cells,metadata={},nbformat=4,nbformat_minor=4),ensure_ascii=False)


def bundle(path):
    folder = Path(__file__).resolve().parents[1]/"docs/verification"
    files = inputs(folder)
    decode(files)
    for member in ("CREDITS.md","LICENSE"):
        files[member] = (folder.parents[1]/member).read_bytes()
    files["optical_checks.py"] = Path(__file__).read_bytes()
    files["optical_checks.ipynb"] = notebook()
    with zipfile.ZipFile(path,"x") as archive:
        for name,content in files.items():
            archive.writestr(zipfile.ZipInfo(name),content,compress_type=zipfile.ZIP_DEFLATED)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",action="store_true",help="From a checkout, create a portable ZIP.")
    parser.add_argument("output",type=Path,help="New directory for CSVs, or a new ZIP with --bundle.")
    args = parser.parse_args()
    if args.bundle:
        bundle(args.output)
    else:
        items = tables(Path(__file__).resolve().parent)
        args.output.mkdir()
        for name,rows in items.items():
            (args.output/(name+".csv")).write_text(render(rows),encoding="utf-8",newline="")
