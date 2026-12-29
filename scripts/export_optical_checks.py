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
    "finite-fiber-sheet":"ae539a896fce9f31a3e0e418c9ded3410792e97f7485e52f8f7b514accfba2aa",
    "meep-scale":"183b11d8cbc4de62272413d00ed130f7c4d679a1df12f1b6b02e3aa00a37a465",
    "circuit-bend-transfer":"c62f59d34caadc76044ce1ad30b5f6a2d59a7f9d7ba59e9fb6e6d106129ec10c",
    "vector-eme-weak-transfer":"d5c9e16e9c3f76a18e2c5cf442669de6e74e72b9c72130b958adf64d09fbf0e2",
    "vector-eme-admittance":"36f445e283b78af3a97ac48f3d948decb77644980ea6d826726ef12398056a89",
    "circuit-bend-r20":"1589e8c2711d1108ecc6241224e4cfbc0f06bead6f3e8e090310a8d9db6a77a6",
    "ring-single":"504d25b96936b396ec48581875ec38b0911725280b0f64d114c4cf41a2219339",
    "finite-fiber-launch":"136e7f78750e242e59006e6748b1f687a3a222616ba928b3a928a2b8c70526d6",
    "finite-fiber-echo":"c2a3293ccd57f9f6fcb628ba09775cf0eda917c0072f49b4979b960b102c26f7",
    "finite-fiber-axial30":"76d0a4e0dddb3b48ca25a14bb8beecda1e1460063e6712e79197237a10fdb4d5",
    "silicon-intersections":"cf9684aeca4aff7360e763047cc5445af4c0d5c75b8ddcfb7b86b485aefe339a",
    "vector-eme-weak-poles":"f352b70a62f99cccade99eba7e3d65a94570fa5abc5c4c6b5f2d11ec8fa96236",
    "circuit-bend-xy":"374f87b078de1736b7df4912555485375ef23f559dbde6d4add046591ba10fee",
    "ring-pulse":"cccf73b575f2872bbda246d0c3d2b3943a42d9c3d7c7a3e49b9c2870058fc6dd",
    "meep-volume":"843dbc8586a68b68c7010db2c68a22a7aef606c9d16df712e42759f4fcf416f0",
    "circuit-junction-results":"d6ba15f57c631eff173b2a0d18bcc92c946f93f888f9f6da56ebb9ce533e61a9",
    "circuit-gap-phase":"dd751f487a50f5a7d6392b0c0827ab0734c7b5a0ae7196183dc3b269383c555e",
    "ring-box":"fc8ef63d8efb9f669c7a8d6d734de59b152a4d0a536919ca2c82480f14205247",
    "tir-readout":"7cd5f6c655eaa85fc5dbd1598af57506d2fe644fab0df70944d3271514d533c4",
    "silicon-midpoints":"be7861baa7ffca9acdd0d7263b6ebb2bd985f6e9b0030e0932deb7670fb928a7",
    "vector-outgoing":"59aacf72e5b613961a2c11b7c9ad6d57d3305c359d7c231cc43330106f3ed9fe",
    "circuit-rail-conforming":"29b7229b92050f6c749ff17a4dabfe09dde14b079d5fa688be3dd602cdc51733",
    "circuit-rail-split":"8f0302592bfcf0137f9f1e4392139d02723b744cca7a432cf24b3f39c74f96d0",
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
    contrasts = ((("sheet","extended"),) if "sheet" in study else
                 (("axial","refined"),) if "axial" in study else
                 (("domain","common"),("aperture","wide")) if "wide" in study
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
            budget = power_budget(comparison,i) if "wide" in study or test in ("axial","sheet") else {}
            if test=="sheet":
                for kind in ("incident","guided"):
                    key=kind+"_at_equal_amplitude"
                    budget[key]=comparison["budget"][key][i]
                sign=comparison["budget"]["forecast_1500"]
                budget["incident_prediction"]=verdict(sign,sign is not None) if i==0 else None
            if test=="axial":
                budget["forecast_rad"] = study["prediction"]["forecast_rad"][i]
                for label,projection in (("direct",a),("common",b)):
                    check = projection["prediction"]
                    budget[label+"_residual_rad"] = check["residual_rad"][i]
                    budget[label+"_forecast"] = verdict(check["passed"][i],check["available"][i])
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


def box_rows(study):
    gates = [(wave,h,d) for wave in study["wave_um"] for h,d in study["windows"]]
    for rec in study["records"]:
        for i,((wave,h,d),r) in enumerate(zip(gates,rec["rows"],strict=True)):
            ok = r["eligible"]
            row = dict(mesh=rec["mesh"],wave_nm=wave*1000,halfwidth_um_c=h,offset_um_c=d,
                       example=i==rec["fixed_index"],eligible=ok,joint=verdict(r["joint_pass"],ok))
            for size in ("narrow","wide"):
                a = r[size]
                row.update({size+"_"+k:v for k,v in a.items()})
                row[size] = verdict(a["flux_pass"] and a["field_pass"] if ok else None,ok)
            row.update({"delta_"+k:v for k,v in zip(study["faces"],r["face_change"],strict=True)})
            yield dict(**row,outward_change=r["outward_change"])


def readout_rows(study):
    edges = {e["pose"]:e for e in study["edges"]}
    tests = {(r["pose"],r["mesh"],r["case"]):r for r in study["comparisons"]}
    for s in study["stages"]:
        p,m,c = s["pose"],s["mesh"],s["case"]
        test = {} if c=="reference" else tests[p,m,c]
        e = edges[p]
        yield dict(pose=p,mesh=m,case=c,edge_sites_per_pose=e["samples"],
                   edge_max=max(e["max_errors"]),edge_model=verdict(e["passed"],True),
                   owned=s["owned"],inverse_error=s["inverse_error"],Ez=verdict(s["ez_pass"],True),
                   low_scalar=s["low_scalar"],bulk=verdict(s["scalar_pass"],True),
                   forecast_error=s["forecast_error"],forecast=verdict(s["forecast_pass"],True),
                   max_EH_error=max(s["relative_EH"]),field=verdict(s["field_pass"],True),
                   amplitude_delta=test.get("amplitude"),power_delta=test.get("power"),
                   **{k:verdict(test.get(k),bool(test)) for k in ("same","optics","original","qualified")})


def midpoint_rows(study):
    forecasts = study["predictions"]
    for group in ("single_wafer","wafer_change"):
        target = study[group]
        if target["nm"]!=forecasts[group]["target_nm"]:
            raise ValueError("Changed midpoint wavelengths")
        for model,score in target["models"].items():
            wang = model.startswith("wang_")
            for i,w in enumerate(target["nm"]):
                if wang:
                    k = forecasts[group]["models"][model[5:]]["k"][i]
                else:
                    k = forecasts["forecasts"][model]["k"][forecasts["nm"].index(w)]
                both = score.get("training_and_target_endpoints")
                yield dict(group=group,fit=model,wave_nm=w,predicted_k=k,
                           central=verdict(all(score["central_absolute_relative"][i]),True),
                           endpoints=verdict(all(score["both_endpoints"][i]),True),
                           in_interval=verdict(score["within_reported_interval"][i],True),
                           training_and_target=verdict(all(both[i]) if wang else None,wang))


def outgoing_rows(study):
    for name,test in study["tests"].items():
        width,case = name.split("-")
        grid = case.isdigit()
        pair = (case+"-layer",case+"-open") if grid else ("40-"+case,"56-"+case)
        ok = test["identity"]
        row = dict(width_nm=int(width),comparison="boundary" if grid else "mesh",
                   overlap=min(test["overlap"]),identity=verdict(ok,True),
                   index_error=max(t["relative"] for t in test["index"]),
                   index=verdict(all(t["passed"] for t in test["index"]),ok),
                   relative_loss=test["loss"]["relative"],loss=verdict(test["loss"]["passed"],ok))
        for label,key in zip(("first","second"),pair,strict=True):
            item = study["cases"][width+"-"+key]
            low,high = item["stages"]
            bound = low.get("bracket",{})
            values = dict(case=key,background=low["rate"],total=high["rate"],increment=item["increment"],
                          channels=bound.get("channels"),bound=verdict(bound.get("passed"),bool(bound)),
                          max_balance_error=max(abs(face[2]) for r in (low,high) for face in r["faces"]),
                          stages=verdict(low["passed"] and high["passed"],True))
            row.update({label+"_"+k:v for k,v in values.items()})
        yield row


def conforming_rows(study):
    for band in study["bands"]:
        for name,(lo,hi) in band["phase_rad"].items():
            yield dict(width_nm=band["width"]*1000,wave_nm=band["wave"]*1000,
                       test=name,min_rad=lo,max_rad=hi,limit_rad=.12,
                       range_check=verdict(max(abs(lo),abs(hi))<=.12,True),
                       study=verdict(study["passed"],True))


def feasibility_rows(study):
    for sources,band in study["feasible_plus"].items():
        for nm,codes in band.items():
            bounds=study["prediction_bounds"].get(nm,{}).get(sources,[None]*4)
            for case,code,interval in zip(study["cases"],codes,bounds,strict=True):
                feasible={"+":True,"-":False}[code]
                if interval and (interval[0]<=interval[1])!=feasible:
                    raise ValueError("Inconsistent silicon interval")
                yield dict(sources=sources,wave_nm=int(nm),scenario=case,
                           minimum_k=interval[0] if interval else None,maximum_k=interval[1] if interval else None,
                           feasible=feasible)


def weak_rows(study):
    for window in study["windows"]:
        bounds=window["bounds"]
        for i,port in enumerate(window["ports"]):
            yield dict(fft_span_um=window["span"],launch_width_nm=study["widths_nm"][i],
                       pole_index=study["poles"][i][0],identity=window["curl_overlaps"][i][-1],
                       transmission_delta_pp=100*port["dT"],reflection_error=port["dr"],
                       canonical=bounds["canonical"][i],guided_floor=bounds["guided"][i],
                       low_only_floor=bounds["add_low"][i],high_only_floor=bounds["add_high"][i],
                       qualified=study["qualified"])


def bend_rows(study):
    for j,(r,s) in enumerate(zip(study["paired"],study["phase"],strict=True)):
        yield dict(mesh=16,launch="left_upper",frequency_bin=j//4,port="S"+str(j%4+1)+"2",
                   power_change=r["power"],complex_change=r["complex"],phase_change_rad=r["phase"],
                   port_check=r["status"],channel=("lower","upper","sum","upper-lower")[j%4],
                   shift_rad=s["shift"],target_rad=s["target"],residual_rad=s["error"],shift_check=s["status"])


def pulse_rows(study):
    for r in study["records"]:
        selected = iter(r["eligible_parts"])
        for j,(half,shift) in enumerate(study["windows"]):
            codes = r["status"][6*j:6*j+6]
            eligible = codes[0]!="-"
            parts = next(selected) if eligible else [None,None]
            for face,change,part in zip(study["faces"][6:],r["change"][j],parts,strict=True):
                yield dict(mesh=r["mesh"],half_width_um_c=half,shift_um_c=shift,aperture=face,
                           spectral_window_eligible=eligible,signed_change=change,
                           self_fraction=part[0] if part else None,interference=part[1] if part else None,
                           retained_lower_bound=r["retained_lower_bound"] if eligible else None)
        if next(selected,None) is not None:
            raise ValueError("Unexpected eligible pulse")


def volume_rows(study):
    for case in study["cases"]:
        for j,t in enumerate(case["trials"],1):
            p,b = t["performance"],t["backend"]
            native = (b["name"]=="cuda" and b["backend_steps"]==t["time_steps"]
                      and not b["fallback_steps"] and b["allow_cpu_fallback"] is False) if b else None
            yield dict(cells=p["cells"],mesh=case["config"]["resolution"],trial=j,
                       device=t["actual_device"],hardware=t["device"],steps=t["time_steps"],
                       duration_fs=t["actual_duration_fs"],native_cuda=verdict(native,t["actual_device"]=="cuda:0"),
                       step_seconds=p["synchronized_step_seconds"],event_seconds=p["cuda_event_elapsed_seconds"],
                       wall_seconds=t["wall_s"],exact_arrays=sum(t["exact"].values()),
                       all_exact=verdict(len(t["exact"])==6 and all(t["exact"].values()),True))


def junction_rows(study):
    for test,rows in study["tests"].items():
        width = 2 if test=="parity" else 4
        for j,r in enumerate(rows):
            m = "20" if test=="mesh20_minus_16" or j>=width*3 else "16"
            band = study["predictions"][m]["channels"][j//width%3]
            yield dict(test=test,mesh=int(m),wavelength_um=band["wavelength_um"],
                       port=None if "sign" in r else "S"+str(j%4+1)+"1",parity=r.get("sign"),
                       complex_error=r.get("complex"),power_delta=r.get("power"),
                       phase_error_rad=r.get("phase",r.get("error")),status=r["status"])


def gap_rows(study):
    for mesh,run in study["runs"].items():
        for band in run["bands"]:
            for r in band["rows"]:
                yield dict(mesh=int(mesh),wavelength_um=band["wavelength_um"],launch=r["launch"],
                           parity=r["parity"],observed_rad=r["measured"],predicted_rad=r["predicted"],
                           residual_rad=r["residual"],status=r["status"])


def echo_rows(study):
    for r in study["rows"]:
        a,b,c=r["controls"]
        row=dict(wave_nm=r["wave_nm"],split_fs=r["split_fs"],no_change=a,one_pass=b,
                 opposite_round_trip=c,round_trip=r["residual"],original_miss=r["original_miss"],
                 sufficient=r["sufficient"])
        for k in ("early","late","total","predicted"):
            row[k+"_real"],row[k+"_imag"]=r[k]
        yield row


def launch_rows(study):
    for wave,a,b,c in zip(study["wavelength_um"],*(r["data"] for r in study["cases"]),strict=True):
        yield dict(wave_nm=round(1000*wave),native_deg=a[5],sdk_deg=a[10],axial=a[1],collection=b[1],
                   wide=c[1],masked=c[2],native_tail=c[3],sdk_tail=c[4],cropped=c[5],
                   aperture=verdict(not study["sensitive"],True))


def single_rows(study):
    for r in study["records"]:
        for j,(cuts,status) in enumerate(zip(r["effects"],r["status"]+r["status"][:18],strict=True)):
            idx = j%18
            half,shift = study["windows"][idx]
            isolated = r["single"][idx]["isolated"]
            for face,(share,b,c,d,upper,continuation) in zip(("narrow","wide"),cuts,strict=True):
                yield dict(mesh=r["mesh"],wave_um=study["wave_um"][j//18] if j<36 else None,
                           pulse=j>=36,half_width_um_c=half,shift_um_c=shift,aperture=face,
                           original_eligible=status!="-",single_isolated=isolated,
                           single_check=verdict(status!='-' and b<=.15 and abs(upper)<=.05,status!='-'),
                           upper_share=share,upper_norm=b,continuation_norm=c,full_norm=d,
                           upper_flux=upper,continuation_flux=continuation)


def gain_floor(x,y):
    """Smallest possible worst complex error of a single gain across two grids."""
    a,b = x
    c,d = y
    if not a or not b:
        raise ValueError("A transfer ratio needs two nonzero input amplitudes")
    return abs(b*c-a*d)/(abs(a)+abs(b))


def bend20_rows(study):
    labels = ("lower","upper","sum","upper_minus_lower")
    for j,(side,k,shift,err,ok) in enumerate(study["phase"]):
        wave = 1/(1/1.55+.02*(k-1))
        floor = None
        # Only the two transmitted ports for left-upper have both measured meshes.
        if side==1 and j%4<2 and ok is not None:
            port, = [p for p in study["ports"] if p["incoming"]=="left_upper" and
                     p["outgoing"]=="right_"+labels[j%4] and p["wavelength_um"]==wave]
            if study["coarse"]["phase"][4*k+j%4]["status"]!="inconclusive":
                x = [complex(*r["s"][k][2+j%4]) for r in (study["coarse"]["cut"],study["runs"][1])]
                y = [complex(*port["amplitudes"]["fdtdx"+m]["signed_device"]) for m in ("16","20")]
                floor = gain_floor(x,y)
        yield dict(launch={1:"left_upper",3:"right_upper"}[side],wave_nm=1000*wave,
                   shared_gain_floor=floor,
                   projection=labels[j%4],shift_rad=shift,target_rad=shift-err,residual_rad=err,
                   status=verdict(ok is True,ok is not None))


def admittance_rows(study):
    for basis,(error,flux,ok) in study["floor_flux_gate"].items():
        if ok != (max(error)<=.10 and max(flux)<=1.02):
            raise ValueError("Different discontinuity or outward flux decision")
        for w,r,p in zip((500,460),error,flux,strict=True):
            yield dict(basis=basis,launch_nm=w,continuity=r,outward_flux=p,
                       both_launches=verdict(ok and study["valid"],study["valid"]))


def weak_transfer_rows(study):
    import cmath
    re,im = study["S125_re_im"]
    # Isolate transmission drift due only to propagation between two reference planes.
    def rate(key):
        return 2j*cmath.pi/1.55*sum(complex(*m[key]) for m in study["modes"])
    coarse,fine = rate("original_n"),rate("native_n")
    error = study["mesh"][0]*abs(cmath.exp(coarse*20))
    for i,r in enumerate(study["comparisons"]):
        dp,phase,dr,ratio=r["dT_phase_dr_rel"]
        t=complex(re[1-i][i],im[1-i][i])*cmath.exp(-1.25*fine)
        spread=abs(t*(cmath.exp(20*fine)-cmath.exp(20*coarse)))
        yield dict(t_drift_lower=max(0,spread-error),t_drift_upper=spread+error,launch_nm=(500,460)[i],transmission_delta_pp=100*dp,phase_delta_rad=phase,
                   r_real=re[i][i],r_imag=im[i][i],t_real=re[1-i][i],t_imag=im[1-i][i],
                   reflection_error=dr,magnitude_relative=ratio,meep_pass=r["pass_meep"],
                   mesh_at_face=study["mesh"][0],mesh_at_1um=study["mesh"][1],
                   mesh_at_1_25um=study["mesh"][2],mesh_at_20um=study["mesh"][3],
                   mesh_pass=study["stable"],r24_local=study["r24"]["pass_all"],
                   r32_local=study["r32"]["pass_all"])


def diagonal_rows(study):
    for mesh in (16,20):
        r=study[str(mesh)]
        def gate(key,index):
            return dict(p="pass",f="fail",i="ineligible")[r[key][index]]
        for j in range(12):
            band,channel=divmod(j,4)
            idx=2*band+channel
            yield dict(mesh=mesh,wave_nm=1000/(1/1.55+.02*(band-1)),settled=r["settled"],
                       projection=("lower","upper","sum","upper_minus_lower")[channel],
                       phase=gate("phase",j),raw=gate("raw",idx) if channel<2 else None,
                       referenced=gate("excess",idx) if channel<2 else None,
                       column_port="S"+str(channel+1)+"2",null=gate("null",j),cut=gate("cut",j),
                       real=r["s"][band][channel][0],imag=r["s"][band][channel][1])


def scale_rows(study):
    cpu,gpu=study["records"]
    names=study["array_order"]
    count=sum(cpu["arrays"][k][0]==gpu["arrays"][k][0] for k in names)
    exact=count==10 and len(set(study["combined"]))==1
    for r in (cpu,gpu):
        p,b=r["performance"],r["backend"]
        native=(b["name"]=="cuda" and b["backend_steps"]==p["steps"]==720
                and b["fallback_steps"]==0 and b["allow_cpu_fallback"] is False) if b else None
        yield dict(cells=p["cells"],device=p["device"],actual=r["actual"],steps=p["steps"],
                   duration_fs=p["simulated_time_fs"],native_cuda=verdict(native,r["actual"]=="cuda"),
                   step_seconds=p["synchronized_step_seconds"],event_seconds=p["cuda_event_elapsed_seconds"],
                   wall_seconds=r["wall_s"],peak_board_mib=r.get("peak_board_mib"),
                   max_downstream_Ey=r["arrays"]["downstream"],
                   exact_arrays=count,all_exact=verdict(exact,True))


READERS = {
    "finite-fiber-sheet":(grating_rows,5),
    "meep-scale":(scale_rows,2),
    "circuit-bend-transfer":(diagonal_rows,24),
    "vector-eme-weak-transfer":(weak_transfer_rows,2),
    "vector-eme-admittance":(admittance_rows,8),
    "circuit-bend-r20":(bend20_rows,24),
    "ring-single":(single_rows,216),
    "finite-fiber-launch":(launch_rows,5),
    "finite-fiber-echo":(echo_rows,15),
    "finite-fiber-axial30":(grating_rows,5),
    "silicon-intersections":(feasibility_rows,428), "vector-eme-weak-poles":(weak_rows,4),
    "circuit-bend-xy":(bend_rows,12),
    "ring-pulse":(pulse_rows,72), "meep-volume":(volume_rows,8),
    "circuit-junction-results":(junction_rows,72), "circuit-gap-phase":(gap_rows,24),
    "ring-box":(box_rows,72), "tir-readout":(readout_rows,12),
    "silicon-midpoints":(midpoint_rows,60), "vector-outgoing":(outgoing_rows,8),
    "circuit-rail-conforming":(conforming_rows,30), "circuit-rail-split":(conforming_rows,36),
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


def protocol(key):
    if key=="circuit-bend-transfer":
        return key+".json"
    return ("circuit-junction-length" if key=="circuit-junction-results" else key)+"-protocol.json"


def inputs(root):
    names = [name for key in STUDIES for name in (key+".json.gz",protocol(key))]
    names.extend(("vector-lossy-thickness-protocol.json","silicon-reserved-input-amendment.json","circuit-rail-parity-protocol.json",
                  "circuit-rail-offset-resources.json","silicon-midpoints-forecast.json.gz",
                  "vector-outgoing-contour.json","circuit-junction-prediction.json.gz",
                  "vector-eme-matched-third-r32.json","vector-eme-third-meep-step-r32.json",
                  "hierarchy-straight-referenced.json","finite-fiber-launch-nested.json","finite-fiber-axial30-forecast.json"))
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
        checks = {protocol(name):expected}
        if name=="finite-fiber-sheet":
            checks["finite-fiber-transverse.json.gz"]=report["control"]
            if report["control"]!=json.loads(files[protocol(name)])["control"]:
                raise ValueError("Changed control for wide illumination")
        if name=="finite-fiber-launch":
            checks["finite-fiber-launch-nested.json"]=report["nested"]
        if name=="finite-fiber-echo":
            clean=json.loads(files[protocol(name)])
            checks["finite-fiber-axial30.json.gz"]=clean["axial"]
            checks["finite-fiber-collection.json.gz"]=clean["control"]
        if name=="finite-fiber-axial30":
            forecast = "finite-fiber-axial30-forecast.json"
            checks[forecast] = report["forecast_sha256"]
            if report["prediction"]!=json.loads(files[forecast]):
                raise ValueError("Different frozen taper forecast")
        if name=="circuit-bend-xy":
            checks[protocol(name)] = report["cut"]["plan"]
            if report["null"]["plan"]!=checks[protocol(name)]:
                raise ValueError("Unmatched bend treatments")
        if name=="circuit-bend-transfer":
            checks[protocol(name)]=report["plan"]
            checks["circuit-bend-r20.json.gz"]=json.loads(files[protocol(name)])["results"]
        if name in ("circuit-gap-phase","circuit-bend-r20"):
            checks[protocol(name)] = report["plan"]
        if name=="circuit-bend-r20":
            key = "hierarchy-straight-referenced.json"
            proof = json.loads(files[protocol("circuit-bend-xy")])
            checks[key] = proof["sha256"]["docs/verification/"+key]
            report["ports"] = json.loads(files[key])["ports"]
            report["coarse"] = json.loads(gzip.decompress(files["circuit-bend-xy.json.gz"]))
        if name=="circuit-junction-results":
            source = "circuit-junction-prediction.json.gz"
            if sha256(files[source]).hexdigest()!=report["forecast"]:
                raise ValueError("Changed junction forecast")
            forecast = json.loads(gzip.decompress(files[source]))
            checks[protocol(name)] = forecast["protocol"]
            report["predictions"] = forecast["models"]
        if name=="ring-single":
            checks["ring-box.json.gz"]=json.loads(files[protocol(name)])["box"]
        if name=="ring-pulse":
            checks["ring-box.json.gz"]=json.loads(files[protocol(name)])["box"]
        if name=="tir-readout":
            checks["tir-rotation.json.gz"]=report["control"]
        if name=="silicon-midpoints":
            checks["silicon-midpoints-forecast.json.gz"]=report["forecast"]
        if name=="vector-eme-weak-transfer":
            step = "vector-eme-third-meep-step-r32.json"
            modes = "vector-eme-matched-third-r32.json"
            checks[step]=json.loads(files[protocol(name)])["step"]
            checks[modes]=json.loads(files[step])["matched_EME_sha256"]
            report["modes"]=json.loads(files[modes])["native_modes"][2::3]
        if name=="vector-outgoing":
            checks["vector-outgoing-contour.json"]=report["contour"]
        if name=="circuit-rail-split":
            checks["circuit-rail-conforming-protocol.json"]=json.loads(files[name+"-protocol.json"])["control"]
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
        if name=="silicon-midpoints":
            forecast = json.loads(gzip.decompress(files["silicon-midpoints-forecast.json.gz"]))
            if forecast["protocol"]!=expected:
                raise ValueError("Unmatched silicon forecast")
            report["predictions"] = forecast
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
    cell("markdown", """## Does the west field fit a wider receiver?
The counts retain the original joint decision. Narrow and wide compare only the 5% flux and 15% field
limits. The two fixed 17 µm/c examples remain visible outside the eligible mask. Centre changes use
absolute loaded flux as denominator. Face differences use incident power. The +y face follows the arm.
The signed sum over the cube covers a finite time window and cannot establish dissipation.""")
    cell("code", """box = data['ring-box']
print(Counter((r['mesh'],r['joint'],r['narrow'],r['wide']) for r in box))
examples = [r for r in box if r['example']]
show(examples,'mesh','joint','narrow_change','wide_change','narrow_field_error','wide_field_error')
show(examples,'mesh','delta_-x','delta_+x','delta_-y','delta_+y','delta_-z','delta_+z','outward_change')""")
    cell("markdown", """## Does the scalar dielectric sample predict the updated field?
Bulk compares the uncorrected scalar with the uniform value. Forecast tests interpolation at the wall.
Ez tests the inverse update coefficient at owned sites. The reference has no scattering verdict.""")
    cell("code", """readout = data['tir-readout']
print(Counter((r['bulk'],r['optics'],r['qualified']) for r in readout))
show([r for r in readout if r['mesh']==80],
     'pose','case','low_scalar','bulk','forecast','Ez','max_EH_error','optics','qualified')""")
    cell("markdown", """## Can silicon extinction predictions transfer to a different table?
Compare frozen predictions with ISFH at 295 K. Count the nine 745–825 nm wavelengths against the central
value and both uncertainty endpoints. They share source uncertainty. Only the Wang fits vary training
endpoints too. The 835 nm extension adds another wafer to Wang calibration and is shown separately.""")
    cell("code", """mid = data['silicon-midpoints']
counts = []
for fit in sorted({r['fit'] for r in mid}):
    rows = [r for r in mid if r['fit']==fit and r['group']=='single_wafer']
    score = dict(fit=fit)
    for key in ('central','endpoints','training_and_target'):
        decisions = [r[key] for r in rows if r[key]!='ineligible']
        score[key] = decisions.count('pass') if decisions else None
    counts.append(score)
show(counts)
show([r for r in mid if r['group']=='wafer_change'],
     'fit','wave_nm','predicted_k','central','endpoints','training_and_target')""")
    cell("markdown", """## How does the exterior affect signed background loss?
At 1550 nm compare the absorbing layer with an infinite oxide lattice for each width and mesh.
Background rates use k = 0 and increments use k = 0.001 minus k = 0, all in inverse µm.
Zero open channels applies only to these straight, lossless lattice modes.""")
    cell("code", """outgoing = data['vector-outgoing']
show([r for r in outgoing if r['comparison']=='boundary'],
     'width_nm','first_case','first_background','second_background','second_channels','relative_loss','loss')
print(Counter((r['comparison'],r['index'],r['loss']) for r in outgoing))""")
    cell("markdown", """## Can a conforming grid predict the phase of an isolated rail?
Compare unwrapped phase over 19 µm when the grid follows the rail and when a fixed lattice splits
at shifted interfaces. Each range uses a single width and wavelength. The three wavelengths share
dispersion traces. The earlier time-domain and network limitations remain.""")
    cell("code", """for study in ('conforming','split'):
    rows = data['circuit-rail-'+study]
    print(study, Counter(r['range_check'] for r in rows))
    show([r for r in rows if r['wave_nm']==1550 and r['test'] in ('FEM','split_minus_moving')])""")
    cell("markdown", """## What changes the signed pulse at the west receiver?
The real pulse contains both wavelengths. Each row divides loaded minus open by the magnitude
of the loaded flux. The two interference terms can change the sign. Overlapping windows
share samples. These numbers do not establish radiation loss or a resonance position.""")
    cell("code", """show([r for r in data['ring-pulse'] if r['spectral_window_eligible']])""")
    cell("markdown", """## How much time did the native Meep steps take?
Each 3D sheet case used one CPU thread and a single GPU in CPU, GPU, GPU, CPU order.
Wall time includes worker startup and export. The synchronised step interval includes
a point read. CUDA events measure elapsed time including gaps between kernels.""")
    cell("code", """show(data['meep-volume'])""")
    cell("markdown", """## Does the short coupler predict the direct fields on both meshes?
Read the prediction and the mesh change separately. The latter uses 20 minus 16 cells/µm.
Power differences are fractions. A blank phase is unavailable. The uniform gap study
tests a separate explanation of the two-engine phase difference on the original mask.""")
    cell("code", """direct = data['circuit-junction-results']
print(Counter((r['test'],r['status']) for r in direct))
show([r for r in direct if r['test']=='mesh20_minus_16'])
show(data['circuit-gap-phase'])""")
    cell("markdown", """## Can one predicted extinction satisfy all three silicon sources?
J = Jellison, W = Wang, S = ISFH. Bounds apply to a prediction at one wavelength.
A minimum above the maximum excludes any such prediction. The intervals come from
different specimens and measurement procedures. Feasibility does not validate a fit.""")
    cell("code", """si = data['silicon-intersections']
show([r for r in si if r['sources']=='JWS' and r['wave_nm'] in (810,830)])""")
    cell("markdown", """## Can a single spectral region account for the missing interface fields?
At the weak port, compare the lowest possible normalised mismatch with 0.10.
The low and high columns allow arbitrary correction below or above the oxide light cone.
They describe field continuity and cannot determine radiated power.""")
    cell("code", """show(data['vector-eme-weak-poles'])""")
    cell("markdown", """## Does suppressing in-plane tensor coupling move the phase as predicted?
The port check compares cut and unchanged complex amplitudes. The separate shift check
compares four transmission channels against the signed difference between engines.
The channel and port columns label different tests at the same frequency bin.""")
    cell("code", """show(data['circuit-bend-xy'])""")
    cell("markdown", """## Does the taper forecast predict the observed phase?
Compare 30 minus 40 nm at the original reference planes. The circular forecast residual
and the raw mesh phase change have separate 0.10 rad tests. The vendor power comparison
uses the original guide power with no phase compensation.""")
    cell("code", """axial=data['finite-fiber-axial30']
show(axial,'wave_nm','forecast_rad','guide_phase_rad','common_phase_rad','phase',
     'direct_residual_rad','direct_forecast','common_residual_rad','common_forecast')
show(axial,'wave_nm','direct_delta_pp','incident_delta_pp','guided_delta_pp','power',
     'return_change','amplitude','return_phase','vendor_error_pp','nominal','throughout')""")
    cell("markdown", """## Can a round trip explain the change in reflection?
Split each history three ways between the guide peak and late return. Multiply the coarse
late increment by the predicted change for two passes. Compare the absolute complex residual
with three control forecasts. This retrospective test leaves the original S11 misses in place.""")
    cell("code", """show(data['finite-fiber-echo'],'wave_nm','split_fs','no_change','one_pass',
    'opposite_round_trip','round_trip','original_miss','sufficient')""")
    cell("markdown", """## The incident beam outside the original aperture
Compare the same wide-domain reference before and after cropping. Tail fractions
refer to signed downward flux. Masking the analytic field is a detector diagnostic.
The passive bound at 1500 nm is conditional on the old aperture.""")
    cell("code", """show(data['finite-fiber-launch'],'wave_nm','cropped','wide','masked','native_tail','sdk_tail','aperture')""")
    cell("markdown", """## How much of the west field difference follows the upper bus?
Each share projects loaded minus single onto loaded minus open. It may be negative or
exceed one. The remainder includes ring continuation and the seam. Compare both
apertures and the real pulse. The secondary screen also requires single-bus isolation.""")
    cell("code", """for strict in (False,True):
    valid=[r for r in data['ring-single'] if r['original_eligible'] and (not strict or r['single_isolated'])]
    print('Extra isolation required',strict)
    for mesh in (24,28):
        for face in ('narrow','wide'):
            for pulse in (False,True):
                values=[r['upper_share'] for r in valid if r['mesh']==mesh and r['aperture']==face and r['pulse']==pulse]
                print(mesh,face,'pulse' if pulse else 'spectrum',len(values),min(values,default=None),max(values,default=None))""")
    cell("markdown", """## Bend phase at 20 cells per micrometre
The projected shift is the measured phase with the selected off-diagonal samples
removed, relative to the unmodified Meep rerun. A negative shift must reach the
straight-referenced FDTDX target within 0.12 rad. The four projections share data.

The retrospective shared gain test uses raw signed through amplitudes x from modified
Meep and y from FDTDX. For error e, a gain must lie in both discs centred at y/x
with radii e/|x|. Their first contact sets the error floor. A floor above 0.06
rules out one complex multiplier shared by both meshes at that port and wavelength.
Blank cells lack a matching pair. No gain is applied.""")
    cell("code", """show(data['circuit-bend-r20'],'launch','wave_nm','projection','shift_rad','target_rad','residual_rad','status','shared_gain_floor')""")
    cell("markdown", """## Weak guide mode at 1550 nm
Each test starts with the same two incident guided modes. The added electric
and magnetic traces are completed by Maxwell's equations in the receiving guide.
Low and high describe the spatial spectrum of the initial differences. Check
both the continuity residual and excess total outward power for both launches.
Total power includes interference. It is not a guided transmission.""")
    cell("code", """show(data['vector-eme-admittance'])""")
    cell("markdown", """## Do both weak guided outputs agree with Meep?
Compare the two projections at 1.25 µm from the step on each side. Power and
phase deltas use Meep minus expansion. Relative magnitude error divides by
the expansion reflection magnitude. Each mesh column shows the largest absolute
complex change in the two-port matrix at the indicated distance from the step.
At 20 µm the retrospective transmission bounds use the registered maximum step-plane
error and both complex propagation constants. Each error interval includes the
unknown relative phase of the step-plane mismatch. No result is rephased to pass.""")
    cell("code", """show(data['vector-eme-weak-transfer'])""")
    cell("markdown", """## Transferring the curved-interface diagonal samples
For the left upper input, inspect the shift and signed through tests separately
from the full four-port column changes. The last five columns compare individual
ports against the unmodified and off-diagonal-only experiments. Blank signed
through cells for sum and difference have no separate port gate.""")
    cell("code", """show(data['circuit-bend-transfer'])""")
    cell("markdown", """## Larger standalone PyMeep guide
One run per target on a single host thread, outside the application. Compare
six field components, dielectric and three axes. The step interval includes a
point read. Wall time through field recording excludes reading the CPU control.
Board usage includes other processes. These are elapsed times for this case.""")
    cell("code", """show(data['meep-scale'])""")
    cell("markdown", """## Does a physically wider source close the power gap?
The outer 11 cells on each side now receive the source. Compare with the same wide
domain and identical receiver. Equal-amplitude changes divide out the known common
sheet amplitude factor squared. The prediction concerns incident power at 1500 nm.
The scores use the actual power ratio and the original gates.""")
    cell("code", """show(data['finite-fiber-sheet'])""")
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
