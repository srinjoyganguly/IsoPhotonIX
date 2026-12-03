"""Read the native Figure 7 spectral markers and FEM curves without changing a physical guide."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

WAVES = np.array([1.53, 1.54, 1.55, 1.56, 1.57])
RASTER_SHA = "bb89cc8b9e83bb05e8eea85e0c50061eb030a95c959edc64d2a01f561c58e9a3"
REFERENCE = Path(__file__).resolve().parents[1]/"docs/verification/independent-sem-index-protocol.json"
AXES = {"phase":((93.,812.,1.52,1.58),(13.,464.,2.75,2.30)),
        "group":((108.,814.,1.52,1.58),(554.,996.,4.30,3.85))}
# Vertical search guides in native pixels. These select color families and never set their measured center.
SERIES = {"phase":{470:("grey","blue",369,446),606.7:("purple","red",197,257),805:("green","magenta",60,112)},
          "group":{470:("grey","brown",582,577),606.7:("blue","red",806,802),805:("green","magenta",955,960)}}


def color_mask(rgb, color):
    r,g,b = np.moveaxis(rgb.astype(float),-1,0)
    if color=="grey":
        return (np.maximum.reduce([r,g,b]) < 112) & (np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b]) < 32)
    if color=="green":
        return (g>r+46) & (g>b+44) & (g<205)
    if color=="purple":
        return (b>r+30) & (r>g+43)
    if color=="blue":
        return (b>r+65) & (b>g+65)
    if color=="magenta":
        return (r>g+65) & (b>g+65)
    if color=="brown":
        return (r>g+49) & (g>b+28) & (b<95)
    return (r>g+75) & (r>b+75)


def y_value(y, axis):
    p0,p1,y0,y1 = axis
    return float(y0+(y-p0)*(y1-y0)/(p1-p0))


def read_markers(image):
    if image.shape != (1056,854,3) or hashlib.sha256(image.tobytes()).hexdigest()!=RASTER_SHA:
        raise ValueError("Expected the unscaled RGB Figure 7 on page 6 of the registered PDF.")
    out = {}
    for panel, series in SERIES.items():
        xaxis,yaxis=AXES[panel]
        for width,(marker,line,y_left,y_right) in series.items():
            measured, simulated, cap_check = [], [], []
            marker_pixels=[]; line_pixels=[]; widths=[]
            for wave in WAVES:
                x = xaxis[0]+(wave-xaxis[2])/(xaxis[3]-xaxis[2])*(xaxis[1]-xaxis[0])
                y = int(round(y_left+(wave-1.52)/.06*(y_right-y_left)))
                dx,dy=13,15
                xc=int(round(x))
                region=image[y-dy:y+dy+1,xc-dx:xc+dx+1]
                yy,xx=np.where(color_mask(region,marker))
                # End caps outside the central marker and error bar.
                caps=yy[np.abs(xx+xc-dx-x)>=5]
                if len(caps)<6:
                    raise ValueError(f"Too few error cap pixels: {panel}, {width}, {wave}.")
                low,high = np.percentile(caps,[5,95])
                row=y-dy+(low+high)/2
                measured.append(y_value(row,yaxis));marker_pixels.append(float(row))
                widths.append(abs(y_value(high,yaxis)-y_value(low,yaxis))/2)
                cap_check.append(abs(float(np.median(yy))-float((low+high)/2))*abs((yaxis[3]-yaxis[2])/(yaxis[1]-yaxis[0])))
                # Fit the continuous colored curve to strips on either side of the error bar.
                a=image[y-dy:y+dy+1,xc-28:xc+29];fy,fx=np.where(color_mask(a,line))
                both=(np.abs(fx-28)>=15)&(np.abs(fx-28)<=27)
                fx,fy=fx[both],fy[both]
                if not np.any(fx<28) or not np.any(fx>28):
                    raise ValueError(f"Solid FEM curve not found on both sides: {panel}, {width}, {wave}.")
                slope, intercept=np.polyfit(fx+xc-28-x, fy+y-dy,1)
                simulated.append(y_value(intercept,yaxis));line_pixels.append(float(intercept))
            out.setdefault(str(width),{})[panel]=dict(measured=measured,published_fem=simulated,
                native_marker_center_y=marker_pixels,native_curve_center_y=line_pixels,
                marker_vertical_halfspan=widths,independent_pixel_estimator_max_difference=max(cap_check))
    return out


def derivative_check(samples):
    def group(inds):
        slope,at_mid=np.polyfit(WAVES[inds]-1.55,np.asarray(samples)[inds],1)
        return float(at_mid-1.55*slope)
    return dict(full=group(np.arange(5)),leave_one_out=[group(np.delete(np.arange(5),i)) for i in range(5)])


def assess(image):
    rows=read_markers(image)
    table=json.loads(REFERENCE.read_bytes())["measurement"]
    for width,r in rows.items():
        source=next(s for s in table if float(s["bottom_nm"])==float(width))
        r["phase_derived_group"]=derivative_check(r["phase"]["measured"])
        r["table_at_1550"]={}
        for obs,key in [("phase","neff"),("group","ng")]:
            expected,err=source[key]
            v=r[obs]["measured"][2]
            pixel=abs(y_value(1,AXES[obs][1])-y_value(0,AXES[obs][1]))
            r["table_at_1550"][obs]=dict(figure=v,table=expected,table_halfwidth=err,axis_per_pixel=pixel,
                difference=v-expected,within_table_plus_one_pixel=abs(v-expected)<=err+pixel)
    correct={w:abs(r["group"]["measured"][2]-r["table_at_1550"]["group"]["table"]) for w,r in rows.items()}
    painted={"470":"805","606.7":"606.7","805":"470"}
    as_labeled={w:abs(rows[p]["group"]["measured"][2]-rows[w]["table_at_1550"]["group"]["table"]) for w,p in painted.items()}
    return dict(figure='Dwivedi et al., Figure 7 and Table I',pdf=REFERENCE.name,native_figure_rgb_sha256=RASTER_SHA,
                wavelengths_um=WAVES.tolist(),axes=AXES,series=rows,group_index_error_vs_table=dict(
                assigned_by_table=correct,assigned_by_printed_figure_labels=as_labeled),
                scope="Line values and marker centers are derived from the figure. Table I fixes guide identity at 1550 nm. Confidence levels are not inferred from raster thickness.")


if __name__=="__main__":
    from PIL import Image
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path,help="Original RGB image from the registered PDF page, without resizing")
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=assess(np.asarray(Image.open(args.image).convert("RGB")))
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
