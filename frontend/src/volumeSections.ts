import type {Slice, Volume} from './Study3DPanel';

export const planes = ['xy','xz','yz'] as const;
export const axes = ['x','y','z'] as const;
type Plane = typeof planes[number];
type Axis = typeof axes[number];
export type Indices = Record<Axis,number>;
export type Cuts = Record<Plane,Slice>;
export const order:Record<Plane,readonly [Axis,Axis,Axis]> = {
  xy:['x','y','z'], xz:['x','z','y'], yz:['y','z','x'],
};
export const coordinates = (volume:Volume,a:Axis) => volume[`${a}_um` as const];

export function validateAxes(v:Volume) {
  if (v.shape.length!==3 || !axes.every((a,i)=>{
    const grid=coordinates(v,a);
    return grid.length===v.shape[2-i] && grid.length>=2 &&
      grid.every((x,j)=>Number.isFinite(x) && (!j || x>grid[j-1]));
  })) throw Error('The saved coordinates do not match the volume grid.');
  return v;
}

export function validateSlice(v:Volume, data:Slice, plane:Plane, index:number, component:string){
  const [u,w,n]=order[plane];
  const equal=(values:number[],a:Axis)=>{
    const grid=coordinates(v,a);
    return grid.length===values.length && values.every((x,i)=>x===grid[i]);
  };
  if (data.plane!==plane || data.index!==index || data.component!==component ||
      data.normal_axis!==n || data.u_axis!==u || data.v_axis!==w ||
      data.coordinate_um!==coordinates(v,n)[index] || !equal(data.u_um,u) || !equal(data.v_um,w) ||
      ![data.field,data.epsilon].every(grid=>grid.length===data.v_um.length &&
        grid.every(row=>row.length===data.u_um.length && row.every(Number.isFinite)))){
    throw Error('Stored slice does not match the requested plane, component, or coordinates.');
  }
  return data;
}

export function nearestSample(grid:number[],text:string) {
  const value=Number(text);
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(text.trim()) ||
      !Number.isFinite(value) || value<grid[0] || value>grid.at(-1)!) return null;
  // A physical midpoint belongs to the smaller coordinate. No interpolation.
  const high=grid.findIndex(x=>x>=value);
  if (!high || value===grid[high]) return high;
  const spacing=grid[high]-grid[high-1];
  // Subtracting the grid origin can perturb even the midpoint at zero.
  // Bound roundoff by both the coordinate scale and the local sample spacing.
  const noise=4*Number.EPSILON*Math.max(1,Math.abs(grid[0]),Math.abs(grid.at(-1)!));
  const middle=grid[high-1]/2+grid[high]/2;
  return value-middle <= Math.min(noise,spacing*1e-9) ? high-1 : high;
}

export function centreSample(grid:number[]) {
  return nearestSample(grid,String(grid[0]/2+grid.at(-1)!/2))!;
}

export function entryValue(grid:number[],index:number) {
  // Only shorten a coordinate if submitting it still selects the exact sample.
  const exact=grid[index];
  const short=String(Number(exact.toPrecision(12)));
  return nearestSample(grid,short)===index ? short : String(exact);
}

function line(cuts:Cuts,p:Indices,a:Axis,i:number) {
  const point={...p};
  point[a]=i;
  const {x,y,z}=point;
  const first=a==='z' ? [cuts.xz,z,x] as const : [cuts.xy,y,x] as const;
  const second=a==='x' ? [cuts.xz,z,x] as const : [cuts.yz,z,y] as const;
  const [s,j,k]=first, [t,l,m]=second;
  const field=s.field[j][k], eps=s.epsilon[j][k];
  if (field!==t.field[l][m] || eps!==t.epsilon[l][m]) throw Error('Stored sections disagree along their intersection.');
  return [field,eps];
}

export function inspectCuts(v:Volume,cuts:Cuts,p:Indices,component:string) {
  for (const plane of planes) validateSlice(v,cuts[plane],plane,p[order[plane][2]],component);
  for (const a of axes) coordinates(v,a).forEach((_,i)=>line(cuts,p,a,i));
  return line(cuts,p,'x',p.x);
}

export type Probe={p:Indices;sample:number[];component:Slice['component'];run:string};

/** Two actual samples in the same snapshot, including non-uniform axes. */
export function separation(v:Volume,a:Probe,b:Probe){
  if(a.component!==b.component || a.run!==b.run)throw Error('Choose two samples in one run and component.');
  function point({p,sample}:Probe){
    const position=axes.map(k=>coordinates(v,k)[p[k]]);
    if(!axes.every(k=>Number.isInteger(p[k])) || sample.length!==2 ||
       ![...position,...sample].every(Number.isFinite))throw Error('Expected two finite, saved samples.');
    return {index:p,xyz_um:position,field_au:sample[0],epsilon_r:sample[1]};
  }
  const A=point(a), B=point(b);
  const xyz_um=B.xyz_um.map((x,i)=>x-A.xyz_um[i]);
  const delta={xyz_um,field_au:B.field_au-A.field_au,epsilon_r:B.epsilon_r-A.epsilon_r};
  const time=v.metadata.actual_duration_fs??v.metadata.simulated_time_fs;
  return {schema:'isophotonix-two-probes-v1',run:a.run,component:a.component,device:v.metadata.actual_device??null,
    snapshot_fs:typeof time==='number'?time:null,A,B,B_minus_A:delta,distance_um:Math.hypot(...xyz_um)};
}

export function cutsCsv(v:Volume,cuts:Cuts,p:Indices) {
  const component=cuts.xy.component;
  inspectCuts(v,cuts,p,component);
  const rows=[`line,x_um,y_um,z_um,${component}_au,epsilon_r`];
  for (const a of axes) coordinates(v,a).forEach((_,i)=>{
    const pos=axes.map(b=>coordinates(v,b)[a===b?i:p[b]]);
    const cols=[...pos,...line(cuts,p,a,i)].map(x=>Object.is(x,-0)?'-0':String(x));
    rows.push([a,...cols].join(','));
  });
  return rows.join('\r\n')+'\r\n';
}

export function rangeOf(grids:number[][][]) {
  let min=Infinity,max=-Infinity;
  for(const grid of grids) for(const row of grid) for(const a of row){min=Math.min(min,a);max=Math.max(max,a);}
  return {min,max};
}

// Invert the transfer function at either halfway point between black and full colour.
export function halfTone(peak:number, strength:number) {
  return strength ? peak * (Math.sinh(Math.asinh(strength)/2)/strength) : peak/2;
}

export function paintCut(element:HTMLCanvasElement, values:number[][], material:boolean, min:number, max:number, strength=0) {
  const normalizer = strength ? Math.asinh(strength) : 1;
  const nx=values[0].length, ny=values.length;
  element.width=nx; element.height=ny;
  const context=element.getContext('2d');
  if (!context) return;
  const pixels=context.createImageData(nx,ny);
  for(let y=0;y<ny;y++) for(let x=0;x<nx;x++){
    const offset=((ny-y-1)*nx+x)*4,value=values[y][x];
    if(material){
      const t=(value-min)/(max-min||1);
      pixels.data[offset]=22+67*t; pixels.data[offset+1]=37+182*t; pixels.data[offset+2]=54+143*t;
    }else{
      const signed=Math.max(-1,Math.min(1,value/(max||1)));
      const amount=strength ? Math.asinh(strength*signed)/normalizer : signed;
      const base=[19,28,41],colour=amount<0?[73,141,249]:[255,157,104];
      base.forEach((channel,i)=>{pixels.data[offset+i]=Math.round(channel+(colour[i]-channel)*Math.abs(amount));});
    }
    pixels.data[offset+3]=255;
  }
  context.putImageData(pixels,0,0);
}

type Pixel = {x:number; y:number};

// A straight line in µm can bend on the index-based display if a grid is nonuniform.
// Use the same physical path for the overlay, the profile and the CSV.
export function rulerProfile(s:Slice, a:Pixel, b:Pixel) {
  const {u_um:xs,v_um:ys}=s;
  for (const p of [a,b]) {
    if (!Number.isInteger(p.x) || !Number.isInteger(p.y) ||
        !Number.isFinite(xs[p.x]) || !Number.isFinite(ys[p.y])) throw Error('Choose two saved samples.');
  }
  if (a.x===b.x && a.y===b.y) return [];
  const x0=xs[a.x], y0=ys[a.y], x1=xs[b.x], y1=ys[b.y];
  const length=Math.hypot(x1-x0,y1-y0);
  const stops=[0,1];
  let roundoff=0, step=1;
  function crossings(grid:number[],i:number,j:number) {
    if(i===j) return;
    const span=grid[j]-grid[i];
    roundoff+=8*Number.EPSILON*Math.max(1,Math.abs(grid[i]),Math.abs(grid[j]))/Math.abs(span);
    for(let k=Math.min(i,j)+1;k<=Math.max(i,j);k++) {
      step=Math.min(step,(grid[k]-grid[k-1])/Math.abs(span));
      if(k<Math.max(i,j)) stops.push((grid[k]-grid[i])/span);
    }
  }
  crossings(xs,a.x,b.x);
  crossings(ys,a.y,b.y);
  stops.sort((l,r)=>l-r);
  // Keep one crossing at coincident grid lines. Include the centre of each
  // interval because the bilinear field along a diagonal is quadratic.
  // Different axis origins can split one corner by a few ulps. Limit
  // coalescing to a billionth of the smallest projected sample spacing.
  const tolerance=Math.min(roundoff,step*1e-9);
  const at=[0];
  for(const t of stops) {
    const last=at.at(-1)!;
    if(t-last<=tolerance) continue;
    const mid=(last+t)/2;
    if(mid>last && mid<t) at.push(mid);
    at.push(t);
  }
  function cell(grid:number[],value:number) {
    let low=0, high=grid.length-1;
    while(high-low>1) {
      const m=Math.floor((low+high)/2);
      if(grid[m]<=value) low=m;
      else high=m;
    }
    const weight=Math.min(1,Math.max(0,(value-grid[low])/(grid[high]-grid[low])));
    return {low,weight};
  }
  function mix(left:number,right:number,t:number) {
    if (t===0 || Object.is(left,right)) return left;
    return t===1 ? right : (1-t)*left+t*right;
  }
  // Retain the exact endpoints even if adjacent distances round to one value.
  const distinct=at.filter((t,k)=>!k || t===1 ||
    (t*length>at[k-1]*length && t*length<length));
  return distinct.map(t=>{
    const u=mix(x0,x1,t), v=mix(y0,y1,t);
    const {low:i,weight:f}=cell(xs,u), {low:j,weight:g}=cell(ys,v);
    function sample(grid:number[][]) {
      const row=(r:number)=>mix(grid[r][i],grid[r][i+1],f);
      return mix(row(j),row(j+1),g);
    }
    return {x:i+f, y:j+g, u, v, distance:t*length, field:sample(s.field), epsilon:sample(s.epsilon)};
  });
}

export function rulerCsv(s:Slice, rows:ReturnType<typeof rulerProfile>) {
  if (rows.length<2) throw Error('Move the probe away from the ruler start.');
  const lines=[`distance_um,x_um,y_um,z_um,${s.component}_au_bilinear,epsilon_r_bilinear`];
  for(const row of rows) {
    const point={[s.u_axis]:row.u,[s.v_axis]:row.v,[s.normal_axis]:s.coordinate_um};
    lines.push([row.distance,point.x,point.y,point.z,row.field,row.epsilon]
      .map(value=>Object.is(value,-0)?'-0':String(value)).join(','));
  }
  return lines.join('\r\n')+'\r\n';
}
