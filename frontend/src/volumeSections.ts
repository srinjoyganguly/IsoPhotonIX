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

export function paintCut(element:HTMLCanvasElement, values:number[][], material:boolean, min:number, max:number) {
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
      const amount=Math.max(-1,Math.min(1,value/(max||1)));
      const base=[19,28,41],colour=amount<0?[73,141,249]:[255,157,104];
      base.forEach((channel,i)=>{pixels.data[offset+i]=Math.round(channel+(colour[i]-channel)*Math.abs(amount));});
    }
    pixels.data[offset+3]=255;
  }
  context.putImageData(pixels,0,0);
}
