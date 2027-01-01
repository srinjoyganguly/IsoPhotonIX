import test from 'node:test';
import assert from 'node:assert/strict';
import {nearestSample,centreSample,entryValue,validateSlice,validateAxes,inspectCuts,cutsCsv,paintCut,separation,halfTone,rulerProfile,rulerCsv} from './src/volumeSections.ts';

const volume={shape:[2,3,4],x_um:[-.7,-.2,0,.2],y_um:[1,2,3],z_um:[4,5]};
const p={x:2,y:0,z:1};
function model(plane,n,i){
  const [u,v]=plane;
  const rows=(fn)=>volume[v+'_um'].map((_,j)=>volume[u+'_um'].map((_,k)=>{
    const {x,y,z}={[n]:i,[u]:k,[v]:j};
    return fn(100*z+10*y+x);
  }));
  return {plane,component:'Ez',u_axis:u,v_axis:v,normal_axis:n,index:i,
    u_um:volume[u+'_um'],v_um:volume[v+'_um'],coordinate_um:volume[n+'_um'][i],
    field:rows(x=>x-102),epsilon:rows(x=>1+x)};
}
test('two-point differences use physical coordinates, never pixel spacings',()=>{
  const v={...volume,metadata:{actual_device:'cpu',actual_duration_fs:2.3}};
  const start={p,sample:[-.5,1],component:'Ey',run:'same'};
  const end={...start,p:{x:1,y:2,z:0},sample:[.75,4]};
  const ab=separation(v,start,end);
  assert.deepEqual(ab.B_minus_A,{xyz_um:[-.2,2,-1],field_au:1.25,epsilon_r:3});
  assert.equal(ab.distance_um,Math.hypot(.2,2,1));
  assert.equal(ab.snapshot_fs,2.3);
  assert.equal(separation(v,end,start).distance_um,ab.distance_um);
  assert.equal(separation(v,end,end).distance_um,0);
  for (const invalid of [{component:'Ez'},{run:'other'},{p:{...p,x:-1}},{sample:[.1,NaN]}])
    assert.throws(()=>separation(v,start,{...end,...invalid}));
});
const cuts={xy:model('xy','z',1),xz:model('xz','y',0),yz:model('yz','x',2)};
test('the probe follows stored coordinates with lower-midpoint tie breaking',()=>{
  assert.equal(nearestSample(volume.x_um,'-1e-1'),1);
  assert.equal(nearestSample(volume.x_um,'+0.101'),3);
  assert.equal(nearestSample(volume.x_um,'-0.700'),0);
  for(const value of ['0.21','0xab','-0.70001','1.2.2',' ','NaN','1e999','±0'])
    assert.equal(nearestSample(volume.x_um,value),null);
});
test('nominal midpoints, origin and centre agree despite roundoff on the 40 cells/µm starter',()=>{
  const x=Array.from({length:320},(_,i)=>(i+.5)/40-4);
  assert.equal(x[159],-.012500000000000178);
  assert.equal(x[160],.012500000000000178);
  x[160]=.012499999999999734;
  for(let i=1;i<320;i++){
    const midpoint=(i-160)/40;
    assert.equal(nearestSample(x,String(midpoint)),i-1);
    assert.equal(nearestSample(x,String(midpoint+1e-12)),i);
  }
  assert.equal(centreSample(x),159);
  assert.equal(centreSample([1,1.5,4,7]),2);
  assert.equal(centreSample([-.5,0,.5]),1);
  assert.equal(entryValue(x,159),'-0.0125');
  const tight=[.0125,.0125000000000006,.012500000000001];
  for(const grid of [x,tight,[-.03749999999999987,0,.06666666666666]])
    for(let i=0;i<grid.length;i++)assert.equal(nearestSample(grid,entryValue(grid,i)),i);
});
test('nonsquare sections agree along all three full lines including the common sample',()=>{
  validateAxes(volume);
  assert.deepEqual(inspectCuts(volume,cuts,p,'Ez'),[0,103]);
  const rows=cutsCsv(volume,cuts,p).trim().split('\r\n');
  assert.deepEqual(rows,[
    'line,x_um,y_um,z_um,Ez_au,epsilon_r',
    'x,-0.7,1,5,-2,101','x,-0.2,1,5,-1,102','x,0,1,5,0,103','x,0.2,1,5,1,104',
    'y,0,1,5,0,103','y,0,2,5,10,113','y,0,3,5,20,123',
    'z,0,1,4,-100,3','z,0,1,5,0,103',
  ]);
});
test('wrong plane, physical axis, slice, component, shape or nonfinite data fail closed',()=>{
  for (const bad of [{shape:[4,3,2]},{z_um:[5,4]},{y_um:[1,2,2]},{z_um:[4,NaN]}])
    assert.throws(()=>validateAxes({...volume,...bad}));
  for (const bad of [{plane:'xy'},{normal_axis:'y'},{v_axis:'x'},{index:1},{component:'Ey'},
    {coordinate_um:.3},{u_um:[1,2,2.9]},{epsilon:[[1]]},{field:[[1,2,3],[4,5,Infinity]]}])
    assert.throws(()=>validateSlice(volume,{...cuts.yz,...bad},'yz',2,'Ez'));
});
test('field or material mismatch away from the common point blocks export',()=>{
  for(const [plane,j,k] of [['xy',0,3],['xz',0,2],['yz',1,1]])for(const key of ['field','epsilon']){
    const copy=structuredClone(cuts);
    copy[plane][key][j][k]+=.1;
    assert.throws(()=>cutsCsv(volume,copy,p),/disagree/);
  }
});
test('raw canvas uses increasing vertical coordinates upwards and signed full-volume colours',()=>{
  let pixels;
  const el={getContext:()=>({createImageData:(nx,ny)=>({data:new Uint8ClampedArray(nx*ny*4)}),
    putImageData:({data})=>pixels=[...data]})};
  paintCut(el,[[-1,0],[1,.5]],false,-1,1);
  assert.deepEqual(pixels,[255,157,104,255,137,93,73,255,73,141,249,255,19,28,41,255]);
  paintCut(el,[[1],[4]],true,1,4);
  assert.deepEqual(pixels,[89,219,197,255,22,37,54,255]);
});

test('nonlinear colour scale keeps zero and both extrema, with calibrated half intensities',()=>{
  let pixels;
  const el={getContext:()=>({createImageData:(nx,ny)=>({data:new Uint8ClampedArray(nx*ny*4)}),
    putImageData:({data})=>pixels=[...data]})};
  for(const strength of [0,10,100]){
    const half=halfTone(5,strength);
    assert.ok(Math.abs(half - 5/Math.sqrt(2*(1+Math.hypot(1,strength)))) < 1e-14);
    paintCut(el,[[-5,-half,0,half,5]],false,-5,5,strength);
    const target=[73,141,249,255,46,85,145,255,19,28,41,255,137,93,73,255,255,157,104,255];
    pixels.forEach((v,i)=>assert.ok(Math.abs(v-target[i])<=1));
    paintCut(el,[[1],[4]],true,1,4,strength);
    assert.deepEqual(pixels,[89,219,197,255,22,37,54,255]);
    paintCut(el,[[0]],false,0,0,strength);
    assert.deepEqual(pixels,[19,28,41,255]);
  }
});

test('diagonal interpolation on an irregular mesh is exact on a bilinear field in physical coordinates',()=>{
  const f=(x,y)=>2*x-3*y+5*x*y;
  const grid=cuts.xy.v_um.map(y=>cuts.xy.u_um.map(x=>f(x,y)));
  const s={...cuts.xy,field:grid};
  const a={x:0,y:2}, b={x:3,y:0};
  for(const [start,end] of [[a,b],[b,a],[a,{x:0,y:0}],[b,{x:0,y:0}]]){
    const rows=rulerProfile(s,start,end);
    const x0=s.u_um[start.x], y0=s.v_um[start.y];
    assert.equal(rows[0].field,grid[start.y][start.x]);
    assert.equal(rows.at(-1).field,grid[end.y][end.x]);
    for(const [i,r] of rows.entries()){
      assert.ok(Math.abs(r.distance-Math.hypot(r.u-x0,r.v-y0))<1e-14);
      assert.ok(Math.abs(r.field-f(r.u,r.v))<1e-14);
      if(i) assert.ok(r.distance>rows[i-1].distance);
    }
  }
  assert.deepEqual(rulerProfile(s,a,a),[]);
  assert.throws(()=>rulerCsv(s,[]));
  assert.throws(()=>rulerProfile(s,a,{x:1.2,y:0}));
});
test('ruler endpoints, interpolated columns and coordinate order in every normal plane',()=>{
  for(const s of Object.values(cuts)){
    const rows=rulerProfile(s,{x:0,y:0},{x:1,y:1});
    assert.equal(rows.length,3);
    const csv=rulerCsv(s,rows).trim().split('\r\n');
    assert.equal(csv[0],'distance_um,x_um,y_um,z_um,Ez_au_bilinear,epsilon_r_bilinear');
    assert.deepEqual(csv[1].split(',').slice(1,4).map(Number),
      ['x','y','z'].map(k=>k===s.normal_axis?s.coordinate_um:volume[k+'_um'][0]));
    for(const k of ['field','epsilon']){
      const corners=s[k].slice(0,2).flatMap(row=>row.slice(0,2));
      assert.ok(Math.abs(rows[1][k]-corners.reduce((a,b)=>a+b)/4)<1e-12);
    }
  }
});

test('coincident corners on offset guide axes produce one distance per crossing',()=>{
  for(const resolution of [16,20,40,52]){
    const grid=span=>Array.from({length:span*resolution},(_,i)=>(i+.5)/resolution-span/2);
    const x=grid(8), y=grid(4), field=y.map(()=>x);
    const s={u_um:x,v_um:y,field,epsilon:field};
    const p=k=>({x:x.length/2+k,y:y.length/2+k});
    for(const sign of [-1,1]){
      const rows=rulerProfile(s,p(-20*sign),p(20*sign));
      assert.equal(rows.length,81);
      for(let i=1;i<rows.length;i++){
        const delta=rows[i].distance-rows[i-1].distance;
        assert.ok(Math.abs(delta-Math.SQRT1_2/resolution)<1e-13);
      }
    }
  }
});
