/** D65 CIELAB ramps. Each scalar maps to the same RGB in the canvas and legend. */
export type FieldPalette='sequential'|'diverging'|'cyclic';
type RGB=[number,number,number];
const clamp=(x:number)=>Math.max(0,Math.min(1,x));
function srgb(labL:number,a:number,b:number):RGB {
  const fy=(labL+16)/116;
  const xyz=(t:number)=>t>6/29?t**3:3*(6/29)**2*(t-4/29);
  const x=.95047*xyz(fy+a/500),y=xyz(fy),z=1.08883*xyz(fy-b/200);
  const encode=(v:number)=>Math.round(255*clamp(v<=.0031308?12.92*v:1.055*Math.pow(v,1/2.4)-.055));
  return [encode(3.2404542*x-1.5371385*y-.4985314*z),
          encode(-.969266*x+1.8760108*y+.041556*z),
          encode(.0556434*x-.2040259*y+1.0572252*z)];
}
export function fieldColor(kind:FieldPalette,t:number):RGB {
  t=clamp(t);
  if(kind==='cyclic'){
    const angle=t*2*Math.PI;
    return srgb(63,32*Math.cos(angle),32*Math.sin(angle));
  }
  if(kind==='diverging'){
    const side=2*t-1,u=Math.abs(side);
    return side<0?srgb(94-59*u,0,-36*u):srgb(94-59*u,32*u,28*u);
  }
  return srgb(21+71*t,-4-10*Math.sin(Math.PI*t),-25+65*t);
}
export function paletteFor(quantity:string):FieldPalette{
  if(quantity.endsWith('_phase'))return 'cyclic';
  return quantity==='power_x'||quantity.endsWith('_real')||quantity.endsWith('_imag')?'diverging':'sequential';
}
export function fieldBounds(kind:FieldPalette,min:number|null,max:number|null,fixedMax?:number):[number,number]{
  if(kind==='cyclic')return [-Math.PI,Math.PI];
  const native=Math.max(Math.abs(min??0),Math.abs(max??0));
  const high=fixedMax??(native||1);
  if(kind==='diverging')return [-high,high];
  return [fixedMax===undefined&&min!==max?min??0:0,high];
}
