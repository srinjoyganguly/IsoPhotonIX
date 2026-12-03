import type {PowerTrace} from './ResonanceAction';
export type Crossing={indices:[number,number];bracket_um:[number,number];wavelength_um:number};
export type Feature={
  index:number;wavelength_um:number;power:number;center_neighbors_um:[number,number];plateau_um:[number,number];
  prominence:number|null;qualified_q:number|null;flags:string[];
  width:null|{level:number;left:Crossing;right:Crossing;wavelength_nm:number;bracket_width_nm:[number,number];
    frequency_thz:number;spacings:number;max_spacing_nm:number;q_estimate:number};
};
export function ResonancePlot({trace,feature}:{trace:PowerTrace;feature?:Feature}){
  const x=trace.wavelength_um!, p=trace.power;
  const left=x[0],right=x.at(-1)!;
  const eligible=p.filter((v,i):v is number=>v!==null&&trace.valid_bin?.[i]!==false);
  const low=Math.min(0,...eligible),high=Math.max(.01,...eligible);
  const fx=(value:number)=>52+490*(value-left)/(right-left);
  const fy=(value:number)=>154-134*(value-low)/(high-low);
  let active=false;
  const path=p.map((value,i)=>{
    if(value===null||trace.valid_bin?.[i]===false){active=false;return '';}
    const move=active?'L':'M';active=true;return move+fx(x[i])+' '+fy(value);
  }).join(' ');
  const width=feature?.width;
  return <svg viewBox="0 0 570 193" className="resonance-plot" role="img" aria-label="Normalized measured power, sampled extremum and half-prominence crossing brackets">
    <path d="M52 15V154H542" stroke="#5a7383" fill="none"/>
    <path d={path} stroke="#6edabb" strokeWidth="1.8" fill="none"/>
    {x.length<=80&&p.map((value,i)=>value!==null&&trace.valid_bin?.[i]!==false&&<circle key={i} cx={fx(x[i])} cy={fy(value)} r="2.5" fill={trace.valid_bin?.[i]===true?'#9ae7ce':'#a5b4cc'}/>)}
    {trace.valid_bin?.map((v,i)=>v===false&&<path key={i} d={'M'+fx(x[i])+' 148v6'} stroke="#ffaf78"/>)}
    {width&&<g stroke="#ffc47f" fill="#ffc47f"><line strokeDasharray="4 3" x1={fx(width.left.wavelength_um)} x2={fx(width.right.wavelength_um)} y1={fy(width.level)} y2={fy(width.level)}/>{[width.left,width.right].map((side,i)=><g key={i}><line strokeWidth="4" x1={fx(side.bracket_um[0])} x2={fx(side.bracket_um[1])} y1={fy(width.level)} y2={fy(width.level)}/><circle cx={fx(side.wavelength_um)} cy={fy(width.level)} r="2.8"/></g>)}</g>}
    {feature&&<circle cx={fx(feature.wavelength_um)} cy={fy(feature.power)} r="4.7" fill="#e4c7ff" stroke="#30233a"/>}
    <g fill="#bbccd5" fontSize="11"><text x="48" y="23" textAnchor="end">{high.toPrecision(3)}</text><text x="48" y="156" textAnchor="end">0</text><text x="52" y="177">{(left*1000).toFixed(2)}</text><text x="296" y="188" textAnchor="middle">Vacuum wavelength (nm)</text><text x="542" y="177" textAnchor="end">{(right*1000).toFixed(2)}</text></g>
  </svg>;
}
