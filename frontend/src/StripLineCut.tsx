import {useEffect,useState} from 'react';
type Cut={axis:'y'|'z';fixed_axis:string;sampled_um:number;coordinate_um:number[];values:(number|null)[];
  quantity:string;unit:string;phase_support:unknown;mode_qualified:boolean};
const show=(n:number)=>Number(n.toPrecision(6)).toString();
function Profile({cut}:{cut:Cut}){
  const x=cut.coordinate_um,valid=cut.values.filter((v):v is number=>v!==null);
  if(!valid.length)return <p role="status">Phase is unresolved along this entire cut.</p>;
  const lo=cut.phase_support?-Math.PI:Math.min(...valid),hi=cut.phase_support?Math.PI:Math.max(...valid);
  let path='',previous:number|null=null;
  for(let i=0;i<x.length;i++){
    const value=cut.values[i];
    if(value===null){previous=null;continue;}
    const horizontal=(x[i]-x[0])/(x[x.length-1]-x[0])*400;
    const vertical=hi===lo?58:(hi-value)/(hi-lo)*114+1;
    const fresh=previous===null||Boolean(cut.phase_support&&Math.abs(value-previous)>Math.PI);
    path+=(fresh?'M':'L')+horizontal.toFixed(2)+' '+vertical.toFixed(2);
    previous=value;
  }
  return <div className="strip-cut-chart"><svg viewBox="0 0 400 116" role="img"
      aria-label={'Native '+cut.quantity+' along '+cut.axis+' at '+cut.fixed_axis+' '+show(cut.sampled_um)+' micrometres'}>
    <path d={path} fill="none" stroke="currentColor" strokeWidth="1.6" vectorEffect="non-scaling-stroke"/>
  </svg><p>{cut.axis} {show(x[0])} to {show(x[x.length-1])} µm · vertical scale {show(lo)} to {show(hi)} {cut.unit}</p></div>;
}
export function StripLineCut({job,quantity,y,z}:{job:string;quantity:string;y:number;z:number}){
  const [opened,setOpened]=useState(false),[axis,setAxis]=useState<'y'|'z'>('y');
  const [reply,setReply]=useState<{url:string;value:Cut}>(),[failure,setFailure]=useState<{url:string;text:string}>();
  const at=axis==='y'?z:y;
  const url='/api/jobs/'+job+'/strip-mode/cut?'+new URLSearchParams({quantity,axis,at_um:String(at)}).toString();
  useEffect(()=>{
    if(!opened)return;
    const abort=new AbortController();
    const timer=setTimeout(async()=>{
      try{
        const response=await fetch(url,{signal:abort.signal});
        if(!response.ok){const body=await response.json();throw Error(body.detail||'Could not read the native field.');}
        const value=await response.json() as Cut;if(!abort.signal.aborted){setReply({url,value});setFailure(undefined);}
      }catch(e){if(!abort.signal.aborted)setFailure({url,text:e instanceof Error?e.message:String(e)});}
    },150);
    return()=>{clearTimeout(timer);abort.abort();};
  },[opened,url]);
  const cut=reply?.url===url?reply.value:undefined;
  return <details className="strip-native-cut" onToggle={e=>setOpened(e.currentTarget.open)}>
    <summary>Inspect a full-resolution line cut</summary>
    {opened&&<><label>Line-cut axis<select value={axis} onChange={e=>setAxis(e.target.value==='z'?'z':'y')}>
      <option value="y">Along y at the selected z</option><option value="z">Along z at the selected y</option></select></label>
    {failure?.url===url?<p role="alert">{failure.text}</p>:cut?<><Profile cut={cut}/>
      <p>{cut.coordinate_um.length} native samples · fixed {cut.fixed_axis} = {show(cut.sampled_um)} µm.</p>
      <a href={url+'&format=csv'} download>Download native line CSV</a></>:<p role="status">Reading the native samples…</p>}</>}
  </details>;
}
