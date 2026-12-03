export type SheetSource={x_um:number; component:'Ey'|'Ez'; amplitude:number; direction?:'+'|'-'; mode_band?:1|2};

export function GuideSheetControls({source,initialX,directed,onChange}:{
  source:SheetSource|undefined;initialX:number;directed:boolean;onChange:(source:SheetSource|undefined)=>void;
}){
  return <fieldset><legend>Sheet launch</legend>
    <label><input type="checkbox" checked={source!==undefined} onChange={e=>onChange(e.target.checked?
      {x_um:initialX,component:'Ey',amplitude:1}:undefined)}/>Edit sheet source</label>
    {source&&<>
      <div className="field-grid">
        <label>Sheet X (µm)<input type="number" step="any" required value={Number.isFinite(source.x_um)?source.x_um:''}
          onChange={e=>onChange({...source,x_um:e.target.valueAsNumber})}/></label>
        {(directed||source.mode_band)&&<label>Launch profile<select value={source.mode_band??'uniform'} onChange={e=>{
          const value=e.target.value;
          onChange({...source,mode_band:value==='uniform'?undefined:Number(value) as 1|2,component:value==='uniform'?source.component:'Ey'});
        }}><option value="uniform">Uniform field</option><option disabled={!directed} value="1">Even quasi-TE mode</option><option disabled={!directed} value="2">Odd quasi-TE mode</option></select></label>}
        {!source.mode_band&&<label>Sheet polarization<select value={source.component}
          onChange={e=>onChange({...source,component:e.target.value as SheetSource['component']})}>
          <option>Ey</option><option>Ez</option></select></label>}
        <label>Signed sheet amplitude<input type="number" step="any" min="-10" max="10" required
          value={Number.isFinite(source.amplitude)?source.amplitude:''}
          onChange={e=>onChange({...source,amplitude:e.target.valueAsNumber})}/></label>
        {directed&&<label>Plane direction<select value={source.direction??'+'}
          onChange={e=>onChange({...source,direction:e.target.value as SheetSource['direction']})}>
          <option value="+">+X</option><option value="-">−X</option></select></label>}
      </div>
      <p>{directed?'FDTDX directs the E/H plane along the selected X direction.':'The Meep electric-current sheet radiates toward both X faces.'}</p>
    </>}
  </fieldset>;
}

export function SheetReceiverControls({positions,onChange,enabled,bands,setBands,windowCycles,setWindowCycles}:{
  positions:number[];onChange:(v:number[])=>void;enabled:boolean;bands:1|2;setBands:(v:1|2)=>void;windowCycles:number|undefined;setWindowCycles:(v:number|undefined)=>void;
}){
  if(!enabled&&!positions.length)return null;
  return <fieldset><legend>Modal receivers</legend>
    {positions.length>0&&enabled&&<label>Receiver modes<select value={bands} onChange={e=>setBands(Number(e.target.value) as 1|2)}>
      <option value="1">Fundamental quasi-TE</option><option value="2">Even and odd quasi-TE</option></select></label>}
    {positions.length>0&&enabled&&<><label>Receive interval<select value={windowCycles===undefined?'full':'end'}
      onChange={e=>setWindowCycles(e.target.value==='end'?10:undefined)}><option value="full">Entire recorded run</option>
      <option value="end">Final optical cycles</option></select></label>
      {windowCycles!==undefined&&<label>Final optical cycles<input type="number" min="2" max="24" step="1" required
        value={Number.isFinite(windowCycles)?windowCycles:''} onChange={e=>setWindowCycles(e.target.valueAsNumber)}/></label>}</>}
    {positions.map((x,i)=><div className="field-grid" key={i}>
      <label>Modal receiver {i+1} X (µm)<input type="number" step="any" required
        value={Number.isFinite(x)?x:''} onChange={e=>onChange(positions.map((a,j)=>i===j?e.target.valueAsNumber:a))}/></label>
      <button type="button" className="studio-action" onClick={()=>onChange(positions.filter((_,j)=>i!==j))}>Remove modal receiver {i+1}</button>
    </div>)}
    {enabled&&positions.length<4&&<button type="button" className="studio-action"
      onClick={()=>onChange([...positions,[-1,-.5,.5,1].find(x=>!positions.includes(x))??0])}>Add modal receiver</button>}
    {positions.length>0&&<p>{enabled?'Each plane measures the selected signed forward and backward amplitudes at its sampled X coordinate.':'Select FDTDX for these receivers or remove them to use the Meep sheet.'}</p>}
  </fieldset>;
}
