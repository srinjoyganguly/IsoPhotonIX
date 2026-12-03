export type SheetSource={x_um:number; component:'Ey'|'Ez'; amplitude:number; direction?:'+'|'-'};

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
        <label>Sheet polarization<select value={source.component}
          onChange={e=>onChange({...source,component:e.target.value as SheetSource['component']})}>
          <option>Ey</option><option>Ez</option></select></label>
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
