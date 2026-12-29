import { useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type RefObject } from 'react';
import type { GeometryDocument, GeometryKind, GeometryObject } from './geometryModel';
import './studioScene.css';

const shapes: Record<GeometryKind, string> = {
  box: 'M3 7l9-4 9 4v10l-9 4-9-4z M3 7l9 4 9-4 M12 11v10',
  cylinder: 'M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6',
  polygon: 'M3 9l6-6 10 3 2 9-8 6-9-3z M4 9l9 3 6-6 M13 12v9',
  ring: 'M3 12a9 7 0 1 0 18 0 9 7 0 1 0-18 0 M7 12a5 3 0 1 0 10 0 5 3 0 1 0-10 0',
};

function Icon({ path }: { path: string }) {
  return <svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d={path}/></svg>;
}

type Props = {
  scene: GeometryDocument;
  selectedId: string | null;
  families: Record<string,string>;
  searchRef: RefObject<HTMLInputElement | null>;
  onSelect: (id:string) => void;
  onVisibility: (object:GeometryObject) => void;
  previewIds?: ReadonlySet<string>;
};

export function StudioScene({ scene, selectedId, families, searchRef, onSelect, onVisibility, previewIds }: Props) {
  const [query,setQuery] = useState('');
  const [shape,setShape] = useState('');
  const [visibility,setVisibility] = useState('');
  const [expanded,setExpanded] = useState(false);
  const list = useRef<HTMLDivElement>(null);
  const id = useId();

  // Keep document order. Selection always refers to the original object id.
  const entries = useMemo(() => {
    const materials = new Map(scene.materials?.map(m => [m.id,m.name]));
    const parts = new Map(scene.components?.map((part,i) => [part.id, {
      label: (families[part.family] || part.family) + ' · ' + (i+1),
      terms: [part.family,...part.ports.map(p => p.name)].join(' '),
    }]));
    return scene.objects.map(object => {
      const {id,kind,name,component_id,material_id,refractive_index} = object;
      const material = material_id && materials.get(material_id);
      const part = component_id ? parts.get(component_id) : undefined;
      const terms = [name,id,kind,material,material_id,component_id,part?.label,part?.terms,refractive_index];
      return {object, material, group:part?.label, search:terms.join(' ').toLowerCase()};
    });
  }, [scene,families]);
  const words = query.toLowerCase().trim().split(/\s+/);
  const results = entries.filter(({object,search}) =>
    (!shape || shape===object.kind) &&
    (!visibility || (visibility==='shown')===object.visible) &&
    words.every(word => search.includes(word)));
  const filtered = !!(query || visibility || shape);
  const selectedIndex = results.findIndex(({object}) => selectedId===object.id);

  // Scroll only the list when the viewport, component picker or undo changes selection.
  useLayoutEffect(() => {
    const box = list.current;
    const row = box?.querySelector<HTMLElement>('.selected');
    if (box && row && box.clientHeight) {
      const b=box.getBoundingClientRect(), r=row.getBoundingClientRect();
      if (r.top < b.top) box.scrollTop += r.top - b.top;
      else if (r.bottom > b.bottom) box.scrollTop += r.bottom - b.bottom;
    }
  }, [selectedId,selectedIndex]);

  function clear() {
    setQuery('');
    setShape('');
    setVisibility('');
    searchRef.current?.focus();
  }
  function choose(index:number) {
    if (!results[index]) return;
    onSelect(results[index].object.id);
    list.current?.querySelectorAll<HTMLButtonElement>('.geo-object-select')[index]?.focus();
  }
  function keys(e:KeyboardEvent<HTMLElement>) {
    if (e.nativeEvent.isComposing || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    const target=e.target as HTMLElement;
    const key=e.key;
    if (key==='Escape' && (filtered || expanded)) {
      e.preventDefault();
      clear();
      setExpanded(false);
    } else if (target===searchRef.current && ['Enter','ArrowDown','ArrowUp'].includes(key)) {
      e.preventDefault();
      choose(key==='ArrowUp' ? results.length-1 : 0);
    } else if (target.matches('.geo-object-select') && ['ArrowDown','ArrowUp','Home','End'].includes(key)) {
      e.preventDefault();
      const i=Number(target.dataset.index);
      if (key==='ArrowUp' && i===0) searchRef.current?.focus();
      else choose(key==='Home' ? 0 : key==='End' ? results.length-1 : i+(key==='ArrowDown' ? 1 : -1));
    }
  }
  return <section className="studio-scene" aria-label="Scene explorer" onKeyDown={keys}>
    <div className="scene-query">
      <div className="scene-search">
        <Icon path="M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6"/>
        <input type="search" ref={searchRef} aria-label="Find solids" aria-keyshortcuts="/" autoComplete="off"
          placeholder="Find solids" title="Search by name, ID, shape, material, component, port or index"
          aria-describedby={id+'-hint'} aria-controls={id+'-list'}
          value={query} onChange={e => setQuery(e.currentTarget.value)}/>
        {!query && <kbd aria-hidden="true">/</kbd>}
      </div>
      <button type="button" className="scene-filter" aria-label="Filter solids" title="Shape and saved visibility"
        data-active={!!(shape || visibility)} aria-expanded={expanded} aria-controls={id+'-filters'}
        onClick={() => setExpanded(value => !value)}>
        <Icon path="M3 7h4m4 0h10 M3 17h10m4 0h4 M7 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0 M13 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0"/>
      </button>
    </div>
    <div className="scene-filters" hidden={!expanded} id={id+'-filters'}>
      <label>Shape<select value={shape} onChange={e=>setShape(e.target.value)}>
        <option value="">All shapes</option><option value="box">Box</option><option value="cylinder">Cylinder</option>
        <option value="ring">Ring</option><option value="polygon">Polygon</option>
      </select></label>
      <label>Saved visibility<select value={visibility} onChange={e=>setVisibility(e.target.value)}>
        <option value="">All solids</option><option value="shown">Visible</option><option value="hidden">Hidden</option>
      </select></label>
      <p id={id+'-hint'} className="scene-hint">Search by name, ID, shape, material, component, port or index. Enter selects the first match. ↑ ↓ move between solids.</p>
    </div>
    <div className="scene-count">
      <span role="status">{results.length} of {entries.length} solids</span>
      {filtered && <button type="button" onClick={clear}>Clear filters</button>}
    </div>
    {selectedId && selectedIndex<0 && <button type="button" className="scene-reveal" onClick={clear}>Reveal selection</button>}
    <div className="geo-object-list" ref={list} id={id+'-list'} role="list" aria-label="Geometry objects">
      {results.map(({object,material,group},i) => {
        const selected = selectedId===object.id;
        const action=(object.visible?'Hide ':'Show ')+object.name;
        return <div key={object.id} role="listitem" data-preview={previewIds?.has(object.id)}
          className={'geo-object-row'+(selected?' selected':'')}>
          <button type="button" className="geo-object-select" aria-pressed={selected} data-index={i}
            title={object.name+' · '+object.id} onClick={()=>onSelect(object.id)}>
            <Icon path={shapes[object.kind]}/>
            <span>{group && <small className="scene-part">{group}</small>}
              <strong>{object.name}</strong>
              <small>{object.kind} · n = {object.refractive_index}{material && ' · '+material}</small>
            </span>
          </button>
          <button type="button" className="geo-visibility" aria-label={action} disabled={!!previewIds}
            title={previewIds?'Restore the view to edit visibility':action+' in preview'} onClick={()=>onVisibility(object)}>
            <Icon path={'M2 12q10-15 20 0-10 15-20 0 M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0'+(object.visible?'':' M3 3l18 18')}/>
          </button>
        </div>;
      })}
    </div>
    {!entries.length ? <p className="geo-empty">Your scene is empty. Add a shape below.</p> :
      !results.length && <p className="geo-empty">No matching solids. Try a different name or clear the filters.</p>}
  </section>;
}
