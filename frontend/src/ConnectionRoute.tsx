import { useRef, useState } from 'react';
import { request } from './api';
import { connectedPorts, geometryBounds, validateGeometryDocument, type CircuitConnection, type ComponentInstance, type GeometryDocument, type LayoutPort } from './geometryModel';
import { geometryFootprint } from './PlanSketch';
import './connectionRoute.css';

type RouteMetrics = {
  family: 'strip' | 's_bend';
  length_um: number;
  forward_span_um: number;
  signed_offset_um: number;
  min_radius_um: number | null;
  requested_min_radius_um: number;
  material_id: string;
  width_um: number;
  height_um: number;
};
type Generated = { geometry: GeometryDocument; component: ComponentInstance; connections: CircuitConnection[]; metrics: RouteMetrics };
type Props = {
  scene: GeometryDocument;
  edge: CircuitConnection;
  onInsert: (geometry: GeometryDocument, message: string, selectedId: string | null, fit: boolean) => boolean;
};

function microns(value: number) {
  return Number(value.toPrecision(6)) + ' µm';
}

function RouteFootprint({ route }: { route: Generated }) {
  const solids = route.geometry.objects;
  const memberIds = new Set(route.component.object_ids);
  const bounds = solids.filter(s => memberIds.has(s.id)).map(geometryBounds);
  const left = Math.min(...bounds.map(b => b.min.x));
  const right = Math.max(...bounds.map(b => b.max.x));
  const low = Math.min(...bounds.map(b => b.min.y));
  const high = Math.max(...bounds.map(b => b.max.y));
  const pad = Math.max((right-left)*.12, (high-low)*.12, route.metrics.width_um*1.5);
  const width = right-left+2*pad, height = high-low+2*pad;
  const z = route.component.ports[0].z;
  // Visibility is an editor preference. Hidden solids still enter the physical obstacle check.
  const section = solids.filter(s => Math.abs(s.position.z-z)<s.size.z/2);
  function joint(port: LayoutPort) {
    return <circle className="route-joint" key={port.name} cx={port.x} cy={port.y} r={route.metrics.width_um*.27}>
      <title>{port.name} port at ({microns(port.x)}, {microns(port.y)})</title>
    </circle>;
  }
  return <figure className="route-figure">
    <svg viewBox={[left-pad,-high-pad,width,height].join(' ')} role="img" aria-label="XY cross-section of the proposed waveguide and its two terminal faces">
      <g transform="scale(1 -1)">
        {section.map(s => <g key={s.id} data-route-solid={memberIds.has(s.id) ? 'candidate' : 'existing'}
          transform={'translate('+s.position.x+' '+s.position.y+') rotate('+s.rotation_deg+')'}>
          <title>{s.name}</title>{geometryFootprint(s)}
        </g>)}
        {route.component.ports.map(joint)}
      </g>
    </svg>
    <figcaption><span><i className="route-swatch candidate"/>Proposed guide</span><span><i className="route-swatch existing"/>Existing solids</span>
      <span>XY slice · z = {microns(z)}</span></figcaption>
  </figure>;
}

export function ConnectionRoute({scene, edge, onInsert}: Props) {
  const [radius, setRadius] = useState('2');
  const [busy, setBusy] = useState(false);
  const [last, setLast] = useState<{scene: GeometryDocument; radius: number; route?: Generated; error?: string}>();
  const latest = useRef(scene);
  latest.current = scene;
  const limit = Number(radius);
  const valid = !!radius.trim() && Number.isFinite(limit) && limit > 0;
  const outcome = last?.scene === scene && last.radius === limit ? last : undefined;
  const candidate = outcome?.route;

  async function preview() {
    if (!valid || busy) return;
    setBusy(true);
    setLast(undefined);
    try {
      const response = await request<Generated>('/api/library/route', {
        geometry: scene, moving_component: edge.a.component_id, moving_port: edge.a.port,
        fixed_component: edge.b.component_id, fixed_port: edge.b.port, min_radius_um: limit,
      });
      if (latest.current !== scene) return;
      const geometry = validateGeometryDocument(response.geometry);
      const inserted = geometry.components?.find(c => c.id === response.component.id);
      const joints = connectedPorts(geometry).filter(r => r.first.id === inserted?.id || r.second.id === inserted?.id);
      if (!inserted || !inserted.object_ids.length || joints.length !== 2 || joints.some(r => !r.relation.aligned)) {
        throw new Error('The route did not produce two aligned connections. Review the terminal positions.');
      }
      setLast({scene, radius: limit, route: {...response, geometry, component: inserted}});
    } catch (reason) {
      if (latest.current === scene) setLast({scene, radius: limit, error: (reason as Error).message});
    } finally {
      setBusy(false);
    }
  }

  return <section className="connection-route" aria-label="Bend-aware route">
    <form onSubmit={e=>{e.preventDefault();void preview();}}>
      <label>Minimum bend radius (µm)<input type="number" step="any" min="0" required value={radius}
        onChange={e=>setRadius(e.target.value)} /></label>
      <button type="submit" className="button secondary compact" disabled={!valid || busy}>{busy ? 'Checking route…' : 'Preview route'}</button>
    </form>
    {outcome?.error && <p role="alert" className="route-error">{outcome.error}</p>}
    {candidate && <div className="route-candidate">
      <h4>{candidate.metrics.family === 'strip' ? 'Straight waveguide' : 'Cosine S-bend'}</h4>
      <RouteFootprint route={candidate}/>
      <dl className="connection-metrics" aria-label="Proposed route dimensions">
        <div><dt>Centreline length</dt><dd>{microns(candidate.metrics.length_um)}</dd></div>
        <div><dt>Minimum centreline radius</dt><dd>{candidate.metrics.min_radius_um === null ? 'Straight' : microns(candidate.metrics.min_radius_um)}</dd></div>
        <div><dt>Width × height</dt><dd>{microns(candidate.metrics.width_um)} × {microns(candidate.metrics.height_um)}</dd></div>
      </dl>
      <p className="route-proof">Two aligned terminal faces. No contact with other solids sharing the vertical span of the guide. Process clearance rules require a separate check.</p>
      <button type="button" className="button primary compact" onClick={()=>onInsert(candidate.geometry,
        'Inserted '+(candidate.metrics.family === 'strip' ? 'the straight guide' : 'the S-bend')+' with two aligned connections.',
        candidate.component.object_ids[0], false)}>Insert waveguide</button>
    </div>}
  </section>;
}
