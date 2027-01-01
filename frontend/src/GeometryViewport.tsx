import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { connectedPorts, sectionCentre, type GeometryDocument, type GeometryObject, type Vec3 } from './geometryModel';
import {sectionHit,sectionPlane,sliceSolid,type Axis} from './geometrySection';
import './GeometryViewport.css';

export type GeometryViewportProps = {
  document: GeometryDocument;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  /** Change when opening a different document to fit it without disrupting edits. */
  resetKey?: string | number;
  theme?: 'light' | 'dark';
};
type CameraView = 'iso' | 'xy' | 'xz' | 'yz';
type ViewportEngine = {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  model: THREE.Group;
  guides: THREE.Group;
  sections: THREE.Group;
  plane: THREE.Plane|null;
  meshes: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>[];
  grid: THREE.GridHelper | null;
  domain: THREE.LineSegments | null;
  fittedId: string | null;
  fit: (view?: CameraView, selectionOnly?: boolean) => void;
  render: () => void;
  distance: number;
};

// Positive axes in the camera basis. The dashed stubs point backwards.
function Orientation({rotation}:{rotation:THREE.Quaternion}) {
  const inverse = rotation.clone().invert();
  const axes = ['x','y','z'].map((axis,i)=>{
    const point = new THREE.Vector3().setComponent(i,1).applyQuaternion(inverse);
    return {axis,x:point.x*30,y:-point.y*30,z:point.z};
  }).sort((a,b)=>a.z-b.z);
  return <svg className="geometry-3d-axis-key" aria-hidden="true" viewBox="-42 -42 84 84">
    {axes.map(({axis,x,y})=><line key={axis} data-axis={axis} x2={-x*.7} y2={-y*.7}
      stroke="currentColor" strokeDasharray="2 2" opacity=".65"/>)}
    {axes.map(({axis,x,y})=><g key={axis} data-axis={axis}>
      <line x2={x} y2={y} stroke="currentColor" strokeWidth="1.8"/>
      <circle cx={x} cy={y} r="8" fill="currentColor"/>
      <text x={x} y={y} textAnchor="middle" dy=".33em">{axis.toUpperCase()}</text>
    </g>)}
  </svg>;
}

type SurfacePoint = {solid:string;point:THREE.Vector3};
const lengthText = (v:number) => Math.abs(v)<1e-9 ? '0' : String(Number(v.toPrecision(5)));
function SurfaceReadout({points,miss}:{points:SurfacePoint[];miss:boolean}) {
  const [a,b] = points;
  const delta = a && b && b.point.clone().sub(a.point);
  const xyz = (p:THREE.Vector3)=>p.toArray().map(lengthText).join(', ');
  return <div className="surface-readout" role="status">
    <span>Click {b?'another start point':a?'a second surface point':'a visible surface'} · Approximate picks on the displayed mesh</span>
    <span>Arrow keys move the crosshair · Shift for 1 px · Home centres · Enter picks · Esc exits</span>
    {miss&&<strong>No visible surface here. Move the crosshair and try again.</strong>}
    {points.map(({solid,point},i)=><span key={i}>{i?'B':'A'} · {solid} ({xyz(point)}) µm</span>)}
    {delta&&<strong>Distance {lengthText(delta.length())} µm · Δ(x, y, z) ({xyz(delta)}) µm</strong>}
  </div>;
}

function surfaceColors(index: number, selected: boolean, componentMember: boolean) {
  if (selected) return { surface: 0xf2b969, emissive: 0x39230d, edge: 0xffdeac };
  if (componentMember) return { surface: 0xd0914f, emissive: 0x35210e, edge: 0xf6c98f };
  return index <= 1.6
    ? { surface: 0x344d64, emissive: 0x07121d, edge: 0x718b9e }
    : { surface: 0x4ad4bf, emissive: 0x062523, edge: 0x93f4e2 };
}

function disposeGroup(group: THREE.Group) {
  group.traverse(node => {
    const drawable = node as THREE.Mesh;
    if (node instanceof THREE.InstancedMesh) node.dispose();
    drawable.geometry?.dispose();
    if (drawable.material) {
      const materials = Array.isArray(drawable.material) ? drawable.material : [drawable.material];
      materials.forEach(material => {
        const mapped = material as THREE.MeshBasicMaterial;
        mapped.map?.dispose();
        material.dispose();
      });
    }
  });
  group.clear();
}

function addConnectionGuides(group: THREE.Group, links: ReturnType<typeof connectedPorts>, scale: number) {
  const segments: number[] = [];
  const planned: Vec3[] = [], aligned: Vec3[] = [];
  for (const { a, b, relation } of links) {
    if (relation.aligned) aligned.push(a);
    else {
      planned.push(a, b);
      segments.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
  }
  if (segments.length) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(segments, 3));
    const line = new THREE.LineSegments(geometry, new THREE.LineDashedMaterial({
      color: 0xffb566, dashSize: scale * .55, gapSize: scale * .3, depthTest: false, depthWrite: false,
    }));
    line.name = 'planned-connections'; line.renderOrder = 5; line.computeLineDistances(); group.add(line);
  }
  function markers(points: Vec3[], color: number, radius: number, name: string) {
    if (!points.length) return;
    const mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(radius, 12, 8),
      new THREE.MeshBasicMaterial({ color, depthTest: false, depthWrite: false }), points.length);
    const matrix = new THREE.Matrix4();
    points.forEach(({ x, y, z }, i) => mesh.setMatrixAt(i, matrix.makeTranslation(x, y, z)));
    mesh.instanceMatrix.needsUpdate = true;
    mesh.name = name; mesh.renderOrder = 6; group.add(mesh);
  }
  markers(planned, 0xffb566, scale * .12, 'planned-endpoints');
  markers(aligned, 0x72ffdd, scale * .22, 'aligned-joints');
}

function makeGeometry(object: GeometryObject): THREE.BufferGeometry {
  if (object.kind === 'box') return new THREE.BoxGeometry(object.size.x, object.size.y, object.size.z);
  if (object.kind === 'polygon') {
    const shape = new THREE.Shape(object.vertices!.map(p => new THREE.Vector2(p.x, p.y)));
    for (const contour of object.holes!) shape.holes.push(new THREE.Path(contour.map(p => new THREE.Vector2(p.x, p.y))));
    const prism = new THREE.ExtrudeGeometry(shape, { depth: object.size.z, bevelEnabled: false, steps: 1 });
    prism.translate(0, 0, -object.size.z / 2);
    return prism;
  }
  if (object.kind === 'cylinder') {
    const cylinder = new THREE.CylinderGeometry(object.radius, object.radius, object.size.z, 64);
    cylinder.rotateX(Math.PI / 2);
    return cylinder;
  }
  // Extruding an annulus gives a rectangular waveguide cross-section, not a torus.
  const outline = new THREE.Shape();
  outline.absarc(0, 0, object.radius, 0, Math.PI * 2, false);
  const hole = new THREE.Path();
  hole.absarc(0, 0, object.inner_radius, 0, Math.PI * 2, true);
  outline.holes.push(hole);
  const ring = new THREE.ExtrudeGeometry(outline, { depth: object.size.z, bevelEnabled: false, curveSegments: 64, steps: 1 });
  ring.translate(0, 0, -object.size.z / 2);
  return ring;
}

function axisLabel(text: string, color: string): THREE.Sprite {
  const canvas = window.document.createElement('canvas');
  canvas.width = 64; canvas.height = 64;
  const context = canvas.getContext('2d');
  if (context) {
    context.fillStyle = color; context.font = 'bold 40px sans-serif';
    context.textAlign = 'center'; context.textBaseline = 'middle';
    context.fillText(text, 32, 33);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false }));
}

export function GeometryViewport({ document, selectedId, onSelect, resetKey, theme }: GeometryViewportProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<ViewportEngine | null>(null);
  const frame = useRef<HTMLElement>(null);
  const [fullScreen,setFullScreen] = useState(false);
  const [screenError,setScreenError] = useState(false);
  useEffect(()=>{
    const dom=window.document;
    const update=()=>{setFullScreen(dom.fullscreenElement===frame.current);setScreenError(false);};
    dom.addEventListener('fullscreenchange',update);
    return ()=>dom.removeEventListener('fullscreenchange',update);
  },[]);
  async function expand(){
    try {
      if(window.document.fullscreenElement===frame.current)await window.document.exitFullscreen();
      else await frame.current?.requestFullscreen();
    } catch {setScreenError(true);}
  }
  const documentRef = useRef(document);
  const selectionRef = useRef(onSelect);
  const selectedRef = useRef(selectedId);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [gridVisible, setGridVisible] = useState(true);
  const [domainVisible, setDomainVisible] = useState(true);
  const [cutting,toggleCut] = useState(false);
  const [axis,setAxis] = useState<Axis>('x');
  const [offset,setOffset] = useState('0');
  const [positive,flip] = useState(false);
  const [clipped,setClipped] = useState<Set<string>>(()=>new Set());
  const [areas,setAreas] = useState<Map<string,number>>(()=>new Map());
  const limit = document.domain[axis]/2;
  const numeric = Number(offset);
  const offsetValid = offset.trim()!=='' && Number.isFinite(numeric) && Math.abs(numeric)<=limit;
  const cuttingAt = Math.max(-limit,Math.min(limit,Number.isFinite(numeric)?numeric:0));
  const [portsVisible, setPortsVisible] = useState(true);
  const [cameraView, setCameraView] = useState<CameraView | 'free'>('iso');
  const [distance, setDistance] = useState('');
  const parallel = useRef(false);
  const [orthographic,setOrthographic] = useState(false);
  const [bar,setBar] = useState({pixels:0, microns:0});
  const [rotation,setRotation] = useState(()=>new THREE.Quaternion());
  const [measure,setMeasure] = useState(false);
  const measuring = useRef(false);
  const cursor = useRef({x:.5,y:.5});
  const [crosshair,showCursor] = useState(cursor.current);
  const [miss,setMiss] = useState(false);
  function moveCursor(x=.5,y=.5) {
    const clamp = (n:number)=>Math.min(1,Math.max(0,n));
    cursor.current = {x:clamp(x),y:clamp(y)};
    showCursor(cursor.current);
    setMiss(false);
  }
  const [points,setPoints] = useState<SurfacePoint[]>([]);
  const [projection,setProjection] = useState(()=>new THREE.Matrix4());
  const projected = points.map(p=>p.point.clone().applyMatrix4(projection));
  function toggleMeasure() {
    measuring.current = !measuring.current;
    setMeasure(measuring.current);
    moveCursor();
    if(measuring.current) hostRef.current?.querySelector('canvas')?.focus({preventScroll:true});
    setPoints([]);
    engineRef.current?.render();
  }
  // A new cut must never paint with the previous surface endpoints or distance.
  useLayoutEffect(()=>{setPoints([]);moveCursor();},[document,resetKey,cutting,axis,positive,cuttingAt]);
  useEffect(()=>{toggleCut(false);setAxis('x');setOffset('0');flip(false);},[resetKey]);
  function toggleProjection() {
    parallel.current = !parallel.current;
    setOrthographic(parallel.current);
    const view = engineRef.current;
    if (!view) return;
    // Orthographic framing ignores depth. Refit on exit so the perspective
    // eye clears the near end even when viewing a long rail end-on.
    if (parallel.current) view.render();
    else view.fit(undefined,view.fittedId===selectedId && !!selected?.visible);
  }
  const visibleConnections = useMemo(() => {
    const shown = new Set(document.objects.filter(object => object.visible).map(object => object.component_id));
    return connectedPorts(document).filter(({ edge }) => shown.has(edge.a.component_id) && shown.has(edge.b.component_id));
  }, [document]);
  const alignedCount = visibleConnections.filter(link => link.relation.aligned).length;
  const plannedCount = visibleConnections.length - alignedCount;
  documentRef.current = document;
  selectionRef.current = onSelect;
  selectedRef.current = selectedId;

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    setError('');
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'default' });
    } catch {
      setError('The 3D viewport needs WebGL 2. Enable hardware acceleration in your browser or open this project in another browser. Your geometry remains available in the editor.');
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x0b141f);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.localClippingEnabled = true;
    const canvas = renderer.domElement;
    canvas.tabIndex = 0;
    canvas.setAttribute('role', 'application');
    canvas.setAttribute('aria-label', 'Interactive 3D geometry. Drag to orbit, scroll to zoom, right-drag or arrow keys to pan. Press F to fit. In Measure, move the crosshair with arrows, Shift for fine movement, Enter to pick and Escape to exit.');
    host.appendChild(canvas);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.001, 10000);
    // OrbitControls keeps the same pan and zoom in either projection. Match
    // the parallel camera to the perspective frustum at the orbit target.
    const planar = new THREE.OrthographicCamera();
    camera.up.set(0, 0, 1);
    camera.position.set(10, -13, 10);
    const controls = new OrbitControls(camera, canvas);
    // Render only on interaction or document changes; an idle editor consumes no animation loop.
    controls.enableDamping = false;
    controls.screenSpacePanning = true;
    controls.minDistance = 0.01;
    controls.maxDistance = 10000;
    controls.listenToKeyEvents(canvas);
    scene.add(new THREE.AmbientLight(0xbacfe6, 1.9));
    const light = new THREE.DirectionalLight(0xffffff, 3.0);
    light.position.set(4, -6, 12); scene.add(light);
    const rim = new THREE.DirectionalLight(0x56b6d5, 1.6);
    rim.position.set(-8, 3, 4); scene.add(rim);
    const model = new THREE.Group(); scene.add(model);
    const guides = new THREE.Group(); scene.add(guides);
    const sections = new THREE.Group(); scene.add(sections);
    let disposed = false;
    let contextLost = false;
    let presetChanging = false;
    let resizeObserver: ResizeObserver | undefined;
    const render = () => {
      if (disposed || contextLost) return;
      try {
        if (parallel.current) {
          const half = camera.position.distanceTo(controls.target) * Math.tan(THREE.MathUtils.degToRad(camera.fov/2));
          const span = half * camera.aspect;
          const {x,y,z} = documentRef.current.domain;
          const depth = Math.hypot(x,y,z) + controls.target.length();
          planar.quaternion.copy(camera.quaternion);
          planar.position.copy(controls.target).addScaledVector(camera.getWorldDirection(new THREE.Vector3()),-depth);
          Object.assign(planar,{left:-span,right:span,bottom:-half,top:half,near:0,far:2*depth});
          planar.updateProjectionMatrix();
          const width = host.getBoundingClientRect().width;
          if (width > 0) {
            const pitch = 2*span/width;
            const goal = Math.min(width*.34,135)*pitch;
            const decade = 10**Math.floor(Math.log10(goal));
            const microns = decade*(goal>=5*decade ? 5 : goal>=2*decade ? 2 : 1);
            setBar({microns,pixels:microns/pitch});
          }
          canvas.dataset.spanUm = String(2*span);
        } else delete canvas.dataset.spanUm;
        canvas.dataset.projection = parallel.current ? 'orthographic' : 'perspective';
        const active = parallel.current ? planar : camera;
        renderer.render(scene, active);
        setRotation(camera.quaternion.clone());
        if (measuring.current) setProjection(new THREE.Matrix4().multiplyMatrices(active.projectionMatrix,active.matrixWorldInverse));
        canvas.dataset.camera = [...camera.position.toArray(), ...controls.target.toArray()].map(v => v.toFixed(4)).join(',');
        canvas.dataset.visibleObjects = String(model.children.filter(node => node.visible).length);
        const layoutPorts = guides.getObjectByName('component-layout-ports');
        canvas.dataset.layoutPorts = String(layoutPorts?.visible ? layoutPorts.children.length : 0);
        setDistance(parallel.current ? `${lengthText(planar.right-planar.left)} µm wide`
          : `${lengthText(camera.position.distanceTo(controls.target))} µm`);
      } catch {
        setError('The 3D view could not render. Your geometry is still saved in the editor. Try reopening the viewport.');
      }
    };
    const engine: ViewportEngine = {
      renderer, scene, camera, controls, model, guides, sections, plane:null, meshes: [], grid: null, domain: null, fittedId:null, distance: 10, render,
      fit: (view, selectionOnly) => {
        const domain = documentRef.current.domain;
        const size = new THREE.Vector3(domain.x,domain.y,domain.z);
        const centre = new THREE.Vector3();
        if (selectionOnly) {
          const mesh = engine.meshes.find(m=>m.visible && m.userData.objectId===selectedRef.current);
          if (!mesh) return;
          const box = new THREE.Box3().setFromObject(mesh);
          if (box.isEmpty()) return;
          box.getCenter(centre);
          box.getSize(size);
        }
        engine.fittedId = selectionOnly ? selectedRef.current : null;
        const radius = size.length()/2;
        const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
        const direction = view === 'xy' ? new THREE.Vector3(0, -1e-6, 1)
          : view === 'xz' ? new THREE.Vector3(0, -1, 0)
          : view === 'yz' ? new THREE.Vector3(1, 0, 0)
          : view === 'iso' ? new THREE.Vector3(1, -1.35, 1)
          : camera.position.clone().sub(controls.target).normalize();
        direction.normalize();
        const right = new THREE.Vector3().crossVectors(camera.up,direction).normalize();
        const up = new THREE.Vector3().crossVectors(direction,right);
        // Bound each projected box corner. Perspective also needs the depth
        // of that corner relative to the orbit centre.
        let distance = .001;
        for (const i of [-.5,.5]) for (const j of [-.5,.5]) for (const k of [-.5,.5]) {
          const corner = new THREE.Vector3(i,j,k).multiply(size);
          const vertical = Math.max(Math.abs(corner.dot(up)),Math.abs(corner.dot(right))/camera.aspect);
          distance = Math.max(distance, vertical*1.21/Math.tan(halfFov)+(parallel.current ? 0 : corner.dot(direction)));
        }
        engine.distance = distance;
        controls.minDistance = Math.max(radius / 200, .001);
        controls.maxDistance = Math.max(distance * 20, Math.hypot(domain.x,domain.y,domain.z)*10, 10);
        camera.near = Math.max(radius / 10000, .00001);
        camera.far = Math.max(distance * 100, controls.maxDistance*2, 100);
        camera.updateProjectionMatrix();
        controls.target.copy(centre);
        camera.position.copy(direction.multiplyScalar(distance)).add(centre);
        presetChanging = true;
        controls.update();
        presetChanging = false;
        if (view) setCameraView(view);
        render();
      },
    };
    engineRef.current = engine;
    const changed = () => { if (!presetChanging) setCameraView('free'); render(); };
    controls.addEventListener('change', changed);
    let hasSize = false;
    const resize = () => {
      const rect = host.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const width = Math.max(1, rect.width), height = Math.max(1, rect.height);
      camera.aspect = width / height; camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
      // Preserve inspection framing on resize; fitting is always available in the toolbar.
      if (!hasSize) engine.fit('iso'); else render();
      hasSize = true;
    };
    resizeObserver = new ResizeObserver(resize); resizeObserver.observe(host); resize();
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let down: { x: number; y: number; id: number } | null = null;
    const pointerDown = (event: PointerEvent) => {
      canvas.focus({ preventScroll: true });
      if (event.button === 0) down = { x: event.clientX, y: event.clientY, id: event.pointerId };
    };
    const pointerUp = (event: PointerEvent) => {
      const start = down; down = null;
      if (!start || start.id !== event.pointerId || event.button !== 0 || Math.hypot(event.clientX - start.x, event.clientY - start.y) > 5) return;
      const rect = canvas.getBoundingClientRect();
      const x = (event.clientX - rect.left) / rect.width, y = (event.clientY - rect.top) / rect.height;
      if (measuring.current) moveCursor(x,y);
      pick(x,y);
    };
    function pick(x:number,y:number) {
      pointer.set(x*2-1,1-2*y);
      raycaster.setFromCamera(pointer, parallel.current ? planar : camera);
      const hits = raycaster.intersectObjects<THREE.Object3D>([...engine.meshes,...sections.children],false);
      const hit = sectionHit(hits,engine.plane);
      if (measuring.current) {
        setMiss(!hit);
        if (hit) setPoints(previous=>[...(previous.length===1?previous:[]),{solid:hit.object.name,point:hit.point}]);
        return;
      }
      selectionRef.current(hit ? String(hit.object.userData.objectId) : null);
    };
    const pointerCancel = () => { down = null; };
    const keyDown = (event: KeyboardEvent) => {
      if (measuring.current && event.key.toLowerCase()!=='f' && !event.ctrlKey && !event.metaKey && !event.altKey) {
        const step = event.shiftKey ? 1 : 8;
        const {x,y} = cursor.current;
        switch(event.key) {
          case 'ArrowLeft': moveCursor(x-step/canvas.clientWidth,y); break;
          case 'ArrowRight': moveCursor(x+step/canvas.clientWidth,y); break;
          case 'ArrowUp': moveCursor(x,y-step/canvas.clientHeight); break;
          case 'ArrowDown': moveCursor(x,y+step/canvas.clientHeight); break;
          case 'Home': moveCursor(); break;
          case 'Enter': if(!event.repeat) pick(x,y); break;
          case 'Escape': toggleMeasure(); break;
          default: return;
        }
        event.preventDefault();
        event.stopImmediatePropagation(); // Keep OrbitControls from panning during a pick.
        return;
      }
      if (event.key.toLowerCase() === 'f' && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault(); engine.fit(undefined,event.shiftKey);
      }
    };
    const lost = (event: Event) => {
      event.preventDefault(); contextLost = true;
      setError('The graphics context was lost. Your geometry is unchanged. Reopen the viewport to restore the 3D view.');
    };
    canvas.addEventListener('pointerdown', pointerDown);
    canvas.addEventListener('pointerup', pointerUp);
    canvas.addEventListener('pointercancel', pointerCancel);
    canvas.addEventListener('keydown', keyDown, true);
    canvas.addEventListener('webglcontextlost', lost);
    engine.fit('iso');
    return () => {
      disposed = true;
      resizeObserver?.disconnect();
      canvas.removeEventListener('pointerdown', pointerDown);
      canvas.removeEventListener('pointerup', pointerUp);
      canvas.removeEventListener('pointercancel', pointerCancel);
      canvas.removeEventListener('keydown', keyDown, true);
      canvas.removeEventListener('webglcontextlost', lost);
      controls.removeEventListener('change', changed); controls.dispose();
      disposeGroup(model); disposeGroup(guides); disposeGroup(sections);
      renderer.dispose(); renderer.forceContextLoss();
      canvas.remove();
      if (engineRef.current === engine) engineRef.current = null;
    };
  }, [attempt]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    disposeGroup(engine.model); disposeGroup(engine.guides); engine.meshes = [];
    const instanceId = document.objects.find(object => object.id === selectedRef.current)?.component_id;
    for (const object of document.objects) {
      const selected = object.id === selectedRef.current;
      const colors = surfaceColors(object.refractive_index, selected, !!instanceId && instanceId === object.component_id);
      const material = new THREE.MeshStandardMaterial({ color: colors.surface, roughness: object.refractive_index <= 1.6 ? .6 : .32, metalness: .12, emissive: colors.emissive, emissiveIntensity: .24 });
      const geometry = makeGeometry(object);
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.set(object.position.x, object.position.y, object.position.z);
      mesh.rotation.z = THREE.MathUtils.degToRad(object.rotation_deg);
      mesh.name = object.name; mesh.visible = object.visible;
      mesh.userData.objectId = object.id;
      mesh.userData.componentId = object.component_id;
      mesh.userData.refractiveIndex = object.refractive_index;
      const outline = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 25), new THREE.LineBasicMaterial({ color: colors.edge, transparent: true, opacity: .7 }));
      mesh.add(outline); engine.model.add(mesh); engine.meshes.push(mesh);
    }
    const portGuides = new THREE.Group();
    portGuides.name = 'component-layout-ports'; portGuides.visible = portsVisible;
    const arrowLength = Math.max(.15, Math.min(.8, Math.max(document.domain.x, document.domain.y) * .025));
    for (const component of document.components ?? []) {
      if (!document.objects.some(o => component.object_ids.includes(o.id) && o.visible)) continue;
      for (const port of component.ports) {
        const angle = THREE.MathUtils.degToRad(port.angle_deg);
        const arrow = new THREE.ArrowHelper(new THREE.Vector3(Math.cos(angle), Math.sin(angle), 0), new THREE.Vector3(port.x, port.y, port.z), arrowLength, 0xf2b969, arrowLength * .3, arrowLength * .2);
        arrow.name = `${component.id}.${port.name}`;
        portGuides.add(arrow);
      }
    }
    addConnectionGuides(portGuides, visibleConnections, arrowLength);
    engine.guides.add(portGuides);
    const domainGeometry = new THREE.BoxGeometry(document.domain.x, document.domain.y, document.domain.z);
    const border = new THREE.LineSegments(new THREE.EdgesGeometry(domainGeometry), new THREE.LineDashedMaterial({ color: 0x647d96, transparent: true, opacity: .65, dashSize: .12, gapSize: .08 }));
    domainGeometry.dispose(); border.computeLineDistances(); border.visible = domainVisible;
    engine.guides.add(border); engine.domain = border;
    const span = Math.max(document.domain.x, document.domain.y);
    const grid = new THREE.GridHelper(span, 20, 0x3b5268, 0x263748);
    grid.rotation.x = Math.PI / 2; grid.position.z = -document.domain.z / 2;
    grid.visible = gridVisible; engine.guides.add(grid); engine.grid = grid;
    const axisLength = Math.max(span * .12, .25);
    const axes = new THREE.AxesHelper(axisLength);
    axes.position.set(-document.domain.x / 2, -document.domain.y / 2, -document.domain.z / 2);
    engine.guides.add(axes);
    ([['x', '#f58c86', [axisLength * 1.2, 0, 0]], ['y', '#9bdf98', [0, axisLength * 1.2, 0]], ['z', '#85b6ff', [0, 0, axisLength * 1.2]]] as const).forEach(([label, color, offset]) => {
      const sprite = axisLabel(label, color);
      sprite.position.copy(axes.position).add(new THREE.Vector3(...offset));
      sprite.scale.setScalar(axisLength * .3); engine.guides.add(sprite);
    });
    engine.render();
  }, [document, visibleConnections, attempt]);

  useEffect(()=>{
    const engine=engineRef.current;
    if(!engine)return;
    disposeGroup(engine.sections);
    const cut={axis,offset:cuttingAt,positive};
    const plane=cutting ? sectionPlane(cut) : null;
    engine.plane=plane;
    const hidden=new Set<string>();
    const values=new Map<string,number>();
    engine.meshes.forEach((mesh,i)=>{
      const object=document.objects[i];
      const edges=mesh.children[0] as THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>;
      for(const material of [mesh.material,edges.material]){
        const changed=Boolean(material.clippingPlanes)!==Boolean(plane);
        material.clippingPlanes=plane?[plane]:null;
        if(changed)material.needsUpdate=true;
      }
      mesh.visible=object.visible;
      if(!plane||!mesh.visible)return;
      const face=sliceSolid(mesh,cut);
      mesh.visible=face.visible;
      if (!face.visible) hidden.add(object.id);
      if(!face.vertices.length)return;
      values.set(object.id,face.area);
      const geometry=new THREE.BufferGeometry();
      geometry.setAttribute('position',new THREE.Float32BufferAttribute(face.vertices,3));
      const fill=new THREE.MeshBasicMaterial({side:THREE.DoubleSide, color:mesh.material.color});
      const cap=new THREE.Mesh(geometry,fill);
      cap.name=object.name+' · cut face';
      cap.userData={objectId:object.id,sectionFace:true};
      const outline=new THREE.LineSegments(new THREE.EdgesGeometry(geometry),
        new THREE.LineBasicMaterial({color:0xf8e4b2}));
      cap.add(outline);
      engine.sections.add(cap);
    });
    setClipped(hidden);
    setAreas(values);
    engine.render();
  },[cutting,axis,cuttingAt,positive,document,visibleConnections,attempt]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    const instanceId = document.objects.find(object => object.id === selectedId)?.component_id;
    engine.meshes.forEach(mesh => {
      const selected = mesh.userData.objectId === selectedId;
      const colors = surfaceColors(Number(mesh.userData.refractiveIndex), selected, !!instanceId && mesh.userData.componentId === instanceId);
      mesh.material.color.setHex(colors.surface);
      mesh.material.emissive.setHex(colors.emissive);
      const outline = mesh.children[0] as THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>;
      outline.material.color.setHex(colors.edge);
    });
    const colorsById=new Map(engine.meshes.map(m=>[m.userData.objectId,m.material.color]));
    for(const child of engine.sections.children){
      const cap=child as THREE.Mesh<THREE.BufferGeometry,THREE.MeshBasicMaterial>;
      const color=colorsById.get(child.userData.objectId);
      if(color)cap.material.color.copy(color);
    }
    engine.render();
  }, [selectedId, attempt]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    if (engine.grid) engine.grid.visible = gridVisible;
    if (engine.domain) engine.domain.visible = domainVisible;
    const ports = engine.guides.getObjectByName('component-layout-ports');
    if (ports) ports.visible = portsVisible && !cutting;
    engine.render();
  }, [gridVisible, domainVisible, portsVisible, cutting, document, visibleConnections, attempt]);

  useEffect(() => {
    const view = engineRef.current;
    if (!view) return;
    view.renderer.setClearColor(theme === 'light' ? 0xeaf0f4 : 0x0b141f);
    view.render();
  }, [theme, attempt]);

  useEffect(() => { engineRef.current?.fit('iso'); }, [resetKey, attempt]);

  const zoom = (factor: number) => {
    const engine = engineRef.current; if (!engine) return;
    const delta = engine.camera.position.clone().sub(engine.controls.target);
    const length = THREE.MathUtils.clamp(delta.length() * factor, engine.controls.minDistance, engine.controls.maxDistance);
    engine.camera.position.copy(engine.controls.target).add(delta.setLength(length));
    engine.controls.update(); engine.render();
  };
  const selected = document.objects.find(object => object.id === selectedId);
  const middle = selected && cutting ? sectionCentre(selected,axis) : 0;
  return <section ref={frame} className="geometry-3d" aria-label="3D geometry viewport">
    <div className="geometry-3d-toolbar">
      <div className="geometry-camera-buttons" role="group" aria-label="Camera views">
        <button type="button" onClick={() => engineRef.current?.fit()} title="Fit the whole domain (F)">Fit view</button>
        <button type="button" disabled={!selected?.visible || clipped.has(selected.id)} onClick={()=>engineRef.current?.fit(undefined,true)}
          title="Centre on the selected solid (Shift+F)" aria-keyshortcuts="Shift+F">Fit selection</button>
        <button type="button" onClick={toggleProjection} aria-pressed={orthographic}
          title="Parallel projection with an in-plane scale. Return to perspective to refit.">Orthographic</button>
        <button type="button" onClick={toggleMeasure} aria-pressed={measure}
          title="Measure between two visible surface points">Measure</button>
        {([['iso', 'Iso', 'Isometric view'], ['xy', 'Top', 'Top view (XY)'], ['xz', 'Front', 'Front view (XZ)'], ['yz', 'Right', 'Right view (YZ)']] as const).map(([value, label, title]) => <button key={value} type="button" title={title} aria-label={title} aria-pressed={cameraView === value} onClick={() => engineRef.current?.fit(value)}>{label}</button>)}
        <button type="button" onClick={() => zoom(.8)} aria-label="Zoom in" title="Zoom in">+</button>
        <button type="button" onClick={() => zoom(1.25)} aria-label="Zoom out" title="Zoom out">−</button>
      </div>
      <div className="geometry-guide-buttons" role="group" aria-label="Viewport guides">
        {window.document.fullscreenEnabled&&<button type="button" onClick={()=>void expand()}
          title={fullScreen?'Return to the workspace':'Use the whole screen for inspection'}>{fullScreen?'Exit full screen':'Full screen'}</button>}
        <button type="button" aria-pressed={cutting} onClick={()=>toggleCut(v=>!v)} title="Cut the display without editing the design">Section</button>
        <button type="button" aria-pressed={gridVisible} onClick={() => setGridVisible(value => !value)}>Grid</button>
        <button type="button" aria-pressed={domainVisible} onClick={() => setDomainVisible(value => !value)}>Domain</button>
        {document.schema_version === 2 && <button type="button" disabled={cutting} aria-pressed={portsVisible&&!cutting} title={cutting?'Port guides are hidden during a section':'Show named port directions and saved connections'} onClick={() => setPortsVisible(value => !value)}>Layout ports</button>}
      </div>
    </div>
    {screenError&&<div role="alert" className="geo-section">Full screen is unavailable in this window.</div>}
    {cutting&&<div className="geo-section" role="group" aria-label="Section plane">
      <div className="geo-section-controls">
        <select aria-label="Section axis" value={axis} onChange={e=>{setAxis(e.target.value as Axis);setOffset('0');}}>
          <option value="x">X · YZ plane</option><option value="y">Y · XZ plane</option><option value="z">Z · XY plane</option>
        </select>
        <input type="range" aria-label="Section position" min={-limit} max={limit} step={limit/500}
          aria-valuetext={lengthText(cuttingAt)+' µm'} value={cuttingAt} onChange={e=>setOffset(e.target.value)}/>
        <label><input type="number" min={-limit} max={limit} step="any" aria-label="Section offset (µm)"
          aria-invalid={!offsetValid} value={offset} onChange={e=>setOffset(e.target.value)}
          onBlur={()=>setOffset(String(cuttingAt))} onKeyDown={e=>{
            if(e.key==='Enter'){e.preventDefault();setOffset(String(cuttingAt));}
          }}/> µm</label>
        <button type="button" onClick={()=>flip(v=>!v)} title="Reverse the visible half" aria-pressed={positive}>Flip side</button>
        <button type="button" onClick={()=>setOffset('0')}>Centre</button>
        <button type="button" disabled={!selected?.visible||Math.abs(middle)>limit}
          onClick={()=>setOffset(String(middle))}>Through selection</button>
      </div>
      {!offsetValid&&<span role="alert">Use −{limit} to {limit} µm. Preview at {lengthText(cuttingAt)} µm.</span>}
      <div className="geo-section-summary" role="status">
        <strong>{axis.toUpperCase()} {positive?'≥':'≤'} {lengthText(cuttingAt)} µm</strong>
        <span>{areas.size} {areas.size===1?'solid':'solids'} cut</span>
        {selected?.visible&&<span>{selected.name} · {areas.has(selected.id)?Number(areas.get(selected.id)!.toPrecision(5))+' µm²':'no cut face'}</span>}
        <span>Display mesh only</span>
      </div>
    </div>}
    <div className="geometry-3d-stage">
      <div className="geometry-3d-host" ref={hostRef}/>
      {orthographic && !error && bar.pixels>0 && <div className="geometry-scale" title="Projected length in the plane of the screen">
        {bar.microns<1 ? Number((bar.microns*1000).toPrecision(4))+' nm' : Number(bar.microns.toPrecision(4))+' µm'}
        <i style={{width:bar.pixels}} data-length-um={bar.microns}/>
      </div>}
      <div className="geometry-3d-caption"><span className="geometry-preview-pill">{document.mode === 'slab-preview' ? 'EXTRUDED 2D PREVIEW' : '3D GEOMETRY DRAFT'}</span><span>{document.domain.x} × {document.domain.y} × {document.domain.z} µm</span></div>
      {!error&&<Orientation rotation={rotation}/>}
      {measure&&!error&&projected.length>0&&projected.every(p=>Math.abs(p.z)<=1)&&<svg className="surface-line" aria-hidden="true">
        {projected.length===2&&<line x1={50*(1+projected[0].x)+'%'} y1={50*(1-projected[0].y)+'%'}
          x2={50*(1+projected[1].x)+'%'} y2={50*(1-projected[1].y)+'%'}/>}
        {projected.map(({x,y},i)=><g key={i}>
          <circle cx={50*(1+x)+'%'} cy={50*(1-y)+'%'} r="5"/>
          <text x={50*(1+x)+'%'} y={50*(1-y)+'%'} dx="7" dy="-7">{i?'B':'A'}</text>
        </g>)}
      </svg>}
      {measure&&!error&&<span className="surface-target" aria-hidden="true"
        style={{left:100*crosshair.x+'%',top:100*crosshair.y+'%'}}/>}
      {portsVisible && !cutting && !error && visibleConnections.length > 0 && <div className="geometry-connection-key" role="group" aria-label="Connection guide legend">
        {plannedCount > 0 && <span className="planned">{plannedCount} planned {plannedCount === 1 ? 'link' : 'links'}</span>}
        {alignedCount > 0 && <span className="aligned">{alignedCount} aligned {alignedCount === 1 ? 'joint' : 'joints'}</span>}
      </div>}
      {error && <div className="geometry-3d-error" role="alert"><strong>3D view unavailable</strong><p>{error}</p><button type="button" onClick={() => setAttempt(value => value + 1)}>Reopen viewport</button></div>}
      <div className="geometry-3d-selection">{selected ? <><span className="geometry-selection-dot"/>{selected.name}{!selected.visible && ' · hidden'}<span>n = {selected.refractive_index}</span></> : 'Click a solid to select it'}</div>
    </div>
    {measure&&!error&&<SurfaceReadout points={points} miss={miss}/>}
    <div className="geometry-3d-help"><span>Drag to orbit · scroll to zoom · right-drag to pan</span><span title={orthographic?'Projected width':'Distance from camera to orbit centre'}>{distance || 'Perspective'} · {document.objects.filter(object => object.visible).length} visible</span></div>
  </section>;
}

export default GeometryViewport;
