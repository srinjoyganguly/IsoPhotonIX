import * as THREE from 'three';

export type Axis = 'x' | 'y' | 'z';
export type Section = {axis:Axis; offset:number; positive:boolean};

export function sectionPlane({axis,offset,positive}:Section) {
  const n = new THREE.Vector3();
  n[axis] = positive ? 1 : -1;
  return new THREE.Plane(n, -n[axis]*offset);
}

// Every editable solid is a vertical extrusion with a possible rotation about Z.
// Reuse its displayed top triangles so caps follow facets, concavities and holes
// exactly. Clip in world coordinates. This is independent of the solver grid.
export function sliceSolid(mesh:THREE.Mesh, cut:Section) {
  const {axis,offset,positive} = cut;
  const g = mesh.geometry;
  if (!g.boundingBox) g.computeBoundingBox();
  mesh.updateWorldMatrix(true,false);
  const bounds = g.boundingBox!;
  const height = bounds.max.z-bounds.min.z;
  const z0 = bounds.min.z+mesh.matrixWorld.elements[14], z1 = z0+height;
  const result = {visible:true, vertices:[] as number[], area:0};
  // Position attributes store float32 coordinates. Bound the rounding along
  // the cut normal, so the length of a straight guide never sets its Y tolerance.
  const row = {x:0,y:1,z:2}[axis];
  const world = mesh.matrixWorld.elements;
  const extent = (key:Axis) => Math.max(Math.abs(bounds.min[key]),Math.abs(bounds.max[key]));
  const projected = Math.abs(world[row])*extent('x') + Math.abs(world[row+4])*extent('y')
    + Math.abs(world[row+8])*extent('z');
  const eps = projected*2**-24 + 8*Number.EPSILON*Math.max(1,Math.abs(offset),Math.abs(world[row+12]));
  if (axis==='z' && (offset<=z0+eps || offset>=z1-eps)) {
    result.visible = positive ? offset<z1-eps : offset>z0+eps;
    return result;
  }
  const u = axis==='x'?'y':'x';
  const facets = [new THREE.Vector3(),new THREE.Vector3(),new THREE.Vector3()];
  const pos = g.getAttribute('position');
  const indices = g.index;
  const segments:[number,number][] = [];
  let min = Infinity, max = -Infinity;
  for (let i=0; i<(indices?.count??pos.count); i+=3) {
    let top = true;
    for(let j=0;j<3;j++){
      const index = indices ? indices.getX(i+j) : i+j;
      if (pos.getZ(index)!==bounds.max.z) {top=false;break;}
      facets[j].fromBufferAttribute(pos,index).applyMatrix4(mesh.matrixWorld);
    }
    if(!top)continue;
    if (axis==='z') {
      const [a,b,c]=facets;
      const area=Math.abs((b.x-a.x)*(c.y-a.y)-(c.x-a.x)*(b.y-a.y))/2;
      if (area>0) {
        result.vertices.push(a.x,a.y,offset,b.x,b.y,offset,c.x,c.y,offset);
        result.area+=area;
      }
      continue;
    }
    const signed = facets.map(p=>p[axis]-offset);
    min=Math.min(min,...signed);
    max=Math.max(max,...signed);
    if (positive ? Math.max(...signed)<=eps : Math.min(...signed)>=-eps) continue;
    // The retained side determines which boundary is included at a vertex.
    // Interior triangulation edges can give repeated intervals. Union them below.
    const crossings:number[]=[];
    for(let j=0;j<3;j++){
      const k=(j+1)%3;
      const a=signed[j], b=signed[k];
      if (Math.abs(a)<=eps) crossings.push(facets[j][u]);
      else if ((a>eps && b< -eps)||(a< -eps && b>eps)) {
        crossings.push(facets[j][u]+(facets[k][u]-facets[j][u])*a/(a-b));
      }
    }
    if(crossings.length>1) segments.push([Math.min(...crossings),Math.max(...crossings)]);
  }
  if (axis==='z') return result;
  result.visible = positive ? max>eps : min< -eps;
  if(!result.visible || min>=-eps || max<=eps) return result;
  const spans:[number,number][]=[];
  const along = Number.EPSILON*16*Math.max(1,extent('x'),extent('y'),Math.abs(world[12]),Math.abs(world[13]));
  for(const [a,b] of segments.sort((l,r)=>l[0]-r[0])){
    const last=spans.at(-1);
    if (last && last[1]>=a-along) last[1]=Math.max(last[1],b);
    else if (b-a>along) spans.push([a,b]);
  }
  const point = (s:number,z:number) => axis==='x' ? [offset,s,z] : [s,offset,z];
  for(const [a,b] of spans){
    result.vertices.push(...point(a,z0),...point(a,z1),...point(b,z1),
                         ...point(a,z0),...point(b,z1),...point(b,z0));
    result.area+=(b-a)*height;
  }
  return result;
}

export function sectionHit(hits:THREE.Intersection[],plane:THREE.Plane|null) {
  return hits.find(hit=>hit.object.visible && (!plane || hit.object.userData.sectionFace ||
    plane.distanceToPoint(hit.point)>=-1e-9));
}
