import { request } from './api';
import type {SheetSource} from './GuideSheetControls';
import type {GuideExperiment,GuidePoint} from './GuideExperimentControls';
import type { MaskContext } from './gdsModel';
import type { ComponentInstance, GeometryDocument, Vec3 } from './geometryModel';

export type NativeGuideStudy = {id:string;name:string;settings: {
  schema_version:2;study_type:'waveguide-3d';solver:'meep'|'fdtdx';device:'cpu'|'gpu';
  wavelength_um:number;cladding_index:number;resolution:number;duration_fs:number;pml_um:number;experiment?:GuideExperiment;sheet_probes_um?:GuidePoint[];sheet_source?:SheetSource;sheet_modal_x_um?:number[];sheet_mode_count?:1|2;sheet_window_cycles?:number;
}};
export const isNativeGuideStudy=(s:ProjectStudy):s is NativeGuideStudy=>s.settings.study_type==='waveguide-3d';

export type FieldSettings = {
  schema_version: 6; study_type: 'layout-3d'; solver: 'meep' | 'fdtdx'; device: 'cpu' | 'gpu';
  interface_sampling?: 'yee-average' | 'cell-center' | 'yee-half-open';
  wavelength_um: number; resolution: number; duration_fs: number; pml_um: number;
  cladding_index: number; source_um: Vec3; field_probe_um?: Vec3;
};
export type ModalSettings = {
  schema_version: 4; study_type: 'waveguide-ports-3d'; solver: FieldSettings['solver']; device: FieldSettings['device'];
  core_object_ids: string[]; substrate_object_id: string | null; cladding_index: number;
  wavelength_min_um: number; wavelength_max_um: number; frequency_points: number; resolution: number;
  pml_um: number; max_after_sources_fs: number; decay_by: number; spectrum_tolerance: number;
};
export type FilmHeatSettings={wavelength_index:number;irradiance_w_m2:number;conductivity_w_m_k:number;front_temperature_k:number;rear_temperature_k:number};
export type FilmSettings = {interface_sampling?:'native-block'|'tangential-cell-average';heat_flow?:FilmHeatSettings;schema_version:8;study_type:'causal-film-1d';film_object_id:string;wavelength_min_um:number;
  wavelength_max_um:number;frequency_points:number;resolution:number;after_source_fs:number;pml_um:number;solver:'meep';device:'cpu'};
export type FilmStudy={id:string;name:string;settings:FilmSettings};
export type FieldStudy = { id: string; name: string; settings: FieldSettings };
export type ModalStudy = { id: string; name: string; settings: ModalSettings };
export type PeriodicStudy={id:string;name:string;settings:{schema_version:9;study_type:'periodic-te'|'periodic-tm';solver:'fourier-modal';device:'cpu'|'gpu';
  top_index:number;bottom_index:number;background_index:number;incidence_deg:number;wavelength_um:number[];half_orders:number;field_wavelength_index:number|null}};
export type RateSettings={sheet_gain_slope_m2_s:number;transparency_m2:number;carrier_lifetime_ns:number;injection_efficiency:number;
  spontaneous_fraction:number;current_density_a_m2:number[];step_current_density_a_m2:number;step_duration_ns:number;trace_points:number};
export type DbrStudy={id:string;name:string;settings:{schema_version:10;study_type:'dbr-cavity-1d';core_object_id:string;
  resolution:64|128|256;sigma_d_per_um:number;solver:'meep';device:'cpu';active_model?:RateSettings}};
export type StripModeStudy={id:string;name:string;settings:{schema_version:17;study_type:'strip-vector-modes';solver:'mpb';device:'cpu';
  core_object_id:string;cladding_index:number;wavelength_um:number;resolution:number;family:'quasi-TE'|'quasi-TM'}};
export function isStripModeStudy(s:ProjectStudy):s is StripModeStudy{return s.settings.study_type==='strip-vector-modes';}
export async function stripModeStarter():Promise<GeometryDocument>{return (await request<Project>('/api/modes/strip/example')).geometry;}
export type SlabModeStudy = {id:string; name:string; settings:{schema_version:11; study_type:'slab-modes'; solver:'mpb'; device:'cpu';
  core_object_id:string; cladding_index:number; polarization:'TE'|'TM'; wavelength_um:number[]; mode_count:number; resolution:number}};
export function isSlabModeStudy(s:ProjectStudy):s is SlabModeStudy {return s.settings.study_type==='slab-modes';}
export async function slabModeStarter():Promise<GeometryDocument>{return (await request<Project>('/api/modes/slab/example')).geometry;}
export type VectorCellStudy={id:string;name:string;settings:{schema_version:24;study_type:'vector-periodic-cell';solver:'meep';device:'cpu';post_id:string;resolution:number;wavelength_um:number}};
export const isVectorCellStudy=(study:ProjectStudy):study is VectorCellStudy=>study.settings.study_type==='vector-periodic-cell';
export async function vectorCellStarter():Promise<GeometryDocument>{return (await request<Project>('/api/periodic/vector-cell/example')).geometry;}
export type VectorEmeStudy={id:string;name:string;settings:{schema_version:23;study_type:'vector-eme';solver:'vector-eme';device:'cpu';section_object_ids:string[];background_index:number;background_k:number;wavelength_um:number[];resolution:number;mode_count:number;auxiliary_mode_count?:number;mirror_sector?:'even-even'|'even-odd'|'odd-even'|'odd-odd';guess_index:number;pml_um:number;field_wavelength_index:number}};
export const isVectorEmeStudy=(s:ProjectStudy):s is VectorEmeStudy=>s.settings.study_type==='vector-eme';
export async function vectorEmeStarter(kind:'step'|'lossy'):Promise<GeometryDocument>{return (await request<Project>('/api/modes/vector-eme/example?kind='+kind)).geometry;}
export type EmeStudy={id:string;name:string;settings:{schema_version:14;study_type:'planar-eme';solver:'eigenmode-expansion';device:'cpu';
 section_object_ids:string[];cladding_index:number;left_plane_x_um:number;right_plane_x_um:number;wavelength_um:number[];mode_count:number;
 resolution:number;field_wavelength_index:number;field_x_samples:number}};
export function isEmeStudy(s:ProjectStudy):s is EmeStudy{return s.settings.study_type==='planar-eme';}
export async function emeStarter(kind:'step'|'taper'):Promise<GeometryDocument>{return (await request<Project>('/api/modes/eme/example?kind='+kind)).geometry;}
export type BeamzPlanarStudy={id:string;name:string;settings:{schema_version:12;study_type:'beamz-planar';solver:'beamz';device:'cpu'|'gpu';
  input_core_object_id:string;output_core_object_id:string;cladding_index:number;source_x_um:number;input_plane_x_um:number;output_plane_x_um:number;
  aperture_um:number;wavelength_um:number[];resolution:number;pml_um:number;duration_fs:number}};
export function isBeamzPlanarStudy(s:ProjectStudy):s is BeamzPlanarStudy{return s.settings.study_type==='beamz-planar';}
export async function beamzPlanarStarter(kind:'gap'|'wide-gap'|'weak-insert'='gap'):Promise<GeometryDocument>{return (await request<Project>(`/api/beamz/planar/example?kind=${kind}`)).geometry;}
export type ScalarWaveStudy={id:string;name:string;settings:{schema_version:13;study_type:'scalar-angular-spectrum';solver:'angular-spectrum';device:'cpu'|'gpu';
  wavelength_um:number;medium_index:number;points_x:number;points_y:number;padding_factor:number;distances_um:number[];
  source_type:'gaussian'|'uniform';waist_um:number|null;aperture:'none'|'circle'|'slit';
  aperture_width_um:number|null;aperture_height_um:number|null;focal_length_um:number|null;
  aberration?:{kind:'primary-astigmatism';rms_waves:number;axis_deg:number}}};
export function isScalarWaveStudy(s:ProjectStudy):s is ScalarWaveStudy{return s.settings.study_type==='scalar-angular-spectrum';}
export async function scalarWaveStarter():Promise<GeometryDocument>{return (await request<Project>('/api/wave-optics/example')).geometry;}
export type ElectrostaticStudy = {id:string;name:string;settings:{
  schema_version:15;study_type:'electrostatic-capacitance';solver:'electrostatic-fvm';device:'cpu';
  bottom_V:number;top_V:number;background_epsilon_r:number;static_epsilon_by_id:Record<string,number>;ny:number;nz:number;
}};
export function isElectrostaticStudy(study:ProjectStudy):study is ElectrostaticStudy {
  return study.settings.study_type==='electrostatic-capacitance';
}
export async function electrostaticStarter():Promise<GeometryDocument>{
  return (await request<Project>('/api/electrostatics/example')).geometry;
}
export type FdfdStudy={id:string;name:string;settings:{
  schema_version:16;study_type:'periodic-fdfd';solver:'fdfd';device:'cpu';cells_per_period:number;
  top_index:number;bottom_index:number;background_index:number;incidence_deg:number;wavelength_um:number[];field_wavelength_index:number;
}};
export const isFdfdStudy=(s:ProjectStudy):s is FdfdStudy=>s.settings.study_type==='periodic-fdfd';
export type ProjectStudy = StripModeStudy | FdfdStudy | ElectrostaticStudy | NativeGuideStudy | ScalarWaveStudy | EmeStudy | VectorEmeStudy | VectorCellStudy | BeamzPlanarStudy | SlabModeStudy | FieldStudy | ModalStudy | FilmStudy | PeriodicStudy | DbrStudy;
export function isDbrStudy(study:ProjectStudy):study is DbrStudy{return study.settings.study_type==='dbr-cavity-1d';}
export async function dbrStarter(left=3,right=3):Promise<GeometryDocument>{return (await request<Project>('/api/cavities/dbr/example?left_pairs='+left+'&right_pairs='+right)).geometry;}
export function isPeriodicStudy(study:ProjectStudy):study is PeriodicStudy{return study.settings.study_type==='periodic-te'||study.settings.study_type==='periodic-tm';}
export function isFilmStudy(study:ProjectStudy):study is FilmStudy {return study.settings.study_type==='causal-film-1d';}
export function isFieldStudy(study:ProjectStudy):study is FieldStudy {return study.settings.study_type==='layout-3d';}
export type StudyTarget = { checked?:boolean; solver: FieldSettings['solver']; device: FieldSettings['device']; available: boolean; reason?: string; device_name?: string };
export function isModalStudy(study: ProjectStudy): study is ModalStudy {
  return study.settings.study_type === 'waveguide-ports-3d';
}
export type MaterialOrigin = {inputs:{table:{name:string};method?:string};material_id:string;material_sha256:string;exploratory_override:boolean};
export type Project = MaskContext & {
  schema: 'isophotonix-project'; schema_version: 1 | 2; id: string; name: string;
  geometry: GeometryDocument; studies: ProjectStudy[]; material_fit?:MaterialOrigin; material_library?:MaterialOrigin[];
};
export type StoredProject = { project: Project; savedAt: number; revision: number };

export async function finiteStripStarter(): Promise<GeometryDocument> {
  // Use the parametric recipe so the inspector and backend share the same dimensions and ports.
  const built = await request<{ geometry: GeometryDocument }>('/api/library/build', {
    component_id: 'strip', parameters: {length_um: 3, width_um: .5, height_um: .35},
  });
  return built.geometry;
}

export async function periodicStarter(polarization:'te'|'tm'='te'):Promise<GeometryDocument>{
  return (await request<Project>('/api/periodic/example?polarization='+polarization)).geometry;
}

export async function uniaxialLayoutStarter():Promise<GeometryDocument> {
  return (await request<Project>('/api/materials/uniaxial-layout/example')).geometry;
}

export async function causalLayoutStarter():Promise<GeometryDocument> {
  const example=await request<Project>('/api/materials/causal-layout/example');
  return example.geometry;
}

export async function filmStarter():Promise<GeometryDocument> {
  const example=await request<{geometry:GeometryDocument}>('/api/materials/causal-film/example');
  return example.geometry;
}

export async function gapStarter(): Promise<GeometryDocument> {
  const native = await request<unknown>('/api/ports3d/example?kind=gap');
  const migrated = await request<Project>('/api/projects/validate', native);
  return migrated.geometry;
}

export async function routedStripStarter(): Promise<GeometryDocument> {
  const strip = {component_id: 'strip', parameters: {length_um: 2, width_um: .5, height_um: .22}};
  type Placed = {geometry: GeometryDocument; component: ComponentInstance};
  const left = await request<Placed>('/api/library/build', {...strip, placement: {x: -4}});
  const right = await request<Placed>('/api/library/place', {
    ...strip, geometry: left.geometry, placement: {x: 4, y: 2}, material_id: left.component.material_id, fit_domain: true,
  });
  const linked = await request<{geometry: GeometryDocument}>('/api/library/connect', {
    geometry: right.geometry, moving_component: left.component.id, moving_port: 'out',
    fixed_component: right.component.id, fixed_port: 'in', align: false,
  });
  return {...linked.geometry, name: 'Offset strip waveguides'};
}

let connection: Promise<IDBDatabase> | undefined;
function library(): Promise<IDBDatabase> {
  if (!connection) connection = new Promise<IDBDatabase>((resolve, reject) => {
    const open = indexedDB.open('isophotonix.projects', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('projects', { keyPath: 'project.id' });
    open.onsuccess = () => {
      const db = open.result;
      db.onversionchange = () => { db.close(); connection = undefined; };
      resolve(db);
    };
    open.onerror = () => { connection = undefined; reject(open.error); };
  });
  return connection;
}

export async function recentProjects(): Promise<StoredProject[]> {
  const db = await library();
  return new Promise((resolve, reject) => {
    const read = db.transaction('projects').objectStore('projects').getAll();
    read.onsuccess = () => resolve((read.result as StoredProject[]).sort((a, b) => b.savedAt - a.savedAt));
    read.onerror = () => reject(read.error);
  });
}

// The revision check and replacement share a single transaction across tabs.
export async function writeProject(project: Project, expected: number): Promise<number> {
  const db = await library();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('projects', 'readwrite');
    const store = tx.objectStore('projects');
    const lookup = store.get(project.id);
    let conflict = false;
    lookup.onsuccess = () => {
      if ((lookup.result?.revision ?? 0) !== expected) {
        conflict = true;
        tx.abort();
        return;
      }
      store.put({ project, revision: expected + 1, savedAt: Date.now() } satisfies StoredProject);
    };
    tx.oncomplete = () => resolve(expected + 1);
    tx.onabort = () => reject(conflict
      ? new Error('Another tab saved this project. Download your edits before reopening the recent project.')
      : tx.error ?? new Error('Browser storage is unavailable. Download your project to keep it.'));
  });
}

export function downloadProject(project: Project) {
  let data = new Blob([JSON.stringify(project, null, 2) + '\n'], { type: 'application/json' });
  if (data.size > 4 * 1024 * 1024) data = new Blob([JSON.stringify(project)], { type: 'application/json' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(data);
  link.download = (project.name.replace(/[^\p{L}\p{N}_-]+/gu, '-').replace(/^-+|-+$/g, '') || 'project') + '.isophotonix.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
