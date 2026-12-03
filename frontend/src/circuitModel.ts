export type Endpoint = [string,string];
export type Channel = {name:string;outward:string;reference_plane_um:number;profile_id:string};
export type CompactModel = {schema:'isophotonix-compact-model';schema_version:1;name:string;wavelength_um:number[];valid_bin:boolean[];
  ports:Channel[];basis_id:string;normalization:string;phase_convention:string;source:Record<string,unknown>};
export type Circuit = {schema:'isophotonix-circuit';schema_version:1;models:Record<string,CompactModel>;instances:{id:string;model:string}[];
  connections:{a:Endpoint;b:Endpoint;length_um:number}[];external_ports:{name:string;endpoint:Endpoint}[]};
export type CircuitResult = {wavelength_um:number[];external_ports:string[];valid_bin:boolean[];
  s_real:(number[][]|null)[];s_imag:(number[][]|null)[];phase_valid:(boolean[][]|null)[];phase_floor:number;diagnostic_tolerance:number;
  rows:{status:'qualified'|'masked'|'ill-conditioned';reason:string;condition_number:number|null;min_singular_value:number|null;
    maximum_singular_value:number|null;reciprocity_max_abs:number|null;passive:boolean|null;reciprocal:boolean|null}[]};

export function downloadCircuit(blob:Blob,name:string) {
  const url=URL.createObjectURL(blob);
  const link=document.createElement('a');link.href=url;link.download=name;link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1500);
}
export function saveCircuitJson(value:unknown,name:string) {
  downloadCircuit(new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}),name);
}
export async function jsonFile(file:File) {
  if(file.size>4*1024*1024) throw Error('Choose a JSON file no larger than 4 MiB.');
  return JSON.parse(await file.text());
}
