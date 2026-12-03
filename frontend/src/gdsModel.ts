import type {MaterialRecord} from './geometryModel';

export type ProcessLayer = {name:string;layer:number;datatype:number;z_min_um:number;z_max_um:number;material:MaterialRecord};
export type ProcessStack = {schema:'isophotonix-process';schema_version:1;layers:ProcessLayer[]};
export type GdsHierarchy = {schema:'isophotonix-gds-hierarchy';schema_version:1;top_cell:string;precision_um:number;
  cells:{name:string;polygons:unknown[];references:unknown[]}[]};
export type MaskContext = {process?:ProcessStack;gds_hierarchy?:GdsHierarchy};
export type MaskReport = {top_cell:string;cell_count:number;reference_count:number;precision_um:number;unit_um:number;identity_restored:boolean;
  layer_areas_um2:Record<string,number>;layer_polygon_counts:Record<string,number>;geometry_xor_area_um2?:Record<string,number>};
