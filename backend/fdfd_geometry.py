"""Shared physical grid preparation, including in minimal native SciPy workers without the controller."""
from dataclasses import dataclass
import math


def number(value,low,high,name):
    if type(value) not in (float,int) or not math.isfinite(value) or not low<=value<=high:
        raise ValueError(f'{name} must be a finite number within [{low}, {high}].')
    return float(value)


@dataclass(frozen=True)
class Layer:
    thickness_um:float
    ridge_index:float
    groove_index:float
    fill:float
    centre_fraction:float

    def active_indices(self):
        if self.fill == 0:
            return (self.groove_index,)
        if self.fill == 1:
            return (self.ridge_index,)
        return (self.ridge_index, self.groove_index)


@dataclass(frozen=True)
class NativeCell:
    period_um:float
    cells_per_period:int
    top_index:float
    bottom_index:float
    incidence_deg:float
    wavelength_um:tuple
    field_wavelength_index:int
    layers:tuple

    def layout(self):
        dx=self.period_um/self.cells_per_period
        depth=sum(layer.thickness_um for layer in self.layers)
        nz=max(3,math.ceil(depth/dx-1e-12))
        cells=nz*self.cells_per_period
        return {'work_type':'periodic-fdfd','cells':cells,'grid_shape':[nz,self.cells_per_period],'cell_pitch_um':[depth/nz,dx],
                'unknowns_per_wavelength':(nz+2)*self.cells_per_period,'wavelengths':len(self.wavelength_um),
                'planning_memory_mib':192+math.ceil(7000*cells/2**20),
                'planning_disk_mib':4+math.ceil((len(self.wavelength_um)+1)*24*(nz+2)*self.cells_per_period/2**20)}


def native_cell(config):
    if not isinstance(config,dict):
        raise ValueError('Pass a normalised finite-difference diffraction configuration.')
    required={'schema_version','study_type','solver','device','cells_per_period','period_um','top_index','bottom_index','wavelength_um','layers'}
    optional={'incidence_deg','field_wavelength_index'}
    if not required<=config.keys()<=required|optional:
        raise ValueError('Finite-difference diffraction needs the complete physical cell and CPU target.')
    if (config['schema_version'],config['study_type'],config['solver'],config['device'])!=(16,'periodic-fdfd','fdfd','cpu'):
        raise ValueError('Finite-difference diffraction requires a version-16 CPU TE study.')
    nx=config['cells_per_period'];idx=config.get('field_wavelength_index',0)
    if type(nx) is not int or not 32<=nx<=192 or type(idx) is not int or idx<0:
        raise ValueError('Use 32–192 cells per period and a valid integer field wavelength index.')
    values=config['wavelength_um']
    if not isinstance(values,list) or not 1<=len(values)<=9 or idx>=len(values):
        raise ValueError('Select a stored native wavelength from up to nine samples.')
    waves=tuple(number(w,.1,20.,'Vacuum wavelength') for w in values)
    if list(waves)!=sorted(set(waves)):
        raise ValueError('Use distinct increasing vacuum wavelengths.')
    if not isinstance(config['layers'],list) or not 1<=len(config['layers'])<=16:
        raise ValueError('Use between one and sixteen rectangular layers.')
    layers=[]
    for layer in config['layers']:
        names={'thickness_um','ridge_index','groove_index','fill'}
        if not isinstance(layer,dict) or not names<=layer.keys()<=names|{'centre_fraction'}:
            raise ValueError('Malformed finite-difference rectangular layer.')
        thickness=number(layer['thickness_um'],0.,25.,'Layer thickness')
        if thickness<=0:raise ValueError('Layer thickness must be positive.')
        layers.append(Layer(thickness,number(layer['ridge_index'],1.,8.,'Ridge index'),
                            number(layer['groove_index'],1.,8.,'Groove index'),number(layer['fill'],0.,1.,'Fill fraction'),
                            number(layer.get('centre_fraction',0.),-.5,.5,'Periodic centre')))
    period=number(config['period_um'],.02,50.,'Period')
    if period<=.02:raise ValueError('Period must exceed 0.02 µm.')
    cell=NativeCell(period,nx,number(config['top_index'],1.,8.,'Incident index'),number(config['bottom_index'],1.,8.,'Exit index'),
                    number(config.get('incidence_deg',0.),-45.,45.,'Incidence angle'),waves,idx,tuple(layers))
    grid=cell.layout()
    if grid['cells']>24_000:raise ValueError('The direct sparse worker supports up to 24,000 physical cells per wavelength.')
    high=max(cell.top_index, cell.bottom_index, *(n for layer in cell.layers for n in layer.active_indices()))
    if 8*high*max(grid['cell_pitch_um'])>min(waves):
        raise ValueError('Use at least eight cells per shortest material wavelength on both physical axes.')
    return cell
