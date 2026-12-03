"""Report complex vector-mode observables and adjacent mesh changes without assigning port power."""
def measurement(config, metadata):
    m=metadata['metrics']
    return {'family':config['family'],'wavelength_um':config['wavelength_um'],'resolution':config['resolution'],
            'n_eff':m['n_eff'],'mode_area_um2':m['mode_area_um2'],'edge_intensity_fraction':m['edge_intensity_fraction'],
            'qualified':m['qualified'],'qualification_reasons':m['qualification_reasons']}


def mesh_report(cases, limits, complete):
    if not limits:return None
    if set(limits)!={'relative_neff','relative_area'} or not (0<limits['relative_neff']<=.1 and 0<limits['relative_area']<=.2):
        raise ValueError('Invalid registered relative strip mesh limits.')
    ordered=sorted(cases,key=lambda row:row['coordinates'][0])
    pairs=[]
    for coarse,fine in zip(ordered,ordered[1:]):
        a,b=coarse.get('mode'),fine.get('mode')
        pair={'coarse_resolution':coarse['coordinates'][0],'fine_resolution':fine['coordinates'][0],
              'coarse_case':coarse['index'],'fine_case':fine['index'],
              'signed_relative_neff':None,'signed_relative_area':None,'status':'inconclusive'}
        if a and b and a['qualified'] and b['qualified']:
            if (a['family']!=b['family'] or a['wavelength_um']!=b['wavelength_um'] or
                    a['resolution']!=pair['coarse_resolution'] or b['resolution']!=pair['fine_resolution']):
                raise ValueError('Adjacent mesh comparison requires the same physical mode and wavelength.')
            dn=(a['n_eff']-b['n_eff'])/b['n_eff']
            da=(a['mode_area_um2']-b['mode_area_um2'])/b['mode_area_um2']
            pair.update(signed_relative_neff=dn,signed_relative_area=da,
                        status='within limits' if abs(dn)<=limits['relative_neff'] and abs(da)<=limits['relative_area'] else 'exceeds limits')
        pairs.append(pair)
    if any(p['status']=='exceeds limits' for p in pairs):status='exceeds limits'
    elif not complete or any(p['status']=='inconclusive' for p in pairs):status='inconclusive'
    elif len(pairs)<2:status='needs two adjacent intervals'
    else:status='within limits on sampled meshes'
    return {'criteria':limits,'pairs':pairs,'status':status,'relative_change_convention':'(coarse - fine) / fine'}
