"""Map the editable scene into the invariant y-z electrostatic cross section."""


def physical(config):
    scene = config['geometry']
    domain = scene['domain']
    materials = config['static_epsilon_by_id']
    solids = scene['objects']
    if set(materials) != {s['id'] for s in solids}:
        raise ValueError('Assign a static relative permittivity to every solid in the cross section.')
    rectangles = []
    for solid in solids:
        if (solid['kind'] != 'box' or solid['rotation_deg'] % 180 != 0
                or abs(solid['size']['x']-domain['x']) > 1e-9 or abs(solid['position']['x']) > 1e-9):
            raise ValueError('Use axis-aligned rectangular dielectrics extruded across the complete x span.')
        y, z = solid['position']['y'], solid['position']['z'] + domain['z']/2
        width, height = solid['size']['y'], solid['size']['z']
        rectangles.append({'y_min_um':y-width/2, 'y_max_um':y+width/2,
                           'z_min_um':z-height/2, 'z_max_um':z+height/2,
                           'epsilon_r':materials[solid['id']]})
    return {'width_um':domain['y'],'height_um':domain['z'],'rectangles':rectangles,
            **{k:config[k] for k in ('ny','nz','top_V','bottom_V','background_epsilon_r')}}
