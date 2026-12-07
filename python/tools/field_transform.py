#*----------------------------------------------------------------------------*#

'''
Module:
----------
    Transform shared magnetic-field components {Bz, Bx, By} into another
    observer's coordinate frame.
'''

#*----------------------------------------------------------------------------*#

from pathlib import Path
from astropy.io import fits
import numpy as np

#*----------------------------------------------------------------------------*#

def frame_basis(angles):
    '''
    Purpose
    ----------
    Construct a right-handed orthonormal magnetic-field basis.

    Parameters
    ----------
    angles : array-like
        Shape (3,), ordered longitude, latitude, rotation, in degrees.
        Longitude and latitude define +z; latitude must be in [-90, 90].
        Rotation turns zero-rotation +x toward +y about +z, modulo 360.
        At exactly +/-90 degrees latitude, use longitude to
        define the zero-rotation transverse axes.

    Returns
    -------
    numpy.ndarray
        Array of shape (3, 3). Rows contain the z, x, y unit vectors;
        columns contain their common solar X, Y, Z coordinates.

    Notes
    -----
    For a row vector B_frame = [Bz, Bx, By], the components in the
    common solar frame are B_solar = B_frame @ basis.
    '''

    angles = np.asarray(angles, dtype=float)
    if angles.shape != (3,):
      raise ValueError('angles must contain longitude, latitude, rotation')
    
    longitude, latitude, rotation = angles

    if not np.all(np.isfinite(angles)) or not -90 <= latitude <= 90:
      raise ValueError('Angles must be finite and latitude in [-90, 90]')
    
    lon, lat, rho = np.deg2rad([np.remainder(longitude+180, 360)-180,
        latitude, rotation % 360])
    
    cl, sl = np.cos(lon), np.sin(lon)

    # Longitude selects the limiting northward axis at either pole, as in C.
    cb, sb = np.cos(lat), np.sin(lat)
    z = np.array([cb*cl, cb*sl, sb])
    x = np.array([-sb*cl, -sb*sl, cb])
    y = np.array([sl, -cl, 0.0])

    c, s = np.cos(rho), np.sin(rho)

    return np.stack([z, c*x+s*y, -s*x+c*y])

#*----------------------------------------------------------------------------*#

def transform_field(field, source_angles, observer_angles):
    '''
    Transform Bz, Bx, By using source and destination angles in degrees.
    field has shape (..., 3). 
    '''

    source = frame_basis(source_angles)
    target = frame_basis(observer_angles)

    field = np.asarray(field, dtype=float)

    if field.ndim < 1 or field.shape[-1] != 3:
      raise ValueError('Field must have shape (..., 3) ordered Bz, Bx, By')

    # Convert source components to solar coordinates, then to observer axes.
    return  field @ (source @ target.T)


#*----------------------------------------------------------------------------*#

def transform_result(result_path, output_path, source_angles, observer_angles,
    overwrite=False):
    '''
    Purpose
    ----------
    Transform best-fit magnetic components and write a magnetic-only FITS.

    Parameters
    ----------
    result_path : str or pathlib.Path
        Current inversion result containing BEST_FIT in the primary HDU.
    output_path : str or pathlib.Path
        Destination FITS path, distinct from the source result.
    source_angles : sequence of three floats
        Source (longitude, latitude, rotation), in degrees, matching the
        inversion's magnetic frame. At a pole, longitude selects the
        limiting northward direction.
    observer_angles : sequence of three floats
        Destination (longitude, latitude, rotation), in degrees.
    overwrite : bool, optional
        Replace an existing output when True. Default is False.

    Returns
    -------
    numpy.ndarray
        Observer-frame Bz, Bx, By in gauss, with shape (ny, nx, 3).
        The same array is written to the output primary HDU.
    '''

    result_path, output_path = Path(result_path), Path(output_path)

    if output_path.resolve() == result_path.resolve():
      raise ValueError('Output must differ from the source result')
    
    with fits.open(result_path) as hdus:
      hdu = hdus[0]
      header, data = hdu.header, hdu.data
      if (data is None or data.ndim!=3 or data.shape[-1]<3):
        raise ValueError('Unexpected layout')
      
      # Only the first three model channels form the shared magnetic vector.
      transformed = transform_field(data[..., :3], source_angles, 
          observer_angles)
      
      out = fits.Header()
      out['EXTNAME'] = 'MAGNETIC_FIELD'
      for key in ('XBEGIN', 'YBEGIN'):
        if key in header:
          out[key] = (header[key], header.comments[key])
      for i, name in enumerate(('Bz', 'Bx', 'By')):
        out[f'PAR{i:03d}'] = name
        
    # Store both bases so the coordinate transformation can be reconstructed.
    for prefix, angles in (('SRC', source_angles), ('DST', observer_angles)):
      basis = frame_basis(angles)
      for i in range(3):
        for j in range(3):
          out[f'{prefix}{i}{j}'] = float(basis[i, j])
    out.add_history(f'Source result: {result_path}')

    fits.PrimaryHDU(transformed, header=out).writeto(output_path, 
        overwrite=overwrite)

    return transformed

#*----------------------------------------------------------------------------*#
