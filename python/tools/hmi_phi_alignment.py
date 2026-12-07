
#*----------------------------------------------------------------------------*#

'''
Module:
    hmi_phi_alignment
    Geometric projection of HMI Stokes images onto the PHI solar-surface grid.
'''

#*----------------------------------------------------------------------------*#

from pathlib import Path
from contextlib import redirect_stdout
import sys
import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.constants import c
from astropy.coordinates import SkyCoord
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.registration import phase_cross_correlation
import sunpy.map
from sunpy.coordinates import frames
from sunpy.time import parse_time

#*----------------------------------------------------------------------------*#

STOKES_ORDER = 'IQUV'

#*----------------------------------------------------------------------------*#

def hmi_files(reference_file):
    '''
    Find the 24 HMI Stokes FITS files associated with the reference 
        I0 file.
    '''

    prefix = reference_file.name.rsplit('.', 2)[0]

    files = {(w, s): reference_file.parent / f'{prefix}.{s}{w}.fits'
             for w in range(6) for s in STOKES_ORDER}
    
    missing = [str(p) for p in files.values() if not p.is_file()]

    if missing:
      print(f'Missing {len(missing)} of 24 HMI files:')
      for path in missing:
        print(f'  {path}')
      raise FileNotFoundError(
          f'Missing {len(missing)} HMI files; see the file list above.')
    
    return files

#*----------------------------------------------------------------------------*#

def axis_angle_from_solar_north(smap, axis):
    '''
    Measure image +x or +y counterclockwise from solar north.
    '''

    if axis not in ('x', 'y'):
      raise ValueError("axis must be 'x' or 'y'")
    
    ny, nx = smap.data.shape
    x, y = (nx-1)/2, (ny-1)/2
    center = smap.pixel_to_world(x*u.pixel, y*u.pixel)
    neighbor = smap.pixel_to_world((x+(axis == 'x'))*u.pixel,
        (y+(axis == 'y'))*u.pixel)
    
    west = (neighbor.Tx-center.Tx).to_value(u.arcsec)
    north = (neighbor.Ty-center.Ty).to_value(u.arcsec)

    return float(np.degrees(np.arctan2(-west, north)) % 360)

#*----------------------------------------------------------------------------*#

def phi_cube_view(data):
    '''
    Standardize the PHI cube axes without copying the image data.
    '''

    if data.ndim != 4:
      raise ValueError(f'Expected a 4-D PHI cube, got {data.shape}')
    
    type1 = (data.shape[1] == 4 and data.shape[0] == 6 
             and min(data.shape[2:]) > 4)
    type2 = (data.shape[2] == 4 and data.shape[3] == 6 
             and min(data.shape[:2]) > 4)

    if type1 == type2:
      raise ValueError(f'Unsupported or ambiguous PHI layout: {data.shape}')
    
    return data if type1 else data.transpose(3, 2, 0, 1)

#*----------------------------------------------------------------------------*#

def phi_continuum_index(header, nw):
    '''
    Purpose
    ----------
    Resolve and validate the PHI continuum wavelength index.

    Notes
    -----
    Missing `CONTPOS` selects wavelength index `0`. Invalid indices
    raise `ValueError`.
    '''

    continuum_index = int(header['CONTPOS'])-1 if 'CONTPOS' in header else 0
      
    if not 0 <= continuum_index < nw:
      raise ValueError(f'Invalid continuum index {continuum_index} for '
          f'{nw} wavelengths')
    
    return continuum_index

#*----------------------------------------------------------------------------*#

def phi_observation_timing(header, info):
    '''Store PHI observation start, end and duration in UTC.'''

    start = header.get('DATE-BEG')
    end = header.get('DATE-END')
    times = {}

    for label, value in [('BEG', start), ('END', end)]:

      if value is None:
        continue

      scale = str(header.get('TIMESYS', 'UTC')).strip().lower()
      time = parse_time(value, scale=scale)
      times[label] = time
      info[f'PHI_{label}'] = (time.utc.isot,
          f'PHI observation {label.lower()} in UTC')

    if len(times) == 2:
      duration = (times['END']-times['BEG']).to_value(u.s)
      info['PHI_DUR'] = (duration, '[s] observation duration')

#*----------------------------------------------------------------------------*#

def load_maps(phi_file, hmi_i0_file, phi_roi=None, report=False):
    '''
    Load the PHI continuum image and the HMI reference spatial World 
        Coordinate System (WCS).
    '''

    phi_info, hmi_info = fits.Header(), fits.Header()
    with fits.open(phi_file) as hdul:
      header = hdul[0].header.copy()

      data = phi_cube_view(hdul[0].data)
      continuum = phi_continuum_index(header, data.shape[0])

      phi_map = sunpy.map.Map(np.asarray(data[continuum, 0],
          dtype=np.float32), header)

      if phi_roi is not None:
        xmin, xmax, ymin, ymax = phi_roi
        ny_full, nx_full = phi_map.data.shape
        if not (0 <= xmin < xmax <= nx_full and
                0 <= ymin < ymax <= ny_full):
          raise ValueError('PHI ROI lies outside the PHI image')
        
        phi_map = phi_map.submap(
            bottom_left=u.Quantity([xmin, ymin], u.pixel),
            top_right=u.Quantity([xmax-1, ymax-1], u.pixel))

      ny, nx = phi_map.data.shape
      center_hpc = phi_map.pixel_to_world((nx-1)/2*u.pixel, (ny-1)/2*u.pixel)
      tx, ty = center_hpc.Tx.to_value(u.rad), center_hpc.Ty.to_value(u.rad)
      sin_rho = np.hypot(np.sin(ty), np.cos(ty)*np.sin(tx))
      ratio = sin_rho/np.sin(phi_map.rsun_obs.to_value(u.rad))
      phi_mu = np.sqrt(1-ratio*ratio) if 0 <= ratio <= 1 else np.nan
      common = frames.HeliographicStonyhurst(obstime=phi_map.date)
      center = center_hpc.make_3d().transform_to(common)

      observer = phi_map.observer_coordinate
      phi_info['PHI_LON'] = (observer.lon.to_value(u.deg),
          '[deg] PHI observer Stonyhurst longitude')
      phi_info['PHI_LAT'] = (observer.lat.to_value(u.deg),
          '[deg] PHI observer Stonyhurst latitude')
      phi_info['Y_ANGLE'] = (axis_angle_from_solar_north(phi_map, 'y'),
          '[deg] PHI +y CCW from solar north')
      
      solo_vr = header['OBS_VR']       # m/s
      phi_observation_timing(header, phi_info)

    with fits.open(hmi_i0_file) as hdul:
      ihdu = 1
      hmi_header = hdul[ihdu].header.copy()
      hmi_shape = hdul[ihdu].shape
      # Only HMI WCS is needed here
      hmi_map = sunpy.map.Map(np.zeros(hmi_shape, dtype=np.uint8), 
          hmi_header)

      observer = hmi_map.observer_coordinate
      # Evaluate HMI mu at the same PHI ROI center and common epoch.
      position = center.cartesian.xyz.to_value(u.m)
      hmi_position = observer.transform_to(common).cartesian.xyz.to_value(u.m)
      direction = hmi_position-position
      denominator = np.linalg.norm(position)*np.linalg.norm(direction)
      hmi_mu = (float(np.clip(np.dot(position, direction)/denominator, -1, 1))
          if np.isfinite(denominator) and denominator > 0 else np.nan)
      hmi_info['HMI_LON'] = (observer.lon.to_value(u.deg),
          '[deg] HMI observer Stonyhurst longitude')
      hmi_info['HMI_LAT'] = (observer.lat.to_value(u.deg),
          '[deg] HMI observer Stonyhurst latitude')
      hmi_info['X_ANGLE'] = (axis_angle_from_solar_north(hmi_map, 'x'),
          '[deg] Original HMI +x CCW from solar north')
      
    
    phi_time = parse_time(header['DATE-AVG'])
    hmi_time = parse_time(hmi_header['T_OBS'])
    phi_info['PHI_TIME'] = (phi_time.utc.isot, 'PHI DATE-AVG in UTC')
    hmi_info['HMI_TIME'] = (hmi_time.utc.isot, 'HMI T_OBS in UTC')
    phi_light_time = (header['DSUN_OBS']*u.m/c).to_value(u.s)
    hmi_light_time = (hmi_header['DSUN_OBS']*u.m/c).to_value(u.s)
    light_delay = hmi_light_time-phi_light_time
    observed_delay = (hmi_time-phi_time).to_value(u.s)

    
    if report:
      print('\nPHI ROI center (Stonyhurst):',
          f'longitude={center.lon.to_value(u.deg):.6f} deg,',
          f'latitude={center.lat.to_value(u.deg):.6f} deg')
      print(f'Center mu (cos heliocentric angle): PHI={phi_mu:.6f}, '
          f'HMI={hmi_mu:.6f}')
      if hmi_mu < 0:
        print('PHI ROI center is behind the solar limb as seen by HMI.')
      print('PHI observer (Stonyhurst):',
          f'longitude={phi_info["PHI_LON"]:.6f} deg,',
          f'latitude={phi_info["PHI_LAT"]:.6f} deg')
      print('PHI +y angle counterclockwise from solar north:',
          f'{phi_info["Y_ANGLE"]:.3f} deg')
      print('HMI observer (Stonyhurst):',
          f'longitude={hmi_info["HMI_LON"]:.6f} deg,',
          f'latitude={hmi_info["HMI_LAT"]:.6f} deg')
      print('HMI Stokes +Q axis counterclockwise from solar north (+x):',
          f'{hmi_info["X_ANGLE"] % 180:.3f} deg')
      print(f'Solar Orbiter radial velocity: {solo_vr/1000:.3f} km/s')
      print(f'\nPHI average observation time (DATE-AVG): {phi_time.utc.isot} UTC')
      print(f'HMI nominal observation time (T_OBS): {hmi_time.utc.isot} UTC')
      
      for label in ['BEG', 'END']:
        key = f'PHI_{label}'
        if key in phi_info:
          print(f'PHI observation {label.lower()}: {phi_info[key]} UTC')
        else:
          print(f'PHI observation {label.lower()}: unavailable in FITS header')
      if 'PHI_DUR' in phi_info:
        print(f'PHI observation duration: {phi_info["PHI_DUR"]:.3f} s')

      print(f'Sun-center light travel time: PHI={phi_light_time:.3f} s, '
            f'HMI={hmi_light_time:.3f} s')
      print('Time difference after Sun-center light-travel correction '
            f'(HMI - PHI): {observed_delay-light_delay:+.3f} s')

    return phi_map, hmi_map, {'PHI': phi_info, 'HMI': hmi_info}

#*----------------------------------------------------------------------------*#

def surface_visible_to_observer(surface, observer):
    '''
    Purpose
    ----------
    Test whether solar-surface points face the supplied observer.

    Parameters
    ----------
    surface : astropy.coordinates.SkyCoord
        Solar-surface positions, with an observation time defining the
        common coordinate frame used for the visibility test.
    observer : astropy.coordinates.SkyCoord
        Observer position, transformed to the surface's frame and epoch.

    Returns
    -------
    numpy.ndarray or numpy.bool_
        Boolean visibility mask with the surface positions' shape.
        Non-finite dot products are marked False.
    '''

    common = frames.HeliographicStonyhurst(obstime=surface.obstime)
    point = surface.transform_to(common).cartesian.xyz.to_value(u.m)
    obs = observer.transform_to(common).cartesian.xyz.to_value(u.m)

    # One singleton axis per surface dimension: 
    # boundary (3, 1), image (3, 1, 1).
    obs = obs.reshape((3,)+(1,)*(point.ndim - 1))
    dot = np.sum(point*(obs-point), axis=0)

    return np.isfinite(dot) & (dot>=0)

#*----------------------------------------------------------------------------*#

def project_phi_boundary(phi_map, hmi_map, edge_points=200):
    '''
    Purpose
    ----------
    Project the PHI image boundary onto HMI pixels for plotting,
        distinguishing visible and occulted solar-surface positions.

    Parameters
    ----------
    phi_map : sunpy.map.GenericMap
        PHI map defining the image boundary, spatial WCS and observer.
    hmi_map : sunpy.map.GenericMap
        HMI reference map defining the target WCS and observer.
    edge_points : int, optional
        Number of samples per edge, default 200. An additional copy of
        the first point closes the boundary.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        HMI pixel coordinates `(px, py)` and boolean masks
        `(visible, occulted)`, each with shape `(4*edge_points+1,)`.
        Coordinates refer to the full supplied HMI map.
    '''

    ny, nx = phi_map.data.shape
    t = np.linspace(0, 1, edge_points, endpoint=False)
    x, y = (nx-1)*t, (ny-1)*t

    edge_x = np.concatenate((x, np.full_like(y, nx-1),
        (nx-1)-x, np.zeros_like(y), [0]))
    edge_y = np.concatenate((np.zeros_like(x), y,
        np.full_like(x, ny-1), (ny-1)-y, [0]))

    phi_edge = phi_map.pixel_to_world(
        edge_x*u.pixel, edge_y*u.pixel).make_3d()
    
    hmi_frame = frames.Helioprojective(
        observer=hmi_map.observer_coordinate, obstime=hmi_map.date)
    
    hmi_edge = SkyCoord(phi_edge.transform_to(hmi_frame))
    edge_visible = surface_visible_to_observer(
        phi_edge, hmi_map.observer_coordinate)
    
    edge_px, edge_py = hmi_map.world_to_pixel(hmi_edge)
    px, py = edge_px.to_value(u.pixel), edge_py.to_value(u.pixel)
    finite = np.isfinite(px) & np.isfinite(py)

    return px, py, finite & edge_visible, finite & ~edge_visible

#*----------------------------------------------------------------------------*#

def checked_surface(phi_map, hmi_map, shift_yx=(0, 0)):
    '''Return solar-surface sampling positions, requiring visibility to HMI.'''

    ny, nx = phi_map.data.shape
    yy, xx = np.mgrid[0:ny, 0:nx]

    # Inverse sampling: an output shift samples the source at (y-dy, x-dx).
    surface = phi_map.pixel_to_world((xx-shift_yx[1])*u.pixel,
        (yy-shift_yx[0])*u.pixel).make_3d()
    
    visible = surface_visible_to_observer(
        surface, hmi_map.observer_coordinate)
    
    if not visible.all():
      invalid_count = int(np.count_nonzero(~visible))
      raise RuntimeError(
          f'{invalid_count} of {visible.size} PHI sampling points are '
          'off the solar disk or not visible to HMI. Alignment stopped; '
          'choose an ROI entirely within the jointly visible solar disk.')
    
    return surface

#*----------------------------------------------------------------------------*#

def sampling_grid(hmi_map, surface):
    '''
    Purpose
    ----------
    Map solar-surface positions to HMI pixels and find the HMI area to read.
    
    Parameters
    ----------
    hmi_map : sunpy.map.GenericMap
        HMI reference map defining the source WCS and observer.
    surface : astropy.coordinates.SkyCoord
        Solar-surface sampling positions, already checked for visibility.
    
    Returns
    -------
    tuple[tuple[numpy.ndarray, numpy.ndarray], tuple[int, int, int, int]]
        HMI sampling coordinates `(y, x)` relative to the selected HMI
        patch, and patch bounds `(x0, x1, y0, y1)` with exclusive 
        upper bounds.
    '''

    target = frames.Helioprojective(observer=hmi_map.observer_coordinate,
        obstime=hmi_map.date)

    hmi_coords = SkyCoord(surface.transform_to(target))

    x, y = hmi_map.world_to_pixel(hmi_coords)

    hx = np.asarray(x.to_value(u.pixel), dtype=np.float32)
    hy = np.asarray(y.to_value(u.pixel), dtype=np.float32)

    x0 = max(0, int(np.floor(hx.min()))-2)
    x1 = min(hmi_map.data.shape[1], int(np.ceil(hx.max()))+3)
    y0 = max(0, int(np.floor(hy.min()))-2)
    y1 = min(hmi_map.data.shape[0], int(np.ceil(hy.max()))+3)

    # convert them to patch-relative coordinates.
    # SciPy expects array-axis order (y, x), rather than WCS order (x, y).
    coords = (hy-y0, hx-x0)

    return coords, (x0, x1, y0, y1)

#*----------------------------------------------------------------------------*#

def viewing_geometry(phi_map, hmi_map):
    '''
    Purpose
    ----------
    Calculate the PHI-HMI angular separation at Sun center
        and the plane through both observers and Sun center.

    Parameters
    ----------
    phi_map : sunpy.map.GenericMap
        PHI map defining the target spatial WCS and observer.
    hmi_map : sunpy.map.GenericMap
        HMI map defining the second observer and observation time.

    Returns
    -------
    dict
        `sun_center_pixel_xy` gives the projected Sun center in local PHI
        pixels, which may lie outside a cropped image.
        `sun_center_angle_deg` gives the observer angular separation at
        Sun center in degrees.
        `viewing_plane_angle_from_y_deg` is the local tangent angle measured
        counterclockwise from image +y, in [0, 180) degrees (an unoriented
        line). Image +x points right and +y points up, as for origin='lower'.
        A degenerate viewing plane returns `None` for the viewing-plane
        intersection angle.
    '''

    common = frames.HeliographicStonyhurst(obstime=phi_map.date)

    op = phi_map.observer_coordinate.transform_to(
        common).cartesian.xyz.to_value(u.m)
    oh = hmi_map.observer_coordinate.transform_to(
        common).cartesian.xyz.to_value(u.m)

    lp, lh = op/np.linalg.norm(op), oh/np.linalg.norm(oh)
    # a cross b = ab sin(\theta), a dot b = ab cos(\theta)
    sun_center_angle = np.degrees(np.arctan2(
        np.linalg.norm(np.cross(lp, lh)), np.dot(lp, lh)))
    
    # Helioprojective Cartesian axes: 
    # x toward Sun center, y solar west, z solar north.
    frame = phi_map.coordinate_frame
    center = SkyCoord(0*u.arcsec, 0*u.arcsec, frame=frame)
    cx, cy = phi_map.world_to_pixel(center)
    xref, yref = float(cx.to_value(u.pixel)), float(cy.to_value(u.pixel))

    baseline = hmi_map.observer_coordinate.transform_to(
        frame).cartesian.xyz.to_value(u.m)
    ray = np.array([1., 0., 0.]) # phi - solar center 
    normal = np.cross(ray, baseline)
    norm = np.linalg.norm(normal)
    result = {'sun_center_pixel_xy': [xref, yref],
        'sun_center_angle_deg': sun_center_angle,
        'viewing_plane_angle_from_y_deg': None}
    
    # if not define a unique plane.
    if (np.linalg.norm(oh-op) <= 1e-12*max(np.linalg.norm(op), 
        np.linalg.norm(oh)) or norm <= 1e-12*np.linalg.norm(baseline)):
      return result
    
    normal /= norm
    tangent = np.cross(normal, ray)

    # Find two nearby image points on opposite sides of Sun center.
    points = []
    for offset in [-1e-7, 1e-7]:
      direction = ray*np.cos(offset)+tangent*np.sin(offset)
      x, y, z = direction
      # angle in xy plane
      tx = np.arctan2(y, x)*u.rad
      # Elevation above the xy plane
      ty = np.arctan2(z, np.hypot(x, y))*u.rad
      coord = SkyCoord(tx, ty, frame=frame)
      px, py = phi_map.world_to_pixel(coord)
      points.append((px.to_value(u.pixel), py.to_value(u.pixel)))

    # Their connecting line gives the local direction in the PHI image.
    x_minus, y_minus = points[0]
    x_plus, y_plus = points[1]
    dx = x_plus-x_minus
    dy = y_plus-y_minus
    length = np.hypot(dx, dy)
    
    if not np.isfinite(length) or length == 0:
      raise ValueError(
          'Cannot resolve viewing-plane intersection in the PHI WCS')
    
    # Counterclockwise from image +y; opposite directions define one line.
    result['viewing_plane_angle_from_y_deg'] = float(
        np.degrees(np.arctan2(-dx, dy)) % 180)

    return result

#*----------------------------------------------------------------------------*#

def project_channel(path, coords, bounds):
    '''
    Purpose
    ----------
    Sample one HMI Stokes image on the PHI spatial grid.
    
    Parameters
    ----------
    path : pathlib.Path
        Path to one HMI FITS image.
    coords : tuple[numpy.ndarray, numpy.ndarray]
        HMI patch coordinates `(y, x)` for every PHI pixel.
    bounds : tuple[int, int, int, int]
        HMI patch bounds `(x0, x1, y0, y1)`.
    
    Returns
    -------
    numpy.ndarray
        Bilinearly sampled `float32` image with the PHI image shape.
    '''

    x0, x1, y0, y1 = bounds

    with fits.open(path) as hdul:
      hdu = hdul[1]
      patch = np.asarray(hdu.section[y0:y1, x0:x1], dtype=np.float32)

    # SciPy expects array-axis order (y, x), rather than WCS order (x, y).
    #return map_coordinates(patch, coords, order=1,
    #    mode='constant', cval=np.nan).astype(np.float32)
    return map_coordinates(patch, coords, order=3,
        mode='constant', cval=np.nan).astype(np.float32)

#*----------------------------------------------------------------------------*#

def registration_features(image):
    '''
    Purpose
    ----------
    Extract local image contrast for PHI-HMI translation estimation.
    
    Parameters
    ----------
    image : numpy.ndarray
        Finite two-dimensional registration crop.
    
    Returns
    -------
    numpy.ndarray
        Full-resolution smoothed image with broad brightness trends removed.
    '''

    if not np.isfinite(image).all():
      raise ValueError('Registration image includes non-finite pixels; '
          'choose a smaller jointly visible ROI with finite data')

    smoothed = gaussian_filter(image.astype(np.float32), 1.5)

    # Suppress broad intensity trends
    return smoothed-gaussian_filter(smoothed, 10)

#*----------------------------------------------------------------------------*#

def feature_correlation(a, b, border=12):
    '''
    Purpose
    ----------
    Measure agreement between two registration feature images.
    
    Parameters
    ----------
    a : numpy.ndarray
        Reference PHI feature image.
    b : numpy.ndarray
        HMI feature image on the same grid.
    border : int, optional
        Pixels excluded from each edge; default is `12`.
    
    Returns
    -------
    float
        Pearson correlation coefficient within the cropped interior.
    '''

    if min(a.shape) <= 2 * border:
      raise ValueError('Registration ROI is too small')

    return float(np.corrcoef(a[border:-border, border:-border].ravel(),
        b[border:-border, border:-border].ravel())[0, 1])

#*----------------------------------------------------------------------------*#

def measure_shift(reference, moving, max_shift_pixels=120):
    '''
    Purpose
    ----------
    Estimate the residual HMI translation after geometric reprojection.
    
    Parameters
    ----------
    reference, moving : numpy.ndarray
        PHI and projected HMI feature images from registration_features().
    max_shift_pixels : float, optional
        Maximum absolute shift per spatial axis, default 120 PHI pixels.

    Returns
    -------
    tuple[numpy.ndarray, float]
        Shift `(dy, dx)` in PHI pixels to apply to HMI, followed by
        the feature correlation before registration.
    '''

    if not np.isfinite(max_shift_pixels) or max_shift_pixels <= 0:
      raise ValueError("max_shift_pixels must be finite and positive")
    

    shift, _, _ = phase_cross_correlation(
        reference, moving, upsample_factor=20, normalization=None)
    
    shift_yx = np.asarray(shift, dtype=float)

    if (not np.isfinite(shift_yx).all() 
        or np.any(np.abs(shift_yx) > max_shift_pixels)):
      
      raise RuntimeError(f'Unexpected registration shift (dy, dx): '
          f'{shift_yx}; limit is {max_shift_pixels} PHI pixels. '
          'Inspect alignment before increasing it.')

    return shift_yx, feature_correlation(reference, moving)

#*----------------------------------------------------------------------------*#

def run_pipeline(phi_file, hmi_i0_file,
      registration_roi=None,
      max_shift_pixels=150,
      imformation_file='alignment.dat'):
    '''
    Purpose
    ----------
    Register all HMI Stokes channels onto the PHI spatial grid.
    
    Parameters
    ----------
    phi_file : pathlib.Path or str
        PHI Stokes FITS file.
    hmi_i0_file : pathlib.Path or str
        HMI I0 FITS file whose timestamp selects the 24 HMI channels.
    registration_roi : tuple[int, int, int, int] or None, optional
        PHI bounds `(xmin, xmax, ymin, ymax)` in the original image.
        If absent, register the full PHI field of view; otherwise use
        only the specified region.
    max_shift_pixels : float, optional
        Maximum absolute registration shift per axis, default 150 pixels.
    imformation_file : pathlib.Path or str, optional
        Text file storing observer positions, times, velocities and 
        viewing angles. Default is `alignment.dat`; each run overwrites 
        this file.

    Returns
    -------
    dict
        Registration statistics plus `hmi_cube` in wavelength/Stokes/y/x
        order, `raw_i0`, `shift_yx`, and `geometry`. The registered
        I0 image is available as `hmi_cube[0, 0]`. `observation_headers`
        carries the source observation values computed by `load_maps`
        for reuse during FITS export.
    '''

    imformation_file = Path(imformation_file)
    imformation_file.parent.mkdir(parents=True, exist_ok=True)
    terminal = sys.stdout

    class DiagnosticOutput:
      '''Write diagnostics to the terminal and the open DAT file.'''

      def write(self, text):
        terminal.write(text)
        return report.write(text)

      def flush(self):
        terminal.flush()
        report.flush()

    with imformation_file.open('w', encoding='utf-8') as report:
      with redirect_stdout(DiagnosticOutput()):
        return _run_pipeline(phi_file, hmi_i0_file, registration_roi,
            max_shift_pixels)

#*----------------------------------------------------------------------------*#

def _run_pipeline(phi_file, hmi_i0_file, registration_roi,
        max_shift_pixels):
    '''Run the calculation with diagnostics routed by run_pipeline.'''

    phi_file = Path(phi_file)
    hmi_i0_file = Path(hmi_i0_file)

    files = hmi_files(hmi_i0_file)

    phi_map, hmi_map, observation_headers = load_maps(phi_file, hmi_i0_file,
        phi_roi=registration_roi, report=True)
    
    ny, nx = phi_map.data.shape

    geometry = viewing_geometry(phi_map, hmi_map)
    
    print(f'\nPHI-HMI angular separation at Sun center: '
        f'{geometry["sun_center_angle_deg"]:.6f} deg')
    
    viewing_plane_angle = geometry['viewing_plane_angle_from_y_deg']

    geometry['vpnorth_deg'] = (
        observation_headers['PHI']['Y_ANGLE']+viewing_plane_angle
        if viewing_plane_angle is not None else None)
    if viewing_plane_angle is None:
      print('Viewing-plane intersection line angle counterclockwise '
          'from PHI +y: undefined')
      
      print('Viewing-plane intersection angle counterclockwise from '
          'solar north (VPNORTH): undefined')
      
    else:
      print('Viewing-plane intersection line angle counterclockwise '
          '\n   from PHI +y: '
          f'{viewing_plane_angle:.6f} deg')
      
      vpnorth = geometry['vpnorth_deg']

      print('Viewing-plane intersection angle counterclockwise '
          f'\n   from solar north (VPNORTH): {vpnorth:.6f} deg')

    surface = checked_surface(phi_map, hmi_map)
    coords, bounds = sampling_grid(hmi_map, surface)

    raw_i0 = project_channel(files[0, 'I'], coords, bounds)
    
    reference = registration_features(phi_map.data)
    moving = registration_features(raw_i0)
    shift_yx, before = measure_shift(reference, moving,
        max_shift_pixels=max_shift_pixels)
    
    registered_surface = checked_surface(phi_map, hmi_map, shift_yx)
    registered_coords, registered_bounds = sampling_grid(
        hmi_map, registered_surface)
    
    registered_i0 = project_channel(
        files[0, 'I'], registered_coords, registered_bounds)

    after = feature_correlation(
        reference, registration_features(registered_i0))
    
    print('\nHMI shift on PHI grid (dy, dx): '
          f'{shift_yx[0]:.2f}, {shift_yx[1]:.2f} pixels')
    print(f'Feature correlation: {before:.3f} -> {after:.3f}')

    cube = np.empty((6, 4, ny, nx), dtype=np.float32)

    for w in range(6):
      for si, s in enumerate(STOKES_ORDER):
        if (w, s) == (0, 'I'):
          cube[w, si] = registered_i0
        else:
          cube[w, si] = project_channel(files[w, s], registered_coords, 
              registered_bounds)
          
    return {'shift_yx': shift_yx, 'geometry': geometry,
        'observation_headers': observation_headers,
        'hmi_cube': cube, 'raw_i0': raw_i0}

#*----------------------------------------------------------------------------*#

def wsxy_header(source, source_file, phi_header, roi_xyxy, hmi_v_sign=1):
    '''
    Purpose
    ----------
    Build a FITS header for a Stokes cube on the cropped PHI grid.

    Parameters
    ----------
    source : str
        Source instrument, `PHI` or `HMI`.
    source_file : pathlib.Path or str
        Original FITS file recorded in the output header.
    phi_header : astropy.io.fits.Header
        Original PHI header defining the output spatial WCS.
    roi_xyxy : tuple[int, int, int, int]
        Original PHI bounds `(xmin, xmax, ymin, ymax)` with exclusive
        upper bounds.
    hmi_v_sign : int, optional
        Multiplier already applied to HMI Stokes V; default is `1`.

    Returns
    -------
    astropy.io.fits.Header
        Header with FITS axes `(wavelength, Stokes, x, y)`.
    '''

    if source not in ('PHI', 'HMI'):
      raise ValueError(f'Unknown source instrument: {source}')
    
    xmin, xmax, ymin, ymax = roi_xyxy
    header = fits.Header()
    header['AXORDER'] = 'WAVE, STOKES, X, Y'
    header['CTYPE1'] = 'Wavelength'
    header['CRPIX1'] = 1.0
    header['CRVAL1'] = 0.0
    header['CDELT1'] = 1.0
    header['CTYPE2'] = 'STOKES'
    header['CRPIX2'] = 1.0
    header['CRVAL2'] = 1.0
    header['CDELT2'] = 1.0

    # Original PHI spatial FITS axes 1/2 become axes 3/4.
    for old, new in ((1, 3), (2, 4)):
      for key in ('CTYPE', 'CUNIT', 'CRVAL', 'CDELT'):
        header[f'{key}{new}'] = phi_header[f'{key}{old}']

    header['CRPIX3'] = phi_header['CRPIX1']-xmin
    header['CRPIX4'] = phi_header['CRPIX2']-ymin

    for old_i, new_i in ((1, 3), (2, 4)):
      for old_j, new_j in ((1, 3), (2, 4)):
        header[f'PC{new_i}_{new_j}'] = phi_header.get(f'PC{old_i}_{old_j}', 
            float(old_i == old_j))
            
    for key in ('DATE-OBS', 'DSUN_OBS', 'CRLN_OBS', 'CRLT_OBS', 'RSUN_REF'):
      if key in phi_header:
        header[key] = phi_header[key]

    header['XMIN'] = (xmin, 'Original PHI x start, inclusive')
    header['XMAX'] = (xmax, 'Original PHI x stop, exclusive')
    header['YMIN'] = (ymin, 'Original PHI y start, inclusive')
    header['YMAX'] = (ymax, 'Original PHI y stop, exclusive')
    header['STKORD'] = (STOKES_ORDER, 'Stokes order')
    header['ORIGINST'] = (source, 'Original instrument')
    header['SRCFILE'] = Path(source_file).name
    header['VSIGN'] = (hmi_v_sign if source == 'HMI' else 1,
        'V multiplier relative to source Stokes data')
    header['QUBASIS'] = ('SOURCE', 
        'Q/U reference basis has not been rotated')
    header.add_history('Spatial grid is the cropped PHI grid; '
        'wavelength axis is index only.')
    
    return header

#*----------------------------------------------------------------------------*#

def export_aligned_fits(phi_file, hmi_i0_file, output_dir,
        registration_roi, registration_result, hmi_v_sign=-1):
    '''
    Purpose
    ----------
    Write the cropped PHI and registered HMI Stokes cubes as FITS files.

    Parameters
    ----------
    phi_file : pathlib.Path or str
        Original PHI Stokes FITS file.
    hmi_i0_file : pathlib.Path or str
        HMI I0 reference file used by `run_pipeline`.
    output_dir : pathlib.Path or str
        Directory receiving `phi_wsxy_YYYYMMDD_HHMM.fits` and
        `hmi_wsxy_YYYYMMDD_HHMM.fits`, using each instrument's UTC time.
    registration_roi : tuple[int, int, int, int] or None
        Original PHI bounds `(xmin, xmax, ymin, ymax)` with exclusive
        upper bounds, matching the pipeline result. `None` exports
        the full PHI field of view.
    registration_result : dict
        Result returned by `run_pipeline`.
    hmi_v_sign : int, optional
        Multiplier applied to HMI Stokes V; default `-1` preserves the
        existing notebook convention.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Paths to the PHI and HMI FITS files, respectively.
    '''

    phi_file = Path(phi_file)
    hmi_i0_file = Path(hmi_i0_file)
    output_dir = Path(output_dir)

    hmi_cube = registration_result['hmi_cube']

    with fits.open(phi_file) as hdul:

      phi_header = hdul[0].header.copy()
      phi_cube = phi_cube_view(hdul[0].data)

      if registration_roi is None:
        ny_full, nx_full = phi_cube.shape[2:]
        registration_roi = (0, nx_full, 0, ny_full)

      xmin, xmax, ymin, ymax = registration_roi

      phi_roi = np.array(phi_cube[:, :, ymin:ymax, xmin:xmax],
          dtype=np.float32)

    if (phi_roi.shape != hmi_cube.shape
        or phi_roi.shape[2:] != (ymax-ymin, xmax-xmin)):
      
      raise ValueError(f'PHI and HMI cube shapes differ: '
          f'{phi_roi.shape} vs {hmi_cube.shape}, or do not match the ROI')

    phi_wsxy = phi_roi.transpose(2, 3, 1, 0)
    
    hmi_wsxy = np.array(hmi_cube.transpose(2, 3, 1, 0),
        dtype=np.float32)
    
    hmi_wsxy[:, :, 3, :] *= hmi_v_sign

    observation_headers = registration_result['observation_headers']

    phi_output_header = wsxy_header(
        'PHI', phi_file, phi_header, registration_roi)
    
    phi_output_header.update(observation_headers['PHI'])

    phi_output_header['VPANGLE'] = (
        registration_result['geometry']['viewing_plane_angle_from_y_deg'],
        '[deg] Plane CCW from PHI +y, mod 180')

    phi_output_header['VPNORTH'] = (
        registration_result['geometry']['vpnorth_deg'],
        '[deg] Y_ANGLE + VPANGLE, CCW from solar north')

    hmi_output_header = wsxy_header('HMI', hmi_i0_file, phi_header,
        registration_roi, hmi_v_sign=hmi_v_sign)
    hmi_output_header.update(observation_headers['HMI'])

    output_dir.mkdir(parents=True, exist_ok=True)

    phi_stamp = parse_time(
        phi_output_header['PHI_TIME']).utc.strftime('%Y%m%d_%H%M')
    hmi_stamp = parse_time(
        hmi_output_header['HMI_TIME']).utc.strftime('%Y%m%d_%H%M')
    
    phi_fits = output_dir / f'phi_wsxy_{phi_stamp}.fits'
    hmi_fits = output_dir / f'hmi_wsxy_{hmi_stamp}.fits'

    fits.writeto(phi_fits, phi_wsxy, phi_output_header, overwrite=True)
    
    fits.writeto(hmi_fits, hmi_wsxy, hmi_output_header, overwrite=True)

    return phi_fits, hmi_fits

#*----------------------------------------------------------------------------*#

def export_phi_wavelength_fits(phi_file, output_dir):
    '''
    Purpose
    ----------
    Export PHI wavelength samples from its FITS metadata.

    Parameters
    ----------
    phi_file : pathlib.Path or str
        PHI Stokes FITS file with per-sample `WAVELNxx` keywords or
        `PHI_FG_setWavelength` values in its per-image table.
    output_dir : pathlib.Path or str
        Directory receiving `phi_wavelength_YYYYMMDD_HHMM.fits`, using
        the PHI DATE-AVG observation time in UTC.

    Returns
    ----------
    pathlib.Path
        Path to the wavelength FITS file.

    Notes
    ----------
    `WAVELNxx` values in the primary header are used when available. 
    Otherwise, filtergraph setpoints (in mAng) from `PHI_FG_setWavelength` 
    in `PHI_PERIMAGE_information` are used.
    '''

    phi_file = Path(phi_file)
    output_dir = Path(output_dir)

    with fits.open(phi_file) as hdul:
      source_header = hdul[0].header
      stamp = parse_time(source_header['DATE-AVG']).utc.strftime('%Y%m%d_%H%M')
      nw = phi_cube_view(hdul[0].data).shape[0]
      keys = [key for key in source_header
          if key.startswith('WAVELN') and key[6:].isdigit()]

      if keys:
        expected_keys = [f'WAVELN{i:02d}' for i in range(1, nw + 1)]
        if set(keys) != set(expected_keys) or int(
                source_header.get('WAVENUM', nw)) != nw:
          raise ValueError(
              'PHI wavelength keywords are incomplete or inconsistent')
        
        if source_header.get('WAVEUNIT', '').lower() not in (
                'angstrom', 'angstroms'):
          raise ValueError('Unsupported WAVELN wavelength unit')
        
        wavelengths = np.array([source_header[key] for key in expected_keys],
            dtype=np.float64)
        wavelength_source = 'WAVELN'

      else:
        table = hdul['PHI_PERIMAGE_information']
        column = 'PHI_FG_setWavelength'

        if table.columns[column].unit != 'mAng':
          
          raise ValueError(
              'PHI filtergraph wavelength settings are unavailable')
        
        settings = np.asarray(table.data[column], dtype=np.float64)

        groups = settings.reshape(nw, 4)
        if np.any(np.ptp(groups, axis=1) > 1):
          raise ValueError(
              'PHI filtergraph settings vary within a Stokes group')
        
        wavelengths = groups[:, 0]/1000  # mAng -> angstrom
        wavelength_source = 'FG_SET'

      if not np.isfinite(wavelengths).all():
        raise ValueError('PHI wavelength values must be finite')

      header = fits.Header()
      header['SRCFILE'] = phi_file.name
      header['BUNIT'] = 'angstrom'
      header['WVSRC'] = (wavelength_source, 'Source of wavelength samples')

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f'phi_wavelength_{stamp}.fits'

    fits.writeto(path, wavelengths, header, overwrite=True)

    return path

#*----------------------------------------------------------------------------*#
