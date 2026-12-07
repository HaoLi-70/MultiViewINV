
#*----------------------------------------------------------------------------*#
'''
Module:
----------
    Read and analyze the current MultiViewINV native-endian SMPL samples,
    including marginal posterior plots with optional broken axes.
'''

#*----------------------------------------------------------------------------*#

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from matplotlib.ticker import MaxNLocator

#*----------------------------------------------------------------------------*#

SAMPLE_MAGIC = b'SMPL'
SAMPLE_RECORD_INTS = 3
NUM_LINES = 20
NUM_REGIONS = 20
MAX_VIEWS = 20
MAX_VIEW_MODEL_PARAMS = 4+3*NUM_LINES+2*NUM_REGIONS
MAX_MODEL_PARAMS = 3+MAX_VIEWS*(MAX_VIEW_MODEL_PARAMS-3)
SAMPLE_META_OFFSET = MAX_MODEL_PARAMS+7
SAMPLE_VIEW_OFFSET = SAMPLE_META_OFFSET+7
SAMPLE_HEADER_INTS = SAMPLE_VIEW_OFFSET+2*MAX_VIEWS
INT_SIZE = 4
FLOAT_SIZE = 4

#*----------------------------------------------------------------------------*#

def empty_gap_limits(values, gap_fraction=0.20, min_side_fraction=0.01):
    '''
    Purpose
    ----------
    Find the data ranges on either side of a large sample-free interval.

    Parameters
    ----------
    values : one-dimensional array-like
        Finite sample values with more than twenty elements.
    gap_fraction : float, optional
        Minimum gap size as a fraction of the full sample range.
    min_side_fraction : float, optional
        Minimum fraction of samples on either side of a candidate gap.
        Must not exceed (len(values)//2)/len(values).

    Returns
    -------
    list of two (float, float) tuples or None
        Left and right data limits without padding, or None when no break
        is suitable.
    '''

    ordered = np.sort(values)
    span = ordered[-1]-ordered[0]
    if span == 0:
      return None
    
    min_count = int(np.ceil(min_side_fraction*ordered.size))
    start, stop = min_count-1, ordered.size-min_count
    gaps = ordered[start+1:stop+1]-ordered[start:stop]
    split = start+np.argmax(gaps)
    gap = ordered[split+1]-ordered[split]

    if gap <= gap_fraction*span:
      return None
    
    return [(ordered[0], ordered[split]), (ordered[split+1], ordered[-1])]

#*----------------------------------------------------------------------------*#

def _marginal_histograms(values, bins, break_gaps, gap_fraction, 
        min_side_fraction):
    '''
    Purpose
    ----------
    Build independently binned densities for each displayed marginal panel.

    Parameters
    ----------
    values : one-dimensional array-like
        Samples ordered by generation, then chain.
    bins : int
        Approximate total bin count across panels.
    break_gaps : bool
        Enable detection of a large sample-free interval.
    gap_fraction, min_side_fraction : float
        Gap detection thresholds.

    Returns
    -------
    tuple
        List of (density, edges) pairs and optional broken-axis limits.
    '''

    samples = np.asarray(values, dtype=float)
    
    limits = None
    if break_gaps:
      limits = empty_gap_limits(samples, gap_fraction=gap_fraction,
          min_side_fraction=min_side_fraction)

    if limits is None:
      intervals = [None]
      panel_bins = [bins]
    else:
      intervals = limits
      widths = np.array([upper-lower for lower, upper in limits])
      total_width = widths.sum()
      fractions = widths/total_width
      panel_bins = np.maximum(1, np.rint(bins*fractions).astype(int))

    panels = []
    for interval, count in zip(intervals, panel_bins):
      if interval is not None:
        selected = samples[(samples >= interval[0]) & 
            (samples <= interval[1])]
      else:
        selected = samples
      counts, edges = np.histogram(selected, bins=count)
      panels.append((counts/(samples.size*np.diff(edges))*100, edges))

    if limits is not None:
      gap = panels[1][1][0]-panels[0][1][-1]
      limits = []

      for density, edges in panels:
        span = edges[-1]-edges[0]
        pad = min(gap/4, max(0.08*span, span/density.size))
        limits.append((edges[0]-pad, edges[-1]+pad))

    return panels, limits

#*----------------------------------------------------------------------------*#

def _set_posterior_ticks(axis, limits, index, split):
    '''
    Set posterior ticks, leaving space beside an axis break.
    '''

    if split:
      low, high = limits
      ticks = MaxNLocator(nbins=3).tick_values(low, high)
      margin = (high-low)/5
      ticks = ticks[high-ticks >= margin] if index == 0 else ticks[
          ticks-low >= margin]
      axis.set_ticks(ticks)
    else:
      axis.set_major_locator(MaxNLocator(nbins=5))

#*----------------------------------------------------------------------------*#

def _posterior_sigma_groups(values, split, bins, min_side_fraction):
    '''
    Split at a specified boundary or a deep valley between two main peaks.
    '''

    if split is None:
      return [values]

    if isinstance(split, str):
      if split != 'auto':
        raise ValueError(
          "sigma_split must be 'auto', None, or a finite number")

      counts, edges = np.histogram(values, bins=max(40, bins))
      smooth = gaussian_filter1d(counts.astype(float), sigma=1)
      peaks, _ = find_peaks(np.pad(smooth, 1), prominence=0.1*smooth.max())
      peaks = peaks-1

      if peaks.size < 2:
        return [values]
      
      left, right = np.sort(peaks[np.argsort(smooth[peaks])[-2:]])
      valley = smooth[left:right+1]

      if valley.min() > 0.5*min(smooth[left], smooth[right]):
        return [values]
      
      minima = np.flatnonzero(valley == valley.min())
      index = left+int((minima[0]+minima[-1])/2)
      split = (edges[index]+edges[index+1])/2
      fraction = np.mean(values < split)

      if min(fraction, 1-fraction) < min_side_fraction:
        return [values]

    if not np.isscalar(split) or not np.isfinite(split):
      raise ValueError('sigma_split must be a finite number')
    
    groups = [values[values < split], values[values >= split]]

    if any(group.size == 0 for group in groups):
      raise ValueError('sigma_split must leave samples on both sides')
    
    return groups

#*----------------------------------------------------------------------------*#

def plot_marginal_posterior(ax, values, bins=40, break_empty_gaps=True, 
        gap_fraction=0.20, min_side_fraction=0.01, units=None, yloc=-0.15,
        labelleft=True, labelbottom=True, show_sigma=False, 
        color='grey', color_sigma='blue', sigma_split='auto'):
    '''
    Purpose
    ----------
    Plot one parameter's marginal posterior in the supplied axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes in which to draw the posterior.
    values : one-dimensional array-like
        Pandas Series ordered by generation, then chain; its name supplies
        the x-axis label.
    bins : int, optional
        Approximate total bin count. Default is 40.
        Broken panels share bins in proportion to their interval widths.
    break_empty_gaps : bool, optional
        Break the x-axis at one large sample-free interval. Default is True.
    gap_fraction, min_side_fraction : float, optional
        Gap detection thresholds; defaults are 0.20 and 0.01.
    units : str, optional
        Unit text appended to the parameter name.
    show_sigma : bool, optional
        Mark the central 68.27% posterior credible interval with vertical
        dashed lines and display its width. Default is False. Broken panels
        use quantiles conditional on each panel's samples.
    sigma_split : {'auto', None} or float, optional
        Split an unbroken panel's samples for interval statistics only.
        Default 'auto' uses a smoothed histogram to find the two main peaks
        and splits at their valley when its density is at most half the
        smaller peak and both groups satisfy min_side_fraction. A number
        specifies the boundary explicitly; None disables this splitting.
        Axis layout and histogram density are unaffected.

    Returns
    -------
    sigma_intervals : list of numpy.ndarray
        Conditional credible limits for each group, from left to right.
        Each array contains [lower, upper, upper-lower]. Empty when
        show_sigma is False. Values have the input data's units.
    '''

    if units is not None:
      xlabel = values.name+' ['+units+']'
      ylabel = 'Probability density  [% '+units+r'$^{-1}$]'
    else:
      xlabel = values.name
      ylabel = 'Probability density  [%]'
    
    histograms, limits = _marginal_histograms(values, bins, 
        break_empty_gaps, gap_fraction, min_side_fraction)

    if limits is None:
      panel_axes = [ax]
      ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

    else:
      ax.set_axis_off()
      left = ax.inset_axes([0, 0, 0.48, 1])
      right = ax.inset_axes([0.52, 0, 0.48, 1], sharey=left)
      
      panel_axes = [left, right]
      left.spines['right'].set_visible(False)
      right.spines['left'].set_visible(False)

      left.tick_params(axis='y', which='both', right=False, labelright=False)
      right.tick_params(axis='y', which='both', left=False, labelleft=False)
      
      for panel, edge in ((left, 1), (right, 0)):
        for height in (0, 1):
          panel.plot([edge-0.025, edge+0.025], [height-0.02, height+0.02],
              transform=panel.transAxes, color='black', lw=1, clip_on=False)

    sigma_intervals = []
    if show_sigma:
      data = np.asarray(values, dtype=float)

    for index, panel in enumerate(panel_axes):
      density, edges = histograms[index]
      panel.stairs(density, edges, fill=True, color=color)

      if show_sigma:
        selected = data
        if limits is not None:
          selected = data[(data >= edges[0]) & (data <= edges[-1])]
        groups = ([selected] if limits is not None else
            _posterior_sigma_groups(selected, sigma_split, bins,
                min_side_fraction))
        for group in groups:
          lower, upper = np.quantile(group, [0.1586552539, 0.8413447461])
          sigma_intervals.append(np.array([lower, upper, upper-lower]))
          panel.axvline(lower, color='black', linestyle='--', linewidth=1)
          panel.axvline(upper, color='black', linestyle='--', linewidth=1)
          unit_label = ' '+units if units is not None else ''

          panel.text((upper+lower)/2, 0.15, f'{upper-lower:.3g}{unit_label}',
              transform=panel.get_xaxis_transform(), ha='center', va='top',
              c=color_sigma,
              fontsize=plt.rcParams['axes.labelsize'], clip_on=False)

      if limits is not None:
        #low, high = limits[index]
        _set_posterior_ticks(panel.xaxis, limits[index], index, True)
        panel.set_xlim(*limits[index])

      #panel.tick_params(axis='x', bottom=True, labelbottom=True,
      #    labelsize=plt.rcParams['xtick.labelsize'])

    if labelleft:
      panel_axes[0].set_ylabel(ylabel)

    if labelbottom:
      if limits is None:
        ax.set_xlabel(xlabel)
      else:
        ax.text(0.5, yloc, xlabel,
          transform=ax.transAxes,
          ha='center', va='top',
          fontsize=plt.rcParams['axes.labelsize'],
          clip_on=False)
        
    return sigma_intervals

#*----------------------------------------------------------------------------*#

def plot_corner_posteriors(samples, bins=40, names=None,
                           break_empty_gaps=True, gap_fraction=0.20,
                           min_side_fraction=0.01,
                           units=None, fontsize=12):
    '''
    Purpose
    ----------
    Plot marginal and pairwise posteriors with consistent optional axis 
    breaks.

    Parameters
    ----------
    samples : pandas.DataFrame
        Parameter columns ordered by generation, then chain.
    names : sequence of str, optional
        Columns to plot, in order; defaults to the first six parameter
        columns. log_likelihood is excluded.
    bins : int, optional
        Total bin count per parameter axis for marginal and pairwise plots.
        Default is 40. Broken intervals share bins in proportion to their
        widths, with at least one bin each; use bins >= 2 for broken axes.
    break_empty_gaps : bool, optional
        Compress one large empty interval per parameter on both plot axes.
    gap_fraction, min_side_fraction : float, optional
        Gap detection thresholds passed to empty_gap_limits().
    units : str, optional
        Common unit text appended to parameter labels.
    fontsize : float, optional
        Font size for ticks, axis labels, titles and offset text. Default is 12.

    Returns
    -------
    matplotlib.figure.Figure
        Corner figure ready for display or saving.
    '''

    if names is None:
      names = [name for name in samples.columns 
              if name != 'log_likelihood'][:6]
    else:
      names = [name for name in names if name != 'log_likelihood']

    labels = {name: name+' ['+units+']' if units is not None else name
              for name in names}
    
    values, histograms, ranges, grids = {}, {}, {}, {}

    for name in names:
      data = samples[name].to_numpy(dtype=float)
      panels, limits = _marginal_histograms(data, bins,
          break_empty_gaps, gap_fraction, 
          min_side_fraction)
      
      values[name] = data
      histograms[name] = panels
      ranges[name] = limits or [(panels[0][1][0], panels[0][1][-1])]
      grid_counts = [bins]

      if limits is not None:
        widths = [upper-lower for lower, upper in limits]
        left_count = int(np.rint(bins*widths[0]/sum(widths)))
        left_count = min(bins-1, max(1, left_count))
        grid_counts = [left_count, bins-left_count]

      grids[name] = [np.linspace(*lim, count+1)
          for lim, count in zip(ranges[name], grid_counts)]

    n = len(names)

    fig = plt.figure(figsize=(2.8*n, 2.8*n))
    try:
      outer = fig.add_gridspec(n, n, left=0.10, right=0.98,
          bottom=0.10, top=0.95, wspace=0.15, hspace=0.15)
    
      for row in range(n):
        for col in range(row+1):
          xname, yname = names[col], names[row]
          xranges = ranges[xname]
          yranges = [None] if row == col else ranges[yname]
          inner = outer[row, col].subgridspec(len(yranges), len(xranges),
              wspace=0.08, hspace=0.08)
          
          panel_axes = []

          if row > col:
            x, y = values[xname], values[yname]
            xedges = np.concatenate(grids[xname])
            yedges = np.concatenate(grids[yname])
            counts, _, _ = np.histogram2d(x, y, bins=(xedges, yedges))
            pieces = []
            ys = 0
            
            for ye in grids[yname]:
              xs = 0
              for xe in grids[xname]:
                density = counts[xs:xs+len(xe)-1, ys:ys+len(ye)-1]
                density = density/(x.size*np.diff(xe)[:, None]
                                    *np.diff(ye)[None, :])
                pieces.append(density)
                xs += len(xe)
              ys += len(ye)

            norm = Normalize(vmin=0, vmax=max(p.max() for p in pieces) or 1)

          for yi, ylim in enumerate(yranges):
            for xi, xlim in enumerate(xranges):
              ax = fig.add_subplot(inner[len(yranges)-1-yi, xi])
              panel_axes.append(ax)

              if row == col:
                density, edges = histograms[xname][xi]
                ax.stairs(density, edges, fill=True, alpha=0.75)

              else:
                xe, ye = grids[xname][xi], grids[yname][yi]
                density = pieces[yi*len(xranges)+xi]

                ax.pcolormesh(xe, ye, np.ma.masked_equal(density.T, 0),
                              cmap='Blues', norm=norm, shading='flat')
                
                _set_posterior_ticks(ax.yaxis, ylim, yi, len(yranges) > 1)
                ax.set_ylim(*ylim)

              _set_posterior_ticks(ax.xaxis, xlim, xi, len(xranges) > 1)
              ax.set_xlim(*xlim)
              ax.tick_params(which='both', labelsize=fontsize,
                             labelbottom=(row == n-1 and yi == 0),
                             labelleft=(xi == 0 and (col == 0 or row == col)))
              
              ax.xaxis.get_offset_text().set_fontsize(fontsize)
              ax.yaxis.get_offset_text().set_fontsize(fontsize)
              for side, active in [('left', xi > 0), 
                  ('right', xi < len(xranges)-1), ('bottom', yi > 0), 
                  ('top', yi < len(yranges)-1)]:
                if not active:
                  continue

                ax.spines[side].set_visible(False)
                ax.tick_params(which='both', **{side: False, 
                    'label'+side: False})
                
                for end in (0, 1):
                  # Mark breaks only on the outside of the combined panel.
                  if side in ('left', 'right'):
                    if (end == 0 and yi > 0) or (end == 1 
                        and yi < len(yranges)-1):
                      continue
                    xx = 0 if side == 'left' else 1
                    yy = end
                  else:
                    if (end == 0 and xi > 0) or (end == 1 
                        and xi < len(xranges)-1):
                      continue
                    xx = end
                    yy = 0 if side == 'bottom' else 1

                  ax.plot([xx-0.025, xx+0.025], [yy-0.025, yy+0.025],
                              transform=ax.transAxes, color='black', 
                              lw=1, clip_on=False)
                  
          box = outer[row, col].get_position(fig)
          if row == n-1:
            panel_axes[0].annotate(labels[xname],
                xy=((box.x0+box.x1)/2, box.y0), xycoords=fig.transFigure,
                xytext=(0, -2.5*fontsize), textcoords='offset points',
                ha='center', va='top', fontsize=fontsize, 
                annotation_clip=False)
            
          if col == 0 and row > 0:
            panel_axes[0].annotate(labels[yname],
                xy=(box.x0, (box.y0+box.y1)/2), xycoords=fig.transFigure,
                xytext=(-3.5*fontsize, 0), textcoords='offset points',
                ha='right', va='center', rotation=90,
                fontsize=fontsize, annotation_clip=False)

          if row == col:
            ymax = max(density.max() for density, edges 
                in histograms[xname])
            
            for ax in panel_axes:
              ax.set_ylim(0, 1.05*ymax if ymax > 0 else 1)
              ax.tick_params(axis='y', which='both', left=False, right=False,
                  labelleft=False, labelright=False)
              ax.yaxis.get_offset_text().set_visible(False)

            panel_axes[0].annotate(labels[xname],
                xy=((box.x0+box.x1)/2, box.y1), xycoords=fig.transFigure,
                xytext=(0, 6), textcoords='offset points',
                ha='center', va='bottom', fontsize=fontsize, 
                annotation_clip=False)
            
    except Exception:
      plt.close(fig)
      raise

    return fig

#*----------------------------------------------------------------------------*#

class SampleFile:
    '''
    Purpose
    ----------
    Read a sample file written by the current C program.
    '''

    def __init__(self, path):
      '''
      Validate the binary header and resolve the stored parameter names.
      '''

      self.path = Path(path)
      self.int_dtype = np.dtype('=i4')
      self.header = np.fromfile(self.path, dtype=self.int_dtype,
          count=SAMPLE_HEADER_INTS)

      if self.header[:1].tobytes() != SAMPLE_MAGIC:
        raise ValueError('Invalid sample magic')
      if self.header.size != SAMPLE_HEADER_INTS:
        raise ValueError('Truncated sample header')
      
      self.nx, self.ny = self.header[1:3]
      self.nparams, self.max_samples, self.float_bits, self.nmodel = \
          self.header[3:7]

      if self.float_bits != 32:
        raise ValueError('Sample data must use float32')
      if not 1 <= self.nparams <= self.nmodel <= MAX_MODEL_PARAMS:
        raise ValueError('Invalid sample parameter counts')
      if self.nx < 1 or self.ny < 1 or self.max_samples < 1:
        raise ValueError('Invalid sample dimensions')
      
      self.model_indices = self.header[7:7+self.nparams]
      if np.any((self.model_indices < 0) | 
          (self.model_indices >= self.nmodel)):
        raise ValueError('Invalid model-parameter indices')

      meta = self.header[SAMPLE_META_OFFSET:SAMPLE_META_OFFSET+7]
      self.x_begin, self.x_end, self.y_begin, self.y_end = meta[:4]
      
      self.nlines, self.nregions, self.nviews = meta[4:7]

      if (self.x_begin < 0 or self.y_begin < 0
          or self.x_end-self.x_begin+1 != self.nx
          or self.y_end-self.y_begin+1 != self.ny):
        raise ValueError('Inconsistent inversion-box dimensions')
      if not 1 <= self.nviews <= MAX_VIEWS:
        raise ValueError('Invalid number of views')
      if self.nmodel != 3+self.nviews+3*self.nlines+2*self.nregions:
        raise ValueError('Inconsistent joint model layout')

      self.header_bytes = SAMPLE_HEADER_INTS*INT_SIZE
      self.record_bytes = (SAMPLE_RECORD_INTS*INT_SIZE+ 
          (self.nparams+1)*self.max_samples*FLOAT_SIZE)

      expected_size = self.header_bytes+self.nx*self.ny*self.record_bytes
      actual_size = self.path.stat().st_size
      if actual_size != expected_size:
        raise ValueError(f'File-size mismatch: expected {expected_size:,}, '
            f'found {actual_size:,} bytes (unsupported or damaged file)')
      
      self.view_layout = self.header[
          SAMPLE_VIEW_OFFSET:SAMPLE_VIEW_OFFSET+2
          *self.nviews].reshape(-1, 2)

      if (self.view_layout[:, 0].sum() != self.nlines
          or self.view_layout[:, 1].sum() != self.nregions):
        raise ValueError('Layout does not match sample metadata')
      
      all_names = self._parameter_names()

      self.names = [all_names[i] for i in self.model_indices]


    def _parameter_names(self):
      '''
      Build parameter names in the C writer's joint-model order.
      '''

      layout = self.view_layout

      names = ['Bz', 'Bx', 'By']
      for view, (nlines, nregions) in enumerate(layout):
        prefix = f'view{view}_' if len(layout) > 1 else ''

        names.append(prefix + 'Vlos')
        names.extend(f'{prefix}line{line}_{kind}'
            for line in range(nlines) for kind in ('Dopp', 'Damp', 'Eta'))
        
        names.extend(f'{prefix}region{region}_{kind}'
            for region in range(nregions) for kind in ('Continuum', 'Beta'))
        
      return names


    def read_pixel(self, x, y):
      '''
      Purpose
      ----------
      Load the valid samples and chain count of one completed pixel.

      Parameters
      ----------
      x, y : int
          Zero-based coordinates within the sampled inversion region.

      Returns
      -------
      tuple of (pandas.DataFrame, int)
          Sample table and actual chain count. Columns contain the stored
          free parameters followed by log_likelihood (-0.5*chisq); rows 
          are ordered by generation, then chain.
      '''

      print(f'Original-image pixel (x, y): '
            f'({self.x_begin+x}, {self.y_begin+y})')
      
      pixel_index = y*self.nx+x
      offset = self.header_bytes+pixel_index*self.record_bytes

      record = np.fromfile(self.path, dtype=self.int_dtype, 
          count=SAMPLE_RECORD_INTS, offset=offset)

      if record.size != SAMPLE_RECORD_INTS:
        raise ValueError(f'Truncated sample record for pixel {(x, y)}')
        
      complete, nsamples, nchains = record

      if (complete not in (0, 1) or not 0 <= nsamples <= self.max_samples
          or not 0 <= nchains <= self.max_samples
          or (nsamples > 0 and (nchains == 0 or nsamples % nchains != 0))
          or (complete == 1 and nsamples == 0)):
        raise ValueError(f'Invalid sample record for pixel {(x, y)}')
        
      if not complete:
        raise ValueError(f'Pixel {(x, y)} is incomplete')
        
      offset += SAMPLE_RECORD_INTS*INT_SIZE
      
      values = np.fromfile(self.path, dtype='=f4', offset=offset,
          count=nsamples*(self.nparams+1)).reshape(nsamples, self.nparams+1)
      
      return pd.DataFrame(values, 
          columns=self.names+['log_likelihood']), nchains

#*----------------------------------------------------------------------------*#
