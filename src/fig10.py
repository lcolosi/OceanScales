# =============================================================================
# Figure 10
# =============================================================================
#
# Caption:
#   (a) Decorrelation time scale (solid black) of model potential density at 9.6 meter water 
#   depth along the CalCOFI line 80.0 transect with the gray-shaded region representing
#   one standard error of the mean. Spectral variance fraction $\phi$ for frequancy
#   bands 2 hours to 4 days (blue), 4 to 30 days (red), and 30 to 182.5 days (green) 
#   along line 80.0 are also shown. Vertical dashed black lines designate the location 
#   of the 200 and 2000 meter isobaths. Colored triangles along the top axis denote
#   the location of CCE1 (green), CCE2 (red), and CCE3 (blue) mooring. (b) Variance 
#   $\sigma^2$ within each frequency band along line 80.0, with colors as in (a). (c) Frequency
#   spectrogram of model potential density along line 80.0. Vertical dashed lines again 
#   denote the 200 and 200 meter isobaths. Horizontal lines denote the bounds of the 
#   frequency bands for the spectral variance fraction estimate.    
#   
#   
# Author:
#   Luke Colosi
#
# Created:
#   2026-10-18
# =============================================================================

# Import libraries 
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt 
from netCDF4 import Dataset
import cmocean.cm as cmo
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.colors import to_rgba

# Set path to project root directory
ROOT = Path(__file__).resolve().parents[1]

# Set paths to project directories
PATH_data = ROOT / "data"
PATH_figs = ROOT / "figs"
PATH_tools = ROOT / "tools"

# Set path to access additional python functions
sys.path.append(str(PATH_tools))

# Import plotting toolbox 
from plotting import add_x_axis_marker, add_corner_label

# -----------------------------------------------------------------------------
# Set processing and plotting parameters
# -----------------------------------------------------------------------------

# ------------#
# --- Note ---#
# ------------#
#
# - option_data: Data variable to analyze.
#                Options: "temp", "sal", "density", "u_along", or "v_cross".
# - option_interannual: Specifies the model of the interannual variability. 
#                       Options include: 'linear' or 'gaussian'
# - option_detrend_seg: Specifies whether each segment is detrended or not. 
#                        Options: "detrend", "demean", or None
# - option_averaging: Specifies whether to compute the variance-weighted or unweighted
#                     ensemble-average of the autocorrelation.
#                      Options: "weighted" for variance-weighted average.
#                               "unweighted" for unweighted average.
# - option_slope_range: Specifies the frequency range for spectral slope (in days).
# - option_depth_average: Specifies whether to compute the depth-averaged or single-depth
#                         decorrelation scale and spectra.
# - option_depth_range: Specifies the depth range for depth-averaging (in meters).
# - option_depth: Specifies the single depth (in meters) for extracting the decorrelation scale and spectra.
# - option_spectrum: Specifices whether to plot the power spectral density ("psd") or the variance-preserving spectrum ("vps")
# - segment_months : Specifies the window duration. 
# - sn_threshold : Signal-to-noise ratio threshold for the statistical significance 
#                  criteria. Represents the number of standard deviation a
#                  decorrelation scale estimate is away from the regional spatial
#                  median.
#
# ------------#

# Set processing parameters
option_data          = 'density'    
option_interannual   = 'linear' 
option_detrend_seg   = "detrend"
option_averaging     = "weighted" 
option_slope_range   = [182.5, 4.0] 
option_depth         = 9.6 
option_spectrum      = "psd"  
segment_months       = 6
depth_lim            = -220 
lat_bnds             = [33.0, 35.0]                                          
lon_bnds             = [237.0, 240.0]
cont_shelf_depth     = 200
cont_slope_depth     = 3000

# Label segment processing method 
seg_proc = "none" if option_detrend_seg is None else option_detrend_seg

# Set uncertainty estimate parameters
sn_threshold = 1

# Set font and fontsize using LaTeX 
fontsize=16
plt.rcParams.update({
    "font.size": fontsize,         
    "text.usetex": True,           
    "font.family": "serif",       
    "text.latex.preamble": r"\usepackage{amsmath}" 
})

# -----------------------------------------------------------------------------
# Load MITgcm and CCE decorrelation scales, bathymetry, and velocity data
# -----------------------------------------------------------------------------

# --- MITgcm Decorrelation Time Scales --- # 

# Set path to processed regional MITgcm data
PATH_processed = PATH_data / "mitgcm" / "transect" / "processed"

# Obtain filename path
filename_mitgcm = PATH_processed / f"mitgcm_decor_scale_{option_data}_hrly_trans_{option_interannual}_{option_averaging}_{seg_proc}_seg_duration_{segment_months}mo.nc"

# Generate the nc data structure
nc = Dataset(filename_mitgcm, 'r')

# Extract data variables
dist    = nc.variables['dist'][:]
depth   = nc.variables['depth'][:]
lon     = nc.variables['LON'][:]
lat     = nc.variables['LAT'][:]
Lt      = nc.variables['decor_scale'][:]
Lt_stdm = nc.variables['decor_scale_stdm'][:]

# --- MITgcm Spectral data --- # 

# Obtain filename path
filename_mitgcm = PATH_processed / f"mitgcm_spectra_{option_data}_hrly_trans_{option_interannual}_slope_{option_slope_range[0]}_{option_slope_range[1]}_{seg_proc}_seg_duration_{segment_months}mo.nc"

# Generate the nc data structure
nc = Dataset(filename_mitgcm, 'r')

# Extract data variables
freq     = nc.variables['freq'][:]
psd      = nc.variables['PSD'][:]
psd_CI   = nc.variables['PSD_CI'][:]
svf      = nc.variables['SVF'][:]
svf_stdm = nc.variables['SVF_stdm'][:]
var      = nc.variables['VAR'][:]
var_stdm = nc.variables['VAR_stdm'][:]

# --- Bathymetry --- # 

# Obtain filename path
filename_bathy = PATH_data / "mitgcm" / "transect" / "DEPTH_CCS_trans.nc"

# Generate the nc data structure
nc_bathy = Dataset(filename_bathy, 'r')

# Extract data variables
dist_wd     = nc.variables['dist'][:]
water_depth = nc_bathy.variables['water_depth'][:]

# Set the depth at the coast to zero 
water_depth[0] = 0

# --- CCE Mooring Locations --- # 
lat1, lat2, lat3  = 33.457, 34.3075, 34.44825228022894           
lon1, lon2, lon3  = -122.52233, -120.8042, -120.53825701527784 

# --- CCE Autocorrelation Data --- # 

# Set path to processed regional MITgcm data
PATH_processed_cce1 = PATH_data / "cce" / "cce1" / "processed"
PATH_processed_cce2 = PATH_data / "cce" / "cce2" / "processed"

# Obtain filename paths
filename_cce1 = PATH_processed_cce1 / f"cce1_decor_scale_{option_data}_hrly_mooring_gaussian_{option_averaging}_{seg_proc}_seg_duration_{segment_months}mo.nc"
filename_cce2 = PATH_processed_cce2 / f"cce2_decor_scale_{option_data}_hrly_mooring_gaussian_{option_averaging}_{seg_proc}_seg_duration_{segment_months}mo.nc"

# Generate the nc data structure
nc_cce1 = Dataset(filename_cce1, 'r')
nc_cce2 = Dataset(filename_cce2, 'r')

# Extract data variables
depth_cce1    = nc_cce1.variables['depth'][:]
Lt_cce1       = nc_cce1.variables['decor_scale'][:]
Lt_stdm_cce1  = nc_cce1.variables['decor_scale_stdm'][:]

depth_cce2    = nc_cce2.variables['depth'][:]
Lt_cce2       = nc_cce2.variables['decor_scale'][:]
Lt_stdm_cce2  = nc_cce2.variables['decor_scale_stdm'][:]

# Close the netcdf file
nc_cce1.close()
nc_cce2.close()

# --- CCE Spectral Data --- # 

# Obtain filename paths
filename_cce1 = PATH_processed_cce1 / f"cce1_spectra_{option_data}_hrly_mooring_gaussian_slope_{option_slope_range[0]}_{option_slope_range[1]}_{seg_proc}_seg_duration_{segment_months}mo.nc"
filename_cce2 = PATH_processed_cce2 / f"cce2_spectra_{option_data}_hrly_mooring_gaussian_slope_{option_slope_range[0]}_{option_slope_range[1]}_{seg_proc}_seg_duration_{segment_months}mo.nc"

# Generate the nc data structure
nc_cce1 = Dataset(filename_cce1, 'r')
nc_cce2 = Dataset(filename_cce2, 'r')

# Extract data variables
freq_cce1     = nc_cce1.variables['freq'][:]
psd_cce1      = nc_cce1.variables['PSD'][:]
psd_CI_cce1   = nc_cce1.variables['PSD_CI'][:]
svf_cce1      = nc_cce1.variables['SVF'][:]
svf_stdm_cce1 = nc_cce1.variables['SVF_stdm'][:]
var_cce1      = nc_cce1.variables['VAR'][:]
var_stdm_cce1 = nc_cce1.variables['VAR_stdm'][:]

freq_cce2     = nc_cce2.variables['freq'][:]
psd_cce2      = nc_cce2.variables['PSD'][:]
psd_CI_cce2   = nc_cce2.variables['PSD_CI'][:]
svf_cce2      = nc_cce2.variables['SVF'][:]
svf_stdm_cce2 = nc_cce2.variables['SVF_stdm'][:]
var_cce2      = nc_cce2.variables['VAR'][:]
var_stdm_cce2 = nc_cce2.variables['VAR_stdm'][:]

# Close the netcdf file
nc_cce1.close()
nc_cce2.close()

# -----------------------------------------------------------------------------
# Find the 200 m and 2000 m isobath locations along the transect
# -----------------------------------------------------------------------------

# Set helper function
def find_isobath_distance(distances, bathy, target_depth):
    """
    Return the distance from shore where the transect crosses a target isobath.
    Uses the first crossing moving offshore. If no sign change is found,
    returns the location of the closest bathymetric value.
    """
    distances = np.asarray(distances, dtype=float)
    bathy = np.abs(np.asarray(bathy, dtype=float))

    # Difference from target depth
    diff = bathy - target_depth

    # Find crossings between adjacent grid cells
    idx = np.where(diff[:-1] * diff[1:] <= 0)[0]

    if idx.size > 0:
        i = idx[0]
        return np.interp(
            target_depth,
            [bathy[i], bathy[i+1]],
            [distances[i], distances[i+1]]
        )
    else:
        # Fallback: use nearest point
        return distances[np.nanargmin(np.abs(bathy - target_depth))]

# Find the distances corresponding to the 200 m and 2000 m isobaths
dist_shelf  = find_isobath_distance(dist, water_depth, cont_shelf_depth)
dist_slope = find_isobath_distance(dist, water_depth, cont_slope_depth)

# -----------------------------------------------------------------------------
# Extract data from the specified depth 
# -----------------------------------------------------------------------------

# Set depth to positive values 
depth_pos      = np.abs(depth)
depth_cce1_pos = np.abs(depth_cce1)
depth_cce2_pos = np.abs(depth_cce2)

# Find the depth levels closest to the specified depth 
idx_depth = np.argmin(np.abs(depth_pos - option_depth))
idx_depth_cce1 = np.argmin(np.abs(depth_cce1_pos - option_depth))
idx_depth_cce2 = np.argmin(np.abs(depth_cce2_pos - option_depth))

# Extract data at the specified depth
Lt_depth      = Lt[:, idx_depth]
Lt_depth_cce1 = Lt_cce1[idx_depth_cce1]
Lt_depth_cce2 = Lt_cce2[idx_depth_cce2]

Lt_stdm_depth      = Lt_stdm[:, idx_depth]
Lt_stdm_depth_cce1 = Lt_stdm_cce1[idx_depth_cce1]
Lt_stdm_depth_cce2 = Lt_stdm_cce2[idx_depth_cce2]

psd_depth      = psd[:, idx_depth, :]
psd_depth_cce1 = psd_cce1[idx_depth_cce1, :]
psd_depth_cce2 = psd_cce2[idx_depth_cce2, :]

svf_depth      = svf[:,idx_depth, :]
svf_depth_cce1 = svf_cce1[idx_depth_cce1, :]
svf_depth_cce2 = svf_cce2[idx_depth_cce2, :]

svf_stdm_depth      = svf_stdm[:,idx_depth, :]
svf_stdm_depth_cce1 = svf_stdm_cce1[idx_depth_cce1, :]
svf_stdm_depth_cce2 = svf_stdm_cce2[idx_depth_cce2, :]

var_depth      = var[:,idx_depth, :]
var_depth_cce1 = var_cce1[idx_depth_cce1, :]
var_depth_cce2 = var_cce2[idx_depth_cce2, :]

var_stdm_depth      = var_stdm[:,idx_depth, :]
var_stdm_depth_cce1 = var_stdm_cce1[idx_depth_cce1, :]
var_stdm_depth_cce2 = var_stdm_cce2[idx_depth_cce2, :]

# -----------------------------------------------------------------------------
# Plot decorrelation time scale, SVF, variance, and frequency spectra   
# -----------------------------------------------------------------------------

# Extract positive frequencies for logarithmic plotting
valid_freq = freq > 0
freq_plot = freq[valid_freq]

# Select spectral representation
if option_spectrum == "psd":

    # Regular power spectral density
    spectrum_plot = psd_depth[:, valid_freq]

    vmin, vmax = 7e-7, 1e0
    label = r'PSD (kg$^2$/m$^6$/cycles/day)'

elif option_spectrum == "vps":

    # Variance-preserving spectrum
    spectrum_plot = np.log(10) * psd_depth[:, valid_freq] * freq_plot[None, :]

    vmin, vmax = 1e-6, 5e-2 #1e-1
    label = r'$fS(f)$ (kg$^2$/m$^6$)'

else:
    raise ValueError("option_spectrum must be 'psd' or 'vps'.")

# Set plotting parameters
levels = np.logspace(np.log10(vmin), np.log10(vmax), num=45)
norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
cmap = cmo.deep_r
period_bounds = [4.0, 30.0, 182.5]
svf_bands = ['low', 'mid', 'high']
svf_colors = {
    'low': 'tab:green',
    'mid': 'tab:red',
    'high': 'tab:blue',
}
svf_labels = {
    'low': r'$\phi_\mathrm{low}$',
    'mid': r'$\phi_\mathrm{mid}$',
    'high': r'$\phi_\mathrm{high}$',
}
var_labels = {
    'low': r'$\sigma^2_\mathrm{low}$',
    'mid': r'$\sigma^2_\mathrm{mid}$',
    'high': r'$\sigma^2_\mathrm{high}$',
}

# Create figure
fig = plt.figure(figsize=(13,14))
gs = gridspec.GridSpec(3, 1, height_ratios=[1.4, 1.4, 2]) 

#--- Subplot 1 ---# 
ax = fig.add_subplot(gs[0])
ax1 = ax

# Plot the decorrelation scale
lt_line, = ax.plot(dist, Lt_depth, color='k', linewidth=2, zorder=3, label=r'$\overline{\mathcal{T}}$')

# Plot the uncertainty envelope (+/- 1 standard deviation) of the decorrelation scale
lt_error = ax.fill_between(dist, Lt_depth - Lt_stdm_depth, Lt_depth + Lt_stdm_depth, color='k', alpha=0.15, linewidth=0, zorder=2, label=r'$\sigma_{\overline{\mathcal{T}}}$')

# Set axis attributes
ax.set_ylabel('Decorrelation Time Scale (days)')
ax.set_xlim(0, dist[-1])
ax.set_ylim(0,25) 
ax.set_xticks(np.arange(0,250+25,25))
ax.set_yticks(np.arange(0,25+5,5)) 
ax.invert_xaxis()
ax.tick_params(top=True, bottom=True, left=True, right=False, direction='out', length=3.5)
ax.grid(axis='x', linestyle='--', alpha=0.1, color='k')

# --- Create right axis for SVF --- #
ax_svf = ax.twinx()

# Initialize list to hold handles for legend
svf_handles = []

# Loop through spectral bands
for iband, band in enumerate(svf_bands):

    # Extract SVF and its uncertainty
    values = svf_depth[:, iband]
    errors = svf_stdm_depth[:, iband]

    # Set color
    color = svf_colors[band]

    # Plot the spectral variance fraction
    line, = ax_svf.plot(
        dist,
        values,
        color=color,
        linewidth=1.8,
        label=svf_labels[band],
        zorder=4,
    )

    # Plot uncertainty envelope (+/- 1 standard error)
    ax_svf.fill_between(
        dist,
        values - errors,
        values + errors,
        color=color,
        alpha=0.15,
        linewidth=0,
        zorder=3,
    )

    # Append line handle for legend
    svf_handles.append(line)

# Set axis attributes for SVF
ax_svf.set_ylabel(r'$\phi$ ($\%$)')
ax_svf.set_ylim(0, 90)
ax_svf.set_yticks(np.arange(0, 91, 10))

# --- Create top axis for longitude --- #
ax_top = ax.twiny()

# Make sure limits match
ax_top.set_xlim(ax.get_xlim())

# Choose where you want longitude ticks (same positions as distance ticks)
dist_ticks = ax.get_xticks()

# Interpolate longitude at those distance values
lon_180 = ((lon + 180) % 360) - 180
lon_ticks = np.interp(dist_ticks, dist, lon_180)

# Create labels but only keep every other one
labels = [
    f"{abs(x):.1f}°W" if i % 2 == 0 else ""
    for i, x in enumerate(lon_ticks)
]

# Set ticks and labels
ax_top.set_xticks(dist_ticks)
ax_top.set_xticklabels(labels) 

sort_idx = np.argsort(lon_180)
lon_sorted = lon_180[sort_idx]
dist_sorted = dist[sort_idx]

# Interpolate longtiude onto distance coordinates 
dist1 = np.interp(lon1, lon_sorted, dist_sorted)
dist2 = np.interp(lon2, lon_sorted, dist_sorted)
dist3 = np.interp(lon3, lon_sorted, dist_sorted)

# Add CCE1, CCE2, and CCE3 locations 
add_x_axis_marker(ax_top, dist1, 'v', '', y_marker=1.02, y_text=1.035, ms= 6, fontsize=14,markerfacecolor='tab:green',markeredgecolor='tab:green')
add_x_axis_marker(ax_top, dist2, 'v', '',y_marker=1.02, y_text=1.035, ms =6, fontsize=14,markerfacecolor='tab:red',markeredgecolor='tab:red')
add_x_axis_marker(ax_top, dist3, 'v', '', y_marker=1.02, y_text=1.035, ms =6, fontsize=14,markerfacecolor='tab:blue',markeredgecolor='tab:blue')

# Plot shelf break and base of continental slope isobath markers
ax.axvline(dist_shelf,  color='k', linestyle='--',  lw=1.0, alpha=0.7, zorder=1)
ax.axvline(dist_slope, color='k', linestyle='--', lw=1.0, alpha=0.7, zorder=1)

# Label isobaths near the top of panel A
ax.text(
    dist_shelf, 0.97, '200 m',
    transform=ax.get_xaxis_transform(),
    rotation=90, ha='right', va='top',
    fontsize=11, color='k',
)

ax.text(
    dist_slope, 0.97, '3000 m',
    transform=ax.get_xaxis_transform(),
    rotation=90, ha='right', va='top',
    fontsize=11, color='k',
)

# Remove bottom x-axis ticklabels
ax.set_xticklabels([])

# --- Plot observational decorrelation scales and SVF --- #

# Organize observational data
moorings = [
    {
        'name': 'CCE1',
        'dist': dist1,
        'Lt': Lt_depth_cce1,
        'Lt_err': Lt_stdm_depth_cce1,
        'svf': svf_depth_cce1,
        'svf_err': svf_stdm_depth_cce1,
        'var': var_depth_cce1,
        'var_err': var_stdm_depth_cce1,
        'marker': '^',
        'color': 'tab:green',
    },
    {
        'name': 'CCE2',
        'dist': dist2,
        'Lt': Lt_depth_cce2,
        'Lt_err': Lt_stdm_depth_cce2,
        'svf': svf_depth_cce2,
        'svf_err': svf_stdm_depth_cce2,
        'var': var_depth_cce2,
        'var_err': var_stdm_depth_cce2,
        'marker': 's',
        'color': 'tab:red',
    },
]

# Initialize list for observational legend handles
obs_handles = []

# Loop through moorings
for mooring in moorings:

    # Plot decorrelation scales with error bars
    handle = ax.errorbar(
        mooring['dist'],
        mooring['Lt'],
        yerr=mooring['Lt_err'],
        fmt=mooring['marker'],
        color='k',
        markersize=7,
        markeredgecolor='k',
        markeredgewidth=0.5,
        capsize=4,
        elinewidth=1.25,
        linestyle='none',
        zorder=10,
        label=mooring['name'],
    )

    obs_handles.append(handle)

    # Loop through spectral bands
    for iband, band in enumerate(svf_bands):

        # Set spectral band color
        color = svf_colors[band]

        # Plot observational SVF with uncertainty
        ax_svf.errorbar(
            mooring['dist'],
            mooring['svf'][iband],
            yerr=mooring['svf_err'][iband],
            fmt=mooring['marker'],
            color=color,
            ecolor=to_rgba(color, alpha=0.7),
            markersize=7,
            markeredgecolor='none',
            capsize=3,
            elinewidth=1.25,
            linestyle='none',
            zorder=10,
            alpha=0.7,
        )

# Combine decorrelation scale and SVF legend handles
legend_handles = svf_handles + [lt_line, lt_error] + obs_handles

# Place legend outside the axes on the right
ax_svf.legend(
    handles=legend_handles,
    loc='center left',
    bbox_to_anchor=(1.075, 0.5),
    fontsize=11,
    frameon=True,
    framealpha=0.85,
    title_fontsize=11,
    ncol=1,
)

#--- Subplot 2 ---# 
ax = fig.add_subplot(gs[1])
ax2 = ax

# Initialize list to hold handles for legend
var_handles = []

# Loop through spectral bands
for iband, band in enumerate(svf_bands):

    # Extract variance and its uncertainty
    values = var_depth[:, iband]
    errors = var_stdm_depth[:, iband]

    # Set color
    color = svf_colors[band]

    # Plot the band-limited variance
    line, = ax.plot(
        dist,
        values,
        color=color,
        linewidth=1.8,
        label=var_labels[band],
        zorder=4,
    )

    # Plot uncertainty envelope (+/- 1 standard error)
    ax.fill_between(
        dist,
        values - errors,
        values + errors,
        color=color,
        alpha=0.15,
        linewidth=0,
        zorder=3,
    )

    # Append line handle for legend
    var_handles.append(line)

# Set axis attributes
ax.set_ylabel(r'$\sigma^2$ (kg$^2$/m$^6$)')
ax.set_xlim(0, dist[-1])
ax.set_yscale('log')
ax.set_ylim(1e-4, 1e-1)
ax.set_xticks(np.arange(0,250+25,25))
ax.invert_xaxis()
ax.tick_params(top=True, bottom=True, left=True, right=False, direction='out', length=3.5)
ax.grid(axis='x', linestyle='--', alpha=0.1, color='k')

# --- Create top axis for longitude --- #
ax_top = ax.twiny()

# Make sure limits match
ax_top.set_xlim(ax.get_xlim())

# Choose where you want longitude ticks (same positions as distance ticks)
dist_ticks = ax.get_xticks()

# Interpolate longitude at those distance values
lon_180 = ((lon + 180) % 360) - 180
lon_ticks = np.interp(dist_ticks, dist, lon_180)

# Create labels but only keep every other one
labels = [
    f"{abs(x):.1f}°W" if i % 2 == 0 else ""
    for i, x in enumerate(lon_ticks)
]

# Set ticks and labels
ax_top.set_xticks(dist_ticks)
ax_top.set_xticklabels(labels) 

sort_idx = np.argsort(lon_180)
lon_sorted = lon_180[sort_idx]
dist_sorted = dist[sort_idx]

# Interpolate longtiude onto distance coordinates 
dist1 = np.interp(lon1, lon_sorted, dist_sorted)
dist2 = np.interp(lon2, lon_sorted, dist_sorted)
dist3 = np.interp(lon3, lon_sorted, dist_sorted)

# Add CCE1, CCE2, and CCE3 locations 
add_x_axis_marker(ax_top, dist1, 'v', '', y_marker=1.02, y_text=1.035, ms= 6, fontsize=14,markerfacecolor='tab:green',markeredgecolor='tab:green')
add_x_axis_marker(ax_top, dist2, 'v', '',y_marker=1.02, y_text=1.035, ms =6, fontsize=14,markerfacecolor='tab:red',markeredgecolor='tab:red')
add_x_axis_marker(ax_top, dist3, 'v', '', y_marker=1.02, y_text=1.035, ms =6, fontsize=14,markerfacecolor='tab:blue',markeredgecolor='tab:blue')

# Plot shelf break and base of continental slope isobath markers
ax.axvline(dist_shelf,  color='k', linestyle='--',  lw=1.0, alpha=0.7, zorder=1)
ax.axvline(dist_slope, color='k', linestyle='--', lw=1.0, alpha=0.7, zorder=1)

# Remove top and bottom x-axis ticklabels
ax.set_xticklabels([])
ax_top.set_xticklabels([])

# --- Plot observational variance --- #

# Loop through moorings
for mooring in moorings:

    # Loop through spectral bands
    for iband, band in enumerate(svf_bands):

        # Set spectral band color
        color = svf_colors[band]

        # Plot observational variance with uncertainty
        ax.errorbar(
            mooring['dist'],
            mooring['var'][iband],
            yerr=mooring['var_err'][iband],
            fmt=mooring['marker'],
            color=color,
            ecolor=to_rgba(color, alpha=0.7),
            markersize=7,
            markeredgecolor='none',
            capsize=3,
            elinewidth=1.25,
            linestyle='none',
            zorder=10,
            alpha=0.7,
        )

# Place legend outside the axes on the right
ax.legend(
    handles=var_handles,
    loc='center left',
    bbox_to_anchor=(1.075, 0.5),
    fontsize=11,
    frameon=True,
    framealpha=0.85,
    title_fontsize=11,
    ncol=1,
)

#--- Subplot 3 ---# 
ax = fig.add_subplot(gs[2])
ax3 = ax

# Plot the time-mean along-shore velocity 
cf = ax.contourf(dist, freq_plot, spectrum_plot.T, levels=levels, cmap=cmap, extend='both', norm=norm)

# Plot and label spectral band boundaries
for period in period_bounds:

    # Convert period to frequency
    f = 1.0 / period

    # Plot spectral band boundary
    ax.axhline(
        y=f,
        color='k',
        linestyle='--',
        linewidth=0.9,
        alpha=0.7,
        zorder=5
    )

    # Label spectral band boundary
    ax.text(
        0.005, f,
        rf'${period:g}$ days',
        transform=ax.get_yaxis_transform(),
        ha='left',
        va='bottom',
        fontsize=11,
        color='k',
        zorder=6
    )

# Set axis attributes
ax.set_xlabel('Distance from shore (km)')
ax.set_ylabel('Frequency (cycles/day)')
ax.set_xlim(0,dist[-1])
ax.set_ylim(freq_plot[0], freq_plot[-1])
ax.set_yscale('log')
ax.set_xticks(np.arange(0,250+25,25))
ax.invert_xaxis()
ax.grid(axis='x', linestyle='--',alpha=0.1,color='k')

# Set colorbar
cax = fig.add_axes([0.91, 0.125, 0.02, 0.28])
cbar = fig.colorbar(cf, cax=cax, orientation='vertical', extend='both')
cbar.ax.yaxis.set_major_locator(mticker.LogLocator(base=10))
cbar.ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10)*0.1))
cbar.ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
cbar.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
cbar.set_label(label) 

# --- Create top axis for longitude --- #
ax_top = ax.twiny()

# Make sure limits match
ax_top.set_xlim(ax.get_xlim())

# Choose where you want longitude ticks (same positions as distance ticks)
dist_ticks = ax.get_xticks()

# Interpolate longitude at those distance values
lon_180 = ((lon + 180) % 360) - 180
lon_ticks = np.interp(dist_ticks, dist, lon_180)

# Create labels but only keep every other one
labels = [
    f"{abs(x):.1f}°W" if i % 2 == 0 else ""
    for i, x in enumerate(lon_ticks)
]

# Set ticks and labels
ax_top.set_xticks(dist_ticks)
ax_top.set_xticklabels(labels) 

sort_idx = np.argsort(lon_180)
lon_sorted = lon_180[sort_idx]
dist_sorted = dist[sort_idx]

# Interpolate longtiude onto distance coordinates 
dist1 = np.interp(lon1, lon_sorted, dist_sorted)
dist2 = np.interp(lon2, lon_sorted, dist_sorted)
dist3 = np.interp(lon3, lon_sorted, dist_sorted)

# Add CCE1, CCE2, and CCE3 locations markers
add_x_axis_marker(ax_top, dist1, 'v', '', y_marker=1.015, y_text=1.035,ms=6, fontsize=14,markerfacecolor='tab:green',markeredgecolor='tab:green')
add_x_axis_marker(ax_top, dist2, 'v', '',y_marker=1.015, y_text=1.035,ms=6, fontsize=14,markerfacecolor='tab:red',markeredgecolor='tab:red')
add_x_axis_marker(ax_top, dist3, 'v', '', y_marker=1.015, y_text=1.035,ms=6, fontsize=14,markerfacecolor='tab:blue',markeredgecolor='tab:blue')

# Plot shelf break and base of continental slope isobath markers
ax.axvline(dist_shelf,  color='k', linestyle='--',  lw=1.0, alpha=0.7, zorder=1)
ax.axvline(dist_slope, color='k', linestyle='--', lw=1.0, alpha=0.7, zorder=1)

# Remove top x-axis ticklabels
ax_top.set_xticklabels([])

# Label each subplot
add_corner_label(ax1, [0.0225,0.075], 'A', fontsize = fontsize)
add_corner_label(ax2, [0.0225,0.925], 'B', fontsize = fontsize)
add_corner_label(ax3, [0.0225,0.95], 'C', fontsize = fontsize)

# Adjust figure spacing
plt.subplots_adjust(hspace=0.075, wspace=0.05)

# Save figure in high resolution 
fig.savefig(
    PATH_figs / 'fig10.png',
    dpi=300,
    facecolor='white',
    bbox_inches='tight',
    pad_inches=0.1,
    transparent=False
)