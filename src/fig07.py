# =============================================================================
# Figure 07
# =============================================================================
#
# Caption:
#   Decorrelation time scale of potential density (solid curve) as a function of
#   depth from model data at (a) CCE1, (b) CCE2, and (c) CCE3, and observations
#   at (d) CCE1 and (e) CCE2. The standard error of the mean for the decorrelation 
#   scale is shown as the shaded regions. The seasonally averaged mixed-layer depth
#   $\overline{z}_{mld}$ and the temporal standard deviation of mixed layer depth 
#   are displayed as horizontal dashed lines and light shaded regions, respectively. 
#   For CCE1, CCE2, and CCE3 model data, solid black circles denote the vertical 
#   model grid. For CCE1 and CCE2 observations, solid back diamonds denote the 
#   depth of the CTD sensor.
#
# Author:
#   Luke Colosi
#
# Created:
#   2026-08-19
# =============================================================================

# Import libraries 
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt 
from netCDF4 import Dataset

# Set path to project root directory
ROOT = Path(__file__).resolve().parents[1]

# Set paths to project directories
PATH_data = ROOT / "data"
PATH_figs = ROOT / "figs"
PATH_tools = ROOT / "tools"

# Set path to access additional python functions
sys.path.append(str(PATH_tools))

# Import plotting toolbox 
from plotting import add_corner_label

# -----------------------------------------------------------------------------
# Set processing and plotting parameters
# -----------------------------------------------------------------------------

# ------------#
# --- Note ---#
# ------------#
#
# - option_data: Data variable to analyze.
#                Options: "temp", "sal", "density", "uvel", or "vvel".
# - option_interannual: Specifies the model of the interannual variability. 
#                       Options include: 'linear' or 'gaussian'
# - option_detrend_seg: Specifies whether each segment is detrended or not. 
#                        Options: "detrend", "demean", or None
# - option_averaging: Specifies whether to compute the variance-weighted or unweighted
#                     ensemble-average of the autocorrelation.
#                      Options: "weighted" for variance-weighted average.
#                               "unweighted" for unweighted average.
# - segment_months : Specifies the window duration. 
#
# ------------#

# Set processing parameters
option_data        = 'density'    
option_interannual = 'gaussian' 
option_detrend_seg = "detrend"
option_averaging    = "weighted" 
segment_months     = 6

# Label segment processing method 
seg_proc = "none" if option_detrend_seg is None else option_detrend_seg

# Set font and fontsize using LaTeX 
fontsize=16
plt.rcParams.update({
    "font.size": fontsize,         
    "text.usetex": True,           
    "font.family": "serif",       
    "text.latex.preamble": r"\usepackage{amsmath}" 
})

# -----------------------------------------------------------------------------
# Load MITgcm and CCE decorrelation scales data
# -----------------------------------------------------------------------------

# --- MITgcm Data --- # 

# Set path to processed regional MITgcm data
PATH_processed = PATH_data / "mitgcm" / "mooring" / "processed"

# Obtain filename paths
filename_mitgcm = PATH_processed / f"mitgcm_decor_scale_{option_data}_hrly_mooring_{option_interannual}_{option_averaging}_{seg_proc}_seg_duration_{segment_months}mo.nc"

# Generate the nc data structure
nc = Dataset(filename_mitgcm, 'r')

# Extract data variables
site    = nc.variables['site'][:]
depth_m = nc.variables['depth'][:]
Lt      = nc.variables['decor_scale'][:]
Lt_stdm = nc.variables['decor_scale_stdm'][:]

# --- Mixed Layer Depth ---# 

# Obtain filename path
filename_mld = PATH_processed / f"mitgcm_proc_density_hrly_mooring.nc"

# Generate the nc data structure
nc = Dataset(filename_mld, 'r')

# Extract data variables
mld = nc.variables['MLD'][:]

# --- CCE Data --- # 

# Set path to processed regional MITgcm data
PATH_processed_cce1 = PATH_data / "cce" / "cce1" / "processed"
PATH_processed_cce2 = PATH_data / "cce" / "cce2" / "processed"

# Obtain filename paths
filename_cce1 = PATH_processed_cce1 / f"cce1_decor_scale_{option_data}_hrly_mooring_{option_interannual}_{option_averaging}_{seg_proc}_seg_duration_{segment_months}mo.nc"
filename_cce2 = PATH_processed_cce2 / f"cce2_decor_scale_{option_data}_hrly_mooring_{option_interannual}_{option_averaging}_{seg_proc}_seg_duration_{segment_months}mo.nc"

# Generate the nc data structure
nc_cce1 = Dataset(filename_cce1, 'r')
nc_cce2 = Dataset(filename_cce2, 'r')

# Extract data variables
depth_cce1   = nc_cce1.variables['depth'][:]
Lt_cce1      = nc_cce1.variables['decor_scale'][:]
Lt_stdm_cce1 = nc_cce1.variables['decor_scale_stdm'][:]

depth_cce2   = nc_cce2.variables['depth'][:]
Lt_cce2      = nc_cce2.variables['decor_scale'][:]
Lt_stdm_cce2 = nc_cce2.variables['decor_scale_stdm'][:]

# -----------------------------------------------------------------------------
# Compute the time mean and standard deviation mixed layer depth 
# -----------------------------------------------------------------------------

mld_mean = np.ma.mean(mld,axis=1)
mld_std = np.ma.std(mld,axis=1,ddof=1)

# -----------------------------------------------------------------------------
# Plot decorrelation time scales at mooring locations 
# -----------------------------------------------------------------------------

# Set plotting parameters 
depth_pos_m       = abs(depth_m)
depth_pos_cce1    = abs(depth_cce1)
depth_pos_cce2    = abs(depth_cce2)
depth_lim         = [0,200]
cce1_standard_depth = np.array([10, 20, 30, 40, 60, 75, 150])
cce2_standard_depth = np.array([7, 15, 25, 45, 75])
x_max             = 25
dx                = 5

# Create figure
fig, axes = plt.subplots(2,3,figsize=(15, 10))
ax_flat = axes.flatten()

# --- Subplot 1 --- # 
ax = ax_flat[0]

# Plot the mean mixed layer depth 
ax.axhline(mld_mean[0], ls='--', lw=1.5, color='k', alpha=1, label=r"$\overline{z}_\mathrm{mld}$")

# Plot the range of mixed layer depths (1 standard deviation)
ax.fill_between([0, 45], mld_mean[0] - mld_std[0], mld_mean[0] + mld_std[0], color='k', alpha=0.15, label=r"$\sigma_{z_\mathrm{mld}}$")

# Plot CCE1 potential density decor scale
ax.plot(Lt[0,:],depth_pos_m,'.-', color='tab:green', label='CCE1')

# Plot standard error of the mean
ax.fill_betweenx(depth_pos_m, Lt[0,:] - Lt_stdm[0,:], Lt[0,:] + Lt_stdm[0,:], color='tab:green', alpha=0.5)

# Set left edge x-position
x_right = ax.get_xlim()[0] + 2.2  

# Plot model grid depth levels
ax.plot(
    np.full_like(depth_pos_m[:-1], x_right),
    depth_pos_m[:-1],
    marker='.', 
    linestyle='None',
    color='k', 
    markersize=6, 
    alpha=0.6,
    clip_on=False,
)

# Set axis attributes
ax.set_ylabel('Depth (m)')
ax.set_xlim(0,x_max)
ax.set_ylim(depth_lim[0], depth_lim[1])
ax.set_xticks(np.arange(0,x_max+dx,dx))
ax.set_yticks(np.arange(0,200+25,25))
ax.set_xticklabels([])
ax.invert_yaxis()
ax.tick_params(top=True, 
               bottom=True, 
               left=True, 
               right=True, 
               labelleft=True,
               direction='out', 
               length=3.5)
ax.grid(True,linestyle='--',alpha=0.3)

# --- Subplot 2 --- # 
ax = ax_flat[1]

# Plot CCE1 potential density decor scale
ax.plot(Lt[1,:],depth_pos_m,'.-', color='tab:red', label='CCE2')

# Plot standard error of the mean
ax.fill_betweenx(depth_pos_m, Lt[1,:] - Lt_stdm[1,:], Lt[1,:] + Lt_stdm[1,:], color='tab:red', alpha=0.5)

# Plot the mean mixed layer depth 
ax.axhline(mld_mean[1], ls='--', lw=1.5, color='k', alpha=1)

# Plot the range of mixed layer depths (1 standard deviation)
ax.fill_between([0, 45], mld_mean[1] - mld_std[1], mld_mean[1] + mld_std[1], color='k', alpha=0.15)

# Set left edge x-position
x_left = ax.get_xlim()[0] + 2.3

# Plot model grid depth levels
ax.plot(
    np.full_like(depth_pos_m[:-1], x_left),
    depth_pos_m[:-1],
    marker='.', 
    linestyle='None',
    color='k', 
    markersize=6, 
    alpha=0.6,
    clip_on=False,
)

# Set axis attributes
ax.set_xlim(0,x_max)
ax.set_ylim(depth_lim[0], depth_lim[1])
ax.set_xticks(np.arange(0,x_max+dx,dx))
ax.set_yticks(np.arange(0,200+25,25))
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.invert_yaxis()
ax.tick_params(top=True, 
               bottom=True, 
               left=True, 
               right=True, 
               labelleft=True,
               direction='out', 
               length=3.5)
ax.grid(True,linestyle='--',alpha=0.3)

# --- Subplot 3 --- # 
ax = ax_flat[2]

# Plot CCE1 potential density decor scale
ax.plot(Lt[2,:],depth_pos_m,'.-', color='tab:blue', label='CCE3')

# Plot standard error of the mean
ax.fill_betweenx(depth_pos_m, Lt[2,:] - Lt_stdm[2,:], Lt[2,:] + Lt_stdm[2,:], color='tab:blue', alpha=0.5)

# Plot the mean mixed layer depth 
ax.axhline(mld_mean[2], ls='--', lw=1.5, color='k', alpha=1)

# Plot the range of mixed layer depths (1 standard deviation)
ax.fill_between([0, 45], mld_mean[2] - mld_std[2], mld_mean[2] + mld_std[2], color='k', alpha=0.15)

# Set left edge x-position
x_left = ax.get_xlim()[0] + 2.25  

# Plot model grid depth levels
ax.plot(
    np.full_like(depth_pos_m[:-1], x_left),
    depth_pos_m[:-1],
    marker='.', 
    linestyle='None',
    color='k', 
    markersize=6, 
    alpha=0.6,
    clip_on=False, 
    label='Model depths',
)

# Set axis attributes
ax.set_xlabel(r'Decorrelation Time Scale (days)')
ax.set_xlim(0,x_max)
ax.set_ylim(depth_lim[0], depth_lim[1])
ax.set_xticks(np.arange(0,x_max+dx,dx))
ax.set_yticks(np.arange(0,200+25,25))
ax.set_yticklabels([])
ax.invert_yaxis()
ax.tick_params(top=True, 
               bottom=True, 
               left=True, 
               right=True, 
               labelleft=True,
               direction='out', 
               length=3.5)
ax.grid(True,linestyle='--',alpha=0.3)

#--- Subplot 4 ---# 
ax = ax_flat[3]

# Plot CCE1 observed potential density decor scale
ax.plot(Lt_cce1,depth_pos_cce1,'.-', color='tab:green')

# Plot standard error of the mean
ax.fill_betweenx(depth_pos_cce1, Lt_cce1 - Lt_stdm_cce1, Lt_cce1 + Lt_stdm_cce1, color='tab:green', alpha=0.5)

# Set left edge x-position 
x_left = ax.get_xlim()[0] -13

# Plot the sensor depths 
ax.plot(
    np.full_like(cce1_standard_depth, x_left),
    cce1_standard_depth,
    marker='d', 
    linestyle='None',
    color='k', 
    markersize=5, 
    alpha = 1, 
    clip_on=False,
    label='Standard depths'  
)

# Set axis attributes
ax.set_ylabel('Depth (m)')
ax.set_xlabel(r'Decorrelation Time Scale (days)')
ax.set_xlim(0,x_max)
ax.set_ylim(depth_lim[0], depth_lim[1])
ax.set_xticks(np.arange(0,x_max+dx,dx))
ax.set_yticks(np.arange(0,200+25,25))
ax.invert_yaxis()
ax.tick_params(top=True, 
               bottom=True, 
               left=True, 
               right=True, 
               labelleft=True,
               direction='out', 
               length=3.5)
ax.grid(True,linestyle='--',alpha=0.3)

#--- Subplot 5 ---# 
ax = ax_flat[4]

# Plot CCE2 observed potential density decor scale
ax.plot(Lt_cce2,depth_pos_cce2,'.-', color='tab:red')

# Plot standard error of the mean
ax.fill_betweenx(depth_pos_cce2, Lt_cce2 - Lt_stdm_cce2, Lt_cce2 + Lt_stdm_cce2, color='tab:red', alpha=0.5)

# Set left edge x-position 
x_left = ax.get_xlim()[0] - 5

# Plot the sensor depths 
ax.plot(
    np.full_like(cce2_standard_depth, x_left),
    cce2_standard_depth,
    marker='d', 
    linestyle='None',
    color='k', 
    markersize=5, 
    alpha = 1, 
    clip_on=False,
)

# Set axis attributes
ax.set_xlabel(r'Decorrelation Time Scale (days)')
ax.set_xlim(0,x_max)
ax.set_ylim(depth_lim[0], depth_lim[1])
ax.set_xticks(np.arange(0,x_max+dx,dx))
ax.set_yticks(np.arange(0,200+25,25))
ax.set_yticklabels([])
ax.invert_yaxis()
ax.tick_params(top=True, 
               bottom=True, 
               left=True, 
               right=True, 
               labelleft=True,
               direction='out', 
               length=3.5)
ax.grid(True,linestyle='--',alpha=0.3)

#--- Subplot 6 ---# 
ax = ax_flat[5]

# Turn off axis
ax.axis('off')

# Obtain the handle for the legend 
handles = []
labels = []

# Loop through axes that contain legend items
for i in [0,1,2,3]:  
    h, l = ax_flat[i].get_legend_handles_labels()
    handles.extend(h)
    labels.extend(l)

# Display legend in the position of the 6th axis
ax.legend(handles, labels, loc='center', fontsize=16)

# Label each subplot
pos = [0.94, 0.07]
add_corner_label(ax_flat[0], pos, 'A', fontsize = 16)
add_corner_label(ax_flat[1], pos, 'B', fontsize = 16)
add_corner_label(ax_flat[2], pos, 'C', fontsize = 16)
add_corner_label(ax_flat[3], pos, 'D', fontsize = 16)
add_corner_label(ax_flat[4], pos, 'E', fontsize = 16)

# Adjust figure spacing
plt.subplots_adjust(hspace=0.1, wspace=0.1)

# Save figure in high resolution 
fig.savefig(
    PATH_figs / "fig07.png",
    dpi=300,
    facecolor='white',
    bbox_inches='tight',
    pad_inches=0.1,
    transparent=False
)


