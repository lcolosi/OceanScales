# =============================================================================
# Figure 05
# =============================================================================
#
# Caption:
#   Decorrelation time scale in the study domain at 9.6 meter water depth. 
#   Black contour lines are the ocean topography with 200 and 2000 meter
#   isobaths highlighted as solid black lines. Decorrelation scales that differ
#   from the regional spatial medain by less than or equal to one standard error
#   are considered not statistically significant and are indicated by hatching.
#
# Author:
#   Luke Colosi
#
# Created:
#   2026-08-18
# =============================================================================

# Import libraries 
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt 
from netCDF4 import Dataset
import cartopy.crs as ccrs
import cmocean.cm as cmo
import matplotlib as mpl

# Set path to project root directory
ROOT = Path(__file__).resolve().parents[1]

# Set paths to project directories
PATH_data = ROOT / "data"
PATH_figs = ROOT / "figs"
PATH_tools = ROOT / "tools"

# Set path to access additional python functions
sys.path.append(str(PATH_tools))

# Import plotting toolbox 
from plotting import set_coastlines, set_grid_ticks, set_cbar, add_scalebar, plot_transect_distance_axis

# -----------------------------------------------------------------------------
# Set processing and plotting parameters
# -----------------------------------------------------------------------------

# ------------#
# --- Note ---#
# ------------#
#
# - option_data: Data variable to analyze.
#                Options: "temp", "sal", "density", "uvel", "vvel", or "ssh".
# - option_depth: Depth at which the decorrelation time scale is computed
#                 (units: meters). Not used for SSH.
# - option_interannual: Specifies the model of the interannual variability. 
#                       Options include: 'linear' or 'gaussian'
# - option_detrend_seg: Specifies whether each segment is detrended or not. 
#                        Options: "detrend", "demean", or None
# - option_averaging: Specifies whether to compute the variance-weighted or unweighted
#                     ensemble-average of the autocorrelation.
#                      Options: "weighted" for variance-weighted average.
#                               "unweighted" for unweighted average.
# - segment_months : Specifies the window duration. 
# - sn_threshold : Signal-to-noise ratio threshold for the statistical significance 
#                  criteria. Represents the number of standard deviation a
#                  decorrelation scale estimate is away from the regional spatial
#                  median. 
#
# ------------#

# Set processing parameters
option_data        = 'density'    
option_depth       = 9   
option_interannual = 'linear' 
option_detrend_seg = "detrend"
option_averaging   = "weighted" 
option_plot_vel    = True
segment_months     = 6

# Label segment processing method 
seg_proc = "none" if option_detrend_seg is None else option_detrend_seg

# Set uncertainty estimate parameters
sn_threshold = 1

# Set font and fontsize using LaTeX 
fontsize=18
plt.rcParams.update({
    "font.size": fontsize,         
    "text.usetex": True,           
    "font.family": "serif",       
    "text.latex.preamble": r"\usepackage{amsmath}" 
})

# -----------------------------------------------------------------------------
# Load MITgcm decorrelation scales, bathymetry, CCE, and CalCOFI data
# -----------------------------------------------------------------------------

# --- Decorrelation Time Scales --- # 

# Set path to processed regional MITgcm data
PATH_processed = PATH_data / "mitgcm" / "regional" / "processed"

# Obtain filename paths
filename_mitgcm = PATH_processed / f"mitgcm_decor_scale_{option_data}_hrly_reg_depth_{option_depth}m_{option_interannual}_{option_averaging}_{seg_proc}_seg_duration_{segment_months}mo.nc"

# Generate the nc data structure
nc = Dataset(filename_mitgcm, 'r')

# Extract data variables
lon     = nc.variables['lon'][:]
lat     = nc.variables['lat'][:]
Lt      = nc.variables['decor_scale'][:]
Lt_stdm = nc.variables['decor_scale_stdm'][:]
Lt_std  = nc.variables['decor_scale_std'][:]

# --- Bathymetry --- # 

# Obtain filename path
filename_bathy = PATH_data / "bathymetry" / "etopo1_point_conception.nc"

# Generate the nc data structure
nc_bathy = Dataset(filename_bathy, 'r')

# Extract data variables
lon_b  = nc_bathy.variables['lon'][:]
lat_b  = nc_bathy.variables['lat'][:]
bathy  = nc_bathy.variables['BATHY'][:]

# --- CCE Mooring Locations --- # 
lat1, lat2, lat3  = 33.457, 34.3075, 34.44825228022894           
lon1, lon2, lon3  = -122.52233, -120.8042, -120.53825701527784 

# --- CalCOFI line 80.0 Positions --- # 

# Obtain filename path
filename = PATH_data / "mitgcm" / "transect" / "processed" / "mitgcm_proc_vel_hrly_trans.nc"

# Load transect coordinates
with Dataset(filename, 'r') as nc:
    dist_tr = np.asarray(nc.variables['dist'][:])
    lon_tr  = np.asarray(nc.variables['LON'][:])
    lat_tr  = np.asarray(nc.variables['LAT'][:])

# Convert longitude to -180 to 180 degrees
lon_tr = ((lon_tr + 180) % 360) - 180

# Sort coordinates by distance from shore
idx = np.argsort(dist_tr)
dist_tr = dist_tr[idx]
lon_tr  = lon_tr[idx]
lat_tr  = lat_tr[idx]

# --- MITgcm Velocity --- # 

# Set path to processed transect MITgcm data
PATH_processed = PATH_data / "mitgcm" / "transect" / "processed"

# Obtain filename path
filename_mitgcm = PATH_processed / "mitgcm_proc_vel_hrly_trans.nc"

# Generate the nc data structure
nc = Dataset(filename_mitgcm, 'r')

# Extract data variables
dist_vel    = nc.variables['dist'][:]
lon_vel     = nc.variables['LON'][:]
lat_vel     = nc.variables['LAT'][:]

u_bar = nc.variables['u_bar'][:]
v_bar = nc.variables['v_bar'][:]

# -----------------------------------------------------------------------------
# Compute the time-mean velocity vector along the CalCOFI line 80.0
# -----------------------------------------------------------------------------

u_bar_mean = np.nanmean(u_bar, axis=1)
v_bar_mean = np.nanmean(v_bar, axis=1)

# -----------------------------------------------------------------------------
# Compute the relative uncertainty of the decorrelation scale
# -----------------------------------------------------------------------------

# Compute spatial median
Lt_reg_median = np.ma.median(Lt)

# Compute the signal-to-noise ratio (with respect to the regional mean)
Lt_sn_ratio = np.abs(Lt - Lt_reg_median) / Lt_stdm

# Mask not statistically significant grid points
Lt_mask = np.ma.getmask(np.ma.masked_less_equal(Lt_sn_ratio, sn_threshold))

# Get land mask from Lt
land_mask = np.ma.getmaskarray(Lt)

# Combine statistical significance and land masks
Lt_mask = Lt_mask & ~land_mask

# Create a mask array where non-significant ocean points = 1, others = NaN
data_mask = np.where(Lt_mask, 1, np.nan)

# Binary array for boundary where significant ocean = 0, non-significant ocean = 1
# and land = NaN
data_boundary = np.where(land_mask, np.nan, Lt_mask.astype(float))

# -----------------------------------------------------------------------------
# Plot regional decorrelation time scales  
# -----------------------------------------------------------------------------

# Set plotting parameters
projection = ccrs.PlateCarree(central_longitude=0.0)
resolution = "10m"
xticks = [-123, -122.5, -122, -121.5, -121, -120.5, -120]
yticks = [33.25, 33.50, 33.75, 34.00, 34.25, 34.50, 34.75, 35.00]
lon_min, lon_max = -123, -120
lat_min, lat_max = 33, 35
cont_shelf_depth   = 200
cont_slope_depth   = 3000
levels = np.arange(6,22+0.25,0.25) 
ticks  = np.arange(6,22+2,2) 
levels_is = np.arange(100,300+100,100)
levels_ms = np.arange(1500,3000+500,500)
fontsize_g = 18
fontsize_c = 10
cmap = cmo.amp
mpl.rcParams["hatch.linewidth"] = 0.2 

# Create figure
fig, ax = plt.subplots(figsize=(12, 8), subplot_kw={"projection": projection})

# Plot coastlines and land 
set_coastlines(
    ax, 
    projection, 
    resolution, 
    lon_min=lon_min, 
    lon_max=lon_max, 
    lat_min=lat_min, 
    lat_max=lat_max
) 

# Plot decorrelation time scales
ct = ax.contourf(
    lon, 
    lat, 
    Lt, 
    levels=levels,
    transform=ccrs.PlateCarree(),
    cmap=cmap, 
    extend='both'
)

# Overlay a contourf with hatching for the non-significant regions
ax.contourf(
    lon,
    lat,
    data_mask,
    levels=[0.5, 1.5],      
    hatches=['....'],   
    colors='none',          
    zorder=10,              
    transform=ccrs.PlateCarree()
)

# Plot the CCE1 mooring point
ax.scatter(
    lon1, 
    lat1, 
    color='w',
    edgecolor='black', 
    marker='^', 
    s=40, 
    transform=ccrs.PlateCarree(),
    zorder=10, 
    label='CCE1'
)

# Plot the CCE2 mooring point
ax.scatter(
    lon2, 
    lat2, 
    color='w',  
    edgecolor='black', 
    marker='s', 
    s=40,  
    transform=ccrs.PlateCarree(),
    zorder=10, 
    label='CCE2'
)

# Plot the CCE3 mooring point
ax.scatter(
    lon3, 
    lat3, 
    color= 'w',  
    edgecolor='black', 
    marker='o', 
    s=40,  
    transform=ccrs.PlateCarree(),
    zorder=10, 
    label='CCE3'
)

# Plot depth contour lines
ct1 = ax.contour(
    lon_b, 
    lat_b, 
    -1*(bathy),
    levels=levels_ms, 
    colors='black', 
    linewidths=0.5, 
    linestyles='dashed'
)
ct2 = ax.contour(
    lon_b, 
    lat_b, 
    -1*(bathy),
    levels=[cont_slope_depth], 
    colors='black', 
    linewidths=1, 
    linestyles='solid'
)
ct3 = ax.contour(
    lon_b, 
    lat_b, 
    -1*(bathy),
    levels=levels_is, 
    colors='black', 
    linewidths=0.5, 
    linestyles='dashed'
)
ct4 = ax.contour(
    lon_b, 
    lat_b, 
    -1*(bathy),
    levels=[cont_shelf_depth], 
    colors='black', 
    linewidths=1, 
    linestyles='solid'
)

# Plot Line 80 CalCOFI transect
ax.plot(
    lon_tr,
    lat_tr,
    color='k',
    linestyle= (0, (3, 2)),
    linewidth=1.5,
    transform=ccrs.PlateCarree(),
    zorder=9,
)

# Plot distance axis along CalCOFI Line 80.0 
plot_transect_distance_axis(
    ax,
    dist_tr,
    lon_tr,
    lat_tr,
    tick_spacing=25,
    label_spacing=50,
    tick_length=2.0,
    linewidth = 1.25,
    show_labels=False,
    max_tick_distance=275,
)

if option_plot_vel: 
    # Plot the MITgcm velocity quiver along the CalCOFI line 80.0
    q = ax.quiver(
        lon_vel[::1] % 360,
        lat_vel[::1],
        u_bar_mean[::1],
        v_bar_mean[::1],
        color='k',
        scale=1.6,
        width=0.001,
        headwidth=3,
        headlength=4,
        headaxislength=3,
        transform=ccrs.PlateCarree(),
        zorder=10,
    )

# Set grid ticks 
set_grid_ticks(
    ax,
    xticks=xticks,
    yticks=yticks,
    xlabels=True,
    ylabels=True,
    grid=True,
    fontsize=fontsize_g,
    color='k',
    lw=1,
    ls='--',
    alpha=0.1
)

# Create colormap
cax = plt.axes([0.91, 0.3, 0.02, 0.4])
set_cbar(
    ct,
    cax,
    fig,
    orientation="vertical",
    extend="both",
    label='Decorrelation Time Scale (days)',
    fontsize=fontsize_g,
    ticks=ticks, 
    invert = False
)

# Set legend
ax.legend(
    loc='upper right',
    fontsize=14,
    framealpha=0.9,
    edgecolor='black'
)

# Add a 20-km scale bar
add_scalebar(
    ax, 
    length_km=20, 
    location=(0.95, 0.78),
    linewidth=1, 
    text_kwargs=dict(fontsize=14, color='white', weight='bold')
)

# Set quiver legend
ax.quiverkey(q, X=0.8675, Y=0.78, U=0.1, label='0.1 m/s', labelpos='N', labelcolor='white', coordinates='axes', fontproperties={'size': 12})

# Save figure in high resolution 
fig.savefig(
    PATH_figs / "fig05.png",
    dpi=300,
    facecolor='white',
    bbox_inches='tight',
    pad_inches=0.1,
    transparent=False
)

