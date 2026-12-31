# =============================================================================
# Processing MITgcm data for the Buoyancy Frequency Analysis
# =============================================================================
#
# Description:
#   Computes intermediate derived variables from the model diagnostics for the 
#   Buoyancy Frequency Analysis. These include: 
# 
#       (1) The time-mean N(z) 
#       (2) The seasonal-mean N(z)  
#
# Author:
#   Luke Colosi
#
# Created:
#   2026-12-30
# =============================================================================

# Import python libraries 
import os
import sys
from pathlib import Path
import xarray as xr
import numpy as np
from netCDF4 import Dataset, num2date
import gsw
from tqdm import tqdm

# Set path to project root directory
ROOT = Path(__file__).resolve().parents[1]

# Set paths to project directories
PATH_data = ROOT / "data"
PATH_tools = ROOT / "tools"

# Set path to access additional python functions
sys.path.append(str(PATH_tools))

# Import python toolboxes
from plotting import status

status(f"Starting MITgcm pre-processing for the Buoyancy Frequency Analysis...")
# -----------------------------------------------------------------------------
# Set data analysis parameters
# -----------------------------------------------------------------------------

# ------------# 
# --- Note ---# 
# ------------#
#
# - option_depth_avg: Depth averaging option for the velocity fields. Options are:
#                     "full" for full-water-column depth average, or "upper" for 
#                     upper-ocean depth average to a specified depth.
# - option_rms: RMS velocity calculation option. Options are:
#               "with_mean" for RMS velocity including the mean flow, or
#               "without_mean" for RMS velocity excluding the mean flow.
# - option_froude: Froude number calculation method. Options are:
#                  "eigenvalue" for Froude number based on the first baroclinic Rossby wave phase speed, or
#                  "dispersion" for Froude number based on the long-wave limit of the Rossby wave dispersion relation.
# - depth_avg_threshold: Specifies the maximum depth at which the depth-average
#                        velocity is computed to.  
# - nmode : Specifies the number of vertical modes to compute in the Rossby
#           deformation radius calculation. For example, nmode = 4 computes the
#           first four vertical modes: 
#                    mode 0 = barotropic
#                    mode 1 = first baroclinic
#                    mode 2 = second baroclinic
#                    mode 3 = third baroclinic
# - nz_mode : Specifies the number of vertical points used in finite-difference
#             eigenproblem.   
# - Omega : Earth's rotation rate (rad/s)
# - Re : Earth's mean radius (m)
#
# ------------# 

# Set processing parameters
option_depth_avg    = 'upper'  
option_rms          = 'with_mean'
option_froude       = 'dispersion'
depth_avg_threshold = 200 
nmode               = 4
nz_mode             = 512 

# Set physical constants 
Omega = 7.2921*10**(-5) 
Re    = 6.371*10**(6)   

# Set path to regional pre-processed data directory
PATH_preproc = PATH_data / "mitgcm" / "regional"

# Validate processing parameters
if option_depth_avg not in {"full", "upper"}:
    raise ValueError(
        "option_depth_avg must be either 'full' or 'upper'"
    )

if option_rms not in {"with_mean", "without_mean"}:
    raise ValueError(
        "option_rms must be either 'with_mean' or 'without_mean'"
    )

if option_froude not in {"eigenvalue", "dispersion"}:
    raise ValueError(
        "option_froude must be either 'eigenvalue' or 'dispersion'"
    )

# -----------------------------------------------------------------------------
# Load mitgcm data netcdf files 
# -----------------------------------------------------------------------------
status("Loading time/seasonal-mean hydrographic fields...")

# ------------------------------------------ #
# Background Temperature, Salinity and Density Fields
# ------------------------------------------ #

# Obtain filename paths
filename = PATH_preproc / f"SEA-STATE_CCS_reg_background.nc"

# Generate the nc data structure
nc = Dataset(filename, 'r')

# Extract coordinate variables
depth  = nc.variables['Z'][:]
lon    = nc.variables['XC'][:]
lat    = nc.variables['YC'][:]
season = nc.variables['season'][:]

# Extract time-mean hydrographic variables
SA_mean      = nc.variables['SA_mean'][:]
CT_mean      = nc.variables['CT_mean'][:]
sigma0_mean  = nc.variables['sigma0_mean'][:]

# Extract seasonal hydrographic variables
SA_season      = nc.variables['SA_season'][:]
CT_season      = nc.variables['CT_season'][:]
sigma0_season  = nc.variables['sigma0_season'][:]

# Extract local bathymetric depth
water_depth = nc.variables["water_depth"][:]

# Close input file
nc.close()

# Mask dry cells previously set to NaN during preprocessing
SA_mean_m     = np.ma.masked_invalid(SA_mean)
CT_mean_m     = np.ma.masked_invalid(CT_mean)
sigma0_mean_m = np.ma.masked_invalid(sigma0_mean)

SA_season_m     = np.ma.masked_invalid(SA_season)
CT_season_m     = np.ma.masked_invalid(CT_season)
sigma0_season_m = np.ma.masked_invalid(sigma0_season)

water_depth_m = np.ma.masked_invalid(water_depth)

# ------------------------------------------ #
# CalCOFI line 80.0 Positions
# ------------------------------------------ #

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

# -----------------------------------------------------------------------------
# Compute the Buoyancy Frequency 
# -----------------------------------------------------------------------------
status("Computing time-mean and seasonal-mean buoyancy frequency...")

# Number of vertical levels
ndepth = len(depth)

#------------------------------------------#
# Background Buoyancy Frequency
#------------------------------------------#

# Compute the pressure field 
pressure = gsw.p_from_z(
    depth[:, None, None],
    lat[None, :, None]
)

# Set latitude array with dimensions compatible with the time-mean fields
lat_mean = lat[None, :, None]

# Compute the background buoyancy frequency from time-average
Nsquare_mean, pressure_mid_mean = gsw.Nsquared(
    SA_mean_m,
    CT_mean_m,
    pressure,
    lat=lat_mean,
    axis=0,
)

# Mask invalid values
Nsquare_mean = np.ma.masked_invalid(Nsquare_mean)

# Convert midpoint pressure back to vertical position
depth_mid_mean = gsw.z_from_p(
    pressure_mid_mean,
    lat_mean
)

depth_mid_mean = np.ma.masked_invalid(depth_mid_mean)

#------------------------------------------#
# Seasonal Background Buoyancy Frequency
#------------------------------------------#

# Add a dimension for seasons
pressure_season = pressure[None, :, :, :]
lat_season      = lat[None, None, :, None]

# Compute the seasonal background buoyancy frequency from the seasonal average
Nsquare_season, pressure_mid_season = gsw.Nsquared(
    SA_season_m,
    CT_season_m,
    pressure_season,
    lat=lat_season,
    axis=1,
)

# Mask invalid values
Nsquare_season = np.ma.masked_invalid(Nsquare_season)

# Convert midpoint pressure back to vertical position
depth_mid_season = gsw.z_from_p(
    pressure_mid_season,
    lat_season
)

depth_mid_season = np.ma.masked_invalid(depth_mid_season)

#------------------------------------------#
# Compute Background N(z) 
#------------------------------------------#

# Mask statically unstable values before taking the square root
N_mean = np.ma.sqrt(
    np.ma.masked_less(Nsquare_mean, 0.0)
)

N_season = np.ma.sqrt(
    np.ma.masked_less(Nsquare_season, 0.0)
)

#------------------------------------------#
# Interpolate the background N^2(z) onto the CalCOFI line 80.0 transect
#------------------------------------------#
status("Interpolating buoyancy frequency onto CalCOFI line 80.0...")

# Ensure model and transect longitudes use the same convention
lon_model = ((np.asarray(lon) + 180) % 360) - 180

# Define transect coordinates
lon_line = xr.DataArray(
    lon_tr,
    dims="dist",
    coords={"dist": dist_tr},
)

lat_line = xr.DataArray(
    lat_tr,
    dims="dist",
    coords={"dist": dist_tr},
)

# Define helper function for horizontal interpolation
def interp_to_transect(field, dims):

    da = xr.DataArray(
        np.ma.filled(field, np.nan),
        dims=dims,
        coords={
            "lat": lat,
            "lon": lon_model,
        },
    )

    da_tr = da.interp(
        lon=lon_line,
        lat=lat_line,
        method="linear",
    )

    return np.ma.masked_invalid(da_tr.values)

# Interpolate time-mean squared buoyancy frequency
Nsquare_mean_tr = interp_to_transect(
    Nsquare_mean,
    dims=("depth_mid", "lat", "lon"),
)

# Interpolate seasonal-mean squared buoyancy frequency
Nsquare_season_tr = interp_to_transect(
    Nsquare_season,
    dims=("season", "depth_mid", "lat", "lon"),
)

# Compute buoyancy frequency, masking statically unstable values
N_mean_tr = np.ma.sqrt(
    np.ma.masked_less(Nsquare_mean_tr, 0.0)
)

N_season_tr = np.ma.sqrt(
    np.ma.masked_less(Nsquare_season_tr, 0.0)
)

# Define the nominal model midpoint depths along the transect
depth_mid = 0.5 * (depth[:-1] + depth[1:])

# -----------------------------------------------------------------------------
# Save data in a netcdf file
# -----------------------------------------------------------------------------

status("Saving buoyancy frequency data...")

# --- Regional Squared Buoyancy Frequency --- #
NSQUARE_reg_full = xr.DataArray(
    data=Nsquare_mean,
    dims=['depth_mid', 'lat', 'lon'],
    coords=dict(depth_mid=depth_mid, lat=lat, lon=lon),
    attrs=dict(
        description=('Squared buoyancy frequency computed from the full-record time-mean hydrographic profiles.'),
        units='s^-2'
    )
)

NSQUARE_reg_season = xr.DataArray(
    data=Nsquare_season,
    dims=['season', 'depth_mid', 'lat', 'lon'],
    coords=dict(season=season, depth_mid=depth_mid, lat=lat, lon=lon),
    attrs=dict(
        description=('Squared buoyancy frequency computed from the seasonal-mean hydrographic profiles.'),
        units='s^-2'
    )
)

# --- Regional Buoyancy Frequency --- #
N_reg_full = xr.DataArray(
    data=N_mean,
    dims=['depth_mid', 'lat', 'lon'],
    coords=dict(depth_mid=depth_mid, lat=lat, lon=lon),
    attrs=dict(
        description=('Buoyancy frequency computed from the full-record time-mean hydrographic profiles.'),
        units='s^-1'
    )
)

N_reg_season = xr.DataArray(
    data=N_season,
    dims=['season', 'depth_mid', 'lat', 'lon'],
    coords=dict(season=season, depth_mid=depth_mid, lat=lat, lon=lon),
    attrs=dict(
        description=('Buoyancy frequency computed from the seasonal-mean hydrographic profiles.'),
        units='s^-1'
    )
)

# --- Transect Squared Buoyancy Frequency --- #
NSQUARE_tr_full = xr.DataArray(
    data=Nsquare_mean_tr,
    dims=['depth_mid', 'dist'],
    coords=dict(
        depth_mid=depth_mid,
        dist=dist_tr,
        lon_tr=('dist', lon_tr),
        lat_tr=('dist', lat_tr)
    ),
    attrs=dict(
        description=('Squared buoyancy frequency computed from the full-record time-mean hydrographic profiles and interpolated onto CalCOFI Line 80.0.'),
        units='s^-2'
    )
)

NSQUARE_tr_season = xr.DataArray(
    data=Nsquare_season_tr,
    dims=['season', 'depth_mid', 'dist'],
    coords=dict(
        season=season,
        depth_mid=depth_mid,
        dist=dist_tr,
        lon_tr=('dist', lon_tr),
        lat_tr=('dist', lat_tr)
    ),
    attrs=dict(
        description=('Squared buoyancy frequency computed from the seasonal-mean hydrographic profiles and interpolated onto CalCOFI Line 80.0.'),
        units='s^-2'
    )
)

# --- Transect Buoyancy Frequency --- #
N_tr_full = xr.DataArray(
    data=N_mean_tr,
    dims=['depth_mid', 'dist'],
    coords=dict(
        depth_mid=depth_mid,
        dist=dist_tr,
        lon_tr=('dist', lon_tr),
        lat_tr=('dist', lat_tr)
    ),
    attrs=dict(
        description=('Buoyancy frequency computed from the full-record time-mean squared buoyancy frequency interpolated onto CalCOFI Line 80.0.'),
        units='s^-1'
    )
)

N_tr_season = xr.DataArray(
    data=N_season_tr,
    dims=['season', 'depth_mid', 'dist'],
    coords=dict(
        season=season,
        depth_mid=depth_mid,
        dist=dist_tr,
        lon_tr=('dist', lon_tr),
        lat_tr=('dist', lat_tr)
    ),
    attrs=dict(
        description=('Buoyancy frequency computed from the seasonal-mean squared buoyancy frequency interpolated onto CalCOFI Line 80.0.'),
        units='s^-1'
    )
)

# Create data set from data arrays
data = xr.Dataset({
    'NSQUARE_reg_full': NSQUARE_reg_full,
    'NSQUARE_reg_season': NSQUARE_reg_season,
    'N_reg_full': N_reg_full,
    'N_reg_season': N_reg_season,
    'NSQUARE_tr_full': NSQUARE_tr_full,
    'NSQUARE_tr_season': NSQUARE_tr_season,
    'N_tr_full': N_tr_full,
    'N_tr_season': N_tr_season
})

# Set coordinate attributes
data['depth_mid'].attrs.update({
    'description': 'Vertical position at the midpoint between adjacent model depth levels.',
    'units': 'm',
    'positive': 'up'
})

data['dist'].attrs.update({
    'description': 'Distance from shore along CalCOFI Line 80.0.',
    'units': 'km'
})

data['lon'].attrs['units'] = 'degrees_east'
data['lat'].attrs['units'] = 'degrees_north'
data['lon_tr'].attrs['units'] = 'degrees_east'
data['lat_tr'].attrs['units'] = 'degrees_north'

# Set global attributes to document the processing methods
data.attrs.update({
    'Buoyancy_frequency_computation': 'TEOS-10 gsw.Nsquared',
    'Transect': 'CalCOFI Line 80.0',
    'Transect_interpolation': 'Bilinear horizontal interpolation of N^2',
    'Vertical_coordinate': 'Arithmetic midpoint of adjacent model depth levels',
    'Statically_unstable_values': 'Negative N^2 values retained in N^2 fields but masked in N fields'
})

# Set file path for saving the netcdf file
file_path = (
    PATH_preproc
    / "processed"
    / "mitgcm_background_buoyancy_frequency.nc"
)

# Check if file exists, then delete it
if os.path.exists(file_path):
    os.remove(file_path)

# Create netcdf file
data.to_netcdf(file_path, mode='w')

status("MITgcm buoyancy frequency processing complete!")
