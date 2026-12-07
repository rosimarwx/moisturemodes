import xarray as xr
import numpy as np

# define function that calculates qv budget and its residual
def calculate_qv_budget_4D(ds):
    """
    Calculates the full Barotropic qv Budget for 4D data.
    
    Input Keys assumed:
      - 'uzonal_isobaric'      (m/s)
      - 'umeridional_isobaric' (m/s)
      - 'omg_isobaric'         (Pa/s)
      - 'qv_isobaric'          (kg/kg)
      - 'plev'                 (Vertical coord)
    
    Returns:
      ds with added budget terms (units: s^-2)
    """
    
    # --- 1. Map Variables for Convenience ---
    u = ds['uzonal_isobaric']
    v = ds['umeridional_isobaric']
    w = ds['omg_isobaric']  # Omega
    qv = ds['qv_isobaric']
    
    # --- 2. Setup Constants & Coordinates ---
    OMEGA_EARTH = 7.2921e-5
    RADIUS = 6.371e6
    
    # Convert lat/lon to radians
    lat_rad = np.deg2rad(ds.lat)
    lon_rad = np.deg2rad(ds.lon)
    cos_lat = np.cos(lat_rad)
    tan_lat = np.tan(lat_rad)
    
    # Calculate Grid Spacing (Scalars)
    # Assumes uniform grid spacing in degrees
    dlat = np.deg2rad(ds.lat[1] - ds.lat[0]).item()
    dlon = np.deg2rad(ds.lon[1] - ds.lon[0]).item()
    
    # Handle Pressure Units (Must be Pascals for derivatives)
    # If plev max < 2000, it's likely hPa -> convert to Pa
    if ds.plev.max() < 2000:
        plev_vals = ds.plev.values * 100.0
    else:
        plev_vals = ds.plev.values

    # --- 3. Helper Function: Gradient wrapper ---
    def grad(var, spacing, dim_name):
        """Wrapper for np.gradient using dimension names"""
        # Find the axis index for the specific dimension name
        axis = var.dims.index(dim_name)
        g = np.gradient(var.values, spacing, axis=axis)
        return var.copy(data=g)

    # --- 4. Calculate Budget Terms ---

    # A. Relative Advection
    # - (u * dqv/dx + v * dqv/dy)
    dqv_dx = grad(qv, dlon, 'lon') / (RADIUS * cos_lat)
    dqv_dy = grad(qv, dlat, 'lat') / RADIUS
    
    ds['qv_budget_term_adv_rel'] = -1 * (u * dqv_dx + v * dqv_dy)
    ds['qv_budget_term_adv_rel'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Relative Advection'}

    # C. Vertical Advection
    # - omega * dqv/dp
    dqv_dp = grad(qv, plev_vals, 'plev')
    ds['qv_budget_term_vert_adv'] = -1 * w * dqv_dp
    ds['qv_budget_term_vert_adv'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Vertical Advection'}

    # --- 5. Calculate Residual (Q2) ---
    # We attempt to calculate dqv/dt if 'time' exists and has len > 1
    if 'time' in ds.dims and ds.sizes['time'] > 1:
        print("Calculating Residual (dqv/dt - Dynamics)...")
        
        # Local Tendency 
        # We take the median diff to be robust against small irregularities, 
        # though usually constant.
        dt_nanoseconds = ds.time.diff('time').median().values
        dt_seconds = float(dt_nanoseconds) / 1e9  # Convert ns to seconds
        
        print(f"Detected time step: {dt_seconds} seconds ({dt_seconds/3600:.1f} hours)")

        dqv_dt = grad(qv, dt_seconds, 0)
       
        # Save to Dataset
        ds['dqv_dt'] = dqv_dt
        ds['dqv_dt'].attrs = {
            'units': 'kg kg-1 s-1', 
            'long_name': 'qv Tendency (Centered Difference)',
            'note': 'First and last time steps are NaN'
        }
        
        # Sum of dynamics
        dynamics = (ds.qv_budget_term_adv_rel + ds.qv_budget_term_vert_adv)

        # Now add the water vapor tendency only to the lowest model level
        # --- Ensure MSLP is in Pascals to match Plev ---
        if ds.mslp.max() < 2000:
            mslp_pa = ds.mslp * 100.0
        else:
            mslp_pa = ds.mslp
        
        # --- Calculate the thickness of the BOTTOM-MOST layer only ---
        # We assume plev[-1] is the 1000hPa level (the bottom)
        # The thickness of that layer is from the surface (mslp) 
        # up to the interface between the last and second-to-last level.
        p_interface = (plev_vals[-1] + plev_vals[-2]) / 2.0
        dp_bottom = mslp_pa - p_interface
        
        # --- Properly apply the flux tendency to a 4D field ---
        g = 9.81
        # Create a 4D array of zeros for the flux tendency
        flux_tendency = xr.zeros_like(qv)
        
        # Calculate the value for the bottom level only
        # .isel(plev=-1) targets the 1000hPa layer
        flux_val = (ds['qfx'] * g) / dp_bottom
        
        # Assign it back to the bottom level index
        flux_tendency.values[:, :, :, -1] = flux_val.values

        # Save the tendency due to qfx
        ds['qv_budget_term_qfx'] = flux_tendency
        ds['qv_budget_term_qfx'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'q_v tendency due to upward surface moisture flux'}
        
        # --- Final Residual Equation ---
        ds['qv_budget_term_residual'] = dqv_dt - dynamics - flux_tendency
        ds['qv_budget_term_residual'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Residual (Evaporation, Deposition, and Errors)'}
    else:
        print("Skipping residual: 'time' dimension missing or length 1.")

    return ds

# define function that calculates qv horizontal advection
def calculate_horizontal_qv_advection_4d(ds):
    """
    Calculates the horizontal qv advection and its components for 4D data.
    
    Input Keys assumed:
      - 'uzonal_isobaric'      (m/s)
      - 'umeridional_isobaric' (m/s)
      - 'qv_isobaric' (kg/kg)
      - 'plev'                 (Vertical coord)
    
    Returns:
      ds with added budget terms (units: s^-2)
    """
    
    # --- 1. Map Variables for Convenience ---
    u = ds['uzonal_isobaric']
    v = ds['umeridional_isobaric']
    qv = ds['qv_isobaric']
    
    # --- 2. Setup Constants & Coordinates ---
    OMEGA_EARTH = 7.2921e-5
    RADIUS = 6.371e6
    
    # Convert lat/lon to radians
    lat_rad = np.deg2rad(ds.lat)
    lon_rad = np.deg2rad(ds.lon)
    cos_lat = np.cos(lat_rad)
    tan_lat = np.tan(lat_rad)
    
    # Calculate Grid Spacing (Scalars)
    # Assumes uniform grid spacing in degrees
    dlat = np.deg2rad(ds.lat[1] - ds.lat[0]).item()
    dlon = np.deg2rad(ds.lon[1] - ds.lon[0]).item()

    # --- 3. Helper Function: Gradient wrapper ---
    def grad(var, spacing, dim_name):
        """Wrapper for np.gradient using dimension names"""
        # Find the axis index for the specific dimension name
        axis = var.dims.index(dim_name)
        g = np.gradient(var.values, spacing, axis=axis)
        return var.copy(data=g)

    # --- 4. Calculate Advection Terms ---

    # A. Full Advection
    # - (u * dqv/dx + v * dqv/dy)
    dqv_dx = grad(qv, dlon, 'lon') / (RADIUS * cos_lat)
    dqv_dy = grad(qv, dlat, 'lat') / RADIUS
    
    ds['qv_budget_term_hadv_zonal'] = -1 * (u * dqv_dx)
    ds['qv_budget_term_hadv_zonal'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Full Zonal Advection'}

    ds['qv_budget_term_hadv_meridional'] = -1 * (v * dqv_dy)
    ds['qv_budget_term_hadv_meridional'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Full Meridional Advection'}

    # B. Linearized version
    u_mean = ds.umean
    v_mean = ds.vmean
    qv_mean = ds.qvmean
    u_eddy = u-u_mean
    v_eddy = v-v_mean
    qv_eddy = qv-qv_mean

    ds['qv_budget_term_hadv_zonal_by_eddy'] = -1 * (u_eddy * dqv_dx).astype(float)
    ds['qv_budget_term_hadv_zonal_by_eddy'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Zonal Advection by Eddy Zonal Wind'}
    ds['qv_budget_term_hadv_zonal_by_mean'] = -1 * (u_mean * dqv_dx).astype(float)
    ds['qv_budget_term_hadv_zonal_by_mean'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Zonal Advection by Mean Zonal Wind'}
    ds['qv_budget_term_hadv_meridional_by_eddy'] = -1 * (v_eddy * dqv_dy).astype(float)
    ds['qv_budget_term_hadv_meridional_by_eddy'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Meridional Advection by Eddy Meridional Wind'}
    ds['qv_budget_term_hadv_meridional_by_mean'] = -1 * (v_mean * dqv_dy).astype(float)
    ds['qv_budget_term_hadv_meridional_by_mean'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Meridional Advection by Mean Meridional Wind'}

    # further decompose the advection term

    # calculate the zonal gradient of eddy qv (the mean gradient is 0)
    # code goes here if needed
    
    # calculate the meridional gradient of mean and eddy qv
    dqv_mean_dy = grad(qv_mean, dlat, 'lat') / RADIUS
    dqv_eddy_dy = grad(qv_eddy, dlat, 'lat') / RADIUS

    # calculate and save advection by the eddy
    # Ensure the mean gradient has the same 4D structure as the eddy wind
    # This explicitly adds the 'lon' dimension back to the mean gradient
    dqv_mean_dy_4d, _ = xr.broadcast(dqv_mean_dy, v_eddy)
    
    # Now the multiplication is guaranteed to be element-wise across all 4 axes
    ds['qv_budget_term_hadv_meridional_mean_by_eddy'] = -1 * (v_eddy * dqv_mean_dy_4d).astype(float)
    ds['qv_budget_term_hadv_meridional_mean_by_eddy'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Meridional Advection of Mean qv by Eddy Meridional Wind'}
    ds['qv_budget_term_hadv_meridional_eddy_by_eddy'] = -1 * (v_eddy * dqv_eddy_dy).astype(float)
    ds['qv_budget_term_hadv_meridional_eddy_by_eddy'].attrs = {'units': 'kg kg-1 s-1', 'long_name': 'Meridional Advection of Eddy qv by Eddy Meridional Wind'}
    
    return ds

# ------ call the function
# Directory containing the MPAS output. To set it, create a file named
# local_paths.py next to this code containing: pth = '/your/data/dir/'
try:
    from local_paths import pth
except ImportError:
    pth = '/path/to/MPAS/output/'
fname = pth+'/diags3d_global_nospinup_r1440x720.nc'

minLat = -20
maxLat = 20
ds = xr.open_dataset(fname).sel(lat=slice(minLat,maxLat))

# get qfx from the file containing 2D fields 
fname2D = pth+'/diags_global_nospinup_r1440x720.nc'
ds2D = xr.open_dataset(fname2D).sel(lat=slice(minLat,maxLat))
ds['qfx'] = ds2D['qfx']
ds['mslp'] = ds2D['mslp']
del(ds2D)

# # calculate qv budget
# ds = calculate_qv_budget_4D(ds)

# # save terms
# for varName in ['dqv_dt', 'qv_budget_term_adv_rel', 'qv_budget_term_vert_adv', 'qv_budget_term_residual','qv_budget_term_qfx']:
#     fOut = f"{pth}{varName}_-20-20.nc"
#     ds[varName].astype('float').to_netcdf(fOut)

# read the climo and add the mean winds to avoid re-calculating
fnameClimo = pth+'/climo_diags3d_global_nospinup_r1440x720.nc'
dsClimo = xr.open_dataset(fnameClimo).sel(lat=slice(minLat, maxLat))
ds['umean'] = dsClimo.uzonal_isobaric.mean('lon')
ds['vmean'] = dsClimo.umeridional_isobaric.mean('lon')
ds['qvmean'] = dsClimo.qv_isobaric.mean('lon')
del(dsClimo)
print(ds['qvmean'])

# # calculate and save only the horizonal qv advection
ds = calculate_horizontal_qv_advection_4d(ds)
# for varName in ['qv_budget_term_hadv_zonal', 'qv_budget_term_hadv_meridional', 'qv_budget_term_hadv_zonal_by_eddy', 'qv_budget_term_hadv_zonal_by_mean',\
#                  'qv_budget_term_hadv_meridional_by_eddy', 'qv_budget_term_hadv_meridional_by_mean','qv_budget_term_hadv_meridional_mean_by_eddy', 'qv_budget_term_hadv_meridional_eddy_by_eddy']:
for varName in ['qv_budget_term_hadv_meridional_mean_by_eddy']:

    print(f"saving {varName}")
    fOut = f"{pth}{varName}_-20-20.nc"
    ds[varName].astype('float').to_netcdf(fOut)