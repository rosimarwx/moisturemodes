import xarray as xr
import numpy as np

# define function that calculates vorticity budget and its residual
def calculate_vorticity_budget_4D(ds):
    """
    Calculates the full Barotropic Vorticity Budget for 4D data.
    
    Input Keys assumed:
      - 'uzonal_isobaric'      (m/s)
      - 'umeridional_isobaric' (m/s)
      - 'omg_isobaric'         (Pa/s)
      - 'plev'                 (Vertical coord)
    
    Returns:
      ds with added budget terms (units: s^-2)
    """
    
    # --- 1. Map Variables for Convenience ---
    u = ds['uzonal_isobaric']
    v = ds['umeridional_isobaric']
    w = ds['omg_isobaric']  # Omega
    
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

    # --- 4. Calculate Basic Terms ---
    
    # Coriolis (f) and Beta
    # f = 2 * Omega * sin(lat)
    # beta = 2 * Omega * cos(lat) / R
    f = 2 * OMEGA_EARTH * np.sin(lat_rad)
    beta = (2 * OMEGA_EARTH * cos_lat) / RADIUS
    
    # Horizontal Gradients
    du_dy = grad(u, dlat, 'lat') / RADIUS
    dv_dx = grad(v, dlon, 'lon') / (RADIUS * cos_lat)
    
    # Relative Vorticity (Zeta)
    # zeta = dv/dx - du/dy + (u * tan(phi) / R)
    zeta = dv_dx - du_dy + (u * tan_lat / RADIUS)
    ds['zeta'] = zeta
    ds['zeta'].attrs = {'units': 's-1', 'long_name': 'Relative Vorticity'}
    
    abs_vorticity = zeta + f

    # --- 6. Calculate Budget Terms ---

    # A. Beta Term (Planetary Advection)
    # - v * beta
    ds['term_beta'] = -1 * v * beta
    ds['term_beta'].attrs = {'units': 's-2', 'long_name': 'Beta Term'}

    # B. Relative Advection
    # - (u * dZeta/dx + v * dZeta/dy)
    dzeta_dx = grad(zeta, dlon, 'lon') / (RADIUS * cos_lat)
    dzeta_dy = grad(zeta, dlat, 'lat') / RADIUS
    
    ds['term_adv_rel'] = -1 * (u * dzeta_dx + v * dzeta_dy)
    ds['term_adv_rel'].attrs = {'units': 's-2', 'long_name': 'Relative Advection'}

    # C. Vertical Advection
    # - omega * dZeta/dp
    dzeta_dp = grad(zeta, plev_vals, 'plev')
    ds['term_vert_adv'] = -1 * w * dzeta_dp
    ds['term_vert_adv'].attrs = {'units': 's-2', 'long_name': 'Vertical Advection'}

    # D. Stretching Term
    # (zeta + f) * dOmega/dp
    domega_dp = grad(w, plev_vals, 'plev')
    ds['term_stretching'] = abs_vorticity * domega_dp
    ds['term_stretching'].attrs = {'units': 's-2', 'long_name': 'Vortex Stretching'}

    # E. Tilting Term
    # (dOmega/dy * du/dp) - (dOmega/dx * dv/dp)
    domega_dy = grad(w, dlat, 'lat') / RADIUS
    domega_dx = grad(w, dlon, 'lon') / (RADIUS * cos_lat)
    
    du_dp = grad(u, plev_vals, 'plev')
    dv_dp = grad(v, plev_vals, 'plev')
    
    ds['term_tilting'] = (domega_dy * du_dp) - (domega_dx * dv_dp)
    ds['term_tilting'].attrs = {'units': 's-2', 'long_name': 'Tilting Term'}

    # --- 7. Calculate Residual (Friction) ---
    # We attempt to calculate dZeta/dt if 'time' exists and has len > 1
    if 'time' in ds.dims and ds.sizes['time'] > 1:
        print("Calculating Residual (dZeta/dt - Dynamics)...")
        
        # Local Tendency (s^-2)
        # We take the median diff to be robust against small irregularities, 
        # though usually constant.
        dt_nanoseconds = ds.time.diff('time').median().values
        dt_seconds = float(dt_nanoseconds) / 1e9  # Convert ns to seconds
        
        print(f"Detected time step: {dt_seconds} seconds ({dt_seconds/3600:.1f} hours)")

        dzeta_dt = grad(ds.zeta, dt_seconds, 0)
        
        # # Prepare Shifted Arrays
        # # .shift(time=-1) brings t+1 to the current index
        # zeta_future = ds.zeta.shift(time=-1) 
        
        # # .shift(time=1) brings t-1 to the current index
        # zeta_past = ds.zeta.shift(time=1)
        
        # # Calculate Centered Difference
        # # Formula: (Zeta(t+1) - Zeta(t-1)) / (2 * dt)
        # # The '2 * dt_seconds' represents the total span (e.g., 12 hours)
        # dzeta_dt = (zeta_future - zeta_past) / (2 * dt_seconds)
        
        # Save to Dataset
        ds['dzeta_dt'] = dzeta_dt
        ds['dzeta_dt'].attrs = {
            'units': 's-2', 
            'long_name': 'Vorticity Tendency (Centered Difference)',
            'note': 'First and last time steps are NaN'
        }
        
        # Sum of dynamics
        dynamics = (ds.term_beta + ds.term_adv_rel + 
                    ds.term_vert_adv + ds.term_stretching + ds.term_tilting)
        
        ds['vorticity_budget_residual'] = dzeta_dt - dynamics
        ds['vorticity_budget_residual'].attrs = {'units': 's-2', 'long_name': 'Residual (Friction+Errors)'}
    else:
        print("Skipping residual: 'time' dimension missing or length 1.")

    return ds

# define function that calculates vorticity budget and its residual
def calculate_horizontal_vorticity_advection_4d(ds):
    """
    Calculates the horizontal vorticity advection and its components for 4D data.
    
    Input Keys assumed:
      - 'uzonal_isobaric'      (m/s)
      - 'umeridional_isobaric' (m/s)
      - 'plev'                 (Vertical coord)
    
    Returns:
      ds with added budget terms (units: s^-2)
    """
    
    # --- 1. Map Variables for Convenience ---
    u = ds['uzonal_isobaric']
    v = ds['umeridional_isobaric']
    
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

    # --- 4. Calculate Basic Terms ---
        
    # Horizontal Gradients
    du_dy = grad(u, dlat, 'lat') / RADIUS
    dv_dx = grad(v, dlon, 'lon') / (RADIUS * cos_lat)
    
    # Relative Vorticity (Zeta)
    # zeta = dv/dx - du/dy + (u * tan(phi) / R)
    zeta = dv_dx - du_dy + (u * tan_lat / RADIUS)
    ds['zeta'] = zeta
    ds['zeta'].attrs = {'units': 's-1', 'long_name': 'Relative Vorticity'}
    
    # --- 6. Calculate Budget Terms ---

    # A. Full Advection
    # - (u * dZeta/dx + v * dZeta/dy)
    dzeta_dx = grad(zeta, dlon, 'lon') / (RADIUS * cos_lat)
    dzeta_dy = grad(zeta, dlat, 'lat') / RADIUS
    
    ds['term_hadv_zonal'] = -1 * (u * dzeta_dx)
    ds['term_hadv_zonal'].attrs = {'units': 's-2', 'long_name': 'Full Zonal Advection'}

    ds['term_hadv_meridional'] = -1 * (v * dzeta_dy)
    ds['term_hadv_meridional'].attrs = {'units': 's-2', 'long_name': 'Full Meridional Advection'}

    # B. Linearized version
    u_mean = ds.umean
    v_mean = ds.vmean
    u_eddy = u-u_mean
    v_eddy = v-v_mean

    ds['term_hadv_zonal_by_eddy'] = -1 * (u_eddy * dzeta_dx).astype(float)
    ds['term_hadv_zonal_by_eddy'].attrs = {'units': 's-2', 'long_name': 'Zonal Advection by Eddy Zonal Wind'}
    ds['term_hadv_zonal_by_mean'] = -1 * (u_mean * dzeta_dx).astype(float)
    ds['term_hadv_zonal_by_mean'].attrs = {'units': 's-2', 'long_name': 'Zonal Advection by Mean Zonal Wind'}
    ds['term_hadv_meridional_by_eddy'] = -1 * (v_eddy * dzeta_dy).astype(float)
    ds['term_hadv_meridional_by_eddy'].attrs = {'units': 's-2', 'long_name': 'Meridional Advection by Eddy Meridional Wind'}
    ds['term_hadv_meridional_by_mean'] = -1 * (v_mean * dzeta_dy).astype(float)
    ds['term_hadv_meridional_by_mean'].attrs = {'units': 's-2', 'long_name': 'Meridional Advection by Mean Meridional Wind'}

    # further decompose the advection term

    # calculate the mean zeta and subtract it to obtain the eddy
    zeta_mean = zeta.mean(dim='time').mean(dim='lon')
    zeta_eddy = zeta-zeta_mean

    # calculate the zonal gradient of eddy zeta (the mean gradient is 0)
    # code goes here if needed
    
    # calculate the meridional gradient of mean and eddy zeta
    dzeta_mean_dy = grad(zeta_mean, dlat, 'lat') / RADIUS
    dzeta_eddy_dy = grad(zeta_eddy, dlat, 'lat') / RADIUS

    # calculate and save advection by the eddy, which is our term of interest
    ds['term_hadv_meridional_mean_by_eddy'] = -1 * (v_eddy * dzeta_mean_dy).astype(float)
    ds['term_hadv_meridional_mean_by_eddy'].attrs = {'units': 's-2', 'long_name': 'Meridional Advection of Mean Vorticity by Eddy Meridional Wind'}
    ds['term_hadv_meridional_eddy_by_eddy'] = -1 * (v_eddy * dzeta_eddy_dy).astype(float)
    ds['term_hadv_meridional_eddy_by_eddy'].attrs = {'units': 's-2', 'long_name': 'Meridional Advection of Eddy Vorticity by Eddy Meridional Wind'}
    
    return ds

# ------ call the function
# Directory containing the MPAS output. To set it, create a file named
# local_paths.py next to this code containing: pth = '/your/data/dir/'
try:
    from local_paths import pth
except ImportError:
    pth = '/path/to/MPAS/output/'
fname = pth+'/diags3d_global_nospinup_r1440x720.nc'
# fname = 'diags3d_global_nospinup_r3600x1800.nc'

minLat = -20
maxLat = 20
ds = xr.open_dataset(fname).sel(lat=slice(minLat,maxLat))

# read the climo and add the mean winds to avoid re-calculating
fnameClimo = pth+'/climo_diags3d_global_nospinup_r1440x720.nc'
dsClimo = xr.open_dataset(fnameClimo).sel(lat=slice(minLat, maxLat))
ds['umean'] = dsClimo.uzonal_isobaric.mean('lon')
ds['vmean'] = dsClimo.umeridional_isobaric.mean('lon')
del(dsClimo)

# # calculate vorticity budget
# ds = calculate_vorticity_budget_4D(ds)

# # # save terms
# # fOut = f"{pth}vorticity_budget_residual_-20-20.nc"
# # ds.vorticity_budget_residual.astype('float').to_netcdf(fOut)

# # save other terms
# for varName in ['term_beta', 'dzeta_dt']:#['term_adv_rel', 'term_vert_adv', 'term_stretching', 'term_tilting']:
#     fOut = f"{pth}vorticity_budget_{varName}_-20-20.nc"
#     ds[varName].astype('float').to_netcdf(fOut)

# # calculate and save only the horizonal vorticity advection
ds = calculate_horizontal_vorticity_advection_4d(ds)
# for varName in ['term_hadv_zonal', 'term_hadv_meridional', 'term_hadv_zonal_by_eddy', 'term_hadv_zonal_by_mean',\
#                 'term_hadv_meridional_by_eddy', 'term_hadv_meridional_by_mean']:
for varName in ['term_hadv_meridional_eddy_by_eddy']:
    print(f"saving {varName}")
    fOut = f"{pth}{varName}_-20-20.nc"
    ds[varName].astype('float').to_netcdf(fOut)