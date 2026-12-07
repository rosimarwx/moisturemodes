import xarray as xr
import numpy as np

# define function that calculates vorticity budget and its residual
def calculate_vorticity_budget_flux_form_4D(ds):
    """
    Calculates the full Vorticity Budget in flux form for 4D data.
    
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

    # --- 3. Robust Axis Identification ---
    # We find where 'lat', 'lon', 'plev' are in the 4D array (0,1,2,3)
    # This makes the code safe even if dims are (time, lat, lon, plev)
    lat_ax = u.dims.index('lat')
    lon_ax = u.dims.index('lon')
    lev_ax = u.dims.index('plev')
    
    # --- 4. Helper Function: Gradient wrapper ---
    def grad(var, spacing, axis):
        """Wrapper for np.gradient to return DataArray with correct coords"""
        g = np.gradient(var.values, spacing, axis=axis)
        return var.copy(data=g)

    # --- 5. Calculate Basic Terms ---
    
    # Coriolis (f) 
    # f = 2 * Omega * sin(lat)
    f = 2 * OMEGA_EARTH * np.sin(lat_rad)
    
    # Horizontal Gradients
    du_dy = grad(u, dlat, lat_ax) / RADIUS
    dv_dx = grad(v, dlon, lon_ax) / (RADIUS * cos_lat)
    
    # Relative Vorticity (Zeta)
    # zeta = dv/dx - du/dy + (u * tan(phi) / R)
    zeta = dv_dx - du_dy + (u * tan_lat / RADIUS)
    ds['zeta'] = zeta
    ds['zeta'].attrs = {'units': 's-1', 'long_name': 'Relative Vorticity'}
    
    abs_vorticity = zeta + f

    # --- 6. Calculate Budget Terms ---

    # A. term1: d/dx(u*zeta)
    ds['vorticity_budget_flux_form_term1'] = -1. * grad(u*zeta, dlon, lon_ax) / (RADIUS * cos_lat)
    ds['vorticity_budget_flux_form_term1'].attrs = {'units': 's-2', 'long_name': '-d/dx(u*zeta)'}

    # B. term2: d/dx(omega*dvdp)
    # first calculate dv_dp
    dv_dp = grad(v, plev_vals, lev_ax)
    ds['vorticity_budget_flux_form_term2'] = -1.0*grad(dv_dp*w, dlon, lon_ax) / (RADIUS * cos_lat)
    ds['vorticity_budget_flux_form_term2'].attrs = {'units': 's-2', 'long_name': '-d/dx(omega*dvdp)'}

    # C. term3: d/dy[(zeta+f)*v]
    ds['vorticity_budget_flux_form_term3'] = -1.0 * grad(abs_vorticity*v, dlat, lat_ax) / RADIUS
    ds['vorticity_budget_flux_form_term3'].attrs = {'units': 's-2', 'long_name': '-d/dy(v*abs_vorticity)'}

    # D. term4: d/dy(omega*dudp)
    du_dp = grad(u, plev_vals, lev_ax)
    ds['vorticity_budget_flux_form_term4'] = grad(du_dp*w, dlat, lat_ax) / RADIUS
    ds['vorticity_budget_flux_form_term4'].attrs = {'units': 's-2', 'long_name': 'd/dy(omega*dudp)'}

    # E. Add extra terms
    fdwdp = f * grad(w, plev_vals, lev_ax)
    ds['vorticity_budget_flux_form_fdwdp'] = fdwdp
    ds['vorticity_budget_flux_form_fdwdp'].attrs = {'units': 's-2', 'long_name': 'f*dwdp'}

    ds['vorticity_budget_flux_form_beta'] = -grad(v*f, dlat, lat_ax) / RADIUS
    ds['vorticity_budget_flux_form_beta'].attrs = {'units': 's-2', 'long_name': '-d/dy(v*beta)'}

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
        dynamics = (ds.vorticity_budget_flux_form_term1 +\
                    ds.vorticity_budget_flux_form_term2 +\
                    ds.vorticity_budget_flux_form_term3 +\
                    ds.vorticity_budget_flux_form_term4)
        
        ds['vorticity_budget_flux_form_residual'] = dzeta_dt - dynamics
        ds['vorticity_budget_flux_form_residual'].attrs = {'units': 's-2', 'long_name': 'Residual (Friction+Errors)'}
    else:
        print("Skipping residual: 'time' dimension missing or length 1.")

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

# calculate vorticity budget
ds = calculate_vorticity_budget_flux_form_4D(ds)

# # save terms
for varName in ['vorticity_budget_flux_form_term1',
                'vorticity_budget_flux_form_term2',
                'vorticity_budget_flux_form_term3',
                'vorticity_budget_flux_form_term4',
                'vorticity_budget_flux_form_residual',
                'vorticity_budget_flux_form_fdwdp',
                'vorticity_budget_flux_form_beta']:
    fOut = f"{pth}{varName}_-20-20.nc"
    ds[varName].astype('float').to_netcdf(fOut)