# # Calculating FFMC for FWI for CESM2-LE

#Libraries
import numpy as np
import sys
import glob
import xarray as xr

ens = int(sys.argv[1]) # reading ensemble number index from python run command in bash file

dir_BUI = '/glade/derecho/scratch/detouma/fire-precip/FWI/BUI/'
dir_DMC = '/glade/derecho/scratch/detouma/fire-precip/FWI/DMC/' 
dir_DC = '/glade/derecho/scratch/detouma/fire-precip/FWI/DC/'

year0 = 1850
year1 = 2100
years = range(year0,(year1+1),1)
nyears = len(years)

print('reading in variable files', flush=True)

print('DMC')
dmc_files_list = []
for file in sorted(glob.glob(dir_DMC+'*.nc')):
 dmc_files_list.append(file)

dmc_ens_split = [i.split('_')[2] for i in dmc_files_list]
dmc_ens_unique = sorted(list(set(dmc_ens_split))) # finding a list of unique ensembles
ens_string = dmc_ens_unique[ens]
dmc_ens_ind = np.where(np.array(dmc_ens_split)==ens_string)[0][0]
dmc_file = dmc_files_list[dmc_ens_ind]

dmc_xr = xr.open_dataset(dmc_file)
DMC = np.array(dmc_xr.DMC)
# read in FFMC

print('DC', flush=True)
dc_file = 'DC_CESM2-LE_'+ens_string+'_'+str(year0)+'0101-'+str(year1)+'1231.nc'
dc_xr = xr.open_dataset(dir_DC+dc_file)
DC = np.array(dc_xr.DC)

#reading in dimensions/coords from xr_dmc
time = dmc_xr.time
lat = dmc_xr.lat
lon = dmc_xr.lon

ntime = len(time)
nlat = len(lat)
nlon = len(lon)

BUI = np.full(fill_value=-999.0,shape=(ntime,nlat,nlon))
# BUI
for tt in range(0,ntime,1):
 #print(str(tt+1)+' out of ' +str(ntime), flush=True)
 DMC_day = DMC[tt,:,:]
 DC_day = DC[tt,:,:]
 bui_opt1 = 0.8*DMC_day*DC_day/(DMC_day+0.4*DC_day)
 bui_opt2 = DMC_day - (1 - 0.8*(DMC_day+0.4*DC_day)) * (0.92 + (0.0114*DMC_day)**1.7)
 BUI_day = np.full(fill_value=-999.0,shape=DMC_day.shape)
 BUI_day[DMC_day<=(0.4*DC_day)] = bui_opt1[DMC_day<=(0.4*DC_day)]
 BUI_day[DMC_day>(0.4*DC_day)] = bui_opt2[DMC_day>(0.4*DC_day)]
 BUI_day[BUI_day<0] = 0
 BUI[tt,:,:] = BUI_day

print('writing BUI file', flush=True)
xr_BUI = xr.DataArray(BUI, name = 'BUI', dims=['time','lat','lon'], coords = dict(time=time, lat=lat, lon=lon))
xr_BUI.attrs['description'] = 'BUI calculated using Dowdy et al. (2009) - scripts by D. Touma (2024)'
xr_BUI.attrs['ensemble'] = ens_string
nc_encoding = {'BUI': {'_FillValue':-999.0}}
xr_BUI.to_netcdf(dir_BUI+'BUI_CESM2-LE_'+ens_string+'_'+str(year0)+'0101-'+str(year1)+'1231.nc', encoding=nc_encoding) 