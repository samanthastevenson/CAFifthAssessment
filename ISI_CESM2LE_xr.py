# # Calculating FFMC for FWI for CESM2-LE

#Libraries
import numpy as np
import sys
import glob
import xarray as xr

ens = int(sys.argv[1]) # reading ensemble number index from python run command in bash file

dir_FFMC = '/glade/derecho/scratch/detouma/fire-precip/FWI/FFMC/'
dir_ISI = '/glade/derecho/scratch/detouma/fire-precip/FWI/ISI/'
dir_WIND = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/U10/'

year0 = 1850
year1 = 2100
years = range(year0,(year1+1),1)
nyears = len(years)

print('reading in variable files', flush=True)

wind_files_list = []
for file in sorted(glob.glob(dir_WIND+'.nc')):
 wind_files_list.append(file)

wind_ens_split = [i.split(wind_files_list,'_')[1] for i in wind_files_list] # finding the ensemble member from the file name
wind_ens_unique = sorted(list(set(wind_ens_split))) # finding a list of unique ensembles
ens_string = wind_ens_unique[ens]
wind_files_inds = np.where(np.array(wind_ens_split)==ens_string)[0] # finding all WIND files that match the ensemble
wind_files_ens = wind_files_list[wind_files_inds]

if len(wind_files_ens)>1:
 xr_wind = xr.open_mfdataset(wind_files_ens) # if the ensemble has more than one file, then use open_mfdataset
else:
 xr_wind = xr.open_dataset(wind_files_ens[0]) # if the ensemble has just one file, then use open_dataset

print('WIND', flush=True)
WIND0 = np.array(xr_wind.U10)
WIND = WIND0*3.6 #m/s to km/h

# read in FFMC

print('FFMC', flush=True)
ffmc_file = 'FFMC_CESM2-LE_'+ens_string+'_'+str(year0)+'0101-'+str(year1)+'1231.nc'
ffmc_xr = xr.open_dataset(dir_FFMC+ffmc_file)
FFMC = np.array(ffmc_xr.FFMC)

#reading in dimensions/coords from xr_wind
time = xr_wind.time
lat = xr_wind.lat
lon = xr_wind.lon

ntime = len(time)
nlat = len(lat)
nlon = len(lon)

print('masking high vals of wind', flush=True)
WIND = np.ma.masked_array(WIND,mask=(WIND>100)) # limited to 100 km/h

ISI = np.full(fill_value=-999.0,shape=(ntime,nlat,nlon))

for tt in range(0,ntime,1):
 print(str(tt+1)+' out of ' +str(ntime), flush=True)
 FW = np.exp(0.05039*WIND[tt,:,:])
 m = 147.2 * (101.0 - FFMC[tt,:,:]) / (59.5 + FFMC[tt,:,:])
 FF = 91.9*np.exp(-0.1386*m)*(1+((m**5.31)/(4.93*10**7)))
 ISI[tt,:,:] = 0.208*FW*FF

print('writing ISI file', flush=True)
xr_ISI = xr.DataArray(FFMC, name = 'ISI', dims=['time','lat','lon'], coords = dict(time=time, lat=lat, lon=lon))
xr_ISI.attrs['description'] = 'ISI calculated using Dowdy et al. (2009) - scripts by D. Touma (2024)'
xr_ISI.attrs['ensemble'] = ens_string
nc_encoding = {'ISI': {'_FillValue':-999.0}}
xr_ISI.to_netcdf(dir_ISI+'ISI_CESM2-LE_'+ens_string+'_'+str(year0)+'0101-'+str(year1)+'1231.nc', encoding=nc_encoding) 