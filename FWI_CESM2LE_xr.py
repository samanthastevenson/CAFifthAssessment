# # Calculating FFMC for FWI for CESM2-LE

#Libraries
import numpy as np
import sys
import glob
import xarray as xr

ens = int(sys.argv[1]) # reading ensemble number index from python run command in bash file

dir_BUI = '/glade/derecho/scratch/detouma/fire-precip/FWI/BUI/'
dir_ISI = '/glade/derecho/scratch/detouma/fire-precip/FWI/ISI/' 
dir_FWI = '/glade/derecho/scratch/detouma/fire-precip/FWI/FWI/'

year0 = 1850
year1 = 2100
years = range(year0,(year1+1),1)
nyears = len(years)

print('reading in variable files', flush=True)

print('BUI')
bui_files_list = []
for file in sorted(glob.glob(dir_BUI+'*.nc')):
 bui_files_list.append(file)

bui_ens_split = [i.split('_')[2] for i in bui_files_list]
bui_ens_unique = sorted(list(set(bui_ens_split))) # finding a list of unique ensembles
ens_string = bui_ens_unique[ens]
bui_ens_ind = np.where(np.array(bui_ens_split)==ens_string)[0][0]
dmc_file = bui_files_list[bui_ens_ind]

bui_xr = xr.open_dataset(bui_file)
BUI = np.array(bui_xr.BUI)

print('ISI', flush=True)
isi_file = 'ISI_CESM2-LE_'+ens_string+'_'+str(year0)+'0101-'+str(year1)+'1231.nc'
isi_xr = xr.open_dataset(dir_ISI+isi_file)
ISI = np.array(isi_xr.ISI)

#reading in dimensions/coords from bui_xr
time = bui_xr.time
lat = bui_xr.lat
lon = bui_xr.lon

ntime = len(time)
nlat = len(lat)
nlon = len(lon)

FWI = np.full(fill_value=-999.0,shape=(ntime, nlat, nlon))

for tt in range(0,ntime,1):
 print(str(tt+1) +' out of ' +str(ntime), flush=True)
 BUI_day = BUI[tt,:,:]
 ISI_day = ISI[tt,:,:]
 Fd_opt1 = 0.626*BUI_day**0.809 + 1
 Fd_opt2 = 1000/(25 + 108.64*np.exp(-0.023*BUI_day))
 Fd = np.full(fill_value=-999.0,shape=BUI_day.shape)
 Fd[BUI_day<=80] = Fd_opt1[BUI_day<=80]
 Fd[BUI_day>80] = Fd_opt2[BUI_day>80]
 B = 0.1*Fd*ISI_day
 FWI_day = B
 FWI_day[B>=1] = np.exp(2.72*(0.434*np.log(B[B>=1]))**0.647)
 FWI[tt,:,:] = FWI_day

print('writing FWI file', flush=True)
xr_FWI = xr.DataArray(FWI, name = 'FWI', dims=['time','lat','lon'], coords = dict(time=time, lat=lat, lon=lon))
xr_FWI.attrs['description'] = 'FWI calculated using Dowdy et al. (2009) - scripts by D. Touma (2024)'
xr_FWI.attrs['ensemble'] = ens_string
nc_encoding = {'FWI': {'_FillValue':-999.0}}
xr_FWI.to_netcdf(dir_FWI+'FWI_CESM2-LE_'+ens_string+'_'+str(year0)+'0101-'+str(year1)+'1231.nc', encoding=nc_encoding) 