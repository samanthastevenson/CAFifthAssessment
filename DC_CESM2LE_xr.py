# # Calculating FFMC for FWI for CESM2-LE

#Libraries
import numpy as np
import sys
import glob
import xarray as xr

ens = int(sys.argv[1]) # reading ensemble number index from python run command in bash file

dir_DC = '/glade/derecho/scratch/detouma/fire-precip/FWI/DC/'
dir_PRECT = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/PRECT/'
dir_TMAX = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/TREFHTMX/'

year0 = 1850
year1 = 2100
years = range(year0,(year1+1),1)
nyears = len(years)
ndays = 365

print('reading in variable files', flush=True)

pr_files_list = []
for file in sorted(glob.glob(dir_PRECT+'.nc')):
 pr_files_list.append(file)

tmax_files_list = []
for file in sorted(glob.glob(dir_TMAX+'.nc')):
 tmax_files_list.append(file)

pr_ens_split = [i.split(pr_files_list,'_')[1] for i in pr_files_list] # finding the ensemble member from the file name
pr_ens_unique = sorted(list(set(pr_ens_split))) # finding a list of unique ensembles
ens_string = pr_ens_unique[ens] # selecting the ensemble member for the index selected use "ens"
pr_files_inds = np.where(np.array(pr_ens_split)==ens_string)[0] # finding all PR files that match the ensemble
pr_files_ens = pr_files_list[pr_files_inds]

if len(pr_files_ens)>1:
 xr_pr = xr.open_mfdataset(pr_files_ens) # if the ensemble has more than one file, then use open_mfdataset
else:
 xr_pr = xr.open_dataset(pr_files_ens[0]) # if the ensemble has just one file, then use open_dataset

tmax_ens_split = [i.split(tmax_files_list,'_')[1] for i in tmax_files_list] # finding the ensemble member from the file name
tmax_ens_unique = sorted(list(set(tmax_ens_split))) # finding a list of unique ensembles
tmax_files_inds = np.where(np.array(tmax_ens_split)==ens_string)[0] # finding all TMAX files that match the ensemble that was selected from pr
tmax_files_ens = tmax_files_list[tmax_files_inds]

if len(tmax_files_ens)>1:
 xr_tmax = xr.open_mfdataset(tmax_files_ens) # if the ensemble has more than one file, then use open_mfdataset
else:
 xr_tmax = xr.open_dataset(tmax_files_ens[0]) # if the ensemble has just one file, then use open_dataset

#reading in dimensions/coords from xr_pr
time = xr_pr.time
lat = xr_pr.lat
lon = xr_pr.lon

ntime = len(time)
nlat = len(lat)
nlon = len(lon)

print('creating np arrays from xarrays', flush=True)

print('PR', flush=True)
PR0 = np.array(xr_pr.PRECT)
PR = PR0*86400*1000 #to mm/day

print('TMAX', flush=True)
TMAX0 = np.array(xr_tmax.TREFHTMX)
TMAX = TMAX0 - 273.15 #K to deg C 

def daylength(dayOfYear, lat): # copied from https://gist.github.com/anttilipp/ed3ab35258c7636d87de6499475301ce
 latInRad = np.deg2rad(lat)
 declinationOfEarth = 23.45*np.sin(np.deg2rad(360.0*(283.0+dayOfYear)/365.0))
 if_calc = -np.tan(latInRad) * np.tan(np.deg2rad(declinationOfEarth))
 return_array = np.full(fill_value=-999.0,shape=lat.shape)
 return_array[if_calc<=-1.0] = 24.0
 return_array[if_calc>=1.0] = 0.0
 hour_angle= np.rad2deg(np.arccos(-np.tan(latInRad) * np.tan(np.deg2rad(declinationOfEarth))))
 return_array[(if_calc>-1.0)&(if_calc<1.0)] = 2*hour_angle[(if_calc>-1.0)&(if_calc<1.0)]/15
 return return_array

day_length = np.full(fill_value=-999.0,shape=(ndays,nlat,nlon))
for dd in range(0,ndays,1):
 doy = dd + 1
 day_length_1d = daylength(doy,lat)
 day_length[dd,:,:] = np.broadcast_to(day_length_1d, shape=(nlon,nlat)).T

L_eff = day_length - 3 # approx 3 hours less than duration of daylight
L_eff[L_eff<0] = 0

# global implementation of effective day length
L_f = 1.43*L_eff - 4.25
L_f[L_f<-1.6] = -1.6

dc0 = np.full(fill_value=15.0,shape=(nlat,nlon))

print('DC calculation', flush=True)
DC = np.full(fill_value=-999.0,shape=(ntime,nlat,nlon))

for tt in range(0,ntime,1):
 doy = tt%ndays
 #effective rainfall
 R_day = PR[tt,:,:]
 R_eff = 0.83*R_day - 1.27
 R_eff[R_day<=2.8] = 0
 # rainfall phase
 q0 = 800*np.exp((-1*dc0)/400)
 q_r = q0 + 3.937*R_eff
 dc_r = 400*np.log(800/q_r)
 dc_r[dc_r<=0] = 0
 # drying phase
 tmax_day = TMAX[tt,:,:]
 L_f_day = L_f[doy,:,:]
 dc_d = 0.5*(0.36*(tmax_day+2.8)+L_f_day)
 dc_d[tmax_day<=-2.8] = 0.5*L_f_day[tmax_day<=-2.8]
 # new drought code
 DC[tt,:,:] = dc_r+dc_d
 # update initial values
 dc0 = DC[tt,:,:]

print('writing DC file', flush=True)
xr_DC = xr.DataArray(DC, name = 'DC', dims=['time','lat','lon'], coords = dict(time=time, lat=lat, lon=lon))
xr_DC.attrs['description'] = 'DC calculated using Dowdy et al. (2009) - scripts by D. Touma (2024)'
xr_DC.attrs['ensemble'] = ens_string
nc_encoding = {'DC': {'_FillValue':-999.0}}
xr_DC.to_netcdf(dir_DC+'DC_CESM2-LE_'+ens_string+'_'+str(year0)+'0101-'+str(year1)+'1231.nc', encoding=nc_encoding) 