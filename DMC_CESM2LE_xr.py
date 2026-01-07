# # Calculating FFMC for FWI for CESM2-LE

#Libraries
import numpy as np
import sys
import glob
import xarray as xr

ens = int(sys.argv[1]) # reading ensemble number index from python run command in bash file

dir_DMC = '/glade/derecho/scratch/detouma/fire-precip/FWI/DMC/'
dir_PRECT = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/PRECT/'
dir_TMAX = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/TREFHTMX/'
dir_RH = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/RHREFHT/'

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

rh_files_list = []
for file in sorted(glob.glob(dir_RH+'.nc')):
 rh_files_list.append(file)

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

rh_ens_split = [i.split(rh_files_list,'_')[1] for i in rh_files_list] # finding the ensemble member numbers from the file name
rh_ens_unique = sorted(list(set(rh_ens_split))) # finding a list of unique ensembles
rh_files_inds = np.where(np.array(rh_ens_split)==ens_string)[0] # finding all RH files that match the ensemble
rh_files_ens = rh_files_list[rh_files_inds]

if len(rh_files_ens)>1:
 xr_rh = xr.open_mfdataset(rh_files_ens) # if the ensemble has more than one file, then use open_mfdataset
else:
 xr_rh = xr.open_dataset(rh_files_ens[0]) # if the ensemble has just one file, then use open_dataset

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

print('RH', flush=True)
RH = np.array(xr_rh.RHREFHT)
RH = np.ma.masked_array(RH,mask=(RH>100)) #we mask anything greater than 100%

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
 
dmc0 = np.full(fill_value=50,shape=(nlat,nlon))
m0 = 20 + np.exp(5.6348-dmc0/43.43)

DMC = np.full(fill_value=-999.0,shape=(ntime,nlat,nlon))

for tt in range(0,ntime,1):
 doy = tt%ndays
 print(str(tt+1) + ' (doy = '+str(doy+1)+') out of ' + str(ntime) + ' days', flush=True)
 # calculate effective rainfall
 R_day = PR[tt,:,:]
 R_eff = 0.92*R_day - 1.27
 R_eff[R_day<=1.5] = 0
 # coefficient b is a function of dmc0
 b = np.full(fill_value=-999.0, shape=m0.shape)
 b_opt1 =  100/(0.5+0.3*dmc0)
 b_opt2 =  14-1.3*np.log(dmc0)
 b_opt3 = 6.2*np.log(dmc0)-17.2
 b[dmc0<=33] = b_opt1[dmc0<=33]
 b[(dmc0>33)&(dmc0<=65)] = b_opt2[(dmc0>33)&(dmc0<=65)]
 b[dmc0>65] = b_opt3[dmc0>65]
 #modified mositure content
 m_r = m0 + (1000*R_eff)/(48.77+b*R_eff)
 # Wetting phase of DMC
 dmc_r = 244.72 - 43.43*np.log(m_r - 20)
 dmc_r[dmc_r<=0] = 0
 # Drying phase of DMC
 dmc_d = 1.894*(TMAX[tt,:,:]+1.1)*(100-RH[tt,:,:])*L_eff[doy,:,:]*10**(-4)
 dmc_d[TMAX[tt,:,:]<-1.1] = 0 # "adjust" for TMAX < -1.1
 # new dmc
 DMC[tt,:,:] = dmc_r + dmc_d
 # moisture content for duff layer
 m = 20 + np.exp(5.6348-DMC[tt,:,:]/43.43)
 # update initial moisture content
 m0 = m
 # update initial dmc
 dmc0 = DMC[tt,:,:]

print('writing DMC file', flush=True)
xr_DMC = xr.DataArray(DMC, name = 'DMC', dims=['time','lat','lon'], coords = dict(time=time, lat=lat, lon=lon))
xr_DMC.attrs['description'] = 'DMC calculated using Dowdy et al. (2009) - scripts by D. Touma (2024)'
xr_DMC.attrs['ensemble'] = ens_string
nc_encoding = {'DMC': {'_FillValue':-999.0}}
xr_DMC.to_netcdf(dir_DMC+'DMC_CESM2-LE_'+ens_string+'_'+str(year0)+'0101-'+str(year1)+'1231.nc', encoding=nc_encoding) 