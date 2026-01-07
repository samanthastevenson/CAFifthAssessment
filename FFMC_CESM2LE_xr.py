# # Calculating FFMC for FWI for CESM2-LE

#Libraries
import numpy as np
import sys
import glob
import xarray as xr

ens = int(sys.argv[1]) # reading ensemble number index from python run command in bash file

dir_FFMC = '/glade/derecho/scratch/detouma/fire-precip/FWI/FFMC/'
dir_PRECT = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/PRECT/'
dir_TMAX = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/TREFHTMX/'
dir_RH = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/RHREFHT/'
dir_WIND = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1/U10/'

year0 = 1850
year1 = 2100
years = range(year0,(year1+1),1)
nyears = len(years)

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

wind_files_list = []
for file in sorted(glob.glob(dir_WIND+'.nc')):
 wind_files_list.append(file)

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

wind_ens_split = [i.split(wind_files_list,'_')[1] for i in wind_files_list] # finding the ensemble member from the file name
wind_ens_unique = sorted(list(set(wind_ens_split))) # finding a list of unique ensembles
wind_files_inds = np.where(np.array(wind_ens_split)==ens_string)[0] # finding all WIND files that match the ensemble
wind_files_ens = wind_files_list[wind_files_inds]

if len(wind_files_ens)>1:
 xr_wind = xr.open_mfdataset(wind_files_ens) # if the ensemble has more than one file, then use open_mfdataset
else:
 xr_wind = xr.open_dataset(wind_files_ens[0]) # if the ensemble has just one file, then use open_dataset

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

print('WIND', flush=True)
WIND0 = np.array(xr_wind.U10)
WIND = WIND0*3.6 #m/s to km/h

# initial moisture content
m0 = np.full(fill_value=125,shape=(nlat,nlon)) # initial moisture content - guess
FFMC = np.zeros([ntime,nlat,nlon])

# Influence of rainfall
for dd in range(0,ntime,1):
 #if (dd%500==0):
#  print(str(dd+1) + ' out of ' + str(ntime) + ' days' ,flush=True)
 # effective rainfall
 R_eff = PR[dd,:,:]-0.5
 R_eff[R_eff<0] = 0
 # drying diffusion rate k_d
 k_d = 0.581*np.exp(0.0365*TMAX[dd,:,:])*(0.424*(1-(RH[dd,:,:]/100)**1.7) + 0.0694*np.sqrt(WIND[dd,:,:])*(1-(RH[dd,:,:]/100)**8))
 # drying equilibrium moisture content E_d
 E_d = 0.942*(RH[dd,:,:]**0.679) + 11*np.exp((RH[dd,:,:]-100)/10) + 0.18*(21.1-TMAX[dd,:,:])*(1-np.exp(-0.115*RH[dd,:,:]))
 # wetting diffusion rate k_w
 k_w = 0.581*np.exp(0.0365*TMAX[dd,:,:])*(0.424*(1-((100-RH[dd,:,:])/100)**1.7) + 0.0694*np.sqrt(WIND[dd,:,:])*(1-((100-RH[dd,:,:])/100)**8))
 # wetting equilibrium moisture content E_w
 E_w = 0.618*(RH[dd,:,:]**0.753) + 10*np.exp((RH[dd,:,:]-100)/10) + 0.18*(21.1-TMAX[dd,:,:])*(1-np.exp(-0.115*RH[dd,:,:]))
 m_r = np.full(fill_value=-999.0,shape=m0.shape)
 m_r_small = m0 + (42.5*R_eff*np.exp(-100/(251-m0))*(1-np.exp(-(6.93/R_eff))))
 m_r_large = m_r_small + (0.0015*(m0-150)**2)*np.sqrt(R_eff)
 m_r[m0<=150] = m_r_small[m0<=150]
 m_r[m0>150] = m_r_large[m0>150]
 m_r[m_r>250] = 250
 m_r[m_r<0] = 0
 #
 m = np.full(fill_value=-999.0,shape=m0.shape)
 # if m_r > E_d then fuel is drying at the diffustion rate k_d
 m_drying = E_d + (m_r - E_d)*(10**(-1*k_d))
 # if m_r < E_w then fuel is wetting at the diffustion rate k_w
 m_wetting = E_w - (E_w - m_r)*(10**(-1*k_w))
 #
 m[m_r>E_d] = m_drying[m_r>E_d]
 m[m_r<E_w] = m_wetting[m_r<E_w]
 # if E_w < m_r < E_d then m = m_r
 m[(m_r<E_d)&(m_r>E_w)] = m_r[(m_r<E_d)&(m_r>E_w)]
 # calculate new ffmc
 FFMC[dd,:,:] = 59.5 * (250-m) / (147.2 + m)
 # new moisture content
 m0 = 147.2 * (101 - FFMC[dd,:,:]) / (59.5 + FFMC[dd,:,:])

print('writing FFMC file', flush=True)
xr_FFMC = xr.DataArray(FFMC, name = 'FFMC', dims=['time','lat','lon'], coords = dict(time=time, lat=lat, lon=lon))
xr_FFMC.attrs['description'] = 'FFMC calculated using Dowdy et al. (2009) - scripts by D. Touma (2024)'
xr_FFMC.attrs['ensemble'] = ens_string
nc_encoding = {'FFMC': {'_FillValue':-999.0}}
xr_FFMC.to_netcdf(dir_FFMC+'FFMC_CESM2-LE_'+ens_string+'_'+str(year0)+'0101-'+str(year1)+'1231.nc', encoding=nc_encoding) 