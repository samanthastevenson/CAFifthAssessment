# Code to extract data from Cal-Adapt and store in local zarr format
# August 2025

import intake
import xarray as xr

# Open catalog of climate data compiled for the Fifth Assessment Report
cat = intake.open_esm_datastore(
    'https://cadcat.s3.amazonaws.com/cae-collection.json'
)

# List set of models
models = cat.df.source_id.unique()

# note: HadGEM3-GC31-LL only has precipitation data for SSP245 and SSP585
# Filter the list to exclude this model
models = [s for s in models if (s != 'HadGEM3-GC31-LL' and s != 'ensmean' and s != 'ERA5')]

models = models[0:len(models)-1]
print(models)
data_savepath = '/glade/derecho/scratch/samantha/CAFifthAssessment/zarr_data/'


# Loop over models, calculate the precipitation values (HISTORICAL)
drlen_hist = []

for m in range(len(models)):
    # keep track of which model we're working with
    thismod = models[m]
    print(thismod)

    # Extract data paths for this model: historical
    #cat_access_hist = cat.search(
    #    activity_id="LOCA2",
    #    source_id=thismod,
    #    experiment_id="historical",
    #    variable_id="hursmax",
    #    table_id="mon"
    #)

    # Loop over data files, extract historical information
    #for f in range(len(cat_access_hist.df['path'])):
    #    print(cat_access_hist.df['path'][f])

    #    savepath_hist = data_savepath + cat_access_hist.df['source_id'][f] + '_' + cat_access_hist.df['member_id'][f] + '_' + cat_access_hist.df['table_id'][f] + '_' + cat_access_hist.df['variable_id'][f] + '_hist.zarr'
    #    print(savepath_hist)

    #    # Open from intake catalog
    #    ds = xr.open_zarr(cat_access_hist.df['path'][f], storage_options={'anon':True})

    #    # Select only historical period
    #    hist_data = ds.sel(time=slice('1981-01-01', '2010-12-31'))
    #    # Rechunk
    #    hist_total = hist_data.chunk({'time': -1})

     #   # Store in a local zarr format for later use
     #   print("Saving file: " + savepath_hist)
     #   hist_total.to_zarr(savepath_hist, mode='w', safe_chunks=False)

     #   # Open local zarr store
     #   hist_total = xr.open_zarr(savepath_hist)

    # Extract data paths for this model: SSP3-7.0
    cat_access_ssp = cat.search(
        activity_id="LOCA2",
        source_id=thismod,
        experiment_id="ssp370",
        variable_id="hursmax",
        table_id="mon"
    )
    print(cat_access_ssp.df)

    # Loop over data files, extract information
    for f in range(len(cat_access_ssp.df['path'])):
        print(cat_access_ssp.df['path'][f])

        # mid-century
        savepath_mid = data_savepath + cat_access_ssp.df['source_id'][f] + '_' + cat_access_ssp.df['member_id'][f] + '_' + cat_access_ssp.df['table_id'][f] + '_' + cat_access_ssp.df['variable_id'][f] + '_midcent.zarr'
        print(savepath_mid)
        # late-century
        savepath_late = data_savepath + cat_access_ssp.df['source_id'][f] + '_' + cat_access_ssp.df['member_id'][f] + '_' + cat_access_ssp.df['table_id'][f] + '_' + cat_access_ssp.df['variable_id'][f] + '_latecent.zarr'
        print(savepath_late)

        # Open from intake catalog
        ds = xr.open_zarr(cat_access_ssp.df['path'][f], storage_options={'anon':True})

        # Select mid-century period
        mid_data = ds.sel(time=slice('2041-01-01', '2070-12-31'))
        mid_total = mid_data.chunk({'time': -1})

        # Store in a local zarr format for later use
        print("Saving file: " + savepath_mid)
        mid_total.to_zarr(savepath_mid, mode='w', safe_chunks=False)

        # Select late-century period
        late_data = ds.sel(time=slice('2071-01-01', '2100-12-31'))
        late_total = late_data.chunk({'time': -1})

        # Store in a local zarr format for later use
        print("Saving file: " + savepath_late)
        late_total.to_zarr(savepath_late, mode='w', safe_chunks=False)

