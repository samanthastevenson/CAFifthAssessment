# Define threshold exceedance function
def exceed_length(thresh, type, data, time_coords):
    """
    Compute the average length of exceedance events using NumPy.

    Parameters:
    - thresh: 2D array (lat, lon) of thresholds
    - exceed_type: int, -1 for drought (below threshold), 1 for excess (above threshold).
    - data: 3D np.array (time, lat, lon)
    - time_coords: 1D NumPy array of datetime64[ns] corresponding to time_series.

    Returns:
    - mean exceedance length (float), or np.nan if no events found. Units of exceedance length are equal 
      to the units of the time coordinate for the input time series.
    """

    # Broadcast threshold to the shape of data
    time_len, lat, lon = data.shape
    n_cells = lat * lon
    thresh = np.broadcast_to(thresh, (time_len, lat, lon))  # match data shape

    # Create a boolean mask 
    if type == -1:
        # drought/cold spells
        mask = data < thresh
    elif type == 1:
        # pluvials/heat waves
        mask = data > thresh
    else:
        raise ValueError("Invalid exceed_type. Use -1 for drought, 1 for pluvial.")

    # Handle NaNs
    mask &= ~np.isnan(data)
    # Flatten lat/lon for easier looping
    mask = mask.reshape(time_len, n_cells)   # new shape: time x (latxlon)

    # Extract years associated with input time values
    years = pd.to_datetime(time_coords).year
    unique_years = np.unique(years)

    # Define output arrays for longest durations and counts per cell
    sum_longest = np.zeros(n_cells, dtype=float)
    count_years = np.zeros(n_cells, dtype=int)
    #all_durations = np.empty(n_cells, dtype=object)
    #all_start_times = np.empty(n_cells, dtype=object)
    #for i in range(n_cells):
    #    all_durations[i] = []   # initialize as list
    #    all_start_times[i] = []

    # Loop over years
    for y in unique_years:
        year_mask = mask[years == y, :]  # shape (time_in_year, n_cells)
        if year_mask.shape[0] == 0:
            continue

        # Pad and diff to find run starts/ends
        padded = np.pad(year_mask, ((1, 1), (0, 0)), constant_values=False)
        changes = np.diff(padded.astype(np.int8), axis=0)

        # Start and end indices + cell IDs
        start_t, start_c = np.where(changes == 1)
        end_t, end_c = np.where(changes == -1)

        # Pair up starts and ends (guaranteed order from np.where)
        lengths = end_t - start_t  # run durations
        # The cell IDs are in start_c (or end_c, same order)
        cells = start_c

        if lengths.size > 0:
            # Use np.argsort to get an ordering that groups events by grid cell
            order = np.argsort(cells)
            # Make sorted versions of the grid cell and length arrays
            cells_sorted = cells[order]
            lengths_sorted = lengths[order]

            # Now data is stored in order of grid cell: find the places where the cell changes
            boundaries = np.flatnonzero(np.r_[True, cells_sorted[1:] != cells_sorted[:-1]])

            # Get max length per cell using reduceat
            max_per_cell = np.maximum.reduceat(lengths_sorted, boundaries)

            # Corresponding cell IDs
            cell_ids = cells_sorted[boundaries]

            # Store
            sum_longest[cell_ids] += max_per_cell
            count_years[cell_ids] += 1

            # Now store list of all durations for sanity checking purposes
            #for c, s, L in zip(cells, start_t, lengths):
            #    all_durations[c].append(L)
            #    # convert start index into actual datetime
            #    all_start_times[c].append(time_coords[years == y][s])

    # Compute average
    mean_longest = np.divide(
        sum_longest, count_years,
        out=np.full_like(sum_longest, np.nan, dtype=float),
        where=count_years > 0
    )

    return (
        mean_longest.reshape(lat, lon),
        #all_durations.reshape(lat, lon),
        #all_start_times.reshape(lat, lon)
    )



# Define threshold exceedance function
def exceed_length(thresh, exceed_type, data):
    """
    Compute the average length of exceedance events using NumPy.

    Parameters:
    - thresh: 2D array (lat, lon) of thresholds
    - exceed_type: int, -1 for drought (below threshold), 1 for excess (above threshold).
    - data: 3D np.array (time, lat, lon)
    - time_coords: 1D NumPy array of datetime64[ns] corresponding to time_series.

    Returns:
    - mean exceedance length (float), or np.nan if no events found. Units of exceedance length are equal 
      to the units of the time coordinate for the input time series.
    """

    # Check dimensions
    if thresh.shape != data.shape[1:]:
        raise ValueError(
            f"Threshold shape {thresh.shape} does not match data spatial shape {data.shape[1:]}"
        )

    lat, lon = thresh.shape

    # Create a boolean mask 
    if exceed_type == -1:
        # drought/cold spells
        mask = data < thresh
    elif exceed_type == 1:
        # pluvials/heat waves
        mask = data > thresh
    else:
        raise ValueError("Invalid exceed_type. Use -1 for drought, 1 for pluvial.")

    # Handle NaNs
    mask &= ~np.isnan(data)

    # Find changes in the mask to identify start/end of exceedance
    # Pad start/end
    padded = np.pad(mask, ((1, 0), (0, 0), (0, 0)), constant_values=False)

    # Detect beginning of exceedances
    # locations where the logical mask is True at a given time and
    # the previous time step was False
    starts = (mask & ~padded[:-1])

    # Label each event
    # use cumsum to keep track of which exceedance we're in
    # multiply by mask to get rid of values not in an exceedance
    event_labels = np.cumsum(starts, axis=0) * mask

    # Flatten to avoid looping over lat, lon separately
    flat_labels = event_labels.reshape(event_labels.shape[0], -1)  # shape: (time, lat*lon)

    # Define output array
    durations = np.full(flat_labels.shape[1], np.nan)

    # Loop over each time series
    for i in range(flat_labels.shape[1]):
        labels = flat_labels[:, i]

        valid = labels > 0  # ignore zeros
        if not np.any(valid):
            continue

        # Count how many times each label occurs → this gives duration of each event
        event_ids, counts = np.unique(labels[valid], return_counts=True)
        #print(counts)

        # Now take the MAX of event durations
        durations[i] = counts.max()

    # Reshape data array to have dimension lat x lon
    max_durations = durations.reshape(lat, lon)

    return max_durations