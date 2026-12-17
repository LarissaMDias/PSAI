#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 16:02:48 2026

Data obtained from: Northwest Environmental Moorings ERDDAP
https://nwem.apl.uw.edu/erddap/index.html
-select Data as ORCA{#} - {Station Name}: L1 Profile Data
 *L1 is the original profile data, ungridded
-use the Table DAP Data option
-select the following:
 --buoy_name
 --longitude (buoy longitude, degrees_east)
 --latitude (buoy latitude, degrees_north)
 --sample_number
 --cast_number
 --time (Cast Time, UTC)
 --sample_time
 --sea_water_temperature (degree_C)
 --sea_water_temperature_qc_agg
 --sea_water_practical_salinity (PSU)
 --sea_water_practical_salinity_qc_agg
 --depth (m)
 --mass_concentration_of_chlorophyll_a_in_sea_water (mg * m-3)
 --mass_concentration_of_chlorophyll_a_in_sea_water_qc_agg
 --mole_concentration_of_nitrate_in_sea_water (umol * kg-1)
 --mole_concentration_of_nitrate_in_sea_water_qc_agg
 --mass_concentration_of_oxygen_in_sea_water (mg * L^-1)
 --mass_concentration_of_oxygen_in_sea_water_qc_agg
-save as .ncCF (NetCDF-3 CF Discrete Sampling Geometries file) file
-rename as "orca_{2-letter station abbreviation}_orig.nc"

Quality control of ORCA buoy data. Buoy names, longitude, latitude, and station
names are as follows. Please see the affiliated QC manual for further 
information.

Carr Inlet, -122.73000, 47.28000, 'CI'
Dabob Bay, -122.80292, 47.80342, 'DB'
Hoodsport, -123.11258333, 47.42181666, 'HS'
Hansville, -122.62785, 47.90775, 'HV'
Point Wells, -122.3916667, 47.76116667, 'PW'
Twanoh, -123.00833333, 47.375, 'TW'

Data are as follows; please note that data are gridded to pre-defined pressure
levels through interpolation; missing values are -555:
  --buoy_name
  --longitude (buoy longitude, degrees_east)
  --latitude (buoy latitude, degrees_north)
  --sample_number; sample within a cast
  --cast_num; cast/profile
  --cast_start_time; UTC start time of the given cast profile in seconds 
    since 1970-01-01T00:00:00Z    
  --sample_time; time of cast samples in UTC seconds since 1970-01-01T00:00:00Z
  --depth (z); down is positive from sea surface in m
  --cast_number; number of the cast for a specific buoy    
  --sea_water_temperature; degree C
  --sea_water_temperature_qc_aggregate; QARTOD Aggregate flag of 1, 2, 3, 4, 9
  --sea_water_practical_salinity and sea_water_practical_salinity_qc_aggregate
        - see above for flag info; same as for temperature
  --mass_concentration_of_chlorophyll_a_in_sea_water; based upon fluoroescence 
        taken from fluorometer in mg m-3; affiliated _qc_aggregate
  --mole_concentration_of_nitrate_in_sea_water; Molar concentration of NO3- in 
        umol kg-1; affiliated _qc_aggregate
  --mass_concentration_of_oxygen_in_sea_water; concentration of dissolved 
        oxygen in water in mg L-1; affilicated _qc_aggregate
    
QC flags are as follows:
    1 - PASS
    2 - NOT EVALUATED
    3 - SUSPECT
    4 - FAIL
    9 - MISSING

@author: lara
"""
import xarray as xr
from pathlib import Path
import numpy as np
import pandas as pd
import gsw
import matplotlib.pyplot as plt
from PyESPER.mixed import mixed

# First find the NetCDF3 file, which was previously downloaded from ERDDAP
StationName = "DB" # choose any station abbreviation here

script_dir = Path(__file__).resolve().parent
FileName = script_dir / "Original_ORCA_data" / f"orca_{StationName}_orig.nc"

ds = xr.open_dataset(FileName, engine="scipy")

# Inspect the dataset contents
print(ds)
print("\nVariables:")
print(list(ds.data_vars))
print("\nCoordinates:")
print(list(ds.coords))

measurement_vars = [
    "sea_water_temperature",
    "sea_water_practical_salinity",
    "mass_concentration_of_chlorophyll_a_in_sea_water",
    "mole_concentration_of_nitrate_in_sea_water",
    "mass_concentration_of_oxygen_in_sea_water",
]

for name in measurement_vars:
    values = ds[name]
    missing = values.isnull() | ~np.isfinite(values) | values.isin([-555, -127])
    print(
        f"{name}: {int(missing.sum().item()):,} missing/invalid "
        f"of {values.size:,} ({100 * missing.mean().item():.1f}%)"
    )

print("\nDataset title:", ds.attrs.get("title"))
print("Global attributes:", list(ds.attrs))
# %% First get rid of any poor quality flags
# Provided for salinity, chlorophyll, NO3, DO, and temperature. Bad data has 
# already been removed during gridding, but we want to also remove suspect
# data  or -127, -555 flags

output_file = f"ORCA_{StationName}_qc_filtered.nc"

# data_df: measurement data; qc_df: corresponding QC flags in matching row 
# order
variables = [
    "sea_water_temperature",
    "sea_water_practical_salinity",
    "mass_concentration_of_chlorophyll_a_in_sea_water",
    "mole_concentration_of_nitrate_in_sea_water",
    "mass_concentration_of_oxygen_in_sea_water",
]

for name in variables + [
    "cast_number", "sample_number", "time", "sample_time", "depth"
]:
    if name in ds:
        print(name, ds[name].dims, ds[name].shape)

print(dict(ds.sizes))

# Apply aggregate QC: retain measurements with QC flag 1.
for variable in variables:
    qc_variable = f"{variable}_qc_agg"
    if variable not in ds or qc_variable not in ds:
        raise KeyError(f"Missing field: {variable} or {qc_variable}")

    valid = (
        (ds[qc_variable] == 1)
        & ds[variable].notnull()
        & ~ds[variable].isin([-555, -127])
    )
    ds[variable] = ds[variable].where(valid)

# Select measurements, matching QC fields, and L1 identifiers/metadata.
qc_variables = [f"{variable}_qc_agg" for variable in variables]
fields = variables + qc_variables + [
    "buoy_name",
    "longitude",
    "latitude",
    "cast_number",
    "sample_number",
    "time",         # cast start time
    "sample_time",  # time of individual sample
    "depth",
]

missing = [name for name in fields if name not in ds.variables and name not in ds.coords]
if missing:
    raise KeyError(f"Missing expected fields: {missing}")

obs = ds[fields].to_dataframe().reset_index()

# Rename L1 fields to match the names used by the rest of your script.
obs = obs.rename(columns={
    "time": "cast_start_time",
    "sample_time": "time",
    "depth": "z",
    "longitude": "lon",
    "latitude": "lat",
})

obs["time"] = pd.to_datetime(obs["time"], utc=True, errors="coerce")
obs["cast_start_time"] = pd.to_datetime(
    obs["cast_start_time"], utc=True, errors="coerce"
)
obs["year"] = obs["time"].dt.year

# Unique ID for each dataframe row. Retain cast_number/sample_number as source IDs.
obs["index"] = np.arange(len(obs), dtype=np.int64)

for variable in variables:
    qc_variable = f"{variable}_qc_agg"
    if variable not in ds or qc_variable not in ds:
        raise KeyError(f"Missing measurement or QC variable: {variable} / {qc_variable}")

    valid = (
        (ds[qc_variable] == 1)
        & ds[variable].notnull()
        & ~ds[variable].isin([-555, -127])
    )
    ds[variable] = ds[variable].where(valid)

# Save here if desired
# ds.to_netcdf(output_file)
# ds.close()
# %% Unit conversions
# Needed | Have:
# time (datetime UTC) | sample_time (datetime64[ns], UTC when decoded)
# CT | sea_water_temperature (deg C; in situ temperature)
# SA | sea_water_practical_salinity
# Chl (mg m-3) | mass_concentration_of_chlorophyll_a_in_sea_water (mg m-3)
# NO3 (uM) | mole_concentration_of_nitrate_in_sea_water (umol/kg)
# DO (uM) | mass_concentration_of_oxygen_in_sea_water (mg/L)
# z | depth (m)
# lon | longitude (deg -180 to 180)
# lat | latitude (deg -90 to 90)
# year | NaN (extract from sample_time)
#
# Pre-defined
# source: orca
# otype: moor
# name: StationName
# cruise: None
# index: created
    
# Handling time first, which is already datetimeUTC but needs timezone-
# awareness

print(ds.sizes)
print("temperature dimensions:", ds["sea_water_temperature"].dims)

qc_columns = [f"{v}_qc_agg" for v in variables]

keep_columns = variables + qc_columns + [
    "buoy_name",
    "longitude",
    "latitude",
    "sample_number",
    "cast_number",
    "time",         # cast start time in this L1 file
    "sample_time",  # individual sample time
    "depth",
]

missing = [c for c in keep_columns if c not in ds.variables and c not in ds.coords]
if missing:
    raise KeyError(f"Missing expected L1 fields: {missing}")

obs = (
    ds[keep_columns]
    .to_dataframe()
    .reset_index()
)

# Preserve cast time, and use sample_time as the observation time.
obs = obs.rename(columns={
    "time": "cast_start_time",
    "sample_time": "time",
    "depth": "z",
    "longitude": "lon",
    "latitude": "lat",
})

obs["time"] = pd.to_datetime(obs["time"], utc=True)
obs["cast_start_time"] = pd.to_datetime(obs["cast_start_time"], utc=True)
obs["time"] = obs["time"].fillna(obs["cast_start_time"])
obs["year"] = obs["time"].dt.year

# Unique dataframe row ID; keep cast_number and sample_number too.
obs["index"] = np.arange(len(obs), dtype=np.int64)



station_coords = {
    "CI": (-122.73000, 47.28000),
    "DB": (-122.80292, 47.80342),
    "HS": (-123.11258333, 47.42181666),
    "HV": (-122.62785, 47.90775),
    "PW": (-122.3916667, 47.76116667),
    "TW": (-123.00833333, 47.375),
}

obs["lon"], obs["lat"] = station_coords[StationName]
obs["source"] = "orca"
obs["name"] = StationName
obs["cruise"] = None
obs["otype"] = "moor"

SP = obs["sea_water_practical_salinity"].to_numpy(dtype=float)
z = obs["z"].to_numpy(dtype=float)       # positive downward, meters
lat = obs["lat"].to_numpy(dtype=float)
lon = obs["lon"].to_numpy(dtype=float)

p = gsw.p_from_z(-z, lat)                # pressure, dbar
obs["SA"] = gsw.SA_from_SP(SP, p, lon, lat)  # Absolute Salinity

obs["CT"] = gsw.CT_from_t(
    obs["SA"].to_numpy(dtype=float),
    obs["sea_water_temperature"].to_numpy(dtype=float),  # in-situ °C
    p,                                                   # pressure, dbar
)

rho = gsw.rho(
    obs["SA"].to_numpy(dtype=float),
    obs["CT"].to_numpy(dtype=float),
    p,  # pressure in dbar
)  # kg/m³

obs["NO3 (uM)"] = (
    obs["mole_concentration_of_nitrate_in_sea_water"].to_numpy(dtype=float)
    * rho / 1000
)

# O₂ molar mass = 31.998 mg/mmol
obs["DO (uM)"] = (
    obs["mass_concentration_of_oxygen_in_sea_water"] * 1000 / 31.998
)
# %% Check for unphysical values and NaNs

# Broad screening ranges for review, not automatic rejection criteria.

bounds = {
    "sea_water_temperature": (-2.5, 35),       # deg C, in situ
    "sea_water_practical_salinity": (0, 40),  # practical salinity
    "Chl (mg m-3)": (0, 100),                 # high values merit review
    "NO3 (uM)": (0, 100),
    "DO (uM)": (0, 625),
    "SA": (0, 42),                            # g/kg
    "CT": (-2.5, 35),                         # deg C
    "z": (0, 110),                            # positive-down depth, m
}

rows = []
for col, (low, high) in bounds.items():
    values = pd.to_numeric(obs[col], errors="coerce")
    finite = values[np.isfinite(values)]
    rows.append({
        "variable": col,
        "missing_or_nonfinite": int((~np.isfinite(values)).sum()),
        "below_lower_bound": int((values < low).sum()),
        "above_upper_bound": int((values > high).sum()),
        "min": finite.min() if not finite.empty else np.nan,
        "max": finite.max() if not finite.empty else np.nan,
    })

summary = pd.DataFrame(rows).set_index("variable")
print(summary.to_string())

# Show flagged records for manual review; this does not remove or alter them. 
# Change this as needed; here for chlorophyll because of negatives, which 
# probably were related to sampling or calculation and should be kept even 
# though negative chlorophyll is not technically possible.
for col, (low, high) in bounds.items():
    values = pd.to_numeric(obs[col], errors="coerce")
    bad = values.notna() & ~np.isfinite(values) | (values < low) | (values > high)
    if bad.any():
        print(f"\nReview {col}: {int(bad.sum())} row(s) outside [{low}, {high}]")
        display_cols = [c for c in ["index", "time", "z", "lon", "lat", col] if c in obs.columns]
        print(obs.loc[bad, display_cols].head(20).to_string(index=False))
        

# Double checking nitrate, where all were NaN's. Change this as needed for 
# different floats
raw = xr.open_dataset(FileName, engine="scipy")

nitrate = raw["mole_concentration_of_nitrate_in_sea_water"]
nitrate_qc = raw["mole_concentration_of_nitrate_in_sea_water_qc_agg"]

print("Finite nitrate values:", int(np.isfinite(nitrate).sum()))
print("QC flag counts:")
print(nitrate_qc.to_series().value_counts(dropna=False).sort_index())
print("Finite nitrate where QC == 1:",
      int((np.isfinite(nitrate) & (nitrate_qc == 1)).sum()))
# There were 790 good QC nitrate measurements, checking overlap:
no3 = obs["mole_concentration_of_nitrate_in_sea_water"]
print("Finite nitrate:", no3.notna().sum())
print("Finite nitrate with finite SA and CT:",
      (no3.notna() & obs["SA"].notna() & obs["CT"].notna()).sum())

# SKIPPING internal consistency of carbonate chemistry for ORCA, which lacks 
# those measurements
# %% Duplicate sample check, same time and depth per station

valid_obs = obs.dropna(subset=["time", "z"])
dup_mask = valid_obs.duplicated(subset=["time", "z"], keep=False)

print("Rows in duplicate groups:", int(dup_mask.sum()))
print(
    "Duplicate groups:",
    valid_obs.loc[dup_mask].groupby(["time", "z"]).ngroups
)
# %% Check for spikes and temporal consistency by examining points > 10 standard
# deviations from the median for each variable

"""
This screens one calendar year at a time and
flags |robust z-score| > threshold within each depth's local time series.
Flags are review candidates, not automatic exclusions.
"""

def screen_spikes_by_depth(
    obs,
    variables,
    year,
    threshold=15.0, # of MAD beyond rolling median
    window=30, # number of adjacent points, same depth level and year
    min_periods=7, # must have at least this # observations to calculate MAD and median
):
    """Return long-form candidate rows using rolling median/MAD by depth."""
    data = obs.loc[obs["time"].notna() & obs["z"].notna()].copy()
    data["time"] = pd.to_datetime(data["time"], utc=True)
    data = data.loc[data["time"].dt.year.eq(year)]
    results = []

    def rolling_mad(values): # mean absolute deviation, less influenced by extremes than SD
        median = np.median(values)
        return np.median(np.abs(values - median))

    for variable in variables:
        if variable not in data.columns:
            print(f"Skipping missing column: {variable}")
            continue

        work = data.loc[:, [c for c in ["index", "time", "z", variable]
                           if c in data.columns]].copy()
        work[variable] = pd.to_numeric(work[variable], errors="coerce")
        work = work.loc[np.isfinite(work[variable])].sort_values(["z", "time"])
        if work.empty:
            print(f"{variable}: no finite values in {year}")
            continue

        grouped = work.groupby("z", sort=False)[variable]
        local_median = grouped.transform(
            lambda s: s.rolling(window, center=True, min_periods=min_periods).median()
        )
        local_mad = grouped.transform(
            lambda s: s.rolling(window, center=True, min_periods=min_periods)
                      .apply(rolling_mad, raw=True)
        )
        robust_z = (work[variable] - local_median).abs() / (1.4826 * local_mad)
        candidate = robust_z.gt(threshold) & robust_z.notna()

        flagged = work.loc[candidate].copy()
        if not flagged.empty:
            flagged["variable"] = variable
            flagged["value"] = flagged[variable]
            flagged["local_median"] = local_median.loc[flagged.index]
            flagged["local_MAD"] = local_mad.loc[flagged.index]
            flagged["robust_z"] = robust_z.loc[flagged.index]
            results.append(flagged.drop(columns=[variable]))

        zero_mad = int((local_mad.eq(0) & local_median.notna()).sum())
        print(
            f"{variable}: checked {len(work):,} finite values; "
            f"{int(candidate.sum()):,} candidate(s); "
            f"{zero_mad:,} rows have zero local MAD (score undefined)"
        )

    if results:
        return pd.concat(results, ignore_index=True).sort_values(
            ["variable", "time", "z"]
        )
    return pd.DataFrame(
        columns=["index", "time", "z", "variable", "value",
                 "local_median", "local_MAD", "robust_z"]
    )


# Include whichever of these columns exist in `obs`.
variables_to_screen = [
    "Chl (mg m-3)",
    "SA",
    "CT",
    "NO3 (uM)",
    "DO (uM)",
]
variables_to_screen = [v for v in variables_to_screen if v in obs.columns]

obs["time"] = pd.to_datetime(obs["time"], utc=True)
years = sorted(obs["time"].dropna().dt.year.unique())

candidate_frames = []

for year in years:
    candidates_year = screen_spikes_by_depth(
        obs,
        variables=variables_to_screen,
        year=year,
        threshold=15.0,
        window=30, # number adjacent points on the same depth level and year
        min_periods=7,
    )
    if not candidates_year.empty:
        candidate_frames.append(candidates_year)

candidates = (
    pd.concat(candidate_frames, ignore_index=True)
    if candidate_frames
    else pd.DataFrame()
)

print(candidates.head(30).to_string(index=False))

# Optional: save flagged rows for manual review, change name below accordingly.
# candidates.to_csv("ORCA_2024_spike_candidates.csv", index=False)

# One figure per variable; gray points are all screened observations and
# orange crosses are spike candidates. Points are colored by depth only via
# grouping for separate scatter calls; depths share a neutral color for clarity.
# re-run %matplotlib qt in the console for interactive plots on variable 
# (variables_plot), year of interest only (years_plot)!

years_plot =  [2011] # years
variables_plot =  ["DO (uM)"] # variables_to_screen

for plot_year in years_plot:
    plot_data = obs.loc[
        obs["time"].notna()
        & obs["z"].notna()
        & obs["time"].dt.year.eq(plot_year)
    ].copy()

    year_candidates = candidates.loc[
        pd.to_datetime(candidates["time"], utc=True).dt.year.eq(plot_year)
    ]

    for variable in variables_plot:
        values = pd.to_numeric(plot_data[variable], errors="coerce")
        plot_data_var = plot_data.loc[np.isfinite(values)].copy()
        if plot_data_var.empty:
            continue

        fig, ax = plt.subplots(figsize=(13, 5))

        # Draw a subset of background observations to reduce rendering load.
        background = plot_data_var.iloc[::5]
        ax.scatter(
            background["time"], background[variable],
            c=background["z"], cmap="viridis", s=5, alpha=0.4,
            linewidths=0, rasterized=True,
        )

        flagged = year_candidates.loc[
            year_candidates["variable"].eq(variable)
        ].reset_index(drop=True)

        if not flagged.empty:
            candidate_points = ax.scatter(
                flagged["time"], flagged["value"],
                s=65, marker="x", color="darkorange", linewidths=1.8,
                picker=8, zorder=3,
            )

            def report_candidate(event, points=candidate_points, data=flagged):
                if event.artist is points and len(event.ind):
                    row = data.iloc[event.ind[0]]
                    print(
                        f"index={row.get('index')}, time={row['time']}, "
                        f"depth={row['z']} m, {row['variable']}={row['value']}"
                    )

            fig.canvas.mpl_connect("pick_event", report_candidate)

        def report_picked_point(
            event,
            points=candidate_points,
            data=plot_data_var.copy(),
            variable=variable,
            ax=ax,
        ):
            if event.artist is not points or len(event.ind) == 0:
                return

            offsets = points.get_offsets()[event.ind]
            pixel_xy = ax.transData.transform(offsets)
            mouse_xy = [event.mouseevent.x, event.mouseevent.y]
            nearest = event.ind[
                np.argmin(np.linalg.norm(pixel_xy - mouse_xy, axis=1))
            ]

            row = data.iloc[nearest]
            print(
                f"index={row.get('index')}, time={row['time']}, "
                f"depth={row['z']} m, {variable}={row[variable]}"
            )

        fig.canvas.mpl_connect("pick_event", report_picked_point)

        ax.set_title(f"{StationName} {plot_year}: {variable}")
        ax.set_xlabel("Time (UTC)")
        ax.set_ylabel(variable)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        plt.show()
        
# If identified, set points that were erroneous to NaN; modify as needed

#chl_col = "Chl (mg m-3)"

#mask = pd.to_numeric(obs["index"], errors="coerce").eq(3536252)
#print(obs.loc[mask, ["index", "time", "z", chl_col]])

#if mask.sum() != 1:
#    raise ValueError(f"Expected one matching row; found {mask.sum()}")

#obs.loc[mask, chl_col] = np.nan
# %% Compare to PyESPER estimates

# Replace the single-depth ESPER comparison section with this.
# Assumes obs already contains year, z, lon, lat, SA, CT, original salinity,
# original temperature, and DO (uM); numpy, pandas, gsw, and mixed are available.

# Build one ESPER prediction for every year-depth combination, using annual
# mean original salinity and temperature at that same depth.
predictor_cols = {
    "salinity": "sea_water_practical_salinity",
    "temperature": "sea_water_temperature",
}

prediction_grid = (
    obs.dropna(subset=["year", "z"])
    .groupby(["year", "z"], as_index=False)[list(predictor_cols.values())]
    .mean()
    .dropna(subset=list(predictor_cols.values()))
    .sort_values(["year", "z"])
    .reset_index(drop=True)
)

lon = obs["lon"].dropna().iloc[0]
lat = obs["lat"].dropna().iloc[0]

OutputCoordinates = {
    "longitude": [lon] * len(prediction_grid),
    "latitude": [lat] * len(prediction_grid),
    "depth": prediction_grid["z"].astype(float).tolist(),
}

PredictorMeasurements = {
    key: prediction_grid[column].tolist()
    for key, column in predictor_cols.items()
}

# EstDates must align one-for-one with the coordinate/predictor rows.
EstDates_for_predictions = prediction_grid["year"].astype(int).tolist()

Estimates, Uncertainties = mixed(
    ["oxygen"],
    OutputCoordinates,
    PredictorMeasurements,
    EstDates=EstDates_for_predictions,
    Equations=[8],
)
print("Prediction rows:", len(prediction_grid))
print(prediction_grid[
    ["year", "z", "sea_water_practical_salinity", "sea_water_temperature"]
].head(10).to_string(index=False))

for col in ["year", "z", "sea_water_practical_salinity", "sea_water_temperature"]:
    values = pd.to_numeric(prediction_grid[col], errors="coerce")
    finite = values[np.isfinite(values)]
    print(
        col,
        "finite:", len(finite),
        "min:", finite.min() if len(finite) else None,
        "max:", finite.max() if len(finite) else None,
    )
est = np.asarray(Estimates["oxygen8"], dtype=float)
unc = np.asarray(Uncertainties["oxygen8"], dtype=float)
print("Finite estimates:", np.isfinite(est).sum(), "of", est.size) # sanity check
print("Finite uncertainties:", np.isfinite(unc).sum(), "of", unc.size)

if est.size != len(prediction_grid) or unc.size != len(prediction_grid):
    raise ValueError(
        "Expected one oxygen estimate and uncertainty per year-depth row; "
        f"got {est.size} estimates and {unc.size} uncertainties for "
        f"{len(prediction_grid)} rows. Shapes: Estimates={np.shape(Estimates)}, "
        f"Uncertainties={np.shape(Uncertainties)}"
    )

prediction_grid["estimate"] = est
prediction_grid["uncertainty"] = unc

# Convert observed oxygen from umol/L to umol/kg to match ESPER units.
p_obs = gsw.p_from_z(-obs["z"].to_numpy(dtype=float), obs["lat"].to_numpy(dtype=float))
rho_obs = gsw.rho(
    obs["SA"].to_numpy(dtype=float),
    obs["CT"].to_numpy(dtype=float),
    p_obs,
)
obs["DO (umol kg-1)"] = obs["DO (uM)"].to_numpy(dtype=float) * 1000 / rho_obs

# Attach the relevant year-depth estimate to every observation at that cell.
comparison = obs.merge(
    prediction_grid[["year", "z", "estimate", "uncertainty"]],
    on=["year", "z"],
    how="left",
    validate="many_to_one",
)
comparison["difference"] = (
    comparison["DO (umol kg-1)"] - comparison["estimate"]
)
comparison["uncertainties_away"] = (
    comparison["difference"].abs() / comparison["uncertainty"]
)

far_observations = comparison.loc[
    np.isfinite(comparison["DO (umol kg-1)"])
    & np.isfinite(comparison["uncertainties_away"])
    & (comparison["uncertainty"] > 0)
    & (comparison["uncertainties_away"] > 10)
].copy()

print(
    far_observations[
        ["index", "time", "z", "DO (umol kg-1)", "estimate",
         "uncertainty", "difference", "uncertainties_away"]
    ].to_string(index=False)
)

obs_col = "DO (umol kg-1)"

# Mean observed oxygen at each year-depth combination
mean_obs = (
    obs.loc[
        np.isfinite(obs[obs_col])
        & obs["year"].notna()
        & obs["z"].notna()
    ]
    .groupby(["year", "z"], as_index=False)
    .agg(
        mean_observed=(obs_col, "mean"),
        n_observations=(obs_col, "count"),
    )
)

# Round depth keys to avoid mismatches from floating-point representation.
mean_obs["year"] = mean_obs["year"].astype(int)
mean_obs["z_key"] = mean_obs["z"].round(3)

estimates = prediction_grid[
    ["year", "z", "estimate", "uncertainty"]
].copy()
estimates["year"] = estimates["year"].astype(int)
estimates["z_key"] = estimates["z"].round(3)

# Require one ESPER prediction per year-depth combination.
if estimates.duplicated(["year", "z_key"]).any():
    raise ValueError("prediction_grid has duplicate year-depth predictions.")

comparison = mean_obs.merge(
    estimates[["year", "z_key", "estimate", "uncertainty"]],
    on=["year", "z_key"],
    how="left",
    validate="one_to_one",
)

comparison["difference"] = comparison["mean_observed"] - comparison["estimate"]
comparison["uncertainties_away"] = (
    comparison["difference"].abs() / comparison["uncertainty"]
)

more_than_5 = comparison.loc[
    np.isfinite(comparison["uncertainties_away"])
    & (comparison["uncertainty"] > 0)
    & (comparison["uncertainties_away"] > 5)
].sort_values(["year", "z"])

print(
    more_than_5[
        ["year", "z_key", "n_observations", "mean_observed",
         "estimate", "uncertainty", "difference", "uncertainties_away"]
    ].to_string(index=False)
)
# %% Inspect erroneous profiles and casts, as needed

year_check = 2025

profile = (
    comparison.loc[comparison["year"].eq(year_check)]
    .sort_values("z_key")
)

fig, ax = plt.subplots(figsize=(6, 9))
ax.plot(profile["mean_observed"], profile["z_key"], label="ORCA annual mean")
ax.plot(profile["estimate"], profile["z_key"], label="ESPER estimate")
ax.fill_betweenx(
    profile["z_key"],
    profile["estimate"] - profile["uncertainty"],
    profile["estimate"] + profile["uncertainty"],
    alpha=0.2,
    label="ESPER ± 1 uncertainty",
)
ax.invert_yaxis()
ax.set_xlabel("Dissolved oxygen (µmol/kg)")
ax.set_ylabel("Depth (m)")
ax.set_title(f"{StationName} {year_check}: annual oxygen profile")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()

target_index = 5224930

target = obs.loc[obs["index"].eq(target_index)].iloc[0]
print(target[["index", "time", "z", "DO (umol kg-1)"]])

if "cast_start_time" not in obs.columns:
    raise KeyError("obs has no cast_start_time column to group profile samples.")

cast = (
    obs.loc[obs["cast_start_time"].eq(target["cast_start_time"])]
    .dropna(subset=["z", "DO (umol kg-1)"])
    .sort_values("z")
    .copy()
)

pred = prediction_grid.loc[
    prediction_grid["year"].astype(int).eq(int(target["year"]))
].copy()

cast["z_key"] = cast["z"].round(3)
pred["z_key"] = pred["z"].round(3)

cast = cast.merge(
    pred[["z_key", "estimate", "uncertainty"]],
    on="z_key",
    how="left",
    validate="many_to_one",
)

fig, ax = plt.subplots(figsize=(6, 9))
ax.plot(cast["DO (umol kg-1)"], cast["z"], "o-", label="ORCA cast")
ax.plot(cast["estimate"], cast["z"], "-", label="ESPER annual estimate")
ax.invert_yaxis()
ax.set_xlabel("Dissolved oxygen (µmol/kg)")
ax.set_ylabel("Depth (m)")
ax.set_title(f"Cast starting {target['cast_start_time']}")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()

year_check = 2025
z_min, z_max = 2, 90
min_n = 20

p = comparison.loc[
    comparison["year"].eq(year_check)
    & comparison["z_key"].between(z_min, z_max)
    & (comparison["n_observations"] >= min_n)
    & np.isfinite(comparison["mean_observed"])
    & np.isfinite(comparison["estimate"])
].sort_values("z_key").drop_duplicates("z_key")

if len(p) < 2:
    raise ValueError("Not enough shared depth levels to calculate depth averages.")

depth = p["z_key"].to_numpy()
depth_span = depth[-1] - depth[0]

# Depth-weighted averages of the annual mean profiles
orca_depth_average = np.trapezoid(p["mean_observed"], depth) / depth_span
esper_depth_average = np.trapezoid(p["estimate"], depth) / depth_span

print(f"Depth range used: {depth[0]:.2f}–{depth[-1]:.2f} m")
print(f"ORCA depth-averaged oxygen:  {orca_depth_average:.2f} µmol/kg")
print(f"ESPER depth-averaged oxygen: {esper_depth_average:.2f} µmol/kg")
print(f"ORCA − ESPER:                {orca_depth_average - esper_depth_average:.2f} µmol/kg")
# %% Save the file for future binning and compilation, but first inspect obs

# Inspect obs before saving it to Parquet

obs_to_save = obs.copy()
obs_to_save["time"] = pd.to_datetime(obs_to_save["time"], utc=True)

# Basic dimensions, columns, types, memory, and example records.
print("Shape:", obs_to_save.shape)
print("Memory (MB):", round(obs_to_save.memory_usage(deep=True).sum() / 1e6, 2))
print("\nDtypes:\n", obs_to_save.dtypes)
print("\nSample:\n", obs_to_save.head())

# Missingness and uniqueness help identify redundant or mostly empty columns.
missing = (obs_to_save.isna().mean() * 100).sort_values(ascending=False)
print("\nMissing values (%):\n", missing.to_string())
print("\nDuplicate full rows:", obs_to_save.duplicated().sum())
if "index" in obs_to_save:
    print("Duplicate observation IDs:", obs_to_save["index"].duplicated().sum())

# Review unique values for likely metadata / constant fields.
for col in ["source", "name", "otype", "cruise", "lon", "lat"]:
    if col in obs_to_save:
        print(f"{col}: {obs_to_save[col].nunique(dropna=False)} unique value(s); "
              f"sample={obs_to_save[col].drop_duplicates().head(5).tolist()}")

# Choose an explicit, compact set of columns to retain.
# Add any QC/review columns you want to preserve if they exist in obs.
keep_cols = [
    "index", "time", "year", "z", "lon", "lat",
    "Chl (mg m-3)", "CT", "SA", "NO3 (uM)", "DO (uM)",
    "source", "name", "cruise", "otype",
]
keep_cols = [col for col in keep_cols if col in obs_to_save.columns]
obs_to_save = obs_to_save.loc[:, keep_cols].copy()

# Do not drop rows merely because one measurement is missing; retain rows if
# any selected measurement is present. Adjust this list to your use case.
measurement_cols = [
    col for col in [
        "sea_water_temperature", "sea_water_practical_salinity",
        "Chl (mg m-3)", "mole_concentration_of_nitrate_in_sea_water",
        "mass_concentration_of_oxygen_in_sea_water", "DO (uM)",
        "DO (umol kg-1)",
    ] if col in obs_to_save.columns
]
if measurement_cols:
    obs_to_save = obs_to_save.loc[obs_to_save[measurement_cols].notna().any(axis=1)].copy()

print("\nPruned shape:", obs_to_save.shape)
print("Retained columns:", obs_to_save.columns.tolist())

# %% Save via parquet
out_file = Path(f"ORCA_{StationName}_qc.parquet")

# "index" is your observation ID column; index=False refers to the pandas index.
obs_to_save.to_parquet(
    out_file,
    engine="pyarrow",
    compression="zstd",
    compression_level=6,
    index=False,
)

print(f"Saved {len(obs_to_save):,} rows to {out_file}")
print(f"File size: {out_file.stat().st_size / 1e6:.1f} MB")

