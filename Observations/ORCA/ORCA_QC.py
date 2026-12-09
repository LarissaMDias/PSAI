#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 16:02:48 2026

Quality control of ORCA buoy data. Buoy names, longitude, latitude, and station
names are as follows.

Carr Inlet, -122.73000, 47.28000, 'CI'
Dabob Bay, -122.80292, 47.80342, 'DB'
Hoodsport, -123.11258333, 47.42181666, 'HS'
Hansville, -122.62785, 47.90775, 'HV'
Point Wells, -122.3916667, 47.76116667, 'PW'
Twanoh, -123.00833333, 47.375, 'TW'

Data are as follows; please note that data are gridded to pre-defined pressure
levels through interpolation; missing values are -555:
    cast_start_time - start time of the cast, number of seconds since 
        1970-01-01T00:00:00Z in UTC; each cast is a depth profile / downcast
    depth (z) - down is positive in m
    cast_num - number of the sample for a specific cast
    sample_time - time coordinate of observation based on number of seconds 
        since 01-01-1970 00:00:00 in UTC; better for matching with LiveOcean
    sea_water_temperature - degree C
    sea_water_temperature_qc_aggregate - QARTOD Aggregate flag of 1, 2, 3, 4, 9
    sea_water_practical_salinity and sea_water_practical_salinity_qc_aggregate
        - see above for flag info; same as for temperature
    mass_concentration_of_chlorophyll_a_in_sea_water - based upon fluoroescence 
        taken from fluorometer in mg m-3; affiliated _qc_aggregate
    mole_concentration_of_nitrate_in_sea_water - Molar concentration of NO3- in 
        umol kg-1; affiliated _qc_aggregate
    mass_concentration_of_oxygen_in_sea_water - concentration of dissolved 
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
import time
import math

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

for name in ["cast_start_time", "cast_end_time", "time", "sample_time",
             "profile_direction", "direction"]:
    if name in ds:
        print(name)
        print(ds[name])
        
print(ds["sea_water_temperature"].dims)
print(ds["sea_water_temperature"].shape)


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

pair_dims = ("cast_start_time", "depth")

# Create a row-major ordering number for every cast_start_time/depth cell 
# combination
pair_order = np.arange(
    ds.sizes["cast_start_time"] * ds.sizes["depth"], dtype=np.int64
).reshape(ds.sizes["cast_start_time"], ds.sizes["depth"])
ds = ds.assign_coords(_pair_order=(pair_dims, pair_order))

for variable in variables:
    qc_variable = f"{variable}_qc_aggregate"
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

obs = (
    ds[variables + ["sample_time", "depth", "_pair_order"]]
    .to_dataframe()
    .reset_index()
    .rename(columns={
        "mass_concentration_of_chlorophyll_a_in_sea_water": "Chl (mg m-3)",
        "sample_time": "time",
        "depth": "z",
        "_pair_order": "index",
    })
)

obs["time"] = pd.to_datetime(obs["time"], utc=True)
obs["year"] = obs["time"].dt.year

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
nitrate_qc = raw["mole_concentration_of_nitrate_in_sea_water_qc_aggregate"]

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

years_plot = years # [2011]
variables_plot = variables_to_screen # ["DO (uM)"] 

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

# First, how many estimateable observations are there? 
np.isfinite(obs["DO (uM)"]).sum() #2240825
#np.isfinite(obs["NO3 (uM)"]).sum()

