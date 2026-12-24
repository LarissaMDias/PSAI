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
from pathlib import Path
import sys

esper_checkout = Path.home() / "Documents/Python/FinalPackage_0708/PyESPER"
sys.path.insert(0, str(esper_checkout))

from PyESPER.mixed import mixed

# First find the NetCDF3 file, which was previously downloaded from ERDDAP
StationName = "CI" # choose any station abbreviation here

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

# Apply QC only where a matching aggregate-QC field exists, then build a
# sample-level dataframe without expanding profile/timeseries dimensions.

variables = [
    "sea_water_temperature",
    "sea_water_practical_salinity",
    "mass_concentration_of_chlorophyll_a_in_sea_water",
    "mole_concentration_of_nitrate_in_sea_water",
    "mass_concentration_of_oxygen_in_sea_water",
]

qc_suffix = "_qc_agg"
qc_pass_variables = []
qc_columns = []
skipped_variables = []

# Apply QC where a matching aggregate flag exists.
for variable in variables:
    if variable not in ds:
        print(f"Skipping missing measurement: {variable}")
        continue

    qc_variable = f"{variable}_qc_agg"
    if qc_variable not in ds:
        print(f"No {qc_variable}; retaining {variable} as NaN for consistency.")
        ds[variable] = ds[variable].where(False)
        continue

    valid = (
        (ds[qc_variable] == 1)
        & ds[variable].notnull()
        & ~ds[variable].isin([-555, -127])
    )
    ds[variable] = ds[variable].where(valid)

# Convert only sample-level fields to a dataframe.
sample_fields = [
    name for name in (
        variables
        + [f"{v}_qc_agg" for v in variables]
        + ["sample_number", "sample_time", "time", "depth"]
    )
    if name in ds
]

obs = ds[sample_fields].to_dataframe().reset_index()

# Attach profile-level cast IDs to their samples using the CF ragged-array row sizes.
row_sizes = np.asarray(ds["rowSize"].values, dtype=np.int64)
cast_numbers = np.asarray(ds["cast_number"].values)

if row_sizes.sum() != len(obs):
    raise ValueError(
        f"Profile row sizes total {row_sizes.sum()}, "
        f"but dataframe has {len(obs)} rows."
    )

obs["cast_number"] = np.repeat(cast_numbers, row_sizes)

# Rename to the names used downstream.
obs = obs.rename(columns={
    "time": "cast_start_time",
    "sample_time": "time",
    "depth": "z",
})

obs["time"] = pd.to_datetime(obs["time"], utc=True, errors="coerce")
obs["cast_start_time"] = pd.to_datetime(
    obs["cast_start_time"], utc=True, errors="coerce"
)
obs["time"] = obs["time"].fillna(obs["cast_start_time"])
obs["year"] = obs["time"].dt.year
obs["index"] = np.arange(len(obs), dtype=np.int64)

# Guarantee nitrate columns exist for downstream code, even when unavailable.
nitrate = "mole_concentration_of_nitrate_in_sea_water"
if nitrate not in obs or f"{nitrate}_qc_agg" not in obs:
    obs[nitrate] = np.nan
obs["NO3 (uM)"] = np.nan

print("Dataframe rows:", len(obs))
print("Dataframe columns:", list(obs.columns))
# %% Check the timespan of the profile

obs["time"] = pd.to_datetime(obs["time"], utc=True)

print("Observation time range:", obs["time"].min(), "to", obs["time"].max())
print("Unique casts by year:")
print(obs.groupby(obs["time"].dt.year)["cast_number"].nunique())
# %% In case of weird years:

# Normalize timestamps before checking years.
for col in ["time", "cast_start_time"]:
    obs[col] = pd.to_datetime(obs[col], utc=True, errors="coerce")

print("Rows with sample time in 1970:",
      int(obs["time"].dt.year.eq(1970).sum()))
print("Rows with cast start in 1970:",
      int(obs["cast_start_time"].dt.year.eq(1970).sum()))

# Casts where either timestamp is in 1970.
mask_1970 = (
    obs["time"].dt.year.eq(1970)
    | obs["cast_start_time"].dt.year.eq(1970)
)
suspect = obs.loc[mask_1970].copy()

# Summarize each affected cast.
summary_1970 = (
    suspect.groupby("cast_number", dropna=False)
    .agg(
        rows=("index", "size"),
        sample_time_min=("time", "min"),
        sample_time_max=("time", "max"),
        cast_time_min=("cast_start_time", "min"),
        cast_time_max=("cast_start_time", "max"),
        sample_number_min=("sample_number", "min"),
        sample_number_max=("sample_number", "max"),
        depth_min=("z", "min"),
        depth_max=("z", "max"),
    )
    .sort_values("cast_time_min")
)

print("Affected casts:", len(summary_1970))
print(summary_1970.to_string())
# %% Remove mislabeled years

obs["time"] = pd.to_datetime(obs["time"], utc=True, errors="coerce")
obs["cast_start_time"] = pd.to_datetime(
    obs["cast_start_time"], utc=True, errors="coerce"
)

bad_time = (
    obs["time"].dt.year.eq(1970)
    & obs["cast_start_time"].dt.year.eq(1970)
)
bad_casts = obs.loc[bad_time, "cast_number"].dropna().unique()

print(f"Removing {len(bad_casts):,} casts")

before = len(obs)
obs = obs.loc[~obs["cast_number"].isin(bad_casts)].copy()
print(f"Removed {before - len(obs):,} rows; {len(obs):,} remain")

obs["year"] = obs["time"].dt.year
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

# Convert oxygen from mg/L to µmol/L, then to µmol/kg.
obs["DO (uM)"] = (
    pd.to_numeric(obs["mass_concentration_of_oxygen_in_sea_water"], errors="coerce")
    * 1000 / 31.998
)

rho = gsw.rho(
    obs["SA"].to_numpy(dtype=float),
    obs["CT"].to_numpy(dtype=float),
    p,
)

obs["DO (umol kg-1)"] = obs["DO (uM)"] * 1000 / rho

print("Finite DO (umol kg-1):", np.isfinite(obs["DO (umol kg-1)"]).sum())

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

obs["Chl (mg m-3)"] = obs["mass_concentration_of_chlorophyll_a_in_sea_water"]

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
    "z": (0, 300),                            # positive-down depth, m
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
        
# %% Check suspicious variables

# Double checking nitrate, where all were NaN's. Change this as needed for 
# different floats
#raw = xr.open_dataset(FileName, engine="scipy")

#nitrate = raw["mole_concentration_of_nitrate_in_sea_water"]
#nitrate_qc = raw["mole_concentration_of_nitrate_in_sea_water_qc_agg"]

#print("Finite nitrate values:", int(np.isfinite(nitrate).sum()))
#print("QC flag counts:")
#print(nitrate_qc.to_series().value_counts(dropna=False).sort_index())
#print("Finite nitrate where QC == 1:",
#      int((np.isfinite(nitrate) & (nitrate_qc == 1)).sum()))
# There were 790 good QC nitrate measurements, checking overlap:
#no3 = obs["mole_concentration_of_nitrate_in_sea_water"]
#print("Finite nitrate:", no3.notna().sum())
#print("Finite nitrate with finite SA and CT:",
#      (no3.notna() & obs["SA"].notna() & obs["CT"].notna()).sum())

# SKIPPING internal consistency of carbonate chemistry for ORCA, which lacks 
# those measurements

chl_col = "Chl (mg m-3)"
chl_qc = "mass_concentration_of_chlorophyll_a_in_sea_water_qc_agg"

negative = pd.to_numeric(obs[chl_col], errors="coerce").lt(0)

print("Negative chlorophyll observations:", int(negative.sum()))
print("Range:", obs.loc[negative, chl_col].min(),
      "to", obs.loc[negative, chl_col].max())

if chl_qc in obs.columns:
    print("QC flags for negative values:")
    print(obs.loc[negative, chl_qc].value_counts(dropna=False))

print(
    obs.loc[negative, ["index", "time", "cast_number", "sample_number",
                       "z", chl_col, chl_qc]]
    .head(30)
    .to_string(index=False)
)
# %% Duplicate sample check, same time and depth per station

valid_obs = obs.dropna(subset=["time", "z", "cast_number"])
dup_mask = valid_obs.duplicated(
    subset=["cast_number", "time", "z"], keep=False
)

print("Rows in duplicate groups:", int(dup_mask.sum()))
print(
    "Duplicate groups:",
    valid_obs.loc[dup_mask]
    .groupby(["cast_number", "time", "z"]).ngroups
)
# %% Check for spikes and temporal consistency by examining points > 10 standard
# deviations from the median for each variable, within binned depths

"""
This screens one calendar year at a time and
flags |robust z-score| > threshold within each depth's local time series.
Flags are review candidates, not automatic exclusions.
"""

def screen_spikes_by_depth_bin(
    obs,
    variables,
    year,
    bin_width=0.5,
    threshold=15.0,
    window=11,
    min_periods=5,
):
    """Flag unusual cast-by-depth-bin medians within one calendar year.

    Each cast contributes at most one median per variable and depth bin.
    The rolling median/MAD comparison is then performed across casts within
    each depth bin. Flags are review candidates, not automatic removals.
    """
    required = {"time", "year", "cast_number", "z"}
    missing = required.difference(obs.columns)
    if missing:
        raise KeyError(f"obs is missing required columns: {sorted(missing)}")
    if bin_width <= 0:
        raise ValueError("bin_width must be positive")

    data = obs.loc[
        obs["time"].notna()
        & obs["year"].notna()
        & obs["cast_number"].notna()
        & obs["z"].notna()
        & pd.to_numeric(obs["z"], errors="coerce").ge(0)
    ].copy()
    data["time"] = pd.to_datetime(data["time"], utc=True, errors="coerce")
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["z"] = pd.to_numeric(data["z"], errors="coerce")
    data = data.loc[data["year"].eq(year)].copy()
    data["depth_bin"] = (
        np.floor(data["z"] / bin_width) * bin_width + bin_width / 2
    ).round(3)

    results = []

    def rolling_mad(values):
        median = np.median(values)
        return np.median(np.abs(values - median))

    for variable in variables:
        if variable not in data.columns:
            print(f"Skipping missing column: {variable}")
            continue

        work = data[
            [c for c in ["index", "cast_number", "time", "year", "z", "depth_bin", variable]
             if c in data.columns]
        ].copy()
        work[variable] = pd.to_numeric(work[variable], errors="coerce")
        work = work.loc[np.isfinite(work[variable])].copy()
        if work.empty:
            print(f"{variable}: no finite values in {year}")
            continue

        # Collapse high-frequency samples to one robust value per cast/bin.
        keys = ["year", "cast_number", "depth_bin"]
        cast_bins = (
            work.groupby(keys, as_index=False, sort=False)
            .agg(
                time=("time", "median"),
                z_median=("z", "median"),
                value=(variable, "median"),
                n_samples=(variable, "size"),
                **({"index_first": ("index", "min")} if "index" in work else {}),
            )
            .sort_values(["depth_bin", "time", "cast_number"])
            .reset_index(drop=True)
        )

        grouped = cast_bins.groupby("depth_bin", sort=False)["value"]
        local_median = grouped.transform(
            lambda s: s.rolling(window, center=True, min_periods=min_periods).median()
        )
        local_mad = grouped.transform(
            lambda s: s.rolling(window, center=True, min_periods=min_periods)
            .apply(rolling_mad, raw=True)
        )
        denominator = 1.4826 * local_mad
        robust_z = (cast_bins["value"] - local_median).abs() / denominator.where(
            denominator > 0
        )
        candidate = robust_z.gt(threshold) & np.isfinite(robust_z)

        flagged = cast_bins.loc[candidate].copy()
        if not flagged.empty:
            flagged["variable"] = variable
            flagged["local_median"] = local_median.loc[flagged.index]
            flagged["local_MAD"] = local_mad.loc[flagged.index]
            flagged["robust_z"] = robust_z.loc[flagged.index]
            results.append(flagged)

        n_cast_bins = len(cast_bins)
        zero_mad = int((local_mad.eq(0) & local_median.notna()).sum())
        print(
            f"{variable}: checked {n_cast_bins:,} cast-bin values; "
            f"{int(candidate.sum()):,} candidate(s); "
            f"{zero_mad:,} rows have zero local MAD (score undefined)"
        )

    if results:
        return pd.concat(results, ignore_index=True).sort_values(
            ["variable", "time", "depth_bin", "cast_number"]
        )

    return pd.DataFrame(columns=[
        "index_first", "cast_number", "time", "year", "z_median",
        "depth_bin", "value", "n_samples", "variable", "local_median",
        "local_MAD", "robust_z",
    ])


# Select all available screening variables and calendar years.
variables_to_screen = [
    col for col in ["Chl (mg m-3)", "SA", "CT", "NO3 (uM)", "DO (uM)"]
    if col in obs.columns
]
obs["time"] = pd.to_datetime(obs["time"], utc=True, errors="coerce")
obs["year"] = obs["time"].dt.year  # keep the year filter synchronized with time

# Exclude the known timestamp-corrupt year if those casts have not already
# been removed from obs. Remove 1970 from this set if its timestamps are fixed.
exclude_years = {1970}
years_to_check = sorted(
    int(y) for y in obs["time"].dropna().dt.year.unique()
    if int(y) not in exclude_years
)

BIN_WIDTH = 0.5
candidate_frames = []
for year_to_check in years_to_check:
    print(f"\nScreening {year_to_check}...")
    candidates_year = screen_spikes_by_depth_bin(
        obs,
        variables=variables_to_screen,
        year=year_to_check,
        bin_width=BIN_WIDTH,  # try 1.0 m if cast coverage per bin is sparse
        threshold=15.0,
        window=11,            # neighboring cast-bin values within a depth bin
        min_periods=5,
    )
    if not candidates_year.empty:
        candidate_frames.append(candidates_year)

candidates_all = (
    pd.concat(candidate_frames, ignore_index=True)
    if candidate_frames
    else pd.DataFrame(columns=[
        "index_first", "cast_number", "time", "year", "z_median",
        "depth_bin", "value", "n_samples", "variable", "local_median",
        "local_MAD", "robust_z",
    ])
)
print(f"\\nTotal flagged cast-bin candidates: {len(candidates_all):,}")
print(candidates_all.head(30).to_string(index=False))

# Candidate counts are cast-bin values, not raw high-frequency samples.
if not candidates_all.empty:
    print("\\nCandidates by year and variable:")
    print(candidates_all.groupby(["year", "variable"]).size().to_string())

# Retrieve the raw samples that contributed to flagged cast/bin candidates.
raw_review_frames = []
for variable in variables_to_screen:
    flagged_bins = candidates_all.loc[
        candidates_all["variable"].eq(variable),
        ["year", "cast_number", "depth_bin", "value", "robust_z"],
    ]
    if flagged_bins.empty:
        continue

    raw = obs[["index", "cast_number", "time", "year", "z", variable]].copy()
    raw["year"] = pd.to_numeric(raw["year"], errors="coerce")
    raw["depth_bin"] = (
        np.floor(pd.to_numeric(raw["z"], errors="coerce") / BIN_WIDTH)
        * BIN_WIDTH + BIN_WIDTH / 2
    ).round(3)
    raw = raw.merge(
        flagged_bins,
        on=["year", "cast_number", "depth_bin"],
        how="inner",
        suffixes=("_sample", "_castbin"),
        validate="many_to_one",
    )
    raw["variable"] = variable
    raw["sample_value"] = pd.to_numeric(raw[variable], errors="coerce")
    raw_review_frames.append(raw)

raw_review = (
    pd.concat(raw_review_frames, ignore_index=True)
    if raw_review_frames
    else pd.DataFrame()
)
print("Raw samples in flagged cast/depth bins:", len(raw_review))


# %% Figures

# One figure per variable; gray points are all screened observations and
# orange crosses are spike candidates. Points are colored by depth only via
# grouping for separate scatter calls; depths share a neutral color for clarity.
# re-run %matplotlib qt in the console for interactive plots on variable 
# (variables_plot), year of interest only (years_plot)!

# Plot raw L1 observations and depth-bin spike candidates for one year.
# Requires: obs, candidates_year, variables_to_screen, StationName,
# numpy, pandas, and matplotlib already defined/imported.

# Plot raw L1 samples and depth-bin spike candidates for multiple years.
# Requires: obs, candidates_all, variables_to_screen, years_to_check,
# StationName, numpy, pandas, and matplotlib already defined/imported.

# Use the same bin width as screen_spikes_by_depth_bin.
BIN_WIDTH = 0.5
years_plot = years_to_check  # or [2010, 2011] for selected years
variables_plot = variables_to_screen  # or ["DO (uM)"]

obs = obs.copy()
obs["time"] = pd.to_datetime(obs["time"], utc=True, errors="coerce")
obs["year"] = pd.to_numeric(obs["year"], errors="coerce")

# Ensure the combined candidate table has numeric year values.
candidates_all = candidates_all.copy()
if not candidates_all.empty:
    candidates_all["year"] = pd.to_numeric(candidates_all["year"], errors="coerce")

for plot_year in years_plot:
    plot_data = obs.loc[
        obs["time"].notna()
        & obs["z"].notna()
        & obs["year"].eq(plot_year)
    ].copy()

    if plot_data.empty:
        print(f"No observations for {plot_year}; skipping.")
        continue

    # candidates_all contains screening results from all years.
    if candidates_all.empty:
        year_candidates = candidates_all.copy()
    else:
        year_candidates = candidates_all.loc[
            candidates_all["year"].eq(plot_year)
        ].copy()

    for variable in variables_plot:
        if variable not in plot_data.columns:
            print(f"Skipping missing observation column: {variable}")
            continue

        values = pd.to_numeric(plot_data[variable], errors="coerce")
        plot_data_var = plot_data.loc[np.isfinite(values)].copy()
        if plot_data_var.empty:
            print(f"No finite {variable} observations for {plot_year}")
            continue

        flagged = year_candidates.loc[
            year_candidates["variable"].eq(variable)
        ].copy().reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(13, 5))

        # Downsample background raw observations to reduce rendering load.
        background = plot_data_var.iloc[::10]
        points = ax.scatter(
            background["time"], background[variable],
            c=background["z"], cmap="viridis", s=5, alpha=0.35,
            linewidths=0, rasterized=True,
        )
        fig.colorbar(points, ax=ax, label="Depth (m; positive down)")

        if not flagged.empty:
            candidate_points = ax.scatter(
                pd.to_datetime(flagged["time"], utc=True), flagged["value"],
                s=75, marker="x", color="darkorange", linewidths=1.8,
                picker=8, zorder=3,
                label=f"Cast-bin candidates (n={len(flagged)})",
            )
            ax.legend(frameon=False)

            def report_candidate(
                event,
                points=candidate_points,
                rows=flagged.copy(),
                variable=variable,
            ):
                if event.artist is not points or len(event.ind) == 0:
                    return
                for point_index in event.ind:
                    row = rows.iloc[point_index]
                    print(
                        f"variable={variable}, year={row['year']}, "
                        f"cast={row['cast_number']}, time={row['time']}, "
                        f"depth_bin={row['depth_bin']} m, "
                        f"median_depth={row['z_median']:.3f} m, "
                        f"cast_bin_median={row['value']:.6g}, "
                        f"robust_z={row['robust_z']:.2f}, "
                        f"n_samples={row['n_samples']}"
                    )

            fig.canvas.mpl_connect("pick_event", report_candidate)

        ax.set_title(f"{StationName} {plot_year}: {variable} (L1 samples + cast-bin flags)")
        ax.set_xlabel("Time (UTC)")
        ax.set_ylabel(variable)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        plt.show()

# %% Compare to PyESPER estimates

# Assumes obs already contains year, z, lon, lat, SA, CT, original salinity,
# original temperature, and DO (uM); numpy, pandas, gsw, and mixed are available.

# Build one ESPER prediction for every year-depth combination, using annual
# mean original salinity and temperature at that same depth. Bins sample depth, 
# averages within each cast, and compare annual oxygen with ESPER estmate for 
# matching year and depth bin

predictor_cols = {
    "salinity": "sea_water_practical_salinity",
    "temperature": "sea_water_temperature",
}
oxygen_col = "DO (umol kg-1)"
depth_bin_width = 5  # m; adjust after reviewing cast coverage and sampling

# Make sure the essential fields exist and are numeric.
required = [
    "year", "cast_number", "z", oxygen_col,
    *predictor_cols.values(),
]
missing = [col for col in required if col not in obs.columns]
if missing:
    raise KeyError(f"obs is missing required columns: {missing}")

samples = obs[required].copy()
for col in ["year", "z", oxygen_col, *predictor_cols.values()]:
    samples[col] = pd.to_numeric(samples[col], errors="coerce")
samples = samples.loc[
    samples["year"].notna()
    & samples["cast_number"].notna()
    & np.isfinite(samples["z"])
    & (samples["z"] >= 0)
].copy()
samples["year"] = samples["year"].astype(int)

# Bin irregular L1 sample depths. For example, 0.5 m bins have centers
# 0.25, 0.75, 1.25 m, etc.
samples["depth_bin"] = (
    np.floor(samples["z"] / depth_bin_width) * depth_bin_width
    + depth_bin_width / 2
)

# First average within each cast and depth bin so casts contribute equally,
# rather than casts with more 4-Hz samples receiving more weight.
cast_bin = (
    samples.groupby(["year", "cast_number", "depth_bin"], as_index=False)
    .agg(
        salinity=(predictor_cols["salinity"], "mean"),
        temperature=(predictor_cols["temperature"], "mean"),
        observed_oxygen=(oxygen_col, "mean"),
        n_oxygen_samples=(oxygen_col, "count"),
    )
)

# Annual predictor means for each depth bin; one prediction per year-bin.
prediction_grid = (
    cast_bin.groupby(["year", "depth_bin"], as_index=False)
    .agg(
        salinity=("salinity", "mean"),
        temperature=("temperature", "mean"),
        n_casts=("cast_number", "nunique"),
    )
    .dropna(subset=["salinity", "temperature"])
    .sort_values(["year", "depth_bin"])
    .reset_index(drop=True)
)

lon = float(obs["lon"].dropna().iloc[0])
lat = float(obs["lat"].dropna().iloc[0])
OutputCoordinates = {
    "longitude": [lon] * len(prediction_grid),
    "latitude": [lat] * len(prediction_grid),
    "depth": prediction_grid["depth_bin"].astype(float).tolist(),
}
PredictorMeasurements = {
    "salinity": prediction_grid["salinity"].astype(float).tolist(),
    "temperature": prediction_grid["temperature"].astype(float).tolist(),
}
EstDates_for_predictions = prediction_grid["year"].astype(int).tolist()


esper_data_path = Path(
    "/Users/lara/Documents/Python/FinalPackage_0708/PyESPER/PyESPER"
)

Estimates, Uncertainties = mixed(
    ["oxygen"],
    OutputCoordinates,
    PredictorMeasurements,
    EstDates=EstDates_for_predictions,
    Equations=[8],
)

# PyESPER returns equation-specific values inside dictionaries.
est = np.asarray(Estimates["oxygen8"], dtype=float).reshape(-1)
unc = np.asarray(Uncertainties["oxygen8"], dtype=float).reshape(-1)
if est.size != len(prediction_grid) or unc.size != len(prediction_grid):
    raise ValueError(
        f"Expected {len(prediction_grid)} estimates/uncertainties; "
        f"got {est.size} and {unc.size}."
    )
prediction_grid["estimate"] = est
prediction_grid["uncertainty"] = unc
print("Finite estimates:", int(np.isfinite(est).sum()), "of", est.size)
print("Finite uncertainties:", int(np.isfinite(unc).sum()), "of", unc.size)

# Compare annual mean observed oxygen (averaged equally across casts) with
# the matching year-depth-bin estimate.
mean_observed = (
    cast_bin.groupby(["year", "depth_bin"], as_index=False)
    .agg(
        mean_observed=("observed_oxygen", "mean"),
        n_casts_with_oxygen=("observed_oxygen", "count"),
    )
)
mean_comparison = mean_observed.merge(
    prediction_grid[
        ["year", "depth_bin", "estimate", "uncertainty", "n_casts"]
    ],
    on=["year", "depth_bin"],
    how="left",
    validate="one_to_one",
)
mean_comparison["difference"] = (
    mean_comparison["mean_observed"] - mean_comparison["estimate"]
)
mean_comparison["uncertainties_away"] = (
    mean_comparison["difference"].abs() / mean_comparison["uncertainty"]
)

more_than_5 = mean_comparison.loc[
    np.isfinite(mean_comparison["mean_observed"])
    & np.isfinite(mean_comparison["estimate"])
    & np.isfinite(mean_comparison["uncertainties_away"])
    & (mean_comparison["uncertainty"] > 0)
    & (mean_comparison["uncertainties_away"] > 5)
].sort_values(["year", "depth_bin"])

print(
    more_than_5[
        ["year", "depth_bin", "n_casts_with_oxygen", "mean_observed",
         "estimate", "uncertainty", "difference", "uncertainties_away"]
    ].to_string(index=False)
)

# Optional: attach each sample to its year-depth-bin estimate for review.
samples_with_estimates = samples.merge(
    prediction_grid[
        ["year", "depth_bin", "estimate", "uncertainty"]
    ],
    on=["year", "depth_bin"],
    how="left",
    validate="many_to_one",
)
samples_with_estimates["difference"] = (
    samples_with_estimates[oxygen_col] - samples_with_estimates["estimate"]
)
samples_with_estimates["uncertainties_away"] = (
    samples_with_estimates["difference"].abs()
    / samples_with_estimates["uncertainty"]
)

# %% Inspect mean profile and an individual cast, as needed

year_check = 2026

# This file covers Dec 1–10, 2026, so this is a sample-period mean,
# not a full annual mean.
profile = (
    mean_comparison.loc[
        mean_comparison["year"].eq(year_check)
        & np.isfinite(mean_comparison["mean_observed"])
        & np.isfinite(mean_comparison["estimate"])
    ]
    .sort_values("depth_bin")
)

fig, ax = plt.subplots(figsize=(6, 9))
ax.plot(profile["mean_observed"], profile["depth_bin"],
        label="ORCA mean across casts")
ax.plot(profile["estimate"], profile["depth_bin"],
        label="ESPER estimate")
ax.fill_betweenx(
    profile["depth_bin"],
    profile["estimate"] - profile["uncertainty"],
    profile["estimate"] + profile["uncertainty"],
    alpha=0.2,
    label="ESPER ± 1 uncertainty",
)
ax.invert_yaxis()
ax.set_xlabel("Dissolved oxygen (µmol/kg)")
ax.set_ylabel("Depth (m)")
ax.set_title(f"{StationName} {year_check}: sample-period oxygen profile")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()


cast_bin["year"] = pd.to_numeric(cast_bin["year"], errors="coerce")
cast_bin["cast_number"] = pd.to_numeric(cast_bin["cast_number"], errors="coerce")

usable = cast_bin.loc[
    cast_bin["year"].eq(year_check)
    & np.isfinite(pd.to_numeric(cast_bin["observed_oxygen"], errors="coerce"))
]

print("Usable cast-bin rows:", len(usable))
print("Usable casts:", usable["cast_number"].nunique())

if usable.empty:
    raise ValueError(
        f"No finite cast-bin oxygen values for {year_check}. "
        "Check cast_bin creation and its column names."
    )

# Pick the cast with the most valid oxygen depth bins.
target_cast_number = usable.groupby("cast_number").size().idxmax()
print("Inspecting cast:", target_cast_number)

cast_profile = (
    usable.loc[usable["cast_number"].eq(target_cast_number)]
    .sort_values("depth_bin")
    .copy()
)

cast_predictions = prediction_grid.loc[
    prediction_grid["year"].eq(year_check),
    ["depth_bin", "estimate", "uncertainty"],
]

cast_profile = cast_profile.merge(
    cast_predictions,
    on="depth_bin",
    how="left",
    validate="many_to_one",
)

print("Rows to plot:", len(cast_profile))
print(cast_profile.head().to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 9))
ax.plot(cast_profile["observed_oxygen"], cast_profile["depth_bin"],
        "o-", label="ORCA cast, depth-bin means")
ax.plot(cast_profile["estimate"], cast_profile["depth_bin"],
        "-", label="ESPER sample-period estimate")
ax.invert_yaxis()
ax.set_xlabel("Dissolved oxygen (µmol/kg)")
ax.set_ylabel("Depth (m)")
ax.set_title(f"{StationName} cast {target_cast_number}")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()


# Depth-weighted comparison over a shared depth range.
z_min, z_max = 2, 40
min_casts = 3

p = (
    mean_comparison.loc[
        mean_comparison["year"].eq(year_check)
        & mean_comparison["depth_bin"].between(z_min, z_max)
        & (mean_comparison["n_casts_with_oxygen"] >= min_casts)
        & np.isfinite(mean_comparison["mean_observed"])
        & np.isfinite(mean_comparison["estimate"])
    ]
    .sort_values("depth_bin")
    .drop_duplicates("depth_bin")
)

if len(p) < 2:
    raise ValueError("Not enough shared depth bins to calculate depth averages.")

depth = p["depth_bin"].to_numpy(dtype=float)
depth_span = depth[-1] - depth[0]

orca_depth_average = (
    np.trapezoid(p["mean_observed"].to_numpy(dtype=float), x=depth)
    / depth_span
)
esper_depth_average = (
    np.trapezoid(p["estimate"].to_numpy(dtype=float), x=depth)
    / depth_span
)

print(f"Depth range used: {depth[0]:.2f}–{depth[-1]:.2f} m")
print(f"ORCA depth-averaged oxygen:  {orca_depth_average:.2f} µmol/kg")
print(f"ESPER depth-averaged oxygen: {esper_depth_average:.2f} µmol/kg")
print(f"ORCA − ESPER:                "
      f"{orca_depth_average - esper_depth_average:.2f} µmol/kg")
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
    engine="fastparquet",
    compression="zstd",
    index=False,
)

print(f"Saved {len(obs_to_save):,} rows to {out_file}")
print(f"File size: {out_file.stat().st_size / 1e6:.1f} MB")

