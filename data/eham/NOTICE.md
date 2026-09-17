# Amsterdam (EHAM) — source, attribution and licence

The trajectories and runway labels in this folder are **adapted from a
third-party dataset**. They are not observations collected by this project.

## Source

*Arrival trajectories at five major European airports*, Xavier Olive,
Luis Basora and Junzi Sun (2022), version 1.
DOI: <https://doi.org/10.4121/20411868.v1>
Record: <https://data.4tu.nl/articles/dataset/Arrival_trajectories_at_five_major_European_airports/20411868>

Associated paper: Olive, Sun, Basora and Spinielli, *Environmental
inefficiencies for arrival flights at European airports*, PLOS ONE 18(6),
e0287612 (2023). DOI: <https://doi.org/10.1371/journal.pone.0287612>

## Licence

**CC BY-NC-SA 3.0** — <https://creativecommons.org/licenses/by-nc-sa/3.0/>

Sharing and adaptation are permitted under attribution, non-commercial use and
share-alike conditions. Do not relabel these files MIT, CC0 or CC BY.

## What was changed

Upstream of this project, the published parquet was converted: arrivals kept,
cut to a 100 km radius, resampled to 200 points on a uniform time grid, and
projected to an airport-local frame.

In this project's preparation: projected to an azimuthal-equidistant frame
about the fixed dataset anchor; height converted to feet above field elevation
(-11 ft); elapsed time re-based so each flight starts at 0 s; heights below
field elevation near touchdown repaired by interpolation in time, and one
flight dropped whose negative run was too long to reconstruct; runway labels
re-derived from final-approach heading and touchdown position. 34,492 flights
in, 34,491 out.

## Files under these terms

`eham.npz`, `eham_runway_labels.npz`, `holdings_eham.npz`, `split_eham.npz`.

`eham_runway_labels.npz` carries `final_heading_deg` and `touchdown_km` per
recorded flight. Those are positions, not invented category names, so this
file is covered too.

`scaler_eham.json` holds six summary statistics computed by this work.
