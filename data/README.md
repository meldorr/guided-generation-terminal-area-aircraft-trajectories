# Data

The prepared trajectories, labels, splits and scalers behind the paper.

**These are processed copies of datasets published by earlier work.** We did
not collect the original observations. The two airports come from different
sources under **different licences**, so they are kept in separate folders
with their own notices. See `eham/NOTICE.md` and `lszh/NOTICE.md`, and
`../DATA_SOURCES_AND_4TU.md` for the full provenance findings.

Nothing here was regenerated. The files were copied from the research
repository unchanged and verified against it and against the four approved
stage freeze records.

## Layout

```text
data/
  manifest.json          fixed expectations: hashes, sizes, shapes, counts
  checksums.sha256       the same hashes, in the usual format
  eham/                  CC BY-NC-SA 3.0 (except the scaler)
    eham.npz
    eham_runway_labels.npz
    holdings_eham.npz
    split_eham.npz
    scaler_eham.json
  lszh/                  CC0 1.0 (except our holding labels and the scaler)
    lszh.npz
    holding_labels.json
    holdings_lszh.npz
    split_lszh.npz
    scaler_lszh.json
  shared/
    prepared_manifest.json
    splits_manifest.json
```

`manifest.json`, `checksums.sha256` and the notices are in Git. The data
files are not: they are large, and they will be downloaded from 4TU.

## The trajectory files

`eham/eham.npz` and `lszh/lszh.npz` each hold:

| Array | Shape | Meaning |
| --- | --- | --- |
| `X` | (N, 200, 4) float32 | the trajectories |
| `flight_id` | (N,) | the join key for everything else |
| `label` | (N,) | runway for EHAM, arrival flow for LSZH |
| `holding` | (N,) bool | holding status |
| `holding_status` | (N,) | `holding`, `not_holding` or `unsure` |
| `holding_known` | (N,) bool | false only for an `unsure` flight |
| `latlon` | (N, 200, 2) float32 | WGS84, for maps; never for modelling |
| `feature_names` | (4,) | the channel order, as stored |
| `meta_json` | scalar | the preparation record |

The four channels of `X`, always in this order:

| Channel | Meaning | Unit |
| --- | --- | --- |
| 0 `x` | east of the projection origin | m |
| 1 `y` | north of the projection origin | m |
| 2 `z` | height above field elevation | ft |
| 3 `t` | elapsed time from the first sample | s |

| | EHAM | LSZH |
| --- | --- | --- |
| Flights | 34,491 | 13,939 |
| Train / validation / test | 27,592 / 3,448 / 3,451 | 11,152 / 1,394 / 1,393 |
| Projection origin | 52.34271240234375, 4.7125244140625 | 47.546688079833984, 8.447731018066406 |
| Origin meaning | dataset anchor on the airfield | median final sample, near the runway 14 final approach fix |
| Field elevation | -11 ft | 1416 ft |
| Trajectory ends | near touchdown | at the runway 14 final approach fix |

Each flight has 200 points. **Nothing in this project resamples them.** They
already had 200 points when this project's preparation received them; the
reduction was done by the upstream preparation of each source dataset. The
sampling interval within a flight therefore varies with its duration, which is
why elapsed time is a channel rather than an assumption.

`shared/prepared_manifest.json` records the projection, units, exclusions and
counts for both airports.

## Labels

**EHAM.** `eham_runway_labels.npz` gives each flight its `runway`, together
with `final_heading_deg` and `touchdown_km`. Those last two are positions of
recorded flights, not invented category names, so this file carries the EHAM
data licence like the trajectories do.

**LSZH.** `holding_labels.json` is **ours**: holding labels checked and
corrected by hand, keyed by flight identifier, with three values —
`holding`, `not_holding`, `unsure`. A flight absent from the file is
`not_holding`. There are 1,225 holding, 12,713 not holding and one `unsure`.

The `unsure` flight is kept in the data and excluded from holding work. It
stays available for unconditional training, because it is a real trajectory,
but it is left out of classifier training and out of every holding rate or
performance number. Calling it negative would put an ambiguous case in the
majority class and flatter the classifier; calling it positive does the
reverse.

`holdings_eham.npz` and `holdings_lszh.npz` hold an automatic detector's flags.
They are **provenance only**. At Zurich the manually corrected file is the
reference; the detector never defines a label.

## Splits and scalers

The splits are the paper's own, at seed 42, and are **not** regenerated here.
They are by flight identifier, stratified by runway at EHAM and by flow
crossed with holding status at LSZH. Each split file carries a fingerprint of
its own assignment, which `tests/test_data.py` recomputes.

Each scaler was fitted on **its own airport's training split only**, never on
validation or test. `x` and `y` share one scale so that angles, turn radii and
distances are not distorted; `z` and `t` get their own. The test recomputes
all six statistics from the training split and compares them with the stored
values.

## Checking the data

```sh
pytest tests/test_data.py -q
```

This verifies hashes and sizes against `manifest.json`, the array shapes and
dtypes, that heights are above field elevation and elapsed time strictly
increases, that every per-flight array lines up with `X`, that labels join by
flight identifier, that the split sizes and membership are right with no
flight in two parts, and that each scaler reproduces from its training split.

## Getting the data later

For now the files were copied from the research repository. They will be
published on 4TU.ResearchData and downloaded from there instead.

**No DOI or download URL exists yet**, so there is no downloader in this
repository. When the record is published, a small script will read the pinned
version, file URLs and SHA-256 values, download into `data/`, and verify every
file against `manifest.json` before use. The hashes in `manifest.json` are
already the values that download will have to match; they do not change when
the files move.

Until then, `manifest.json` and `checksums.sha256` are enough to confirm that
a copy of the data is the right one.
