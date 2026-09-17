# Zurich (LSZH) — source, attribution and licence

The trajectories in this folder are **processed copies of third-party data**.
They are not observations collected by this project. The holding labels are
ours and are identified separately below.

## Source

Code Ocean capsule *Deep Generative Modelling of Aircraft Trajectories in
Terminal Maneuvering Areas*, version 1, contributed by Timothé Krauth,
Adrien Lafage and Xavier Olive.
DOI: <https://doi.org/10.24433/CO.0357574.v1>
Capsule: <https://codeocean.com/capsule/3874981/tree/v1>
Repository: <https://github.com/kruuZHAW/deep-traffic-generation-paper>

Associated paper: Krauth, Lafage, Morio, Olive and Waltert, *Deep generative
modelling of aircraft trajectories in terminal maneuvering areas*, Machine
Learning with Applications 11, 100446 (2023).
DOI: <https://doi.org/10.1016/j.mlwa.2022.100446>

## Licence

**Data: CC0 1.0** — <https://creativecommons.org/publicdomain/zero/1.0/>
confirmed from the capsule metadata and its `data/LICENSE`.
The capsule's **code** is MIT, which is a separate matter, as is the article's
own licence. The data licence governs the data.

CC0 permits reuse, modification and redistribution under the rights it covers.
We still credit the source, and nothing here implies its authors' endorsement.

## What was changed

Upstream of this project, the capsule pickle was converted to an array bundle
of 14,000 flights at 200 points each. This project's preparation does not
resample.

In this project's preparation: projected to an azimuthal-equidistant frame
about the median final sample of all 14,000 source flights; height converted to
feet above field elevation (1416 ft); elapsed time re-based so each flight
starts at 0 s; 53 flights with an unlabelled arrival flow and 9 with
non-increasing time removed, one flight belonging to both sets. 14,000 in,
13,939 out.

## Files under these terms

`lszh.npz`, `holdings_lszh.npz`, `split_lszh.npz`.

## Files that are ours, not the source's

`holding_labels.json` — holding labels **checked and corrected by hand** by
this project. They are our contribution, not part of the CC0 source data, and
they are the reference labels for Zurich holding patterns.

`scaler_lszh.json` — six summary statistics computed by this work.

## One open provenance point

Byte identity between the local capsule pickle and a fresh download of the
version-1 data member has not been checked; the capsule publishes no checksum
for it. Everything downstream of that pickle is hash-verified. The check can
still be done by downloading the member and comparing hashes.
