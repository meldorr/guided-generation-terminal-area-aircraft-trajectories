# Dataset sources, licences and 4TU

Dataset provenance and artifact-release notes. No artifact deposit has been
published for this companion repository yet.

## What the data are

We use processed copies of datasets from earlier work. We did not collect the
original observations and must not claim that we did. Cite the original data
and papers, explain our processing, and retain the source licence notices.
The dataset licence, rather than the paper's or code's licence, governs the
recorded data.

Each trajectory already has 200 points at the input to this project's
preparation. The upstream preparation performed the resampling; this project's
preparation does not resample. The final prepared arrays contain horizontal
position, height and elapsed time, with 34,491 EHAM and 13,939 LSZH trajectories.
Reuse the existing splits, labels and training-fitted scalers.

## Zurich (LSZH)

- Source: [Code Ocean capsule, version 1](https://codeocean.com/capsule/3874981/tree/v1).
- Capsule DOI: [10.24433/CO.0357574.v1](https://doi.org/10.24433/CO.0357574.v1).
- Capsule contributors: Timothé Krauth, Adrien Lafage and Xavier Olive.
- Repository: [deep-traffic-generation-paper](https://github.com/kruuZHAW/deep-traffic-generation-paper).
- Data licence: **CC0 1.0**, confirmed from the capsule metadata and its
  `data/LICENSE`. The code has a separate MIT licence.
- Terms: <https://creativecommons.org/publicdomain/zero/1.0/>.
- Paper: Krauth, Lafage, Morio, Olive and Waltert, *Deep generative modelling
  of aircraft trajectories in terminal maneuvering areas*, Machine Learning
  with Applications 11, 100446 (2023),
  [10.1016/j.mlwa.2022.100446](https://doi.org/10.1016/j.mlwa.2022.100446).

CC0 permits reuse, modification and redistribution under the covered rights.
We should still credit the source and describe our changes. Our manually
corrected holding labels must be identified separately from the source data.

The local capsule input is `traffic_noga_tilFAF_train.pkl`. The three local
`processed.npz` copies used by the earlier projects were verified to be
identical to our `data/raw/zurich_LSZH.npz` (14,000 × 200 × 6).
The conversion script was inspected, not replayed during this provenance check.
Byte identity between the local pickle and a fresh capsule download remains
unchecked. It can be checked by downloading the version-1 member and comparing
hashes; the absence of a published checksum does not prevent this comparison.

## Amsterdam (EHAM)

- Dataset: *Arrival trajectories at five major European airports*,
  Xavier Olive, Luis Basora and Junzi Sun (2022), version 1.
- DOI: [10.4121/20411868.v1](https://doi.org/10.4121/20411868.v1).
- Record: <https://data.4tu.nl/articles/dataset/Arrival_trajectories_at_five_major_European_airports/20411868>.
- Licence: **CC BY-NC-SA 3.0**.
- Terms: <https://creativecommons.org/licenses/by-nc-sa/3.0/>.
- Paper: Olive, Sun, Basora and Spinielli, *Environmental inefficiencies for
  arrival flights at European airports*, PLOS ONE 18(6), e0287612 (2023),
  [10.1371/journal.pone.0287612](https://doi.org/10.1371/journal.pone.0287612).

Sharing and adaptation are subject to attribution, non-commercial use and
share-alike requirements. Identify the processing changes and preserve these
terms for the processed EHAM data; do not apply a blanket MIT or CC0 label.
Keep airport-specific licence notices, preferably with separate data archives.
Derived recorded coordinates in label files also need their source attribution
and licence; they are not merely newly created category names.

The local `EHAM_dataset.parquet.gz` was verified against the published size
(415,961,928 bytes) and MD5 (`419ab7390ee0f3deb0d46fbeecc29c57`).
The existing upstream conversion output and our raw EHAM array have identical
SHA-256 hashes. The upstream conversion and runway-labelling scripts were
inspected, not rerun during that check. Do not describe this as a fresh
end-to-end reproduction of preprocessing.

## Existing prepared data to reuse

Paths below are relative to the original `guided-generation` research
repository, not this companion repository.

| File in that repository | SHA-256 |
| --- | --- |
| `data/prepared/eham.npz` | `7c30b44403a1ded72c53ef84cf4c6b3ce218266e92cd397cd6eaa00d4c42a561` |
| `data/prepared/lszh.npz` | `0582673e87221659ce62767ff9f2c37e745716ec20867b987fda875644c3aba0` |
| `data/raw/amsterdam_EHAM.npz` | `f40361332e9171d16335320e87443e27b51f60166da9c2d18991f0650a69b36d` |
| `data/raw/zurich_LSZH.npz` | `2ed7c560359f7bba964d488f69f1f746548c9b921a4f532d56fdafba3fd1fa66` |

These hashes preserve the source-verification findings. The prepared files,
splits and scalers were copied unchanged and verified again in this repository.

## What to put on 4TU, later

The pipeline has been tested. The artifact deposit will contain:

1. Prepared datasets, fixed splits, labels and scalers, with source citations
   and the appropriate airport-specific licences.
2. The paper's trained DDPMs, guidance classifier and clean holding evaluator.
3. The fixed generated samples and evaluation settings needed to rebuild the
   reported numbers and figures, including the clean evaluator's threshold.
4. A short README, licence notices and file checksums.

Retraining on an RTX 3070 or A100 does not promise identical results. Even
resampling from a fixed checkpoint can vary across hardware/software. Rebuilding
the paper therefore uses the original fixed samples as well as checkpoints.
New training and sampling outputs must never overwrite the paper's files.

GitHub will contain code, configuration and instructions; 4TU will hold the
larger research artifacts. Choose the licence for our own code and artifacts
before publication. The EHAM data licence does not by itself settle whether
particular trained weights or generated samples must carry the same terms;
that question remains for the data steward, not a blocker to local development.

Create a 4TU draft only when the local release works. Add the source credits,
processing description and licence notices, upload the files, then test their
download and checksums before publication. Draft creation can reserve an
inactive DOI; it is not the same as publishing the dataset.
See <https://data.4tu.nl/info/about-your-data/manage-share>.

Public file downloads can use `curl`. Pin the final version, file URLs and
SHA-256 values in the downloader; a DOI landing page is not a data archive.
Test an anonymous download after publication. Do not publish access tokens or
private draft links. No DOI or download URL has been reserved for our release.
