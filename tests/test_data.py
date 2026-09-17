"""Essential checks on the prepared data.

    pytest tests/test_data.py -q

These run against whatever is in ``data/`` -- the copies made now, or a later
4TU download. ``data/manifest.json`` holds the fixed expectations and is in
Git; the data files are not.

The checks are deliberately about content, not convenience: hashes, shapes,
split sizes, and whether the labels still line up with the trajectories they
describe. Labels are joined by flight identifier everywhere, never by row
position, because a file that is re-saved with a different row order would
otherwise silently mislabel every flight.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[1] / "data"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
FILES = {e["path"]: e for e in MANIFEST["files"]}
EXPECT = MANIFEST["expected"]
AIRPORTS = ("eham", "lszh")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load(rel: str):
    return np.load(DATA / rel, allow_pickle=True)


@pytest.fixture(scope="module")
def prepared():
    return {a: load(f"{a}/{a}.npz") for a in AIRPORTS}


@pytest.fixture(scope="module")
def splits():
    return {a: load(f"{a}/split_{a}.npz") for a in AIRPORTS}


# ------------------------------------------------------------- presence ----
@pytest.mark.parametrize("rel", sorted(FILES))
def test_every_manifest_file_is_present(rel):
    assert (DATA / rel).is_file(), f"{rel} is missing from data/"


@pytest.mark.parametrize("rel", sorted(FILES))
def test_file_hash_matches_the_manifest(rel):
    assert sha256(DATA / rel) == FILES[rel]["sha256"]


@pytest.mark.parametrize("rel", sorted(FILES))
def test_file_size_matches_the_manifest(rel):
    assert (DATA / rel).stat().st_size == FILES[rel]["bytes"]


def test_checksum_list_agrees_with_the_manifest():
    listed = {}
    for line in (DATA / "checksums.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    assert listed == {e["path"]: e["sha256"] for e in MANIFEST["files"]}


# ----------------------------------------------------------- dimensions ----
@pytest.mark.parametrize("airport", AIRPORTS)
def test_trajectory_shape(airport, prepared):
    X = prepared[airport]["X"]
    assert X.shape == (EXPECT[airport]["n_prepared"],
                       EXPECT["samples_per_flight"], len(EXPECT["channels"]))
    assert X.dtype == np.float32


@pytest.mark.parametrize("airport", AIRPORTS)
def test_channel_order_is_recorded_and_unchanged(airport, prepared):
    names = [str(s) for s in prepared[airport]["feature_names"]]
    assert names == EXPECT["channels"]


@pytest.mark.parametrize("airport", AIRPORTS)
def test_trajectories_are_physically_well_formed(airport, prepared):
    X = np.asarray(prepared[airport]["X"])
    assert np.isfinite(X).all(), "non-finite value in the trajectories"
    assert (X[:, :, 2] >= 0).all(), "height below field elevation"
    assert (X[:, 0, 3] == 0).all(), "elapsed time does not start at zero"
    assert (np.diff(X[:, :, 3], axis=1) > 0).all(), "time not strictly increasing"


@pytest.mark.parametrize("airport", AIRPORTS)
def test_flight_identifiers_are_unique(airport, prepared):
    fid = prepared[airport]["flight_id"].astype(str)
    assert len(np.unique(fid)) == len(fid)


# ------------------------------------------------- trajectory <-> labels ---
@pytest.mark.parametrize("airport", AIRPORTS)
def test_every_per_flight_array_has_one_row_per_trajectory(airport, prepared):
    z = prepared[airport]
    n = z["X"].shape[0]
    for key in ("flight_id", "label", "holding", "holding_status",
                "holding_known", "latlon"):
        assert np.asarray(z[key]).shape[0] == n, f"{key} is not aligned with X"


def test_eham_runway_labels_cover_every_prepared_flight(prepared):
    fid = prepared["eham"]["flight_id"].astype(str)
    lab = load("eham/eham_runway_labels.npz")
    index = {f: i for i, f in enumerate(lab["flight_id"].astype(str))}
    missing = [f for f in fid if f not in index]
    assert not missing, f"{len(missing)} flights have no runway label"
    joined = np.asarray(lab["runway"]).astype(str)[
        np.array([index[f] for f in fid])]
    assert (joined == prepared["eham"]["label"].astype(str)).all(), (
        "the label carried in the prepared file disagrees with the label file")


def test_lszh_curated_labels_agree_with_the_prepared_status(prepared):
    fid = prepared["lszh"]["flight_id"].astype(str)
    curated = json.loads((DATA / "lszh/holding_labels.json").read_text())
    assert set(curated.values()) <= {"holding", "not_holding", "unsure"}
    status = prepared["lszh"]["holding_status"].astype(str)
    by_id = dict(zip(fid, status))
    # a flight absent from the file is not_holding; a flight present must match
    for flight, value in curated.items():
        if flight in by_id:
            assert by_id[flight] == value, f"{flight}: {by_id[flight]} vs {value}"
    assert (status[~np.isin(fid, list(curated))] == "not_holding").all()


def test_lszh_holding_counts(prepared):
    status = prepared["lszh"]["holding_status"].astype(str)
    for value in ("holding", "not_holding", "unsure"):
        assert int((status == value).sum()) == EXPECT["lszh"][value]


def test_the_unsure_flight_is_kept_but_marked_unknown(prepared):
    z = prepared["lszh"]
    known = np.asarray(z["holding_known"], bool)
    status = z["holding_status"].astype(str)
    assert (status == "unsure").sum() == 1
    assert (~known).sum() == 1
    assert (status == "unsure")[~known].all()
    # it is not silently counted as either class
    assert not np.asarray(z["holding"], bool)[~known].any()


# ---------------------------------------------------------------- splits ---
@pytest.mark.parametrize("airport", AIRPORTS)
def test_split_sizes(airport, splits):
    sp = splits[airport]["split"].astype(str)
    for part in ("train", "val", "test"):
        assert int((sp == part).sum()) == EXPECT[airport][part]


@pytest.mark.parametrize("airport", AIRPORTS)
def test_split_covers_exactly_the_prepared_flights(airport, prepared, splits):
    a = set(prepared[airport]["flight_id"].astype(str).tolist())
    b = set(splits[airport]["flight_id"].astype(str).tolist())
    assert a == b, (f"{len(a - b)} prepared flights are not in the split, "
                    f"{len(b - a)} split entries are not prepared flights")


@pytest.mark.parametrize("airport", AIRPORTS)
def test_no_flight_is_in_two_parts(airport, splits):
    fid = splits[airport]["flight_id"].astype(str)
    sp = splits[airport]["split"].astype(str)
    parts = {p: set(fid[sp == p].tolist()) for p in ("train", "val", "test")}
    assert not parts["train"] & parts["val"]
    assert not parts["train"] & parts["test"]
    assert not parts["val"] & parts["test"]


@pytest.mark.parametrize("airport", AIRPORTS)
def test_split_fingerprint_matches_its_own_record(airport, splits):
    z = splits[airport]
    meta = json.loads(str(z["meta_json"]))
    pairs = sorted(f"{f}\t{s}" for f, s in zip(z["flight_id"].astype(str),
                                               z["split"].astype(str)))
    digest = hashlib.sha256("\n".join(pairs).encode()).hexdigest()
    assert digest == meta["split_sha256"], (
        "the stored split no longer hashes to the fingerprint recorded with it")


# ---------------------------------------------------------------- scaler ---
@pytest.mark.parametrize("airport", AIRPORTS)
def test_scaler_was_fitted_on_the_training_split_only(airport, prepared, splits):
    meta = json.loads((DATA / f"{airport}/scaler_{airport}.json").read_text())
    assert meta["fitted_on"] == "train split only"

    fid = prepared[airport]["flight_id"].astype(str)
    part = dict(zip(splits[airport]["flight_id"].astype(str),
                    splits[airport]["split"].astype(str)))
    train = np.array([part[f] == "train" for f in fid])
    assert int(train.sum()) == meta["n_train_flights"] == EXPECT[airport]["train"]

    X = np.asarray(prepared[airport]["X"], np.float64)[train]
    got = {"xy_mean": X[:, :, :2].mean(), "xy_std": X[:, :, :2].std(),
           "z_mean": X[:, :, 2].mean(), "z_std": X[:, :, 2].std(),
           "t_mean": X[:, :, 3].mean(), "t_std": X[:, :, 3].std()}
    for key, value in got.items():
        stored = float(meta["params"][key])
        assert value == pytest.approx(stored, rel=1e-12, abs=1e-9), (
            f"{key}: recomputing on the training split gives {value}, "
            f"the stored scaler says {stored}")


@pytest.mark.parametrize("airport", AIRPORTS)
def test_scaler_shares_one_scale_for_x_and_y(airport):
    meta = json.loads((DATA / f"{airport}/scaler_{airport}.json").read_text())
    assert meta["convention"]["xy"] == "shared scale"
    assert meta["metres_per_model_unit_xy"] == meta["params"]["xy_std"]
