import zipfile
from pathlib import Path

import numpy as np
import pytest

from tsbench.catalog import UCR85, UEA26, UEA30, get_datasets, resolve_dataset
from tsbench.data import _extract_splits, load_dataset, read_ts


def write_ts(path: Path, rows: list[str], *, timestamps=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "@problemName test\n@timestamps "
        + str(timestamps).lower()
        + "\n@univariate false\n@classLabel true A B\n@data\n"
        + "\n".join(rows)
        + "\n",
        encoding="utf-8",
    )


def test_exact_catalog_and_aliases():
    assert len(UEA26) == len(set(UEA26)) == 25
    assert len(UEA30) == 29
    assert len(UCR85) == len(set(UCR85)) == 85
    assert set(UEA30) - set(UEA26) == {
        "CharacterTrajectories",
        "DuckDuckGeese",
        "EigenWorms",
        "ERing",
    }
    assert resolve_dataset("synthetic_control") == ("SyntheticControl", "UCR")
    assert resolve_dataset("CinC_ECG_torso") == ("CinCECGTorso", "UCR")
    assert resolve_dataset("Phoneme") == ("Phoneme", "UCR")
    assert resolve_dataset("PhonemeSpectra") == ("PhonemeSpectra", "UEA")
    assert len(get_datasets("all")) == 110
    assert get_datasets("smoke,Coffee") == ["BasicMotions", "Coffee"]


def test_train_only_scaling_and_official_split(tmp_path):
    folder = tmp_path / "UCR" / "Coffee"
    write_ts(folder / "Coffee_TRAIN.ts", ["1,3:A", "5,7:B"])
    write_ts(folder / "Coffee_TEST.ts", ["1001,1003:B", "-1001,-1003:A"])
    data = load_dataset("Coffee", data_dir=tmp_path, download=False)
    assert data.X_train.shape == (2, 1, 2)
    assert data.X_train.dtype == np.float32
    assert data.y_train.dtype == np.int64
    assert data.y_train.tolist() == [0, 1]
    assert data.y_test.tolist() == [1, 0]
    np.testing.assert_allclose(data.metadata["channel_mean"], [4.0])
    np.testing.assert_allclose(data.metadata["channel_std"], [np.sqrt(5.0)])
    assert data.X_test[0].mean() > 400  # TEST is not independently normalized.


def test_multivariate_missing_padding_and_no_test_shape_leakage(tmp_path):
    folder = tmp_path / "BasicMotions"
    write_ts(folder / "BasicMotions_TRAIN.ts", ["1,?,3:2:A", "?:4,6:B"])
    write_ts(folder / "BasicMotions_TEST.ts", ["100,101,102,103,104:?:A"])
    data = load_dataset("basic_motions", data_dir=tmp_path, download=False, normalization="none")
    assert data.X_train.shape == (2, 2, 3)
    assert data.X_test.shape == (1, 2, 3)
    np.testing.assert_array_equal(data.X_train[0, 0], [1, 2, 3])
    np.testing.assert_array_equal(data.X_train[0, 1], [2, 0, 0])
    np.testing.assert_array_equal(data.X_train[1, 0], [0, 0, 0])
    np.testing.assert_array_equal(data.X_test[0, 0], [100, 101, 102])
    assert data.metadata["test_series_truncated"] == 1
    assert np.isfinite(data.X_train).all()
    assert np.isfinite(data.X_test).all()


def test_unseen_test_class_rejected(tmp_path):
    folder = tmp_path / "Coffee"
    write_ts(folder / "Coffee_TRAIN.ts", ["1,2:A"])
    write_ts(folder / "Coffee_TEST.ts", ["1,2:B"])
    with pytest.raises(ValueError, match="unseen"):
        load_dataset("Coffee", data_dir=tmp_path, download=False)


def test_zip_traversal_is_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../outside.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe path"):
        _extract_splits(archive, tmp_path / "data", "Coffee")
    assert not (tmp_path / "outside.txt").exists()


def test_timestamp_coordinates_are_ignored_and_observation_order_is_preserved(tmp_path):
    file = tmp_path / "timestamp.ts"
    write_ts(file, ["(1,2),(2,3):(5,4),(3,?):A"], timestamps=True)
    cases, labels, meta = read_ts(file)
    assert labels == ["A"]
    np.testing.assert_array_equal(cases[0][0], [2, 3])
    np.testing.assert_allclose(cases[0][1], [4, np.nan], equal_nan=True)
    assert meta["timestamp_policy"].startswith("ignore coordinates")


def test_datetime_colons_and_timestamp_commas_do_not_split_channels(tmp_path):
    file = tmp_path / "datetime.ts"
    write_ts(file, ["(2019-01-01 00:00:00,2),(Tue, 02 Jan 2019 01:02:03,4)::A"], timestamps=True)
    cases, labels, meta = read_ts(file)
    assert len(cases[0]) == 2
    np.testing.assert_array_equal(cases[0][0], [2, 4])
    assert cases[0][1].size == 0
    assert labels == ["A"]


@pytest.mark.parametrize("row", ["(1,2: A", "1,2:A", "(,2):A", "(1):A"])
def test_malformed_timestamped_rows_are_not_silently_accepted(tmp_path, row):
    file = tmp_path / "bad_timestamp.ts"
    write_ts(file, [row], timestamps=True)
    with pytest.raises(ValueError, match="Invalid time series"):
        read_ts(file)


def test_timestamp_policy_is_recorded_in_dataset_metadata(tmp_path):
    folder = tmp_path / "Coffee"
    write_ts(folder / "Coffee_TRAIN.ts", ["(0,1),(1,3):A", "(5,5),(9,7):B"], timestamps=True)
    write_ts(folder / "Coffee_TEST.ts", ["(0,1001),(1,1003):B"], timestamps=True)
    data = load_dataset("Coffee", data_dir=tmp_path, download=False)
    np.testing.assert_allclose(data.metadata["channel_mean"], [4.0])
    assert data.metadata["timestamp_policy"]["train"].startswith("ignore coordinates")


def test_paper_padding_lengths(tmp_path):
    folder = tmp_path / "JapaneseVowels"
    write_ts(folder / "JapaneseVowels_TRAIN.ts", ["1,2:A", "3,4:B"])
    write_ts(folder / "JapaneseVowels_TEST.ts", ["2,3:A"])
    data = load_dataset("JapaneseVowels", data_dir=tmp_path, download=False, normalization="none")
    assert data.X_train.shape[-1] == 29
    np.testing.assert_array_equal(data.X_train[0, 0, 2:], np.zeros(27))
