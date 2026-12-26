"""Tests for toolbox.cal_matrices.cal_matrices.

Each test builds a small calibration folder in a temporary directory:

  cal_matrices_dir_from_config – absolute and relative paths, missing entry
  cal_output_dir               – folder name, bad date, missing folder
  load_cal_matrix              – values, file naming for the default and for
                                 another calibration, missing matrix
  load_b_monitor               – spectra and wavelength sampling
  published 2D data set        – the older flat layout, read with the same
                                 calls, for calibration 02242025 only
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.io

from toolbox.cal_matrices.cal_matrices import (
    PUBLISHED_2D_DATE,
    cal_matrices_dir_from_config,
    cal_output_dir,
    load_b_monitor,
    load_cal_matrix,
)

DATE = "02242025"
M_RGB_TO_LMS = np.array([[0.1, 0.2, 0.03], [0.04, 0.2, 0.04], [0.005, 0.02, 0.16]])
B_MONITOR = np.arange(12.0).reshape(4, 3)
S_COLOR = np.array([380.0, 2.0, 4.0])


def _make_cal_folder(root: Path, which_cal: str, file_tag: str) -> Path:
    """Write one matrix and the primaries file for DATE, as ComputeCalMatrices does."""
    out_dir = root / f"Output_{DATE}_{which_cal}"
    out_dir.mkdir(parents=True)
    np.savetxt(out_dir / f"M_RGBToLMS_DELL_{file_tag}.csv", M_RGB_TO_LMS, delimiter=",")
    scipy.io.savemat(
        str(out_dir / f"B_monitor_dell_{file_tag}.mat"),
        {"B_monitor": B_MONITOR, "Scolor": S_COLOR},
    )
    return out_dir


@pytest.fixture
def cal_root(tmp_path: Path) -> Path:
    _make_cal_folder(tmp_path, "texture_right", DATE)
    _make_cal_folder(tmp_path, "texture_left", f"{DATE}_texture_left")
    return tmp_path


def test_dir_from_config_absolute(tmp_path: Path) -> None:
    cfg = {"cal_matrices_dir": str(tmp_path)}
    assert cal_matrices_dir_from_config(cfg, "/somewhere/else") == tmp_path


def test_dir_from_config_relative_is_resolved_from_repo_root(tmp_path: Path) -> None:
    cfg = {"cal_matrices_dir": "local/cal"}
    expected = (tmp_path / "local" / "cal").resolve()
    assert cal_matrices_dir_from_config(cfg, tmp_path) == expected


@pytest.mark.parametrize("cfg", [{}, {"cal_matrices_dir": ""}])
def test_dir_from_config_missing_entry(cfg: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="cal_matrices_dir"):
        cal_matrices_dir_from_config(cfg, "/repo")


def test_output_dir(cal_root: Path) -> None:
    assert cal_output_dir(cal_root, DATE) == cal_root / f"Output_{DATE}_texture_right"


@pytest.mark.parametrize("bad_date", ["0224202", "2025-02-24", "Feb2025x"])
def test_output_dir_rejects_bad_date(cal_root: Path, bad_date: str) -> None:
    with pytest.raises(ValueError, match="eight digits"):
        cal_output_dir(cal_root, bad_date)


def test_output_dir_missing_calibration_lists_what_exists(cal_root: Path) -> None:
    with pytest.raises(FileNotFoundError, match=f"Output_{DATE}_texture_right"):
        cal_output_dir(cal_root, "11172025")


def test_load_matrix(cal_root: Path) -> None:
    np.testing.assert_allclose(
        load_cal_matrix(cal_root, "M_RGBToLMS", DATE), M_RGB_TO_LMS
    )


def test_load_matrix_other_calibration(cal_root: Path) -> None:
    loaded = load_cal_matrix(cal_root, "M_RGBToLMS", DATE, which_cal="texture_left")
    np.testing.assert_allclose(loaded, M_RGB_TO_LMS)


def test_load_matrix_missing_matrix_lists_what_exists(cal_root: Path) -> None:
    with pytest.raises(FileNotFoundError, match="M_RGBToLMS"):
        load_cal_matrix(cal_root, "M_NoSuchMatrix", DATE)


def test_load_b_monitor(cal_root: Path) -> None:
    b_monitor, s_color = load_b_monitor(cal_root, DATE)
    np.testing.assert_allclose(b_monitor, B_MONITOR)
    np.testing.assert_allclose(s_color, S_COLOR)


# ── The published 2D data set: flat folder, "_copy" names, XYZ2015 ────────────

M_RGB_TO_XYZ_PHYS = np.array([[40.0, 30.0, 20.0], [20.0, 70.0, 7.0], [1.0, 9.0, 99.0]])
B_MONITOR_PUBLISHED = np.arange(603.0).reshape(201, 3)


@pytest.fixture
def published_root(tmp_path: Path) -> Path:
    """A folder laid out like the published "Transformation matrices" folder."""
    root = tmp_path / "Transformation matrices"
    root.mkdir()
    tag = f"DELL_{PUBLISHED_2D_DATE}_copy.csv"
    np.savetxt(root / f"M_RGBToLMS_{tag}", M_RGB_TO_LMS, delimiter=",")
    np.savetxt(root / f"M_RGBToXYZ2015_{tag}", M_RGB_TO_XYZ_PHYS, delimiter=",")
    scipy.io.savemat(
        str(root / f"B_monitor_dell_{PUBLISHED_2D_DATE}.mat"),
        {"B_monitor": B_MONITOR_PUBLISHED},  # no Scolor, as published
    )
    return root


def test_published_matrix(published_root: Path) -> None:
    loaded = load_cal_matrix(published_root, "M_RGBToLMS", PUBLISHED_2D_DATE)
    np.testing.assert_allclose(loaded, M_RGB_TO_LMS)


def test_published_observer_is_asked_for_by_the_new_name(published_root: Path) -> None:
    loaded = load_cal_matrix(published_root, "M_RGBToXYZCIEPhys", PUBLISHED_2D_DATE)
    np.testing.assert_allclose(loaded, M_RGB_TO_XYZ_PHYS)


def test_published_observer_name_is_refused(published_root: Path) -> None:
    with pytest.raises(FileNotFoundError, match="M_RGBToXYZCIEPhys"):
        load_cal_matrix(published_root, "M_RGBToXYZ2015", PUBLISHED_2D_DATE)


def test_published_missing_matrix_lists_new_names(published_root: Path) -> None:
    with pytest.raises(FileNotFoundError, match="M_RGBToXYZCIEPhys"):
        load_cal_matrix(published_root, "M_LSPlaneToRGB", PUBLISHED_2D_DATE)


def test_published_layout_only_for_its_date(published_root: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Output_02012026_texture_right"):
        load_cal_matrix(published_root, "M_RGBToLMS", "02012026")


def test_published_layout_only_for_default_calibration(published_root: Path) -> None:
    with pytest.raises(FileNotFoundError, match="texture_left"):
        load_cal_matrix(
            published_root, "M_RGBToLMS", PUBLISHED_2D_DATE, which_cal="texture_left"
        )


def test_output_folder_wins_over_published_files(published_root: Path) -> None:
    out_dir = published_root / f"Output_{PUBLISHED_2D_DATE}_texture_right"
    out_dir.mkdir()
    other = M_RGB_TO_LMS * 2.0
    np.savetxt(
        out_dir / f"M_RGBToLMS_DELL_{PUBLISHED_2D_DATE}.csv", other, delimiter=","
    )
    loaded = load_cal_matrix(published_root, "M_RGBToLMS", PUBLISHED_2D_DATE)
    np.testing.assert_allclose(loaded, other)


def test_published_b_monitor_gets_its_wavelength_sampling(published_root: Path) -> None:
    b_monitor, s_color = load_b_monitor(published_root, PUBLISHED_2D_DATE)
    np.testing.assert_allclose(b_monitor, B_MONITOR_PUBLISHED)
    np.testing.assert_allclose(s_color, [380.0, 2.0, 201.0])


def test_published_b_monitor_with_wrong_length_is_refused(published_root: Path) -> None:
    scipy.io.savemat(
        str(published_root / f"B_monitor_dell_{PUBLISHED_2D_DATE}.mat"),
        {"B_monitor": B_MONITOR},  # 4 samples, not 201
    )
    with pytest.raises(ValueError, match="201"):
        load_b_monitor(published_root, PUBLISHED_2D_DATE)
