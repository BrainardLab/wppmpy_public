"""Load monitor calibration matrices by calibration date.

The matrices convert between color spaces for one calibration of a display:
linear RGB, cone excitations (LMS), the model's 2D isoluminant-plane
coordinates (2DW), DKL and XYZ.  They are kept in one folder per calibration::

    <cal_matrices_dir>/Output_<date>_<whichCal>/
        M_RGBToLMS_DELL_<date>.csv
        M_2DWToRGB_DELL_<date>.csv
        ...
        B_monitor_dell_<date>.mat

``<cal_matrices_dir>`` is the ``cal_matrices_dir`` entry of an experiment's
``local_config.json``.  ``<date>`` is the date of the calibration measurement,
as MMDDYYYY, e.g. ``02242025``.  ``<whichCal>`` names the calibration when
several were made on one date; file names carry it only when it is not the
default.  The folders are written by ``ComputeCalMatrices`` in the BrainardLab
``ColorEllipsoids`` MATLAB repository.

There is no default date: each analysis names the calibration it wants, for
each purpose.

Typical use::

    from toolbox.cal_matrices.cal_matrices import (
        cal_matrices_dir_from_config,
        load_cal_matrix,
    )

    cal_dir = cal_matrices_dir_from_config(cfg, repo_root)
    M_RGBToLMS = load_cal_matrix(cal_dir, "M_RGBToLMS", "02242025")
"""

import pathlib
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import scipy.io

MONITOR = "DELL"
DEFAULT_WHICH_CAL = "texture_right"


def cal_matrices_dir_from_config(
    cfg: Mapping[str, Any], repo_root: str | pathlib.Path
) -> pathlib.Path:
    """Return the ``cal_matrices_dir`` entry of a loaded ``local_config.json``.

    A relative path is resolved from ``repo_root``, as for the other entries.
    Raises ``ValueError`` if the entry is missing or empty.
    """
    entry = cfg.get("cal_matrices_dir", "")
    if not entry:
        raise ValueError(
            "cal_matrices_dir must be set in local_config.json (see the template)"
        )
    path = pathlib.Path(entry)
    return path if path.is_absolute() else (pathlib.Path(repo_root) / path).resolve()


def cal_output_dir(
    cal_matrices_dir: str | pathlib.Path,
    cal_date: str,
    which_cal: str = DEFAULT_WHICH_CAL,
) -> pathlib.Path:
    """Return the folder holding the files for one calibration.

    Raises ``ValueError`` if ``cal_date`` is not eight digits, and
    ``FileNotFoundError`` if the folder does not exist.
    """
    if not re.fullmatch(r"\d{8}", cal_date):
        raise ValueError(f"cal_date must be eight digits (MMDDYYYY); got {cal_date!r}")
    root = pathlib.Path(cal_matrices_dir)
    out_dir = root / f"Output_{cal_date}_{which_cal}"
    if not out_dir.is_dir():
        found = sorted(p.name for p in root.glob("Output_*") if p.is_dir())
        raise FileNotFoundError(
            f"No calibration folder {out_dir.name} in {root}.\n"
            f"Folders there: {', '.join(found) if found else 'none'}.\n"
            "Make one with ComputeCalMatrices in the ColorEllipsoids MATLAB "
            "repository, and check cal_matrices_dir in local_config.json."
        )
    return out_dir


def _file_tag(cal_date: str, which_cal: str) -> str:
    """Date tag used in file names; names the calibration only if not the default."""
    return cal_date if which_cal == DEFAULT_WHICH_CAL else f"{cal_date}_{which_cal}"


def load_cal_matrix(
    cal_matrices_dir: str | pathlib.Path,
    name: str,
    cal_date: str,
    which_cal: str = DEFAULT_WHICH_CAL,
) -> np.ndarray:
    """Load one transformation matrix, e.g. ``name="M_RGBToLMS"``.

    Reads ``<name>_DELL_<date>.csv`` from the folder for ``cal_date``.
    """
    out_dir = cal_output_dir(cal_matrices_dir, cal_date, which_cal)
    path = out_dir / f"{name}_{MONITOR}_{_file_tag(cal_date, which_cal)}.csv"
    if not path.is_file():
        found = sorted(p.name.split(f"_{MONITOR}_")[0] for p in out_dir.glob("M_*.csv"))
        raise FileNotFoundError(
            f"No file {path.name} in {out_dir}.\nMatrices there: {', '.join(found)}."
        )
    matrix: np.ndarray = np.loadtxt(path, delimiter=",")
    return matrix


def load_b_monitor(
    cal_matrices_dir: str | pathlib.Path,
    cal_date: str,
    which_cal: str = DEFAULT_WHICH_CAL,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the monitor primaries' spectra for one calibration.

    Returns ``(B_monitor, Scolor)``: the spectra, one column per primary, and
    the wavelength sampling ``[start, step, count]`` in nm.
    """
    out_dir = cal_output_dir(cal_matrices_dir, cal_date, which_cal)
    path = out_dir / f"B_monitor_{MONITOR.lower()}_{_file_tag(cal_date, which_cal)}.mat"
    if not path.is_file():
        raise FileNotFoundError(f"No file {path.name} in {out_dir}.")
    contents = scipy.io.loadmat(str(path))
    b_monitor = np.asarray(contents["B_monitor"], dtype=float)
    s_color = np.asarray(contents["Scolor"], dtype=float).ravel()
    return b_monitor, s_color
