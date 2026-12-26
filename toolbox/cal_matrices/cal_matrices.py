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

**The published 2D data set.**  The data published with Hong et al. (2025)
keep the matrices for calibration ``02242025`` in an older layout: one flat
folder ("Transformation matrices"), files named ``<name>_DELL_02242025_copy.csv``,
and ``XYZ2015`` where the folders above say ``XYZCIEPhys``.  The same calls
read it: if ``cal_matrices_dir`` has no ``Output_02242025_texture_right``
folder but holds those files, they are used, and matrix names are given as
above (``M_RGBToXYZCIEPhys``, not ``M_RGBToXYZ2015``).  This applies to date
``02242025`` and the default calibration only; any other date must be in an
``Output_...`` folder.  The published set lacks the cone-increment/DKL and
``LSPlane`` matrices.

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

# The older layout of the data set published with Hong et al. (2025).
PUBLISHED_2D_DATE = "02242025"
_PUBLISHED_2D_SUFFIX = "_copy"
_PUBLISHED_2D_OBSERVER = ("XYZCIEPhys", "XYZ2015")  # (name here, published name)
# Wavelength sampling [start, step, count] in nm of the published primaries
# file, which does not store it.
_PUBLISHED_2D_S_COLOR = (380.0, 2.0, 201.0)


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
    _check_date(cal_date)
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


def _check_date(cal_date: str) -> None:
    if not re.fullmatch(r"\d{8}", cal_date):
        raise ValueError(f"cal_date must be eight digits (MMDDYYYY); got {cal_date!r}")


def _published_2d_file(name: str) -> str:
    """File name of a matrix in the published 2D data set."""
    ours, published = _PUBLISHED_2D_OBSERVER
    return (
        f"{name.replace(ours, published)}_{MONITOR}_{PUBLISHED_2D_DATE}"
        f"{_PUBLISHED_2D_SUFFIX}.csv"
    )


def _is_published_2d_dir(root: pathlib.Path, cal_date: str, which_cal: str) -> bool:
    """True if ``root`` holds the published 2D matrices and they were asked for.

    Only calibration ``02242025``, default calibration, is ever read this way.
    """
    if cal_date != PUBLISHED_2D_DATE or which_cal != DEFAULT_WHICH_CAL:
        return False
    return any(root.glob(_published_2d_file("M_*")))


def _find_cal_folder(
    cal_matrices_dir: str | pathlib.Path, cal_date: str, which_cal: str
) -> tuple[pathlib.Path, bool]:
    """Return ``(folder, is_published_2d)`` for one calibration.

    An ``Output_<date>_<whichCal>`` folder is used if there is one.  Otherwise,
    for the published 2D calibration only, ``cal_matrices_dir`` itself is used
    if it holds the published files.  Otherwise ``FileNotFoundError``.
    """
    _check_date(cal_date)
    root = pathlib.Path(cal_matrices_dir)
    if (root / f"Output_{cal_date}_{which_cal}").is_dir():
        return cal_output_dir(root, cal_date, which_cal), False
    if _is_published_2d_dir(root, cal_date, which_cal):
        return root, True
    return cal_output_dir(root, cal_date, which_cal), False  # raises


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

    Reads ``<name>_DELL_<date>.csv`` from the folder for ``cal_date``.  For
    calibration ``02242025`` it also reads the published 2D data set's folder
    (see the module docstring); the names to ask for are the same.
    """
    out_dir, published = _find_cal_folder(cal_matrices_dir, cal_date, which_cal)
    ours, published_observer = _PUBLISHED_2D_OBSERVER
    if published:
        if published_observer in name:
            raise FileNotFoundError(
                f"Ask for {name.replace(published_observer, ours)}, not {name}: "
                f"{published_observer} is the published data set's name for the "
                "CIE physiological observer."
            )
        path = out_dir / _published_2d_file(name)
    else:
        path = out_dir / f"{name}_{MONITOR}_{_file_tag(cal_date, which_cal)}.csv"
    if not path.is_file():
        found = sorted(
            p.name.split(f"_{MONITOR}_")[0].replace(published_observer, ours)
            if published
            else p.name.split(f"_{MONITOR}_")[0]
            for p in out_dir.glob("M_*.csv")
        )
        where = " (published 2D data set)" if published else ""
        raise FileNotFoundError(
            f"No file {path.name} in {out_dir}{where}.\n"
            f"Matrices there: {', '.join(found)}."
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

    The published 2D data set's file (calibration ``02242025``) does not store
    the sampling; it is 380 nm in 2 nm steps, 201 samples, and is filled in.
    """
    out_dir, published = _find_cal_folder(cal_matrices_dir, cal_date, which_cal)
    path = out_dir / f"B_monitor_{MONITOR.lower()}_{_file_tag(cal_date, which_cal)}.mat"
    if not path.is_file():
        raise FileNotFoundError(f"No file {path.name} in {out_dir}.")
    contents = scipy.io.loadmat(str(path))
    b_monitor = np.asarray(contents["B_monitor"], dtype=float)
    if "Scolor" in contents:
        s_color = np.asarray(contents["Scolor"], dtype=float).ravel()
    elif published:
        s_color = np.array(_PUBLISHED_2D_S_COLOR)
        if b_monitor.shape[0] != int(s_color[2]):
            raise ValueError(
                f"{path} has {b_monitor.shape[0]} wavelength samples; the published "
                f"2D primaries file should have {int(s_color[2])}."
            )
    else:
        raise KeyError(f"{path} has no Scolor (wavelength sampling) variable.")
    return b_monitor, s_color
