"""Data loading and the tidy in-memory dataset used by ``infer.py``.

The rest of the package works with a single normalized representation
(:class:`Dataset`): a long-format observations table plus the
:class:`~lipiddeconv.spec.LipidSpec` for every lipid mentioned in it. Two
loaders translate the LC/MS export formats used by this group into that
representation.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from lipiddeconv.spec import LipidSpec

OBS_COLUMNS = ("lipid_id", "sample_id", "mass", "value")


@dataclass
class Dataset:
    """A fittable dataset: one or more lipids observed across one or more samples.

    Parameters
    ----------
    specs:
        ``lipid_id -> LipidSpec`` for every lipid that appears in ``observations``.
    observations:
        Long format, one row per (lipid, sample, mass channel):
        ``lipid_id, sample_id, mass, value`` required;
        ``sigma`` (measurement uncertainty) and ``replicate`` (raw replicate id,
        needed by ``infer.bootstrap_fit``) optional. ``value`` is expected to
        already sum to ~1 within each (lipid_id, sample_id) group -- natural
        isotopologue fractions, already corrected for natural abundance.
    """

    specs: dict[str, LipidSpec]
    observations: pd.DataFrame

    def validate(self) -> None:
        missing_cols = set(OBS_COLUMNS) - set(self.observations.columns)
        if missing_cols:
            raise ValueError(f"observations is missing required columns: {sorted(missing_cols)}")

        obs_lipids = set(self.observations["lipid_id"].unique())
        missing_specs = obs_lipids - set(self.specs.keys())
        if missing_specs:
            raise ValueError(f"observations reference lipids with no LipidSpec: {sorted(missing_specs)}")

        for (lipid, sample), grp in self.observations.groupby(["lipid_id", "sample_id"]):
            spec = self.specs[lipid]
            max_mass = grp["mass"].max()
            if max_mass > spec.total_carbons:
                raise ValueError(
                    f"'{lipid}' (sample '{sample}') has an observed mass channel M+{max_mass} "
                    f"beyond its {spec.total_carbons}-carbon spec"
                )

        # Sum-to-1 is checked per (lipid, sample[, replicate]): a 'replicate'
        # column means raw per-replicate rows share one (lipid, sample), so it
        # must be part of the grouping or separate replicates' mole fractions
        # get pooled together and would never look normalized.
        for key, grp in self.observations.groupby(_group_keys(self.observations)):
            total = grp["value"].sum()
            if not np.isclose(total, 1.0, atol=0.02):
                warnings.warn(
                    f"{dict(zip(_group_keys(self.observations), key))}: mole fractions sum to "
                    f"{total:.4f}, not 1 -- check normalization",
                    stacklevel=2,
                )


def _group_keys(df: pd.DataFrame) -> list[str]:
    """(lipid_id, sample_id[, replicate]) -- the unit that one MID's worth of
    ``value`` should sum to 1 over. A ``replicate`` column, when present, holds
    raw per-replicate rows (multiple rows per mass channel sharing one
    lipid_id/sample_id), so it must be included or normalization and the
    sum-to-1 check would pool separate replicate measurements together."""
    keys = ["lipid_id", "sample_id"]
    if "replicate" in df.columns:
        keys.append("replicate")
    return keys


def _normalize_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Renormalize ``value`` to sum to 1 within each group (see :func:`_group_keys`)."""
    df = df.copy()
    keys = _group_keys(df)
    totals = df.groupby(keys)["value"].transform("sum")
    bad = totals <= 0
    if bad.any():
        bad_keys = sorted(set(map(tuple, df.loc[bad, keys].values.tolist())))
        raise ValueError(f"zero or negative total intensity for groups: {bad_keys}")
    df["value"] = df["value"] / totals
    return df


def load_long_format(
    df: pd.DataFrame,
    specs: dict[str, LipidSpec],
    *,
    lipid_col: str = "Compound",
    mass_col: str = "C_Label",
    value_col: str = "value",
    sample_cols: tuple[str, ...] = ("Strain", "Condition", "Time Point"),
    replicate_col: str | None = "Replicate",
    normalize: bool = True,
) -> Dataset:
    """Load the long-format schema used in this group's DNL notebooks.

    Expects columns like ``Compound | C_Label | value | Strain | Replicate |
    Time Point | Condition`` (see ``2025_yeast_DNL_longformat_2.xlsx``).
    ``sample_id`` is built by joining ``sample_cols``; rows sharing a
    ``sample_id`` share one fitted acetyl-CoA pool.
    """
    missing = {lipid_col, mass_col, value_col, *sample_cols} - set(df.columns)
    if missing:
        raise ValueError(f"input is missing expected columns: {sorted(missing)}")

    out = pd.DataFrame(
        {
            "lipid_id": df[lipid_col].astype(str),
            "mass": df[mass_col].apply(_parse_mass_label),
            "value": df[value_col].astype(float),
            "sample_id": df[list(sample_cols)].astype(str).agg("_".join, axis=1),
        }
    )
    if replicate_col is not None and replicate_col in df.columns:
        out["replicate"] = df[replicate_col].astype(str)

    if normalize:
        out = _normalize_groups(out)

    ds = Dataset(specs=specs, observations=out)
    ds.validate()
    return ds


def load_elmaven_wide(
    df: pd.DataFrame,
    specs: dict[str, LipidSpec],
    *,
    compound_col: str = "compound",
    isotope_col: str = "isotopeLabel",
    sample_cols: list[str] | None = None,
    normalize: bool = True,
) -> Dataset:
    """Load an El-MAVEN wide export (one row per isotopologue, samples as columns).

    ``isotopeLabel`` is expected to be ``"C12 PARENT"`` (M+0) or
    ``"C13-label-<n>"`` (M+n). Every column not in
    ``{compound_col, isotope_col}`` and not recognized metadata is treated
    as a sample intensity column unless ``sample_cols`` is given explicitly.
    """
    known_metadata = {
        "label", "metaGroupId", "groupId", "goodPeakCount", "medMz", "medRt",
        "maxQuality", "adductName", isotope_col, compound_col, "compoundId",
        "formula", "expectedRtDiff", "ppmDiff", "parent",
    }
    if sample_cols is None:
        sample_cols = [c for c in df.columns if c not in known_metadata]
    missing = {compound_col, isotope_col, *sample_cols} - set(df.columns)
    if missing:
        raise ValueError(f"input is missing expected columns: {sorted(missing)}")

    long = df.melt(
        id_vars=[compound_col, isotope_col],
        value_vars=sample_cols,
        var_name="sample_id",
        value_name="value",
    )
    out = pd.DataFrame(
        {
            "lipid_id": long[compound_col].astype(str),
            "mass": long[isotope_col].apply(_parse_isotope_label),
            "value": long["value"].astype(float),
            "sample_id": long["sample_id"].astype(str),
        }
    )

    if normalize:
        out = _normalize_groups(out)

    ds = Dataset(specs=specs, observations=out)
    ds.validate()
    return ds


def load_wide_isotopologue(
    df: pd.DataFrame,
    specs: dict[str, LipidSpec],
    *,
    compound_col: str = "Metabolite",
    isotope_col: str = "Isotopologue",
    sample_cols: list[str] | None = None,
    sample_pattern: str = r"^(?P<sample_id>.+)_(?P<replicate>\d+)$",
    sample_id_of: dict[str, str] | None = None,
    replicate_of: dict[str, str] | None = None,
    normalize: bool = True,
    drop_undetected: bool = False,
) -> Dataset:
    """Load a wide isotopologue export: one row per (compound, isotopologue),
    one column per replicate measurement.

    ``isotope_col`` is expected to be ``"Parent"`` (M+0) or ``"M+<n>"``.
    Sample columns are matched against ``sample_pattern``, which must expose
    named groups ``sample_id`` and ``replicate`` -- the default pattern
    splits a column like ``"POS_D_AC_1"`` into ``sample_id="POS_D_AC"`` and
    ``replicate="1"``, so repeated measurements of one condition share one
    fitted acetyl-CoA pool instead of becoming separate unreplicated
    samples. Unlike :func:`load_elmaven_wide`, every sample column must
    resolve to a ``(sample_id, replicate)`` pair -- there is no free-form
    metadata column allowlist.

    ``sample_id_of`` / ``replicate_of``:
        Optional explicit ``{raw column name: value}`` overrides, checked
        before ``sample_pattern`` for each sample column. Use this when the
        raw column-name text doesn't reliably encode the true
        (condition, replicate) identity -- e.g. inconsistent/mislabeled
        naming where the same biological condition's replicates don't share
        a common prefix -- and you have real experimental metadata (a
        sample sheet keyed by these same column names) to build the mapping
        from instead. A column missing from one of these dicts (or when the
        dict itself is omitted) falls back to ``sample_pattern`` for that
        value.

    ``drop_undetected``:
        A compound genuinely absent in a given (lipid, sample, replicate) --
        every mass channel reading 0 -- has nothing to normalize and would
        otherwise raise. If True, such groups are dropped (with a warning
        naming exactly which ones) before normalizing, instead of raising.
    """
    if sample_cols is None:
        sample_cols = [c for c in df.columns if c not in {compound_col, isotope_col}]
    missing = {compound_col, isotope_col, *sample_cols} - set(df.columns)
    if missing:
        raise ValueError(f"input is missing expected columns: {sorted(missing)}")

    resolved_sample_id: dict[str, str] = {}
    resolved_replicate: dict[str, str] = {}
    for col in sample_cols:
        sid = sample_id_of.get(col) if sample_id_of else None
        rep = replicate_of.get(col) if replicate_of else None
        if sid is None or rep is None:
            m = re.match(sample_pattern, col)
            if not m:
                raise ValueError(f"sample column '{col}' does not match sample_pattern '{sample_pattern}'")
            sid = sid if sid is not None else m.group("sample_id")
            rep = rep if rep is not None else m.group("replicate")
        resolved_sample_id[col] = sid
        resolved_replicate[col] = rep
    sample_id_of, replicate_of = resolved_sample_id, resolved_replicate

    long = df.melt(
        id_vars=[compound_col, isotope_col],
        value_vars=sample_cols,
        var_name="sample_col",
        value_name="value",
    )
    out = pd.DataFrame(
        {
            "lipid_id": long[compound_col].astype(str),
            "mass": long[isotope_col].apply(_parse_wide_mass_label),
            "value": long["value"].astype(float),
            "sample_id": long["sample_col"].map(sample_id_of),
            "replicate": long["sample_col"].map(replicate_of),
        }
    )

    if drop_undetected:
        keys = _group_keys(out)
        totals = out.groupby(keys)["value"].transform("sum")
        undetected = totals <= 0
        if undetected.any():
            dropped = sorted(set(map(tuple, out.loc[undetected, keys].values.tolist())))
            warnings.warn(
                f"dropping {len(dropped)} undetected (all-zero) group(s) ({keys}): {dropped}",
                stacklevel=2,
            )
        out = out.loc[~undetected].reset_index(drop=True)

    if normalize:
        out = _normalize_groups(out)

    ds = Dataset(specs=specs, observations=out)
    ds.validate()
    return ds


def _parse_mass_label(label: str) -> int:
    m = re.match(r"\s*M\s*\+\s*(\d+)\s*$", str(label))
    if not m:
        raise ValueError(f"could not parse mass label '{label}' (expected 'M+n')")
    return int(m.group(1))


def _parse_wide_mass_label(label: str) -> int:
    label = str(label).strip()
    if label.upper() == "PARENT":
        return 0
    return _parse_mass_label(label)


def _parse_isotope_label(label: str) -> int:
    label = str(label).strip()
    if label.upper() == "C12 PARENT":
        return 0
    m = re.match(r"C13-label-(\d+)", label)
    if not m:
        raise ValueError(f"could not parse isotopeLabel '{label}'")
    return int(m.group(1))
