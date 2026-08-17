import pandas as pd
import pytest

from lipiddeconv.io import Dataset, load_elmaven_wide, load_long_format, load_wide_isotopologue
from lipiddeconv.spec import LipidSpec


def pc_spec():
    return LipidSpec(name="PC(16:0/16:0)", tails=[16, 16], head_carbons=8, head_class="PC")


def test_load_long_format_basic():
    df = pd.DataFrame(
        {
            "Compound": ["PC(16:0/16:0)"] * 3,
            "C_Label": ["M+0", "M+1", "M+2"],
            "value": [0.6, 0.1, 0.3],
            "Strain": ["Yl"] * 3,
            "Condition": ["N"] * 3,
            "Time Point": ["t1"] * 3,
            "Replicate": ["r1"] * 3,
        }
    )
    specs = {"PC(16:0/16:0)": pc_spec()}
    ds = load_long_format(df, specs)
    assert set(ds.observations.columns) >= {"lipid_id", "sample_id", "mass", "value", "replicate"}
    assert ds.observations["sample_id"].iloc[0] == "Yl_N_t1"
    assert ds.observations["mass"].tolist() == [0, 1, 2]
    assert abs(ds.observations["value"].sum() - 1.0) < 1e-9


def test_load_long_format_normalizes():
    # Raw (unnormalized) intensities should be rescaled to sum to 1 per group.
    df = pd.DataFrame(
        {
            "Compound": ["PC(16:0/16:0)"] * 3,
            "C_Label": ["M+0", "M+1", "M+2"],
            "value": [60.0, 10.0, 30.0],
            "Strain": ["Yl"] * 3,
            "Condition": ["N"] * 3,
            "Time Point": ["t1"] * 3,
        }
    )
    ds = load_long_format(df, {"PC(16:0/16:0)": pc_spec()}, replicate_col=None)
    assert abs(ds.observations["value"].sum() - 1.0) < 1e-9
    assert ds.observations["value"].tolist() == pytest.approx([0.6, 0.1, 0.3])


def test_load_long_format_missing_spec_raises():
    df = pd.DataFrame(
        {
            "Compound": ["Unknown(1:0)"],
            "C_Label": ["M+0"],
            "value": [1.0],
            "Strain": ["Yl"],
            "Condition": ["N"],
            "Time Point": ["t1"],
        }
    )
    with pytest.raises(ValueError, match="no LipidSpec"):
        load_long_format(df, {})


def test_load_long_format_missing_column_raises():
    df = pd.DataFrame({"Compound": ["PC(16:0/16:0)"], "value": [1.0]})
    with pytest.raises(ValueError, match="missing expected columns"):
        load_long_format(df, {"PC(16:0/16:0)": pc_spec()})


def test_load_elmaven_wide_basic():
    df = pd.DataFrame(
        {
            "compound": ["PC(16:0/16:0)"] * 3,
            "isotopeLabel": ["C12 PARENT", "C13-label-1", "C13-label-2"],
            "sample_A": [600.0, 100.0, 300.0],
            "sample_B": [500.0, 200.0, 300.0],
        }
    )
    ds = load_elmaven_wide(df, {"PC(16:0/16:0)": pc_spec()})
    assert set(ds.observations["sample_id"].unique()) == {"sample_A", "sample_B"}
    a = ds.observations[ds.observations["sample_id"] == "sample_A"].sort_values("mass")
    assert a["mass"].tolist() == [0, 1, 2]
    assert abs(a["value"].sum() - 1.0) < 1e-9


def test_dataset_validate_warns_on_bad_normalization():
    specs = {"PC(16:0/16:0)": pc_spec()}
    obs = pd.DataFrame(
        {"lipid_id": ["PC(16:0/16:0)"] * 2, "sample_id": ["s1"] * 2, "mass": [0, 1], "value": [0.5, 0.1]}
    )
    ds = Dataset(specs=specs, observations=obs)
    with pytest.warns(UserWarning, match="sum to"):
        ds.validate()


def test_load_long_format_normalizes_per_replicate_not_pooled():
    # Two replicates of the same (lipid, sample): each replicate's masses must
    # sum to 1 independently, not be pooled together across replicates.
    df = pd.DataFrame(
        {
            "Compound": ["PC(16:0/16:0)"] * 6,
            "C_Label": ["M+0", "M+1", "M+2"] * 2,
            "value": [60.0, 10.0, 30.0, 50.0, 20.0, 30.0],
            "Strain": ["Yl"] * 6,
            "Condition": ["N"] * 6,
            "Time Point": ["t1"] * 6,
            "Replicate": ["r1", "r1", "r1", "r2", "r2", "r2"],
        }
    )
    ds = load_long_format(df, {"PC(16:0/16:0)": pc_spec()})
    for rep in ("r1", "r2"):
        total = ds.observations.loc[ds.observations["replicate"] == rep, "value"].sum()
        assert abs(total - 1.0) < 1e-9
    r1 = ds.observations[ds.observations["replicate"] == "r1"].sort_values("mass")["value"].tolist()
    assert r1 == pytest.approx([0.6, 0.1, 0.3])


def test_dataset_validate_does_not_warn_with_replicate_rows():
    # Regression: previously the sum-to-1 check ignored 'replicate', so two
    # correctly-normalized replicates sharing a (lipid, sample) would sum to
    # ~2 and spuriously warn.
    specs = {"PC(16:0/16:0)": pc_spec()}
    obs = pd.DataFrame(
        {
            "lipid_id": ["PC(16:0/16:0)"] * 4,
            "sample_id": ["s1"] * 4,
            "mass": [0, 1, 0, 1],
            "value": [0.6, 0.4, 0.5, 0.5],
            "replicate": ["r1", "r1", "r2", "r2"],
        }
    )
    ds = Dataset(specs=specs, observations=obs)
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        ds.validate()  # must not raise/warn


def test_dataset_validate_rejects_mass_beyond_spec():
    specs = {"PC(16:0/16:0)": pc_spec()}
    obs = pd.DataFrame({"lipid_id": ["PC(16:0/16:0)"], "sample_id": ["s1"], "mass": [999], "value": [1.0]})
    ds = Dataset(specs=specs, observations=obs)
    with pytest.raises(ValueError, match="beyond its"):
        ds.validate()


def test_load_wide_isotopologue_basic():
    df = pd.DataFrame(
        {
            "Metabolite": ["PC(16:0/16:0)"] * 3,
            "Isotopologue": ["Parent", "M+1", "M+2"],
            "POS_D_AC_1": [600.0, 100.0, 300.0],
            "POS_D_AC_2": [500.0, 200.0, 300.0],
        }
    )
    ds = load_wide_isotopologue(df, {"PC(16:0/16:0)": pc_spec()})
    assert set(ds.observations["sample_id"].unique()) == {"POS_D_AC"}
    assert set(ds.observations["replicate"].unique()) == {"1", "2"}
    r1 = ds.observations[ds.observations["replicate"] == "1"].sort_values("mass")
    assert r1["mass"].tolist() == [0, 1, 2]
    assert abs(r1["value"].sum() - 1.0) < 1e-9


def test_load_wide_isotopologue_replicates_share_sample_id():
    # Regression: replicate columns for one condition must be one sample_id
    # with distinct 'replicate' values, not distinct unreplicated samples.
    df = pd.DataFrame(
        {
            "Metabolite": ["PC(16:0/16:0)"] * 2,
            "Isotopologue": ["Parent", "M+1"],
            "POS_D_AC_1": [80.0, 20.0],
            "POS_D_AC_2": [60.0, 40.0],
            "POS_ES_1": [90.0, 10.0],
        }
    )
    ds = load_wide_isotopologue(df, {"PC(16:0/16:0)": pc_spec()})
    assert set(ds.observations["sample_id"].unique()) == {"POS_D_AC", "POS_ES"}
    d_ac = ds.observations[ds.observations["sample_id"] == "POS_D_AC"]
    assert set(d_ac["replicate"].unique()) == {"1", "2"}


def test_load_wide_isotopologue_bad_sample_column_raises():
    df = pd.DataFrame(
        {
            "Metabolite": ["PC(16:0/16:0)"],
            "Isotopologue": ["Parent"],
            "no_trailing_digit": [1.0],
        }
    )
    with pytest.raises(ValueError, match="does not match sample_pattern"):
        load_wide_isotopologue(df, {"PC(16:0/16:0)": pc_spec()})


def test_load_wide_isotopologue_undetected_group_raises_by_default():
    df = pd.DataFrame(
        {
            "Metabolite": ["PC(16:0/16:0)"] * 2,
            "Isotopologue": ["Parent", "M+1"],
            "POS_D_AC_1": [0.0, 0.0],
        }
    )
    with pytest.raises(ValueError, match="zero or negative total intensity"):
        load_wide_isotopologue(df, {"PC(16:0/16:0)": pc_spec()})


def test_load_wide_isotopologue_drop_undetected():
    df = pd.DataFrame(
        {
            "Metabolite": ["PC(16:0/16:0)"] * 2,
            "Isotopologue": ["Parent", "M+1"],
            "POS_D_AC_1": [0.0, 0.0],
            "POS_ES_1": [80.0, 20.0],
        }
    )
    with pytest.warns(UserWarning, match="undetected"):
        ds = load_wide_isotopologue(df, {"PC(16:0/16:0)": pc_spec()}, drop_undetected=True)
    assert set(ds.observations["sample_id"].unique()) == {"POS_ES"}


def test_load_wide_isotopologue_sample_id_of_override():
    # Regression case matching a real mislabeled export: two columns for the
    # same true condition don't share a common prefix, so sample_pattern
    # alone would (wrongly) split them into separate unreplicated samples --
    # an explicit sample_id_of/replicate_of mapping (e.g. built from a real
    # metadata sheet) must override that per column.
    df = pd.DataFrame(
        {
            "Metabolite": ["PC(16:0/16:0)"] * 2,
            "Isotopologue": ["Parent", "M+1"],
            "POS_ES1_1": [80.0, 20.0],
            "POS_ES1_2": [70.0, 30.0],
            "POS_RDES1_1": [60.0, 40.0],  # true replicate 3 of the same condition
        }
    )
    sample_id_of = {"POS_ES1_1": "RDES_time24", "POS_ES1_2": "RDES_time24", "POS_RDES1_1": "RDES_time24"}
    replicate_of = {"POS_ES1_1": "1", "POS_ES1_2": "2", "POS_RDES1_1": "3"}
    ds = load_wide_isotopologue(
        df, {"PC(16:0/16:0)": pc_spec()}, sample_id_of=sample_id_of, replicate_of=replicate_of
    )
    assert set(ds.observations["sample_id"].unique()) == {"RDES_time24"}
    assert set(ds.observations["replicate"].unique()) == {"1", "2", "3"}


def test_load_wide_isotopologue_sample_id_of_falls_back_to_pattern_for_uncovered_columns():
    df = pd.DataFrame(
        {
            "Metabolite": ["PC(16:0/16:0)"] * 2,
            "Isotopologue": ["Parent", "M+1"],
            "POS_D_AC_1": [80.0, 20.0],  # covered by the override
            "POS_ES_1": [90.0, 10.0],  # not in the override -- falls back to sample_pattern
        }
    )
    ds = load_wide_isotopologue(
        df,
        {"PC(16:0/16:0)": pc_spec()},
        sample_id_of={"POS_D_AC_1": "DAOY_AbsoluteQuant"},
        replicate_of={"POS_D_AC_1": "1"},
    )
    assert set(ds.observations["sample_id"].unique()) == {"DAOY_AbsoluteQuant", "POS_ES"}


def test_load_wide_isotopologue_bad_isotope_label_raises():
    df = pd.DataFrame(
        {
            "Metabolite": ["PC(16:0/16:0)"],
            "Isotopologue": ["not_a_label"],
            "POS_D_AC_1": [1.0],
        }
    )
    with pytest.raises(ValueError, match="could not parse mass label"):
        load_wide_isotopologue(df, {"PC(16:0/16:0)": pc_spec()})
