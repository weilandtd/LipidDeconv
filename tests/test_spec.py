import pytest

from lipiddeconv.spec import LipidSpec, parse_lipid_name


def test_parse_per_sn_two_tails():
    spec = parse_lipid_name("PC(16:0/18:1)")
    assert spec.tails == [16, 18]
    assert spec.head_carbons == 5
    assert spec.head_class == "PC"
    assert spec.glycerol_carbons == 3


def test_parse_per_sn_three_tails():
    spec = parse_lipid_name("TG(16:0/18:1/18:2)")
    assert spec.tails == [16, 18, 18]
    assert spec.head_class == "TG"
    assert spec.head_carbons == 0
    assert spec.glycerol_carbons == 3


def test_parse_summed_composition_rejected():
    with pytest.raises(ValueError, match="summed"):
        parse_lipid_name("TG_NH4(52:2)")


def test_parse_sphingolipid_rejected():
    with pytest.raises(ValueError, match="[Ss]phingolipid"):
        parse_lipid_name("Ceramide(d18:1/24:0)")
    with pytest.raises(ValueError):
        parse_lipid_name("SM(d18:1/16:0)")


def test_parse_unknown_class_rejected():
    with pytest.raises(ValueError):
        parse_lipid_name("XX(16:0/18:1)")


def test_parse_unparseable_name_rejected():
    with pytest.raises(ValueError):
        parse_lipid_name("not a lipid name")


def test_lipid_spec_total_carbons():
    spec = LipidSpec(name="t", tails=[16, 18], head_carbons=8, head_class="PC")
    assert spec.total_carbons == 42


def test_lipid_spec_rejects_odd_tail():
    with pytest.raises(ValueError):
        LipidSpec(name="t", tails=[15], head_carbons=3, head_class="X")


def test_lipid_spec_rejects_zero_tail():
    with pytest.raises(ValueError):
        LipidSpec(name="t", tails=[0], head_carbons=3, head_class="X")


def test_lipid_spec_backbone_allows_odd_remainder():
    # 18-carbon sphingoid-base tail drawing 3 carbons intact from serine
    # leaves 15 (odd) acetyl-CoA-derived carbons -- must not raise, unlike
    # an ordinary tail (test_lipid_spec_rejects_odd_tail). head_carbons is
    # untouched by backbone -- no carbons are reassigned to it.
    spec = LipidSpec(name="t", tails=[18, 16], head_carbons=5, head_class="SM", backbone={0: 3})
    assert spec.backbone_for(0) == 3
    assert spec.backbone_for(1) == 0
    assert spec.head_carbons == 5
    assert spec.total_carbons == 39


def test_lipid_spec_rejects_out_of_range_backbone_index():
    with pytest.raises(ValueError):
        LipidSpec(name="t", tails=[18], head_carbons=5, head_class="X", backbone={1: 1})


def test_lipid_spec_rejects_backbone_not_less_than_tail():
    with pytest.raises(ValueError):
        LipidSpec(name="t", tails=[18], head_carbons=5, head_class="X", backbone={0: 18})


def test_lipid_spec_rejects_nonpositive_backbone():
    with pytest.raises(ValueError):
        LipidSpec(name="t", tails=[18], head_carbons=5, head_class="X", backbone={0: 0})


def test_lipid_spec_glycerol_carbons_defaults_zero():
    spec = LipidSpec(name="t", tails=[16, 18], head_carbons=8, head_class="PC")
    assert spec.glycerol_carbons == 0


def test_lipid_spec_total_carbons_includes_glycerol():
    # Same total (42) as the old lumped scheme (head_carbons=8, glycerol
    # folded in) -- glycerol_carbons just moves 3 of those carbons into
    # their own field, it doesn't change the molecule's total carbon count.
    spec = LipidSpec(name="t", tails=[16, 18], head_carbons=5, head_class="PC", glycerol_carbons=3)
    assert spec.total_carbons == 42


def test_lipid_spec_rejects_negative_glycerol_carbons():
    with pytest.raises(ValueError):
        LipidSpec(name="t", tails=[16, 18], head_carbons=5, head_class="PC", glycerol_carbons=-1)


# --- Desaturation flavors (unsat_weights) -----------------------------------


def test_lipid_spec_unsat_weights_for():
    spec = LipidSpec(
        name="t", tails=[16, 18], head_carbons=5, head_class="PC", unsat_weights={1: (0.2, 0.5, 0.3)}
    )
    assert spec.unsat_weights_for(1) == (0.2, 0.5, 0.3)
    assert spec.unsat_weights_for(0) is None


def test_lipid_spec_rejects_unsat_weights_below_min_carbons():
    with pytest.raises(ValueError, match="16"):
        LipidSpec(name="t", tails=[14, 18], head_carbons=5, head_class="PC", unsat_weights={0: (1.0, 0.0, 0.0)})


def test_lipid_spec_rejects_unsat_weights_not_summing_to_one():
    with pytest.raises(ValueError):
        LipidSpec(name="t", tails=[16, 18], head_carbons=5, head_class="PC", unsat_weights={0: (0.5, 0.5, 0.5)})


def test_lipid_spec_rejects_negative_unsat_weight():
    with pytest.raises(ValueError):
        LipidSpec(name="t", tails=[16, 18], head_carbons=5, head_class="PC", unsat_weights={0: (1.2, -0.2, 0.0)})


def test_lipid_spec_rejects_unsat_weights_wrong_length():
    with pytest.raises(ValueError):
        LipidSpec(name="t", tails=[16, 18], head_carbons=5, head_class="PC", unsat_weights={0: (1.0, 0.0)})


def test_lipid_spec_rejects_unsat_weights_combined_with_backbone():
    with pytest.raises(ValueError):
        LipidSpec(
            name="t",
            tails=[18, 16],
            head_carbons=5,
            head_class="SM",
            backbone={0: 3},
            unsat_weights={0: (1.0, 0.0, 0.0)},
        )
