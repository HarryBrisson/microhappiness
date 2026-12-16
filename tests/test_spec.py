"""Acceptance: the spec records the calibration offset for each geography (plan.md §2.3)."""

from __future__ import annotations

import json

from microhappiness.publish import write_spec


def test_offsets_kept_per_geography(tmp_path):
    tract = {"happiness_index": 4.335, "pct_very_happy": 3.1}
    zcta = {"happiness_index": 4.375, "pct_very_happy": 3.2}
    common = dict(vintage="2022", model_key="m5", gss_years="1972-2024")
    write_spec(tmp_path, ["tract"], calibration=tract, **common)
    write_spec(tmp_path, ["zcta"], calibration=zcta, **common)
    spec = json.loads((tmp_path / "aggregation_spec.json").read_text())
    assert spec["calibration"]["offsets"] == {"tract": tract, "zcta": zcta}


def test_rerunning_one_geography_replaces_only_its_offsets(tmp_path):
    common = dict(vintage="2022", model_key="m5", gss_years="1972-2024")
    write_spec(tmp_path, ["tract"], calibration={"happiness_index": 1.0}, **common)
    write_spec(tmp_path, ["zcta"], calibration={"happiness_index": 2.0}, **common)
    write_spec(tmp_path, ["tract"], calibration={"happiness_index": 3.0}, **common)
    spec = json.loads((tmp_path / "aggregation_spec.json").read_text())
    assert spec["calibration"]["offsets"] == {"tract": {"happiness_index": 3.0},
                                              "zcta": {"happiness_index": 2.0}}


def test_old_flat_offsets_are_replaced(tmp_path):
    """A spec from before per-geography offsets ({metric: offset}) is replaced, not mixed in."""
    (tmp_path / "aggregation_spec.json").write_text(json.dumps(
        {"calibration": {"offsets": {"happiness_index": 9.9, "pct_very_happy": 9.9}}}))
    write_spec(tmp_path, ["tract"], calibration={"happiness_index": 1.0}, vintage="2022",
               model_key="m5", gss_years="1972-2024")
    spec = json.loads((tmp_path / "aggregation_spec.json").read_text())
    assert spec["calibration"]["offsets"] == {"tract": {"happiness_index": 1.0}}


def test_atus_ci_note_names_atus_not_gss(tmp_path):
    from microhappiness.publish import write_atus_spec

    write_atus_spec(tmp_path, ["tract"], vintage="2022", atus_years="2003-2023")
    note = json.loads((tmp_path / "aggregation_spec.json").read_text())["atus_outcomes"]["confidence_interval"]["note"]
    assert "ATUS" in note and "GSS" not in note and "PLACES" not in note


def test_debug_runs_default_away_from_national():
    from pathlib import Path

    from microhappiness.publish import default_out_dir

    assert default_out_dir("all", "tract") == Path("data/national")
    assert default_out_dir("17", "tract") == Path("data/states_17")
    assert default_out_dir("17,18", "tract") == Path("data/states_17_18")
    assert default_out_dir("17", "zcta") == Path("data/national")   # --states is tract only


def test_happiness_spec_states_what_its_intervals_and_m5_cover(tmp_path):
    """The happiness CI note describes the design-based fit and the level uncertainty calibration
    leaves in the bounds; the caveat names the M5 graft samples (plan.md §2.6)."""
    write_spec(tmp_path, ["tract"], vintage="2022", model_key="m5", gss_years="1972-2024")
    spec = json.loads((tmp_path / "aggregation_spec.json").read_text())
    note = spec["confidence_interval"]["note"]
    assert "cluster-robust" in note and "re-benchmarked" in note
    assert "employed" in spec["caveat"] and "1987" in spec["caveat"]
