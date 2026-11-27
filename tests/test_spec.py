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
