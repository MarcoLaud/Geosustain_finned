"""Check the Darcy and nominal-area heat-transfer conventions against hand calculations."""

import json

import pytest

from geosustain_finned.results import summarize


@pytest.fixture
def measurements(tmp_path):
    meta = {
        "solver": "pimpleFoam",
        "time_step": 1,
        "Pr": [20],
        "nominal_area": 4,
        "Dh": 1,
    }
    (tmp_path / "pipe.json").write_text(json.dumps(meta))
    (tmp_path / "log.pimpleFoam").write_text(
        "".join(
            f"Time = {t}\nPressure gradient source: uncorrected Ubar = 1, pressure gradient = {a}\n"
            for t, a in enumerate((0.2, 0.4, 0.6), start=1)
        )
    )
    for name, rows in {
        "bulkVelocity": ("(1 0 0)", "(2 0 0)", "(1 0 0)"),
        "wallHeat_20": ("(4 0 0)", "(8 0 0)", "(1 0 0)"),
        "bulkTemperature_20": ("0.5", "0.75", "0.5"),
    }.items():
        folder = tmp_path / "postProcessing" / name / "0"
        folder.mkdir(parents=True)
        (folder / "values.dat").write_text(
            "# Time value\n"
            + "".join(f"{t} {val}\n" for t, val in enumerate(rows, start=1))
        )
    return tmp_path


def test_mean_of_instantaneous_wall_and_pressure_measurements(measurements):
    stats = summarize(measurements, 1, 3)
    assert (stats["samples"], stats["first"], stats["last"]) == (2, 2, 3)
    assert stats["Darcy_f"] == pytest.approx((0.2 + 1.2) / 2)
    assert stats["Nu"]["20"] == pytest.approx((8 + 0.5) / 2)


def test_partial_history_cannot_be_reported_as_a_complete_window(measurements):
    with pytest.raises(ValueError, match="cover"):
        summarize(measurements, 0, 3.2)
