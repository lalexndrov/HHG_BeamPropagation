"""End-to-end runs built from configuration dictionaries."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from hgg_sim import build_simulation, load_config
from hgg_sim.cli import main as cli_main

BASE = {
    "time": {"omega": 0.057, "periods": 8, "points_per_period": 32},
    "geometry": {"type": "axisymmetric", "nr": 16, "dr": 1.6},
    "pulse": {"type": "trapezoidal", "intensity": 1e14, "ramp_periods": 2, "flat_periods": 2,
              "delay_periods": 1, "transverse_waist_cm": 0.004},
    "medium": {"type": "lewenstein"},
    "propagation": {"scheme": "adams_moulton2", "dz": 0.01, "n_steps": 6, "bootstrap_substeps": 3},
    "diagnostics": {"window_start_periods": 1, "window_periods": 4,
                    "harmonics": {"start": 1, "stop": 7, "step": 2}},
    "output": {"every": 2, "fields": ["E", "A", "ionization"]},
}


def make(tmp_path, **overrides):
    cfg = copy.deepcopy(BASE)
    for section, values in overrides.items():
        cfg[section] = {**cfg.get(section, {}), **values}
    cfg["output"]["directory"] = str(tmp_path)
    return cfg


def test_run_produces_outputs(tmp_path):
    sim = build_simulation(make(tmp_path))
    res = sim.run()
    assert res.z == pytest.approx(0.06)
    # history + 3 bootstrap sub-steps x 2 + 5 AM steps x 2
    assert res.rhs_calls == 1 + 6 + 10
    d = res.diagnostics
    n_records = 3 + 5
    assert d["z"].shape == (n_records,) and d["peak_intensity"].shape == (n_records, 16)
    assert d["harmonics"].shape == (n_records, 16, 4)
    assert d["final_ionization"].shape == (n_records, 16)
    assert np.all(np.isfinite(res.E))
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["medium"]["type"] == "lewenstein" and meta["geometry"]["nr"] == 16
    snaps = sorted((tmp_path / "snapshots").glob("*.npz"))
    assert len(snaps) == 1 + 3 + 3   # initial, bootstrap, steps 2/4/6
    with np.load(snaps[-1]) as s:
        assert float(s["z"]) == pytest.approx(0.06)
        assert set(s.files) >= {"E", "A", "ionization"}
        assert np.array_equal(s["E"], res.E)
    with np.load(tmp_path / "grid.npz") as g:
        assert g["radius"].shape == (16,)


def test_restart_is_bitwise_identical(tmp_path):
    full = build_simulation(make(tmp_path / "full")).run()
    build_simulation(make(tmp_path / "part", propagation={"n_steps": 4})).run()
    resumed = build_simulation(make(tmp_path / "part")).run(resume=True)
    assert np.array_equal(resumed.E, full.E)
    for k in full.diagnostics:
        assert np.array_equal(resumed.diagnostics[k], full.diagnostics[k]), k


def test_legacy_text_output(tmp_path):
    cfg = make(tmp_path, output={"format": "text", "fields": ["E"], "every": 3},
               medium={"type": "vacuum"})
    cfg["propagation"]["n_steps"] = 3
    build_simulation(cfg).run()
    e0 = np.loadtxt(tmp_path / "0.000000" / "E.dat")
    assert e0.shape == (8 * 32, 16)  # rows: time, columns: radius (as in output.cpp)
    assert (tmp_path / "0.030000" / "E.dat").exists()
    assert np.loadtxt(tmp_path / "Imax.dat").shape == (3 + 2, 16)
    assert np.loadtxt(tmp_path / "HH_specIntens.dat").shape == (3 + 2, 4)


@pytest.mark.parametrize("scheme", ["euler", "if_euler", "if_adams_moulton2"])
def test_other_schemes_run(tmp_path, scheme):
    res = build_simulation(make(tmp_path, propagation={"scheme": scheme, "n_steps": 3},
                                medium={"type": "plasma", "free_electrons": 0.1})).run()
    assert res.z == pytest.approx(0.03) and np.all(np.isfinite(res.E))


def test_cartesian_2d_front(tmp_path):
    cfg = make(tmp_path, geometry={"type": "cartesian", "shape": [8, 6], "spacing": [3.0, 3.0]},
               pulse={"transverse_waist_cm": [0.004, 0.002]})
    del cfg["geometry"]["nr"], cfg["geometry"]["dr"]
    cfg["propagation"]["n_steps"] = 2
    res = build_simulation(cfg).run()
    assert res.E.shape == (8, 6, 256)
    assert res.diagnostics["final_ionization"].shape[1:] == (48,)


def test_config_validation(tmp_path):
    with pytest.raises(ValueError, match="unknown config sections"):
        build_simulation({**make(tmp_path), "bogus": {}})
    with pytest.raises(KeyError, match="unknown medium"):
        build_simulation(make(tmp_path, medium={"type": "nope"}))
    with pytest.raises(TypeError):
        build_simulation(make(tmp_path, medium={"type": "plasma", "typo": 1}))
    with pytest.raises(ValueError, match="scheme"):
        build_simulation(make(tmp_path, propagation={"scheme": "rk4"}))


def test_density_profile_in_cm(tmp_path):
    cfg = make(tmp_path, medium={"type": "plasma", "density_profile": {"z_cm": [0.0, 1.0],
                                                                        "density": [0.0, 1.0]}})
    sim = build_simulation(cfg)
    zc = sim.units.z_from_cm(0.5)
    assert sim.rhs.density(zc) == pytest.approx(0.5)


@pytest.mark.parametrize("name", sorted(p.name for p in (Path(__file__).parents[1] / "configs").glob("*.toml")))
def test_shipped_configs_build(name):
    cfg = load_config(Path(__file__).parents[1] / "configs" / name)
    sim = build_simulation(cfg, executor="serial")  # nothing expensive happens before run()
    info = sim.describe()
    assert info["time"]["nt"] == sim.time.nt


def test_cli_info_and_list(capsys):
    cfg = Path(__file__).parents[1] / "configs" / "vacuum_axisymmetric.toml"
    assert cli_main(["list"]) == 0
    assert "tdse2d" in capsys.readouterr().out
    assert cli_main(["info", str(cfg)]) == 0
    assert json.loads(capsys.readouterr().out)["geometry"]["type"] == "axisymmetric"


def test_custom_medium_example(tmp_path, monkeypatch):
    import importlib.util
    path = Path(__file__).parents[1] / "examples" / "custom_medium.py"
    spec = importlib.util.spec_from_file_location("custom_medium_example", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = copy.deepcopy(mod.CONFIG)
    cfg["output"]["directory"] = str(tmp_path)
    res = build_simulation(cfg).run()
    h3 = res.diagnostics["harmonics"][:, :, 1].max(axis=1)
    assert h3[-1] > 10 * h3[0]  # third harmonic builds up along z
