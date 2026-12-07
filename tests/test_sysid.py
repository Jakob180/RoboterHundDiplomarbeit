"""Auswertung der Servo-Messung (sysid.py) mit einer künstlichen Messung, deren Werte bekannt sind."""

import json
import math
import random

import numpy as np
import pytest

pytest.importorskip("mujoco")  # run_servo nimmt das Servo-Modell aus sim.py

import servo_test  # noqa: E402
import sysid  # noqa: E402

TRUE = dict(kp=60.0, armature=0.003, speed=420.0, stall=2.59)
INTERNAL = 0.006   # s, Verzögerung im Servo selbst (ohne Warten auf den Puls)
GAIN = 0.97        # gedreht je befohlenem Grad
WRITE = 0.0006     # s, Dauer des I2C-Befehls


def synthetic(seed=0, inertia=0.0, stall=TRUE["stall"], axis=None, dt=0.0002) -> dict:
    """Aufnahme wie von servo_test.py: ein (fast stufenloser) Servo mit dem Modell aus sim.py, der Sensor
    verzögert, verrauscht und schief aufgeklebt."""
    rng = np.random.default_rng(seed)
    plan = servo_test.make_plan(random.Random(seed))
    end = plan[-1][0] + servo_test.HOLD[1]
    grid = np.arange(0.0, end, dt)
    target = np.zeros(len(grid))
    commands, dead = [], []
    for t0, angle in plan:
        applied = t0 + WRITE + INTERNAL + rng.uniform(0.0, 0.020)   # nächster Puls des PCA9685
        target[grid >= applied] = GAIN * (angle - servo_test.START)
        commands.append([t0, t0 + WRITE, angle])
        dead.append(applied - t0)
    theta = sysid.run_servo(np.radians(target), inertia, TRUE["kp"], TRUE["armature"],
                            math.radians(TRUE["speed"]), stall, dt=dt)
    # Wie im Modell: Im Schritt k (grid[k] bis grid[k] + dt) dreht das Gelenk mit festem Tempo auf theta[k]
    omega = np.degrees(np.diff(theta, prepend=0.0) / dt)
    t = np.arange(0.001, end, 0.00105)
    k = np.clip(np.searchsorted(grid + dt, t - servo_test.SENSOR_DELAY), 0, len(grid) - 1)
    rate = omega[k] + rng.normal(0.0, 0.3, len(t))
    if axis is None:
        axis = rng.normal(size=3)
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    bias = np.array([1.2, -0.4, 0.3])
    gyro = rate[:, None] * axis + bias + rng.normal(0.0, 0.2, (len(t), 3))
    return {
        "format": 1, "start_angle": servo_test.START, "commands": commands, "t": t.tolist(),
        "gyro": gyro.tolist(), "gyro_bias": bias.tolist(), "extra_inertia": inertia,
        "sensor_delay": servo_test.SENSOR_DELAY, "true_dead": dead,   # (nur für die Tests)
    }


DATA = synthetic()


@pytest.fixture(scope="module")
def measured():
    steps = sysid.steps_of(DATA)
    return steps, [sysid.measure(s) for s in steps]


def test_one_step_per_command(measured):
    steps, results = measured
    assert len(steps) == len(servo_test.SEQUENCE) * servo_test.REPEAT
    assert steps[0].size == 2.0 and steps[16].size == 45.0 and steps[17].size == -90.0


def test_dead_time_includes_waiting_for_the_next_pulse(measured):
    _, results = measured
    deads = np.array([r.dead for r in results if abs(r.size) >= 5])
    assert len(deads) == sum(1 for r in results if abs(r.size) >= 5)   # überall Bewegung erkannt
    shortest = WRITE + INTERNAL
    assert deads.mean() == pytest.approx(shortest + 0.010, abs=0.0025)
    assert deads.min() == pytest.approx(shortest, abs=0.003)
    assert deads.max() == pytest.approx(shortest + 0.020, abs=0.003)


def test_angle_scale_and_top_speed(measured):
    _, results = measured
    assert sysid.angle_gain(results) == pytest.approx(GAIN, abs=0.01)
    big = [r.peak for r in results if abs(r.size) >= 45]
    assert np.mean(big) == pytest.approx(TRUE["speed"], rel=0.06)
    small = [r for r in results if abs(r.size) == 10]
    assert all(r.overshoot > 5 for r in small)              # Kp 60 mit dieser Trägheit schwingt über
    assert all(r.settle is not None and r.settle < 0.3 for r in small)


def test_sensor_orientation_does_not_matter():
    a = [sysid.measure(s) for s in sysid.steps_of(synthetic(seed=1, axis=(0, 0, 1)))]
    b = [sysid.measure(s) for s in sysid.steps_of(synthetic(seed=1, axis=(0.3, -0.5, -0.8)))]
    assert sysid.angle_gain(a) == pytest.approx(sysid.angle_gain(b), abs=0.005)
    assert [round(r.final) for r in a] == [round(r.final) for r in b]


def test_fit_finds_the_servo_model(measured):
    steps, results = measured
    result = sysid.fit(steps, results)
    assert not result.stall_fitted
    assert result.kp == pytest.approx(TRUE["kp"], rel=0.15)
    assert result.armature == pytest.approx(TRUE["armature"], rel=0.2)
    assert math.degrees(result.max_speed) == pytest.approx(TRUE["speed"], rel=0.03)
    assert abs(result.shift) < 0.002
    # Totzeit für die Simulation: einen halben Physikschritt länger als beim stufenlosen Servo, weil die
    # Simulation in 2-ms-Schritten rechnet und dadurch um ca. DT/2 vorauseilt
    true_dead = np.array(DATA["true_dead"])[result.used]
    assert np.mean(result.onsets - true_dead) == pytest.approx(sysid.DT / 2, abs=0.0007)
    assert result.rms < 0.3
    lines = sysid.fit_report(result, results)
    assert any("SERVO_KP" in line for line in lines)


def test_fit_uses_the_time_step_of_the_simulation():
    assert f'timestep="{sysid.DT}"' in sysid.build_mjcf()


def test_measurement_with_load_also_finds_the_stall_torque():
    steps = sysid.steps_of(synthetic(seed=2, stall=2.3)) + sysid.steps_of(synthetic(seed=3, inertia=0.004, stall=2.3))
    results = [sysid.measure(s) for s in steps]
    result = sysid.fit(steps, results)
    assert result.stall_fitted
    assert result.stall == pytest.approx(2.3, rel=0.2)
    assert result.armature == pytest.approx(TRUE["armature"], rel=0.3)
    assert result.rms < 0.4


def test_command_line_report_and_picture(tmp_path, capsys):
    path = tmp_path / "messung.json"
    path.write_text(json.dumps(synthetic(seed=4)))
    picture = tmp_path / "sprung.png"
    assert sysid.main([str(path), "--bild", str(picture)]) == 0
    out = capsys.readouterr().out
    assert "Totzeit über alle Sprünge" in out and "Winkel-Maßstab" in out
    assert picture.stat().st_size > 10_000


def test_steps_with_gaps_and_the_step_after_them_are_left_out():
    data = synthetic(seed=6)
    t = np.array(data["t"])
    t0 = data["commands"][8][0]
    keep = (t < t0 + 0.2) | (t > t0 + 1.2)        # 1 s ohne Werte ab Mitte von Sprung 9 (wie am Pi)
    data["t"] = t[keep].tolist()
    data["gyro"] = np.array(data["gyro"])[keep].tolist()
    steps = sysid.steps_of(data)
    sizes_all = [s.size for s in sysid.steps_of(synthetic(seed=6))]
    lost = len(sizes_all) - len(steps)
    assert lost >= 2                                # der abgeschnittene und mindestens der danach
    results = [sysid.measure(s) for s in steps]
    assert sysid.angle_gain(results) == pytest.approx(GAIN, abs=0.01)


def synthetic_load(kp=10.0, radius=0.025, masses=(0, 500, 0, 1000, 0, 1500, 0), hold=9.0, seed=0) -> dict:
    """Last-Messung wie von servo_test.py last: je Abschnitt hängt ein Gewicht, nach dem Wechsel pendelt es."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, hold * len(masses), 0.006)
    angle = np.full(len(t), -3.0)                            # Horn nicht ganz waagrecht: egal
    for k, mass in enumerate(masses):
        sel = t >= k * hold
        bend = math.degrees(mass / 1000 * 9.81 * radius / kp)
        swing = 1.5 * np.exp(-(t[sel] - k * hold) / 0.6) * np.sin(2 * math.pi * 1.5 * (t[sel] - k * hold))
        angle[sel] = -3.0 - bend + (swing if k else 0.0)
    angle += rng.normal(0.0, 0.25, len(t))                   # Rauschen des Beschleunigungssensors
    a = np.radians(angle)
    accel = np.stack([9.81 * np.cos(a), 9.81 * np.sin(a), rng.normal(0.0, 0.05, len(t))], 1)
    return {"format": 1, "kind": "last", "t": t.tolist(), "accel": accel.tolist(), "radius": radius}


def test_load_measurement_finds_the_stiffness():
    masses = [0, 500, 0, 1000, 0, 1500, 0]
    t, angle = sysid.tilt_of(synthetic_load())
    found = sysid.plateaus(t, angle)
    assert len(found) == len(masses)
    kp, results = sysid.stiffness(found, masses, 0.025)
    assert kp == pytest.approx(10.0, rel=0.05)
    assert [round(r.deflection, 1) for r in results] == [0.7, 1.4, 2.1]


def test_load_with_wrong_number_of_masses_says_what_it_found():
    t, angle = sysid.tilt_of(synthetic_load())
    with pytest.raises(ValueError, match="7 ruhige Abschnitte"):
        sysid.stiffness(sysid.plateaus(t, angle), [0, 500, 0], 0.025)


def test_load_command_line(tmp_path, capsys):
    path = tmp_path / "last.json"
    path.write_text(json.dumps(synthetic_load(kp=30.0)))
    picture = tmp_path / "last.png"
    assert sysid.main(["--last", str(path), "--massen", "0", "500", "0", "1000", "0", "1500", "0",
                       "--bild", str(picture)]) == 0
    out = capsys.readouterr().out
    assert "Steifigkeit (alle zusammen): 3" in out          # ca. 30 N·m/rad
    assert picture.stat().st_size > 10_000


def test_one_bottle_supported_and_hanging_gives_the_stiffness():
    """Versuch vom 7.12.2026: eine Flasche abwechselnd gestützt (ohne Last) und hängend (mit Last)."""
    masses = [0, 932, 0, 932, 0, 932, 0, 932, 0]
    t, angle = sysid.tilt_of(synthetic_load(kp=6.0, radius=0.02, masses=masses))
    found = sysid.plateaus(t, angle)
    kp, bend, spread, unloaded, loaded = sysid.two_levels(found, 932, 0.02)
    assert len(unloaded) == 5 and len(loaded) == 4
    assert bend == pytest.approx(math.degrees(0.932 * 9.81 * 0.02 / 6.0), abs=0.05)
    assert kp == pytest.approx(6.0, rel=0.05)
