"""Hauptschleife für den Pi, getestet gegen die Simulation (Software-in-the-Loop) und mit Attrappen."""

import csv
import math
from pathlib import Path

import numpy as np
import pytest

import controller
import servo_comp
import gait
import policy
from imu import G
from kinematics import LEGS, body_ik

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ROOT / "model" / "policies"
LEVEL = ((0.0, 0.0, 0.0), (0.0, 0.0, G))   # Drehrate, Beschleunigung: steht gerade und ruhig


class FakeHardware:
    """Merkt sich, was gesendet wird. Lagesensor: fest vorgegeben oder kaputt."""

    def __init__(self, imu=LEVEL, broken=False) -> None:
        self.imu, self.broken = imu, broken
        self.sent: list[np.ndarray] = []
        self.relaxed = False

    def read_imu(self):
        if self.broken:
            raise OSError("I2C antwortet nicht")
        return self.imu

    def send(self, angles, dt) -> None:
        self.sent.append(policy.joint_array(angles))

    def relax(self) -> None:
        self.relaxed = True


def trot_angles(steps: int, speed: float = 150.0) -> list[np.ndarray]:
    m = policy.ResidualMode()
    m.set_command(speed, 0.0)
    return [policy.joint_array(m.act(np.zeros(12), controller.PERIOD)) for _ in range(steps)]


def tilted(degrees: float):
    a = math.radians(degrees)
    return (0.0, 0.0, 0.0), (G * math.sin(a), 0.0, G * math.cos(a))


# ---------------------------------------------------------------------------
# Ablauf eines Takts
# ---------------------------------------------------------------------------

def test_without_network_the_controller_trots():
    hw = FakeHardware()
    c = controller.Controller(hw, compensation=False)
    c.set_command(150.0, 0.0)
    for _ in range(60):
        c.step()
    assert np.allclose(hw.sent, trot_angles(60))


def test_k_zero_means_the_network_has_no_say():
    for mode in (policy.ResidualMode(), policy.FullMode()):
        hw = FakeHardware()
        c = controller.Controller(hw, network=lambda obs: np.ones(12), mode=mode, k=0.0, compensation=False)
        c.set_command(150.0, 0.0)
        for _ in range(60):
            c.step()
        assert np.allclose(hw.sent, trot_angles(60)), mode.name


def test_k_one_lets_the_network_steer():
    hw = FakeHardware()
    c = controller.Controller(hw, network=lambda obs: np.ones(12), mode=policy.ResidualMode(), k=1.0)
    c.set_command(150.0, 0.0)
    for _ in range(60):
        c.step()
    assert not np.allclose(hw.sent[-1], trot_angles(60)[-1])


def test_stage_2_blends_from_the_trot_into_the_network():
    def run(k):
        hw = FakeHardware()
        c = controller.Controller(hw, network=lambda obs: np.full(12, 0.5), mode=policy.FullMode(), k=k, compensation=False)
        c.set_command(150.0, 0.0)
        for _ in range(60):
            c.step()
        return hw.sent[-1]
    trot, half, net = run(0.0), run(0.5), run(1.0)
    assert half == pytest.approx((trot + net) / 2)


def test_k_is_limited_to_zero_to_one():
    c = controller.Controller(FakeHardware(), k=3.0)
    assert c.k == 1.0
    c.k = -1.0
    assert c.k == 0.0


# ---------------------------------------------------------------------------
# Sicherheit
# ---------------------------------------------------------------------------

def test_invalid_network_output_falls_back_to_the_trot():
    hw = FakeHardware()
    c = controller.Controller(hw, network=lambda obs: np.full(12, np.nan), mode=policy.FullMode(), k=1.0, compensation=False)
    c.set_command(150.0, 0.0)
    cycle = c.step()
    assert "netz_ungueltig" in cycle.flags and cycle.k == 0.0
    assert np.allclose(hw.sent[0], trot_angles(1)[0])


def test_tipping_over_relaxes_the_servos_and_stops():
    hw = FakeHardware(imu=tilted(35.0))
    c = controller.Controller(hw)
    cycle = c.step()
    assert cycle.state == "umgefallen" and hw.relaxed and hw.sent == []
    c.step()
    assert hw.sent == []  # bleibt aus


def test_slight_tilt_is_fine():
    hw = FakeHardware(imu=tilted(20.0))
    assert controller.Controller(hw).step().state == "laeuft" and not hw.relaxed


def test_missing_imu_trots_on_without_network_then_stands_still():
    hw = FakeHardware(broken=True)
    c = controller.Controller(hw, network=lambda obs: np.ones(12), mode=policy.ResidualMode(), k=1.0)
    c.set_command(150.0, 0.0)
    first = c.step()
    assert "imu_fehler" in first.flags and first.k == 0.0
    for _ in range(controller.IMU_LIMIT):
        cycle = c.step()
    assert "anhalten" in cycle.flags or c.mode.target_speed == 0.0
    assert c.mode.target_speed == 0.0 and c.mode.target_yaw_rate == 0.0


def test_late_loop_runs_this_cycle_without_network():
    c = controller.Controller(FakeHardware(), network=lambda obs: np.ones(12), mode=policy.ResidualMode(), k=1.0)
    assert c.step(late=1.0).k == 1.0
    cycle = c.step(late=controller.LATE_LIMIT + 1)
    assert "zu_spaet" in cycle.flags and cycle.k == 0.0


# ---------------------------------------------------------------------------
# Aufstehen, Hinlegen, Protokoll
# ---------------------------------------------------------------------------

def test_standing_up_starts_exactly_in_the_lying_pose_and_ends_standing():
    hw = FakeHardware()
    c = controller.Controller(hw, compensation=False)
    c.hold(gait.LIE, 0.1)
    c.stand_up(1.0)
    lie = policy.joint_array(body_ik(gait.LIE.feet, gait.LIE.body))
    assert np.allclose(hw.sent[0], lie)
    assert np.allclose(hw.sent[-1], policy.STAND_ANGLES)
    steps = np.abs(np.diff(np.array(hw.sent), axis=0)).max()
    assert steps < 8.0  # nie mehr als 8° pro Takt


def test_lying_down_ends_relaxed():
    hw = FakeHardware()
    c = controller.Controller(hw, compensation=False)
    c.set_command(150.0, 0.0)
    for _ in range(30):
        c.step()
    c.lie_down(1.0)
    lie = policy.joint_array(body_ik(gait.LIE.feet, gait.LIE.body))
    assert np.allclose(hw.sent[-1], lie) and hw.relaxed and c.state == "aus"


def test_every_cycle_is_logged(tmp_path):
    log = tmp_path / "lauf.csv"
    c = controller.Controller(FakeHardware(), log=log)
    c.set_command(100.0, 0.0)
    for _ in range(10):
        c.step()
    c.close()
    rows = list(csv.DictReader(log.open(encoding="utf-8")))
    assert len(rows) == 10
    assert float(rows[-1]["tempo"]) > 0 and rows[-1]["zustand"] == "laeuft"
    assert {"zeit", "k", "oben_z", "netz_0", "FL_upper", "hinweise"} <= set(rows[0])


# ---------------------------------------------------------------------------
# Echtzeit-Schleife
# ---------------------------------------------------------------------------

class FakeClock:
    def __init__(self, work: float = 0.0) -> None:
        self.now, self.work = 0.0, work

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_realtime_loop_runs_fifty_cycles_per_second():
    clock = FakeClock()
    c = controller.Controller(FakeHardware())
    cycles = controller.run(c, 2.0, clock=clock, sleep=clock.sleep)
    assert cycles == 100


def test_realtime_loop_notices_when_it_is_late():
    clock = FakeClock()
    hw = FakeHardware()
    c = controller.Controller(hw)
    original = c.step
    lates = []

    def slow_step(dt=controller.PERIOD, late=0.0):
        lates.append(late)
        if len(lates) == 5:
            clock.now += 0.11  # ein Takt hängt 110 ms
        return original(dt, late)
    c.step = slow_step
    controller.run(c, 0.4, clock=clock, sleep=clock.sleep)
    assert max(lates) >= 4.0


# ---------------------------------------------------------------------------
# Steuern mit dem Gamecontroller
# ---------------------------------------------------------------------------

class FakePad:
    """Liefert der Reihe nach vorgegebene Zustände, danach None (Controller weg)."""

    def __init__(self, states) -> None:
        self.states = list(states)

    def read(self):
        return self.states.pop(0) if self.states else None


def pressed(*buttons, forward=0.0, turn=0.0):
    from gamepad import PadState
    return PadState(forward=forward, turn=turn, buttons=frozenset(buttons))


def drive(c, states, seconds=5.0):
    clock = FakeClock()
    return controller.drive(c, FakePad(states), seconds, clock=clock, sleep=clock.sleep)


def test_gamepad_sticks_steer_the_trot():
    c = controller.Controller(FakeHardware())
    drive(c, [pressed(forward=1.0, turn=1.0)] * 50 + [pressed("ende")])
    assert c.mode.target_speed == pytest.approx(policy.MAX_SPEED)
    assert c.mode.target_yaw_rate == pytest.approx(-policy.MAX_YAW_RATE)
    assert c.mode.speed > 100.0                     # wird weich angefahren, nach 1 s schon schnell
    assert c.state == "laeuft"


def test_start_button_ends_the_loop():
    c = controller.Controller(FakeHardware())
    cycles = drive(c, [pressed(forward=1.0)] * 20 + [pressed("ende")])
    assert cycles == 21


def test_emergency_stop_relaxes_the_servos_at_once():
    hw = FakeHardware()
    c = controller.Controller(hw)
    cycles = drive(c, [pressed(forward=1.0)] * 10 + [pressed("not_aus")] + [pressed(forward=1.0)] * 10)
    assert hw.relaxed and c.state == "aus"
    assert cycles == 11
    assert len(hw.sent) == 10                       # nach dem Not-Aus geht nichts mehr an die Servos
    c.lie_down()                                    # läuft am Ende immer (finally in main)
    assert len(hw.sent) == 10                       # ... und darf die Servos nicht wieder einschalten


def test_lost_gamepad_stops_walking_but_keeps_standing():
    hw = FakeHardware()
    c = controller.Controller(hw)
    cycles = drive(c, [pressed(forward=1.0)] * 10, seconds=1.0)   # danach liefert der Controller nichts mehr
    assert cycles == 50
    assert c.mode.target_speed == 0.0 and c.mode.target_yaw_rate == 0.0
    assert not hw.relaxed and c.state == "laeuft"


def test_shoulder_buttons_change_the_net_share():
    c = controller.Controller(FakeHardware(), network=lambda obs: np.zeros(12), k=0.0)
    drive(c, [pressed("k_hoch"), pressed(), pressed("k_hoch"), pressed(), pressed("k_runter"), pressed("ende")])
    assert c.k == pytest.approx(0.25)
    drive(c, [pressed("k_hoch"), pressed()] * 6 + [pressed("ende")])
    assert c.k == 1.0                               # nie über 1


class ShowingPad(FakePad):
    def __init__(self, states) -> None:
        super().__init__(states)
        self.shown: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)


def test_gamepad_window_shows_what_arrives():
    pad = ShowingPad([pressed(forward=0.5)] * 30 + [pressed("ende")])
    clock = FakeClock()
    controller.drive(controller.Controller(FakeHardware()), pad, 5.0, clock=clock, sleep=clock.sleep)
    assert any("vor +0.50" in text and "Tempo 82 mm/s" in text for text in pad.shown)   # 0,5 -> 82 mm/s
    assert len(pad.shown) < 10                      # nur ab und zu neu zeichnen, nicht jeden Takt


def test_command_line_steers_the_simulation_with_the_gamepad(monkeypatch, capsys):
    import re
    import gamepad
    states = [pressed(forward=1.0)] * 100 + [pressed("ende")]   # 2 s vorwärts (in Echtzeit), dann Ende
    monkeypatch.setattr(gamepad, "PygamePad", lambda: FakePad(states))
    assert controller.main(["--pad"]) == 0
    out = capsys.readouterr().out
    assert "Kreis" in out                            # Belegung wird angezeigt
    assert float(re.search(r"Strecke (-?\d+) mm", out).group(1)) > 100


def test_command_line_without_gamepad_says_what_is_missing(monkeypatch, capsys):
    import gamepad

    def missing():
        raise RuntimeError("Kein Controller gefunden. Mit USB anstecken oder per Bluetooth koppeln.")
    monkeypatch.setattr(gamepad, "PygamePad", missing)
    assert controller.main(["--pad"]) == 2
    assert "Kein Controller" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Software-in-the-Loop: dieselbe Schleife gegen MuJoCo
# ---------------------------------------------------------------------------

def test_trot_walks_in_the_simulation():
    hw = controller.SimHardware()
    c = controller.Controller(hw)
    c.set_command(150.0, 0.0)
    for _ in range(250):
        cycle = c.step()
    torso = hw.sim.torso()
    assert cycle.state == "laeuft"
    assert torso.x > 0.75 * 150.0 * 5.0 and abs(torso.roll) < 10 and abs(torso.pitch) < 10


def test_simulation_keeps_the_physics_in_step_with_the_trot_after_a_hiccup():
    # Der Trab rechnet immer mit 20 ms pro Takt. Hängt ein Takt (gemessen 100 ms), darf die Physik trotzdem
    # nur 20 ms weiter, sonst bekommen die Beine Sprünge (am PC: Nova läuft holprig).
    hw = controller.SimHardware()
    start = hw.sim.data.time
    hw.send(policy.joint_dict(policy.STAND_ANGLES), 0.1)
    assert hw.sim.data.time - start == pytest.approx(controller.PERIOD)


class FakeViewer:
    def __init__(self, clock, hang_at: int, hang: float) -> None:
        self.clock, self.hang_at, self.hang, self.synced = clock, hang_at, hang, 0

    def is_running(self) -> bool:
        return True

    def sync(self) -> None:
        self.synced += 1
        if self.synced == self.hang_at:
            self.clock[0] += self.hang              # Fenster hängt beim Zeichnen

    def close(self) -> None:
        self.closed = True


def test_closing_the_controller_closes_the_simulation_window():
    # Am Laptop (Ubuntu) gab es nach jedem Lauf mit --view einen Speicherzugriffsfehler: Das Programm endete,
    # während das MuJoCo-Fenster noch offen war.
    hw = controller.SimHardware()
    viewer = FakeViewer([0.0], hang_at=0, hang=0.0)
    hw.viewer = viewer
    c = controller.Controller(hw)
    c.close()
    assert getattr(viewer, "closed", False)
    assert hw.viewer is None
    c.close()                                       # zweimal schließen schadet nicht


def test_simulation_window_does_not_pile_up_delays(monkeypatch):
    # Am PC wurde es mit der Zeit immer langsamer: Nach einem Hänger wartete jeder folgende Takt genauso lang.
    now = [0.0]
    waits = []
    monkeypatch.setattr(controller.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(controller.time, "sleep", lambda s: (waits.append(s), now.__setitem__(0, now[0] + s)))
    hw = controller.SimHardware()
    hw.viewer = FakeViewer(now, hang_at=2, hang=0.2)
    angles = policy.joint_dict(policy.STAND_ANGLES)
    last = now[0]
    for _ in range(5):                              # wie run(): dt = gemessene Zeit seit dem letzten Takt
        dt = now[0] - last if now[0] > last else controller.PERIOD
        last = now[0]
        hw.send(angles, dt)
    assert max(waits, default=0.0) <= controller.PERIOD + 1e-9


def test_standing_up_from_the_floor_in_the_simulation():
    hw = controller.SimHardware(start=gait.LIE)
    c = controller.Controller(hw)
    c.hold(gait.LIE, 0.5)
    c.stand_up(2.0)
    c.hold(gait.STAND, 1.0)
    assert hw.sim.torso().z == pytest.approx(gait.STAND.body.height, abs=20.0)


def test_strong_push_in_the_simulation_relaxes_the_servos():
    hw = controller.SimHardware()
    c = controller.Controller(hw)
    c.set_command(150.0, 0.0)
    for i in range(200):
        if i == 50:
            hw.sim.push((0.0, 60.0, 0.0), 0.3)
        cycle = c.step()
        if cycle.state != "laeuft":
            break
    assert cycle.state == "umgefallen" and hw.relaxed


def trained_networks() -> list[Path]:
    """Fertige Netze in model/policies (nach jeder Änderung der Beinlängen neu trainieren)."""
    return sorted(POLICIES.glob("*.onnx")) if POLICIES.exists() else []


@pytest.mark.parametrize("path", trained_networks() or [None], ids=lambda p: p.stem if p else "keins")
def test_trained_networks_walk_through_the_pi_loop(path):
    pytest.importorskip("onnxruntime")
    if path is None:
        pytest.skip("Noch kein Netz für die aktuellen Beinlängen in model/policies (neu trainieren)")
    net = policy.OnnxNetwork(path)
    hw = controller.SimHardware()
    c = controller.Controller(hw, network=net, k=1.0)
    c.hold(gait.STAND, 0.5)
    c.set_command(150.0, 0.0)
    for _ in range(500):
        cycle = c.step()
    assert cycle.state == "laeuft" and not cycle.flags
    assert hw.sim.torso().x > 0.85 * 150.0 * 10.0


def test_pi_loop_walks_like_the_training_environment():
    """Gleicher Code in Sim und Pi: Schleife und Trainingsumgebung kommen gleich weit.

    Das Test-Netz hängt von allen Eingängen ab: Bauen Schleife und Umgebung die
    Beobachtung verschieden, laufen sie verschieden.
    """
    import randomization as rnd
    from nova_env import NovaEnv
    weights = np.random.default_rng(0).normal(0.0, 0.05, (34, 12))  # lenkt deutlich (ca. 23° gedreht)

    def net(obs):
        return np.tanh(np.asarray(obs) @ weights)
    env = NovaEnv(mode="residual", randomize=False, pushes=False)
    obs, _ = env.reset(seed=0, options={"randomization": rnd.Randomization(), "command": (150.0, 0.0)})
    for _ in range(250):
        obs, *_ = env.step(net(obs))
    hw = controller.SimHardware()
    c = controller.Controller(hw, network=net, k=1.0)
    c.hold(gait.STAND, 0.5)
    c.set_command(150.0, 0.0)
    for _ in range(250):
        c.step()
    a, b = env.sim.torso(), hw.sim.torso()
    assert b.x == pytest.approx(a.x, rel=0.03)
    assert b.yaw == pytest.approx(a.yaw, abs=2.0)


# ---------------------------------------------------------------------------
# Echte Hardware (mit Attrappen) und Kommandozeile
# ---------------------------------------------------------------------------

def test_pi_hardware_turns_joint_angles_into_servo_angles():
    import servos
    from test_mpu6050 import IDEAL, FakeBus
    import mpu6050
    hw = controller.PiHardware(servos=servos.Servos(), imu=mpu6050.Mpu6050(bus=FakeBus(), accel_correction=IDEAL))
    angles = policy.joint_dict(policy.STAND_ANGLES)
    hw.send(angles, controller.PERIOD)
    for name, kin in zip(servos.JOINT_ORDER, policy.STAND_ANGLES):
        joint = servos.JOINTS[name]
        expected = servos.Servos.clamp(name, servos.to_servo_angle(name, kin))
        got = hw.servos._servo[joint.channel].angle
        assert got == pytest.approx(180.0 - expected if joint.inverted else expected)
    gyro, accel = hw.read_imu()
    assert accel[2] == pytest.approx(G, abs=1e-3)


def test_real_servos_only_with_hardware_flag(monkeypatch, capsys):
    monkeypatch.setattr(controller, "SIM_MODE", False)
    assert controller.main(["--seconds", "1"]) == 2
    assert "--hardware" in capsys.readouterr().out


def test_command_line_runs_in_the_simulation(tmp_path, capsys):
    log = tmp_path / "lauf.csv"
    assert controller.main(["--seconds", "2", "--speed", "100", "--log", str(log)]) == 0
    out = capsys.readouterr().out
    assert "Strecke" in out and log.exists()


def test_simulation_has_settled_before_the_first_imu_reading():
    for pose in (gait.LIE, gait.STAND):
        c = controller.Controller(controller.SimHardware(start=pose))
        c.hold(pose, controller.PERIOD)
        assert c.tilt < 3.0, pose


def test_pi_hardware_measures_the_gyro_zero_point_at_start(monkeypatch):
    import servos
    import mpu6050
    calls = []

    class FakeSensor:
        def calibrate(self):
            calls.append("calibrate")
    monkeypatch.setattr(mpu6050, "Mpu6050", FakeSensor)
    controller.PiHardware(servos=servos.Servos())
    assert calls == ["calibrate"]


def test_dry_run_measures_the_computing_time(capsys, tmp_path):
    pytest.importorskip("onnxruntime")
    from test_policy import write_linear_network
    path = tmp_path / "netz.onnx"
    write_linear_network(path, np.zeros((34, 12)), np.zeros(12), policy.settings(policy.FullMode()))
    code = controller.main(["--dry", "--seconds", "0.5", "--policy", str(path), "--k", "1"])
    out = capsys.readouterr().out
    assert code == 0 and "Rechenzeit" in out and "zu spät" in out


def test_realtime_loop_can_report_computing_times():
    clock = FakeClock()
    timings: list[float] = []
    controller.run(controller.Controller(FakeHardware()), 0.2, clock=clock, sleep=clock.sleep, timings=timings)
    assert len(timings) == 10


def test_without_onnxruntime_the_program_says_which_file_to_use(monkeypatch, capsys):
    import sys
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert controller.main(["--policy", str(POLICIES / "nova_full_v2.onnx"), "--seconds", "1"]) == 2
    assert "checkpoints/full-ppo-v2/0-critic-aufwaermen.zip" in capsys.readouterr().out


@pytest.mark.parametrize("kind, offsets, deadband", [
    ("kalibrierung", True, 0.0), ("spiel", False, 2.0), ("beides", True, 2.0)])
def test_simulation_can_have_the_errors_of_a_real_dog(kind, offsets, deadband):
    import sim
    hw = controller.SimHardware(errors=kind)
    assert np.any(hw.sim.params.offsets != 0) == offsets
    assert np.degrees(hw.sim.params.deadband) == pytest.approx(deadband if deadband else np.degrees(sim.SERVO_DEADBAND))


def test_command_line_option_for_errors(capsys):
    assert controller.main(["--fehler", "--speed", "150", "--seconds", "2"]) == 0
    assert "Kalibrierfehler" in capsys.readouterr().out


def test_errors_only_in_the_simulation(monkeypatch, capsys):
    monkeypatch.setattr(controller, "SIM_MODE", False)
    assert controller.main(["--fehler", "--hardware"]) == 2
    assert "Simulation" in capsys.readouterr().out


class OpenWindow:
    def is_running(self) -> bool:
        return True

    def sync(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_after_a_run_with_window_the_program_ends_at_once(monkeypatch, capsys):
    # Ubuntu (Mesa): Beim Aufräumen der Grafik nach Programmende stürzt libEGL_mesa ab (Speicherzugriffsfehler),
    # obwohl der Lauf fertig ist. Deshalb nach einem Lauf mit Fenster sofort beenden, ohne dieses Aufräumen.
    exits = []
    monkeypatch.setattr(controller.os, "_exit", lambda code: exits.append(code))

    class SimWithFakeWindow(controller.SimHardware):
        def __init__(self, start=gait.STAND, view=False, errors=None) -> None:
            super().__init__(start=start, view=False, errors=errors)
            if view:
                self.viewer = OpenWindow()
    monkeypatch.setattr(controller, "SimHardware", SimWithFakeWindow)
    controller.main(["--view", "--speed", "100", "--seconds", "0.5"])
    assert exits == [0]
    assert "Strecke" in capsys.readouterr().out          # das Ergebnis steht vorher noch da


def test_without_window_the_program_ends_normally(monkeypatch, capsys):
    exits = []
    monkeypatch.setattr(controller.os, "_exit", lambda code: exits.append(code))
    assert controller.main(["--speed", "100", "--seconds", "0.5"]) == 0
    assert exits == []


def test_with_compensation_the_servos_get_more_than_the_wanted_angles():
    """Ausgleich (servo_comp.py): Die Servos bekommen Sollwinkel + Durchhängen (+ Vorsteuerung), gemerkt wird der Sollwinkel."""
    hw = FakeHardware()
    c = controller.Controller(hw)
    stand = policy.joint_array(body_ik(gait.STAND.feet, gait.STAND.body))
    assert c.hold(gait.STAND, 0.1)
    sent = hw.sent[-1]
    assert np.max(np.abs(sent - stand)) > 1.0                    # bei Kp 8 hängen Schulter und Knie spürbar durch
    assert sent == pytest.approx(stand + servo_comp.ServoCompensation().sag(stand, LEGS))
    assert c._last == pytest.approx(stand)


def test_controller_takes_the_compensation_of_the_network_and_warns_for_old_ones(capsys):
    class Net:
        def __init__(self, settings):
            self.settings = settings

        def __call__(self, obs):
            return np.zeros(12)

    new = policy.settings(policy.ResidualMode())
    new["servo_comp"] = servo_comp.settings(servo_comp.ServoCompensation(lead=0.05))
    c = controller.Controller(FakeHardware(), network=Net(new))
    assert c.compensation.lead == 0.05
    assert "Achtung" not in capsys.readouterr().out
    controller.Controller(FakeHardware(), network=Net(policy.settings(policy.ResidualMode())))
    assert "vor dem 7.12.2026" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# I2C-Störungen (Servostrom stört den Bus, gemessen am Prüfstand 2.12.2026)
# ---------------------------------------------------------------------------

class FlakyHardware(FakeHardware):
    """Wie FakeHardware, aber das Senden an die Servos scheitert in den angegebenen Aufrufen (I2C-Fehler)."""

    def __init__(self, fail_at=()) -> None:
        super().__init__()
        self.fail_at, self.calls = set(fail_at), 0

    def send(self, angles, dt) -> None:
        self.calls += 1
        if self.calls in self.fail_at:
            raise OSError("I2C: Gerät antwortet nicht")
        super().send(angles, dt)


def test_a_failed_servo_command_is_skipped_and_the_walk_goes_on():
    hw = FlakyHardware(fail_at={3, 4})
    c = controller.Controller(hw, compensation=False)
    c.set_command(150.0, 0.0)
    flags = [c.step().flags for _ in range(6)]
    assert "servo_fehler" in flags[2] and "servo_fehler" in flags[3]
    assert "servo_fehler" not in flags[4]
    assert c.state == "laeuft" and not hw.relaxed
    assert len(hw.sent) == 4


def test_servos_go_limp_when_the_bus_stays_broken():
    hw = FlakyHardware(fail_at=range(1, 1000))
    c = controller.Controller(hw, compensation=False)
    cycles = [c.step() for _ in range(controller.SERVO_LIMIT + 5)]
    assert all(cy.state == "laeuft" for cy in cycles[:controller.SERVO_LIMIT - 1])
    assert cycles[controller.SERVO_LIMIT - 1].state == "aus"
    assert "servos_aus" in cycles[controller.SERVO_LIMIT - 1].flags
    assert hw.relaxed and c.state == "aus"


def test_standing_up_stops_when_the_servos_cannot_be_reached():
    hw = FlakyHardware(fail_at=range(1, 1000))
    c = controller.Controller(hw, compensation=False)
    assert not c.stand_up(seconds=2.0)
    assert c.state == "aus" and hw.relaxed
    assert hw.calls == controller.SERVO_LIMIT


def test_servo_errors_are_written_to_the_log(tmp_path):
    log = tmp_path / "lauf.csv"
    c = controller.Controller(FlakyHardware(fail_at={2}), compensation=False, log=log)
    for _ in range(3):
        c.step()
    c.close()
    rows = list(csv.reader(log.open(encoding="utf-8")))
    assert rows[2][-1] == "servo_fehler" and rows[3][-1] == ""


class BrokenServos:
    """Servos hinter einem gestörten Bus: set_joint scheitert ab dem n-ten Aufruf, relax die ersten paar Male."""

    def __init__(self, fail_from=None, relax_failures=0) -> None:
        self.fail_from, self.relax_failures = fail_from, relax_failures
        self.joints, self.relax_calls = [], 0

    def set_joint(self, name, angle):
        if self.fail_from is not None and len(self.joints) + 1 >= self.fail_from:
            raise OSError("I2C")
        self.joints.append(name)
        return angle

    def relax(self):
        self.relax_calls += 1
        if self.relax_calls <= self.relax_failures:
            raise OSError("I2C")


def test_pi_hardware_gives_up_a_cycle_at_the_first_bus_error():
    """Mit hängendem Bus kostet jeder Versuch bis zum Timeout: nicht alle 12 Servos nacheinander probieren."""
    from test_mpu6050 import IDEAL, FakeBus
    import mpu6050
    servos = BrokenServos(fail_from=4)
    hw = controller.PiHardware(servos=servos, imu=mpu6050.Mpu6050(bus=FakeBus(), accel_correction=IDEAL))
    with pytest.raises(OSError):
        hw.send(policy.joint_dict(policy.STAND_ANGLES), controller.PERIOD)
    assert len(servos.joints) == 3


def test_pi_hardware_tries_several_times_to_relax(capsys):
    from test_mpu6050 import IDEAL, FakeBus
    import mpu6050
    imu = mpu6050.Mpu6050(bus=FakeBus(), accel_correction=IDEAL)
    servos = BrokenServos(relax_failures=2)
    controller.PiHardware(servos=servos, imu=imu).relax(sleep=lambda s: None)
    assert servos.relax_calls == 3 and "LiPo" not in capsys.readouterr().out
    servos = BrokenServos(relax_failures=99)
    controller.PiHardware(servos=servos, imu=imu).relax(sleep=lambda s: None)
    assert servos.relax_calls == controller.RELAX_TRIES and "LiPo abstecken" in capsys.readouterr().out


def test_pi_hardware_shortens_the_bus_timeout(monkeypatch):
    import fcntl
    import mpu6050
    calls = []
    monkeypatch.setattr(fcntl, "ioctl", lambda fd, request, value: calls.append((fd, request, value)))

    class Bus:
        fd = 7

    class Sensor:
        bus = Bus()

        def calibrate(self):
            calls.append("calibrate")
    monkeypatch.setattr(mpu6050, "Mpu6050", Sensor)
    hw = controller.PiHardware(servos=BrokenServos())
    assert calls == [(7, 0x0702, 5), "calibrate"]       # 50 ms (Einheit 10 ms), vor dem Nullpunkt-Abgleich
    assert hw.bus_timeout


def test_bus_timeout_without_a_real_bus_is_skipped():
    import mpu6050
    assert mpu6050.set_i2c_timeout(None) is False
    assert mpu6050.set_i2c_timeout(object()) is False
