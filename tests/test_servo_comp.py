"""Ausgleich für die echten Servos (servo_comp.py): Durchhängen und Vorsteuerung."""

import numpy as np
import pytest

import nova_model
import servo_comp
from gait import STAND, demo_frames
from kinematics import LEGS, body_ik
from policy import STAND_ANGLES, joint_array

pytest.importorskip("mujoco")
import sim  # noqa: E402


def test_stance_from_the_foot_heights():
    feet = dict(STAND.feet)
    assert servo_comp.stance_of(feet) == frozenset(LEGS)
    feet["FL"] = (feet["FL"][0], feet["FL"][1], 20.0)
    feet["RR"] = (feet["RR"][0], feet["RR"][1], 5.0)
    assert servo_comp.stance_of(feet) == frozenset({"FR", "RL"})


def test_holding_torques_have_the_sign_and_size_of_the_simulation():
    """Ein steifer Servo steht still: Die gerechneten Momente passen zu denen der Simulation (Vorzeichen, Größe)."""
    s = sim.NovaSim(params=sim.ServoParams(kp=300.0))
    angles = body_ik(STAND.feet, STAND.body)
    s.reset(angles, STAND.body.height)
    measured = np.zeros(12)
    for k in range(150):
        s.step(angles)
        if k >= 50:
            measured += np.array(s.torques()) / 100
    calc = servo_comp.holding_torques(joint_array(angles), LEGS)
    big = np.abs(measured) > 0.1                       # Schulter und Knie, der Oberschenkel trägt kaum
    assert np.all(np.sign(calc[big]) == np.sign(measured[big]))
    assert np.all((np.abs(calc[big]) > 0.9 * np.abs(measured[big])) & (np.abs(calc[big]) < 1.7 * np.abs(measured[big])))


def test_legs_in_the_air_carry_nothing():
    calc = servo_comp.holding_torques(STAND_ANGLES, {"FR", "RL"})
    assert np.all(calc[0:3] == 0) and np.all(calc[9:12] == 0)
    assert np.any(calc[3:6] != 0) and np.any(calc[6:9] != 0)
    assert np.all(servo_comp.holding_torques(STAND_ANGLES, set()) == 0)


def test_two_legs_carry_twice_as_much_as_four():
    four = servo_comp.holding_torques(STAND_ANGLES, LEGS)
    two = servo_comp.holding_torques(STAND_ANGLES, {"FR", "RL"})
    assert two[3:6] == pytest.approx(2 * four[3:6])


def test_sag_is_torque_over_kp():
    comp = servo_comp.ServoCompensation(kp=8.0)
    torques = servo_comp.holding_torques(STAND_ANGLES, LEGS)
    assert comp.sag(STAND_ANGLES, LEGS) == pytest.approx(np.degrees(torques / 8.0))
    assert np.max(np.abs(comp.sag(STAND_ANGLES, LEGS))) > 1.0      # bei Kp 8 deutlich mehr als 1°


def test_lead_adds_time_constant_times_speed():
    comp = servo_comp.ServoCompensation(lead=0.07, sag_gain=0.0)
    first = comp(STAND_ANGLES, LEGS, 0.02)
    assert first == pytest.approx(STAND_ANGLES)                        # erster Befehl: keine Vorsteuerung
    moved = STAND_ANGLES + 2.0                                         # 2° in 20 ms = 100 °/s
    assert comp(moved, LEGS, 0.02) == pytest.approx(moved + 0.07 * 100.0)
    assert comp(moved, LEGS, 0.02) == pytest.approx(moved)             # steht wieder: keine Vorsteuerung
    comp.reset()
    assert comp(moved + 5.0, LEGS, 0.02) == pytest.approx(moved + 5.0)


def test_without_sag_gain_and_lead_nothing_changes():
    comp = servo_comp.ServoCompensation(lead=0.0, sag_gain=0.0)
    for angles in (STAND_ANGLES, STAND_ANGLES + 7.0):
        assert comp(angles, LEGS, 0.02) == pytest.approx(angles)


def test_trot_with_the_measured_servos_needs_the_compensation():
    """Mit den gemessenen Servos (Kp 8, 250 °/s) läuft der klassische Ablauf nur mit Ausgleich (7.12.2026)."""
    assert nova_model.SERVO_KP == pytest.approx(8.0)
    frames = demo_frames(sim.CONTROL_HZ)

    def walked(compensate):
        commands = sim.frame_commands(frames, compensate)
        s = sim.NovaSim()
        s.reset(commands[0], frames[0].pose.body.height)
        for c in commands:
            s.step(c)
            assert s.torso().z > 60, "umgefallen"
        return s.torso().x / frames[-1].distance

    assert walked(True) > 0.85
    assert walked(False) < 0.5


def test_network_settings_carry_the_compensation():
    comp = servo_comp.ServoCompensation(kp=7.0, lead=0.05)
    found = {"mode": "full", "servo_comp": servo_comp.settings(comp)}
    again = servo_comp.from_settings(found)
    assert (again.kp, again.lead, again.sag_gain, again.mass) == (7.0, 0.05, comp.sag_gain, comp.mass)
    assert not servo_comp.is_old_network(found)


def test_networks_from_before_the_measurement_are_recognised():
    old = {"mode": "full", "version": 2}
    assert servo_comp.is_old_network(old)
    assert servo_comp.from_settings(old).kp == nova_model.SERVO_KP      # laufen mit dem Standard-Ausgleich
    assert not servo_comp.is_old_network(None)                           # ohne Netz (nur Trab) keine Warnung
