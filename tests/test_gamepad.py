"""Steuerung mit einem Gamecontroller: Sticks -> Befehl für Tempo und Drehrate, Tasten -> Not-Aus, Ende, k."""

import pytest

import gamepad
from gamepad import PadState, Teleop
from policy import MAX_SPEED, MAX_YAW_RATE


def pad(forward=0.0, turn=0.0, *buttons) -> PadState:
    return PadState(forward=forward, turn=turn, buttons=frozenset(buttons))


def test_stick_forward_walks_at_full_speed():
    action = Teleop().update(pad(forward=1.0), now=0.0)
    assert action.speed == pytest.approx(MAX_SPEED)
    assert action.yaw_rate == 0.0


def test_small_stick_movements_are_ignored():
    action = Teleop().update(pad(forward=0.1, turn=-0.1), now=0.0)
    assert (action.speed, action.yaw_rate) == (0.0, 0.0)


def test_speed_grows_smoothly_past_the_dead_zone():
    teleop = Teleop()
    half = teleop.update(pad(forward=0.5 + gamepad.DEAD_ZONE / 2), now=0.0).speed
    assert 0.4 * MAX_SPEED < half < 0.7 * MAX_SPEED


def test_no_walking_backwards_because_the_net_never_learned_it():
    assert Teleop().update(pad(forward=-1.0), now=0.0).speed == 0.0


def test_stick_right_turns_right():
    # Drehrate + = links (wie im Trab), Stick nach rechts = rechts herum
    assert Teleop().update(pad(turn=1.0), now=0.0).yaw_rate == pytest.approx(-MAX_YAW_RATE)
    assert Teleop().update(pad(turn=-1.0), now=0.0).yaw_rate == pytest.approx(MAX_YAW_RATE)


def test_lost_controller_stops_walking():
    teleop = Teleop()
    assert teleop.update(pad(forward=1.0), now=0.0).speed > 0
    action = teleop.update(None, now=0.1)            # Controller weg (Akku leer, außer Reichweite)
    assert (action.speed, action.yaw_rate) == (0.0, 0.0)
    assert action.lost


def test_frozen_readings_stop_walking_after_the_timeout():
    teleop = Teleop()
    stuck = pad(forward=1.0)
    teleop.update(stuck, now=0.0)
    assert teleop.update(stuck, now=gamepad.TIMEOUT * 0.5, fresh=False).speed > 0
    action = teleop.update(stuck, now=gamepad.TIMEOUT * 1.5, fresh=False)
    assert action.speed == 0.0 and action.lost


def test_emergency_stop_button():
    action = Teleop().update(pad(0.0, 0.0, "not_aus"), now=0.0)
    assert action.emergency_stop
    assert (action.speed, action.yaw_rate) == (0.0, 0.0)


def test_start_button_ends_the_run():
    assert Teleop().update(pad(0.0, 0.0, "ende"), now=0.0).finish


def test_shoulder_buttons_change_the_net_share_once_per_press():
    teleop = Teleop()
    assert teleop.update(pad(0.0, 0.0, "k_hoch"), now=0.00).k_change == pytest.approx(gamepad.K_STEP)
    assert teleop.update(pad(0.0, 0.0, "k_hoch"), now=0.02).k_change == 0.0   # gedrückt halten zählt nicht
    assert teleop.update(pad(), now=0.04).k_change == 0.0
    assert teleop.update(pad(0.0, 0.0, "k_runter"), now=0.06).k_change == pytest.approx(-gamepad.K_STEP)


def test_reader_without_pygame_explains_what_to_install(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "pygame", None)
    with pytest.raises(RuntimeError, match="pygame-ce"):
        gamepad.PygamePad()


def test_diagnosis_line_shows_sticks_and_buttons():
    line = gamepad.describe(pad(0.5, -1.0, "not_aus", "k_hoch"))
    assert "vor +0.50" in line and "drehen -1.00" in line
    assert "k_hoch" in line and "not_aus" in line
    assert "Controller weg" in gamepad.describe(None)
