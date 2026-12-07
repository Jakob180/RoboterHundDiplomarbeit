"""
Ausgleich für die echten Servos, zwischen den gewünschten Gelenkwinkeln (Gang, Netz) und den Servos.

Die MS62 sind weicher und träger als im Datenblatt (gemessen am 2. und 7.12.2026, siehe CLAUDE.md):
Sie geben unter Last um Moment / Kp nach (Kp ca. 8 N·m/rad) und folgen einem Befehl erst mit ca.
0,09 s Verzögerung (Tiefpass, höchstens ca. 250 °/s). Ohne Ausgleich kommt der Trab in der Simulation
mit diesen Servos nur auf etwa die halbe Strecke. Zwei Teile:

1. Durchhängen: Die Standbeine tragen das Gewicht. Jedes Gelenk bekommt vorab so viel mehr Winkel, wie
   es unter dem erwarteten Moment nachgibt: Moment = −Jᵀ · F (J aus der Kinematik, F = Gewicht geteilt
   durch die Zahl der Standbeine, senkrecht zum Boden), Winkel = Moment / Kp.
2. Vorsteuerung: Befehl = Winkel + T · Winkelgeschwindigkeit. Der Servo verkleinert schnelle Bewegungen
   (er kommt nicht ganz hin, bevor der nächste Befehl da ist), die Vorsteuerung vergrößert sie vorab.
   Die Geschwindigkeit kommt aus dem letzten Schritt (am Pi ist der nächste Winkel noch nicht bekannt).

    comp = ServoCompensation()
    befehl = comp(winkel, standbeine, dt)      # winkel: 12 Werte in Grad (Reihenfolge JOINT_ORDER)

Gleicher Code in der Simulation, im Training und am Pi. Noch nicht auf der Hardware getestet.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from kinematics import LEGS, BodyPose, LegAngles, _is_right, _rotation, leg_fk
from nova_model import SERVO_KP, TOTAL_MASS

G = 9.81
# Vorsteuerung in s. Simulation mit dem gemessenen Servo (7.12.2026), Geschwindigkeit aus dem letzten Schritt:
# 0 ms → 50 %, 70 ms → 101 %, 90 ms → 118 % der Strecke; 70 ms passt zur gemessenen Verzögerung des Servos.
LEAD_TIME = 0.07
# Anteil des gerechneten Durchhängens, der ausgeglichen wird. Die Rechnung überschätzt das Moment um 20 bis
# 35 % (das Eigengewicht der Unterschenkel wirkt entgegen), trotzdem lief der Trab mit 1,0 am weitesten.
SAG_GAIN = 1.0
ALL_FEET = frozenset(LEGS)
STANCE_HEIGHT = 1.0  # mm: ein Fuß, der tiefer steht, trägt (Boden-Koordinaten, siehe stance_of)


def stance_of(feet: dict[str, tuple[float, float, float]]) -> frozenset[str]:
    """Welche Füße am Boden stehen, aus den Fußpunkten einer Pose (Boden-Koordinaten, z = Höhe)."""
    return frozenset(leg for leg in LEGS if feet[leg][2] < STANCE_HEIGHT)


def _jacobian(q: LegAngles, h: float = 0.01) -> np.ndarray:
    """Ableitung Fußpunkt (Bein-Koordinaten, m) nach den Gelenkwinkeln (rad), 3 × 3."""
    base = np.array(leg_fk(q))
    columns = []
    for i in range(3):
        moved = list(q)
        moved[i] += h
        columns.append((np.array(leg_fk(LegAngles(*moved))) - base) / h)
    return np.array(columns).T / 1000 * (180 / math.pi)


def holding_torques(angles: np.ndarray, stance: Iterable[str], body: BodyPose = BodyPose(0.0),
                    mass: float = TOTAL_MASS) -> np.ndarray:
    """Moment (N·m), das die 12 Servos halten müssen, damit die Standbeine das Gewicht tragen."""
    stance = [leg for leg in LEGS if leg in set(stance)]
    torques = np.zeros(3 * len(LEGS))
    if not stance:
        return torques
    rot = _rotation(body)          # Zeilen: Körper -> Boden; die senkrechte Kraft im Körper ist die 3. Zeile
    force = mass * G / len(stance) * np.array(rot[2])
    for i, leg in enumerate(LEGS):
        if leg not in stance:
            continue
        f = force.copy()
        if _is_right(leg):
            f[1] = -f[1]          # Bein-Koordinaten: y zeigt nach außen
        q = LegAngles(*angles[3 * i:3 * i + 3])
        torques[3 * i:3 * i + 3] = -_jacobian(q).T @ f
    return torques


OLD_NETWORK = ("Achtung: Dieses Netz wurde vor dem 7.12.2026 trainiert, mit dem alten Servo-Modell (Kp 30, 443 °/s) "
               "und ohne Ausgleich. Es läuft hier mit Ausgleich, passt aber nicht zu den echten Servos: neu trainieren (v4).")


def settings(comp: "ServoCompensation") -> dict:
    """Wie ein Netz trainiert wurde (kommt in seine settings.json, das Pi-Programm übernimmt es)."""
    return {"kp": comp.kp, "mass": comp.mass, "lead": comp.lead, "sag_gain": comp.sag_gain}


def from_settings(found: dict | None) -> "ServoCompensation":
    """Ausgleich so, wie das Netz trainiert wurde. Ältere Netze ohne Angabe: Standardwerte (siehe OLD_NETWORK)."""
    data = (found or {}).get("servo_comp")
    return ServoCompensation(**data) if isinstance(data, dict) else ServoCompensation()


def is_old_network(found: dict | None) -> bool:
    """True für Netze von vor dem 7.12.2026 (ohne Ausgleich, altes Servo-Modell trainiert)."""
    return found is not None and "servo_comp" not in found


class ServoCompensation:
    """Durchhang-Ausgleich und Vorsteuerung. Je Lauf ein Objekt, vor dem Start reset()."""

    def __init__(self, kp: float = SERVO_KP, mass: float = TOTAL_MASS, lead: float = LEAD_TIME,
                 sag_gain: float = SAG_GAIN) -> None:
        self.kp, self.mass, self.lead, self.sag_gain = kp, mass, lead, sag_gain
        self._previous: np.ndarray | None = None

    def reset(self) -> None:
        """Vergessen, was zuletzt geschickt wurde (der erste Befehl danach bekommt keine Vorsteuerung)."""
        self._previous = None

    def sag(self, angles, stance: Iterable[str], body: BodyPose = BodyPose(0.0)) -> np.ndarray:
        """Wie weit die Gelenke unter dem Gewicht nachgeben (Grad, mit Vorzeichen des Ausgleichs)."""
        return np.degrees(holding_torques(np.asarray(angles, dtype=float), stance, body, self.mass) / self.kp)

    def __call__(self, angles, stance: Iterable[str] = ALL_FEET, dt: float = 0.02,
                 body: BodyPose = BodyPose(0.0)) -> np.ndarray:
        """Gewünschte Winkel (Grad, JOINT_ORDER) -> Befehl an die Servos. dt: Zeit seit dem letzten Befehl."""
        q = np.asarray(angles, dtype=float) + self.sag_gain * self.sag(angles, stance, body)
        velocity = np.zeros_like(q) if self._previous is None or dt <= 0 else (q - self._previous) / dt
        self._previous = q
        return q + self.lead * velocity
