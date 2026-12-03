"""
Servo-Schicht für Nova.

Alle Bewegungen (Gangmuster, inverse Kinematik, neuronales Netz) laufen über
`Servos.set_joint()` bzw. `Servos.set_all()`. Dort werden die Winkel IMMER auf
die Gelenkgrenzen begrenzt, bevor sie an die Hardware gehen.

Simulationsmodus (ohne Pi / ohne Servos): Umgebungsvariable NOVA_SIM=1 setzen,
z. B. am Pi oder unter Linux:
    NOVA_SIM=1 python3 src/servos.py

ACHTUNG: Noch nicht auf der echten Hardware getestet.
Die Grenzwerte und Nullpunkte unten sind Platzhalter und müssen für Nova
ausgemessen werden: mit src/calibrate.py am fertigen Hund. Liegt eine
calibration.json im Repo (oder unter NOVA_CALIBRATION), gelten ihre Werte.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Joint:
    channel: int            # Kanal am PCA9685 (0-15)
    min_angle: float        # untere Grenze in Grad (Servo-Winkel)
    max_angle: float        # obere Grenze in Grad (Servo-Winkel)
    neutral: float          # Servo-Winkel in der Grundstellung
    zero: float             # Servo-Winkel, bei dem der Kinematik-Winkel 0° ist (Kalibrierung)
    inverted: bool = False  # True, wenn der Servo spiegelverkehrt eingebaut ist


# Beine: FL = vorne links, FR = vorne rechts, RL = hinten links, RR = hinten rechts
# Gelenke: shoulder = seitlich, upper = Oberschenkel, lower = Unterschenkel
# Spalten: Kanal, untere Grenze, obere Grenze, Grundstellung, Nullpunkt
# PLATZHALTER-WERTE: unbedingt am echten Hund ausmessen!
# Die Nullpunkte sind so gewählt, dass die Grundstellung (90°) ungefähr die
# Stehpose aus gait.py ist: Bein senkrecht, Oberschenkel 50° nach hinten, Knie 90° gebeugt.
JOINTS: dict[str, Joint] = {
    "FL_shoulder": Joint(0,  60, 120, 90, 90),
    "FL_upper":    Joint(1,  30, 150, 90, 140),
    "FL_lower":    Joint(2,  30, 150, 90, 0),

    "FR_shoulder": Joint(3,  60, 120, 90, 90, inverted=True),
    "FR_upper":    Joint(4,  30, 150, 90, 140, inverted=True),
    "FR_lower":    Joint(5,  30, 150, 90, 0, inverted=True),

    "RL_shoulder": Joint(6,  60, 120, 90, 90),
    "RL_upper":    Joint(7,  30, 150, 90, 140),
    "RL_lower":    Joint(8,  30, 150, 90, 0),

    "RR_shoulder": Joint(9,  60, 120, 90, 90, inverted=True),
    "RR_upper":    Joint(10, 30, 150, 90, 140, inverted=True),
    "RR_lower":    Joint(11, 30, 150, 90, 0, inverted=True),
}


def load_calibration(path, joints: dict[str, Joint]) -> dict[str, Joint]:
    """Werte aus der Kalibrier-Datei (src/calibrate.py) über die Platzhalter legen. Kanäle bleiben."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    result = dict(joints)
    for name, v in data.get("joints", {}).items():
        if name not in result:
            raise ValueError(f"Kalibrierung: unbekanntes Gelenk {name!r}")
        joint = Joint(result[name].channel, float(v["min"]), float(v["max"]), float(v["neutral"]),
                      float(v["zero"]), bool(v["inverted"]))
        if not 0.0 <= joint.min_angle < joint.max_angle <= 180.0:
            raise ValueError(f"Kalibrierung {name}: Grenzen {joint.min_angle}..{joint.max_angle} passen nicht")
        if not joint.min_angle <= joint.neutral <= joint.max_angle:
            raise ValueError(f"Kalibrierung {name}: Grundstellung {joint.neutral} liegt außerhalb der Grenzen")
        result[name] = joint
    return result


CALIBRATION_FILE = Path(os.environ.get("NOVA_CALIBRATION", Path(__file__).resolve().parent.parent / "calibration.json"))
if CALIBRATION_FILE.exists():
    JOINTS = load_calibration(CALIBRATION_FILE, JOINTS)

# Reihenfolge, in der z. B. das neuronale Netz seine 12 Ausgaben liefert
JOINT_ORDER: list[str] = list(JOINTS.keys())

# Pulsbreiten der Servos in Mikrosekunden (laut Datenblatt eurer Servos anpassen)
MIN_PULSE_US = 500
MAX_PULSE_US = 2500
PWM_HZ = 50.0  # Standard von ServoKit
RAW_RANGE = (5.0, 175.0)  # Grad: weiter fährt set_raw() (nur Kalibrierung) nie, auch nicht aus Versehen

# Feinster Schritt, den der PCA9685 stellen kann: Er teilt eine PWM-Periode
# (20 ms) in 4096 Stufen, das sind 4,88 µs bzw. 0,44° pro Stufe.
ANGLE_STEP = 180.0 / ((MAX_PULSE_US - MIN_PULSE_US) * PWM_HZ * 4096 / 1e6)


# ---------------------------------------------------------------------------
# Kalibrierung: Kinematik-Winkel <-> Servo-Winkel
# ---------------------------------------------------------------------------
# Kinematik-Winkel kommen aus kinematics.py (0/0/0 = Bein senkrecht gestreckt).
# Servo-Winkel sind das, was der Servo bekommt (0..180°, Grundstellung 90°).
# Links und rechts rechnen gleich, die Spiegelung macht `inverted` erst ganz
# am Schluss in set_joint().

def to_servo_angle(name: str, kinematic: float) -> float:
    """Kinematik-Winkel (Grad) -> Servo-Winkel (Grad). Begrenzt NICHT, das macht Servos.clamp()."""
    return JOINTS[name].zero + kinematic


def to_kinematic_angle(name: str, servo: float) -> float:
    """Servo-Winkel (Grad) -> Kinematik-Winkel (Grad)."""
    return servo - JOINTS[name].zero


def kinematic_limits(name: str) -> tuple[float, float]:
    """Gelenkgrenzen als Kinematik-Winkel. Die Simulation übernimmt sie von hier."""
    joint = JOINTS[name]
    return to_kinematic_angle(name, joint.min_angle), to_kinematic_angle(name, joint.max_angle)


# ---------------------------------------------------------------------------
# Hardware bzw. Simulation
# ---------------------------------------------------------------------------

SIM_MODE = os.environ.get("NOVA_SIM") == "1"


class _FakeServo:
    """Ersatz für einen echten Servo: merkt sich den Winkel und gibt ihn aus."""

    def __init__(self, channel: int) -> None:
        self.channel = channel
        self._angle: float | None = None

    @property
    def angle(self) -> float | None:
        return self._angle

    @angle.setter
    def angle(self, value: float | None) -> None:
        self._angle = value
        if value is None:
            print(f"[SIM] Kanal {self.channel:2d}: aus")
        else:
            print(f"[SIM] Kanal {self.channel:2d}: {value:6.1f}°")


def _create_backend():
    if SIM_MODE:
        return [_FakeServo(ch) for ch in range(16)]

    # Nur am Pi nötig. Läuft über I2C (PCA9685), nicht über RPi.GPIO/pigpio.
    from adafruit_servokit import ServoKit

    kit = ServoKit(channels=16)
    # Alle 16 Kanäle, nicht nur die 12 Gelenke: set_raw() (Kalibrierung, servo_test.py) darf jeden Kanal nehmen,
    # sonst gälte dort der Bereich von ServoKit (750 bis 2250 µs) und die Grad stimmten nicht.
    for channel in range(16):
        kit.servo[channel].set_pulse_width_range(MIN_PULSE_US, MAX_PULSE_US)
    return kit.servo


# ---------------------------------------------------------------------------
# Öffentliche Schnittstelle
# ---------------------------------------------------------------------------

class Servos:
    def __init__(self) -> None:
        self._servo = _create_backend()

    @staticmethod
    def clamp(name: str, angle: float | None) -> float:
        """Begrenzt einen Winkel auf die Gelenkgrenzen. Ungültige Werte -> Grundstellung."""
        joint = JOINTS[name]
        if angle is None or not math.isfinite(angle):
            # z. B. NaN aus dem neuronalen Netz: lieber Grundstellung als Unsinn
            return joint.neutral
        return max(joint.min_angle, min(joint.max_angle, float(angle)))

    def set_joint(self, name: str, angle: float) -> float:
        """Setzt ein Gelenk. Gibt den tatsächlich gesetzten Winkel zurück."""
        joint = JOINTS[name]
        safe = self.clamp(name, angle)
        hw_angle = 180.0 - safe if joint.inverted else safe
        self._servo[joint.channel].angle = hw_angle
        return safe

    def set_all(self, angles: list[float]) -> list[float]:
        """Setzt alle 12 Gelenke in der Reihenfolge von JOINT_ORDER."""
        if len(angles) != len(JOINT_ORDER):
            raise ValueError(f"Erwarte {len(JOINT_ORDER)} Winkel, bekommen: {len(angles)}")
        return [self.set_joint(name, a) for name, a in zip(JOINT_ORDER, angles)]

    def neutral(self) -> None:
        """Fährt alle Gelenke in die Grundstellung."""
        for name, joint in JOINTS.items():
            self.set_joint(name, joint.neutral)

    def set_raw(self, channel: int, angle: float) -> float:
        """NUR für die Kalibrierung (src/calibrate.py): Kanal direkt auf einen Servo-Winkel, OHNE Gelenkgrenzen.

        Die Grenzen werden dabei ja erst gemessen. Begrenzt nur auf RAW_RANGE. Gibt den gesetzten Winkel zurück.
        """
        angle = max(RAW_RANGE[0], min(RAW_RANGE[1], float(angle)))
        self._servo[channel].angle = angle
        return angle

    def release(self, channel: int) -> None:
        """Einen Kanal kraftlos schalten (kein Signal mehr)."""
        self._servo[channel].angle = None

    def relax(self) -> None:
        """Schaltet das PWM-Signal ab, die Servos werden kraftlos."""
        for joint in JOINTS.values():
            self._servo[joint.channel].angle = None


if __name__ == "__main__":
    s = Servos()
    print("Grundstellung:")
    s.neutral()
    print("\nTest Begrenzung (200° und NaN):")
    print("FL_upper ->", s.set_joint("FL_upper", 200))
    print("FL_lower ->", s.set_joint("FL_lower", float("nan")))
    print("\nEntspannen:")
    s.relax()
