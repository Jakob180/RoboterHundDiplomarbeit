"""
Servo-Messung auswerten (Plan Abschnitt 5.1, Systemidentifikation).

Liest die JSON-Dateien von src/servo_test.py (GY-521 auf dem Servohorn) und rechnet
je Sprung:
- Totzeit: vom Befehl bis zur ersten Bewegung. Sie schwankt, weil der PCA9685
  nur alle 20 ms einen Puls schickt und der Servo erst den nächsten sieht.
- Winkel-Maßstab: wie viel Grad sich das Horn je befohlenem Grad wirklich dreht.
- Höchsttempo (große Sprünge), Überschwingen und Einschwingzeit (bis auf 1°).

Mit --anpassen sucht es die Werte des Servo-Modells aus sim.py (SERVO_KP,
Trägheit JOINT_ARMATURE, SERVO_SPEED, mit einer Last-Messung auch SERVO_TORQUE),
mit denen das Modell die gemessenen Sprünge am genauesten nachfährt. Dafür
rechnet es ein einzelnes Gelenk mit genau dem Servo-Modell der Simulation
(servo_torque, 2-ms-Schritte wie MuJoCo). Braucht sim.py, also am Laptop/PC;
die Auswertung ohne --anpassen geht auch am Pi.

    python model/sysid.py ~/nova-servotest/<datei>.json [weitere.json] [--anpassen] [--bild sprung.png]
    python model/sysid.py --last ~/nova-servotest/<last>.json --massen 0 500 0 1000 0 [--radius 0.025]

--last wertet eine Messung mit Gewichten aus (servo_test.py last): Es sucht die
ruhigen Abschnitte, ordnet ihnen die Massen zu (in g, in derselben Reihenfolge,
0 = ohne Gewicht) und rechnet, wie weit das Horn je N·m nachgibt. Das ist die
Steifigkeit, also SERVO_KP der Simulation (dort Moment = Kp · Winkelfehler).

Ohne Last ist nur das Verhältnis Blockiermoment / Trägheit messbar, deshalb
bleibt SERVO_TORQUE dann beim Datenblatt-Wert. Mit einer zweiten Messung mit
bekanntem Gewicht am Horn (servo_test.py --masse/--radius) wird es mitbestimmt.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nova_model import (  # noqa: E402
    JOINT_ARMATURE, JOINT_DAMPING, SERVO_DEAD_TIME, SERVO_DEADBAND, SERVO_KP, SERVO_SPEED, SERVO_TORQUE,
    build_mjcf,
)

MIN_THRESHOLD = 10.0   # °/s: ab hier zählt das Horn als bewegt ...
NOISE_FACTOR = 5.0     # ... oder ab 5-mal dem Rauschen vor dem Befehl, wenn das mehr ist
PRE = 0.05             # s vor dem Befehl: daraus das Rauschen
FINAL = 0.1            # s am Ende jedes Sprungs: daraus der Endwinkel
MAX_GAP = 0.005        # s: Sprünge mit einer größeren Lücke in der Aufnahme (Bus hing) werden ausgelassen
SETTLE_BAND = 1.0      # °: eingeschwungen, wenn der Winkel so nah am Endwinkel bleibt
BIG = 45.0             # °: ab dieser Sprunggröße erreicht der Servo sein Höchsttempo
FIT_WINDOW = 0.35      # s nach dem Befehl, die beim Anpassen verglichen werden
# s, Physikschritt wie in nova_model.py (MuJoCo timestep). Mit genau diesem Schritt anpassen, weil sim.py das
# Servo-Moment einmal je Schritt rechnet: Gesucht sind die Werte, mit denen die Simulation den Servo nachmacht.
G = 9.81
SMOOTH = 0.5           # s, gleitender Mittelwert der Neigung (Rauschen des Beschleunigungssensors ca. 0,2°)
QUIET_WINDOW = 1.0     # s: ruhig, wenn die geglättete Neigung in diesem Fenster ...
QUIET_RANGE = 0.15     # ° ... höchstens so viel schwankt
SAME_LEVEL = 0.1       # °: kurz unterbrochene Abschnitte mit so wenig Unterschied gehören zusammen
PLATEAU_MIN = 2.0      # s: so lange muss ein ruhiger Abschnitt mindestens sein
DT = 0.002
MAX_SHIFT = 0.005      # s, so weit darf das Anpassen die erkannte erste Bewegung verschieben


@dataclass
class Step:
    size: float          # befohlener Sprung in ° (Servo-Winkel)
    t: np.ndarray        # s ab dem Befehl (Beginn des I2C-Schreibens)
    omega: np.ndarray    # °/s um die Drehachse, + = in Richtung größerer Servo-Winkel
    theta: np.ndarray    # ° Drehung ab dem Befehl
    inertia: float       # kg·m², Zusatzgewicht am Horn
    sensor_delay: float  # s, so viel später zeigt der Sensor die Bewegung


@dataclass
class StepResult:
    size: float
    dead: float | None   # s, Befehl bis erste Bewegung (Sensor-Verzögerung abgezogen)
    final: float         # ° gedreht
    peak: float          # °/s höchstes Tempo
    overshoot: float     # % über den Endwinkel hinaus
    settle: float | None  # s ab Befehl, bis der Winkel auf 1° genau bleibt


@dataclass
class Fit:
    kp: float            # N·m/rad
    armature: float      # kg·m²
    max_speed: float     # rad/s
    stall: float         # N·m
    stall_fitted: bool
    rms: float           # ° mittlere Abweichung Modell gegen Messung
    steps: int
    t: np.ndarray        # s ab der ersten Bewegung, Zeitachse der Kurven
    onsets: np.ndarray   # s, erste Bewegung je Sprung (ab Befehl), schon mit shift
    shift: float         # s, um so viel später lässt das Modell den Sprung beginnen als von measure() erkannt
                         # (enthält ca. DT/2: Die Simulation rechnet in Schritten und eilt dadurch etwas voraus)
    measured: np.ndarray  # ° (Zeit, Sprung)
    model: np.ndarray     # ° (Zeit, Sprung)
    used: list[int]       # welche Sprünge (Index in der Liste)


# ---------------------------------------------------------------------------
# Messung zerlegen
# ---------------------------------------------------------------------------

def load(path) -> dict:
    return json.loads(Path(path).read_text())


def axis_rate(gyro, bias) -> np.ndarray:
    """Drehrate um die Drehachse des Servos (°/s). Die Achse kommt aus den Daten, egal wie der Sensor klebt."""
    w = np.asarray(gyro, dtype=float) - np.asarray(bias, dtype=float)
    moving = w[np.linalg.norm(w, axis=1) > 30.0]
    _, _, vt = np.linalg.svd(moving if len(moving) >= 10 else w, full_matrices=False)
    return w @ vt[0]


def steps_of(data: dict) -> list[Step]:
    """Eine Aufnahme in einzelne Sprünge zerlegen (je Befehl ein Sprung bis zum nächsten Befehl).
    Sprünge mit Lücken in der Aufnahme (Lesefehler am I2C-Bus) fehlen in der Liste, ebenso der Sprung
    danach: Wo der Servo vorher stand, ist dann nicht sicher."""
    t = np.asarray(data["t"], dtype=float)
    omega = axis_rate(data["gyro"], data["gyro_bias"])
    theta = np.concatenate([[0.0], np.cumsum((omega[1:] + omega[:-1]) / 2 * np.diff(t))])
    commands = data["commands"]
    previous = data["start_angle"]
    raw = []
    settled = True  # vor dem ersten Sprung stand der Servo still (Nullpunkt-Messung)
    for k, (t0, _, angle) in enumerate(commands):
        end = commands[k + 1][0] if k + 1 < len(commands) else t[-1] + 1e-9
        sel = (t >= t0 - PRE) & (t < end)
        tt = t[sel] - t0
        complete = (len(tt) >= 50 and tt[0] <= -PRE + MAX_GAP and tt[-1] >= end - t0 - MAX_GAP
                    and np.max(np.diff(tt)) <= MAX_GAP)
        if complete and settled:
            raw.append((angle - previous, tt, omega[sel], theta[sel] - np.interp(t0, t, theta)))
        settled = complete
        previous = angle
    # Die Achse aus axis_rate() hat kein festes Vorzeichen: so drehen, dass Befehl und Drehung gleich zeigen
    sign = 1.0 if sum(size * th[-1] for size, _, _, th in raw) >= 0 else -1.0
    inertia, delay = data.get("extra_inertia", 0.0), data.get("sensor_delay", 0.0)
    return [Step(size, tt, sign * om, sign * th, inertia, delay) for size, tt, om, th in raw]


def measure(step: Step) -> StepResult:
    t, d = step.t, math.copysign(1.0, step.size)
    rate = d * step.omega          # positiv in Richtung des Sprungs
    pre = rate[t < 0]
    threshold = max(MIN_THRESHOLD, NOISE_FACTOR * float(np.std(pre)) if len(pre) > 3 else 0.0)
    final = float(np.mean(step.theta[t >= t[-1] - FINAL]))
    after = t >= 0
    dead = None
    moving = np.nonzero(after & (rate > threshold))[0]
    if len(moving):
        i = moving[0]
        crossing = t[i]
        if i > 0 and t[i - 1] >= 0 and rate[i] > rate[i - 1]:  # zwischen zwei Werten genauer
            crossing = t[i - 1] + (threshold - rate[i - 1]) / (rate[i] - rate[i - 1]) * (t[i] - t[i - 1])
        dead = float(crossing - step.sensor_delay)
    reached = float(np.max(d * step.theta[after]))
    overshoot = max(0.0, reached - abs(final)) / abs(final) * 100 if abs(final) > 0.5 else 0.0
    band = max(SETTLE_BAND, 0.05 * abs(final))
    outside = np.nonzero(after & (np.abs(step.theta - final) > band))[0]
    settle = float(t[outside[-1]] - step.sensor_delay) if len(outside) else None
    return StepResult(step.size, dead, final, float(np.max(rate[after])), overshoot, settle)


def angle_gain(results: list[StepResult]) -> float:
    """Gedreht je befohlenem Grad (Steigung durch den Nullpunkt, Sprünge ab 10°)."""
    big = [r for r in results if abs(r.size) >= 10]
    return sum(r.size * r.final for r in big) / sum(r.size ** 2 for r in big)


# ---------------------------------------------------------------------------
# Servo-Modell anpassen
# ---------------------------------------------------------------------------

def run_servo(target, inertia, kp, armature, max_speed, stall, deadband=SERVO_DEADBAND, dt=None) -> np.ndarray:
    """Ein Gelenk ohne Schwerkraft mit dem Servo-Modell aus sim.py. target: Zielwinkel (rad) je Zeitschritt,
    Form (Zeit, ...). Die Parameter dürfen Arrays sein, die zu target[0] passen. Gibt den Winkel (rad) am Ende
    jedes Schritts zurück (Eintrag k gilt für die Zeit (k + 1) · dt)."""
    from sim import ServoParams, servo_torque  # sim.py braucht MuJoCo: nur am Laptop/PC

    dt = DT if dt is None else dt
    p = ServoParams(stall_torque=stall, max_speed=max_speed, kp=kp, kd=stall / max_speed, deadband=deadband)
    total = armature + np.asarray(inertia)
    shape = np.broadcast(target[0], total, kp, max_speed, stall).shape
    theta, omega = np.zeros(shape), np.zeros(shape)
    out = np.empty((len(target),) + shape)
    for k in range(len(target)):
        torque = servo_torque(target[k] - theta, omega, p)
        omega = omega + (torque - JOINT_DAMPING * omega) / total * dt   # wie MuJoCo: erst Tempo, dann Winkel
        theta = theta + omega * dt
        out[k] = theta
    return out


def _nelder_mead(f, x0, step, iterations=400, tol=1e-7):
    """Einfaches Simplex-Verfahren (ohne scipy): sucht das Minimum von f ab x0."""
    n = len(x0)
    points = [np.array(x0, dtype=float)] + [np.array(x0, dtype=float) + step * np.eye(n)[i] for i in range(n)]
    values = [f(p) for p in points]
    for _ in range(iterations):
        order = np.argsort(values)
        points, values = [points[i] for i in order], [values[i] for i in order]
        if values[-1] - values[0] < tol * (abs(values[0]) + 1e-12):
            break
        center = np.mean(points[:-1], axis=0)
        xr = center + (center - points[-1])
        fr = f(xr)
        if fr < values[0]:
            xe = center + 2 * (center - points[-1])
            fe = f(xe)
            points[-1], values[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < values[-2]:
            points[-1], values[-1] = xr, fr
        else:
            xc = center + 0.5 * (points[-1] - center)
            fc = f(xc)
            if fc < values[-1]:
                points[-1], values[-1] = xc, fc
            else:
                points = [points[0]] + [points[0] + 0.5 * (p - points[0]) for p in points[1:]]
                values = [values[0]] + [f(p) for p in points[1:]]
    best = int(np.argmin(values))
    return points[best], values[best]


def fit(steps: list[Step], results: list[StepResult]) -> Fit:
    """Servo-Modell an die Sprünge anpassen. Verglichen wird jeder Sprung ab seiner ersten Bewegung (die
    Totzeit misst measure(), im 2-ms-Raster läge sie sonst bis zu 2 ms falsch), angepasst wird der Verlauf
    danach: Anfahren, Höchsttempo, Überschwingen. Dazu kommt eine gemeinsame Verschiebung aller Sprünge
    (höchstens MAX_SHIFT): Die erste Bewegung ist nur auf ca. 1 ms genau erkennbar (1.000 Werte pro Sekunde,
    Tiefpass im Sensor), und schon 0,5 ms falsch verfälschen die Trägheit merklich."""
    used = [i for i, r in enumerate(results) if r.dead is not None and abs(r.final) >= 1.5]
    if len(used) < 3:
        raise ValueError("Zu wenige Sprünge mit Bewegung zum Anpassen")
    # s ab der ersten Bewegung: run_servo() gibt den Winkel am Ende jedes Schritts, also bei (k + 1) · DT
    grid = DT * np.arange(1, round((FIT_WINDOW - 0.05) / DT) + 1)
    detected = np.array([results[i].dead for i in used])

    def curves(shift: float) -> np.ndarray:
        """Gemessene Drehung (°) ab der ersten Bewegung + shift, Form (Zeit, Sprung)."""
        return np.stack([np.interp(onset + shift + grid + steps[i].sensor_delay, steps[i].t, steps[i].theta)
                         for onset, i in zip(detected, used)], 1)

    measured = curves(0.0)
    finals = np.array([results[i].final for i in used])
    target = np.broadcast_to(np.radians(finals), (len(grid), len(used)))
    inertia = np.array([steps[i].inertia for i in used])
    weight = 1.0 / np.maximum(np.abs(finals), 5.0)   # relativ zur Größe, ganz kleine (Rauschen) etwas weniger
    with_load = bool(np.any(inertia > 0)) and bool(np.any(inertia == 0))

    def error(kp, armature, max_speed, stall, measured=measured):
        """Mittlerer Fehler (relativ zur Sprunggröße), für viele Parameter auf einmal (Arrays)."""
        model = np.degrees(run_servo(target[:, None, :], inertia, kp, armature, max_speed, stall))
        return np.mean(((model - measured[:, None, :]) * weight) ** 2, axis=(0, 2))

    big = [abs(r.peak) for r in results if abs(r.size) >= BIG and r.dead is not None]
    speed0 = math.radians(np.mean(big) * 1.03) if big else SERVO_SPEED
    # 1. grob: Raster über Kp und Trägheit
    kps, arms = np.meshgrid(np.geomspace(3, 1000, 30), np.geomspace(1e-4, 3e-2, 30))
    coarse = error(kps.reshape(-1, 1), arms.reshape(-1, 1), speed0, SERVO_TORQUE)
    best = int(np.argmin(coarse))
    x0 = [math.log(kps.flat[best]), math.log(arms.flat[best]), math.log(speed0)]
    if with_load:
        x0.append(math.log(SERVO_TORQUE))
    x0.append(0.0)  # Verschiebung in ms

    # 2. fein: alle freien Werte zusammen (Werte in log, damit sie positiv bleiben)
    def f(x):
        shift = x[-1] / 1000
        if abs(shift) > MAX_SHIFT:
            return 1e9
        stall = math.exp(x[3]) if with_load else SERVO_TORQUE
        return float(error(math.exp(x[0]), math.exp(x[1]), math.exp(x[2]), stall, curves(shift))[0])

    x, _ = _nelder_mead(f, np.array(x0), np.array([0.2] * (len(x0) - 1) + [1.0]))
    kp, armature, max_speed = math.exp(x[0]), math.exp(x[1]), math.exp(x[2])
    stall = math.exp(x[3]) if with_load else SERVO_TORQUE
    shift = x[-1] / 1000
    measured = curves(shift)
    model = np.degrees(run_servo(target, inertia, kp, armature, max_speed, stall))
    rms = float(np.sqrt(np.mean((model - measured) ** 2)))
    return Fit(kp, armature, max_speed, stall, with_load, rms, len(used), grid, detected + shift, shift,
               measured, model, used)


# ---------------------------------------------------------------------------
# Steifigkeit unter Last (servo_test.py last)
# ---------------------------------------------------------------------------

def tilt_of(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Zeit (s) und Neigung des Horns (°) aus der Schwerkraft. Der Sensor liegt flach auf dem Horn, die
    Drehachse ist seine z-Achse: Die Schwerkraft liegt dann in seiner x-y-Ebene."""
    a = np.asarray(data["accel"], dtype=float)
    return np.asarray(data["t"], dtype=float), np.degrees(np.unwrap(np.arctan2(a[:, 1], a[:, 0])))


def _moving(values: np.ndarray, n: int, how) -> np.ndarray:
    """Gleitende Mitte/Spanne über n Werte (zentriert, an den Rändern kürzer)."""
    half = max(n // 2, 1)
    return np.array([how(values[max(0, i - half):i + half + 1]) for i in range(len(values))])


def plateaus(t: np.ndarray, angle: np.ndarray) -> list[tuple[float, float, float]]:
    """Ruhige Abschnitte (Beginn s, Ende s, mittlere Neigung °), in denen das Gewicht still hängt."""
    rate = 1.0 / np.median(np.diff(t))
    smooth = _moving(angle, int(SMOOTH * rate), np.mean)
    spread = _moving(smooth, int(QUIET_WINDOW * rate), np.ptp)
    quiet = spread < QUIET_RANGE
    found, i = [], 0
    while i < len(t):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and quiet[j + 1]:
            j += 1
        # Ränder weglassen: dort wirkt das Fenster noch in den unruhigen Teil hinein
        a, b = t[i] + QUIET_WINDOW / 2, t[j] - QUIET_WINDOW / 2
        if b - a >= PLATEAU_MIN - QUIET_WINDOW:
            sel = (t >= a) & (t <= b)
            found.append((float(a), float(b), float(np.mean(angle[sel]))))
        i = j + 1
    # kurze Unterbrechung im selben Zustand (Stoß gegen den Tisch o. ä.): wieder zusammenfügen
    merged = []
    for p in found:
        if merged and abs(p[2] - merged[-1][2]) < SAME_LEVEL and p[0] - merged[-1][1] < 3 * QUIET_WINDOW:
            a0, b0, m0 = merged[-1]
            merged[-1] = (a0, p[1], (m0 * (b0 - a0) + p[2] * (p[1] - p[0])) / (b0 - a0 + p[1] - p[0]))
        else:
            merged.append(p)
    return merged


@dataclass
class LoadResult:
    mass: float          # g
    torque: float        # N·m
    angle: float         # ° Neigung im ruhigen Abschnitt
    deflection: float    # ° nachgegeben gegenüber den Abschnitten ohne Gewicht davor und danach


def stiffness(found: list[tuple[float, float, float]], masses: list[float], radius: float
              ) -> tuple[float, list[LoadResult]]:
    """Steifigkeit in N·m/rad (Moment geteilt durch Nachgeben, durch den Nullpunkt angepasst)."""
    if len(found) != len(masses):
        listing = ", ".join(f"{a:.0f}–{b:.0f} s: {m:+.2f}°" for a, b, m in found)
        raise ValueError(f"{len(found)} ruhige Abschnitte gefunden, aber {len(masses)} Massen angegeben ({listing})")
    if radius <= 0:
        raise ValueError("--radius fehlt: Abstand der Aufhängung zur Drehachse in m")
    empty = [i for i, m in enumerate(masses) if m == 0]
    if not empty:
        raise ValueError("Mindestens ein Abschnitt ohne Gewicht (Masse 0) wird gebraucht")
    results = []
    for i, (mass, (_, _, angle)) in enumerate(zip(masses, found)):
        if mass == 0:
            continue
        before = [found[k][2] for k in empty if k < i][-1:]
        after = [found[k][2] for k in empty if k > i][:1]
        baseline = float(np.mean(before + after))
        results.append(LoadResult(mass, mass / 1000 * G * radius, angle, abs(angle - baseline)))
    torques = np.array([r.torque for r in results])
    bends = np.radians([r.deflection for r in results])
    return float(np.sum(torques * bends) / np.sum(bends ** 2)), results


def two_levels(found: list[tuple[float, float, float]], mass: float, radius: float, outlier: float = 0.4
               ) -> tuple[float, float, float, list[int], list[int]]:
    """Für den Versuch „eine Flasche, abwechselnd gestützt und hängend“: die ruhigen Abschnitte in zwei Stufen
    teilen (ohne / mit Last), Abschnitte dazwischen (halb gestützt) weglassen.
    Gibt (Steifigkeit N·m/rad, Nachgeben °, Streuung ohne Last °, Indizes ohne Last, Indizes mit Last) zurück."""
    levels = np.array([m for _, _, m in found])
    lo, hi = levels.min(), levels.max()
    for _ in range(20):  # zwei Gruppen (1-D k-means)
        near_lo = np.abs(levels - lo) <= np.abs(levels - hi)
        lo, hi = levels[near_lo].mean(), levels[~near_lo].mean()
    a = [i for i in range(len(levels)) if near_lo[i] and abs(levels[i] - lo) <= outlier]
    b = [i for i in range(len(levels)) if not near_lo[i] and abs(levels[i] - hi) <= outlier]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Keine zwei klaren Stufen gefunden (mindestens je 2 ruhige Abschnitte ohne und mit Last)")
    # Ohne Last ist die Stufe, die bei mehr Abschnitten am Anfang steht (der Versuch beginnt gestützt)
    first = 0
    unloaded, loaded = (a, b) if first in a else (b, a)
    bend = abs(levels[loaded].mean() - levels[unloaded].mean())
    torque = mass / 1000 * G * radius
    return torque / math.radians(bend), bend, float(np.ptp(levels[unloaded])), unloaded, loaded


def load_report(kp: float, results: list[LoadResult], radius: float) -> list[str]:
    lines = [f"Hebel {radius * 100:.1f} cm", "Gewicht | Moment     | nachgegeben | Steifigkeit"]
    for r in results:
        lines.append(f"{r.mass:5.0f} g | {r.torque:.3f} N·m | {r.deflection:9.2f}°  | "
                     f"{r.torque / math.radians(r.deflection):.1f} N·m/rad")
    lines.append(f"Steifigkeit (alle zusammen): {kp:.1f} N·m/rad. Zum Vergleich: aus den Sprüngen ohne Last ca. 11, "
                 f"in der Simulation bisher SERVO_KP = {SERVO_KP:.0f}.")
    lines.append(f"Bei 1,3 N·m (so viel braucht der Trab in der Simulation höchstens) gäbe der Servo "
                 f"ca. {math.degrees(1.3 / kp):.1f}° nach.")
    return lines


def plot_load(t, angle, found, masses, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, angle, color="0.7", lw=0.6, label="Neigung (roh)")
    rate = 1.0 / np.median(np.diff(t))
    ax.plot(t, _moving(angle, int(SMOOTH * rate), np.mean), color="C0", lw=1.2, label="geglättet")
    for k, (a, b, m) in enumerate(found):
        ax.plot([a, b], [m, m], color="C3", lw=3)
        label = f"{masses[k]:.0f} g" if masses and len(masses) == len(found) else f"{k + 1}"
        ax.annotate(label, ((a + b) / 2, m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set(xlabel="Zeit (s)", ylabel="Neigung des Horns (°)", title="Servo unter Last")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------

def _fmt(values, scale=1.0, digits=0) -> str:
    values = [v * scale for v in values if v is not None]
    if not values:
        return "-"
    if len(values) == 1 or max(values) - min(values) < 10 ** -digits:
        return f"{np.mean(values):.{digits}f}"
    return f"{np.mean(values):.{digits}f} ({min(values):.{digits}f}-{max(values):.{digits}f})"


def report(results: list[StepResult], steps: list[Step]) -> list[str]:
    lines = ["Sprung | Anzahl | Totzeit ms   | gedreht/befohlen | Höchsttempo °/s | Überschwingen % | "
             "eingeschwungen ms"]
    for load in sorted({s.inertia for s in steps}):
        if load:
            lines.append(f"mit Last ({load * 1e4:.1f} kg·cm²):")
        rows = [r for r, s in zip(results, steps) if s.inertia == load]
        for size in sorted({abs(r.size) for r in rows}):
            group = [r for r in rows if abs(r.size) == size]
            lines.append(
                f"{size:5.0f}° | {len(group):6d} | {_fmt([r.dead for r in group], 1000):12s} | "
                f"{_fmt([r.final / r.size for r in group], digits=2):16s} | {_fmt([r.peak for r in group]):15s} | "
                f"{_fmt([r.overshoot for r in group]):15s} | {_fmt([r.settle for r in group], 1000)}")
    deads = [r.dead for r in results if r.dead is not None and abs(r.size) >= 5]
    if deads:
        lines.append(f"Totzeit über alle Sprünge ab 5°: Mittel {np.mean(deads) * 1000:.1f} ms, "
                     f"{min(deads) * 1000:.1f} bis {max(deads) * 1000:.1f} ms "
                     f"(Spanne ca. 20 ms erwartet: Warten auf den nächsten Puls des PCA9685)")
    lines.append(f"Winkel-Maßstab: 1° befohlen = {angle_gain(results):.3f}° gedreht "
                 f"(1,000 = Pulsbreiten 500 bis 2500 µs passen genau zu 0 bis 180°)")
    big = [r.peak for r, s in zip(results, steps) if abs(r.size) >= BIG and s.inertia == 0 and r.dead is not None]
    if big:
        lines.append(f"Höchsttempo ohne Last: {np.mean(big):.0f} °/s (Datenblatt bei 7,4 V: "
                     f"{math.degrees(SERVO_SPEED):.0f} °/s)")
    return lines


def fit_report(result: Fit, results: list[StepResult]) -> list[str]:
    deads = [r.dead + result.shift for r in results if r.dead is not None and abs(r.size) >= 5]
    torque = f"{result.stall:.2f}" if result.stall_fitted else "(braucht eine Messung mit Last)"
    return [
        f"Servo-Modell angepasst an {result.steps} Sprünge, Abweichung im Mittel {result.rms:.2f}°:",
        "                             jetzt (nova_model.py)   gemessen",
        f"  SERVO_SPEED     °/s        {math.degrees(SERVO_SPEED):<22.0f}  {math.degrees(result.max_speed):.0f}",
        f"  SERVO_KP        N·m/rad    {SERVO_KP:<22.1f}  {result.kp:.1f}",
        f"  JOINT_ARMATURE  kg·m²      {JOINT_ARMATURE:<22.4f}  {result.armature:.4f}",
        f"  SERVO_TORQUE    N·m        {SERVO_TORQUE:<22.2f}  {torque}",
        f"  SERVO_DEAD_TIME s          {SERVO_DEAD_TIME:<22.3f}  {np.mean(deads):.3f} "
        f"(je Sprung {min(deads):.3f} bis {max(deads):.3f}, beim Anpassen um {result.shift * 1000:+.1f} ms "
        f"verschoben)",
        "Noch nichts eingetragen: Die Werte gelten für einen Servo am Tisch. Im Hund kommt die Zeit dazu, bis alle",
        "12 Befehle über den I2C-Bus sind (servo_test.py zeit), und die Randomisierung sollte die Spanne abdecken.",
    ]


def plot(result: Fit | None, results: list[StepResult], steps: list[Step], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    shown = {}
    for i, (r, s) in enumerate(zip(results, steps)):
        if r.size > 0 and s.inertia == 0 and r.size not in shown:
            shown[r.size] = i
    for n, (size, i) in enumerate(sorted(shown.items())):
        color = f"C{n}"
        sel = steps[i].t <= FIT_WINDOW
        left.plot(steps[i].t[sel] * 1000, steps[i].theta[sel], color=color, label=f"{size:.0f}°")
        if result is not None and i in result.used:
            k = result.used.index(i)
            when = result.onsets[k] + result.t + steps[i].sensor_delay   # wie die Messung: Sensor-Zeit
            left.plot(when * 1000, result.model[:, k], "--", color=color, label="Modell" if n == 0 else None)
        right.plot(steps[i].t[sel] * 1000, steps[i].omega[sel], color=color, label=f"{size:.0f}°")
    left.set(xlabel="Zeit ab Befehl (ms)", ylabel="Drehung (°)", title="Sprungantwort")
    right.set(xlabel="Zeit ab Befehl (ms)", ylabel="Drehrate (°/s)", title="Tempo")
    left.legend(fontsize=7, title="gemessen, gestrichelt: Modell" if result else None, title_fontsize=7)
    right.legend(fontsize=7)
    left.grid(alpha=0.3)
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Servo-Messung (src/servo_test.py) auswerten")
    parser.add_argument("files", nargs="+", help="JSON-Dateien aus ~/nova-servotest")
    parser.add_argument("--last", action="store_true", help="Messung mit Gewichten (servo_test.py last)")
    parser.add_argument("--massen", type=float, nargs="+", help="mit --last: g je ruhigem Abschnitt, 0 = ohne")
    parser.add_argument("--radius", type=float, help="mit --last: Abstand Aufhängung zur Drehachse in m")
    parser.add_argument("--stufen", type=float, metavar="MASSE_G",
                        help="mit --last: eine Flasche abwechselnd gestützt und hängend, Masse in g")
    parser.add_argument("--anpassen", action="store_true", help="Werte für das Servo-Modell suchen (Laptop/PC)")
    parser.add_argument("--bild", help="Diagramm als PNG speichern")
    args = parser.parse_args(argv)

    if args.last:
        data = load(args.files[0])
        t, angle = tilt_of(data)
        found = plateaus(t, angle)
        print(f"{len(found)} ruhige Abschnitte: " + ", ".join(f"{a:.0f}–{b:.0f} s {m:+.2f}°" for a, b, m in found))
        if args.bild:
            plot_load(t, angle, found, args.massen, args.bild)
            print(f"Bild: {args.bild}")
        radius = args.radius if args.radius is not None else data.get("radius", 0.0)
        if args.stufen:
            kp, bend, spread, unloaded, loaded = two_levels(found, args.stufen, radius)
            torque = args.stufen / 1000 * G * radius
            print(f"Ohne Last: Abschnitte {[i + 1 for i in unloaded]}, mit Last: {[i + 1 for i in loaded]} "
                  f"(übrige weggelassen)")
            print(f"{args.stufen:.0f} g an {radius * 100:.1f} cm = {torque:.3f} N·m → nachgegeben {bend:.2f}° "
                  f"(ohne Last streut die Lage um {spread:.2f}°)")
            print(f"Steifigkeit: {kp:.1f} N·m/rad (mit Totzone {SERVO_DEADBAND and math.degrees(SERVO_DEADBAND):.2f}° "
                  f"gerechnet: {torque / math.radians(max(bend - math.degrees(SERVO_DEADBAND), 0.01)):.1f}). "
                  f"Zum Vergleich: aus den Sprüngen 10,7, im Modell bisher {SERVO_KP:.0f}.")
            print(f"Bei 1,3 N·m gäbe der Servo ca. {math.degrees(1.3 / kp):.0f}° nach.")
        if args.massen:
            kp, results = stiffness(found, args.massen, radius)
            print("\n".join(load_report(kp, results, radius)))
        return 0

    data = [load(f) for f in args.files]
    steps = [s for d in data for s in steps_of(d)]
    skipped = sum(len(d["commands"]) for d in data) - len(steps)
    if skipped:
        print(f"{skipped} Sprünge ausgelassen (Lücken in der Aufnahme, der I2C-Bus hing)")
    results = [measure(s) for s in steps]
    print("\n".join(report(results, steps)))
    result = None
    if args.anpassen:
        try:
            result = fit(steps, results)
        except ImportError:
            print("\n--anpassen braucht sim.py mit MuJoCo: am Laptop oder PC auswerten (Datei per scp holen).")
            return 1
        print()
        print("\n".join(fit_report(result, results)))
    if args.bild:
        plot(result, results, steps, args.bild)
        print(f"Bild: {args.bild}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
