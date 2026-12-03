"""
Einen Servo am Tisch vermessen (Plan Abschnitt 5.1), nur am Pi.

Der Lagesensor GY-521 klebt auf dem Servohorn und misst, wie schnell sich das
Horn dreht. Daraus rechnet model/sysid.py die Werte für die Simulation: Totzeit
(Befehl bis zur ersten Bewegung), Höchsttempo, wie fest der Servo nachregelt
(SERVO_KP) und die Trägheit von Motor und Getriebe.

Aufbau:
- Servo fest einspannen (Schraubstock oder auf ein Brett geschraubt), am besten
  liegend, damit sich das Horn waagrecht dreht (dann zieht keine Schwerkraft).
- GY-521 flach auf das Servohorn kleben, die Kabel mit einer Schlaufe, damit sie
  die Drehung von 45° bis 135° mitmachen.
- Servo an einen Kanal des PCA9685, LiPo an die Schraubklemme.
- Not-Aus: LiPo abstecken. Hände weg vom Horn, solange das Programm läuft.

    ~/nova/.venv/bin/python src/servo_test.py sprung --kanal 0 --name ohne-last
    ~/nova/.venv/bin/python src/servo_test.py sprung --kanal 0 --name mit-last --masse 0.1 --radius 0.08
    ~/nova/.venv/bin/python src/servo_test.py zeit
    ~/nova/.venv/bin/python src/servo_test.py last --kanal 0 --radius 0.025

"sprung": fährt den Servo zwischen 45° und 135° hin und her (Sprünge von 2° bis
90°, alle zweimal), liest dabei ca. 1.000-mal pro Sekunde die Drehrate und
speichert alles als JSON in ~/nova-servotest/. Mit Last: ein Gewicht (--masse in
kg) im Abstand --radius (m) von der Drehachse am Horn, das sich waagrecht dreht.
Auswerten mit `python model/sysid.py <datei.json>` (das Anpassen der Simulation
mit --anpassen geht nur am Laptop/PC).

"last": misst, wie weit der Servo unter Last nachgibt (Steifigkeit, = Kp der Simulation).
Der Servo liegt auf der Seite an der Tischkante, das Horn ragt waagrecht über die
Kante, der GY-521 flach auf dem Horn. Der Servo hält 90°, das Programm zeichnet
70 s lang die Neigung des Horns auf (aus der Schwerkraft, Beschleunigungssensor).
Dabei Gewichte (z. B. Wasserflaschen) an einer Schnur im Abstand --radius (m) von
der Drehachse anhängen und wieder abnehmen, jedes ca. 10 s ruhig hängen lassen.
Auswerten mit `python model/sysid.py --last <datei.json> --massen 0 500 0 1000 0`
(Massen in g, in der Reihenfolge der ruhigen Abschnitte).

"zeit": misst, wie lange ein Takt am I2C-Bus dauert (Lagesensor lesen und 12
Servo-Befehle wie in controller.py), ohne dass sich etwas bewegt. Dafür werden
die Servos zuerst kraftlos geschaltet, und der PCA9685 schläft während der
Messung (dann gibt er an keinem Ausgang ein Signal aus, die Befehle kommen aber
genauso über den Bus). Kraftlos heißt: Ein stehender Hund würde zusammensacken.

Noch nicht auf der Hardware getestet.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import mpu6050
from servos import JOINT_ORDER, JOINTS, Servos

OUT_DIR = Path.home() / "nova-servotest"

SAFE = (45.0, 135.0)       # Servo-Winkel in Grad: weiter fährt der Test nie
START = 90.0
# Ziele nacheinander, Start bei 90°: Sprünge von 2, 5, 10, 20 und 30° in beide Richtungen, dann 45° und 90°
SEQUENCE = (92, 90, 95, 90, 100, 90, 110, 90, 120, 90, 80, 90, 70, 90, 60, 90, 135, 45, 135, 90)
REPEAT = 2
# Pause zwischen zwei Sprüngen, zufällig: Der PCA9685 schickt nur alle 20 ms einen Puls, so trifft jeder
# Sprung eine andere Stelle in diesem Takt (daraus ergibt sich die Spanne der Totzeit)
HOLD = (0.45, 0.65)        # s
FIRST = 0.3                # s Ruhe am Anfang der Aufnahme (Rauschen)
SETTLE = 1.5               # s nach dem Anfahren der Startstellung
BIAS_SAMPLES = 400         # Werte für den Nullpunkt des Gyroskops (ca. 0,5 s)
STILL_DPS = 3.0            # °/s: so viel darf das Gyroskop dabei schwanken
MAX_I2C_ERRORS = 200       # Lesefehler hintereinander, ab dann Abbruch (einzelne werden übersprungen)
I2C_TIMEOUT = 0.05         # s: so lange wartet der Pi höchstens auf ein Gerät (Standard 1 s)
LATE = 0.05                # s: kommt ein Sprung so viel zu spät (Bus hing), verschiebt sich der Rest

# Lagesensor schneller als im Hund: Tiefpass 188 Hz (1,9 ms Verzögerung statt 4,9 ms), 1.000 Werte pro
# Sekunde, ±2000 °/s (der Servo dreht ohne Last bis ca. 460 °/s, mehr als die ±500 °/s aus mpu6050.py)
SMPLRT_DIV = 0x19
DLPF_FAST = 0x01
GYRO_FAST = 0x18
GYRO_SCALE_FAST = 16.4     # LSB pro °/s bei ±2000 °/s
GYRO_XOUT_H = 0x43         # ab hier 6 Byte: Drehrate x, y, z
# So viel später zeigt der Sensor eine Bewegung: Tiefpass 1,9 ms (Datenblatt) + im Mittel 0,5 ms alter Wert
SENSOR_DELAY = 0.0024      # s

LOAD_SECONDS = 70.0        # s Aufnahme bei "last"
LOAD_PERIOD = 0.005        # s zwischen zwei Werten (ca. 200 pro Sekunde)
SENSOR_AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))  # Lagesensor in seinen eigenen Achsen lesen

PCA_SLEEP = 0x10           # MODE1: Oszillator aus, keine Pulse an den Ausgängen
PCA_RESTART = 0x80         # MODE1: nie selbst auf 1 schreiben (würde alte Pulse wieder starten)
I2C_SPEED_FILE = Path("/sys/bus/i2c/devices/i2c-1/of_node/clock-frequency")


# ---------------------------------------------------------------------------
# Lagesensor schnell auslesen
# ---------------------------------------------------------------------------

def setup_fast_gyro(bus, address: int = mpu6050.ADDRESS) -> str:
    """MPU6050 für die Messung einstellen (schneller, größerer Bereich). Gibt den Chip-Namen zurück."""
    chip = bus.read_byte_data(address, mpu6050.WHO_AM_I)
    if chip not in mpu6050.KNOWN_CHIPS:
        raise OSError(f"Unbekannter Lagesensor an 0x{address:02x}: WHO_AM_I = 0x{chip:02x}")
    bus.write_byte_data(address, mpu6050.PWR_MGMT_1, 0x01)
    bus.write_byte_data(address, SMPLRT_DIV, 0)
    bus.write_byte_data(address, mpu6050.CONFIG, DLPF_FAST)
    bus.write_byte_data(address, mpu6050.GYRO_CONFIG, GYRO_FAST)
    return mpu6050.KNOWN_CHIPS[chip]


def read_gyro(bus, address: int = mpu6050.ADDRESS) -> tuple[float, float, float]:
    """Drehrate in °/s, Sensor-Achsen, ohne Nullpunkt-Abgleich."""
    d = bus.read_i2c_block_data(address, GYRO_XOUT_H, 6)
    return tuple(mpu6050._signed(d[i], d[i + 1]) / GYRO_SCALE_FAST for i in (0, 2, 4))


def measure_bias(bus, address: int = mpu6050.ADDRESS, samples: int = BIAS_SAMPLES) -> tuple[list, float]:
    """Nullpunkt (°/s, 3 Achsen) und Rauschen (größte Standardabweichung) bei stillem Servo."""
    rates = np.array([read_gyro(bus, address) for _ in range(samples)])
    noise = float(np.max(np.std(rates, axis=0)))
    if noise > STILL_DPS:
        raise RuntimeError(f"Servo oder Sensor bewegt sich ({noise:.1f} °/s Schwankung): festhalten, Kabel prüfen")
    return [float(v) for v in rates.mean(axis=0)], noise


# ---------------------------------------------------------------------------
# Sprünge
# ---------------------------------------------------------------------------

def make_plan(rng: random.Random) -> list[tuple[float, float]]:
    """(Zeitpunkt ab Aufnahmebeginn in s, Servo-Winkel) für alle Sprünge."""
    plan, t = [], FIRST
    for _ in range(REPEAT):
        for angle in SEQUENCE:
            plan.append((t, float(min(max(angle, SAFE[0]), SAFE[1]))))
            t += rng.uniform(*HOLD)
    return plan


def record(servos, channel: int, bus, plan, address: int = mpu6050.ADDRESS, clock=time.perf_counter) -> dict:
    """Fährt den Plan ab und liest dazwischen ununterbrochen das Gyroskop."""
    times, rates, commands = [], [], []
    errors = consecutive = 0
    shift = 0.0  # s, um so viel ist der Plan nach Hängern am Bus verschoben
    start = clock()
    i = 0
    while True:
        now = clock() - start
        if i < len(plan) and now >= plan[i][0] + shift:
            # Nach einem Hänger nicht zwei Sprünge direkt hintereinander: jeder bekommt seine Pause
            if now - (plan[i][0] + shift) > LATE:
                shift = now - plan[i][0]
            t0 = clock() - start
            servos.set_raw(channel, plan[i][1])
            commands.append((round(t0, 6), round(clock() - start, 6), plan[i][1]))
            i += 1
            continue
        if now >= plan[-1][0] + shift + HOLD[1]:
            break
        before = clock()
        try:
            g = read_gyro(bus, address)
        except OSError:  # z. B. Störung am Bus, wenn der Servo anläuft: Wert auslassen
            errors += 1
            consecutive += 1
            if consecutive > MAX_I2C_ERRORS:
                raise
            continue
        consecutive = 0
        times.append(round((before + clock()) / 2 - start, 6))  # Mitte des Lesens
        rates.append([round(v, 3) for v in g])
    return {"commands": commands, "t": times, "gyro": rates, "i2c_errors": errors}


def set_i2c_timeout(bus, seconds: float = I2C_TIMEOUT) -> None:
    """Wartezeit des I2C-Busses kürzen (gilt bis zum Neustart für den ganzen Bus 1). Ein hängendes Gerät
    blockiert sonst 1 s lang alles. Geht nur am Pi (ioctl I2C_TIMEOUT, Einheit 10 ms)."""
    try:
        import fcntl

        fcntl.ioctl(bus.fd, 0x0702, max(1, round(seconds * 100)))
    except (AttributeError, ImportError, OSError):
        pass


def release(servos, channel: int, sleep=time.sleep, tries: int = 5) -> bool:
    """Servo kraftlos schalten, bei Fehlern am Bus mehrmals versuchen."""
    for _ in range(tries):
        try:
            servos.release(channel)
            return True
        except OSError:
            sleep(0.02)
    print("ACHTUNG: Servo konnte nicht kraftlos geschaltet werden (I2C-Fehler). LiPo abstecken!")
    return False


def run_steps(channel: int, name: str = "messung", mass: float = 0.0, radius: float = 0.0, note: str = "",
              servos=None, bus=None, clock=time.perf_counter, sleep=time.sleep, rng=None,
              out_dir: Path = OUT_DIR) -> Path:
    """Ganze Messung: Startstellung, Nullpunkt, Sprünge, speichern. Gibt die Datei zurück."""
    if not 0 <= channel <= 15:
        raise ValueError("Kanal 0 bis 15")
    if servos is None:
        servos = Servos()
    if bus is None:
        from smbus2 import SMBus

        bus = SMBus(1)
    set_i2c_timeout(bus)
    chip = setup_fast_gyro(bus)
    plan = make_plan(rng or random.Random())
    try:
        servos.set_raw(channel, START)
        sleep(SETTLE)
        bias, noise = measure_bias(bus)
        data = record(servos, channel, bus, plan, clock=clock)
    finally:
        release(servos, channel, sleep)  # immer kraftlos am Ende, auch nach Strg+C oder Fehler

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now()
    path = out_dir / f"{stamp:%Y%m%d-%H%M%S}-{name}.json"
    meta = {
        "format": 1, "date": stamp.isoformat(timespec="seconds"), "channel": channel, "name": name,
        "note": note, "chip": chip, "start_angle": START, "mass": mass, "radius": radius,
        "extra_inertia": mass * radius ** 2, "sensor_delay": SENSOR_DELAY, "gyro_bias": bias,
        "gyro_noise": noise,
    }
    path.write_text(json.dumps(meta | data))
    return path


# ---------------------------------------------------------------------------
# Steifigkeit unter Last
# ---------------------------------------------------------------------------

def run_load(channel: int, seconds: float = LOAD_SECONDS, name: str = "last", radius: float = 0.0,
             note: str = "", servos=None, imu=None, clock=time.perf_counter, sleep=time.sleep,
             out_dir: Path = OUT_DIR) -> Path:
    """Servo hält START, dabei Beschleunigung und Drehrate des Horns aufzeichnen. Gibt die Datei zurück."""
    if not 0 <= channel <= 15:
        raise ValueError("Kanal 0 bis 15")
    if servos is None:
        servos = Servos()
    if imu is None:
        imu = mpu6050.Mpu6050(mount=SENSOR_AXES)  # mit der Korrektur aus dem 6-Seiten-Test
        set_i2c_timeout(imu.bus)
    times, accel, gyro = [], [], []
    errors = consecutive = 0
    try:
        servos.set_raw(channel, START)
        sleep(SETTLE)
        start = clock()
        while (now := clock() - start) < seconds:
            try:
                g, a = imu.read()
            except OSError:
                errors += 1
                consecutive += 1
                if consecutive > MAX_I2C_ERRORS:
                    raise
                sleep(LOAD_PERIOD)
                continue
            consecutive = 0
            times.append(round(now, 4))
            accel.append([round(v, 4) for v in a])
            gyro.append([round(math.degrees(v), 3) for v in g])
            sleep(LOAD_PERIOD)
    finally:
        release(servos, channel, sleep)

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now()
    path = out_dir / f"{stamp:%Y%m%d-%H%M%S}-{name}.json"
    meta = {"format": 1, "kind": "last", "date": stamp.isoformat(timespec="seconds"), "channel": channel,
            "name": name, "note": note, "angle": START, "radius": radius, "i2c_errors": errors}
    path.write_text(json.dumps(meta | {"t": times, "accel": accel, "gyro": gyro}))
    return path


# ---------------------------------------------------------------------------
# I2C-Zeit
# ---------------------------------------------------------------------------

def pca_of(servos):
    """Der PCA9685 hinter Servos (Adafruit-Bibliothek: Servo -> PWMChannel -> PCA9685)."""
    return servos._servo[0]._pwm_out._pca


def i2c_speed(path: Path = I2C_SPEED_FILE) -> int | None:
    """Takt des I2C-Busses in Hz (Pi: aus dem Device Tree), None wenn unbekannt."""
    try:
        return int.from_bytes(path.read_bytes()[:4], "big")
    except OSError:
        return None


def run_timing(ticks: int = 500, servos=None, imu=None, pca=None, clock=time.perf_counter,
               sleep=time.sleep) -> dict:
    """Zeit für Lagesensor lesen und 12 Servo-Befehle (ms), während der PCA9685 schläft."""
    if servos is None:
        servos = Servos()
    if pca is None:
        pca = pca_of(servos)
    if imu is None:
        imu = mpu6050.Mpu6050()  # Einstellungen wie im Hund (14 Byte lesen)
    neutral = [JOINTS[name].neutral for name in JOINT_ORDER]

    servos.relax()   # alle Kanäle "aus" ...
    sleep(0.03)      # ... und den letzten Puls (alle 20 ms) abwarten
    mode1 = pca.mode1_reg & ~PCA_RESTART & 0xFF
    pca.mode1_reg = mode1 | PCA_SLEEP
    imu_ms, servo_ms = [], []
    try:
        for _ in range(ticks):
            t0 = clock()
            imu.read()
            t1 = clock()
            servos.set_all(neutral)
            t2 = clock()
            imu_ms.append((t1 - t0) * 1000)
            servo_ms.append((t2 - t1) * 1000)
    finally:
        servos.relax()                          # Register wieder "aus", solange er noch schläft
        pca.mode1_reg = mode1 & ~PCA_SLEEP      # aufwecken: an den Ausgängen bleibt es still
    total = [a + b for a, b in zip(imu_ms, servo_ms)]
    return {
        "ticks": ticks,
        "imu": (statistics.mean(imu_ms), max(imu_ms)),
        "servos": (statistics.mean(servo_ms), max(servo_ms)),
        "total": (statistics.mean(total), max(total)),
    }


def print_timing(result: dict, speed: int | None) -> None:
    takt = f"{speed // 1000} kHz" if speed else "Takt unbekannt"
    print(f"I2C-Bus ({takt}), {result['ticks']} Takte, Mittel / größter Wert:")
    print(f"  Lagesensor lesen   {result['imu'][0]:5.2f} / {result['imu'][1]:5.2f} ms")
    print(f"  12 Servo-Befehle   {result['servos'][0]:5.2f} / {result['servos'][1]:5.2f} ms")
    print(f"  zusammen           {result['total'][0]:5.2f} / {result['total'][1]:5.2f} ms von 20 ms je Takt")
    print("  (dazu kommt das Netz: ca. 0,3 ms am Pi 5)")
    if result["total"][1] > 10:
        print("  -> Das ist mehr als die Hälfte des Takts. Abhilfe: I2C auf 400 kHz stellen, in "
              "/boot/firmware/config.txt die Zeile dtparam=i2c_arm_baudrate=400000, dann neu starten.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Servo am Tisch vermessen oder I2C-Zeit messen (nur am Pi)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    steps = sub.add_parser("sprung", help="Sprungantworten aufnehmen (GY-521 auf dem Servohorn)")
    steps.add_argument("--kanal", type=int, required=True, help="Kanal am PCA9685 (0 bis 15)")
    steps.add_argument("--name", default="messung", help="kommt in den Dateinamen, z. B. ohne-last")
    steps.add_argument("--masse", type=float, default=0.0, help="Zusatzgewicht am Horn in kg")
    steps.add_argument("--radius", type=float, default=0.0, help="Abstand des Gewichts zur Drehachse in m")
    steps.add_argument("--notiz", default="", help="z. B. Akkuspannung oder welcher Servo")
    steps.add_argument("--ja", action="store_true", help="ohne Rückfrage starten")
    load = sub.add_parser("last", help="Steifigkeit: Servo hält 90°, Gewichte anhängen (GY-521 auf dem Horn)")
    load.add_argument("--kanal", type=int, required=True, help="Kanal am PCA9685 (0 bis 15)")
    load.add_argument("--radius", type=float, default=0.0, help="Abstand Aufhängung zur Drehachse in m")
    load.add_argument("--sekunden", type=float, default=LOAD_SECONDS)
    load.add_argument("--name", default="last")
    load.add_argument("--notiz", default="")
    load.add_argument("--ja", action="store_true", help="ohne Rückfrage starten")
    timing = sub.add_parser("zeit", help="I2C-Zeit je Takt messen, ohne dass sich etwas bewegt")
    timing.add_argument("--takte", type=int, default=500)
    args = parser.parse_args(argv)

    if args.cmd == "zeit":
        print_timing(run_timing(args.takte), i2c_speed())
        return 0

    if args.cmd == "last":
        print(f"Servo auf Kanal {args.kanal} fährt auf {START:.0f}° und hält {args.sekunden:.0f} s lang.")
        if not args.ja and input("Starten mit Enter, Abbrechen mit Strg+C: ") != "":
            return 1
        path = run_load(args.kanal, args.sekunden, args.name, args.radius, args.notiz)
        print(f"Gespeichert: {path}")
        print(f"Auswerten: python model/sysid.py --last {path} --massen <g je ruhigem Abschnitt>")
        return 0

    print(f"Servo auf Kanal {args.kanal} fährt gleich zwischen {SAFE[0]:.0f}° und {SAFE[1]:.0f}° (ca. 25 s).")
    print("Servo eingespannt, Hände weg vom Horn, LiPo griffbereit zum Abstecken?")
    if not args.ja and input("Starten mit Enter, Abbrechen mit Strg+C: ") != "":
        return 1
    path = run_steps(args.kanal, args.name, args.masse, args.radius, args.notiz)
    print(f"Gespeichert: {path} ({json.loads(path.read_text())['i2c_errors']} Lesefehler übersprungen)")
    print(f"Auswerten: python model/sysid.py {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
