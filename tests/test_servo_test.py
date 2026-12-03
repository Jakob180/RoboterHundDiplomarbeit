"""Servo-Messung am Tisch (servo_test.py), mit nachgebautem I2C-Bus, Servos und Uhr."""

import json
import random

import pytest

import servo_test


class Clock:
    """Uhr, die nur weiterläuft, wenn der Test es sagt (I2C-Lesen, Servo-Befehl, sleep)."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeBus:
    """MPU6050 am Bus: jedes Lesen der Drehrate dauert 1 ms."""

    def __init__(self, clock: Clock, rate=(0, 0, 0), noise: float = 0.0, fail_after: int | None = None) -> None:
        self.clock, self.rate, self.noise, self.fail_after = clock, rate, noise, fail_after
        self.written: dict[int, int] = {}
        self.reads = 0
        self.rng = random.Random(1)

    def read_byte_data(self, address, register) -> int:
        assert address == 0x68 and register == 0x75
        return 0x68

    def write_byte_data(self, address, register, value) -> None:
        self.written[register] = value

    def read_i2c_block_data(self, address, register, length) -> list[int]:
        assert address == 0x68 and register == servo_test.GYRO_XOUT_H and length == 6
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            raise OSError("I2C-Fehler")
        self.clock.now += 0.001
        data = []
        for dps in self.rate:
            raw = round((dps + self.rng.gauss(0, self.noise)) * servo_test.GYRO_SCALE_FAST) & 0xFFFF
            data += [raw >> 8, raw & 0xFF]
        return data


class FakeServos:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.raw: list[tuple[int, float]] = []
        self.released: list[int] = []

    def set_raw(self, channel, angle) -> float:
        self.clock.now += 0.0006
        self.raw.append((channel, angle))
        return angle

    def release(self, channel) -> None:
        self.released.append(channel)


def test_fast_gyro_settings():
    bus = FakeBus(Clock())
    assert servo_test.setup_fast_gyro(bus) == "MPU6050"
    assert bus.written[servo_test.mpu6050.CONFIG] == servo_test.DLPF_FAST
    assert bus.written[servo_test.mpu6050.GYRO_CONFIG] == servo_test.GYRO_FAST
    assert bus.written[servo_test.SMPLRT_DIV] == 0


def test_read_gyro_in_degrees_per_second():
    bus = FakeBus(Clock(), rate=(100.0, -250.0, 0.5))
    x, y, z = servo_test.read_gyro(bus)
    assert x == pytest.approx(100.0, abs=0.07)
    assert y == pytest.approx(-250.0, abs=0.07)
    assert z == pytest.approx(0.5, abs=0.07)


def test_plan_stays_in_the_safe_range_and_ends_at_the_start():
    plan = servo_test.make_plan(random.Random(3))
    assert len(plan) == len(servo_test.SEQUENCE) * servo_test.REPEAT
    assert all(servo_test.SAFE[0] <= angle <= servo_test.SAFE[1] for _, angle in plan)
    assert plan[-1][1] == servo_test.START
    gaps = [b[0] - a[0] for a, b in zip(plan, plan[1:])]
    assert all(servo_test.HOLD[0] <= gap <= servo_test.HOLD[1] for gap in gaps)
    sizes = {abs(b[1] - a[1]) for a, b in zip([(0, servo_test.START)] + plan, plan)}
    assert {2, 5, 10, 20, 30, 45, 90} <= sizes


def test_steps_are_recorded_and_saved(tmp_path):
    clock = Clock()
    servos, bus = FakeServos(clock), FakeBus(clock, noise=0.2)
    path = servo_test.run_steps(3, "ohne-last", mass=0.1, radius=0.08, servos=servos, bus=bus, clock=clock,
                                sleep=clock.sleep, rng=random.Random(1), out_dir=tmp_path)
    data = json.loads(path.read_text())
    assert path.name.endswith("-ohne-last.json")
    assert data["channel"] == 3
    assert data["extra_inertia"] == pytest.approx(0.1 * 0.08 ** 2)
    assert len(data["commands"]) == len(servo_test.SEQUENCE) * servo_test.REPEAT
    assert servos.raw[0] == (3, servo_test.START)                 # erst in die Startstellung
    assert [a for _, a in servos.raw[1:]] == [c[2] for c in data["commands"]]
    assert all(t1 > t0 for t0, t1, _ in data["commands"])
    times = data["t"]
    assert len(times) == len(data["gyro"]) > 10_000             # ca. 1.000 Werte pro Sekunde
    assert all(b > a for a, b in zip(times, times[1:]))
    assert times[-1] > data["commands"][-1][0] + servo_test.HOLD[0]
    assert servos.released == [3]


def test_servo_is_released_after_an_error(tmp_path):
    clock = Clock()
    servos, bus = FakeServos(clock), FakeBus(clock, fail_after=2000)
    with pytest.raises(OSError):
        servo_test.run_steps(0, servos=servos, bus=bus, clock=clock, sleep=clock.sleep, out_dir=tmp_path)
    assert servos.released == [0]
    assert not list(tmp_path.iterdir())


def test_no_steps_when_the_servo_is_not_still(tmp_path):
    clock = Clock()
    servos, bus = FakeServos(clock), FakeBus(clock, noise=10.0)
    with pytest.raises(RuntimeError, match="bewegt sich"):
        servo_test.run_steps(0, servos=servos, bus=bus, clock=clock, sleep=clock.sleep, out_dir=tmp_path)
    assert servos.raw == [(0, servo_test.START)]
    assert servos.released == [0]


def test_channel_must_exist(tmp_path):
    clock = Clock()
    with pytest.raises(ValueError):
        servo_test.run_steps(16, servos=FakeServos(clock), bus=FakeBus(clock), out_dir=tmp_path)


# ---------------------------------------------------------------------------
# I2C-Zeit: Der PCA9685 darf nie ein Signal ausgeben
# ---------------------------------------------------------------------------

class FakePca:
    def __init__(self, log: list) -> None:
        self.log = log
        self._mode1 = 0xA0  # nach ServoKit: RESTART + Auto-Increment
        self.asleep = False

    @property
    def mode1_reg(self) -> int:
        return self._mode1

    @mode1_reg.setter
    def mode1_reg(self, value: int) -> None:
        assert not value & servo_test.PCA_RESTART, "RESTART nie schreiben"
        self._mode1 = value
        self.asleep = bool(value & servo_test.PCA_SLEEP)
        self.log.append(("sleep" if self.asleep else "wake",))


class TimingServos:
    """Merkt sich, ob die Register gerade Pulse enthalten ("aktiv") und ob der PCA dabei wach ist."""

    def __init__(self, clock: Clock, log: list, fail_at: int | None = None) -> None:
        self.clock, self.log, self.fail_at = clock, log, fail_at
        self.pca = FakePca(log)
        self.active = False
        self.calls = 0

    def relax(self) -> None:
        self.active = False
        self.log.append(("relax",))

    def set_all(self, angles) -> None:
        self.calls += 1
        if self.fail_at is not None and self.calls >= self.fail_at:
            raise OSError("I2C-Fehler")
        assert len(angles) == 12
        assert self.pca.asleep, "Befehle nur, solange der PCA9685 schläft"
        self.active = True
        self.clock.now += 0.008


class TimingImu:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock

    def read(self):
        self.clock.now += 0.0018
        return (0.0, 0.0, 0.0), (0.0, 0.0, 9.81)


def _check_never_output(servos, log):
    assert log[0] == ("relax",) and log[1] == ("sleep",)
    assert log[-2:] == [("relax",), ("wake",)]
    assert not servos.pca.asleep and not servos.active
    assert not servos.pca.mode1_reg & servo_test.PCA_SLEEP


def test_timing_measures_without_any_output():
    clock, log = Clock(), []
    servos = TimingServos(clock, log)
    result = servo_test.run_timing(50, servos=servos, imu=TimingImu(clock), pca=servos.pca, clock=clock,
                                   sleep=clock.sleep)
    assert servos.calls == 50
    assert result["imu"][0] == pytest.approx(1.8)
    assert result["servos"][0] == pytest.approx(8.0)
    assert result["total"][1] == pytest.approx(9.8)
    _check_never_output(servos, log)


def test_timing_wakes_the_pca_only_after_relaxing_even_after_an_error():
    clock, log = Clock(), []
    servos = TimingServos(clock, log, fail_at=10)
    with pytest.raises(OSError):
        servo_test.run_timing(50, servos=servos, imu=TimingImu(clock), pca=servos.pca, clock=clock,
                              sleep=clock.sleep)
    _check_never_output(servos, log)


def test_i2c_speed_from_device_tree(tmp_path):
    f = tmp_path / "clock-frequency"
    f.write_bytes((100_000).to_bytes(4, "big"))
    assert servo_test.i2c_speed(f) == 100_000
    assert servo_test.i2c_speed(tmp_path / "fehlt") is None


class HangingBus(FakeBus):
    """Wie FakeBus, aber ein Lesen hängt einmal 1 s lang (wie am Pi, wenn der Bus gestört ist)."""

    def __init__(self, clock, hang_at: int) -> None:
        super().__init__(clock)
        self.hang_at = hang_at

    def read_i2c_block_data(self, address, register, length):
        if self.reads + 1 == self.hang_at:
            self.reads += 1
            self.clock.now += 1.0
            raise OSError("Remote I/O error")
        return super().read_i2c_block_data(address, register, length)


def test_after_a_hang_every_step_still_gets_its_pause():
    clock = Clock()
    plan = servo_test.make_plan(random.Random(2))
    data = servo_test.record(FakeServos(clock), 0, HangingBus(clock, hang_at=3000), plan, clock=clock)
    assert data["i2c_errors"] == 1
    starts = [c[0] for c in data["commands"]]
    assert len(starts) == len(plan)
    assert min(b - a for a, b in zip(starts, starts[1:])) >= servo_test.HOLD[0] - 0.01


class FakeImu:
    """Lagesensor auf dem Horn: Schwerkraft in der x-y-Ebene, jedes Lesen dauert 1 ms."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock

    def read(self):
        self.clock.now += 0.001
        return (0.0, 0.0, 0.01), (9.81, 0.0, 0.0)


def test_load_holds_the_servo_and_records_the_tilt(tmp_path):
    clock = Clock()
    servos = FakeServos(clock)
    path = servo_test.run_load(2, seconds=5.0, radius=0.025, servos=servos, imu=FakeImu(clock), clock=clock,
                               sleep=clock.sleep, out_dir=tmp_path)
    data = json.loads(path.read_text())
    assert data["kind"] == "last" and data["radius"] == 0.025
    assert servos.raw == [(2, servo_test.START)]           # nur halten, keine Sprünge
    assert servos.released == [2]
    assert 700 < len(data["t"]) < 1000                       # ca. 6 ms je Wert
    assert data["accel"][0] == [9.81, 0.0, 0.0]
