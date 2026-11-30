"""
Nova mit einem Gamecontroller steuern (PS4, PS5, Xbox; am PC per USB/Bluetooth, am Pi per Bluetooth).

Belegung (bei allen Controllern gleich, SDL ordnet die Tasten zu):
    linker Stick vor          vorwärts, je weiter, desto schneller (bis 200 mm/s; rückwärts gibt es nicht)
    rechter Stick links/rechts drehen (bis 28,6 °/s)
    Kreis / B                 NOT-AUS: Servos sofort locker
    Options / Start / Menü    Ende: anhalten, hinlegen, Servos locker
    R1 / RB, L1 / LB          Netz-Anteil k um 0,25 höher / niedriger

Sicherheit: Liefert der Controller nichts mehr (Akku leer, außer Reichweite), bleibt Nova stehen.
Teleop rechnet nur (testbar), PygamePad liest den echten Controller (braucht pygame-ce).

Controller prüfen (zeigt, was ankommt):  python src/gamepad.py   (oder mit --fenster, --nummer 1)

Noch nicht auf der Hardware getestet.
"""

from __future__ import annotations

import os
from typing import NamedTuple

from policy import MAX_SPEED, MAX_YAW_RATE

DEAD_ZONE = 0.15   # Stick-Ausschlag, der noch als Mitte gilt (Sticks stehen nie genau auf 0)
TIMEOUT = 0.5      # s ohne neue Werte -> stehen bleiben
K_STEP = 0.25      # so viel ändert ein Druck auf R1/L1 den Netz-Anteil


class PadState(NamedTuple):
    forward: float              # linker Stick: +1 = ganz nach vorne, -1 = ganz zurück
    turn: float                 # rechter Stick: +1 = ganz rechts, -1 = ganz links
    buttons: frozenset          # gedrückte Tasten: "not_aus", "ende", "k_hoch", "k_runter"


class Action(NamedTuple):
    speed: float                # mm/s
    yaw_rate: float             # °/s, + = links
    emergency_stop: bool = False
    finish: bool = False
    k_change: float = 0.0
    lost: bool = False          # Controller liefert nichts mehr


def _stick(value: float) -> float:
    """Tote Zone in der Mitte, danach linear bis 1 (kein Sprung am Rand der toten Zone)."""
    value = max(-1.0, min(1.0, float(value)))
    if abs(value) <= DEAD_ZONE:
        return 0.0
    return (abs(value) - DEAD_ZONE) / (1.0 - DEAD_ZONE) * (1.0 if value > 0 else -1.0)


class Teleop:
    """Aus dem Zustand des Controllers wird ein Befehl für Nova. update() einmal pro Takt aufrufen."""

    def __init__(self) -> None:
        self._last_fresh: float | None = None
        self._held: frozenset = frozenset()

    def update(self, state: PadState | None, now: float, fresh: bool = True) -> Action:
        if state is not None and fresh:
            self._last_fresh = now
        if state is None or self._last_fresh is None or now - self._last_fresh > TIMEOUT:
            self._held = frozenset()
            return Action(0.0, 0.0, lost=True)
        new = state.buttons - self._held          # nur frisch gedrückte Tasten zählen
        self._held = state.buttons
        if "not_aus" in state.buttons:
            return Action(0.0, 0.0, emergency_stop=True)
        k_change = K_STEP * (("k_hoch" in new) - ("k_runter" in new))
        speed = max(0.0, _stick(state.forward)) * MAX_SPEED      # rückwärts hat das Netz nie gelernt
        yaw_rate = -_stick(state.turn) * MAX_YAW_RATE           # Stick rechts = rechts herum (Drehrate -)
        return Action(speed, yaw_rate, finish="ende" in state.buttons, k_change=k_change)


class PygamePad:
    """Liest den ersten angeschlossenen Controller über pygame-ce (SDL). read() -> PadState oder None."""

    def __init__(self, index: int | None = None, window: bool = False) -> None:
        # Windows liefert die Werte nur an Programme mit Fenster (am PC getestet, ohne Fenster kam nur 0 an).
        # Am Pi geht es ohne. Die Werte kommen auch, wenn ein anderes Fenster (MuJoCo) vorne ist.
        window = window or os.name == "nt"
        if not window:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        try:
            import pygame
            from pygame._sdl2 import controller as sdl_controller
        except ImportError as error:
            raise RuntimeError("Für den Controller fehlt pygame-ce: python -m pip install pygame-ce") from error
        if pygame is None:
            raise RuntimeError("Für den Controller fehlt pygame-ce: python -m pip install pygame-ce")
        self.pygame = pygame
        pygame.display.init()
        if window:
            self.screen = pygame.display.set_mode((560, 70))
            pygame.display.set_caption("Nova Controller (offen lassen)")
            pygame.font.init()
            self.font = pygame.font.Font(None, 24)
        sdl_controller.init()
        self._sdl = sdl_controller
        self.index = index
        self.font = getattr(self, "font", None)
        self.pad = None
        self.name = "?"
        self._connect()
        if self.pad is None:
            others = [f"{i}: {name}" for i, name, _ in self.devices()]
            hint = f" Gefunden, aber nicht als Gamecontroller erkannt: {'; '.join(others)}." if others else ""
            raise RuntimeError("Kein Controller gefunden. Mit USB anstecken oder per Bluetooth koppeln." + hint)

    def devices(self) -> list[tuple[int, str, bool]]:
        """Alle Eingabegeräte: (Nummer, Name, als Gamecontroller erkannt)."""
        self.pygame.joystick.init()
        return [(i, self.pygame.joystick.Joystick(i).get_name(), bool(self._sdl.is_controller(i)))
                for i in range(self.pygame.joystick.get_count())]

    def _connect(self) -> None:
        numbers = [self.index] if self.index is not None else range(self._sdl.get_count())
        for i in numbers:
            if i < self._sdl.get_count() and self._sdl.is_controller(i):
                self.pad = self._sdl.Controller(i)
                self.name = str(self.pad.name)
                return

    def show(self, text: str) -> None:
        """Text im kleinen Fenster anzeigen (nur wenn es eins gibt)."""
        if getattr(self, "font", None) is None:
            return
        self.screen.fill((20, 24, 30))
        for i, line in enumerate(text.split("\n")):
            self.screen.blit(self.font.render(line, True, (230, 235, 240)), (10, 10 + 26 * i))
        self.pygame.display.flip()

    def raw_axes(self) -> dict[str, float]:
        """Alle Achsen von -1 bis 1 (zum Prüfen, ob eine Achse nicht in der Mitte steht)."""
        pg = self.pygame
        names = ("LEFTX", "LEFTY", "RIGHTX", "RIGHTY", "TRIGGERLEFT", "TRIGGERRIGHT")
        if self.pad is None:
            return {}
        return {n: self.pad.get_axis(getattr(pg, f"CONTROLLER_AXIS_{n}")) / 32767.0 for n in names}

    def read(self) -> PadState | None:
        pg = self.pygame
        pg.event.get()  # Warteschlange leeren (holt auch neue Werte), sonst läuft sie voll und alles wird langsam
        if self.pad is None or not self.pad.attached():
            self.pad = None
            self._connect()
            return None
        axis = lambda a: self.pad.get_axis(a) / 32767.0  # noqa: E731
        button = self.pad.get_button
        pressed = {name for name, b in (("not_aus", pg.CONTROLLER_BUTTON_B), ("ende", pg.CONTROLLER_BUTTON_START),
                                        ("k_hoch", pg.CONTROLLER_BUTTON_RIGHTSHOULDER),
                                        ("k_runter", pg.CONTROLLER_BUTTON_LEFTSHOULDER)) if button(b)}
        # SDL: Stick nach vorne = negative y-Achse
        return PadState(forward=-axis(pg.CONTROLLER_AXIS_LEFTY), turn=axis(pg.CONTROLLER_AXIS_RIGHTX),
                        buttons=frozenset(pressed))


def describe(state: PadState | None) -> str:
    """Eine Zeile für das Testprogramm: was gerade vom Controller ankommt."""
    if state is None:
        return "Controller weg (nicht verbunden)"
    buttons = ", ".join(sorted(state.buttons)) or "-"
    return f"vor {state.forward:+.2f}  drehen {state.turn:+.2f}  Tasten: {buttons}"


def main(argv=None) -> int:
    """Controller prüfen: zeigt 20 s lang, was ankommt. Sticks bewegen, Tasten drücken."""
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Gamecontroller prüfen")
    parser.add_argument("--nummer", type=int, help="dieses Gerät nehmen (Nummer aus der Liste)")
    parser.add_argument("--fenster", action="store_true", help="mit kleinem Fenster lesen (falls ohne nichts ankommt)")
    parser.add_argument("--sekunden", type=float, default=20.0)
    args = parser.parse_args(argv)
    try:
        pad = PygamePad(index=args.nummer, window=args.fenster)
    except RuntimeError as error:
        print(error)
        return 2
    print("Gefundene Geräte:")
    for i, name, is_pad in pad.devices():
        print(f"  {i}: {name}  ({'Gamecontroller' if is_pad else 'kein Gamecontroller'})")
    print(f"Verwendet: {pad.name}")
    print("Ruhig liegen lassen, dann Sticks bewegen und Tasten drücken (Strg+C beendet):")
    start = time.monotonic()
    try:
        while time.monotonic() - start < args.sekunden:
            state = pad.read()
            axes = "  ".join(f"{k} {v:+.2f}" for k, v in pad.raw_axes().items())
            print(f"{describe(state)}   |   {axes}", flush=True)
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
