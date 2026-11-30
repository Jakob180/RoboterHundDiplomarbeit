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

    def __init__(self) -> None:
        # kein Fenster nötig; Controller auch lesen, wenn ein anderes Fenster (MuJoCo) vorne ist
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
        sdl_controller.init()
        self._sdl = sdl_controller
        self.pad = None
        self._connect()
        if self.pad is None:
            raise RuntimeError("Kein Controller gefunden. Mit USB anstecken oder per Bluetooth koppeln.")

    def _connect(self) -> None:
        for i in range(self._sdl.get_count()):
            if self._sdl.is_controller(i):
                self.pad = self._sdl.Controller(i)
                self.name = self.pad.name
                return

    def read(self) -> PadState | None:
        pg = self.pygame
        pg.event.pump()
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
