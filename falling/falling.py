"""Shelf fall detector. Positions are fractions of frame height, positive down."""
from dataclasses import dataclass


@dataclass
class Track:
    start: float
    anchor: float
    last: float
    y: float
    armed: bool = False
    steps: int = 0


class FallDetector:
    def __init__(self, shelf=0.5, drop=0.12, speed=0.5, stable=0.5, gap=0.35):
        self.shelf = shelf
        self.drop = drop
        self.speed = speed
        self.stable = stable
        self.gap = gap
        self.tracks = {}

    def expire(self, now):
        for key, track in list(self.tracks.items()):
            if now - track.last > self.gap:
                del self.tracks[key]

    def update(self, key, now, y, bottom):
        """Return state, vertical speed and a one-shot event for one observation."""
        t = self.tracks.get(key)
        on_shelf = abs(bottom - self.shelf) <= 0.05
        if t is None or not 0 < now - t.last <= self.gap:
            t = self.tracks[key] = Track(now, y, now, y)
        dt = now - t.last
        vy = (y - t.y) / dt if dt else 0.0
        t.last, t.y = now, y

        if not t.armed:
            if not on_shelf or abs(y - t.anchor) > 0.025:
                t.start, t.anchor = now, y
            elif now - t.start >= self.stable:
                t.armed = True
            return ("READY" if t.armed else "WAIT"), vy, False

        if vy >= self.speed:
            t.steps += 1
        elif on_shelf and abs(y - t.anchor) <= 0.025:
            t.steps = 0
            return "READY", vy, False
        else:
            t.armed, t.steps = False, 0
            t.start, t.anchor = now, y
            return "WAIT", vy, False

        if t.steps >= 2 and y - t.anchor >= self.drop and y > self.shelf:
            t.armed, t.steps = False, 0
            t.start, t.anchor = now, y
            return "FALL", vy, True
        return "MOVING", vy, False
