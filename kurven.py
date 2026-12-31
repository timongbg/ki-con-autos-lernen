"""Kurven einer Strecke finden und in Fahrtrichtung nummerieren (1, 2, 3 ...), damit man eine Kurve beim Namen nennen kann:
Zahl tippen = genau diese Kurve neu ueben (Station 2 und Duell).

Eine Kurve ist eine Folge von Streckenpunkten, an denen die Strasse in dieselbe Richtung abbiegt und zusammen um mindestens
MIN_GRAD. Die Schwellen sind unsere Wahl: So werden aus den 40 Punkten einer Strecke die Kurven, die man auch mit dem Auge
als Kurve sieht (bei den Teststrecken 4 bis 7).
"""
import math

MIN_KNICK = 10      # so viel Grad muss die Strasse an einem Punkt abbiegen, damit er zur Kurve zaehlt
MIN_GRAD = 60       # so viel Grad insgesamt, sonst ist es nur ein Schlenker
LUECKE = 1          # so viele fast gerade Punkte duerfen mitten in einer Kurve liegen
ANLAUF = 4          # beim Ueben startet man so viele Punkte vor der Kurve (wie beispiele.VOR_DEM_CRASH)


def _punkte(strecke):
    return [tuple(strecke.start)] + [tuple(c) for c in strecke.checkpoints[:-1]]


def _knicke(p):
    """Richtungsaenderung in Grad an jedem Punkt (rundherum)."""
    n = len(p)
    w = []
    for i in range(n):
        a = math.atan2(p[i][1] - p[i - 1][1], p[i][0] - p[i - 1][0])
        b = math.atan2(p[(i + 1) % n][1] - p[i][1], p[(i + 1) % n][0] - p[i][0])
        w.append(math.degrees((b - a + math.pi) % (2 * math.pi) - math.pi))
    return w


def finde(strecke):
    """Liste in Fahrtrichtung: je Kurve {"nr", "start" (Startpunkt zum Ueben), "mitte" (Punkt fuer die Zahl), "grad"}."""
    p = _punkte(strecke)
    n, w = len(p), _knicke(p)
    # an einer geraden Stelle beginnen, damit keine Kurve am Listenende zerschnitten wird
    anfang = min(range(n), key=lambda i: abs(w[i]) + abs(w[i - 1]))
    gruppen, gruppe, luecke = [], [], 0
    for k in range(n):
        i = (anfang + k) % n
        passt = abs(w[i]) >= MIN_KNICK and (not gruppe or w[i] * w[gruppe[0]] > 0)
        if passt:
            gruppe.append(i)
            luecke = 0
        elif gruppe and abs(w[i]) < MIN_KNICK and luecke < LUECKE:
            luecke += 1
        else:
            gruppen.append(gruppe)
            gruppe, luecke = ([i], 0) if abs(w[i]) >= MIN_KNICK else ([], 0)
    gruppen.append(gruppe)
    kurven = []
    for g in gruppen:
        grad = sum(w[i] for i in g)
        if g and abs(grad) >= MIN_GRAD:
            kurven.append({"erster": g[0], "letzter": g[-1], "mitte": p[g[len(g) // 2]], "grad": grad})
    kurven.sort(key=lambda k: k["erster"])   # ab Start gezaehlt
    for nr, k in enumerate(kurven, 1):
        k["nr"] = nr
        k["start"] = max(0, k["erster"] - ANLAUF)
    return kurven[:9]   # mehr Ziffern gibt es nicht


def gedrueckt(tasten, kurven):
    """Die Kurve, deren Zahl gerade getippt wurde (oder None). tasten: pygame-Tastencodes."""
    import pygame
    for t in tasten:
        nr = t - pygame.K_0 if pygame.K_1 <= t <= pygame.K_9 else (t - pygame.K_KP1 + 1 if pygame.K_KP1 <= t <= pygame.K_KP9 else 0)
        if 0 < nr <= len(kurven):
            return kurven[nr - 1]
    return None


def male(kurven, markiert=None):
    """Die Zahlen auf die Strecke malen. markiert: Nummer der gewaehlten Kurve (gold ausgefuellt)."""
    import pygame
    import train
    for k in kurven:
        x, y = int(k["mitte"][0]), int(k["mitte"][1])
        an = k["nr"] == markiert
        pygame.draw.circle(train.fenster, train.GOLD if an else (16, 17, 24), (x, y), 13)
        pygame.draw.circle(train.fenster, train.GOLD, (x, y), 13, 2)
        train.schreibe_mittig(str(k["nr"]), x, y - 11, train.font_fett, (16, 17, 24) if an else train.TEXT)
