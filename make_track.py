"""Erzeugt eine Teststrecke als Pixelmaske (weiss = Strasse, schwarz = Wand).

Dazu eine JSON mit Startposition, Startwinkel und Checkpoints.
Spaeter liefert der OpenCV-Scan genau so ein Bild.
"""
import json
import math
import cv2
import numpy as np

BREITE, HOEHE = 1000, 700
STRASSENBREITE = 56      # Pixel
CHECKPOINT_ABSTAND = 6   # dichtere Checkpoints


def mittellinie(n=240, schwer=False):
    """Geschlossene, verbeulte Kurve um die Bildmitte. schwer=True: mehr und engere Kurven."""
    punkte = []
    for i in range(n):
        t = 2 * math.pi * i / n
        r = 1 + 0.22 * math.sin(2 * t) + 0.14 * math.cos(3 * t) + 0.09 * math.sin(5 * t)
        if schwer:
            r += 0.10 * math.cos(7 * t) + 0.07 * math.sin(9 * t)
        sx, sy = (335, 210) if schwer else (380, 240)   # schwere Strecke etwas kleiner, passt sonst nicht ins Bild
        x = BREITE / 2 + sx * r * math.cos(t)
        y = HOEHE / 2 + sy * r * math.sin(t)
        punkte.append((x, y))
    return punkte


def erstelle(name="track1", schwer=False, breite=STRASSENBREITE):
    linie = mittellinie(schwer=schwer)
    bild = np.zeros((HOEHE, BREITE), dtype=np.uint8)
    pts = np.array(linie, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(bild, [pts], isClosed=True, color=255, thickness=breite)
    cv2.imwrite(f"{name}.png", bild)

    start = linie[0]
    nxt = linie[1]
    winkel = math.degrees(math.atan2(nxt[1] - start[1], nxt[0] - start[0]))
    checkpoints = [list(linie[i]) for i in range(CHECKPOINT_ABSTAND, len(linie), CHECKPOINT_ABSTAND)]
    checkpoints.append(list(linie[0]))  # Ziel = Start, schliesst die Runde
    with open(f"{name}.json", "w") as f:
        json.dump({"start": list(start), "winkel": winkel, "checkpoints": checkpoints}, f)
    print(f"{name}.png + {name}.json erstellt, {len(checkpoints)} Checkpoints")


if __name__ == "__main__":
    erstelle("track1")
    erstelle("track2", schwer=True, breite=40)   # schmaler und kurviger
