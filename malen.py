"""Strecke mit der Maus malen: statt Papier und Webcam zeichnet man die Runde direkt am Bildschirm.

Ablauf: linke Maustaste gedrueckt halten und eine geschlossene Runde malen, loslassen = fertig.
Aus dem Strich wird (wie beim Scan) eine Strasse mit fester Breite, Start und Checkpoints (Datei gemalt.png/.json).
Rechtsklick = nochmal von vorn, Backspace = abbrechen.
"""
import math
import sys

import numpy as np
import pygame

import scan
import train
from train import schreibe, GOLD, GRUEN, ROT, TEXT, GRAU, DUNKEL

NAME = "gemalt"
MIN_ABSTAND = 5          # Mauspunkte naeher als so viele Pixel werden ignoriert
MIN_LAENGE = 900         # kuerzere Striche sind keine Strecke
RAND = scan.STRASSENBREITE // 2 + 6   # Abstand zum Bildrand, damit die Strasse im Bild bleibt


def _gleichmaessig(punkte, anzahl):
    """Geschlossene Linie in `anzahl` gleich weit entfernte Punkte aufteilen."""
    p = np.vstack([punkte, punkte[:1]])
    weg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    ziele = np.linspace(0, weg[-1], anzahl, endpoint=False)
    return np.stack([np.interp(ziele, weg, p[:, 0]), np.interp(ziele, weg, p[:, 1])], axis=1)


def strecke_aus_punkten(roh, name=NAME):
    """Mauspunkte (Liste von (x, y)) -> Strecke speichern. Wirft scan.ScanFehler mit einem Satz fuer Besucher."""
    p = np.array(roh, dtype=np.float64)
    laenge = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum()
    if len(p) < 10 or laenge < MIN_LAENGE:
        raise scan.ScanFehler("Der Strich ist zu kurz. Male eine ganze Runde.")
    # gleichmaessig verteilen, runden (gleitender Mittelwert rundherum), im Bild halten
    p = _gleichmaessig(p, scan.PUNKTE)
    k = 6
    erweitert = np.vstack([p[-k:], p, p[:k]])
    kern = np.ones(2 * k + 1) / (2 * k + 1)
    p = np.stack([np.convolve(erweitert[:, j], kern, mode="same")[k:-k] for j in (0, 1)], axis=1)
    p = _gleichmaessig(p, scan.PUNKTE)
    p[:, 0] = np.clip(p[:, 0], RAND, scan.BREITE - RAND)
    p[:, 1] = np.clip(p[:, 1], RAND, scan.HOEHE - RAND)
    linie = [(float(x), float(y)) for x, y in p]
    if scan.zu_eng(linie):
        raise scan.ScanFehler("Die Strecke kreuzt sich oder ist irgendwo zu eng. Male sie nochmal mit mehr Platz.")
    scan.speichere_strecke(linie, name)   # Start = Anfang des Strichs, Fahrtrichtung = Malrichtung
    return name


def _zeichne(punkte, meldung, farbe):
    f = train.fenster
    f.fill((30, 90, 45))
    if len(punkte) > 1:
        pygame.draw.lines(f, (70, 70, 78), False, punkte, scan.STRASSENBREITE)
        for p in punkte[::3]:
            pygame.draw.circle(f, (70, 70, 78), p, scan.STRASSENBREITE // 2)
        pygame.draw.lines(f, (235, 235, 235), False, punkte, 2)
    if punkte:
        pygame.draw.circle(f, GOLD, punkte[0], 9)   # hier ist der Start
    x0 = scan.BREITE + 20
    pygame.draw.rect(f, (14, 14, 20), (scan.BREITE, 0, train.PANEL, scan.HOEHE))
    schreibe("Strecke malen", (x0, 20), train.font_gross)
    for i, z in enumerate(["1  Maustaste gedrückt halten", "2  Eine ganze Runde malen", "3  Loslassen: es geht los"]):
        schreibe(z, (x0, 110 + i * 40), train.font, TEXT)
    pygame.draw.rect(f, DUNKEL, (x0, 270, train.PANEL - 40, 150), border_radius=10)
    zeilen, aktuell = [], ""
    for wort in meldung.split():
        if train.font.size(aktuell + " " + wort)[0] > train.PANEL - 70:
            zeilen.append(aktuell)
            aktuell = wort
        else:
            aktuell = (aktuell + " " + wort).strip()
    zeilen.append(aktuell)
    for i, zeile in enumerate(zeilen[:4]):
        schreibe(zeile, (x0 + 12, 282 + i * 30), train.font, farbe)
    schreibe("Rechtsklick = von vorn", (x0, 560), train.font_klein, GRAU)
    schreibe("Backspace = abbrechen", (x0, 585), train.font_klein, GRAU)
    pygame.display.flip()


def zeichne():
    """Mal-Bildschirm. Gibt den Streckennamen zurueck, oder None bei Abbruch (Backspace)."""
    uhr = pygame.time.Clock()
    punkte, malt = [], False
    meldung, farbe = "Der gelbe Punkt ist der Start, dort geht es los.", TEXT
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_BACKSPACE:
                return None
            if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                pygame.display.toggle_fullscreen()
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 3:
                punkte, malt = [], False
                meldung, farbe = "Nochmal von vorn.", TEXT
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[0] < scan.BREITE:
                punkte, malt = [e.pos], True
            elif e.type == pygame.MOUSEMOTION and malt and e.pos[0] < scan.BREITE:
                if math.dist(e.pos, punkte[-1]) >= MIN_ABSTAND:
                    punkte.append(e.pos)
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and malt:
                malt = False
                try:
                    return strecke_aus_punkten(punkte)
                except scan.ScanFehler as fehler:
                    meldung, farbe = str(fehler), ROT
                    punkte = []
        _zeichne(punkte, meldung, farbe)
        uhr.tick(60)
