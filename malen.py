"""Strecke mit der Maus malen: statt Papier und Webcam zeichnet man die Runde direkt am Bildschirm.

Ablauf: linke Maustaste gedrueckt halten und eine geschlossene Runde malen, loslassen = fertig.
Aus dem Strich wird (wie beim Scan) eine Strasse in der gewaehlten Breite, Start und Checkpoints (Datei gemalt.png/.json).
Rechtsklick = nochmal von vorn, Backspace = abbrechen.
"""
import math
import sys

import numpy as np
import pygame

import grafik
import scan
import stationen
import train
from train import schreibe, GOLD, ROT, TEXT, GRAU

NAME = "gemalt"
MIN_ABSTAND = 5          # Mauspunkte naeher als so viele Pixel werden ignoriert
MIN_LAENGE = 900         # kuerzere Striche sind keine Strecke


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
    rand = scan.STRASSENBREITE // 2 + 6   # Abstand zum Bildrand, damit die Strasse im Bild bleibt
    p[:, 0] = np.clip(p[:, 0], rand, scan.BREITE - rand)
    p[:, 1] = np.clip(p[:, 1], rand, scan.HOEHE - rand)
    linie = [(float(x), float(y)) for x, y in p]
    if scan.zu_eng(linie):
        raise scan.ScanFehler("Die Strecke kreuzt sich oder ist irgendwo zu eng. Male sie nochmal mit mehr Platz.")
    scan.speichere_strecke(linie, name)   # Start = Anfang des Strichs, Fahrtrichtung = Malrichtung
    return name


def breiten_felder(y):
    """Die drei Knoepfe schmal, normal, breit im Streifen rechts: [(Name, Taste, Rechteck)]."""
    x0, b = scan.BREITE + 16, train.PANEL - 32
    w = (b - 32 - 16) // 3
    return [(name, taste, pygame.Rect(x0 + 16 + i * (w + 8), y + 38, w, 58))
            for i, (name, taste) in enumerate(zip(scan.BREITEN, (pygame.K_1, pygame.K_2, pygame.K_3)))]


def zeichne_breiten(y):
    """Kasten "Straßenbreite": jeder Knopf zeigt ein Stueck Strasse in der echten Breite."""
    train.karte(scan.BREITE + 16, y, train.PANEL - 32, 108, "Straßenbreite")
    for i, (name, _, r) in enumerate(breiten_felder(y)):
        an = scan.STRASSENBREITE == scan.BREITEN[name]
        pygame.draw.rect(train.fenster, (52, 56, 72) if an else (30, 32, 42), r, border_radius=6)
        pygame.draw.line(train.fenster, (150, 154, 166), (r.x + 12, r.y + 17), (r.right - 12, r.y + 17), scan.BREITEN[name] // 3)
        pygame.draw.rect(train.fenster, GOLD if an else train.KANTE, r, 2, border_radius=6)
        train.schreibe_mittig(f"{i + 1} {name}", r.centerx, r.y + 33, train.font_klein, TEXT if an else GRAU)


def breite_geklickt(e, y):
    """Maus oder Taste 1 bis 3: Breite umstellen. Gibt True zurueck, wenn das Ereignis hierher gehoerte."""
    for name, taste, r in breiten_felder(y):
        if (e.type == pygame.KEYDOWN and stationen.ZIFFERNBLOCK.get(e.key, e.key) == taste) or (e.type == pygame.MOUSEBUTTONDOWN and e.button == 1
                                                             and r.collidepoint(e.pos)):
            scan.waehle_breite(name)
            return True
    return False


BREITE_Y = 318   # Kasten Strassenbreite im Mal-Bildschirm
_rasen = None


def _zeichne(punkte, meldung, farbe):
    global _rasen
    f = train.fenster
    if _rasen is None:
        _rasen = pygame.surfarray.make_surface(grafik.rasen(scan.HOEHE, scan.BREITE).transpose(1, 0, 2)).convert()
    f.fill(train.HG)
    f.blit(_rasen, (0, 0))
    if len(punkte) > 1:
        # Vorschau wie die echte Strasse: weisser Rand, Asphalt, Mittellinie gestrichelt
        for farbe_s, breite in (((236, 236, 232), scan.STRASSENBREITE + 4), ((66, 69, 74), scan.STRASSENBREITE)):
            pygame.draw.lines(f, farbe_s, False, punkte, breite)
            for p in punkte[::2]:
                pygame.draw.circle(f, farbe_s, p, breite // 2)
        for i in range(0, len(punkte) - 1, 4):
            pygame.draw.line(f, (200, 200, 196), punkte[i], punkte[i + 1], 2)
    if not punkte:
        _beispiel(f)
    if punkte:
        x, y = punkte[0]
        for i in range(4):   # Start als kleines Schachbrett
            for j in range(4):
                pygame.draw.rect(f, (245, 245, 245) if (i + j) % 2 == 0 else (20, 20, 22), (x - 8 + i * 4, y - 8 + j * 4, 4, 4))
        pygame.draw.circle(f, GOLD, (x, y), 13, 3)
    x0, b = scan.BREITE + 16, train.PANEL - 32
    pygame.draw.rect(f, train.HG, (scan.BREITE, 0, train.PANEL, scan.HOEHE))
    schreibe("STRECKE MALEN", (x0 + 2, 4), train.font_gross)
    schreibe("Mit der Maus eine Runde zeichnen", (x0 + 4, 60), train.font_klein, GRAU)
    train.karte(x0, 92, b, 214, "So geht's")
    for i, (z, klein) in enumerate([("Maus halten und malen", "Wo du anfängst, ist der Start."),
                                    ("Nicht kreuzen, nicht zu eng", "Zwei Stellen brauchen Abstand."),
                                    ("Loslassen", "Dann geht es los.")]):
        schreibe(str(i + 1), (x0 + 16, 130 + i * 58), train.font, GOLD)
        schreibe(z, (x0 + 40, 130 + i * 58), train.font, TEXT)
        schreibe(klein, (x0 + 40, 156 + i * 58), train.font_klein, GRAU)
    if meldung:
        train.karte(x0, 438, b, 150, "Hinweis")
        train.textblock(meldung, x0 + 16, 476, b - 32, train.font, farbe, 28, 3)
    zeichne_breiten(BREITE_Y)
    train.leiste([("Maus links", "malen"), ("1 2 3", "Breite"), ("Maus rechts", "von vorn"), ("Rück", "abbrechen"), ("Esc", "Ende")],
                 legende=False)
    pygame.display.flip()


_BEISPIEL = None


def _beispiel(f):
    """Gestrichelte Beispiel-Runde auf leerem Rasen: zeigt, wie gross und wie geschlossen eine Strecke sein soll.
    Verschwindet, sobald man malt."""
    global _BEISPIEL
    if _BEISPIEL is None:
        mx, my = scan.BREITE / 2, scan.HOEHE / 2
        def r(t):   # Radius schwankt: Kurven wie bei einer echten Strecke statt einer glatten Ellipse
            return 1 + 0.16 * math.sin(3 * t) + 0.07 * math.cos(5 * t)
        punkte = [(mx + 320 * r(t) * math.cos(t), my + 205 * r(t) * math.sin(t))
                  for t in (2 * math.pi * i / 120 for i in range(121))]
        _BEISPIEL = pygame.Surface((scan.BREITE, scan.HOEHE), pygame.SRCALPHA)
        for i in range(0, 120, 2):
            pygame.draw.line(_BEISPIEL, (255, 255, 255, 110), punkte[i], punkte[i + 1], 4)
        x, y = punkte[0]
        pygame.draw.circle(_BEISPIEL, (255, 255, 255, 160), (int(x), int(y)), 9, 3)
        _BEISPIEL.blit(train.text_bild("Start", train.font_klein, (255, 255, 255)), (int(x) + 16, int(y) - 12))
        text = "Beispiel: etwa so groß, als geschlossene Runde"
        _BEISPIEL.blit(train.text_bild(text, train.font_klein, (255, 255, 255)),
                       (int(mx - train.font_klein.size(text)[0] / 2), int(my - 10)))
    f.blit(_BEISPIEL, (0, 0))


def zeichne(name=NAME):
    """Mal-Bildschirm. Gibt den Streckennamen zurueck, oder None bei Abbruch (Backspace)."""
    uhr = pygame.time.Clock()
    punkte, malt = [], False
    meldung, farbe = "", TEXT
    zuletzt = pygame.time.get_ticks()
    while True:
        if pygame.time.get_ticks() - zuletzt > stationen.LEERLAUF * 1000:
            raise stationen.Leerlauf
        for e in pygame.event.get():
            if e.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
                zuletzt = pygame.time.get_ticks()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE and train.esc_zum_menue:
                raise stationen.ZumMenue
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_BACKSPACE:
                return None
            if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                train.vollbild()
            if not malt and breite_geklickt(e, BREITE_Y):
                continue
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 3:
                punkte, malt = [], False
                meldung, farbe = "Nochmal von vorn.", TEXT
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[0] < scan.BREITE and e.pos[1] < scan.HOEHE:
                punkte, malt = [e.pos], True
            elif e.type == pygame.MOUSEMOTION and malt and e.pos[0] < scan.BREITE and e.pos[1] < scan.HOEHE:
                if math.dist(e.pos, punkte[-1]) >= MIN_ABSTAND:
                    punkte.append(e.pos)
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and malt:
                malt = False
                try:
                    return strecke_aus_punkten(punkte, name)
                except scan.ScanFehler as fehler:
                    meldung, farbe = str(fehler), ROT
                    punkte = []
                except OSError as fehler:   # z. B. Virenscanner oder Cloud-Sync sperrt die Datei
                    print("Strecke nicht gespeichert:", fehler)
                    meldung, farbe = "Speichern ging nicht. Bitte nochmal malen.", ROT
                    punkte = []
        _zeichne(punkte, meldung, farbe)
        uhr.tick(60)
