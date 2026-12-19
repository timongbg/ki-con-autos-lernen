"""Grafik: Rennstrecke und Autos zeichnen (nur das Aussehen, die Simulation steht in sim.py).

Vorbild sind Luftbilder echter Rennstrecken:
  - weisse Linie = Streckenbegrenzung (wie in der Formel 1: wer drueber ist, ist raus)
  - rot-weisse Randsteine (Curbs) nur in Kurven, nicht rundherum
  - Kiesbett aussen in engen Kurven, dahinter Reifenstapel
  - gemaehter Rasen in Streifen, Baeume, eine Tribuene an der Start-Ziel-Geraden
Alles wird aus der Pixelmaske der Strecke und ihrer Mittellinie berechnet. So passt das Bild
zu jeder Strecke, auch zu gemalten und gescannten, und Bild und Kollision stimmen genau ueberein.
Die Umgebung ist absichtlich gedeckt (wenig Farbe), damit die bunten Autos am meisten auffallen.
"""
import os

import cv2
import numpy as np

# ---------- Farben (RGB) ----------
RASEN = np.array((62, 112, 58), np.float32)
RASEN_STREIFEN = 0.04         # Maehstreifen: so viel heller/dunkler
ASPHALT = np.array((66, 69, 74), np.float32)
ASPHALT_MITTE = np.array((56, 58, 63), np.float32)   # in der Mitte etwas dunkler (Gummiabrieb)
LINIE_WEISS = np.array((236, 236, 232), np.float32)
CURB_ROT = np.array((206, 38, 44), np.float32)
CURB_WEISS = np.array((240, 240, 236), np.float32)
KIES = np.array((196, 178, 138), np.float32)
REIFEN = np.array((30, 30, 33), np.float32)

CURB_BREITE = 5               # Pixel, ausserhalb der Strasse
CURB_LAENGE = 8               # Laenge eines roten bzw. weissen Stuecks entlang der Strecke
KURVE_AB = 1 / 140            # Kruemmung (1/Radius in Pixel), ab der es eine Kurve mit Curbs ist
KURVE_STARK = 1 / 70          # ab hier volles Kiesbett
KIES_MAX = 26                 # so breit wird das Kiesbett in den engsten Kurven


# ---------- Mittellinie ----------
def _catmull_rom(punkte, pro_stueck=16):
    """Geschlossene, glatte Kurve durch alle Punkte (Catmull-Rom-Spline)."""
    p = np.asarray(punkte, np.float64)
    n = len(p)
    t = np.linspace(0, 1, pro_stueck, endpoint=False)[:, None]
    teile = []
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        teile.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                            + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.vstack(teile)


def _gleichmaessig(p, abstand=1.0):
    """Geschlossene Linie in Punkte mit gleichem Abstand (ca. 1 Pixel) aufteilen."""
    zu = np.vstack([p, p[:1]])
    weg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(zu, axis=0), axis=1))])
    ziele = np.arange(0, weg[-1], abstand)
    return np.stack([np.interp(ziele, weg, zu[:, 0]), np.interp(ziele, weg, zu[:, 1])], axis=1)


def mittellinie(strecke):
    """Mittellinie als dichte Punktliste (1 Pixel Abstand), in Fahrtrichtung, Start = erster Punkt."""
    punkte = [strecke.start] + [c for c in strecke.checkpoints[:-1]]
    if strecke.rueckwaerts:
        punkte = [strecke.start] + punkte[1:][::-1]
    return _gleichmaessig(_catmull_rom(punkte))


def _glatt_ring(werte, breite):
    """Gleitender Mittelwert rundherum (die Strecke ist ein Ring)."""
    k = max(1, int(breite))
    erweitert = np.concatenate([werte[-k:], werte, werte[:k]])
    return np.convolve(erweitert, np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]


def _richtung_und_kurven(linie):
    """Tangente (Einheitsvektor) und Kruemmung mit Vorzeichen fuer jeden Punkt der Mittellinie."""
    vor = np.roll(linie, -3, axis=0) - np.roll(linie, 3, axis=0)
    tangente = vor / np.maximum(np.linalg.norm(vor, axis=1, keepdims=True), 1e-9)
    winkel = np.unwrap(np.arctan2(tangente[:, 1], tangente[:, 0]))
    dreh = np.diff(np.concatenate([winkel, winkel[:1] + (winkel[-1] - winkel[0] + (winkel[1] - winkel[0]))]))
    dreh = (dreh + np.pi) % (2 * np.pi) - np.pi
    return tangente, _glatt_ring(dreh, 18)   # Bogenlaenge 1 Pixel: Winkelaenderung pro Pixel = Kruemmung


def _glatt_schritt(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------- Strecke ----------
def rasen(h, w, seed=1):
    """Nur der Rasen mit Maehstreifen (z.B. als Malflaeche), RGB uint8."""
    zufall = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bahnen = np.where(((xx * 0.8 + yy * 0.6) // 46) % 2 == 0, 1 + RASEN_STREIFEN, 1 - RASEN_STREIFEN)
    flecken = cv2.resize(zufall.normal(0, 1, (h // 40 + 2, w // 40 + 2)).astype(np.float32), (w, h),
                         interpolation=cv2.INTER_CUBIC)
    bild = RASEN[None, None, :] * (bahnen * (1 + 0.05 * flecken))[..., None]
    bild += zufall.normal(0, 3.2, (h, w, 1)).astype(np.float32)
    bild = np.clip(bild, 0, 255).astype(np.uint8)
    _vignette(bild)
    return bild


def baue_streckenbild(strecke, seed=1):
    """Fertiges Streckenbild als RGB-Array (Hoehe x Breite x 3, uint8)."""
    maske = strecke.maske.astype(np.uint8)
    h, w = maske.shape
    zufall = np.random.default_rng(seed)
    strasse = maske > 0
    linie = mittellinie(strecke)
    tangente, kruemmung = _richtung_und_kurven(linie)
    s_laenge = np.arange(len(linie), dtype=np.float32)

    # Fuer jedes Pixel: naechster Punkt der Mittellinie (OpenCV-Abstandstransformation mit Beschriftung)
    punkte_bild = np.full((h, w), 255, np.uint8)
    xi = np.clip(np.round(linie[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(linie[:, 1]).astype(int), 0, h - 1)
    punkte_bild[yi, xi] = 0
    _, label = cv2.distanceTransformWithLabels(punkte_bild, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zuordnung = np.zeros(label.max() + 1, np.int64)
    zuordnung[label[yi, xi]] = np.arange(len(linie))
    naechster = zuordnung[label]                       # Index des naechsten Mittellinien-Punkts

    # Abstand zum Strassenrand: innen (auf der Strasse) und aussen (daneben)
    innen = cv2.distanceTransform(maske, cv2.DIST_L2, 5)
    aussen = cv2.distanceTransform(1 - maske, cv2.DIST_L2, 5)

    # Liegt ein Pixel auf der Innen- oder Aussenseite der Kurve?
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = tangente[naechster]
    dx, dy = xx - linie[naechster, 0], yy - linie[naechster, 1]
    seite = np.sign(t[..., 0] * dy - t[..., 1] * dx)   # links oder rechts der Fahrtrichtung
    k = kruemmung[naechster]
    aussenseite = (seite * np.sign(k)) < 0
    kurve = _glatt_schritt(KURVE_AB * 0.85, KURVE_AB * 1.15, np.abs(k))      # 0 = gerade, 1 = Kurve
    # Kiesbett: Enge der Kurve, ueber 50 Pixel geglaettet, damit es weich anfaengt und aufhoert
    kies_staerke = _glatt_ring(_glatt_schritt(KURVE_AB, KURVE_STARK, np.abs(kruemmung)), 50)
    stark = kies_staerke[naechster]

    # 1) Rasen: Maehstreifen (breite schraege Bahnen) + grosse, weiche Flecken + feines Rauschen
    bahnen = np.where(((xx * 0.8 + yy * 0.6) // 46) % 2 == 0, 1 + RASEN_STREIFEN, 1 - RASEN_STREIFEN)
    flecken = cv2.resize(zufall.normal(0, 1, (h // 40 + 2, w // 40 + 2)).astype(np.float32), (w, h),
                         interpolation=cv2.INTER_CUBIC)
    bild = RASEN[None, None, :] * (bahnen * (1 + 0.05 * flecken))[..., None]
    bild += zufall.normal(0, 3.2, (h, w, 1)).astype(np.float32)

    # 2) Kiesbett aussen in engen Kurven (Breite waechst mit der Enge der Kurve), dahinter Reifenstapel
    kies_breite = KIES_MAX * stark
    # Form: aussen in der Kurve, mindestens 7 Pixel breit; Enden rund (Oeffnen) und weiche Kante (Weichzeichnen)
    kies_form = ((~strasse) & aussenseite & (kies_breite > 7) & (aussen < CURB_BREITE + kies_breite)).astype(np.uint8)
    kies_form = cv2.morphologyEx(kies_form, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    kies_anteil = cv2.GaussianBlur(kies_form.astype(np.float32), (0, 0), 1.0) * (~strasse)
    koernung = zufall.normal(0, 9, (h, w, 1)).astype(np.float32)
    kies_farbe = KIES + koernung
    kante = np.clip(1 - np.abs(aussen - (CURB_BREITE + kies_breite - 1)) / 1.2, 0, 1) * (kies_anteil > 0)
    kies_farbe = kies_farbe * (1 - 0.18 * kante[..., None])
    bild = bild * (1 - kies_anteil[..., None]) + kies_farbe * kies_anteil[..., None]
    kies = kies_anteil > 0.3
    kies_rand = kies

    # 3) Asphalt: in der Mitte dunkler (Abrieb), feine Koernung
    mitte = np.clip(innen / max(1.0, float(innen.max())), 0, 1)[..., None]
    asphalt = ASPHALT * (1 - mitte) + ASPHALT_MITTE * mitte + zufall.normal(0, 3.5, (h, w, 1)).astype(np.float32)
    bild[strasse] = asphalt[strasse]

    # 4) Weisse Linie innen am Rand (Streckenbegrenzung)
    weiss = strasse & (innen <= 2.6)
    bild[weiss] = LINIE_WEISS

    # 5) Curbs: aussen direkt an der Strasse, nur in Kurven, rot-weiss quer zur Fahrtrichtung
    curb = (~strasse) & (aussen <= CURB_BREITE) & (kurve > 0.5)
    stueck = (s_laenge[naechster] // CURB_LAENGE) % 2 == 0
    bild[curb & stueck] = CURB_ROT
    bild[curb & ~stueck] = CURB_WEISS
    # leichte Kante zwischen Curb und Rasen/Kies
    bild[(~strasse) & (np.abs(aussen - CURB_BREITE - 0.5) < 0.8) & (kurve > 0.5)] *= 0.75

    bild = np.clip(bild, 0, 255).astype(np.uint8)

    # 6) Deko mit Schatten: Reifenstapel, Baeume, Tribuene, Start-Ziel
    deko = _Deko(bild, zufall)
    _reifenstapel(deko, linie, kies_staerke, kruemmung, tangente, aussen, maske)
    _tribuene(deko, strecke, linie, tangente, kruemmung, aussen)
    _baeume(deko, aussen, kies | kies_rand, zufall)
    deko.fertig()
    _start_ziel(bild, strecke, linie, tangente, innen)
    _vignette(bild)
    return bild


class _Deko:
    """Sammelt Dinge, die einen Schatten werfen (Licht von oben links), und malt sie am Ende."""

    def __init__(self, bild, zufall):
        self.bild = bild
        self.zufall = zufall
        h, w = bild.shape[:2]
        self.schatten = np.zeros((h, w), np.uint8)
        self.ebenen = []   # (Funktion, die auf ein Bild malt)

    def kreis(self, mitte, radius, farbe, schatten=True):
        x, y = int(round(mitte[0] * 4)), int(round(mitte[1] * 4))
        if schatten:
            cv2.circle(self.schatten, (int(mitte[0] + radius * 0.45), int(mitte[1] + radius * 0.6)),
                       int(radius), 255, -1, cv2.LINE_AA)
        self.ebenen.append(lambda b: cv2.circle(b, (x, y), int(radius * 4), farbe, -1, cv2.LINE_AA, 2))

    def vieleck(self, punkte, farbe, schatten=True, hoehe=5):
        p = np.asarray(punkte, np.float64)
        if schatten:
            cv2.fillPoly(self.schatten, [np.round(p + (hoehe * 0.7, hoehe)).astype(np.int32)], 255, cv2.LINE_AA)
        q = np.round(p * 4).astype(np.int32)
        self.ebenen.append(lambda b: cv2.fillPoly(b, [q], farbe, cv2.LINE_AA, 2))

    def fertig(self):
        # Schatten weich machen und abdunkeln
        weich = cv2.GaussianBlur(self.schatten, (0, 0), 2.2).astype(np.float32) / 255
        self.bild[:] = np.clip(self.bild * (1 - 0.42 * weich[..., None]), 0, 255).astype(np.uint8)
        # Deko-Ebene mit weichen Kanten: alles in ein Bild mit Alphakanal (Koordinaten mit 2 Bit Nachkomma)
        h, w = self.bild.shape[:2]
        ebene = np.zeros((h, w, 4), np.uint8)
        for male in self.ebenen:
            male(ebene)
        a = ebene[..., 3:4].astype(np.float32) / 255
        self.bild[:] = (self.bild * (1 - a) + ebene[..., :3] * a).astype(np.uint8)


def _farbe(rgb, alpha=255):
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]), alpha)


def _reifenstapel(deko, linie, stark, kruemmung, tangente, aussen, maske):
    """Reifenstapel hinter dem Kiesbett in den engsten Kurven (Abstand zur Strasse wie das Kiesbett)."""
    n = len(linie)
    normale = np.stack([-tangente[:, 1], tangente[:, 0]], axis=1)
    h, w = maske.shape
    halbe = _strassen_halbbreite(aussen, maske)
    for i in range(0, n, 7):
        if stark[i] < 0.6:
            continue
        # aussen = entgegen der Kurvenrichtung
        richtung = -np.sign(kruemmung[i])
        abstand = halbe + CURB_BREITE + KIES_MAX * stark[i] + 5
        p = linie[i] + normale[i] * richtung * abstand
        x, y = int(p[0]), int(p[1])
        if not (4 <= x < w - 4 and 4 <= y < h - 4) or aussen[y, x] < abstand - halbe - 3:
            continue
        deko.kreis(p, 3.2, _farbe(REIFEN))
        deko.kreis(p, 1.3, _farbe((70, 70, 74)), schatten=False)


def _strassen_halbbreite(aussen, maske):
    innen = cv2.distanceTransform(maske, cv2.DIST_L2, 5)
    return float(np.percentile(innen[maske > 0], 99.5))


def _tribuene(deko, strecke, linie, tangente, kruemmung, aussen):
    """Tribuene an einer moeglichst geraden Stelle (zuerst nahe am Start), auf einer Seite, wo sie ganz frei steht."""
    h, w = aussen.shape
    halbe = _strassen_halbbreite(aussen, strecke.maske.astype(np.uint8))
    laenge, tiefe = 150, 26
    n = len(linie)
    gerade = _glatt_ring(np.abs(kruemmung), 75)                  # klein = gerade Strecke auf 150 Pixel
    abstand_start = np.minimum(np.arange(n), n - np.arange(n))
    reihenfolge = np.argsort(gerade + abstand_start * 1e-5)    # geradeste Stellen zuerst, bei Gleichstand nah am Start
    kandidaten = [0] + [int(i) for i in reihenfolge[::25][:40]]
    for i, seite in ((i, seite) for i in kandidaten for seite in (1, -1)):
        t = tangente[i]
        normale = np.array([-t[1], t[0]])
        mitte = linie[i] + normale * seite * (halbe + CURB_BREITE + 22 + tiefe / 2)
        ecken = [mitte + t * a * laenge / 2 + normale * seite * b * tiefe / 2 for a, b in
                 ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        probe = [mitte + t * a * laenge / 2 * f + normale * seite * b * tiefe / 2
                 for a in (-1, 1) for b in (-1, 1) for f in (0.5, 1)]
        probe += [mitte + t * a * laenge / 2 for a in np.linspace(-1, 1, 9)]
        if all(4 <= p[0] < w - 4 and 4 <= p[1] < h - 4 and aussen[int(p[1]), int(p[0])] > 16 for p in probe):
            deko.vieleck(ecken, (40, 42, 48, 255), hoehe=9)
            # Sitzreihen mit Zuschauern (bunte Punkte)
            for reihe in range(4):
                b = -0.75 + reihe * 0.42
                for j in range(int(laenge / 5) - 2):
                    a = -1 + (j + 1.5) * 5 / (laenge / 2)
                    p = mitte + t * a * laenge / 2 + normale * seite * b * tiefe / 2
                    farbe = deko.zufall.choice([(220, 60, 60), (240, 240, 240), (70, 120, 220), (240, 200, 60),
                                                (40, 40, 40), (200, 90, 160)])
                    deko.kreis(p, 1.35, _farbe(farbe), schatten=False)
            # Dach-Kante zur Strecke hin (rot)
            kante = [mitte + t * a * laenge / 2 + normale * seite * b * tiefe / 2 for a, b in
                     ((-1, -1), (1, -1), (1, -0.8), (-1, -0.8))]
            deko.vieleck(kante, (200, 16, 46, 255), schatten=False)
            return


def _baeume(deko, aussen, kies, zufall):
    """Baumgruppen im Rasen, nicht zu nah an der Strecke. Weiter weg mehr Baeume (rahmt die Strecke ein)."""
    h, w = aussen.shape
    raster = 30
    gruentoene = [(46, 88, 46), (52, 98, 50), (40, 80, 44), (58, 104, 54)]
    for gy in range(0, h, raster):
        for gx in range(0, w, raster):
            x = gx + zufall.uniform(0, raster)
            y = gy + zufall.uniform(0, raster)
            if not (0 <= x < w and 0 <= y < h):
                continue
            frei = aussen[int(y), int(x)]
            if frei < 52 or kies[int(y), int(x)]:
                continue
            chance = 0.10 + 0.55 * _glatt_schritt(60, 220, frei)
            if zufall.random() > chance:
                continue
            r = zufall.uniform(6, 11) * (0.8 + 0.4 * _glatt_schritt(60, 200, frei))
            if frei < 40 + r:
                continue
            ton = gruentoene[zufall.integers(len(gruentoene))]
            deko.kreis((x, y), r, _farbe(ton))
            # Krone: kleinere, hellere Kreise oben links (Licht von oben links)
            for _ in range(3):
                ox, oy = zufall.uniform(-0.45, 0.15) * r, zufall.uniform(-0.45, 0.15) * r
                hell = tuple(min(255, int(c * 1.18 + 6)) for c in ton)
                deko.kreis((x + ox, y + oy), r * zufall.uniform(0.45, 0.62), _farbe(hell), schatten=False)


def _start_ziel(bild, strecke, linie, tangente, innen):
    """Schachbrett-Linie quer ueber die ganze Strasse, Startplaetze dahinter, Pfeile in Fahrtrichtung."""
    h, w = bild.shape[:2]
    t = tangente[0]
    n = np.array([-t[1], t[0]])
    start = linie[0]
    halbe = float(innen[int(start[1]), int(start[0])]) + 1
    feld = 4.0
    # Schachbrett: 2 Reihen entlang t, quer ueber die ganze Breite
    for reihe in range(2):
        for spalte in range(int(-halbe // feld) - 1, int(halbe // feld) + 1):
            p0 = start + t * (reihe * feld - feld) + n * spalte * feld
            ecken = np.array([p0, p0 + t * feld, p0 + t * feld + n * feld, p0 + n * feld])
            farbe = (245, 245, 245) if (reihe + spalte) % 2 == 0 else (22, 22, 24)
            mitte = ecken.mean(axis=0)
            mx, my = int(mitte[0]), int(mitte[1])
            if 0 <= mx < w and 0 <= my < h and strecke.maske[my, mx]:
                cv2.fillPoly(bild, [np.round(ecken * 4).astype(np.int32)], farbe, cv2.LINE_AA, 2)
    # Startplaetze: kleine weisse Winkel hinter der Linie, versetzt links/rechts
    for i in range(4):
        seite = 1 if i % 2 == 0 else -1
        p = start - t * (18 + i * 16) + n * seite * halbe * 0.42
        a = p + n * 6
        b = p - n * 6
        c = b - t * 6
        cv2.polylines(bild, [np.round(np.array([c, b, a]) * 4).astype(np.int32)], False, (225, 225, 220),
                      1, cv2.LINE_AA, 2)


def _vignette(bild):
    """Raender leicht abdunkeln: lenkt den Blick zur Mitte (wie bei Fernsehbildern)."""
    h, w = bild.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    faktor = 1 - 0.22 * _glatt_schritt(0.75, 1.45, r)
    bild[:] = (bild * faktor[..., None]).astype(np.uint8)


# ---------- Autos ----------
# Farbpalette nach Okabe & Ito (farbenblind-sicher), etwas aufgehellt fuer den dunklen Asphalt.
# Jede Art (Spezies) bekommt eine Farbe: so sieht man die "Familien", die NEAT bildet.
ART_FARBEN = [(230, 159, 0), (86, 180, 233), (0, 178, 130), (240, 228, 66),
              (60, 130, 220), (230, 100, 20), (214, 130, 180), (245, 245, 245)]
ORDNER = os.path.dirname(os.path.abspath(__file__))
SKALA = 4                      # Vorlagen sind 4x so gross wie auf dem Bildschirm (weiche Kanten beim Drehen)
AUTO_LAENGE, AUTO_BREITE = 26, 13


def zeichne_auto_vorlagen():
    """Erzeugt zwei Bilder (4x Groesse, zeigt nach rechts): Lack (weiss, wird eingefaerbt) und Teile (fest).
    Form nach einem Formel-Auto von oben: Frontfluegel, Nase, Seitenkaesten, Cockpit mit Halo, Heckfluegel."""
    from PIL import Image, ImageDraw
    s = SKALA * 4    # noch feiner zeichnen, dann verkleinern
    B, H = AUTO_LAENGE * s, AUTO_BREITE * s

    def P(x, y):   # Koordinaten in "Auto-Pixeln" (26 x 13)
        return (x * s, y * s)

    lack = Image.new("RGBA", (B, H), (0, 0, 0, 0))
    teile = Image.new("RGBA", (B, H), (0, 0, 0, 0))
    dl, dt = ImageDraw.Draw(lack), ImageDraw.Draw(teile)
    reifen, karbon, cockpit, glanz = (18, 18, 20, 255), (36, 36, 40, 255), (24, 26, 34, 255), (255, 255, 255, 110)
    # Reifen: hinten breiter
    for y0 in (0.2, 10.0):
        dt.rounded_rectangle([P(2.6, y0), P(7.4, y0 + 2.8)], radius=0.9 * s, fill=reifen)
    for y0 in (0.7, 9.9):
        dt.rounded_rectangle([P(17.6, y0), P(21.0, y0 + 2.4)], radius=0.8 * s, fill=reifen)
    # Aufhaengung (duenne Striche)
    for (x1, y1, x2, y2) in ((5, 3, 9, 5.2), (5, 10, 9, 7.8), (19.3, 3.1, 16, 5.4), (19.3, 9.9, 16, 7.6)):
        dt.line([P(x1, y1), P(x2, y2)], fill=karbon, width=int(0.5 * s))
    # Heckfluegel und Frontfluegel (Karbon, mit Lack-Endplatten)
    dt.rounded_rectangle([P(0.2, 2.2), P(2.6, 10.8)], radius=0.5 * s, fill=karbon)
    dl.rectangle([P(0.2, 2.2), P(2.6, 2.9)], fill=(255, 255, 255, 255))
    dl.rectangle([P(0.2, 10.1), P(2.6, 10.8)], fill=(255, 255, 255, 255))
    dt.polygon([P(22.4, 1.2), P(24.0, 1.6), P(24.6, 6.5), P(24.0, 11.4), P(22.4, 11.8), P(23.0, 6.5)], fill=karbon)
    # Rumpf: Seitenkaesten, Motorabdeckung, lange Nase
    dl.polygon([P(2.4, 4.6), P(8.0, 3.2), P(14.5, 3.4), P(16.5, 5.0), P(23.2, 5.9), P(25.6, 6.5),
                P(23.2, 7.1), P(16.5, 8.0), P(14.5, 9.6), P(8.0, 9.8), P(2.4, 8.4)], fill=(255, 255, 255, 255))
    # Glanzlicht auf der Nase und Mittellinie (gibt Form)
    dl.line([P(9, 6.5), P(25, 6.5)], fill=(255, 255, 255, 255), width=int(0.5 * s))
    dt.line([P(15.5, 6.2), P(24.5, 6.4)], fill=glanz, width=int(0.45 * s))
    # Cockpit mit Fahrerhelm und Halo
    dt.ellipse([P(10.2, 4.9), P(14.6, 8.1)], fill=cockpit)
    dt.ellipse([P(11.0, 5.5), P(13.2, 7.5)], fill=(250, 250, 250, 255))   # Helm
    dt.arc([P(10.0, 4.6), P(15.4, 8.4)], start=300, end=60, fill=karbon, width=int(0.55 * s))
    klein = (AUTO_LAENGE * SKALA, AUTO_BREITE * SKALA)
    return lack.resize(klein, Image.LANCZOS), teile.resize(klein, Image.LANCZOS)


if __name__ == "__main__":
    lack, teile = zeichne_auto_vorlagen()
    lack.save(os.path.join(ORDNER, "assets", "auto_lack.png"))
    teile.save(os.path.join(ORDNER, "assets", "auto_teile.png"))
    print("assets/auto_lack.png und assets/auto_teile.png gespeichert")
