"""Kamera-Scan: aus einem Foto einer Zeichnung wird eine Strecke (PNG + JSON wie bei make_track.py).
Es geht mit der Vorlage (Ecken-Marker) und mit jedem hellen Blatt, auf dem eine geschlossene Linie ist.

Start:  python scan.py                 (Webcam: Leertaste = scannen, Esc = Ende)
        python scan.py foto.jpg        (Foto aus einer Datei scannen)
Ergebnis: besucher.png + besucher.json (+ besucher_scan.png zum Kontrollieren)
Danach:   python train.py besucher

Ablauf in 4 Schritten:
 1. Die 4 Ecken-Marker finden und das Blatt gerade ruecken (Perspektive entzerren)
 2. Die gezeichnete Linie herausfiltern (gruenen Start-Pfeil, Schatten und Rahmen ignorieren)
 3. Die Mitte der Linie berechnen (geordnete Punktliste rundherum)
 4. Daraus eine Strasse mit fester Breite malen, Start und Checkpoints setzen
Ohne Marker (freies Blatt): zuerst eine geschlossene Linie direkt im Foto suchen (linie_im_foto). Ist die Linie zu blass:
Blattrand suchen, Blatt gerade ruecken, duenne Striche suchen und zu einem Ring verbinden. Danach wird sie passend ins Bild gezogen, siehe scanne_frei.
"""
import json
import math
import os
import sys
import cv2
import numpy as np
import make_vorlage as V

BREITE, HOEHE = 1000, 700          # Groesse der Strecke (wie make_track.py)
BREITEN = {"schmal": 32, "normal": 40, "breit": 56}   # Strassenbreite in Pixeln, der Besucher waehlt (waehle_breite)
STRASSENBREITE = BREITEN["normal"]                    # haengt nicht vom Stift ab
PUNKTE = 240                       # so viele Punkte hat die Mittellinie
CHECKPOINT_ABSTAND = 6
SKALA = BREITE / V.FELD_B          # Vorlage-Pixel -> Strecken-Pixel


class ScanFehler(Exception):
    """Fehler mit einem Satz, den Besucher verstehen."""


def in_strecke(px, py):
    """Punkt auf der Vorlage (300 dpi) -> Punkt im Streckenbild (1000x700)."""
    return (px - V.FX) * SKALA, (py - V.FY) * SKALA


# ---------- Schritt 1: Blatt finden und gerade ruecken ----------
_FINDER = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())


def erkenne_marker(foto):
    """Die Ecken-Marker im Foto finden: {Nummer: 4 Eckpunkte}. Auch fuer die Live-Anzeige im Scan-Bildschirm."""
    grau = cv2.cvtColor(foto, cv2.COLOR_BGR2GRAY)
    ecken, nummern, _ = _FINDER.detectMarkers(grau)
    gefunden = {} if nummern is None else {int(n): e.reshape(4, 2) for n, e in zip(nummern.flatten(), ecken)}
    return {n: e for n, e in gefunden.items() if n in V.MARKER_ECKEN}


def suche_marker_gruendlich(foto):
    """Gibt (Foto, Marker) zurueck. Findet die einfache Suche nicht alle 4, wird das Foto auch vergroessert und
    gespiegelt probiert: Manche Laptop-Kameras liefern ein Spiegelbild, darin erkennt man keinen Marker."""
    bestes = (foto, erkenne_marker(foto))
    for spiegel in (False, True):
        for faktor in (1, 2):
            if len(bestes[1]) == 4:
                return bestes
            bild = cv2.flip(foto, 1) if spiegel else foto
            if faktor > 1 and max(bild.shape[:2]) < 2200:
                bild = cv2.resize(bild, None, fx=faktor, fy=faktor, interpolation=cv2.INTER_CUBIC)
            marker = erkenne_marker(bild)
            if len(marker) > len(bestes[1]):
                bestes = (bild, marker)
    return bestes


def entzerre(foto, gefunden=None):
    gefunden = erkenne_marker(foto) if gefunden is None else gefunden
    if len(gefunden) < 3:   # 3 Marker haben 12 bekannte Punkte, das reicht zum Entzerren
        raise ScanFehler(f"Nur {len(gefunden)} von 4 Ecken erkannt. Ist das ganze Blatt zu sehen?")
    # Jede Marker-Ecke im Foto bekommt ihren Platz im Streckenbild
    halb = V.MARKER / 2
    quelle, ziel = [], []
    for n, e in gefunden.items():
        mx, my = V.MARKER_ECKEN[n]
        for (fx, fy), (dx, dy) in zip(e, [(-halb, -halb), (halb, -halb), (halb, halb), (-halb, halb)]):
            quelle.append((fx, fy))
            ziel.append(in_strecke(mx + dx, my + dy))
    matrix, _ = cv2.findHomography(np.float32(quelle), np.float32(ziel))
    return cv2.warpPerspective(foto, matrix, (BREITE, HOEHE), borderValue=(255, 255, 255))


# ---------- Schritt 2: die gezeichnete Linie herausfiltern ----------
def finde_linie(feld):
    hsv = cv2.cvtColor(feld, cv2.COLOR_BGR2HSV)
    gruen = cv2.inRange(hsv, (35, 60, 40), (95, 255, 255)) > 0    # Start-Pfeil
    grau = cv2.cvtColor(feld, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Licht ausgleichen: jedes Pixel mit der Helligkeit seiner Umgebung vergleichen (Schatten egal)
    hintergrund = cv2.dilate(grau, np.ones((31, 31), np.uint8))
    hintergrund = cv2.GaussianBlur(hintergrund, (0, 0), 15)
    relativ = grau / np.maximum(hintergrund, 1)
    # Fast Schwarzes ist Stift, auch wenn es gruenlich aussieht: Im unscharfen Bild faerbt der Pfeil die Linie, die ihn
    # kreuzt, und ohne diese Zeile hatte sie dort eine Luecke
    gruen &= relativ > 0.3
    maske = ((relativ < 0.55) & ~gruen).astype(np.uint8) * 255
    # Ecken (Marker) abdecken
    r = int((V.MARKER / 2 + 40) * SKALA)
    for x, y in ((0, 0), (BREITE, 0), (BREITE, HOEHE), (0, HOEHE)):
        cv2.circle(maske, (x, y), r, 0, -1)
    # Liegt Strich direkt am Rahmen? Dann wurde ueber den Rand gezeichnet
    rand = np.zeros_like(maske)
    cv2.rectangle(rand, (4, 4), (BREITE - 5, HOEHE - 5), 255, 12)
    if np.count_nonzero(maske & rand) > 40:
        raise ScanFehler("Die Linie geht über den Rahmen hinaus. Bitte innerhalb des Rahmens zeichnen.")
    maske[:8, :] = maske[-8:, :] = 0
    maske[:, :8] = maske[:, -8:] = 0
    # kleine Luecken im Strich schliessen, dann nur das groesste Stueck behalten
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    anzahl, teile, info, _ = cv2.connectedComponentsWithStats(maske)
    if anzahl < 2:
        raise ScanFehler("Keine Linie gefunden. Bitte mit dem dicken Stift zeichnen.")
    groesstes = 1 + int(np.argmax(info[1:, cv2.CC_STAT_AREA]))
    return (teile == groesstes).astype(np.uint8) * 255


# ---------- Schritt 3: Mittellinie als geordnete Punktliste ----------
def mittellinie(maske):
    konturen, hierarchie = cv2.findContours(maske, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hierarchie = hierarchie[0]
    aussen = max((i for i in range(len(konturen)) if hierarchie[i][3] == -1), key=lambda i: cv2.contourArea(konturen[i]))
    loecher = [i for i in range(len(konturen)) if hierarchie[i][3] == aussen and cv2.contourArea(konturen[i]) > 3000]
    if not loecher:
        raise ScanFehler("Die Linie ist nicht geschlossen. Anfang und Ende müssen sich treffen.")
    if len(loecher) > 1:
        raise ScanFehler("Die Linie kreuzt sich oder berührt sich. Bitte ohne Kreuzung zeichnen.")
    # Idee: Linie hat einen Aussenrand und einen Innenrand. Mitte = genau dazwischen.
    aussenrand = konturen[aussen].reshape(-1, 2).astype(np.float32)[::2]
    innenrand = konturen[loecher[0]].reshape(-1, 2).astype(np.float32)[::2]
    abstand = ((aussenrand[:, None, :] - innenrand[None, :, :]) ** 2).sum(axis=2)
    mitte = (aussenrand + innenrand[abstand.argmin(axis=1)]) / 2
    # glaetten (gleitender Mittelwert rundherum), damit die Strasse nicht zittert
    k = 15
    erweitert = np.vstack([mitte[-k:], mitte, mitte[:k]])
    kern = np.ones(2 * k + 1) / (2 * k + 1)
    mitte = np.stack([np.convolve(erweitert[:, j], kern, mode="same")[k:-k] for j in (0, 1)], axis=1)
    # gleichmaessig verteilte Punkte
    stuecke = np.linalg.norm(np.diff(np.vstack([mitte, mitte[:1]]), axis=0), axis=1)
    weg = np.concatenate([[0], np.cumsum(stuecke)])
    ziele = np.linspace(0, weg[-1], PUNKTE, endpoint=False)
    geschlossen = np.vstack([mitte, mitte[:1]])
    return [(float(np.interp(z, weg, geschlossen[:, 0])), float(np.interp(z, weg, geschlossen[:, 1]))) for z in ziele]


def waehle_breite(name):
    """Breite fuer die naechste gemalte oder gescannte Strecke: schmal, normal oder breit."""
    global STRASSENBREITE
    STRASSENBREITE = BREITEN[name]


def zu_eng(linie):
    """Kommen sich zwei Stellen der Strecke zu nahe? (dann koennte man durch die Wand abkuerzen)"""
    n = len(linie)
    for i in range(n):
        for j in range(i + 20, n):
            if min(j - i, n - j + i) >= 20 and math.dist(linie[i], linie[j]) < STRASSENBREITE + 20:
                return True
    return False


# ---------- Schritt 4: Strasse malen, Start und Checkpoints ----------
def baue_strecke(linie, name):
    if zu_eng(linie):
        raise ScanFehler("Zwei Stellen der Strecke liegen zu nah beieinander (mind. 2 Finger Abstand).")
    sx, sy = in_strecke(*V.START)
    start = min(range(len(linie)), key=lambda i: math.dist(linie[i], (sx, sy)))
    if math.dist(linie[start], (sx, sy)) > 60:
        raise ScanFehler("Die Linie geht nicht durch den Start-Pfeil.")
    linie = linie[start:] + linie[:start]          # Start an den Anfang
    if linie[1][0] < linie[0][0]:                  # am Start soll es nach rechts gehen (wie der Pfeil)
        linie = [linie[0]] + linie[1:][::-1]
    return speichere_strecke(linie, name)


def speichere_strecke(linie, name):
    """Mittellinie (Start = erster Punkt) -> Strasse als PNG, Start und Checkpoints als JSON."""
    bild = np.zeros((HOEHE, BREITE), dtype=np.uint8)
    cv2.polylines(bild, [np.array(linie, dtype=np.int32).reshape(-1, 1, 2)], True, 255, STRASSENBREITE)
    if not cv2.imwrite(f"{name}.png", bild):   # sonst passt das alte Bild nicht zur neuen JSON-Datei
        raise OSError(f"{name}.png konnte nicht gespeichert werden")
    winkel = math.degrees(math.atan2(linie[1][1] - linie[0][1], linie[1][0] - linie[0][0]))
    checkpoints = [list(linie[i]) for i in range(CHECKPOINT_ABSTAND, len(linie), CHECKPOINT_ABSTAND)]
    checkpoints.append(list(linie[0]))
    with open(f"{name}.json", "w") as f:
        json.dump({"start": list(linie[0]), "winkel": winkel, "checkpoints": checkpoints}, f)
    return bild, linie


# ---------- Freies Blatt ohne Marker ----------
BLATT_LANG, BLATT_KURZ = 1400, 990     # Arbeitsgroesse des entzerrten Blatts (A4 quer)


def finde_blatt(foto):
    """Die 4 Ecken des hellen Blatts im Foto, oder None. Finger am Rand und Eselsohren stoeren kaum (konvexe Huelle)."""
    faktor = 800 / max(foto.shape[:2])
    klein = cv2.GaussianBlur(cv2.resize(foto, None, fx=faktor, fy=faktor, interpolation=cv2.INTER_AREA), (5, 5), 0)
    hsv = cv2.cvtColor(klein, cv2.COLOR_BGR2HSV)
    hell = hsv[:, :, 2]
    # Papier ist hell und fast ohne Farbe: das trennt es auch von hellem Holz und Haut
    papier = cv2.subtract(hell, cv2.convertScaleAbs(hsv[:, :, 1], alpha=0.7))
    flaeche = klein.shape[0] * klein.shape[1]
    bestes, beste_guete = None, 0
    for kanal in (papier, hell):
        schwelle, _ = cv2.threshold(kanal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for plus in (0, 20):
            maske = (kanal > schwelle + plus).astype(np.uint8)
            maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            konturen, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for k in sorted(konturen, key=cv2.contourArea, reverse=True)[:2]:
                huelle = cv2.convexHull(k)
                a = cv2.contourArea(huelle)
                if a < 0.08 * flaeche:
                    continue
                for eps in (0.02, 0.03, 0.045, 0.06, 0.08):
                    ecken = cv2.approxPolyDP(huelle, eps * cv2.arcLength(huelle, True), True).reshape(-1, 2)
                    if len(ecken) <= 4:
                        break
                if len(ecken) != 4:
                    continue
                # gut = Viereck passt zur Huelle, Flaeche ist ausgefuellt, Blatt ist gross
                passt = min(a, cv2.contourArea(ecken)) / max(a, cv2.contourArea(ecken))
                guete = passt * cv2.contourArea(k) / a * (a / flaeche) ** 0.3
                if passt > 0.85 and cv2.contourArea(k) / a > 0.75 and guete > beste_guete:
                    bestes, beste_guete = ecken.astype(np.float32) / faktor, guete
    return bestes


def finde_blatt_glatt(foto):
    """Zweite Suche nach dem Blatt, fuer Gegenlicht: Das Blatt ist eine glatte Flaeche mit Kanten rundherum, egal ob es
    heller oder dunkler ist als der Hintergrund."""
    faktor = 800 / max(foto.shape[:2])
    klein = cv2.resize(foto, None, fx=faktor, fy=faktor, interpolation=cv2.INTER_AREA)
    glatt = cv2.morphologyEx(klein, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))   # Striche weg
    lab = cv2.cvtColor(cv2.medianBlur(glatt, 7), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), 1.2)
    kanten = np.max([np.hypot(cv2.Sobel(k, cv2.CV_32F, 1, 0), cv2.Sobel(k, cv2.CV_32F, 0, 1)) for k in cv2.split(lab)], axis=0)
    flaeche = klein.shape[0] * klein.shape[1]
    bestes, beste_guete = None, 0
    for schwelle in (8, 12, 18, 27, 40):
        for dicke in (3, 7, 13):
            ruhig = cv2.erode((kanten < schwelle).astype(np.uint8), np.ones((dicke, dicke), np.uint8))
            n, teile, info, _ = cv2.connectedComponentsWithStats(ruhig, connectivity=4)
            for i in range(1, n):
                if not 0.05 * flaeche < info[i, cv2.CC_STAT_AREA] < 0.85 * flaeche:
                    continue
                teil = cv2.dilate((teile == i).astype(np.uint8), np.ones((dicke + 4, dicke + 4), np.uint8))
                kontur = max(cv2.findContours(teil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
                huelle = cv2.convexHull(kontur)
                a = cv2.contourArea(huelle)
                for eps in (0.02, 0.03, 0.045, 0.06, 0.08):
                    ecken = cv2.approxPolyDP(huelle, eps * cv2.arcLength(huelle, True), True).reshape(-1, 2)
                    if len(ecken) <= 4:
                        break
                if len(ecken) != 4 or a > 0.9 * flaeche:
                    continue
                passt = min(a, cv2.contourArea(ecken)) / max(a, cv2.contourArea(ecken))
                voll = cv2.contourArea(kontur) / a
                if passt > 0.88 and voll > 0.8 and passt * voll > beste_guete:
                    bestes, beste_guete = ecken.astype(np.float32) / faktor, passt * voll
    return bestes


def _blatt_gerade(foto, ecken):
    """Blatt entzerren, immer quer. Gibt Bild und die Matrix Foto -> Blatt zurueck."""
    # Ecken im Uhrzeigersinn sortieren, die erste Kante soll eine lange sein
    m = ecken.mean(axis=0)
    ecken = ecken[np.argsort(np.arctan2(ecken[:, 1] - m[1], ecken[:, 0] - m[0]))]
    a, b = np.linalg.norm(ecken[1] - ecken[0]), np.linalg.norm(ecken[2] - ecken[1])
    if a < b:
        ecken = np.roll(ecken, -1, axis=0)
    ziel = np.float32([(0, 0), (BLATT_LANG, 0), (BLATT_LANG, BLATT_KURZ), (0, BLATT_KURZ)])
    matrix = cv2.getPerspectiveTransform(ecken.astype(np.float32), ziel)
    return cv2.warpPerspective(foto, matrix, (BLATT_LANG, BLATT_KURZ), flags=cv2.INTER_AREA), matrix


def _striche(blatt):
    """Wie sehr liegt jedes Pixel auf einem duennen dunklen Strich? Linien-Filter in 16 Richtungen: Er mittelt entlang des
    Strichs, so hebt sich auch ein blasser Bleistift vom Rauschen ab. Schatten und Flecken sind zu breit und fallen weg."""
    grau = cv2.cvtColor(blatt, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grau = grau / np.maximum(cv2.GaussianBlur(grau, (0, 0), 25), 20) * 200     # Licht ausgleichen
    y, x = np.mgrid[-24:25, -24:25].astype(np.float32)
    breite, laenge = 2.6, 9.0
    bestes = None
    for w in np.arange(16) * np.pi / 16:
        laengs, quer = x * np.cos(w) + y * np.sin(w), -x * np.sin(w) + y * np.cos(w)
        kern = (quer ** 2 / breite ** 2 - 1) * np.exp(-quer ** 2 / (2 * breite ** 2) - laengs ** 2 / (2 * laenge ** 2))
        kern -= kern.mean()
        antwort = cv2.filter2D(grau, cv2.CV_32F, kern / np.abs(kern).sum())
        bestes = antwort if bestes is None else np.maximum(bestes, antwort)
    return bestes


def _ohne_falten(staerke, mitte, rauschen):
    """Falten im Papier sind gerade und gehen von Rand zu Rand, auch da, wo nichts gezeichnet ist. Solche Linien suchen
    und ausblenden. Kreuzt ein Strich die Falte, entsteht eine kleine Luecke, die _kette wieder schliesst."""
    h, b = staerke.shape
    sauber = staerke.copy()
    klein = (np.clip((staerke - mitte) / rauschen, 0, 8)).astype(np.float32)
    for laengs in (False, True):                       # Falten von oben nach unten, dann von links nach rechts
        bild = klein.T if laengs else klein
        hoehe, breite = bild.shape
        zeilen = np.arange(30, hoehe - 30, 4)
        oben = np.arange(40, breite - 40, 2)
        for _ in range(3):
            beste = (0, None)
            for kipp in np.arange(-0.10, 0.101, 0.004):     # Neigung der Falte
                x = (oben[:, None] + kipp * zeilen[None, :]).astype(int)
                drin = (x > 30) & (x < breite - 30)
                x = np.clip(x, 2, breite - 3)
                werte = np.maximum(np.maximum(bild[zeilen[None, :], x - 1], bild[zeilen[None, :], x + 1]), bild[zeilen[None, :], x])
                anteil = ((werte > 2.2) & drin).mean(axis=1)
                k = int(anteil.argmax())
                if anteil[k] > beste[0]:
                    beste = (anteil[k], (oben[k], kipp))
            if beste[0] < 0.72:
                break
            x0, kipp = beste[1]
            for y in range(hoehe):
                x = min(max(int(x0 + kipp * y), 8), breite - 9)
                bild[y, max(0, x - 7):x + 8] = 0
                (sauber.T if laengs else sauber)[y, max(0, x - 7):x + 8] = mitte
    return sauber


def _skelett(maske):
    """Striche auf 1 Pixel Breite ausduennen (Zhang-Suen)."""
    m = (maske > 0).astype(np.uint8)
    while True:
        weg = 0
        for phase in (0, 1):
            p = [np.roll(m, v, axis=(0, 1)) for v in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            nachbarn = sum(p)
            wechsel = sum(((p[k] == 0) & (p[(k + 1) % 8] == 1)).astype(np.uint8) for k in range(8))
            if phase == 0:
                ecke = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0)
            else:
                ecke = (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            raus = (m == 1) & (nachbarn >= 2) & (nachbarn <= 6) & (wechsel == 1) & ecke
            weg += int(raus.sum())
            m[raus] = 0
        if not weg:
            return m


def _stuecke(skelett, laenge):
    """Jedes Strichstueck als geordnete Punktliste von Ende zu Ende (kurze Seitenaeste fallen dabei weg)."""
    n, teile = cv2.connectedComponents(skelett, connectivity=8)
    punkte = {}
    for y, x in np.argwhere(skelett):
        punkte.setdefault(teile[y, x], set()).add((int(x), int(y)))

    def laufe(menge, start):                        # Breitensuche: weitester Punkt und der Weg dorthin
        vorher, reihe = {start: None}, [start]
        for x, y in reihe:
            for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1), (x + 1, y + 1), (x - 1, y - 1), (x + 1, y - 1), (x - 1, y + 1)):
                if q in menge and q not in vorher:
                    vorher[q] = (x, y)
                    reihe.append(q)
        weg = [reihe[-1]]
        while vorher[weg[-1]] is not None:
            weg.append(vorher[weg[-1]])
        return weg
    stuecke = []
    for menge in punkte.values():
        weg = laufe(menge, laufe(menge, next(iter(menge)))[0])
        if len(weg) >= laenge:
            stuecke.append(np.array(weg, float))
    return stuecke


def _kette(stuecke):
    """Strichstuecke zu EINEM Ring verbinden, so dass die Luecken kurz und glatt sind.
    Gibt (Ring, laengste Luecke, Anteil der Luecken am Ring) zurueck."""
    n = len(stuecke)
    if n == 0 or n > 45:
        return None
    # Ende 2i = Anfang, 2i+1 = Ende von Stueck i, dazu die Richtung nach aussen
    orte, richtung = np.zeros((2 * n, 2)), np.zeros((2 * n, 2))
    for i, s in enumerate(stuecke):
        k = min(28, len(s) - 1)
        for e, (p, q) in enumerate(((s[0], s[k]), (s[-1], s[-1 - k]))):
            orte[2 * i + e], richtung[2 * i + e] = p, (p - q) / max(1e-6, np.linalg.norm(p - q))
    diff = orte[None, :] - orte[:, None]
    weite = np.linalg.norm(diff, axis=2)
    w = diff / np.maximum(weite, 1e-6)[:, :, None]
    knick = (1 - (richtung[:, None] * w).sum(axis=2)) + (1 + (richtung[None, :] * w).sum(axis=2))
    kosten = weite * (1 + knick) + 0.004 * weite ** 2     # viele kurze Luecken sind besser als eine lange
    # Anfang: immer die billigste Verbindung zuerst, aber keinen Ring schliessen, solange noch Stuecke fehlen
    gruppe, partner = list(range(n)), {}
    for a, b in sorted(((a, b) for a in range(2 * n) for b in range(a + 1, 2 * n)), key=lambda v: kosten[v]):
        if a in partner or b in partner or gruppe[a // 2] == gruppe[b // 2]:
            continue
        partner[a], partner[b] = b, a
        alt, neu = gruppe[b // 2], gruppe[a // 2]
        gruppe = [neu if g == alt else g for g in gruppe]
    start = next(e for e in range(2 * n) if e not in partner)
    reihe, e = [], start
    while True:
        reihe.append(e)                              # Stueck wird bei Ende e betreten und bei e ^ 1 verlassen
        if e ^ 1 not in partner:
            break
        e = partner[e ^ 1]
    # Verbessern: Abschnitte umdrehen, solange der Ring dadurch billiger wird (2-opt)
    besser = True
    while besser:
        besser = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                vor, nach = reihe[i - 1] ^ 1, reihe[(j + 1) % n]
                if i == 0 and j == n - 1:
                    continue
                if kosten[vor, reihe[j] ^ 1] + kosten[reihe[i], nach] < kosten[vor, reihe[i]] + kosten[reihe[j] ^ 1, nach] - 1e-6:
                    reihe[i:j + 1] = [e ^ 1 for e in reversed(reihe[i:j + 1])]
                    besser = True
    luecken = [weite[reihe[i - 1] ^ 1, reihe[i]] for i in range(n)]
    ring = np.vstack([stuecke[e // 2] if e % 2 == 0 else stuecke[e // 2][::-1] for e in reihe])
    return ring, max(luecken), sum(luecken) / (sum(luecken) + sum(len(s) for s in stuecke))


def _einfach(ring):
    """Ist der Ring ohne Kreuzung und gross genug?"""
    p = _gleichmaessig(ring, 160)
    a, b = p, np.roll(p, -1, axis=0)

    def seite(u, v, w):
        return np.sign((v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0]))
    a1, b1, a2, b2 = a[:, None], b[:, None], a[None], b[None]
    schnitt = (seite(a1, b1, a2) * seite(a1, b1, b2) < 0) & (seite(a2, b2, a1) * seite(a2, b2, b1) < 0)
    return not schnitt.any() and cv2.contourArea(p.astype(np.float32)) > 0.02 * BLATT_LANG * BLATT_KURZ


def _umschlossen(striche):
    """Groesste Flaeche, die von den Strichen umschlossen ist, und ihr Rand (= Mittellinie). None, wenn alles offen ist."""
    h, b = striche.shape
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dick = cv2.dilate(striche, kern)
    n, teile, info, _ = cv2.connectedComponentsWithStats((dick == 0).astype(np.uint8), connectivity=4)
    aussen = set(np.unique(np.concatenate([teile[0], teile[-1], teile[:, 0], teile[:, -1]])))
    loecher = [i for i in range(1, n) if i not in aussen and info[i, cv2.CC_STAT_AREA] > 0.02 * h * b]
    # gerader Kasten = gedruckter Rahmen, keine Strecke
    loecher = [i for i in loecher
               if info[i, cv2.CC_STAT_AREA] < 0.93 * info[i, cv2.CC_STAT_WIDTH] * info[i, cv2.CC_STAT_HEIGHT]]
    if not loecher:
        return None
    i = max(loecher, key=lambda i: info[i, cv2.CC_STAT_AREA])
    flaeche = cv2.dilate((teile == i).astype(np.uint8), kern)
    konturen, _ = cv2.findContours(flaeche, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(konturen, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)


def linie_auf_blatt(blatt):
    """Die geschlossene Linie auf dem entzerrten Blatt als Punktliste: Striche suchen und zu einem Ring verbinden.
    Alle Striche muessen auf dem Ring liegen und er darf sich nicht kreuzen, sonst fehlt ein Stueck."""
    staerke = _striche(blatt)
    innen = staerke[40:-40, 40:-40]
    mitte = float(np.median(innen))
    rauschen = float(np.median(np.abs(innen - mitte))) * 1.48 + 0.05
    staerke = _ohne_falten(staerke, mitte, rauschen)
    staerke[:22] = staerke[-22:] = mitte
    staerke[:, :22] = staerke[:, -22:] = mitte
    beste, gesehen = (0.25, None), False       # hoechstens 25 % des Rings duerfen Luecken sein
    for stark, schwach, laenge in ((14, 6, 40), (7, 4, 40), (5, 3.2, 44), (4.2, 2.6, 50)):
        maske = (staerke > mitte + schwach * rauschen).astype(np.uint8)
        n, teile, info, _ = cv2.connectedComponentsWithStats(maske, connectivity=8)
        sicher = np.zeros(n, bool)
        sicher[np.unique(teile[staerke > mitte + stark * rauschen])] = True   # muss auch eine kraeftige Stelle haben
        sicher &= np.maximum(info[:, cv2.CC_STAT_WIDTH], info[:, cv2.CC_STAT_HEIGHT]) >= laenge
        sicher[0] = False
        if sicher.sum() > 90 or not sicher.any():
            continue                                 # nur noch Rauschen, oder noch gar nichts
        gesehen = True
        skelett = _skelett(sicher[teile].astype(np.uint8))
        linie = _umschlossen(skelett)                 # dicker Stift: die Linie ist schon ueberall geschlossen
        if linie is not None:
            striche = np.argwhere(skelett)[:, ::-1]
            karte = np.zeros(skelett.shape, np.uint8)
            cv2.polylines(karte, [linie.astype(np.int32).reshape(-1, 1, 2)], True, 1, 25)
            if karte[striche[:, 1], striche[:, 0]].mean() > 0.93:     # fast alle Striche liegen auf dem Rand
                return linie
        kette = _kette(_stuecke(skelett, 24))         # duenner Stift: Stuecke zu einem Ring verbinden
        if kette and _einfach(kette[0]) and kette[1] < 170 and kette[2] < beste[0]:
            beste = (kette[2], kette[0])
            if kette[1] < 60 and kette[2] < 0.08:
                break
    if beste[1] is not None:
        return beste[1]
    if gesehen:
        raise ScanFehler("Die Linie hat Lücken oder kreuzt sich. Zeichne sie mit dickem Stift nach.")
    raise ScanFehler("Keine Linie gefunden. Nimm einen dicken, dunklen Stift und halte das Blatt näher heran.")


def _gleichmaessig(punkte, n):
    """n Punkte in gleichem Abstand auf der geschlossenen Linie."""
    zu = np.vstack([punkte, punkte[:1]])
    weg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(zu, axis=0), axis=1))])
    ziele = np.linspace(0, weg[-1], n, endpoint=False)
    return np.stack([np.interp(ziele, weg, zu[:, j]) for j in (0, 1)], axis=1)


def _glatt(punkte, k):
    """Gleitender Mittelwert rundherum."""
    erweitert = np.vstack([punkte[-k:], punkte, punkte[:k]])
    kern = np.hanning(2 * k + 3)[1:-1]
    return np.stack([np.convolve(erweitert[:, j], kern / kern.sum(), mode="valid") for j in (0, 1)], axis=1)


def passe_ein(linie, rand=48):
    """Linie so gross wie moeglich ins Streckenbild legen. Kommen sich zwei Stellen fuer die Strasse zu nah, werden sie
    sanft auseinandergeschoben; die Form bleibt aehnlich."""
    p = _glatt(_gleichmaessig(np.asarray(linie, float), PUNKTE), 3)
    if np.ptp(p[:, 1]) > np.ptp(p[:, 0]):
        p = np.stack([p[:, 1], -p[:, 0]], axis=1)      # hochkant gezeichnet: um 90 Grad drehen
    def ins_bild(p):
        groesse = np.ptp(p, axis=0)
        faktor = min((BREITE - 2 * rand) / groesse[0], (HOEHE - 2 * rand) / groesse[1])
        return (p - (p.max(axis=0) + p.min(axis=0)) / 2) * faktor + (BREITE / 2, HOEHE / 2)
    p = ins_bild(p)
    nr = np.arange(PUNKTE)
    ring = np.abs(nr[:, None] - nr[None, :])
    ring = np.minimum(ring, PUNKTE - ring)
    ziel = STRASSENBREITE + 26
    for _ in range(600):
        diff = p[:, None] - p[None, :]
        d = np.linalg.norm(diff, axis=2) + 1e-6
        schritt = np.linalg.norm(p[0] - p[1])
        nah = (d < ziel) & (ring * schritt > ziel * 1.7)
        if not nah.any():
            break
        schub = (np.where(nah, (ziel - d) / d, 0)[:, :, None] * diff).sum(axis=1) / np.maximum(nah.sum(axis=1), 1)[:, None]
        p = p + 0.35 * _glatt(schub, 4)
        p = _glatt(_gleichmaessig(p, PUNKTE), 1)
        p[:, 0] = np.clip(p[:, 0], rand - 14, BREITE - rand + 14)
        p[:, 1] = np.clip(p[:, 1], rand - 14, HOEHE - rand + 14)
    return _gleichmaessig(p, PUNKTE)


def _start_waehlen(linie):
    """Start auf das geradeste Stueck legen, Fahrtrichtung dort nach rechts."""
    n = len(linie)
    def krumm(i):
        stueck = [linie[(i + j) % n] for j in range(-8, 13)]
        weg = sum(math.dist(a, b) for a, b in zip(stueck, stueck[1:]))
        return weg / max(1e-6, math.dist(stueck[0], stueck[-1]))
    i = min(range(n), key=krumm)
    linie = linie[i:] + linie[:i]
    return linie if linie[1][0] >= linie[0][0] else [linie[0]] + linie[1:][::-1]


def _schliesse(maske, luecke):
    """Luecken im Strich schliessen: Striche in kleinen Schritten dicker und wieder duenner machen."""
    kern, mal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), luecke // 4
    dick = cv2.dilate(cv2.copyMakeBorder(maske, 30, 30, 30, 30, cv2.BORDER_CONSTANT), kern, iterations=mal)
    return cv2.erode(dick, kern, iterations=mal)[30:-30, 30:-30].copy()


def _ringe(karte, stufen):
    """Alle geschlossenen Linien in einer Karte (hoher Wert = Strich), bei mehreren Schwellen gesucht.
    Liefert (Strichbreite, Ring, Striche des ganzen Teils, Versatz des Ausschnitts)."""
    h, b = karte.shape
    for luecke in (0, 9, 21, 41):                           # so grosse Luecken im Strich werden geschlossen
        for schwelle in stufen:
            roh = (karte > schwelle).astype(np.uint8)
            maske = _schliesse(roh, luecke) if luecke else roh
            if maske.mean() > 0.25:                         # nur noch Rauschen und Maserung
                continue
            n, teile, info, _ = cv2.connectedComponentsWithStats(maske, connectivity=8)
            gross = [i for i in range(1, n) if min(info[i, cv2.CC_STAT_WIDTH], info[i, cv2.CC_STAT_HEIGHT]) > 0.13 * h]
            for i in sorted(gross, key=lambda i: -info[i, cv2.CC_STAT_WIDTH] * info[i, cv2.CC_STAT_HEIGHT])[:8]:
                x, y, bb, hh, striche = info[i]
                if striche > 0.3 * bb * hh:                 # eine Flaeche, keine Linie
                    continue
                teil = np.pad((teile[y:y + hh, x:x + bb] == i).astype(np.uint8), 30)
                # Alle Loecher fuellen: Was innen noch liegt (Falte, Kreuzung), stoert dann nicht mehr
                _, frei = cv2.connectedComponents(1 - teil, connectivity=4)
                voll = (frei != frei[0, 0]).astype(np.uint8)
                if int(voll.sum()) - int(teil.sum()) < 0.02 * h * b:
                    continue                                # umschliesst nichts
                raender, _ = cv2.findContours(teil, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                breite = max(2.0, 2 * teil.sum() / sum(len(r) for r in raender))
                r = breite + 2.5                            # Striche, die nach aussen abstehen, abschneiden
                dick = (cv2.distanceTransform(voll, cv2.DIST_L2, 5) > r).astype(np.uint8)
                voll = (cv2.distanceTransform(1 - dick, cv2.DIST_L2, 5) <= r).astype(np.uint8)
                kern = (cv2.distanceTransform(voll, cv2.DIST_L2, 5) > breite / 2).astype(np.uint8)   # Mitte des Strichs
                raender, _ = cv2.findContours(kern, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if raender:
                    ring = max(raender, key=cv2.contourArea).reshape(-1, 2)
                    yield breite, ring + (x - 30, y - 30), teil, (x - 30, y - 30)


def _guete(breite, ring, teil, versatz, lab):
    """Wie sicher ist der Ring eine gezeichnete Strecke? 0 bis 1. Drei Fragen: Liegen die Striche auf dem Ring (und nicht
    daneben)? Ist der Ring rundherum gezeichnet? Ist links und rechts vom Strich dasselbe Papier? Die letzte Frage
    schliesst Blattrand, Fenster und Gesicht aus."""
    h, b = lab.shape[:2]
    flaeche = cv2.contourArea(ring.astype(np.int32))
    if flaeche < 0.02 * h * b:
        return 0
    karte = np.zeros(teil.shape, np.uint8)
    cv2.polylines(karte, [(ring - versatz).astype(np.int32).reshape(-1, 1, 2)], True, 1, int(breite) + 11)
    auf_ring = (teil & karte).sum() / teil.sum()
    p = _glatt(_gleichmaessig(ring.astype(float), 300), 2)
    q = np.clip((p - versatz).astype(int), 1, (teil.shape[1] - 2, teil.shape[0] - 2))
    gezeichnet = cv2.dilate(teil, np.ones((7, 7), np.uint8))[q[:, 1], q[:, 0]].mean()
    t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    quer = np.stack([-t[:, 1], t[:, 0]], axis=1) / np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
    farben = []
    for seite in (-1, 1):
        q = np.clip((p + seite * (breite / 2 + 8) * quer).astype(int), 0, (b - 1, h - 1))
        farben.append(lab[q[:, 1], q[:, 0]])
    papier = (np.linalg.norm(farben[0] - farben[1], axis=1) < 14).mean()
    _, (seite1, seite2), _ = cv2.minAreaRect(ring.astype(np.float32))
    kasten = flaeche > 0.93 * seite1 * seite2               # Rechteck: Rahmen, Bildschirm oder Blatt, keine Strecke
    return auf_ring ** 2 * gezeichnet * papier * (0.2 if kasten else 1)


def linie_im_foto(foto):
    """Geschlossene Linie direkt im Foto suchen, ohne den Blattrand zu kennen. Das klappt auch vor einem hellen Fenster,
    bei dem das Blatt dunkler ist als der Hintergrund. Gibt die Linie in Foto-Punkten zurueck oder None."""
    faktor = 1400 / max(foto.shape[:2])
    bild = cv2.resize(foto, None, fx=faktor, fy=faktor, interpolation=cv2.INTER_AREA if faktor < 1 else cv2.INTER_CUBIC)
    lab = cv2.cvtColor(cv2.GaussianBlur(bild, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    # Dicke Stifte: Wie viel Prozent dunkler ist ein Pixel als das hellste in der Naehe? Duenne Stifte: Linien-Filter
    grau = cv2.GaussianBlur(cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    halb = cv2.resize(grau, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)       # halbe Groesse: viermal so schnell
    umgebung = cv2.morphologyEx(halb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    umgebung = cv2.resize(umgebung, (grau.shape[1], grau.shape[0]))
    dunkel = 100 * (1 - grau / np.maximum(umgebung, 10))
    beste, gefunden = 0.85, None    # echte Strecken liegen bei 0,93 und mehr, Verwechslungen unter 0,8
    for karte, stufen in ((dunkel, np.geomspace(50, 4, 9)), (_striche(bild), np.geomspace(25, 1.2, 14))):
        for breite, ring, teil, versatz in _ringe(karte, stufen):
            guete = _guete(breite, ring, teil, versatz, lab)
            if guete > beste:
                beste, gefunden = guete, ring / faktor
            if beste > 0.93:
                return gefunden
    return gefunden


def _beruehrt_sich(linie):
    """Liegen zwei Stellen, die auf der Runde weit auseinander sind, praktisch aufeinander? Dann ist es eine Acht."""
    p = _gleichmaessig(np.asarray(linie, float), 400)
    nr = np.arange(400)
    ring = np.abs(nr[:, None] - nr[None, :])
    fern = np.minimum(ring, 400 - ring) > 40
    return np.linalg.norm(p[:, None] - p[None, :], axis=2)[fern].min() < 0.025 * np.ptp(p, axis=0).max()


def erkenne_frei(foto, ecken=None):
    """Blatt und Linie im Foto finden. Gibt (Ecken oder None, Linie in Foto-Punkten, Linie auf dem Blatt, Blatt) zurueck."""
    ecken = finde_blatt(foto) if ecken is None else ecken
    if ecken is None:
        raise ScanFehler("Kein Blatt gefunden. Halte ein weißes Blatt ganz ins Bild.")
    blatt, matrix = _blatt_gerade(foto, ecken)
    linie = linie_auf_blatt(blatt)
    im_foto = cv2.perspectiveTransform(linie.reshape(-1, 1, 2), np.linalg.inv(matrix)).reshape(-1, 2)
    return ecken, im_foto, linie, blatt


def _bildrand(ecken, foto):
    """Ist das angebliche Blatt in Wahrheit das ganze Foto (helle Wand)?"""
    return cv2.contourArea(ecken) > 0.93 * foto.shape[0] * foto.shape[1]


def scanne_frei(foto, name="besucher", info=None, gruendlich=True):
    """Ablauf fuer ein Blatt ohne Marker. Gibt (Blatt, Strassenbild, Linie) zurueck."""
    info = {} if info is None else info
    info["ecken"] = finde_blatt(foto)
    if info["ecken"] is None or _bildrand(info["ecken"], foto):
        info["ecken"] = finde_blatt_glatt(foto)
    linie = info["linie"] = linie_im_foto(foto)
    if linie is not None and _beruehrt_sich(linie):
        raise ScanFehler("Die Linie kreuzt oder berührt sich. Zeichne eine Runde ohne Kreuzung.")
    if linie is None and not gruendlich:
        raise ScanFehler("Noch keine Linie erkannt. Halte das Blatt ruhig und nah an die Kamera, Finger weg von der Linie."
                         if info["ecken"] is not None else "Kein Blatt gefunden. Halte das Blatt ganz ins Bild.")
    if linie is None:                      # blasse Linie: genauer hinschauen, dafuer braucht es den Blattrand
        info["ecken"], info["linie"], linie, blatt = erkenne_frei(foto, info["ecken"])
    elif info["ecken"] is not None and min(cv2.pointPolygonTest(info["ecken"].reshape(-1, 1, 2), tuple(map(float, p)), False)
                                           for p in linie[::20]) > 0 and not _bildrand(info["ecken"], foto):
        blatt, matrix = _blatt_gerade(foto, info["ecken"])
        linie = cv2.perspectiveTransform(linie.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    else:
        info["ecken"], blatt = None, foto  # Rand nicht zu erkennen: Linie so nehmen, wie sie im Foto liegt
    punkte = [tuple(map(float, p)) for p in passe_ein(linie)]
    if zu_eng(punkte):
        raise ScanFehler("Zwei Stellen der Strecke liegen zu nah beieinander (mind. 2 Finger Abstand).")
    strasse, punkte = speichere_strecke(_start_waehlen(punkte), name)
    return cv2.resize(blatt, (BREITE, HOEHE), interpolation=cv2.INTER_AREA), strasse, punkte


def scanne(foto, name="besucher", info=None, gruendlich=True):
    """Ganzer Ablauf: mit Markern (Vorlage), sonst freies Blatt. In info (dict) landet, was im Foto gefunden wurde
    (Blattrand "ecken" und "linie" in Foto-Punkten), fuer die Live-Anzeige. gruendlich=False: nur die schnelle Suche.
    Gibt ein Kontrollbild zurueck (links entzerrtes Foto, rechts fertige Strecke)."""
    foto_m, marker = suche_marker_gruendlich(foto) if gruendlich else (foto, erkenne_marker(foto))
    if len(marker) >= 3:
        if info is not None and foto_m is foto:
            info["ecken"] = cv2.convexHull(np.vstack([e for e in marker.values()]).astype(np.float32)).reshape(-1, 2)
        feld = entzerre(foto_m, marker)
        strasse, linie = baue_strecke(mittellinie(finde_linie(feld)), name)
    else:
        feld, strasse, linie = scanne_frei(foto, name, info, gruendlich)
    rechts = cv2.cvtColor(strasse // 255 * 200 + 30, cv2.COLOR_GRAY2BGR)
    cv2.polylines(rechts, [np.array(linie, np.int32).reshape(-1, 1, 2)], True, (60, 160, 255), 1)
    cv2.circle(rechts, tuple(int(v) for v in linie[0]), 9, (60, 200, 60), -1)
    kontrolle = np.hstack([feld, rechts])
    cv2.imwrite(f"{name}_scan.png", kontrolle)
    return kontrolle


def kamera(name="besucher"):
    """Live-Bild der Webcam. Leertaste = scannen, Esc = Ende."""
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)   # moeglichst hohe Aufloesung, die Kamera nimmt was sie kann
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    meldung, farbe = "Blatt ganz ins Bild, dann Leertaste druecken", (255, 255, 255)
    while True:
        ok, foto = cam.read()
        if not ok:
            raise SystemExit("Kamera liefert kein Bild.")
        anzeige = foto.copy()
        cv2.rectangle(anzeige, (0, 0), (anzeige.shape[1], 60), (0, 0, 0), -1)
        cv2.putText(anzeige, meldung, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, farbe, 2)
        cv2.imshow("Scan", anzeige)
        taste = cv2.waitKey(1) & 0xFF
        if taste == 27:
            break
        if taste == 32:
            try:
                cv2.imshow("Ergebnis", scanne(foto, name))
                meldung, farbe = f"Geschafft! Jetzt: python train.py {name}", (80, 220, 80)
            except ScanFehler as fehler:
                meldung, farbe = str(fehler), (80, 80, 255)
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        try:
            bild = None
            if os.path.isfile(sys.argv[1]) and os.path.getsize(sys.argv[1]):   # imread kann unter Windows keine Umlaute im Pfad
                bild = cv2.imdecode(np.fromfile(sys.argv[1], dtype=np.uint8), cv2.IMREAD_COLOR)
            if bild is None:
                sys.exit(f"Kein lesbares Foto: {sys.argv[1]}")
            scanne(bild)
            print("Fertig: besucher.png, besucher.json, Kontrollbild besucher_scan.png")
        except ScanFehler as fehler:
            print("Hat nicht geklappt:", fehler)
    else:
        kamera()
