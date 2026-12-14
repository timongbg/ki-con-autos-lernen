"""Kamera-Scan: aus einem Foto der ausgefuellten Vorlage wird eine Strecke (PNG + JSON wie bei make_track.py).

Start:  python scan.py                 (Webcam: Leertaste = scannen, Esc = Ende)
        python scan.py foto.jpg        (Foto aus einer Datei scannen)
Ergebnis: besucher.png + besucher.json (+ besucher_scan.png zum Kontrollieren)
Danach:   python train.py besucher

Ablauf in 4 Schritten:
 1. Die 4 Ecken-Marker finden und das Blatt gerade ruecken (Perspektive entzerren)
 2. Die gezeichnete Linie herausfiltern (gruenen Start-Pfeil, Schatten und Rahmen ignorieren)
 3. Die Mitte der Linie berechnen (geordnete Punktliste rundherum)
 4. Daraus eine Strasse mit fester Breite malen, Start und Checkpoints setzen
"""
import json
import math
import sys
import cv2
import numpy as np
import make_vorlage as V

BREITE, HOEHE = 1000, 700          # Groesse der Strecke (wie make_track.py)
STRASSENBREITE = 40                # immer gleich breit, egal welcher Stift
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


def entzerre(foto):
    gefunden = erkenne_marker(foto)
    if len(gefunden) < 4:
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
    cv2.imwrite(f"{name}.png", bild)
    winkel = math.degrees(math.atan2(linie[1][1] - linie[0][1], linie[1][0] - linie[0][0]))
    checkpoints = [list(linie[i]) for i in range(CHECKPOINT_ABSTAND, len(linie), CHECKPOINT_ABSTAND)]
    checkpoints.append(list(linie[0]))
    with open(f"{name}.json", "w") as f:
        json.dump({"start": list(linie[0]), "winkel": winkel, "checkpoints": checkpoints}, f)
    return bild, linie


def scanne(foto, name="besucher"):
    """Ganzer Ablauf. Gibt ein Kontrollbild zurueck (links entzerrtes Foto, rechts fertige Strecke)."""
    feld = entzerre(foto)
    maske = finde_linie(feld)
    linie = mittellinie(maske)
    strasse, linie = baue_strecke(linie, name)
    rechts = cv2.cvtColor(strasse // 255 * 200 + 30, cv2.COLOR_GRAY2BGR)
    cv2.polylines(rechts, [np.array(linie, np.int32).reshape(-1, 1, 2)], True, (60, 160, 255), 1)
    cv2.circle(rechts, tuple(int(v) for v in linie[0]), 9, (60, 200, 60), -1)
    kontrolle = np.hstack([feld, rechts])
    cv2.imwrite(f"{name}_scan.png", kontrolle)
    return kontrolle


def kamera(name="besucher"):
    """Live-Bild der Webcam. Leertaste = scannen, Esc = Ende."""
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)   # moeglichst hohe Aufloesung, die Kamera nimmt was sie kann
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    meldung, farbe = "Blatt hinlegen, dann Leertaste druecken", (255, 255, 255)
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
            scanne(cv2.imread(sys.argv[1]))
            print("Fertig: besucher.png, besucher.json, Kontrollbild besucher_scan.png")
        except ScanFehler as fehler:
            print("Hat nicht geklappt:", fehler)
    else:
        kamera()
