"""Erzeugt die Zeichenvorlage fuer Besucher (A4 quer, zum Ausdrucken): vorlage_a4.pdf + vorlage_a4.png

Idee: Besucher zeichnen nur EINE Linie (die Mitte der Strecke). Beim Scan macht das Programm daraus
eine Strasse mit immer gleicher Breite. So haengt die Breite nicht vom Stift ab.
In den vier Ecken sitzen ArUco-Marker (QR-aehnliche Muster). Die findet die Kamera sehr zuverlaessig
und weiss dadurch genau, wo das Zeichenfeld liegt, auch wenn das Blatt schraeg liegt.
scan.py benutzt die Masse von hier, deshalb stehen sie oben als Konstanten.
"""
import cv2
from PIL import Image, ImageDraw, ImageFont

DPI = 300
B, H = 3508, 2480                     # A4 quer bei 300 dpi
FELD_B, FELD_H = 2600, 1820           # Zeichenfeld im Seitenverhaeltnis 10:7 (wie die Strecke 1000x700)
FX, FY = (B - FELD_B) // 2, 500       # linke obere Ecke des Zeichenfelds
MARKER = 200                          # Kantenlaenge der Ecken-Marker in Pixel (ca. 17 mm)
# Marker-Nummer -> Ecke des Zeichenfelds (Mitte des Markers sitzt genau auf der Ecke)
MARKER_ECKEN = {0: (FX, FY), 1: (FX + FELD_B, FY), 2: (FX + FELD_B, FY + FELD_H), 3: (FX, FY + FELD_H)}
START = (FX + FELD_B // 2, FY + FELD_H - 240)   # Mitte des Start-Pfeils (Auto faehrt nach rechts los)


def schrift(groesse, fett=False):
    return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if fett else "C:/Windows/Fonts/arial.ttf", groesse)


def marker_bild(nummer):
    """ArUco-Marker als Schwarz-Weiss-Bild."""
    woerterbuch = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return Image.fromarray(cv2.aruco.generateImageMarker(woerterbuch, nummer, MARKER)).convert("RGB")


def erstelle():
    bild = Image.new("RGB", (B, H), "white")
    d = ImageDraw.Draw(bild)
    # Anleitung oben (etwas eingerueckt, damit sie nicht an den Marker stoesst)
    tx = FX + 160
    d.text((tx, 40), "Zeichne eine Rennstrecke!", font=schrift(110, True), fill="black")
    regeln = ["1  Eine geschlossene Linie mit dem dicken Stift",
              "2  Die Linie muss durch den Start-Pfeil gehen",
              "3  Linien mindestens 2 Finger weit auseinander, nicht kreuzen"]
    for i, r in enumerate(regeln):
        d.text((tx, 190 + i * 66), r, font=schrift(52), fill=(40, 40, 40))
    # Rahmen nur hellgrau und mit Abstand zu den Markern (Marker brauchen weissen Rand drumherum)
    luecke = MARKER // 2 + 40
    grau = (190, 190, 190)
    d.line((FX + luecke, FY, FX + FELD_B - luecke, FY), fill=grau, width=6)
    d.line((FX + luecke, FY + FELD_H, FX + FELD_B - luecke, FY + FELD_H), fill=grau, width=6)
    d.line((FX, FY + luecke, FX, FY + FELD_H - luecke), fill=grau, width=6)
    d.line((FX + FELD_B, FY + luecke, FX + FELD_B, FY + FELD_H - luecke), fill=grau, width=6)
    # Ecken-Marker
    for nummer, (ex, ey) in MARKER_ECKEN.items():
        bild.paste(marker_bild(nummer), (ex - MARKER // 2, ey - MARKER // 2))
    # Start-Pfeil (gruen: der Scan filtert Gruen heraus, damit der Pfeil nicht als Strecke zaehlt)
    sx, sy = START
    gruen = (0, 160, 70)
    d.rectangle((sx - 150, sy - 90, sx + 150, sy + 90), outline=gruen, width=8)
    d.line((sx - 110, sy, sx + 80, sy), fill=gruen, width=14)
    d.polygon([(sx + 120, sy), (sx + 60, sy - 45), (sx + 60, sy + 45)], fill=gruen)
    d.text((sx - 70, sy + 100), "START", font=schrift(56, True), fill=gruen)
    bild.save("vorlage_a4.png")
    bild.save("vorlage_a4.pdf", resolution=DPI)
    print("vorlage_a4.pdf + vorlage_a4.png erstellt")


if __name__ == "__main__":
    erstelle()
