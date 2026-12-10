"""Erzeugt assets/auto.png: kleiner Rennwagen von oben, zeigt nach rechts.
Karosserie ist weiss, damit train.py sie einfaerben kann (gruen, grau, gold)."""
import os
from PIL import Image, ImageDraw

S = 4                    # erst 4x so gross zeichnen, dann verkleinern (weiche Kanten)
B, H = 26, 14            # Endgroesse in Pixel

bild = Image.new("RGBA", (B * S, H * S), (0, 0, 0, 0))
d = ImageDraw.Draw(bild)
schwarz, weiss, grau, cockpit = (25, 25, 28, 255), (255, 255, 255, 255), (185, 185, 190, 255), (45, 50, 65, 255)
# Reifen (hinten breiter als vorne)
for y in (1, 42):
    d.rounded_rectangle((12, y, 32, y + 13), 4, fill=schwarz)
for y in (4, 42):
    d.rounded_rectangle((70, y, 86, y + 10), 3, fill=schwarz)
# Heckfluegel und Frontfluegel
d.rounded_rectangle((3, 10, 12, 46), 2, fill=grau)
d.rounded_rectangle((89, 9, 97, 47), 2, fill=grau)
# Seitenkaesten und Rumpf mit spitzer Nase
d.ellipse((26, 13, 66, 43), fill=weiss)
d.polygon([(12, 21), (60, 17), (92, 24), (101, 28), (92, 32), (60, 39), (12, 35)], fill=weiss)
# Mittelstreifen und Cockpit
d.line((16, 28, 96, 28), fill=grau, width=3)
d.ellipse((50, 22, 66, 34), fill=cockpit)

ziel = os.path.join(os.path.dirname(os.path.abspath(__file__)), "auto.png")
bild.resize((B, H), Image.LANCZOS).save(ziel)
print("gespeichert:", ziel)
