"""NEAT-Training. Alle Autos einer Generation fahren gleichzeitig.

Start:  python train.py              (mit Fenster, Strecke track2)
        python train.py track1       (andere Strecke; mehrere: python train.py track2 track1)
        python train.py --vollbild   (Vollbild; im Fenster: F = Vollbild an/aus, Esc = Ende)
        python train.py --headless   (ohne Fenster, schneller Test)
        python train.py --zeige      (gespeichertes bestes Netz fahren lassen, kein Training)
        python train.py --schummel   (Schummel-Modus: Punkte nur fuers Ueberleben; im Fenster: C = an/aus)
"""
import os
import pickle
import sys
import neat
import math
import sim
from sim import Strecke, Auto, SENSOR_WINKEL, SENSOR_REICHWEITE

HEADLESS = "--headless" in sys.argv
VOLLBILD = "--vollbild" in sys.argv
ZEIGEN = "--zeige" in sys.argv
# Schummel-Modus: Punkte gibt es nur noch dafuer, wie lange ein Auto nicht crasht (Checkpoints zaehlen nicht).
# Ergebnis: die Autos lernen Schneckentempo, denn laenger fahren gibt mehr Punkte als frueh im Ziel sein. Zeigt: KI lernt, was belohnt wird,
# nicht was gemeint ist. Taste C schaltet um, wirkt ab dem laufenden Versuch.
# Dazwischen gibt es einen Regler (Pfeil hoch/runter): 0 = nur Fortschritt, 1 = nur Ueberleben, dazwischen gemischt.
SCHUMMEL = 1.0 if "--schummel" in sys.argv else 0.0   # Anteil "Ueberleben" an der Bewertung, 0..1
SCHUMMEL_STUFE = 0.25                                  # so viel aendert eine Pfeiltaste
# Ueberleben zaehlt in Checkpoint-Punkten: ganz MAX_FRAMES lang nicht crashen = so viel wie eine ganze Runde (40 Checkpoints)
MAX_FRAMES = 2000
FRAMES_PUNKTE = 40 / MAX_FRAMES
GENERATIONEN = 100
FPS = 60                       # Bilder pro Sekunde; damit rechnen wir Frames in Sekunden um

ordner = os.path.dirname(os.path.abspath(__file__))
DATEI = os.path.join(ordner, "bestes_netz.pkl")   # hier landet das beste Netz

# Strecken waehlen: python train.py track1   (Standard: track2, die schwerere)
namen = [a for a in sys.argv[1:] if not a.startswith("--")] or ["track2"]
# Ein Versuch = eine Fahrt, und die sieht man. Fruehere Fassungen uebten jede Strecke zusaetzlich unsichtbar andersherum
# und mit enger Strasse. Das half auf fremden Strecken (messungen.py uebung), aber niemand konnte es im Fenster sehen.
SCHMALER = 6   # Pixel pro Seite, nur noch fuer den Vergleich in messungen.py: aus 40 px breiter Strasse werden 28 px
laeufe = [Strecke(n) for n in namen]
strecke = laeufe[0]  # dieser Lauf wird im Fenster gezeigt
PANEL = 360          # Breite des Streifens rechts (Lernkurve + Gehirn)
NACHLAUF = 100       # Frames (ca. 1,7 s), die das Bild nach einer geschafften Runde stehen bleibt
LEISTE = 65          # Leiste unten (Tasten + Legende): Fenster 1360 x 765 = 16:9 wie Fernseher und Beamer
verlauf = []         # bester Anteil der Strecke pro Generation (0..1)
mittelwerte = []     # durchschnittlicher Anteil aller Autos pro Generation (0..1)
rundenzeiten = []    # schnellste Runde pro Generation in Sekunden (None = keiner fertig)
population = None    # start.py setzt hier die laufende Population ein (fuer die Farben der Arten)

# Farben fuer das Fenster
GOLD = (255, 200, 60)
GRUEN = (80, 200, 100)
ROT = (230, 90, 80)
TEXT = (238, 238, 242)
GRAU = (150, 152, 168)
DUNKEL = (24, 26, 34)
HG = (13, 14, 19)              # Hintergrund rechts und unten
KARTE = (24, 26, 35)           # Kaesten im Streifen rechts
KANTE = (48, 51, 66)
AKZENT = (200, 16, 46)         # Rot wie auf dem Poster
POSITIV = (80, 160, 255)       # Gehirn: blau = verstaerkt   (Farben wie beim TensorFlow Playground,
NEGATIV = (255, 150, 50)       # Gehirn: orange = hemmt       auch fuer Rot-Gruen-Schwaeche gut zu unterscheiden)
STRAHL = (110, 215, 255)       # Augen (Sensorstrahlen) und Augen-Knoten im Gehirn
AUTO_GRUEN = (60, 210, 90)
AUTO_GRAU = (165, 165, 172, 110)

if not HEADLESS:
    import pygame
    import numpy as np
    import grafik
    pygame.init()
    # SCALED: Pygame skaliert das Bild passend auf den Bildschirm (wichtig fuer Beamer)
    # Kleiner Bildschirm (Laptop mit 768 Zeilen, Windows-Skalierung 150 %): Fenster passt nicht, untere Tastenleiste fehlt
    zu_klein = os.environ.get("SDL_VIDEODRIVER") != "dummy" and (
        pygame.display.get_desktop_sizes()[0][0] < strecke.breite + PANEL or pygame.display.get_desktop_sizes()[0][1] < 850)
    flags = pygame.SCALED | (pygame.FULLSCREEN if VOLLBILD or zu_klein else 0)
    fenster = pygame.display.set_mode((strecke.breite + PANEL, strecke.hoehe + LEISTE), flags)
    uhr = pygame.time.Clock()
    pygame.display.set_caption("Wie lernt eine KI?")

    def lade_schrift(datei, groesse, ersatz_fett=False):
        """Schriften aus assets/fonts (Barlow, frei unter SIL Open Font License, wie auf dem Poster); sonst Arial."""
        pfad = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts", datei)
        if os.path.exists(pfad):
            return pygame.font.Font(pfad, groesse)
        return pygame.font.SysFont("Arial", groesse, bold=ersatz_fett)

    font = lade_schrift("Barlow-SemiBold.ttf", 22)
    font_klein = lade_schrift("Barlow-Medium.ttf", 17)
    font_fett = lade_schrift("Barlow-Bold.ttf", 17)
    font_gross = lade_schrift("BarlowCondensed-ExtraBoldItalic.ttf", 50, True)    # Ueberschriften (Rennsport-Stil)
    font_titelseite = lade_schrift("BarlowCondensed-ExtraBoldItalic.ttf", 78, True)  # Titel im Menue
    font_riesig = lade_schrift("BarlowCondensed-ExtraBoldItalic.ttf", 170, True)  # Startampel 3, 2, 1
    font_hud = lade_schrift("BarlowCondensed-BoldItalic.ttf", 28, True)           # Anzeige oben links
    font_zahl = lade_schrift("BarlowCondensed-Bold.ttf", 34, True)                # grosse Zahlen rechts
    font_titel = lade_schrift("BarlowCondensed-SemiBold.ttf", 19, True)           # kleine Kasten-Titel
    font_taste = lade_schrift("Barlow-Bold.ttf", 15, True)                        # Tasten-Kaestchen

    def baue_hintergrund():
        """Strecke einmal als Bild vorbereiten (grafik.py): Asphalt, weisse Linien, Curbs, Kies, Baeume, Tribuene."""
        bild = grafik.baue_streckenbild(strecke)
        return pygame.surfarray.make_surface(bild.transpose(1, 0, 2)).convert()

    hintergrund = baue_hintergrund()


def punkte(auto):
    """Bewertung eines Autos. Normal: Checkpoints + Tempo-Bonus. Schummel-Modus: nur Frames bis zum Crash.
    Dazwischen (Regler): Mischung aus beidem."""
    anteil = float(SCHUMMEL)
    if anteil >= 1:
        return auto.frames
    if anteil <= 0:
        return auto.fitness()
    return (1 - anteil) * auto.fitness() + anteil * auto.frames * FRAMES_PUNKTE


_texte = {}   # Zwischenspeicher fuer fertig gerenderte Texte (Text rendern kostet viel Zeit, jedes Bild neu)


def text_bild(text, schrift=None, farbe=TEXT):
    schrift = schrift or font
    schluessel = (text, id(schrift), tuple(farbe))
    if schluessel not in _texte:
        if len(_texte) > 3000:
            _texte.clear()
        _texte[schluessel] = schrift.render(text, True, farbe)
    return _texte[schluessel]


def schreibe(text, pos, schrift=None, farbe=TEXT):
    fenster.blit(text_bild(text, schrift, farbe), pos)


def schreibe_rechts(text, rechts, y, schrift=None, farbe=TEXT):
    """Text so schreiben, dass er bei x = rechts endet."""
    s = text_bild(text, schrift, farbe)
    fenster.blit(s, (rechts - s.get_width(), y))


def schreibe_mittig(text, mitte_x, y, schrift=None, farbe=TEXT):
    s = text_bild(text, schrift, farbe)
    fenster.blit(s, (mitte_x - s.get_width() // 2, y))


def textblock(text, x, y, breite, schrift=None, farbe=TEXT, zeilenabstand=28, max_zeilen=8):
    """Text in Zeilen umbrechen, die hoechstens `breite` Pixel breit sind. Gibt die Hoehe zurueck."""
    schrift = schrift or font
    zeilen, aktuell = [], ""
    for wort in text.split():
        probe = (aktuell + " " + wort).strip()
        if schrift.size(probe)[0] > breite and aktuell:
            zeilen.append(aktuell)
            aktuell = wort
        else:
            aktuell = probe
    zeilen.append(aktuell)
    for i, zeile in enumerate(zeilen[:max_zeilen]):
        schreibe(zeile, (x, y + i * zeilenabstand), schrift, farbe)
    return len(zeilen[:max_zeilen]) * zeilenabstand


def zahl(wert, stellen=1):
    """Zahl mit deutschem Komma: 12.3 -> '12,3'."""
    return f"{wert:.{stellen}f}".replace(".", ",")


# ---------- Autos ----------
_vorlagen = {}      # Lack (weiss, wird eingefaerbt), Teile (fest), Silhouette fuer den Schatten; alles 4x gross
_autobilder = {}    # fertig gedrehte Bilder: (Farbe, Winkelstufe, Deckkraft) -> Bild
_schatten = {}      # Winkelstufe -> weicher Schatten
WINKEL_STUFE = 3    # Grad: so fein werden die Autos gedreht


def _vorlage(name):
    if not _vorlagen:
        pfad = os.path.join(ordner, "assets")
        _vorlagen["lack"] = pygame.image.load(os.path.join(pfad, "auto_lack.png")).convert_alpha()
        _vorlagen["teile"] = pygame.image.load(os.path.join(pfad, "auto_teile.png")).convert_alpha()
    return _vorlagen[name]


def _verkleinern(bild4):
    """4x grosses Bild auf Bildschirmgroesse bringen (Mittelwert aus 4x4 Pixeln: weiche, saubere Kanten)."""
    return pygame.transform.smoothscale(bild4, (max(1, bild4.get_width() // grafik.SKALA),
                                                max(1, bild4.get_height() // grafik.SKALA)))


def auto_bild(farbe, winkel, deckkraft=255):
    """Rennwagen von oben, eingefaerbt und gedreht (zeigt bei Winkel 0 nach rechts)."""
    stufe = round(winkel / WINKEL_STUFE) % (360 // WINKEL_STUFE)
    farbe = tuple(farbe[:3])
    deckkraft = int(deckkraft) // 16 * 16 + 15 if deckkraft < 255 else 255
    schluessel = (farbe, stufe, deckkraft)
    if schluessel not in _autobilder:
        if len(_autobilder) > 4000:
            _autobilder.clear()
        b = _vorlage("lack").copy()
        b.fill(farbe + (255,), special_flags=pygame.BLEND_RGBA_MULT)
        b.blit(_vorlage("teile"), (0, 0))
        b = _verkleinern(pygame.transform.rotozoom(b, -stufe * WINKEL_STUFE, 1.0))
        if deckkraft < 255:
            b.fill((255, 255, 255, deckkraft), special_flags=pygame.BLEND_RGBA_MULT)
        _autobilder[schluessel] = b
    return _autobilder[schluessel]


def _schatten_bild(winkel):
    stufe = round(winkel / WINKEL_STUFE) % (360 // WINKEL_STUFE)
    if stufe not in _schatten:
        b = _vorlage("lack").copy()
        b.blit(_vorlage("teile"), (0, 0))
        b = _verkleinern(pygame.transform.rotozoom(b, -stufe * WINKEL_STUFE, 1.0))
        a = pygame.surfarray.pixels_alpha(b).astype(np.float32)
        import cv2
        a = cv2.GaussianBlur(np.pad(a, 3), (0, 0), 1.4) * 0.5
        s = pygame.Surface((a.shape[0], a.shape[1]), pygame.SRCALPHA)
        s.fill((0, 0, 0, 255))
        pygame.surfarray.pixels_alpha(s)[:] = np.clip(a, 0, 255).astype(np.uint8)
        _schatten[stufe] = s
    return _schatten[stufe]


def male_auto_bei(x, y, winkel, farbe, deckkraft=255, schatten=True, ziel=None):
    ziel = ziel or fenster
    if schatten:
        s = _schatten_bild(winkel)
        ziel.blit(s, s.get_rect(center=(int(x + 2), int(y + 3))))
    bild = auto_bild(farbe, winkel, deckkraft if len(farbe) < 4 else min(deckkraft, farbe[3]))
    ziel.blit(bild, bild.get_rect(center=(int(x), int(y))))


def male_auto_gross(x, y, winkel, farbe, faktor=2.0):
    """Auto groesser zeichnen (fuer Bilder im Menue), direkt aus der 4x-Vorlage: bleibt scharf."""
    b = _vorlage("lack").copy()
    b.fill(tuple(farbe[:3]) + (255,), special_flags=pygame.BLEND_RGBA_MULT)
    b.blit(_vorlage("teile"), (0, 0))
    gross = pygame.transform.smoothscale(b, (int(b.get_width() * faktor / grafik.SKALA),
                                             int(b.get_height() * faktor / grafik.SKALA)))
    gross = pygame.transform.rotozoom(gross, -winkel, 1.0)
    schatten = gross.copy()
    schatten.fill((0, 0, 0, 90), special_flags=pygame.BLEND_RGBA_MULT)
    fenster.blit(schatten, schatten.get_rect(center=(int(x + 2 * faktor), int(y + 3 * faktor))))
    fenster.blit(gross, gross.get_rect(center=(int(x), int(y))))


def male_auto(a, farbe, deckkraft=255, schatten=True):
    male_auto_bei(a.x, a.y, a.winkel, farbe, deckkraft, schatten)


def male_strahlen(auto, ziel=None):
    """Die 5 Augen des Autos: Strahl bis zur Wand, Punkt dort, wo er auftrifft."""
    ziel = ziel or fenster
    r = auto.reichweite + 6   # eigene kleine Ebene um das Auto (schneller als eine fensterbreite Ebene)
    ebene = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)
    ox, oy = int(auto.x) - r, int(auto.y) - r
    mitte = (auto.x - ox, auto.y - oy)
    for rel, frei in zip(auto.sensor_winkel, auto.sensoren):
        if frei <= 0:
            continue   # abgeschaltetes Auge (augen.py): kein Strahl
        w = math.radians(auto.winkel + rel)
        ende = (mitte[0] + math.cos(w) * frei * auto.teiler, mitte[1] + math.sin(w) * frei * auto.teiler)
        pygame.draw.line(ebene, STRAHL + (150,), mitte, ende, 2)
        if frei * auto.teiler < auto.reichweite:   # Wand getroffen: Punkt am Ende
            pygame.draw.circle(ebene, STRAHL + (255,), (int(ende[0]), int(ende[1])), 4)
            pygame.draw.circle(ebene, (255, 255, 255, 255), (int(ende[0]), int(ende[1])), 2)
    ziel.blit(ebene, (ox, oy))


# ---------- Bausteine fuer die Anzeige (Kaesten, Tasten, Leiste) ----------
def karte(x, y, b, h, titel=None):
    """Kasten im Streifen rechts, optional mit kleinem Titel (normale Schreibweise, keine Versalien:
    Versalien-Etiketten ueber jedem Kasten wirken wie eine Vorlage)."""
    pygame.draw.rect(fenster, KARTE, (x, y, b, h), border_radius=10)
    if titel:
        schreibe(titel, (x + 16, y + 10), font_titel, (190, 192, 206))


def taste_kaestchen(taste, x, y, hell=True):
    """Taste als kleines Kaestchen (wie auf der Tastatur). Gibt die Breite zurueck."""
    t = font_taste.render(taste, True, (18, 18, 22) if hell else TEXT)
    b = max(26, t.get_width() + 14)
    pygame.draw.rect(fenster, (120, 122, 132) if hell else (60, 62, 74), (x, y + 2, b, 26), border_radius=5)
    pygame.draw.rect(fenster, (245, 245, 248) if hell else (40, 42, 52), (x, y, b, 25), border_radius=5)
    fenster.blit(t, (x + (b - t.get_width()) // 2, y + 4))
    return b


tasten_hilfe = []    # Tasten unten in der Leiste: [(Taste, Text), ...], setzen start.py, augen.py, beispiele.py
legende_an = False   # Legende rechts in der Leiste (Farben der Autos, Crash-Flecken, Augen)


def leiste(tasten=None, legende=None):
    """Leiste unten ueber die ganze Breite: links die Tasten, rechts die Legende."""
    global _spulen_an
    _spulen_an = False   # spul_knoepfe() schaltet sie nach der Leiste wieder ein
    y0 = strecke.hoehe
    pygame.draw.rect(fenster, HG, (0, y0, fenster.get_width(), LEISTE))
    pygame.draw.rect(fenster, AKZENT, (0, y0, fenster.get_width(), 3))
    x = 18
    liste = list(tasten if tasten is not None else tasten_hilfe)
    if esc_zum_menue and ("Esc", "Ende") in liste:   # steht N schon da, braucht es Esc nicht auch noch
        i = liste.index(("Esc", "Ende"))
        liste[i:i + 1] = [] if ("N", "Menü") in liste else [("Esc", "Menü")]
    for taste, text in liste:
        x += taste_kaestchen(taste, x, y0 + 19) + 8
        schreibe(text, (x, y0 + 21), font_klein, TEXT)
        x += font_klein.size(text)[0] + 24
    if legende if legende is not None else legende_an:
        _legende(fenster.get_width() - 18, y0 + 12)


def _legende(rechts, y):
    """Rechts unten: was die Farben auf der Strecke bedeuten."""
    eintraege = [("fleck", "dunkler Fleck = hier gab es einen Crash"),
                 ("strahl", "helle Strahlen = Augen des besten Autos")]
    zeilen = [eintraege[:-1], eintraege[-1:]]
    for z, zeile in enumerate(zeilen):
        x = rechts
        for art, text in reversed(zeile):
            breite = font_klein.size(text)[0]
            x -= breite
            schreibe(text, (x, y + z * 24), font_klein, GRAU)
            x -= 10
            mitte_y = y + z * 24 + 11
            if art == "strahl":
                pygame.draw.line(fenster, STRAHL, (x - 34, mitte_y), (x - 6, mitte_y), 2)
                pygame.draw.circle(fenster, STRAHL, (x - 6, mitte_y), 4)
                x -= 40
            else:
                pygame.draw.circle(fenster, (60, 52, 44), (x - 7, mitte_y), 6)
                x -= 20
            x -= 18


# ---------- Streifen rechts: Lernkurve ----------
def zeichne_lernkurve(x, y, b, h, live=None):
    """Lernkurve: wie weit das beste Auto (gold) und der Durchschnitt (grau) in jedem Versuch kamen.
    live: wie weit das beste Auto im laufenden Versuch gerade ist (hohler Punkt)."""
    links, unten = x + 56, y + h - 22
    breite, hoehe = b - 70, h - 30
    n = max(10, len(verlauf) + 1)
    def px(i, wert):
        return links + breite * i / (n - 1), unten - hoehe * wert
    for wert, text in ((0, "0 %"), (0.5, "50 %"), (1, "100 %")):
        yy = unten - hoehe * wert
        pygame.draw.line(fenster, KANTE, (links, yy), (links + breite, yy), 1)
        schreibe_rechts(text, links - 6, yy - 10, font_klein, GRAU)
    schreibe_mittig("Versuch", links + breite / 2, unten + 2, font_klein, GRAU)
    schreibe_rechts(str(n), links + breite + 3, unten + 2, font_klein, GRAU)
    for werte, farbe, dicke in ((mittelwerte, GRAU, 2), (verlauf, GOLD, 3)):
        if len(werte) >= 2:
            pygame.draw.lines(fenster, farbe, False, [px(i, w) for i, w in enumerate(werte)], dicke)
        for i, w in enumerate(werte):
            if farbe == GOLD:
                pygame.draw.circle(fenster, (60, 200, 110) if w >= 0.999 else GOLD, px(i, w), 4)
    if live is not None:
        pygame.draw.circle(fenster, GOLD, px(len(verlauf), live), 5, 2)


# ---------- Streifen rechts: Gehirn ----------
AUGEN_NAMEN = ["links", "schräg links", "vorne", "schräg rechts", "rechts"]
auto_werte = None   # Station 1: eigene Werte der Autos (einstellungen.py); None = Standard


def augen_namen(anzahl):
    return {3: ["schräg links", "vorne", "schräg rechts"],
            7: ["links", "60° links", "30° links", "vorne", "30° rechts", "60° rechts", "rechts"]}.get(anzahl, AUGEN_NAMEN)


def _mische(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def zeichne_gehirn(genom, config, auto, blind=(), x0=None, y0=None, b=None, h=None, titel="Gehirn des besten Autos"):
    """Das Gehirn des besten Autos, live. Links die Augen, rechts Lenken und Gas.
    Linien = Verbindungen: blau = verstaerkt, orange = hemmt, dicker = staerker, heller = gerade aktiv.
    blind: Nummern der Augen (0..4), die abgeschaltet sind (augen.py): bekommen ein rotes Kreuz."""
    x0 = strecke.breite + 16 if x0 is None else x0
    y0 = 300 if y0 is None else y0
    b = PANEL - 32 if b is None else b
    h = 300 if h is None else h
    karte(x0, y0, b, h, titel)
    oben, unten = y0 + 64, y0 + h - 44
    eingaenge = list(config.genome_config.input_keys)
    ausgaenge = list(config.genome_config.output_keys)
    aktiv = [(k, c) for k, c in genom.connections.items() if c.enabled]
    # Spalte jedes Knotens = laengster Weg ab den Augen
    schicht = {k: 0 for k in eingaenge}
    for _ in range(len(genom.nodes) + 1):
        for (i, o), _c in aktiv:
            if i in schicht:
                schicht[o] = max(schicht.get(o, 0), schicht[i] + 1)
    letzte = max([schicht.get(k, 1) for k in ausgaenge] + [1])
    for k in ausgaenge:
        schicht[k] = letzte
    spalten = {}
    for k, sch in schicht.items():
        spalten.setdefault(sch, []).append(k)
    links_x, rechts_x = x0 + 130, x0 + b - 96
    pos = {}
    for sch, keys in spalten.items():
        keys.sort(reverse=True)   # Eingaenge -1..-5: so steht "links" oben
        for j, k in enumerate(keys):
            pos[k] = (links_x + (rechts_x - links_x) * sch / letzte, oben + (unten - oben) * (j + 0.5) / len(keys))
    werte = getattr(getattr(auto, "netz", None), "values", {}) or {}
    # Spaltenkoepfe: AUGEN -> DENKEN -> HANDELN
    schreibe("AUGEN", (x0 + 16, y0 + 38), font_titel, STRAHL)
    zwischen = [p[0] for k, p in pos.items() if k not in eingaenge and k not in ausgaenge]
    if zwischen:
        schreibe_mittig("DENKEN", sum(zwischen) / len(zwischen), y0 + 38, font_titel, (205, 207, 220))
    schreibe_rechts("HANDELN", x0 + b - 16, y0 + 38, font_titel, GOLD)
    # Verbindungen auf eine eigene Ebene (durchsichtig je nach Aktivitaet), nur so gross wie der Kasten
    ebene = pygame.Surface((b, h), pygame.SRCALPHA)
    for (i, o), c in sorted(aktiv, key=lambda kc: abs(kc[1].weight)):
        if i in pos and o in pos:
            farbe = POSITIV if c.weight > 0 else NEGATIV
            signal = abs(werte.get(i, 0.5) * c.weight) if werte else 0.6
            deckkraft = int(80 + 175 * min(1.0, signal))
            pygame.draw.line(ebene, farbe + (deckkraft,), (pos[i][0] - x0, pos[i][1] - y0),
                             (pos[o][0] - x0, pos[o][1] - y0), int(1 + min(abs(c.weight), 3) * 1.3))
    fenster.blit(ebene, (x0, y0))
    for k, (px, py) in pos.items():
        p = (int(px), int(py))
        if k in eingaenge:
            nr = eingaenge.index(k)
            frei = auto.sensoren[nr]
            pygame.draw.circle(fenster, _mische((34, 44, 62), STRAHL, frei), p, 10)
            pygame.draw.circle(fenster, (12, 12, 16), p, 10, 2)
            schreibe(augen_namen(len(eingaenge))[nr], (x0 + 16, py - 10), font_klein, TEXT if nr not in blind else ROT)
            if nr in blind:
                schreibe("frei!", (px + 16, py - 10), font_klein, ROT)   # das meldet ein zugehaltenes Auge ans Netz
                pygame.draw.line(fenster, ROT, (px - 9, py - 9), (px + 9, py + 9), 4)
                pygame.draw.line(fenster, ROT, (px - 9, py + 9), (px + 9, py - 9), 4)
        elif k in ausgaenge:
            pygame.draw.circle(fenster, GOLD, p, 11)
            pygame.draw.circle(fenster, (12, 12, 16), p, 11, 2)
        else:
            v = max(-1.0, min(1.0, werte.get(k, 0.0)))
            pygame.draw.circle(fenster, _mische((60, 62, 74), POSITIV if v > 0 else NEGATIV, abs(v)), p, 8)
            pygame.draw.circle(fenster, (12, 12, 16), p, 8, 2)
    # Ausgaenge mit Live-Anzeige: Lenkrad-Schieber und Gas-Balken
    aus = getattr(auto, "aus", [0, 0])
    for idx, k in enumerate(ausgaenge):
        px, py = pos[k]
        if idx == 0:
            schreibe("Lenken", (px + 18, py - 24), font_klein)
            mitte = px + 50
            pygame.draw.line(fenster, GRAU, (mitte - 30, py + 7), (mitte + 30, py + 7), 2)
            pygame.draw.line(fenster, GRAU, (mitte, py + 2), (mitte, py + 12), 1)
            pygame.draw.circle(fenster, GOLD, (int(mitte + 30 * max(-1, min(1, aus[0]))), int(py + 7)), 6)
        else:
            schreibe("Gas", (px + 18, py - 24), font_klein)
            g = (max(-1, min(1, aus[1])) + 1) / 2 if len(aus) > 1 else 0.5
            pygame.draw.rect(fenster, GRAU, (px + 20, py + 1, 60, 11), 1)
            pygame.draw.rect(fenster, GOLD, (px + 20, py + 1, int(60 * g), 11))
    gehirn_legende(x0 + 16, y0 + h - 30)


def gehirn_spalten(x0, y0, x_denken, x_handeln):
    """Spaltenkoepfe (fuer beispiele.py, das sein eigenes Netz zeichnet)."""
    schreibe("AUGEN", (x0 + 16, y0 + 38), font_titel, STRAHL)
    if x_denken is not None:
        schreibe_mittig("DENKEN", x_denken, y0 + 38, font_titel, (205, 207, 220))
    schreibe_rechts("HANDELN", x0 + PANEL - 48, y0 + 38, font_titel, GOLD)


def gehirn_legende(x, y):
    """Eine Zeile unter dem Gehirn: was die Farben der Linien bedeuten."""
    pygame.draw.line(fenster, POSITIV, (x, y + 11), (x + 20, y + 11), 4)
    schreibe("plus", (x + 26, y), font_klein, GRAU)
    pygame.draw.line(fenster, NEGATIV, (x + 106, y + 11), (x + 126, y + 11), 4)
    schreibe("minus", (x + 132, y), font_klein, GRAU)
    schreibe("dick = stark", (x + 200, y), font_klein, GRAU)


# ---------- Tasten ----------
esc_zum_menue = False   # start.py: Esc fuehrt ins Menue, beendet wird nur dort (Besucher lesen Esc als "zurueck")
tastenhaken = None   # start.py setzt hier eine Funktion ein, die auf Tasten reagiert (N = naechster Besucher usw.)
REGLER_AKTIV = True   # C und Pfeil hoch/runter (Belohnung) nur im Training; beim Selbstfahren/Augen-Spiel aus
toast = ("", 0)       # kurze Meldung nach einer Tastenaenderung: (Text, Zeitpunkt in ms, bis zu dem sie sichtbar bleibt)
klicks = []   # Mausklicks seit dem letzten Abholen (fuer Knoepfe, z.B. "Fertig" beim Selbstfahren)
SPULEN = 6             # Zeitraffer: So viele Schritte je Bild, solange die Leertaste (oder der Knopf) gedrueckt ist
SPUL_FELDER = [(590, 0, 238, 40), (836, 0, 164, 40)]   # in der Leiste: Zeitraffer, Springen
_spulen_an = False     # stehen die beiden Knoepfe gerade im Bild?
sprung = False         # Z gedrueckt: zum Ende springen (wer springt, setzt es wieder zurueck)
_sprung_bis = None     # Station 1: bis zu welchem Versuch gesprungen wird (None = gar nicht)
_sprung_bild = 0       # Zeitpunkt des letzten gezeichneten Bildes beim Springen
erklaerung = None    # Text unten im Streifen rechts (start.py kann ihn pro Station setzen)


def melde(text, sekunden=4):
    """Kurze Meldung zeigen (Zeilen mit | trennen), damit man sieht, dass die Taste etwas getan hat."""
    global toast
    toast = (text, pygame.time.get_ticks() + int(sekunden * 1000))


def _spul_feld(i):
    return pygame.Rect(SPUL_FELDER[i]).move(0, strecke.hoehe + 13)


def spult():
    """Wird gerade der Zeitraffer gehalten? Loslassen = wieder normales Tempo."""
    if not _spulen_an or HEADLESS:
        return False
    return bool(pygame.key.get_pressed()[pygame.K_SPACE] or
                (pygame.mouse.get_pressed()[0] and _spul_feld(0).collidepoint(pygame.mouse.get_pos())))


def spul_knoepfe(ziel="zum Ende"):
    """Zwei Knoepfe in der Leiste: Leertaste halten = Zeitraffer (man sieht weiter alles), Z = springen. Nach leiste() rufen."""
    global _spulen_an
    _spulen_an = True
    maus = pygame.mouse.get_pos()
    for i, (taste, text, an) in enumerate((("Leertaste", "halten: Zeitraffer", spult()), ("Z", ziel, _sprung_bis is not None))):
        r = _spul_feld(i)
        pygame.draw.rect(fenster, AKZENT if an else (46, 48, 62) if r.collidepoint(maus) else (30, 32, 42), r, border_radius=8)
        pygame.draw.rect(fenster, GOLD if an else KANTE, r, 2, border_radius=8)
        x = r.x + 8
        x += taste_kaestchen(taste, x, r.y + 6) + 8
        schreibe(text, (x, r.y + 9), font_klein, TEXT)


def vollbild():
    """F: Vollbild an/aus. Manche Bildschirmtreiber koennen das nicht, dann bleibt das Fenster, wie es ist."""
    try:
        pygame.display.toggle_fullscreen()
    except pygame.error:
        pass


weiter_taste = False   # Leertaste oder Enter wurde gedrueckt (eltern.py wartet darauf)


def verarbeite_tasten():
    """Tasten abfragen (Esc, F, C, und die Tasten von start.py). Muss oft passieren, sonst friert das Fenster ein."""
    global SCHUMMEL, sprung, weiter_taste
    for event in pygame.event.get():
        if event.type == pygame.KEYDOWN and event.key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
            weiter_taste = True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE and esc_zum_menue and tastenhaken:
            tastenhaken(pygame.K_n)
            continue
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            pygame.quit()
            sys.exit()
        if event.type == pygame.KEYDOWN and event.key == pygame.K_f:
            vollbild()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if _spulen_an and _spul_feld(1).collidepoint(event.pos):
                sprung = True
            elif not (_spulen_an and _spul_feld(0).collidepoint(event.pos)):
                klicks.append(event.pos)
        elif _spulen_an and event.type == pygame.KEYDOWN and event.key == pygame.K_z:
            sprung = True
        elif REGLER_AKTIV and event.type == pygame.KEYDOWN and event.key == pygame.K_c:
            SCHUMMEL = 0.0 if SCHUMMEL else 1.0
            print("Schummel-Modus", "AN" if SCHUMMEL else "AUS")
            melde("Schummeln AN: Punkte nur fürs Nicht-Crashen.|Nach einigen Versuchen wird es langsamer." if SCHUMMEL
                  else "Schummeln AUS: wieder Checkpoints und Tempo.|Nach einigen Versuchen wird es wieder schneller.")
        elif REGLER_AKTIV and event.type == pygame.KEYDOWN and event.key in (pygame.K_UP, pygame.K_DOWN):
            schritt = SCHUMMEL_STUFE if event.key == pygame.K_UP else -SCHUMMEL_STUFE
            SCHUMMEL = min(1.0, max(0.0, round((SCHUMMEL + schritt) / SCHUMMEL_STUFE) * SCHUMMEL_STUFE))
            print(f"Belohnung: {SCHUMMEL * 100:.0f} % Ueberleben")
            melde(f"Belohnung: {round((1 - SCHUMMEL) * 100)} % Fortschritt, {round(SCHUMMEL * 100)} % Überleben|"
                  "Wirkt ab dem nächsten Versuch.")
        elif event.type == pygame.KEYDOWN and tastenhaken:
            tastenhaken(event.key)


# ---------- Ueberlagerungen auf der Strecke ----------
def hud_kasten(x, y, b, h, farbe=(14, 14, 20, 225)):
    """Anzeige-Kasten im Rennsport-Stil (wie Einblendungen im Fernsehen): schraeg abgeschnitten, roter Streifen links."""
    flaeche = pygame.Surface((b, h), pygame.SRCALPHA)
    schraeg = min(22, h // 3)
    pygame.draw.polygon(flaeche, farbe, [(0, 0), (b, 0), (b - schraeg, h), (0, h)])
    pygame.draw.rect(flaeche, AKZENT + (255,), (0, 0, 7, h))
    fenster.blit(flaeche, (x, y))


def hud_titel(titel, zeile=""):
    """Kleine Anzeige oben links (Titel + eine Zeile), halb durchsichtig, damit man die Strecke noch sieht."""
    b = max(font_hud.size(titel.upper())[0], font_klein.size(zeile)[0]) + 58
    hud_kasten(10, 10, b, 64 if zeile else 40, (12, 12, 18, 200))
    schreibe(titel.upper(), (26, 11), font_hud)
    if zeile:
        schreibe(zeile, (27, 44), font_klein, (215, 216, 226))


def hud_unterwegs(lebende, gesamt):
    """Oben links im Training: wie viele Autos fahren noch? Zahl + duenner Balken."""
    b = 236
    hud_kasten(10, 10, b, 58, (12, 12, 18, 200))
    schreibe(f"{lebende}", (26, 8), font_gross if lebende < 100 else font_hud)
    breite_zahl = font_gross.size(f"{lebende}")[0]
    schreibe(f"von {gesamt} Autos", (32 + breite_zahl, 14), font_klein, (215, 216, 226))
    schreibe("fahren noch", (32 + breite_zahl, 33), font_klein, GRAU)


def meldungs_kasten(text, y=84):
    """Meldung nach einem Tastendruck (Zeilen mit | getrennt), mit goldenem Rand."""
    zeilen_t = text.split("|")
    b = max(font_klein.size(z)[0] for z in zeilen_t) + 36
    kasten = pygame.Surface((b, 14 + 24 * len(zeilen_t)), pygame.SRCALPHA)
    kasten.fill((12, 12, 18, 235))
    pygame.draw.rect(kasten, GOLD, kasten.get_rect(), 2, border_radius=4)
    fenster.blit(kasten, (10, y))
    for i, z in enumerate(zeilen_t):
        schreibe(z, (24, y + 7 + i * 24), font_fett if i == 0 else font_klein, GOLD if i == 0 else TEXT)


def banner(titel, zeile, alter, farbe=GOLD):
    """Grosse Einblendung oben in der Mitte der Strecke (z.B. Runde geschafft). alter: Frames seit Beginn."""
    rein = min(1.0, alter / 12)
    deck = 1.0 if alter < 110 else max(0.0, 1 - (alter - 110) / 30)
    if deck <= 0:
        return
    tb = font_gross.size(titel)[0]
    zb = font.size(zeile)[0]
    b = max(tb, zb) + 80
    h = 96
    x = (strecke.breite - b) // 2
    y = int(-h + (h + 14) * (1 - (1 - rein) ** 3))
    flaeche = pygame.Surface((b, h), pygame.SRCALPHA)
    pygame.draw.polygon(flaeche, (12, 12, 18, int(230 * deck)), [(16, 0), (b, 0), (b - 16, h), (0, h)])
    pygame.draw.polygon(flaeche, farbe + (int(255 * deck),), [(16, 0), (b, 0), (b - 2, 6), (14, 6)])
    t = font_gross.render(titel, True, farbe)
    t.set_alpha(int(255 * deck))
    flaeche.blit(t, ((b - tb) // 2, 8))
    z = font.render(zeile, True, TEXT)
    z.set_alpha(int(255 * deck))
    flaeche.blit(z, ((b - zb) // 2, 62))
    fenster.blit(flaeche, (x, y))


# ---------- Versuch 1: zeigen, dass alles Zufall ist ----------
ZUFALL_FPS = 18        # der erste Versuch laeuft in Zeitlupe: im Schnitt crasht ein Auto schon nach etwa 15 Frames
ZUFALL_FARBEN = {"links": STRAHL, "geradeaus": (245, 245, 250), "rechts": NEGATIV}


def richtung_am_start(auto, weg):
    """Wohin ist ein Auto gleich nach dem Start gefahren? Vergleicht seinen Ort nach hoechstens 20 Frames mit der
    Startrichtung. Weniger als 8 Grad Abweichung zaehlt als geradeaus."""
    x, y = weg[min(len(weg) - 1, 20)]
    w = math.degrees(math.atan2(y - weg[0][1], x - weg[0][0])) - auto.strecke.start_winkel
    w = (w + 180) % 360 - 180
    return "geradeaus" if abs(w) < 8 else ("rechts" if w > 0 else "links")


def zeichne_wege():
    """Die Spur jedes Autos in Versuch 1, Farbe nach der Richtung am Start: ein Faecher in alle Richtungen."""
    for a, weg in zip(szene["autos"], szene["wege"]):
        if len(weg) > 1:
            pygame.draw.aalines(fenster, ZUFALL_FARBEN[richtung_am_start(a, weg)], False, weg)


def zeichne_zufall():
    """Standbild am Ende von Versuch 1: Wie viele fuhren in welche Richtung?"""
    anzahl = {k: 0 for k in ZUFALL_FARBEN}
    for a, weg in zip(szene["autos"], szene["wege"]):
        anzahl[richtung_am_start(a, weg)] += 1
    b, h = 620, 168
    x = (strecke.breite - b) // 2
    y = strecke.hoehe - h - 16 if strecke.start[1] < strecke.hoehe * 0.55 else 84   # nicht ueber die Spuren am Start
    hud_kasten(x, y, b, h, (12, 12, 18, 240))
    schreibe("REINER ZUFALL", (x + 28, y + 10), font_hud, GOLD)
    schreibe("Kein Auto hat etwas gelernt. Jedes Gehirn ist ausgewürfelt.", (x + 28, y + 44), font_klein, TEXT)
    for i, (k, n) in enumerate(anzahl.items()):
        px = x + 28 + i * 190
        schreibe(str(n), (px, y + 72), font_gross, ZUFALL_FARBEN[k])
        schreibe(k, (px + font_gross.size(str(n))[0] + 10, y + 96), font_klein, TEXT)
    schreibe("W: neue Gehirne würfeln", (x + 28, y + 136), font_klein, GRAU)


def startampel():
    """Startampel 3, 2, 1, LOS! ueber dem aktuellen Bild (wie beim Rennstart)."""
    if HEADLESS:
        return
    hinter = fenster.copy()
    breite = strecke.breite
    schritte = [("3", 1, ROT), ("2", 2, ROT), ("1", 3, ROT), ("LOS!", 4, GRUEN)]
    for wort, an, farbe in schritte:
        start = pygame.time.get_ticks()
        while pygame.time.get_ticks() - start < (450 if wort == "LOS!" else 600):
            verarbeite_tasten()
            fenster.blit(hinter, (0, 0))
            dunkel = pygame.Surface((breite, strecke.hoehe), pygame.SRCALPHA)
            dunkel.fill((0, 0, 0, 130))
            fenster.blit(dunkel, (0, 0))
            # Ampel: vier Lampen nebeneinander in einem Gehaeuse, gehen nacheinander rot an, bei LOS alle gruen
            x0 = breite // 2 - 4 * 74 // 2
            pygame.draw.rect(fenster, (8, 8, 10), (x0 - 18, 146, 4 * 74 + 36, 100), border_radius=20)
            pygame.draw.rect(fenster, (60, 60, 66), (x0 - 18, 146, 4 * 74 + 36, 100), 2, border_radius=20)
            for i in range(4):
                leuchtet = i < an
                lampe = (GRUEN if wort == "LOS!" else (235, 40, 40)) if leuchtet else (44, 44, 50)
                mitte = (x0 + 37 + i * 74, 196)
                if leuchtet:
                    schein = pygame.Surface((100, 100), pygame.SRCALPHA)
                    pygame.draw.circle(schein, lampe + (70,), (50, 50), 46)
                    fenster.blit(schein, (mitte[0] - 50, mitte[1] - 50))
                pygame.draw.circle(fenster, lampe, mitte, 28)
            schreibe_mittig(wort, breite // 2, 270, font_riesig, farbe)
            pygame.display.flip()
            uhr.tick(FPS)


# ---------- Ein Bild vom Training ----------
szene = {"frame": 0, "spuren": None, "gemeldet": set(), "banner": None, "farben": None,
         "arten": 0, "rekord": None, "autos": [], "wege": None, "zufall_ende": False}


def neue_szene():
    """Zu Beginn jeder sichtbaren Fahrt: Crash-Flecken loeschen, Einblendung zuruecksetzen."""
    szene["frame"] = 0
    szene["spuren"] = hintergrund.copy()   # Strecke + Crash-Flecken dieses Versuchs
    szene["gemeldet"] = set()
    szene["banner"] = None
    szene["wege"], szene["zufall_ende"] = None, False
    zeiten = [t for t in rundenzeiten if t is not None]
    szene["rekord"] = min(zeiten) if zeiten else None


def _crash_fleck(a):
    """Dunkler Fleck, wo ein Auto rausgeflogen ist. Bleibt fuer diesen Versuch: zeigt die schweren Stellen."""
    s = szene["spuren"]
    for r, d in ((7, 26), (4, 34)):
        fleck = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)
        pygame.draw.circle(fleck, (40, 30, 22, d), (r, r), r)
        s.blit(fleck, (int(a.x) - r, int(a.y) - r))


autos_je_versuch = 50


def zeichne(autos, titel, bestes, genom, config):
    verarbeite_tasten()
    f = szene["frame"]
    farben = szene["farben"] or [AUTO_GRUEN] * len(autos)
    if szene["spuren"] is None:
        neue_szene()
    # neu kaputte Autos: Crash-Fleck; erstes fertiges Auto: Einblendung "Runde geschafft"
    for i, a in enumerate(autos):
        if not a.lebt and i not in szene["gemeldet"]:
            szene["gemeldet"].add(i)
            if a.runde_fertig:
                if szene["banner"] is None:
                    zeit = a.frames / FPS
                    rekord = szene["rekord"] is not None and zeit < szene["rekord"] - 0.05
                    szene["banner"] = (f, "NEUER REKORD!" if rekord else "RUNDE GESCHAFFT!",
                                       f"{zahl(zeit)} Sekunden" + (f"  (vorher {zahl(szene['rekord'])} s)" if rekord else ""))
                    if szene["rekord"] is None and any(t == "E" for t, _ in tasten_hilfe):   # erste Runde in Station 1
                        szene["banner"] = szene["banner"][:2] + (szene["banner"][2] + ".  Weiter: Taste E",)
            else:
                _crash_fleck(a)
    fenster.blit(szene["spuren"], (0, 0))   # Strecke mit den Crash-Flecken
    if szene["wege"]:
        zeichne_wege()
    # Wracks verblassen schnell, fertige Autos bleiben kurz stehen; dann die fahrenden obendrauf
    for i, a in enumerate(autos):
        if not a.lebt:
            alter = f + 1 - a.frames
            if a.runde_fertig:
                deck = 255 if alter < 90 else max(0, 255 - (alter - 90) * 8)
                if deck > 0:
                    male_auto(a, farben[i], deck)
            else:
                deck = max(0, 190 - alter * 5)
                if deck > 0:
                    male_auto(a, (95, 95, 102), deck, schatten=False)
    for i, a in enumerate(autos):
        if a.lebt and i != bestes:
            male_auto(a, farben[i])
    # bestes Auto: Augen-Strahlen, weisser Ring, Auto obendrauf
    best = autos[bestes]
    if best.lebt:
        male_strahlen(best)
        ring = pygame.Surface((44, 44), pygame.SRCALPHA)
        pygame.draw.circle(ring, (255, 255, 255, 60), (22, 22), 20)
        pygame.draw.circle(ring, (255, 255, 255, 230), (22, 22), 20, 2)
        fenster.blit(ring, (int(best.x) - 22, int(best.y) - 22))
    male_auto(best, farben[bestes])
    # oben links: wie viele fahren noch, darunter Schummel-Hinweis und Meldungen
    lebende = sum(a.lebt for a in autos)
    hud_unterwegs(lebende, len(autos))
    y = 76
    if SCHUMMEL:
        text = ("Schummeln: Punkte nur fürs Nicht-Crashen" if SCHUMMEL >= 1 else
                f"Belohnung: {round((1 - SCHUMMEL) * 100)} % Fortschritt, {round(SCHUMMEL * 100)} % Überleben")
        b = font_fett.size(text)[0] + 32
        kasten = pygame.Surface((b, 32), pygame.SRCALPHA)
        kasten.fill((150, 14, 36, 225))
        fenster.blit(kasten, (10, y))
        schreibe(text, (24, y + 6), font_fett)
        y += 40
    text, bis = toast
    if text and pygame.time.get_ticks() < bis:   # Meldung nach Tastendruck (C, Belohnungs-Regler)
        meldungs_kasten(text, y)
    if szene["banner"]:
        start, t1, t2 = szene["banner"]
        banner(t1, t2, f - start, (60, 220, 120) if t1.startswith("NEUER") else GOLD)
    if szene["zufall_ende"]:
        zeichne_zufall()
    zeichne_streifen(titel, genom, config, best, max(a.anteil() for a in autos))
    leiste()
    if _sprung_bis is not None:
        spul_knoepfe("anhalten")
        hud_kasten(260, 300, 480, 96, (12, 12, 18, 240))
        schreibe("SPULE VOR", (290, 308), font_hud, GOLD)
        schreibe(f"{titel}. Alles wird gerechnet, nur nicht gezeigt.", (290, 350), font_klein, TEXT)
    else:
        spul_knoepfe("10 Versuche" if any(rundenzeiten) else "zur 1. Runde")
    pygame.display.flip()
    uhr.tick(ZUFALL_FPS if szene["wege"] and not szene["zufall_ende"] and f < 90 else FPS)


def zeichne_streifen(titel, genom, config, best, live):
    """Streifen rechts: Versuch, Lernkurve, Gehirn, kurze Erklaerung."""
    x0, b = strecke.breite + 16, PANEL - 32
    pygame.draw.rect(fenster, HG, (strecke.breite, 0, PANEL, strecke.hoehe))
    schreibe(titel.upper(), (x0 + 2, 4), font_gross)
    unter = "Generation " + titel.split()[-1] if titel.startswith("Versuch") else ""
    if szene["arten"] and szene["arten"] > 1 and unter:   # meist gibt es nur eine Art, dann nichts dazu sagen
        unter = "Farbe = Familie (Art)"   # die Versuchsnummer steht schon gross darueber
    schreibe(unter, (x0 + 4, 60), font_klein, GRAU)
    # Lernkurve
    karte(x0, 92, b, 218, "Lernkurve: wie weit?")
    jetzt = f"{live * 100:.0f} %"
    schreibe_rechts(jetzt, x0 + b - 14, 92 + 2, font_zahl, GOLD)
    schreibe_rechts("jetzt:", x0 + b - 22 - font_zahl.size(jetzt)[0], 92 + 14, font_klein, GRAU)
    zeichne_lernkurve(x0 + 4, 92 + 44, b - 8, 122, live)
    zeiten = [t for t in rundenzeiten if t is not None]
    if zeiten:
        erste = next(i for i, t in enumerate(rundenzeiten) if t is not None) + 1
        schreibe_rechts(f"1. Runde: Versuch {erste}", x0 + b - 4, 60, font_klein, GOLD)
        schreibe(f"Rekordrunde {zahl(min(zeiten))} s", (x0 + 16, 92 + 190), font_fett, GOLD)
        if rundenzeiten[-1] is not None:
            schreibe_rechts(f"zuletzt {zahl(rundenzeiten[-1])} s", x0 + b - 14, 92 + 190, font_klein, GRAU)
    else:
        schreibe("100 % = eine ganze Runde", (x0 + 16, 92 + 190), font_klein, GRAU)
    # Die Legende bleibt immer stehen: Sonst weiss spaeter niemand mehr, was die graue Linie ist
    pygame.draw.line(fenster, GOLD, (x0 + 16, 92 + 179), (x0 + 34, 92 + 179), 3)
    schreibe("bestes Auto", (x0 + 40, 92 + 168), font_klein, TEXT)
    pygame.draw.line(fenster, GRAU, (x0 + 134, 92 + 179), (x0 + 152, 92 + 179), 2)
    schreibe(f"Durchschnitt aller {autos_je_versuch}", (x0 + 158, 92 + 168), font_klein, TEXT)
    # Gehirn
    zeichne_gehirn(genom, config, best, x0=x0, y0=320, b=b, h=272)
    # Erklaerung
    if erklaerung is not None:
        zeilen = erklaerung
    elif 0 < SCHUMMEL < 1:
        zeilen = ["Gemischte Belohnung", "Pfeil hoch/runter ändert die Mischung.",
                  "Ab wann bleiben die Autos lieber", "sicher, statt die Runde zu fahren?"]
    elif SCHUMMEL:
        zeilen = ["Was wird belohnt?", "Nur noch: Wie lange fährt es ohne Crash?",
                  "Schau aufs Gas: Was lernen die Autos?"]
    elif not verlauf:
        zeilen = ["Versuch 1: nur Zufall", "Die Zahlen in jedem Gehirn sind zufällig.",
                  "Noch hat kein Auto etwas gelernt."]
    elif not zeiten and max(verlauf) < 0.15:   # gemessen: bis etwa Versuch 5 bleibt die Kurve flach
        zeilen = ["Noch kommt keines weit", "Die besten bekommen Kinder: zwei Gehirne",
                  "gemischt, dazu Zufallsänderungen.", "Ab und zu ist eines davon besser."]
    elif not zeiten:
        zeilen = ["Warum werden sie besser?", "Nur die besten bekommen Kinder: zwei",
                  "Gehirne gemischt, zufällig verändert.", "Was hilft, bleibt erhalten."]
    elif rundenzeiten and rundenzeiten[0] is not None and len(verlauf) <= 5:
        zeilen = ["Schon im 1. Versuch eine Runde", "Zufallstreffer: Mindestens eines",
                  f"von {autos_je_versuch} Zufallsgehirnen lenkte schon passend.", "Mit Links- und Rechtskurven muss sie lernen."]
    else:
        zeilen = ["Warum klappt die ganze Runde?", "Das Gehirn speichert keine Strecke, nur eine",
                  "Regel: Was tun bei welchem Abstand?", "Die hilft oft auch in der nächsten Kurve."]
    for i, zeile in enumerate(zeilen):
        schreibe(zeile, (x0 + 2, 604 + i * 22), font_fett if i == 0 else font_klein,
                 (ROT if SCHUMMEL else GOLD) if i == 0 else (205, 207, 220))


def steuere(auto, netz):
    """Sensoren ins Netz, Ausgaenge (Lenken, Gas) ans Auto."""
    aus = netz.activate(auto.messe_sensoren())
    auto.aus = aus     # merken fuer die Anzeige (Lenkrad, Gas)
    auto.netz = netz   # fuer die Anzeige: welche Knoten gerade aktiv sind (netz.values)
    auto.schritt(aus[0], aus[1] if len(aus) > 1 else None)


def art_farben(genomes):
    """Farbe jedes Autos = Farbe seiner Art (Spezies). NEAT teilt aehnliche Gehirne in Arten ein."""
    if HEADLESS or population is None:
        return None
    arten = population.species.genome_to_species
    szene["arten"] = len(population.species.species)
    return [grafik.ART_FARBEN[(arten.get(gid, 1) - 1) % len(grafik.ART_FARBEN)] for gid, _ in genomes]


def _springt():
    """Station 1: Z springt bis zur ersten ganzen Runde (hoechstens 40 Versuche), danach je 10 Versuche weiter. Nochmal Z haelt an."""
    global sprung, _sprung_bis
    if HEADLESS:
        return False
    if sprung:
        sprung = False
        _sprung_bis = None if _sprung_bis is not None else len(verlauf) + (10 if any(rundenzeiten) else 40)
    return _sprung_bis is not None


def _bild_faellig(frame):
    """Soll dieser Schritt gezeichnet werden? Normal jeder, im Zeitraffer jeder SPULEN-te, beim Springen 4 Bilder je Sekunde."""
    global _sprung_bild
    if _springt():
        if pygame.time.get_ticks() - _sprung_bild < 250:
            return False
        _sprung_bild = pygame.time.get_ticks()
        return True
    return frame % SPULEN == 0 if spult() else True


def _standbild(bilder, zeichne_eins):
    """Bild stehen lassen. Zeitraffer verkuerzt es, Springen laesst es weg."""
    i = 0
    while i < bilder and not _springt():
        zeichne_eins()
        i += SPULEN if spult() else 1


def fahre_lauf(netze, genomes, config, lauf, titel):
    """Alle Autos fahren einen Lauf (eine Strecke in einer Richtung). Gibt die Autos zurueck."""
    global _sprung_bis, autos_je_versuch
    autos_je_versuch = len(netze)
    autos = [Auto(lauf, auto_werte) for _ in netze]
    zeigen = not HEADLESS and lauf is strecke   # nur den ersten Lauf zeichnen
    bestes = 0
    if zeigen:
        neue_szene()
        szene["farben"] = art_farben(genomes)
        if bewerte.zaehler == 1 and not SCHUMMEL:   # Versuch 1: Spuren merken
            szene["autos"], szene["wege"] = autos, [[(a.x, a.y)] for a in autos]
    for frame in range(MAX_FRAMES):
        if not any(a.lebt for a in autos):
            break
        for auto, netz in zip(autos, netze):
            if auto.lebt:
                steuere(auto, netz)
        if zeigen:
            szene["frame"] = frame + 1
            for a, weg in zip(autos, szene["wege"] or ()):
                if a.lebt or len(weg) <= a.frames:
                    weg.append((a.x, a.y))
            # nicht jeden Frame wechseln (sonst flackert das Netz), aber sofort, wenn das beste Auto kaputt ist
            if frame % 15 == 0 or not autos[bestes].lebt:
                lebende = [i for i, a in enumerate(autos) if a.lebt]
                if lebende:       # Ring nur auf lebende Autos, sonst bleibt er an einem Wrack haengen
                    bestes = max(lebende, key=lambda i: punkte(autos[i]))
            if _bild_faellig(frame):
                zeichne(autos, titel, bestes, genomes[bestes][1], config)
            if frame == 0 and bewerte.zaehler == 1 and not _springt():   # allererster Versuch einer neuen Strecke: Startampel
                startampel()
        elif not HEADLESS and frame % 10 == 0:
            verarbeite_tasten()   # mehrere Strecken auf einmal (python train.py track1 track2): nur die erste sieht man
    if zeigen:
        sieger = max(range(len(autos)), key=lambda i: punkte(autos[i]))

        def stehen():
            szene["frame"] += 1
            zeichne(autos, titel, sieger, genomes[sieger][1], config)
        if szene["wege"]:
            szene["zufall_ende"] = True
            _standbild(5 * FPS, stehen)
        if szene["rekord"] is None and any(a.runde_fertig for a in autos):
            _sprung_bis = None   # Z erst in diesem Versuch gedrueckt: die erste Runde trotzdem nicht ueberspringen
        if szene["banner"] is not None:
            # Runde geschafft: das Bild kurz stehen lassen, damit man die Einblendung lesen kann
            _standbild(NACHLAUF, stehen)
    return autos


def _schafft_runde(netze, lauf):
    """Vorab ohne Bild rechnen: Schafft in diesem Versuch ein Auto die ganze Runde? (Gleiche Netze fahren immer gleich.)"""
    for netz in netze:
        auto = Auto(lauf, auto_werte)
        for _ in range(MAX_FRAMES):
            if not auto.lebt:
                break
            steuere(auto, netz)
        if auto.runde_fertig:
            return True
    return False


def bewerte(genomes, config):
    global _sprung_bis
    vorher = any(rundenzeiten)
    generation = bewerte.zaehler
    bewerte.zaehler += 1
    netze = [neat.nn.FeedForwardNetwork.create(g, config) for _, g in genomes]
    titel = f"Versuch {generation + 1}"   # fuer Besucher: "Versuch" statt "Generation"
    if not HEADLESS and _springt() and not vorher and _schafft_runde(netze, laeufe[0]):
        _sprung_bis = None   # in diesem Versuch faellt die erste Runde: nicht ueberspringen, sondern zeigen
    alle = [fahre_lauf(netze, genomes, config, lauf, titel) for lauf in laeufe]
    bewerte.letzte_laeufe = alle   # fuer messungen.py (z.B. wie viele Frames insgesamt gefahren wurden)

    # Fitness = Punkte der Fahrt (bei mehreren Strecken die Summe)
    for i, (_, genom) in enumerate(genomes):
        genom.fitness = sum(punkte(autos[i]) for autos in alle)
    # Balken und Rundenzeit im Fenster: nur die Fahrt, die man sieht (sonst passt die Zahl nicht zum Bild)
    sichtbar = alle[0]
    verlauf.append(max(a.anteil() for a in sichtbar))
    mittelwerte.append(sum(a.anteil() for a in sichtbar) / len(sichtbar))
    zeiten = [a.frames / FPS for a in sichtbar if a.runde_fertig]
    rundenzeiten.append(min(zeiten) if zeiten else None)
    if not HEADLESS and population is not None:   # erst jetzt: N oder E im Standbild verliert den Versuch nicht
        _zeige_eltern(genomes, sichtbar, generation)
    if _sprung_bis is not None and (len(verlauf) >= _sprung_bis or (zeiten and not vorher)):
        _sprung_bis = None   # angekommen: Der naechste Versuch laeuft wieder normal
    # fuers Terminal zusaetzlich: bestes Netz im Schnitt ueber alle Strecken
    schnitt = max(sum(autos[i].anteil() for autos in alle) / len(alle) for i in range(len(genomes)))

    # bestes Netz dieses Trainings speichern (ueberschreibt die Datei vom letzten Training)
    # im Schummel-Modus nicht speichern, sonst ersetzt ein Schnecken-Netz das gute Netz
    top = max((g for _, g in genomes), key=lambda g: g.fitness)
    # nur Netze fuer das normale Auto speichern (Augen, Sicht, Lenkung, Tempo), sonst passt die Datei nicht zu --zeige
    normal = auto_werte is None or auto_werte.get("teiler", SENSOR_REICHWEITE) == SENSOR_REICHWEITE and (auto_werte["winkel"], auto_werte["reichweite"], auto_werte["lenkung"],
                                    auto_werte["tempo"]) == (SENSOR_WINKEL, SENSOR_REICHWEITE, sim.MAX_LENKUNG, sim.MAX_TEMPO)
    if not SCHUMMEL and normal and top.fitness > bewerte.rekord:
        bewerte.rekord = top.fitness
        try:
            with open(DATEI, "wb") as f:
                pickle.dump(top, f)
        except OSError as fehler:   # z. B. von Virenscanner oder Cloud-Sync gesperrt: weiterspielen
            print("Netz nicht gespeichert:", fehler)

    text = f"Generation {generation:3d}: bestes Auto {verlauf[-1] * 100:.0f} %"
    if len(alle) > 1:
        text += f", Schnitt aller {len(alle)} Strecken {schnitt * 100:.0f} %"
    if zeiten:
        text += f", schnellste Runde {min(zeiten):.1f} s"
    if SCHUMMEL >= 1:
        text += "  [Schummel-Modus]"
    elif SCHUMMEL:
        text += f"  [Belohnung {SCHUMMEL * 100:.0f} % Überleben]"
    print(text)


def _zeige_eltern(genomes, autos, generation):
    """Nach Versuch 2 und nach der ersten ganzen Runde (oefter stoert es): bestes Kind mit seinen Eltern (eltern.py)."""
    import eltern
    vorige = bewerte.vorige if generation and generation == bewerte.vorige_nr + 1 else {}
    bewerte.vorige, bewerte.vorige_nr = eltern.merke(genomes, autos), generation
    erste_runde = rundenzeiten[-1] is not None and not any(rundenzeiten[:-1])
    if vorige and (generation == 1 or erste_runde) and not _springt() and not spult():
        kind = eltern.bestes_kind(genomes, autos, vorige, population.reproduction.ancestors)
        if kind:
            eltern.zeige(*kind, versuch=generation + 1)


bewerte.vorige, bewerte.vorige_nr = {}, -1
bewerte.zaehler = 0
bewerte.rekord = float("-inf")


def lade_strecke(neue_namen):
    """Andere Strecke(n) laden und das Training von vorn beginnen (fuer start.py: naechster Besucher)."""
    global namen, laeufe, strecke, hintergrund, SCHUMMEL, sprung, _sprung_bis
    sprung, _sprung_bis = False, None
    SCHUMMEL = 0.0   # jeder neue Besucher startet normal
    namen = neue_namen
    laeufe = [Strecke(n) for n in namen]
    strecke = laeufe[0]
    verlauf.clear()
    mittelwerte.clear()
    rundenzeiten.clear()
    bewerte.zaehler = 0
    bewerte.rekord = float("-inf")
    if not HEADLESS:
        hintergrund = baue_hintergrund()


def zeige(config):
    """Gespeichertes Netz immer wieder fahren lassen (Backup fuer die Con)."""
    try:
        with open(DATEI, "rb") as f:
            genom = pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError):   # fehlt oder beschaedigt: festes Netz nehmen
        with open(os.path.join(ordner, "referenz_netz.pkl"), "rb") as f:
            genom = pickle.load(f)
    netz = neat.nn.FeedForwardNetwork.create(genom, config)
    while True:
        auto = Auto(strecke)
        neue_szene()
        while auto.lebt:
            steuere(auto, netz)
            szene["frame"] += 1
            zeichne([auto], "Fertig gelernt", 0, genom, config)


if __name__ == "__main__":
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         os.path.join(ordner, "config-neat.txt"))
    if ZEIGEN:
        zeige(config)
    else:
        population = neat.Population(config)
        population.add_reporter(neat.StdOutReporter(False))
        legende_an = True
        tasten_hilfe = [("C", "Schummeln"), ("F", "Vollbild"), ("Esc", "Ende")]
        sieger = population.run(bewerte, GENERATIONEN)
        print("Bestes Netz:", sieger.size(), "(Knoten, Verbindungen), gespeichert in", DATEI)
