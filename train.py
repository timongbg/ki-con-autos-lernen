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
from sim import Strecke, Auto, SENSOR_WINKEL, SENSOR_REICHWEITE

HEADLESS = "--headless" in sys.argv
VOLLBILD = "--vollbild" in sys.argv
ZEIGEN = "--zeige" in sys.argv
# Schummel-Modus: Punkte gibt es nur noch dafuer, wie lange ein Auto nicht crasht (Checkpoints zaehlen nicht).
# Ergebnis: die Autos lernen Schneckentempo, weil das am sichersten ist. Zeigt: KI lernt, was belohnt wird,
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
# Jede Strecke vorwaerts UND rueckwaerts (beide Fahrtrichtungen lernen)
# und einmal normal, einmal schmaler (sonst crashen die Autos auf engen Strassen, siehe Overfitting-Test)
SCHMALER = 6   # Pixel pro Seite: aus 40 px breiter Strasse werden 28 px
laeufe = [Strecke(n, rueckwaerts=r, schmaler=s) for n in namen for s in (0, SCHMALER) for r in (False, True)]
strecke = laeufe[0]  # dieser Lauf wird im Fenster gezeigt, die anderen laufen unsichtbar mit
PANEL = 360          # Breite des Streifens rechts (Kurve + Netz)
verlauf = []         # bester Anteil der Strecke pro Generation (0..1)
rundenzeiten = []    # schnellste Runde pro Generation in Sekunden (None = keiner fertig)

if not HEADLESS:
    import pygame
    pygame.init()
    # SCALED: Pygame skaliert das Bild passend auf den Bildschirm (wichtig fuer Beamer)
    flags = pygame.SCALED | (pygame.FULLSCREEN if VOLLBILD else 0)
    fenster = pygame.display.set_mode((strecke.breite + PANEL, strecke.hoehe), flags)
    uhr = pygame.time.Clock()
    pygame.display.set_caption("Wie lernt eine KI?")

    def lade_schrift(datei, groesse, ersatz_fett=False):
        """Spiele-Schrift aus assets/fonts (frei, SIL Open Font License); falls sie fehlt: Arial."""
        pfad = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts", datei)
        if os.path.exists(pfad):
            return pygame.font.Font(pfad, groesse)
        return pygame.font.SysFont("Arial", groesse, bold=ersatz_fett)

    font = lade_schrift("Barlow-SemiBold.ttf", 23)
    font_klein = lade_schrift("Barlow-Medium.ttf", 18)
    font_gross = lade_schrift("RussoOne-Regular.ttf", 42, True)    # Ueberschriften im Rennspiel-Stil
    font_riesig = lade_schrift("RussoOne-Regular.ttf", 150, True)  # Startampel 3, 2, 1
    font_hud = lade_schrift("RussoOne-Regular.ttf", 24, True)      # kleine Anzeige oben links

    def baue_hintergrund():
        """Strecke einmal als Bild vorbereiten: Rasen, Asphalt, rot-weisse Randsteine, Startlinie.
        Alles wird aus der Pixelmaske berechnet, damit Bild und Kollision genau uebereinstimmen."""
        import cv2
        import numpy as np
        m = strecke.maske.astype(np.uint8)
        h, w = m.shape
        zufall = np.random.default_rng(1)                       # immer dasselbe Rauschen
        yy, xx = np.mgrid[0:h, 0:w]
        strasse = m > 0
        bild = np.empty((h, w, 3), np.float32)
        bild[:] = (46, 112, 52)                                 # Rasen
        bild += zufall.normal(0, 7, (h, w, 1))                  # leichte Koernung
        # Schatten der Strasse auf dem Rasen (leicht nach rechts unten versetzt)
        schatten = cv2.GaussianBlur(np.roll(m, (5, 5), (0, 1)).astype(np.float32), (0, 0), 3)
        bild[~strasse] *= 1 - 0.35 * schatten[~strasse, None]
        bild[strasse] = (78, 80, 86)                            # Asphalt
        bild[strasse] += zufall.normal(0, 5, (int(strasse.sum()), 1))
        # Randsteine: 4 Pixel breiter Streifen innen am Strassenrand, rot und weiss im Wechsel
        rand = (m - cv2.erode(m, np.ones((9, 9), np.uint8))) > 0
        streifen = ((xx // 9 + yy // 9) % 2) == 0
        bild[rand & streifen] = (215, 45, 45)
        bild[rand & ~streifen] = (240, 240, 240)
        flaeche = pygame.surfarray.make_surface(np.clip(bild, 0, 255).astype(np.uint8).transpose(1, 0, 2))
        # Start-/Ziellinie als Schachbrett, quer zur Fahrtrichtung
        linie = pygame.Surface((12, 40), pygame.SRCALPHA)   # durchsichtig, sonst bleiben beim Drehen weisse Ecken
        for i in range(0, 40, 6):
            for j in range(0, 12, 6):
                farbe = (245, 245, 245) if (i // 6 + j // 6) % 2 == 0 else (25, 25, 25)
                pygame.draw.rect(linie, farbe, (j, i, 6, 6))
        linie = pygame.transform.rotate(linie, -strecke.start_winkel)
        flaeche.blit(linie, linie.get_rect(center=(int(strecke.start[0]), int(strecke.start[1]))))
        return flaeche

    hintergrund = baue_hintergrund()


# Farben fuer das Fenster
GOLD = (255, 200, 60)
GRUEN = (80, 200, 100)
ROT = (230, 90, 80)
TEXT = (235, 235, 240)
GRAU = (150, 150, 170)
DUNKEL = (24, 24, 34)


def punkte(auto):
    """Bewertung eines Autos. Normal: Checkpoints + Tempo-Bonus. Schummel-Modus: nur Frames bis zum Crash.
    Dazwischen (Regler): Mischung aus beidem."""
    anteil = float(SCHUMMEL)
    if anteil >= 1:
        return auto.frames
    if anteil <= 0:
        return auto.fitness()
    return (1 - anteil) * auto.fitness() + anteil * auto.frames * FRAMES_PUNKTE


def schreibe(text, pos, schrift=None, farbe=TEXT):
    fenster.blit((schrift or font).render(text, True, farbe), pos)


AUTO_GRUEN = (60, 210, 90)
AUTO_GRAU = (165, 165, 172, 110)   # kaputte Autos: hellgrau und halb durchsichtig, damit sie nicht ablenken
_autobilder = {}   # Zwischenspeicher: gedrehte Autobilder, damit nicht jedes Bild neu gedreht wird
_vorlage = None    # assets/auto.png, einmal geladen


def auto_bild(farbe, winkel):
    """Rennwagen von oben (assets/auto.png, zeigt nach rechts), eingefaerbt und in 5-Grad-Schritten gedreht."""
    global _vorlage
    stufe = round(winkel / 5) % 72
    schluessel = (farbe, stufe)
    if schluessel not in _autobilder:
        if _vorlage is None:
            _vorlage = pygame.image.load(os.path.join(ordner, "assets", "auto.png")).convert_alpha()
        b = _vorlage.copy()
        # Einfaerben: weiss * Farbe = Farbe, schwarze Reifen bleiben schwarz
        b.fill(farbe if len(farbe) == 4 else farbe + (255,), special_flags=pygame.BLEND_RGBA_MULT)
        _autobilder[schluessel] = pygame.transform.rotate(b, -stufe * 5)   # y zeigt nach unten -> minus
    return _autobilder[schluessel]


def male_auto(a, farbe):
    bild = auto_bild(farbe, a.winkel)
    fenster.blit(bild, bild.get_rect(center=(int(a.x), int(a.y))))


def zeichne_fortschritt():
    """Oben rechts: Wie weit kommt das beste Auto? Grosser Balken + kleine Balken fuer fruehere Versuche."""
    x0, y0, b = strecke.breite + 20, 20, PANEL - 40
    schreibe("Wie weit kommt das beste Auto?", (x0, y0))
    wert = verlauf[-1] if verlauf else 0
    # grosser Balken
    pygame.draw.rect(fenster, DUNKEL, (x0, y0 + 36, b, 34), border_radius=8)
    pygame.draw.rect(fenster, GRUEN if wert >= 0.999 else GOLD, (x0, y0 + 36, int(b * wert), 34), border_radius=8)
    text = "ganze Runde geschafft!" if wert >= 0.999 else f"{wert * 100:.0f} % der Strecke"
    schreibe(text, (x0 + 10, y0 + 40), font, (20, 20, 20) if wert > 0.5 else TEXT)
    # kleine Balken: ein Balken pro Versuch (die letzten 30)
    schreibe("frühere Versuche:", (x0, y0 + 82), font_klein, GRAU)
    letzte = verlauf[-30:]
    for i, w in enumerate(letzte):
        h = int(50 * w)
        pygame.draw.rect(fenster, GRUEN if w >= 0.999 else GOLD, (x0 + i * (b // 30), y0 + 154 - h, b // 30 - 2, h))
    pygame.draw.line(fenster, GRAU, (x0, y0 + 155), (x0 + b, y0 + 155), 1)
    zeiten = [t for t in rundenzeiten if t is not None]
    if zeiten:
        schreibe(f"Schnellste Runde: {min(zeiten):.1f} Sekunden", (x0, y0 + 166), font, GOLD)
    if rundenzeiten and rundenzeiten[-1] is not None:
        # letzte Runde extra, damit man sieht, wenn die Autos langsamer werden (Schummel-Modus)
        schreibe(f"letzter Versuch: {rundenzeiten[-1]:.1f} Sekunden", (x0, y0 + 196), font_klein, GRAU)


def zeichne_gehirn(genom, config, auto, blind=()):
    """Mitte rechts: das Gehirn des besten Autos. Links die Augen, rechts Lenkrad und Gas.
    Linien = Verbindungen (gruen = verstaerkt, rot = bremst), dicker = wichtiger.
    blind: Nummern der Augen (0..4), die abgeschaltet sind (augen.py): bekommen ein rotes Kreuz."""
    x0, y0, b, h = strecke.breite + 20, 250, PANEL - 40, 270
    schreibe("Das Gehirn des besten Autos", (x0, y0))
    y0 += 34
    pygame.draw.rect(fenster, DUNKEL, (x0, y0, b, h), border_radius=8)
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
    pos = {}
    for sch, keys in spalten.items():
        keys.sort(reverse=True)   # Eingaenge -1..-5: so steht "links" oben
        for j, k in enumerate(keys):
            pos[k] = (x0 + 110 + (b - 190) * sch / letzte, y0 + 30 + (h - 40) * (j + 0.5) / len(keys))
    zwischen = [p[0] for k, p in pos.items() if k not in eingaenge and k not in ausgaenge]
    gehirn_spalten(x0, y0, sum(zwischen) / len(zwischen) if zwischen else None, x0 + 110 + (b - 190))
    for (i, o), c in aktiv:
        if i in pos and o in pos:
            farbe = GRUEN if c.weight > 0 else ROT
            pygame.draw.line(fenster, farbe, pos[i], pos[o], int(1 + min(abs(c.weight), 3) * 1.3))
    augen = ["links", "schräg links", "vorne", "schräg rechts", "rechts"]
    for k, (px, py) in pos.items():
        if k in eingaenge:
            # Auge: je heller, desto mehr Platz bis zur Wand
            frei = auto.sensoren[eingaenge.index(k)]
            pygame.draw.circle(fenster, (int(60 + 80 * frei), int(70 + 100 * frei), int(120 + 135 * frei)), (int(px), int(py)), 10)
            schreibe(augen[eingaenge.index(k)], (x0 + 8, py - 9), font_klein, GRAU)
            if eingaenge.index(k) in blind:
                pygame.draw.line(fenster, ROT, (px - 9, py - 9), (px + 9, py + 9), 4)
                pygame.draw.line(fenster, ROT, (px - 9, py + 9), (px + 9, py - 9), 4)
        elif k in ausgaenge:
            pygame.draw.circle(fenster, GOLD, (int(px), int(py)), 11)
        else:
            pygame.draw.circle(fenster, (230, 230, 230), (int(px), int(py)), 8)
    # Ausgaenge mit Live-Anzeige: Lenkrad-Pfeil und Gas-Balken
    aus = getattr(auto, "aus", [0, 0])
    for idx, k in enumerate(ausgaenge):
        px, py = pos[k]
        if idx == 0:
            schreibe("Lenken", (px + 16, py - 22), font_klein)
            mitte = px + 46
            pygame.draw.line(fenster, GRAU, (mitte - 25, py + 6), (mitte + 25, py + 6), 2)
            pygame.draw.circle(fenster, GOLD, (int(mitte + 25 * max(-1, min(1, aus[0]))), int(py + 6)), 6)
        else:
            schreibe("Gas", (px + 16, py - 22), font_klein)
            g = (max(-1, min(1, aus[1])) + 1) / 2 if len(aus) > 1 else 0.5
            pygame.draw.rect(fenster, GRAU, (px + 18, py, 50, 10), 1)
            pygame.draw.rect(fenster, GOLD, (px + 18, py, int(50 * g), 10))
    gehirn_legende(x0, y0 + h + 6)


def gehirn_spalten(x0, y0, x_denken, x_handeln):
    """Ueberschriften im Gehirn-Kasten: Augen (Sensoren) -> Denken (Zwischenknoten) -> Handeln (Ausgaenge)."""
    schreibe("AUGEN", (x0 + 8, y0 + 4), font_klein, GOLD)
    if x_denken is not None:
        breite = font_klein.size("DENKEN")[0]
        schreibe("DENKEN", (x_denken - breite // 2, y0 + 4), font_klein, GOLD)
    rechts = strecke.breite + PANEL - 28   # rechter Rand des Kastens
    schreibe("HANDELN", (min(x_handeln - 10, rechts - font_klein.size("HANDELN")[0]), y0 + 4), font_klein, GOLD)


def gehirn_legende(x, y):
    """Eine Zeile unter dem Gehirn: was die Farben der Linien bedeuten."""
    pygame.draw.line(fenster, GRUEN, (x, y + 11), (x + 22, y + 11), 4)
    schreibe("verstärkt", (x + 28, y), font_klein, GRAU)
    pygame.draw.line(fenster, ROT, (x + 112, y + 11), (x + 134, y + 11), 4)
    schreibe("hemmt", (x + 140, y), font_klein, GRAU)
    schreibe("dick = stark", (x + 210, y), font_klein, GRAU)


tastenhaken = None   # start.py setzt hier eine Funktion ein, die auf Tasten reagiert (N = naechster Besucher usw.)
REGLER_AKTIV = True   # C und Pfeil hoch/runter (Belohnung) nur im Training; beim Selbstfahren/Augen-Spiel aus
toast = ("", 0)       # kurze Meldung nach einer Tastenaenderung: (Text, Zeitpunkt in ms, bis zu dem sie sichtbar bleibt)
klicks = []   # Mausklicks seit dem letzten Abholen (fuer Knoepfe, z.B. "Fertig" beim Selbstfahren)
tipp = None   # grosser Hinweis unten links im Training (z.B. "L = selbst fahren"), von start.py gesetzt
hilfetext = ""       # kleiner Hinweis unten links, z.B. "N = naechster Besucher"


def melde(text, sekunden=4):
    """Kurze Meldung zeigen (Zeilen mit | trennen), damit man sieht, dass die Taste etwas getan hat."""
    global toast
    toast = (text, pygame.time.get_ticks() + int(sekunden * 1000))


def verarbeite_tasten():
    """Tasten abfragen (Esc, F, C, und die Tasten von start.py). Muss oft passieren, sonst friert das Fenster ein."""
    global SCHUMMEL
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            pygame.quit()
            sys.exit()
        if event.type == pygame.KEYDOWN and event.key == pygame.K_f:
            pygame.display.toggle_fullscreen()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            klicks.append(event.pos)
        elif REGLER_AKTIV and event.type == pygame.KEYDOWN and event.key == pygame.K_c:
            SCHUMMEL = 0.0 if SCHUMMEL else 1.0
            print("Schummel-Modus", "AN" if SCHUMMEL else "AUS")
            melde("Schummel AN: Punkte nur fürs Nicht-Crashen.|Nach einigen Versuchen wird es langsamer." if SCHUMMEL
                  else "Schummel AUS: wieder Checkpoints und Tempo.|Nach einigen Versuchen wird es wieder schneller.")
        elif REGLER_AKTIV and event.type == pygame.KEYDOWN and event.key in (pygame.K_UP, pygame.K_DOWN):
            schritt = SCHUMMEL_STUFE if event.key == pygame.K_UP else -SCHUMMEL_STUFE
            SCHUMMEL = min(1.0, max(0.0, round((SCHUMMEL + schritt) / SCHUMMEL_STUFE) * SCHUMMEL_STUFE))
            print(f"Belohnung: {SCHUMMEL * 100:.0f} % Ueberleben")
            melde(f"Belohnung: {round((1 - SCHUMMEL) * 100)} % Fortschritt, {round(SCHUMMEL * 100)} % Überleben|"
                  "Wirkt ab dem nächsten Versuch.")
        elif event.type == pygame.KEYDOWN and tastenhaken:
            tastenhaken(event.key)


def zeichne_uebung(lauf, lebende, gesamt):
    """Waehrend der unsichtbaren Uebungsfahrten: Hinweis-Kasten ueber das letzte Bild legen."""
    was = "rückwärts" if lauf.rueckwaerts else "vorwärts"
    if lauf.schmaler:
        was += " auf schmaler Straße"
    kasten = pygame.Surface((560, 120), pygame.SRCALPHA)
    kasten.fill((14, 14, 20, 235))
    x, y = (strecke.breite - 560) // 2, (strecke.hoehe - 120) // 2
    fenster.blit(kasten, (x, y))
    schreibe("Die Autos üben kurz unsichtbar ...", (x + 20, y + 16), font)
    schreibe(f"Jetzt: {was}", (x + 20, y + 50), font, GOLD)
    schreibe(f"noch unterwegs: {lebende} von {gesamt}", (x + 20, y + 84), font_klein, GRAU)
    pygame.display.flip()


def hud_kasten(x, y, b, h, farbe=(14, 14, 20, 225)):
    """Anzeige-Kasten im Rennspiel-Stil: schraeg abgeschnitten, mit rotem Streifen links."""
    flaeche = pygame.Surface((b, h), pygame.SRCALPHA)
    schraeg = min(24, h // 3)
    pygame.draw.polygon(flaeche, farbe, [(0, 0), (b, 0), (b - schraeg, h), (0, h)])
    pygame.draw.rect(flaeche, (200, 16, 46), (0, 0, 8, h))
    fenster.blit(flaeche, (x, y))


def hud_titel(titel, zeile=""):
    """Kleine Anzeige oben links (Titel + eine Zeile), halb durchsichtig, damit man die Strecke noch sieht."""
    b = max(font_hud.size(titel.upper())[0], font_klein.size(zeile)[0]) + 56
    hud_kasten(8, 6, b, 58 if zeile else 36, (14, 14, 20, 170))
    schreibe(titel.upper(), (24, 8), font_hud)
    if zeile:
        schreibe(zeile, (25, 38), font_klein)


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
            dunkel = pygame.Surface((breite, fenster.get_height()), pygame.SRCALPHA)
            dunkel.fill((0, 0, 0, 120))
            fenster.blit(dunkel, (0, 0))
            # Ampel: vier Lampen nebeneinander, gehen nacheinander rot an, bei LOS alle gruen
            x0 = breite // 2 - 4 * 70 // 2
            pygame.draw.rect(fenster, (20, 20, 24), (x0 - 16, 150, 4 * 70 + 32, 90), border_radius=18)
            for i in range(4):
                leuchtet = i < an
                lampe = (GRUEN if wort == "LOS!" else ROT) if leuchtet else (60, 60, 66)
                pygame.draw.circle(fenster, lampe, (x0 + 35 + i * 70, 195), 26)
            b = font_riesig.size(wort)[0]
            schreibe(wort, (breite // 2 - b // 2, 280), font_riesig, farbe)
            pygame.display.flip()
            uhr.tick(FPS)


def zeichne(autos, titel, bestes, genom, config):
    verarbeite_tasten()
    fenster.fill((14, 14, 20))
    fenster.blit(hintergrund, (0, 0))   # alle Laeufe nutzen dasselbe Streckenbild
    # erst die kaputten (grau) bzw. fertigen (gold), dann die fahrenden (gruen) obendrauf
    for a in autos:
        if not a.lebt:
            male_auto(a, GOLD if a.runde_fertig else AUTO_GRAU)
    for a in autos:
        if a.lebt:
            male_auto(a, AUTO_GRUEN)
    # bestes Auto: goldenes Auto, goldener Ring + seine "Augen" (Sensorstrahlen)
    best = autos[bestes]
    for rel, frei in zip(SENSOR_WINKEL, best.sensoren):
        w = math.radians(best.winkel + rel)
        ende = (best.x + math.cos(w) * frei * SENSOR_REICHWEITE, best.y + math.sin(w) * frei * SENSOR_REICHWEITE)
        pygame.draw.line(fenster, (240, 130, 20), (best.x, best.y), ende, 3)
    male_auto(best, GOLD)   # nach den Strahlen, damit das Auto obendrauf liegt
    pygame.draw.circle(fenster, GOLD, (int(best.x), int(best.y)), 15, 2)
    # oben links: grosse, einfache Infos
    lebende = sum(a.lebt for a in autos)
    hud_titel(titel, f"Noch unterwegs: {lebende} von {len(autos)} Autos")
    if SCHUMMEL:
        kasten = pygame.Surface((430, 30), pygame.SRCALPHA)
        kasten.fill((120, 20, 20, 200))
        fenster.blit(kasten, (8, 70))
        if SCHUMMEL >= 1:
            schreibe("SCHUMMEL-MODUS: Punkte nur fürs Nicht-Crashen", (20, 74), font_klein)
        else:   # Regler dazwischen: Balken links = Fortschritt, rechts = Ueberleben
            schreibe(f"BELOHNUNG: {round((1 - SCHUMMEL) * 100)} % Fortschritt, {round(SCHUMMEL * 100)} % Überleben",
                     (20, 74), font_klein)
    text, bis = toast
    if text and pygame.time.get_ticks() < bis:   # Meldung nach Tastendruck (S, Belohnungs-Regler)
        zeilen_t = text.split("|")
        kasten = pygame.Surface((470, 14 + 24 * len(zeilen_t)), pygame.SRCALPHA)
        kasten.fill((14, 14, 20, 235))
        pygame.draw.rect(kasten, GOLD, kasten.get_rect(), 2)
        fenster.blit(kasten, (8, 108))
        for i, z in enumerate(zeilen_t):
            schreibe(z, (20, 114 + i * 24), font_klein, GOLD if i == 0 else TEXT)
    if tipp:   # grosser Hinweis, damit Besucher sehen, was sie ausprobieren koennen (start.py setzt ihn)
        kasten = pygame.Surface((520, 34), pygame.SRCALPHA)
        kasten.fill((14, 14, 20, 215))
        fenster.blit(kasten, (8, 626))
        schreibe(tipp, (20, 631), font, GOLD)
    if hilfetext:
        schreibe(hilfetext, (20, 668), font_klein, GRAU)
    # rechts: Fortschritt, Gehirn, Erklaerung
    zeichne_fortschritt()
    zeichne_gehirn(genom, config, best)
    x0 = strecke.breite + 20
    if 0 < SCHUMMEL < 1:
        zeilen = ["Gemischte Belohnung", "Pfeil hoch/runter ändert die Mischung.",
                  "Ab wann bleiben die Autos lieber sicher", "statt die Runde zu fahren?"]
    elif SCHUMMEL:
        zeilen = ["Schummel-Modus: Was wird belohnt?", "Nur noch: möglichst lange nicht crashen.",
                  "Schau aufs Gas: Was lernen die Autos?", "KI lernt, was belohnt wird,", "nicht, was gemeint ist."]
    else:
        zeilen = ["So lernt das Gehirn (ohne Beispiele):", "Jedes Auto hat andere Linien im Kopf.",
                  "Die besten bekommen Kinder mit leicht", "veränderten Linien. So wird es besser."]
    for i, zeile in enumerate(zeilen):
        schreibe(zeile, (x0, 694 - len(zeilen) * 21 + i * 21), font_klein, (ROT if SCHUMMEL else TEXT) if i == 0 else GRAU)
    pygame.display.flip()
    uhr.tick(FPS)


def steuere(auto, netz):
    """Sensoren ins Netz, Ausgaenge (Lenken, Gas) ans Auto."""
    aus = netz.activate(auto.messe_sensoren())
    auto.aus = aus   # merken fuer die Anzeige (Lenkrad, Gas)
    auto.schritt(aus[0], aus[1] if len(aus) > 1 else None)


def fahre_lauf(netze, genomes, config, lauf, titel):
    """Alle Autos fahren einen Lauf (eine Strecke in einer Richtung). Gibt die Autos zurueck."""
    autos = [Auto(lauf) for _ in netze]
    zeigen = not HEADLESS and lauf is strecke   # nur den ersten Lauf zeichnen
    bestes = 0
    for frame in range(MAX_FRAMES):
        if not any(a.lebt for a in autos):
            break
        for auto, netz in zip(autos, netze):
            if auto.lebt:
                steuere(auto, netz)
        if zeigen:
            # nicht jeden Frame wechseln (sonst flackert das Netz), aber sofort, wenn das beste Auto kaputt ist
            if frame % 15 == 0 or not autos[bestes].lebt:
                lebende = [i for i, a in enumerate(autos) if a.lebt]
                if lebende:       # Ring nur auf lebende Autos, sonst bleibt er an einem Wrack haengen
                    bestes = max(lebende, key=lambda i: punkte(autos[i]))
            zeichne(autos, titel, bestes, genomes[bestes][1], config)
            if frame == 0 and bewerte.zaehler == 1:   # allererster Versuch einer neuen Strecke: Startampel
                startampel()
        elif not HEADLESS and frame % 20 == 0:
            # unsichtbare Fahrt: trotzdem Tasten abfragen und kurz anzeigen, was gerade passiert
            verarbeite_tasten()
            zeichne_uebung(lauf, sum(a.lebt for a in autos), len(autos))
    return autos


def bewerte(genomes, config):
    generation = bewerte.zaehler
    bewerte.zaehler += 1
    netze = [neat.nn.FeedForwardNetwork.create(g, config) for _, g in genomes]
    titel = f"Versuch {generation + 1}"   # fuer Besucher: "Versuch" statt "Generation"
    alle = [fahre_lauf(netze, genomes, config, lauf, titel) for lauf in laeufe]

    # Fitness = Summe ueber alle Laeufe: nur wer in beide Richtungen faehrt, wird richtig gut
    for i, (_, genom) in enumerate(genomes):
        genom.fitness = sum(punkte(autos[i]) for autos in alle)
    # Balken und Rundenzeit im Fenster: nur die Fahrt, die man sieht (sonst passt die Zahl nicht zum Bild)
    sichtbar = alle[0]
    verlauf.append(max(a.anteil() for a in sichtbar))
    zeiten = [a.frames / FPS for a in sichtbar if a.runde_fertig]
    rundenzeiten.append(min(zeiten) if zeiten else None)
    # fuers Terminal zusaetzlich: bestes Netz im Schnitt ueber alle 4 Fahrten
    schnitt = max(sum(autos[i].anteil() for autos in alle) / len(alle) for i in range(len(genomes)))

    # bestes Netz dieses Trainings speichern (ueberschreibt die Datei vom letzten Training)
    # im Schummel-Modus nicht speichern, sonst ersetzt ein Schnecken-Netz das gute Netz
    top = max((g for _, g in genomes), key=lambda g: g.fitness)
    if not SCHUMMEL and top.fitness > bewerte.rekord:
        bewerte.rekord = top.fitness
        with open(DATEI, "wb") as f:
            pickle.dump(top, f)

    text = (f"Generation {generation:3d}: sichtbare Fahrt {verlauf[-1] * 100:.0f} %, "
            f"Schnitt aller 4 Fahrten {schnitt * 100:.0f} %")
    if zeiten:
        text += f", schnellste Runde {min(zeiten):.1f} s"
    if SCHUMMEL >= 1:
        text += "  [Schummel-Modus]"
    elif SCHUMMEL:
        text += f"  [Belohnung {SCHUMMEL * 100:.0f} % Überleben]"
    print(text)


bewerte.zaehler = 0
bewerte.rekord = float("-inf")


def lade_strecke(neue_namen):
    """Andere Strecke(n) laden und das Training von vorn beginnen (fuer start.py: naechster Besucher)."""
    global namen, laeufe, strecke, hintergrund, SCHUMMEL
    SCHUMMEL = 0.0   # jeder neue Besucher startet normal
    namen = neue_namen
    laeufe = [Strecke(n, rueckwaerts=r, schmaler=s) for n in namen for s in (0, SCHMALER) for r in (False, True)]
    strecke = laeufe[0]
    verlauf.clear()
    rundenzeiten.clear()
    bewerte.zaehler = 0
    bewerte.rekord = float("-inf")
    if not HEADLESS:
        hintergrund = baue_hintergrund()


def zeige(config):
    """Gespeichertes Netz immer wieder fahren lassen, abwechselnd vorwaerts und rueckwaerts (Backup fuer die Con)."""
    with open(DATEI, "rb") as f:
        genom = pickle.load(f)
    netz = neat.nn.FeedForwardNetwork.create(genom, config)
    runde = 0
    sichtbar = [l for l in laeufe if l.schmaler == 0]   # nur die Strecke, die man im Fenster sieht
    while True:
        lauf = sichtbar[runde % len(sichtbar)]
        auto = Auto(lauf)
        richtung = "rückwärts" if lauf.rueckwaerts else "vorwärts"
        while auto.lebt:
            steuere(auto, netz)
            zeichne([auto], f"Fertig gelerntes Auto ({richtung})", 0, genom, config)
        runde += 1


if __name__ == "__main__":
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         os.path.join(ordner, "config-neat.txt"))
    if ZEIGEN:
        zeige(config)
    else:
        population = neat.Population(config)
        population.add_reporter(neat.StdOutReporter(False))
        sieger = population.run(bewerte, GENERATIONEN)
        print("Bestes Netz:", sieger.size(), "(Knoten, Verbindungen), gespeichert in", DATEI)
