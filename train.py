"""NEAT-Training. Alle Autos einer Generation fahren gleichzeitig.

Start:  python train.py              (mit Fenster, Strecke track2)
        python train.py track1       (andere Strecke; mehrere: python train.py track2 track1)
        python train.py --vollbild   (Vollbild; im Fenster: F = Vollbild an/aus, Esc = Ende)
        python train.py --headless   (ohne Fenster, schneller Test)
        python train.py --zeige      (gespeichertes bestes Netz fahren lassen, kein Training)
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
MAX_FRAMES = 2000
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
    font = pygame.font.SysFont("Arial", 22)
    font_klein = pygame.font.SysFont("Arial", 17)
    font_gross = pygame.font.SysFont("Arial", 44, bold=True)

    def baue_hintergrund():
        """Strecke einmal als Bild vorbereiten (weiss = Strasse)."""
        bild = pygame.Surface((strecke.breite, strecke.hoehe))
        arr = pygame.surfarray.pixels3d(bild)
        arr[:] = 30
        arr[strecke.maske.T] = 220
        del arr
        return bild

    hintergrund = baue_hintergrund()


# Farben fuer das Fenster
GOLD = (255, 200, 60)
GRUEN = (80, 200, 100)
ROT = (230, 90, 80)
TEXT = (235, 235, 240)
GRAU = (150, 150, 170)
DUNKEL = (24, 24, 34)


def schreibe(text, pos, schrift=None, farbe=TEXT):
    fenster.blit((schrift or font).render(text, True, farbe), pos)


AUTO_GRUEN = (40, 170, 70)
AUTO_GRAU = (110, 110, 120)
_autobilder = {}   # Zwischenspeicher: gedrehte Autobilder, damit nicht jedes Bild neu gedreht wird


def auto_bild(farbe, winkel):
    """Kleines Auto von oben (zeigt nach rechts), gedreht in 5-Grad-Schritten."""
    stufe = round(winkel / 5) % 72
    schluessel = (farbe, stufe)
    if schluessel not in _autobilder:
        b = pygame.Surface((22, 13), pygame.SRCALPHA)
        for rx in (4, 14):                                            # Raeder
            pygame.draw.rect(b, (20, 20, 20), (rx, 0, 5, 13), border_radius=2)
        pygame.draw.rect(b, farbe, (1, 2, 20, 9), border_radius=4)   # Karosserie
        dunkel = tuple(int(c * 0.45) for c in farbe)
        pygame.draw.rect(b, dunkel, (12, 3, 4, 7), border_radius=1)  # Frontscheibe
        pygame.draw.rect(b, (250, 240, 200), (19, 3, 2, 2))          # Scheinwerfer
        pygame.draw.rect(b, (250, 240, 200), (19, 8, 2, 2))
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


def zeichne_gehirn(genom, config, auto):
    """Mitte rechts: das Gehirn des besten Autos. Links die Augen, rechts Lenkrad und Gas.
    Linien = Verbindungen (gruen = verstaerkt, rot = bremst), dicker = wichtiger."""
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
            pos[k] = (x0 + 110 + (b - 190) * sch / letzte, y0 + 15 + (h - 30) * (j + 0.5) / len(keys))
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
    schreibe("helle Augen = viel Platz bis zur Wand", (x0, y0 + h + 6), font_klein, GRAU)


tastenhaken = None   # start.py setzt hier eine Funktion ein, die auf Tasten reagiert (N = naechster Besucher usw.)
hilfetext = ""       # kleiner Hinweis unten links, z.B. "N = naechster Besucher"


def verarbeite_tasten():
    """Tasten abfragen (Esc, F, und die Tasten von start.py). Muss oft passieren, sonst friert das Fenster ein."""
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            pygame.quit()
            sys.exit()
        if event.type == pygame.KEYDOWN and event.key == pygame.K_f:
            pygame.display.toggle_fullscreen()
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
    kasten = pygame.Surface((430, 104), pygame.SRCALPHA)
    kasten.fill((14, 14, 20, 215))   # dunkler Kasten, damit der Text auf der weissen Strasse lesbar bleibt
    fenster.blit(kasten, (8, 6))
    schreibe(titel, (20, 14), font_gross)
    schreibe(f"Noch unterwegs: {lebende} von {len(autos)} Autos", (22, 70), font)
    if hilfetext:
        schreibe(hilfetext, (20, 668), font_klein, GRAU)
    # rechts: Fortschritt, Gehirn, Erklaerung
    zeichne_fortschritt()
    zeichne_gehirn(genom, config, best)
    x0 = strecke.breite + 20
    for i, zeile in enumerate(["So lernen die Autos:", "Nur die besten Autos bekommen Kinder.",
                               "Die Kinder sind leicht anders als die Eltern.", "So wird jeder Versuch besser."]):
        schreibe(zeile, (x0, 610 + i * 21), font_klein, TEXT if i == 0 else GRAU)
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
                    bestes = max(lebende, key=lambda i: autos[i].fitness())
            zeichne(autos, titel, bestes, genomes[bestes][1], config)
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
        genom.fitness = sum(autos[i].fitness() for autos in alle)
    # Balken und Rundenzeit im Fenster: nur die Fahrt, die man sieht (sonst passt die Zahl nicht zum Bild)
    sichtbar = alle[0]
    verlauf.append(max(a.anteil() for a in sichtbar))
    zeiten = [a.frames / FPS for a in sichtbar if a.runde_fertig]
    rundenzeiten.append(min(zeiten) if zeiten else None)
    # fuers Terminal zusaetzlich: bestes Netz im Schnitt ueber alle 4 Fahrten
    schnitt = max(sum(autos[i].anteil() for autos in alle) / len(alle) for i in range(len(genomes)))

    # bestes Netz dieses Trainings speichern (ueberschreibt die Datei vom letzten Training)
    top = max((g for _, g in genomes), key=lambda g: g.fitness)
    if top.fitness > bewerte.rekord:
        bewerte.rekord = top.fitness
        with open(DATEI, "wb") as f:
            pickle.dump(top, f)

    text = (f"Generation {generation:3d}: sichtbare Fahrt {verlauf[-1] * 100:.0f} %, "
            f"Schnitt aller 4 Fahrten {schnitt * 100:.0f} %")
    if zeiten:
        text += f", schnellste Runde {min(zeiten):.1f} s"
    print(text)


bewerte.zaehler = 0
bewerte.rekord = float("-inf")


def lade_strecke(neue_namen):
    """Andere Strecke(n) laden und das Training von vorn beginnen (fuer start.py: naechster Besucher)."""
    global namen, laeufe, strecke, hintergrund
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
