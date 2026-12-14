"""Augen zuhalten: Das gespeicherte beste Auto faehrt, und du schaltest einzelne Augen (Sensoren) ab.
So sieht man live, welches Auge das Netz wirklich braucht. Das Gehirn ist klein genug, um das nachzupruefen.

Start:  python augen.py            (braucht bestes_netz.pkl, entsteht bei jedem Training)
In start.py: Taste G im Training. Dort E = zurueck.

Tasten:  1-5 = Auge aus/an (links ... rechts),  0 = alle Augen wieder an,  E = Ende
"""
import math
import os
import pickle
import neat
import pygame
import train
from train import schreibe, GOLD, ROT, TEXT, GRAU
from sim import Auto, SENSOR_WINKEL, SENSOR_REICHWEITE

AUGEN = ["links", "schräg links", "vorne", "schräg rechts", "rechts"]
TASTEN = [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5]
BLIND_WERT = 1.0     # ein abgeschaltetes Auge "sieht" nichts: meldet freie Bahn (1.0 = nichts in Sicht)
PAUSE_FRAMES = 60    # nach einem Crash 1 s stehen lassen, dann von vorn
MAX_FRAMES = 2000    # so lange darf eine Fahrt dauern, bevor sie neu startet

_tasten = []
_alter_haken = None


def _haken(taste):
    _tasten.append(taste)
    if _alter_haken:
        _alter_haken(taste)   # start.py kann hier Weiter werfen (N, B, ...)


def lade_netz():
    """Bestes gespeichertes Netz laden. None, wenn es noch keins gibt."""
    if not os.path.exists(train.DATEI):
        return None, None
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, os.path.join(train.ordner, "config-neat.txt"))
    with open(train.DATEI, "rb") as f:
        genom = pickle.load(f)
    return genom, config


def fahre(netz, auto, blind):
    """Ein Schritt: Sensoren messen, abgeschaltete Augen auf BLIND_WERT setzen, Netz fragen, fahren.
    auto.sensoren bleibt fuer die Anzeige: abgeschaltete Augen zeigen 0 (dunkel, kein Strahl)."""
    echt = auto.messe_sensoren()
    eingabe = [BLIND_WERT if i in blind else w for i, w in enumerate(echt)]
    aus = netz.activate(eingabe)
    auto.aus = aus
    auto.sensoren = [0.0 if i in blind else w for i, w in enumerate(echt)]
    auto.schritt(aus[0], aus[1] if len(aus) > 1 else None)


def zeichne(auto, genom, config, blind, stand):
    """Strecke, Auto mit Strahlen, rechts das Gehirn mit Kreuzen an den abgeschalteten Augen."""
    f = train.fenster
    f.fill((14, 14, 20))
    f.blit(train.hintergrund, (0, 0))
    for rel, frei in zip(SENSOR_WINKEL, auto.sensoren):
        w = math.radians(auto.winkel + rel)
        ende = (auto.x + math.cos(w) * frei * SENSOR_REICHWEITE, auto.y + math.sin(w) * frei * SENSOR_REICHWEITE)
        pygame.draw.line(f, (240, 130, 20), (auto.x, auto.y), ende, 3)
    train.male_auto(auto, GOLD if auto.runde_fertig else (train.AUTO_GRUEN if auto.lebt else ROT))
    kasten = pygame.Surface((470, 104), pygame.SRCALPHA)
    kasten.fill((14, 14, 20, 215))
    f.blit(kasten, (8, 6))
    schreibe("Augen zuhalten", (20, 14), train.font_gross)
    schreibe("Was braucht das Auto wirklich?", (22, 70), train.font)
    x0, b = train.strecke.breite + 20, train.PANEL - 40
    schreibe("Wie weit kommt das Auto?", (x0, 20), train.font)
    anteil = auto.anteil()
    pygame.draw.rect(f, train.DUNKEL, (x0, 56, b, 34), border_radius=8)
    pygame.draw.rect(f, train.GRUEN if anteil >= 0.999 else GOLD, (x0, 56, int(b * anteil), 34), border_radius=8)
    schreibe("ganze Runde geschafft!" if anteil >= 0.999 else f"{anteil * 100:.0f} % der Strecke",
             (x0 + 10, 60), train.font, (20, 20, 20) if anteil > 0.5 else TEXT)
    schreibe(f"Crashs bisher: {stand['crashs']}   Runden: {stand['runden']}", (x0, 104), train.font_klein, GRAU)
    train.zeichne_gehirn(genom, config, auto, blind)
    # Welche Augen sind aus? Tasten anzeigen (in der Luecke zwischen Balken und Gehirn)
    for i, name in enumerate(AUGEN):
        aus = i in blind
        schreibe(f"{i + 1}  {name}" + ("   AUS" if aus else ""), (x0, 130 + i * 21), train.font_klein,
                 ROT if aus else TEXT)
    schreibe("1-5 = Auge aus/an    0 = alle an", (x0, 676), train.font_klein, GOLD)
    if train.hilfetext:
        schreibe(train.hilfetext, (20, 668), train.font_klein, GRAU)
    pygame.display.flip()
    train.uhr.tick(train.FPS)


def zeichne_fehler(text):
    train.fenster.fill((14, 14, 20))
    schreibe("Augen zuhalten", (40, 40), train.font_gross)
    schreibe(text, (40, 120), train.font)
    schreibe("E = zurück", (40, 170), train.font_klein, GRAU)
    pygame.display.flip()
    train.uhr.tick(30)


def spiele(namen=None):
    """Ganzer Ablauf auf der aktuellen Strecke. Kehrt zurueck, wenn jemand E drueckt."""
    global _alter_haken
    if namen:
        train.lade_strecke(namen)
    _alter_haken = train.tastenhaken if train.tastenhaken is not _haken else _alter_haken
    train.tastenhaken = _haken
    train.REGLER_AKTIV = False   # C und Pfeil hoch/runter sollen hier nichts an der Belohnung aendern
    try:
        genom, config = lade_netz()
        blind = set()
        stand = {"crashs": 0, "runden": 0}
        while True:
            _tasten.clear()
            train.verarbeite_tasten()
            if pygame.K_e in _tasten:
                return
            if genom is None:
                zeichne_fehler("Noch kein Auto gelernt. Erst trainieren, dann nochmal G drücken.")
                continue
            netz = neat.nn.FeedForwardNetwork.create(genom, config)
            auto, pause = Auto(train.strecke), 0
            while True:
                _tasten.clear()
                train.verarbeite_tasten()
                if pygame.K_e in _tasten:
                    return
                for i, taste in enumerate(TASTEN):
                    if taste in _tasten:
                        blind ^= {i}   # Auge umschalten
                if pygame.K_0 in _tasten:
                    blind.clear()
                if auto.lebt and auto.frames < MAX_FRAMES:
                    fahre(netz, auto, blind)
                    if not auto.lebt:
                        stand["runden" if auto.runde_fertig else "crashs"] += 1
                else:
                    if auto.lebt:
                        auto.lebt = False   # nach MAX_FRAMES: Auto steht (z.B. dreht Kreise)
                        stand["crashs"] += 1
                    pause += 1
                    if pause > PAUSE_FRAMES:
                        break
                zeichne(auto, genom, config, blind, stand)
    finally:
        train.tastenhaken = _alter_haken
        train.REGLER_AKTIV = True


if __name__ == "__main__":
    spiele()
