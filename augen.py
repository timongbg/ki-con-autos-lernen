"""Augen zuhalten: Ein fertig trainiertes Auto faehrt, und du schaltest einzelne Augen (Sensoren) ab.
So sieht man live, welches Auge das Netz wirklich braucht. Das Gehirn ist klein genug, um das nachzupruefen.

Es faehrt dasselbe Netz wie im Experiment "Auge zu" (station3/augen.pkl). Es ist ausgesucht: ohne Abschalten schafft es alle
16 Fahrten auf den 8 Strecken, und jedes seitliche Auge fehlt ihm. Andere Netze kommen ohne manches Auge aus.

Start:  python augen.py
In start.py: nach dem Experiment "Auge zu" in Station 3. Man spielt, so lange man will. E = zurueck.
Liegt die Tastatur PAUSE_ZEIT lang still, geht es von selbst zurueck (der Besucher ist gegangen).

Tasten:  1-5 = Auge aus/an (links ... rechts),  0 = alle Augen wieder an,  E = Ende
"""
import os
import pickle
import neat
import pygame
import grafik
import train
from train import schreibe, GOLD, TEXT, GRAU
from sim import Auto

AUGEN = ["links", "schräg links", "vorne", "schräg rechts", "rechts"]
TASTEN = [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5]
BLIND_WERT = 1.0     # ein abgeschaltetes Auge "sieht" nichts: meldet freie Bahn (1.0 = nichts in Sicht)
PAUSE_FRAMES = 60    # nach einem Crash 1 s stehen lassen, dann von vorn
MAX_FRAMES = 2000    # so lange darf eine Fahrt dauern, bevor sie neu startet

_tasten = []
_alter_haken = None


def _haken(taste):
    _tasten.append(taste)
    if _alter_haken and taste not in (pygame.K_e, pygame.K_BACKSPACE):   # E fuehrt zurueck zur Aufloesung, nicht zur Lektion
        _alter_haken(taste)   # start.py kann hier Weiter werfen (N = Menue)


REFERENZ = os.path.join(train.ordner, "referenz_netz.pkl")   # faehrt im Menue im Hintergrund (stationen.DekoRennen)
PAUSE_ZEIT = 90 * train.FPS   # so lange ohne Taste oder Klick: zurueck, damit es am Stand nicht endlos laeuft


def lade_netz():
    """Referenz-Netz laden (siehe oben); fehlt es, das zuletzt trainierte. None, wenn es keins gibt."""
    datei = REFERENZ if os.path.exists(REFERENZ) else train.DATEI
    if not os.path.exists(datei):
        return None, None
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, os.path.join(train.ordner, "config-neat.txt"))
    with open(datei, "rb") as f:
        genom = pickle.load(f)
    return genom, config


def fahre(netz, auto, blind):
    """Ein Schritt: Sensoren messen, abgeschaltete Augen auf BLIND_WERT setzen, Netz fragen, fahren.
    auto.sensoren bleibt fuer die Anzeige: abgeschaltete Augen zeigen 0 (dunkel, kein Strahl)."""
    echt = auto.messe_sensoren()
    eingabe = [BLIND_WERT if i in blind else w for i, w in enumerate(echt)]
    aus = netz.activate(eingabe)
    auto.aus = aus
    auto.netz = netz   # fuer die Anzeige im Gehirn (welche Knoten gerade aktiv sind)
    auto.sensoren = [0.0 if i in blind else w for i, w in enumerate(echt)]
    auto.schritt(aus[0], aus[1] if len(aus) > 1 else None)


def schalter(i):
    """Zeile von Auge i im Kasten: ein Klick darauf schaltet es um."""
    return pygame.Rect(train.strecke.breite + 22, 235 + i * 25, train.PANEL - 44, 25)


def zeichne(auto, genom, config, blind, stand):
    """Strecke, Auto mit Strahlen, rechts das Gehirn mit Kreuzen an den abgeschalteten Augen."""
    f = train.fenster
    f.fill(train.HG)
    f.blit(train.hintergrund, (0, 0))
    if auto.lebt:
        train.male_strahlen(auto)
    farbe = GOLD if auto.runde_fertig else (grafik.ART_FARBEN[0] if auto.lebt else (95, 95, 102))
    train.male_auto(auto, farbe)
    train.hud_titel("Probier es aus", "Klick auf ein Auge oder drück 1 bis 5. Auch mehrere gehen.")
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    pygame.draw.rect(f, train.HG, (train.strecke.breite, 0, train.PANEL, train.strecke.hoehe))
    schreibe("AUGEN ZUHALTEN", (x0 + 2, 4), train.font_gross)
    schreibe("Ein zugehaltenes Auge meldet: alles frei.", (x0 + 4, 60), train.font_klein, GRAU)
    # Fortschritt dieser Fahrt
    train.karte(x0, 92, b, 96, "Diese Fahrt")
    anteil = auto.anteil()
    train.schreibe_rechts(f"{anteil * 100:.0f} %", x0 + b - 14, 94, train.font_zahl, GOLD)
    pygame.draw.rect(f, train.KANTE, (x0 + 16, 140, b - 32, 12), border_radius=6)
    pygame.draw.rect(f, train.GRUEN if anteil >= 0.999 else GOLD, (x0 + 16, 140, int((b - 32) * anteil), 12),
                     border_radius=6)
    schreibe(f"Runden geschafft: {stand['runden']}    Crashs: {stand['crashs']}", (x0 + 16, 160), train.font_klein,
             GRAU)
    # Augen-Schalter: Taste + Name + an/aus
    train.karte(x0, 200, b, 168, "Augen an- und ausschalten")
    for i, name in enumerate(AUGEN):
        aus = i in blind
        y = 238 + i * 25
        train.taste_kaestchen(str(i + 1), x0 + 16, y - 2)
        schreibe(name, (x0 + 52, y), train.font_klein, TEXT)
        pygame.draw.rect(f, (150, 14, 36) if aus else (40, 110, 70), (x0 + b - 74, y, 58, 21), border_radius=10)
        train.schreibe_mittig("AUS" if aus else "AN", x0 + b - 45, y + 1, train.font_fett, TEXT)
    train.zeichne_gehirn(genom, config, auto, blind, x0=x0, y0=380, b=b, h=310, titel="Gehirn des Autos")
    train.leiste()
    pygame.display.flip()
    train.uhr.tick(train.FPS)


def spiele(namen=None):
    """Ganzer Ablauf auf track2. Endet mit E, oder wenn PAUSE_ZEIT lang niemand etwas drueckt."""
    global _alter_haken
    import experimente
    merken = train.strecke, train.hintergrund
    if namen:
        train.lade_strecke(namen)
    else:
        experimente._buehne("track2")   # die Strecke des Besuchers bleibt unberuehrt
    train.klicks.clear()
    _alter_haken = train.tastenhaken if train.tastenhaken is not _haken else _alter_haken
    train.tastenhaken = _haken
    train.REGLER_AKTIV = False   # C und Pfeil hoch/runter sollen hier nichts an der Belohnung aendern
    train.tasten_hilfe = [("1-5", "Auge aus/an"), ("0", "alle an"), ("E", "zurück zur Auflösung"), ("N", "Menü"),
                          ("Esc", "Ende")]
    train.legende_an = False
    try:
        genom, config = experimente.augen_netz()
        bilder = 0
        blind = set()
        stand = {"crashs": 0, "runden": 0}
        while True:
            _tasten.clear()
            train.verarbeite_tasten()
            if pygame.K_e in _tasten:
                return
            netz = neat.nn.FeedForwardNetwork.create(genom, config)
            auto, pause = Auto(train.strecke), 0
            while True:
                _tasten.clear()
                train.verarbeite_tasten()
                bilder = 0 if _tasten or train.klicks else bilder + 1
                if pygame.K_e in _tasten or pygame.K_BACKSPACE in _tasten or bilder > PAUSE_ZEIT:
                    return
                for i, taste in enumerate(TASTEN):
                    if taste in _tasten or any(schalter(i).collidepoint(p) for p in train.klicks):
                        blind ^= {i}   # Auge umschalten
                train.klicks.clear()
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
        if not namen:
            train.strecke, train.hintergrund = merken
        train.klicks.clear()
        train.tastenhaken = _alter_haken
        train.REGLER_AKTIV = True


if __name__ == "__main__":
    spiele()
