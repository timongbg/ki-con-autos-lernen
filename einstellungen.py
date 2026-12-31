"""Einstellungen fuer Station 1: Besucher duerfen vor dem Start verstellen, womit die Autos lernen.

Gilt nur fuer Station 1 (Ohne Beispiele). Die anderen Stationen haben gespeicherte oder verglichene Netze und bleiben fest.
Nur im Speicher: Zurueck im Menue gilt wieder der Standard. Gruende und Messungen: docs/entscheidungen.md.
"""
import random

import neat
import pygame

import grafik
import train
from sim import Auto
from train import schreibe, GOLD, TEXT, GRAU

# Name, Schluessel, Stufen, Standard, Anzeige je Stufe, ein Satz fuer Besucher
REGLER = [
    ("Startgewichte", "start", [0.05, 0.15, 0.2, 0.5, 1.0, 2.0], 0.15, ["winzig", "normal", "etwas größer", "groß", "sehr groß", "riesig"],
     "Wie stark lenken die Autos am Anfang, noch ohne Übung? Winzig: fast geradeaus. Riesig: wild."),
    ("Mutation", "mutation", [0.05, 0.25, 0.5, 1.0], 0.25, ["winzig", "normal", "groß", "riesig"],
     "Wie stark verändern sich die Kinder gegenüber ihren Eltern?"),
    ("Autos je Versuch", "autos", [10, 20, 50, 100], 50, None,
     "Mehr Autos: mehr Möglichkeiten in jedem Versuch."),
    ("Augen", "augen", [3, 5, 7], 5, None,
     "In wie viele Richtungen misst das Auto den Abstand zum Rand?"),
    ("Sichtweite", "weite", [100, 200, 300], 200, None,
     "So weit reichen die Augen (in Bildpunkten). Das Netz bekommt Abstand geteilt durch 300, also 0 bis 1."),
    ("Lenkung", "lenkung", [3.0, 4.5, 6.0, 9.0], 6.0, ["schwach", "mittel", "normal", "stark"],
     "Wie eng kann das Auto höchstens um die Kurve?"),
    ("Höchsttempo", "tempo", [4.0, 5.5, 7.0, 9.0], 7.0, ["langsam", "mittel", "normal", "schnell"],
     "Wie schnell fährt das Auto bei Vollgas?"),
]
WINKEL = {3: [-45, 0, 45], 5: [-90, -45, 0, 45, 90], 7: [-90, -60, -30, 0, 30, 60, 90]}

aktuell = {}
TEILER = 300   # die groesste Sichtweite: gleicher Abstand gibt immer die gleiche Zahl, und alle Zahlen liegen in 0..1


def zuruecksetzen():
    aktuell.update({r[1]: r[3] for r in REGLER})


zuruecksetzen()


def ist_standard():
    return all(aktuell[r[1]] == r[3] for r in REGLER)


def verstelle(schluessel, richtung):
    """Eine Stufe weiter (+1) oder zurueck (-1). Am Rand bleibt der Wert stehen."""
    stufen = next(r[2] for r in REGLER if r[1] == schluessel)
    aktuell[schluessel] = stufen[max(0, min(len(stufen) - 1, stufen.index(aktuell[schluessel]) + richtung))]


def auto_werte():
    """Was jedes Auto in Station 1 selbst mitbekommt (sim.Auto)."""
    return {"winkel": WINKEL[aktuell["augen"]], "reichweite": aktuell["weite"],
            "lenkung": aktuell["lenkung"], "tempo": aktuell["tempo"], "teiler": TEILER}


def anwenden(config):
    """NEAT-Einstellungen nach dem Laden der config-neat.txt ueberschreiben (die Datei bleibt, wie sie ist)."""
    config.pop_size = aktuell["autos"]
    g = config.genome_config
    g.num_inputs = aktuell["augen"]
    g.input_keys = [-i - 1 for i in range(g.num_inputs)]
    g.weight_init_stdev = g.bias_init_stdev = aktuell["start"]
    g.weight_mutate_power = g.bias_mutate_power = aktuell["mutation"]
    return config


def anzeige(regler):
    _, schluessel, stufen, _, worte, _ = regler
    wert = aktuell[schluessel]
    return worte[stufen.index(wert)] if worte else str(wert)


class Vorschau:
    """Lauter Zufallsgehirne mit den aktuellen Werten: so sieht Versuch 1 aus. Fester Zufalls-Startwert, damit man
    beim Verstellen nur den Unterschied durch den Regler sieht."""
    MAX_BILDER = 240

    def __init__(self, config_datei):
        self.config_datei = config_datei
        self.neu()

    def neu(self):
        config = anwenden(neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                      neat.DefaultStagnation, self.config_datei))
        zustand = random.getstate()   # den Zufall des Trainings nicht anfassen
        population = neat.Population(config, seed=7)
        self.netze = [neat.nn.FeedForwardNetwork.create(g, config) for g in population.population.values()]
        random.setstate(zustand)
        self.los()

    def los(self):
        self.autos = [Auto(train.strecke, auto_werte()) for _ in self.netze]
        self.wege = [[(a.x, a.y)] for a in self.autos]
        self.bild = 0

    def zeichne(self):
        self.bild += 1
        if self.bild > self.MAX_BILDER or (self.bild > 45 and not any(a.lebt for a in self.autos)):
            self.los()
        for a, netz, weg in zip(self.autos, self.netze, self.wege):
            if a.lebt:
                train.steuere(a, netz)
                weg.append((a.x, a.y))
        f = train.fenster
        f.blit(train.hintergrund, (0, 0))
        for weg in self.wege:
            if len(weg) > 1:
                pygame.draw.lines(f, (150, 160, 190), False, weg, 1)
        lebend = [a for a in self.autos if a.lebt]
        if lebend:
            train.male_strahlen(lebend[0])
        for i, a in enumerate(self.autos):
            train.male_auto(a, grafik.ART_FARBEN[i % len(grafik.ART_FARBEN)], 255 if a.lebt else 90)
        train.hud_titel("So ähnlich fährt Versuch 1", "Vorschau mit Zufallsgehirnen, noch ohne Lernen")


def bildschirm(config_datei):
    """Vor dem Start von Station 1. Gibt "evolution" (Start) oder "intro" (zurueck) zurueck."""
    import stationen
    uhr = pygame.time.Clock()
    vorschau = Vorschau(config_datei)
    zeile = 0
    zuletzt = pygame.time.get_ticks()
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    zeilen = [pygame.Rect(x0, 62 + i * 61, b, 56) for i in range(len(REGLER))]
    minus = [pygame.Rect(r.right - 190, r.y + 10, 36, 36) for r in zeilen]
    plus = [pygame.Rect(r.right - 42, r.y + 10, 36, 36) for r in zeilen]
    unten = zeilen[-1].bottom + 6
    start = stationen.Knopf("Start", pygame.K_RETURN, "evolution", (x0, 604, b, 48), gross=True)
    halb = (b - 8) // 2
    normal = stationen.Knopf("Standard", pygame.K_r, "standard", (x0, 658, halb, 36))
    zurueck = stationen.Knopf("Zurück", pygame.K_BACKSPACE, "intro", (x0 + b - halb, 658, halb, 36))
    while True:
        maus = pygame.mouse.get_pos()
        if pygame.time.get_ticks() - zuletzt > stationen.LEERLAUF * 1000:
            raise stationen.Leerlauf
        vorher, wahl = dict(aktuell), None
        for e in pygame.event.get():
            if e.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
                zuletzt = pygame.time.get_ticks()
            if e.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    raise stationen.ZumMenue
                if e.key == pygame.K_f:
                    train.vollbild()
                elif e.key in (pygame.K_UP, pygame.K_DOWN):
                    zeile = (zeile + (1 if e.key == pygame.K_DOWN else -1)) % len(REGLER)
                elif e.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    verstelle(REGLER[zeile][1], 1 if e.key == pygame.K_RIGHT else -1)
                else:
                    for k in (start, normal, zurueck):
                        if e.key == k.taste or (k.taste == pygame.K_RETURN and e.key == pygame.K_KP_ENTER):
                            wahl = k.wert
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for i, r in enumerate(zeilen):
                    if r.collidepoint(e.pos):
                        zeile = i
                        if minus[i].collidepoint(e.pos):
                            verstelle(REGLER[i][1], -1)
                        elif plus[i].collidepoint(e.pos):
                            verstelle(REGLER[i][1], 1)
                for k in (start, normal, zurueck):
                    if k.rect.collidepoint(e.pos):
                        wahl = k.wert
        if wahl == "standard":
            zuruecksetzen()
        elif wahl:
            return wahl
        if aktuell != vorher:
            vorschau.neu()

        f = train.fenster
        f.fill(train.HG)
        vorschau.zeichne()
        pygame.draw.rect(f, train.HG, (train.strecke.breite, 0, train.PANEL, f.get_height()))
        schreibe("EINSTELLEN", (x0 + 2, 6), train.font_gross)
        for i, (r, eintrag) in enumerate(zip(zeilen, REGLER)):
            pygame.draw.rect(f, train.KARTE, r, border_radius=8)
            if i == zeile:
                pygame.draw.rect(f, GOLD, r, 2, border_radius=8)
            schreibe(eintrag[0], (r.x + 10, r.y + 8), train.font_fett, TEXT)
            geaendert = aktuell[eintrag[1]] != eintrag[3]
            schreibe("geändert" if geaendert else "Standard", (r.x + 10, r.y + 32), train.font_klein, GOLD if geaendert else GRAU)
            for knopf, zeichen, weg in ((minus[i], "<", -1), (plus[i], ">", 1)):
                am_rand = eintrag[2].index(aktuell[eintrag[1]]) == (0 if weg < 0 else len(eintrag[2]) - 1)
                pygame.draw.rect(f, (54, 56, 70) if am_rand else train.AKZENT, knopf, border_radius=8)
                train.schreibe_mittig(zeichen, knopf.centerx, knopf.y + 6, train.font_fett, GRAU if am_rand else TEXT)
            train.schreibe_mittig(anzeige(eintrag), (minus[i].right + plus[i].left) // 2, r.y + 16, train.font_fett,
                                  GOLD if geaendert else TEXT)
        train.karte(x0, unten, b, 104, REGLER[zeile][0])
        train.textblock(REGLER[zeile][5], x0 + 14, unten + 30, b - 28, train.font_klein, TEXT, 22, 3)
        for k in (start, normal, zurueck):
            stationen._male_knopf(k, k.rect.collidepoint(maus))
        train.leiste([("Pfeile", "wählen und verstellen"), ("Enter", "Start"), ("R", "Standard"), ("Esc", "Menü")], legende=False)
        pygame.display.flip()
        uhr.tick(train.FPS)
