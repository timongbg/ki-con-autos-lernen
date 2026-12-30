"""Station 4 "Duell": Ausprobieren (NEAT, Station 1) gegen Nachmachen (Netz aus deiner Fahrt, Station 2).

Ablauf auf derselben Strecke:
  1. Vorfahren     nur, wenn du auf dieser Strecke noch nicht in Station 2 gefahren bist
  2. Lernen        NEAT hat VERSUCHE Versuche mit 50 Autos, im Zeitraffer. Das andere Netz hat schon aus deiner Fahrt gelernt.
  3. Vergleiche    Was hat das Lernen gekostet? Wer faehrt schneller? Wer kommt auf einer neuen Strecke weiter?
  4. Ergebnis      eine Tabelle, danach zurueck ins Menue

Jeder der drei Vergleiche laesst sich einzeln abschalten: in VERGLEICHE auf False setzen. Sind alle aus, verschwindet das
Duell aus dem Menue. Der Vergleich ist kein Wettkampf zwischen "besser" und "schlechter": Beide lernen aus Verschiedenem
(Belohnung oder Beispiele). Wie es im Schnitt ausgeht, steht in docs/messungen.md.
"""
import random

import neat
import numpy as np
import pygame

import beispiele as B
import experimente
import train
from sim import Auto, Strecke
from train import GOLD, GRAU, TEXT, schreibe

VERGLEICHE = {"aufwand": True,        # Tabelle: Fahrzeit, Fahrten, Crashs, Beispiele vom Menschen
              "rennen": True,         # beide fahren gleichzeitig eine Runde auf der geuebten Strecke
              "neue_strecke": True}   # beide fahren gleichzeitig eine Strecke, die keiner kennt
VERSUCHE = 20                         # gemessen: Dann hat NEAT meist die erste Runde und wird noch schneller
ZEITRAFFER = 12                       # beim Lernen von NEAT: nur jedes 12. Bild zeichnen
NEUE_STRECKEN = ["teststrecken/t2_normal", "teststrecken/t5_kurvig", "teststrecken/t3_schmal"]   # reihum
BLAU = experimente.BLAU
_naechste = [0]


def gleiche_strecke(a, b):
    return a is b or (a.name == b.name and a.checkpoints == b.checkpoints and np.array_equal(a.maske, b.maske))


def netz_vorhanden():
    """Gibt es ein Netz aus Station 2, das auf der aktuellen Strecke gelernt hat?"""
    daten = B.ZULETZT.get("daten")
    return bool(daten) and gleiche_strecke(daten["strecke"], train.strecke)


def aktiv():
    return any(VERGLEICHE.values())


# ---------- Lernen ----------

def lerne_neat(strecke, versuche=VERSUCHE, samen=None, jedes_bild=None):
    """NEAT von vorn, genau wie in Station 1 (config-neat.txt, 50 Autos, gleiche Punkte), aber ohne den Verlauf von
    Station 1 anzufassen. jedes_bild(stand, autos): zeichnet und sagt, in wie vielen Schritten das
    naechste Bild kommt. Gibt (Netz-Funktion, Stand) zurueck."""
    config = experimente._neat_config()
    population = neat.Population(config, seed=samen)
    stand = {"versuch": 0, "versuche": versuche, "bilder": 0, "fahrten": 0, "crashs": 0, "erste": None, "beste": []}

    def bewerte(genomes, cfg):
        stand["versuch"] += 1
        autos = [Auto(strecke) for _ in genomes]
        netze = [neat.nn.FeedForwardNetwork.create(g, cfg) for _, g in genomes]
        naechstes = 0
        for bild in range(train.MAX_FRAMES):
            if not any(a.lebt for a in autos):
                break
            for a, n in zip(autos, netze):
                if a.lebt:
                    a.schritt(*n.activate(a.messe_sensoren()))
            if jedes_bild and (bild == 0 or bild >= naechstes):
                naechstes = bild + jedes_bild(stand, autos)
        for (_, g), a in zip(genomes, autos):
            g.fitness = a.fitness()
        stand["bilder"] += sum(a.frames for a in autos)
        stand["fahrten"] += len(autos)
        stand["crashs"] += sum(not a.lebt and not a.runde_fertig for a in autos)
        stand["beste"].append(max(a.anteil() for a in autos))
        if stand["erste"] is None and any(a.runde_fertig for a in autos):
            stand["erste"] = stand["versuch"]

    bester = population.run(bewerte, versuche)
    return neat.nn.FeedForwardNetwork.create(bester, config).activate, stand


def lerne_nachmachen(X, Y, samen, geuebt=0):
    """Das Netz aus Station 2: gleiche Beispiele, gleiches Lernen, nur ohne Zuschauen."""
    netz = B.Netz(samen)
    Xa, Ya = B.lernbeispiele(X, Y, geuebt)
    for _ in range(B.EPOCHEN):
        netz.lerne(Xa, Ya)
    return netz


def fahre_beide(neat_netz, netz, strecke):
    """Ohne Fenster: (Auto von NEAT, Auto des Nachmachers) am Ende ihrer Fahrt. Fuer die Messungen."""
    autos = []
    for steuern in (neat_netz, netz.aktiviere):
        a = Auto(strecke)
        while a.lebt and a.frames < train.MAX_FRAMES:
            a.schritt(*steuern(a.messe_sensoren()))
        autos.append(a)
    return autos


# ---------- Zeichnen ----------

def _tabelle(y, titel, zeilen):
    """Kasten im Streifen rechts: links die Frage, dann eine Spalte je Auto."""
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    h = 72 + 30 * len(zeilen)
    train.karte(x0, y, b, h, titel)
    s1, s2 = x0 + b - 96, x0 + b - 14
    train.schreibe_rechts("NEAT", s1, y + 38, train.font_fett, BLAU)
    train.schreibe_rechts("Netz", s2, y + 38, train.font_fett, GOLD)
    for i, (name, links, rechts) in enumerate(zeilen):
        yy = y + 64 + i * 30
        schreibe(name, (x0 + 16, yy), train.font_klein, GRAU)
        train.schreibe_rechts(str(links), s1, yy, train.font_fett, TEXT)
        train.schreibe_rechts(str(rechts), s2, yy, train.font_fett, TEXT)
    return y + h + 12


def _dauer(bilder):
    s = bilder / train.FPS
    return f"{train.zahl(s / 60)} min" if s >= 60 else f"{s:.0f} s"


def _panel(titel, unter):
    f = train.fenster
    pygame.draw.rect(f, train.HG, (train.strecke.breite, 0, train.PANEL, train.strecke.hoehe))
    x0 = train.strecke.breite + 16
    schreibe(titel.upper(), (x0 + 2, 4), train.font_gross)
    schreibe(unter, (x0 + 4, 60), train.font_klein, GRAU)


def _wer(y):
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    return experimente._legende(x0, y, b, [(BLAU, "NEAT: hat es ausprobiert"), (GOLD, "Netz: hat dich nachgemacht")])


def _neat_bild(stand, autos):
    f = train.fenster
    f.blit(train.hintergrund, (0, 0))
    for a in autos:
        if a.lebt:
            train.male_auto(a, BLAU)
    train.hud_titel(f"NEAT lernt: Versuch {stand['versuch']} von {stand['versuche']}", "Zeitraffer. 50 Autos probieren aus.")
    _panel("Duell", "Gleiche Strecke, zwei Lernwege")
    y = _wer(92)
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    train.karte(x0, y, b, 150, "Bestes Auto je Versuch")
    unten, platz = y + 134, (b - 32) / stand["versuche"]
    pygame.draw.line(f, train.KANTE, (x0 + 16, unten), (x0 + b - 16, unten))
    for i, w in enumerate(stand["beste"]):
        pygame.draw.rect(f, train.GRUEN if w >= 0.999 else BLAU, (x0 + 16 + i * platz + 1, unten - 88 * w, platz - 2, 88 * w))
    B.zeilen_unten(["Dein Netz ist schon fertig", "Es hat aus deiner Fahrt gelernt. NEAT hat",
                    "keine Beispiele und muss selbst", "herausfinden, wie man fährt."])
    train.leiste([("N", "Menü"), ("Esc", "Ende")], legende=False)
    train.spul_knoepfe()
    pygame.display.flip()
    train.verarbeite_tasten()
    if train.sprung:   # zum Ende: nur noch ein Bild je Versuch
        return 10 ** 6
    train.uhr.tick(train.FPS)
    return ZEITRAFFER * train.SPULEN if train.spult() else ZEITRAFFER


def _enter():
    tasten = B.neue_tasten()
    klick = any(B.FERTIG_KNOPF.move(train.strecke.breite, 0).collidepoint(p) for p in train.klicks)
    train.klicks.clear()
    return klick or pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten


def _wertung(auto):
    return f"{train.zahl(auto.frames / train.FPS)} s" if auto.runde_fertig else f"{auto.anteil() * 100:.0f} %"


def sieger(a, b):
    """Wer war besser? Erst zaehlt die ganze Runde, dann die Zeit, ohne Runde die Strecke. Gibt "NEAT", "Netz" oder "" zurueck."""
    if a.runde_fertig != b.runde_fertig:
        return "NEAT" if a.runde_fertig else "Netz"
    if a.runde_fertig:
        return "" if abs(a.frames - b.frames) < 6 else ("NEAT" if a.frames < b.frames else "Netz")   # unter 0,1 s: gleich
    return "" if abs(a.anteil() - b.anteil()) < 0.03 else ("NEAT" if a.anteil() > b.anteil() else "Netz")


def _rennen(neat_netz, netz, titel, zeile, knopf):
    """Beide fahren gleichzeitig. Danach steht das Bild, bis jemand Enter drueckt. Gibt die beiden Autos zurueck."""
    paar = [experimente.Fahrer(neat_netz, train.strecke, BLAU, "NEAT"),
            experimente.Fahrer(netz.aktiviere, train.strecke, GOLD, "Netz")]
    train.klicks.clear()
    B.neue_tasten()
    bild = 0
    while True:
        weiter = _enter()
        fertig = all(not g.auto.lebt or g.auto.frames >= train.MAX_FRAMES for g in paar)
        if fertig and weiter:
            return [g.auto for g in paar]
        schritte = train.SPULEN if train.spult() else 1
        if train.sprung:
            train.sprung, schritte = False, 2 * train.MAX_FRAMES
        for _ in range(schritte):
            for g in paar:
                if g.auto.frames < train.MAX_FRAMES:
                    g.schritt()
        f = train.fenster
        f.blit(train.hintergrund, (0, 0))
        experimente.male_fahrer(paar)
        train.hud_titel(titel, zeile)
        _panel("Duell", "Gleicher Start, gleiches Auto")
        y = _wer(92)
        a, b = (g.auto for g in paar)
        _tabelle(y, "Ergebnis" if fertig else "Unterwegs",
                 [("ganze Runde", "ja" if a.runde_fertig else ("nein" if fertig else "…"),
                   "ja" if b.runde_fertig else ("nein" if fertig else "…")),
                  ("Zeit oder Strecke", _wertung(a), _wertung(b))])
        if fertig:
            wer = sieger(a, b)
            experimente._einblendung({"NEAT": "NEAT gewinnt", "Netz": "Dein Netz gewinnt", "": "Unentschieden"}[wer],
                                     [f"NEAT: {_wertung(a)}.  Dein Netz: {_wertung(b)}."], {"NEAT": BLAU}.get(wer, GOLD))
            B.zeichne_knopf("Weiter", knopf)
            if a.runde_fertig and b.runde_fertig:
                B.zeilen_unten(["Warum so verschieden schnell?", "NEAT bekam mehr Punkte für schnelle", "Runden. Dein Netz bekam keine Punkte,",
                                "es übernimmt, wie viel Gas du gibst."])
            else:
                B.zeilen_unten([("Beide sind" if not a.runde_fertig and not b.runde_fertig else
                                 "NEAT ist" if not a.runde_fertig else "Dein Netz ist") + " rausgeflogen",
                                "Gelernt hat jedes nur aus einer Strecke.", "Was dort nicht vorkam, kann überall",
                                "schiefgehen."])
        train.leiste(([("Enter", "weiter")] if fertig else []) + [("N", "Menü"), ("Esc", "Ende")], legende=False)
        if not fertig:
            train.spul_knoepfe()
        pygame.display.flip()
        bild += 1
        if bild == 1:
            train.startampel()
        train.uhr.tick(train.FPS)


# ---------- Ablauf ----------

def spiele(neu_vorfahren=False):
    """Das ganze Duell auf der aktuellen Strecke. neu_vorfahren: vorhandenes Netz nicht verwenden. Ergebnis fuer stationen.duell_ergebnis."""
    merken = train.strecke, train.hintergrund, train.tastenhaken, train.REGLER_AKTIV, train.legende_an
    train.REGLER_AKTIV = train.legende_an = False
    B._alter_haken = train.tastenhaken if train.tastenhaken is not B._haken else B._alter_haken
    train.tastenhaken = B._haken
    try:
        if neu_vorfahren or not netz_vorhanden():
            B.ZULETZT.update(fahrten=0, crashs=0, daten=None)
            X, Y, spur, nummer, hinweis = [], [], [], 1, "Fahr vor: Daraus lernt gleich dein Netz."
            B.ORTE.clear()
            while len(X) < B.MIN_BEISPIELE:
                B.fahre_selbst(X, Y, spur, nummer, hinweis, schritt="Für das Duell: Zeig ihm, wie es geht")
                nummer, hinweis = nummer + 1, "Zu wenige Beispiele! Bleib auf der Straße."
            samen = random.SystemRandom().randrange(10 ** 6)
            B.ZULETZT["daten"] = {"strecke": train.strecke, "netz": lerne_nachmachen(X, Y, samen), "anzahl": len(X),
                                          "bilder": len(spur), "fahrten": B.ZULETZT["fahrten"], "crashs": B.ZULETZT["crashs"]}
        daten = B.ZULETZT["daten"]
        netz = daten["netz"]
        train.sprung = False
        neat_netz, stand = lerne_neat(train.strecke, jedes_bild=_neat_bild)
        train.sprung = False
        erg = {"stand": stand, "daten": daten}
        if VERGLEICHE["rennen"]:
            erg["rennen"] = _rennen(neat_netz, netz, "Wer ist schneller?", "Hier haben beide gelernt.",
                                    "eine Strecke, die keiner kennt" if VERGLEICHE["neue_strecke"] else "zum Ergebnis")
        if VERGLEICHE["neue_strecke"]:
            namen = [n for n in NEUE_STRECKEN if n != train.strecke.name]
            name = namen[_naechste[0] % len(namen)]
            _naechste[0] += 1
            train.strecke = Strecke(name)
            train.hintergrund = train.baue_hintergrund()
            erg["neue_strecke"] = _rennen(neat_netz, netz, "Neue Strecke", "Die haben beide noch nie gesehen.", "zum Ergebnis")
        return erg
    finally:
        train.strecke, train.hintergrund, train.tastenhaken, train.REGLER_AKTIV, train.legende_an = merken


def zeilen(erg):
    """Fuer die Ergebnis-Tafel: [(Ueberschrift, [(Frage, NEAT, Netz)], Satz)], je eingeschaltetem Vergleich ein Block."""
    s, d, bloecke = erg["stand"], erg["daten"], []
    if VERGLEICHE["aufwand"]:
        bloecke.append(("Was hat das Lernen gekostet?",
                        [("Fahrzeit zusammen (ohne Zeitlupe)", _dauer(s["bilder"]), _dauer(d["bilder"])),
                         ("Fahrten", s["fahrten"], d["fahrten"]),
                         ("Crashs", s["crashs"], d["crashs"]),
                         ("Beispiele von dir", "keine", d["anzahl"])],
                        f"NEAT: erste ganze Runde in Versuch {s['erste']} von {s['versuche']}." if s["erste"]
                        else f"NEAT schaffte in {s['versuche']} Versuchen keine ganze Runde."))
    for name, frage in (("rennen", "Wer ist schneller?"), ("neue_strecke", "Wer schafft eine neue Strecke?")):
        if name in erg:
            a, b = erg[name]
            wer = sieger(a, b)
            bloecke.append((frage, [("Rundenzeit, sonst Strecke", _wertung(a), _wertung(b))],
                            ("Beide schaffen die Runde. " if a.runde_fertig and b.runde_fertig else "")
                            + ({"NEAT": "NEAT ist schneller.", "Netz": "Dein Netz ist schneller.", "": "Etwa gleich schnell."}
                               if a.runde_fertig and b.runde_fertig else
                               {"NEAT": "NEAT kommt weiter.", "Netz": "Dein Netz kommt weiter.", "": "Beide kommen etwa gleich weit."})[wer]
                            + (" Eine Strecke ist nur eine Stichprobe." if name == "neue_strecke" else "")))
    return bloecke
