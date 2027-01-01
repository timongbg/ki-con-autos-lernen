"""Station 4 "Duell": Ausprobieren (NEAT, Station 1) gegen Nachmachen (Netz aus deiner Fahrt, Station 2).

Ablauf auf derselben Strecke:
  1. Vorfahren     nur, wenn du auf dieser Strecke noch nicht in Station 2 gefahren bist
  2. Gleich viel   NEAT uebt, bis alle seine Autos zusammen so lange gefahren sind wie du. Dann faehrt sein bestes Netz gegen deins.
  3. Viel mehr     NEAT uebt weiter bis Versuch VERSUCHE und faehrt nochmal gegen dein Netz, danach auf einer neuen Strecke.
  4. Ergebnis      eine Tabelle, danach zurueck ins Menue

Gleich viel heisst gleiche Fahrzeit, nicht gleich viele Fahrten: Eine Fahrt kann nach 0,3 s im Gras enden oder eine ganze Runde
dauern. Die Fahrzeit zaehlt dagegen, wie viele Momente ein Netz zum Lernen hatte.
Jeder der Vergleiche laesst sich einzeln abschalten: in VERGLEICHE auf False setzen. Sind alle aus, verschwindet das
Duell aus dem Menue. Der Vergleich ist kein Wettkampf zwischen "besser" und "schlechter": Beide lernen aus Verschiedenem
(Belohnung oder Beispiele). Wie es im Schnitt ausgeht, steht in docs/messungen.md.
"""
import random

import neat
import numpy as np
import pygame

import beispiele as B
import experimente
import kurven
import stationen
import train
from sim import Auto, Strecke
from train import GOLD, GRAU, TEXT, schreibe

VERGLEICHE = {"gleich_viel": True,    # Rennen, sobald NEAT so lange geuebt hat wie du
              "aufwand": True,        # Tabelle: Fahrzeit, Fahrten, Crashs, Beispiele vom Menschen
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

def lerne_neat(strecke, versuche=VERSUCHE, samen=None, jedes_bild=None, pause_nach=None, pause=None):
    """NEAT von vorn wie in Station 1, aber immer mit config-neat.txt (ohne die Einstellungen; 50 Autos, gleiche Punkte), aber ohne den Verlauf von
    Station 1 anzufassen. jedes_bild(stand, autos): zeichnet und sagt, in wie vielen Schritten das
    naechste Bild kommt. pause(Netz-Funktion, Stand): wird einmal gerufen, sobald alle Autos zusammen pause_nach Bilder
    gefahren sind, mit dem besten Netz bis dahin. Danach geht das Training unveraendert weiter. Gibt (Netz-Funktion, Stand) zurueck."""
    config = experimente._neat_config()
    population = neat.Population(config, seed=samen)
    stand = {"versuch": 0, "versuche": versuche, "bilder": 0, "fahrten": 0, "crashs": 0, "erste": None, "beste": []}
    bestes = [float("-inf"), None]      # Punkte und Genom des besten Autos bis jetzt
    offen = [pause is not None]

    def bewerte(genomes, cfg):
        stand["versuch"] += 1
        autos = [Auto(strecke) for _ in genomes]
        netze = [neat.nn.FeedForwardNetwork.create(g, cfg) for _, g in genomes]
        naechstes = 0
        gefahren = 0
        for bild in range(train.MAX_FRAMES):
            if not any(a.lebt for a in autos):
                break
            if offen[0] and stand["bilder"] + gefahren >= pause_nach:
                offen[0] = False
                punkte, genom = max([(a.fitness(), g) for (_, g), a in zip(genomes, autos)] + [tuple(bestes)], key=lambda p: p[0])
                pause(neat.nn.FeedForwardNetwork.create(genom, cfg).activate,
                      {**stand, "bilder": stand["bilder"] + gefahren, "fahrten": stand["fahrten"] + sum(not a.lebt for a in autos),   # nur beendete
                       "crashs": stand["crashs"] + sum(not a.lebt and not a.runde_fertig for a in autos)})
            gefahren += sum(a.lebt for a in autos)
            for a, n in zip(autos, netze):
                if a.lebt:
                    a.schritt(*n.activate(a.messe_sensoren()))
            if jedes_bild and (bild == 0 or bild >= naechstes):
                naechstes = bild + jedes_bild(stand, autos)
        for (_, g), a in zip(genomes, autos):
            g.fitness = a.fitness()
            if g.fitness > bestes[0]:
                bestes[:] = [g.fitness, g]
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
    s1, s2 = x0 + b - 104, x0 + b - 14
    train.schreibe_rechts("NEAT", s1, y + 38, train.font_fett, BLAU)
    train.schreibe_rechts("Netz", s2, y + 38, train.font_fett, GOLD)
    for i, (name, links, rechts) in enumerate(zeilen):
        yy = y + 64 + i * 30
        schreibe(name, (x0 + 16, yy), train.font_klein, GRAU)
        train.schreibe_rechts(str(links).replace("Runde ", ""), s1, yy, train.font_fett, TEXT)    # sonst zu breit
        train.schreibe_rechts(str(rechts).replace("Runde ", ""), s2, yy, train.font_fett, TEXT)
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


def _neat_bild(stand, autos, budget=0):
    """budget: so viele Bilder ist der Besucher gefahren. Bis dahin zeigt ein Balken, wie viel NEAT davon verbraucht hat."""
    f = train.fenster
    f.blit(train.hintergrund, (0, 0))
    bisher = stand["bilder"] + sum(a.frames for a in autos)
    fair = VERGLEICHE["gleich_viel"] and bisher < budget
    for a in autos:
        if a.lebt:
            train.male_auto(a, BLAU)
    train.hud_titel(f"NEAT lernt: Versuch {stand['versuch']} von {stand['versuche']}", "50 Autos probieren aus." if fair else "Zeitraffer. 50 Autos probieren aus.")
    _panel("Duell", "Gleiche Strecke, zwei Lernwege")
    y = _wer(92)
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    train.karte(x0, y, b, 150, "Bestes Auto je Versuch")
    unten, platz = y + 134, (b - 32) / stand["versuche"]
    pygame.draw.line(f, train.KANTE, (x0 + 16, unten), (x0 + b - 16, unten))
    for i, w in enumerate(stand["beste"]):
        pygame.draw.rect(f, train.GRUEN if w >= 0.999 else BLAU, (x0 + 16 + i * platz + 1, unten - 88 * w, platz - 2, 88 * w))
    y += 162
    train.karte(x0, y, b, 112, "Fahrzeit zum Üben")
    schreibe(f"NEAT, alle Autos zusammen: {_dauer(bisher)}", (x0 + 16, y + 38), train.font_klein, BLAU)
    schreibe(f"Du: {_dauer(budget)}", (x0 + 16, y + 60), train.font_klein, GOLD)
    pygame.draw.rect(f, train.KANTE, (x0 + 16, y + 88, b - 32, 10), border_radius=5)
    pygame.draw.rect(f, BLAU, (x0 + 16, y + 88, int((b - 32) * min(1, bisher / max(1, budget))), 10), border_radius=5)
    if fair:
        B.zeilen_unten(["Erst: gleiche Fahrzeit", "NEAT darf zusammen nur so lange fahren", "wie du. Dann kommt das erste Rennen."])
    else:
        B.zeilen_unten(["NEAT übt jetzt viel länger als du" if bisher > budget else "NEAT probiert aus", f"Es bekommt {stand['versuche']} Versuche mit je 50 Autos.",
                        "Dein Netz lernt dabei nicht weiter."])
    train.leiste([("N", "Menü"), ("Esc", "Ende")], legende=False)
    train.spul_knoepfe()
    pygame.display.flip()
    train.verarbeite_tasten()
    if train.sprung:   # zum Ende: nur noch ein Bild je Versuch
        return 10 ** 6
    train.uhr.tick(train.FPS)
    if fair:           # sonst waere die gleiche Fahrzeit nach einer halben Sekunde verbraucht und niemand saehe den Balken
        return train.SPULEN if train.spult() else 1
    return ZEITRAFFER * train.SPULEN if train.spult() else ZEITRAFFER


def _wertung(auto):
    if auto.runde_fertig:
        return f"Runde {train.zahl(auto.frames / train.FPS)} s"
    faehrt = auto.lebt and auto.frames < train.MAX_FRAMES
    return f"{auto.anteil() * 100:.0f} %" if faehrt else f"raus: {auto.anteil() * 100:.0f} %"


def sieger(a, b):
    """Wer war besser? Erst zaehlt die ganze Runde, dann die Zeit, ohne Runde die Strecke. Gibt "NEAT", "Netz" oder "" zurueck."""
    if a.runde_fertig != b.runde_fertig:
        return "NEAT" if a.runde_fertig else "Netz"
    if a.runde_fertig:
        return "" if abs(a.frames - b.frames) < 6 else ("NEAT" if a.frames < b.frames else "Netz")   # unter 0,1 s: gleich
    return "" if abs(a.anteil() - b.anteil()) < 0.03 else ("NEAT" if a.anteil() > b.anteil() else "Netz")


def _rennen(neat_netz, netz, titel, zeile, knopf, gleich=False, ueben=False):
    """Beide fahren gleichzeitig. Danach steht das Bild, bis jemand Enter drueckt. Gibt die beiden Autos zurueck.
    ueben: Die Kurven tragen Zahlen. Wer eine tippt, bekommt statt der Autos diese Kurve zurueck (kurven.finde)."""
    paar = [experimente.Fahrer(neat_netz, train.strecke, BLAU, "NEAT"),
            experimente.Fahrer(netz.aktiviere, train.strecke, GOLD, "Netz")]
    train.klicks.clear()
    B.neue_tasten()
    nummern = kurven.finde(train.strecke) if ueben else []
    bild = 0
    zuletzt, maus = pygame.time.get_ticks(), pygame.mouse.get_pos()
    while True:
        tasten = B.neue_tasten()
        klick = any(B.FERTIG_KNOPF.move(train.strecke.breite, 0).collidepoint(p) for p in train.klicks)
        train.klicks.clear()
        weiter = klick or pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten
        jetzt, maus_vorher, maus = pygame.time.get_ticks(), maus, pygame.mouse.get_pos()
        if tasten or klick or maus != maus_vorher or not all(not g.auto.lebt or g.auto.frames >= train.MAX_FRAMES for g in paar):
            zuletzt = jetzt
        elif jetzt - zuletzt > stationen.LEERLAUF * 1000:   # Ergebnis steht, niemand mehr da
            raise stationen.Leerlauf
        kurve = kurven.gedrueckt(tasten, nummern)
        if kurve:
            return kurve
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
        kurven.male(nummern)
        experimente.male_fahrer(paar)
        train.hud_titel(titel, zeile)
        _panel("Duell", "Gleicher Start, gleiches Auto")
        y = _wer(92)
        a, b = (g.auto for g in paar)
        _tabelle(y, "Ergebnis" if fertig else "Unterwegs",
                 [("ganze Runde", "ja" if a.runde_fertig else ("nein" if fertig else "…"),
                   "ja" if b.runde_fertig else ("nein" if fertig else "…")),
                  ("Zeit/Strecke", _wertung(a), _wertung(b))])
        if fertig:
            wer = sieger(a, b)
            experimente._einblendung({"NEAT": "NEAT gewinnt", "Netz": "Dein Netz gewinnt", "": "Unentschieden"}[wer],
                                     [f"NEAT: {_wertung(a)}.  Dein Netz: {_wertung(b)}."], {"NEAT": BLAU}.get(wer, GOLD))
            kurven.male(nummern)   # die Zahlen liegen sonst unter der Einblendung
            experimente.male_fahrer(paar)   # Namen der Autos ueber den Zahlen
            B.zeichne_knopf("Weiter", knopf)
            if nummern:
                schreibe(f"Zahl 1 bis {len(nummern)}: deinem Netz diese Kurve zeigen", (train.strecke.breite + 22, B.FERTIG_KNOPF.bottom + 8),
                         train.font_klein, GOLD)
            if gleich and wer == "Netz":
                B.zeilen_unten(["Beispiele sparen Fahrzeit", "Dein Netz sah in jedem Moment, was du", "drückst. NEAT bekommt nur Punkte je Fahrt",
                                "und braucht mehr Fahrzeit."])
            elif gleich:
                B.zeilen_unten(["In unseren Tests selten", "NEAT fand früh ein gutes Netz, oder deine", "Beispiele reichten noch nicht."])
            elif a.runde_fertig and b.runde_fertig and wer != "NEAT":
                B.zeilen_unten(["Dein Netz hält mit", "Es hat dein Gas übernommen. NEAT bekommt", "Punkte für schnelle Runden, ist aber nach",
                                f"{VERSUCHE} Versuchen noch nicht am Ende."])
            elif a.runde_fertig and b.runde_fertig:
                B.zeilen_unten(["Warum so verschieden schnell?", "NEAT bekam mehr Punkte für schnelle", "Runden. Dein Netz bekam keine Punkte,",
                                "es übernimmt, wie viel Gas du gibst."])
            elif ueben:   # die Strecke, auf der beide gelernt haben
                if not a.runde_fertig and not b.runde_fertig:
                    B.zeilen_unten(["Beide sind rausgeflogen", "NEAT hat noch kein sicheres Netz, und", "dein Netz macht dich nicht perfekt nach."])
                elif not a.runde_fertig:
                    B.zeilen_unten(["NEAT ist rausgeflogen", f"Nach {VERSUCHE} Versuchen ist sein Netz", "noch nicht sicher."])
                else:
                    B.zeilen_unten(["Dein Netz ist rausgeflogen", "Es ahmt dich nach, aber nicht perfekt.",
                                    "Kleine Fehler führen in Lagen,", "die du nie gezeigt hast."])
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

def _uebe_kurve(daten, kurve):
    """Der Besucher uebt eine Kurve, dann lernt sein Netz weiter (alte und neue Beispiele, neue zaehlen mehr, wie in
    Station 2). NEAT bleibt, wie es ist. Gibt False zurueck, wenn keine neuen Beispiele zustande kamen."""
    X, Y, spur = daten["X"], daten["Y"], daten["spur"]
    vorher, fahrten, crashs = len(spur), B.ZULETZT["fahrten"], B.ZULETZT["crashs"]
    neu = B.uebe(kurve["start"], X, Y, spur, daten["netz"])
    daten["fahrten"] += B.ZULETZT["fahrten"] - fahrten
    daten["crashs"] += B.ZULETZT["crashs"] - crashs
    daten["bilder"] += len(spur) - vorher
    if neu < B.MIN_BEISPIELE:
        return False
    daten["geuebt"] += neu
    daten["netz"] = B.weiterlernen(daten["netz"], X, Y, daten["geuebt"], daten["strecke"])
    daten["anzahl"] = len(X)
    return True


def spiele(neu_vorfahren=False, sekunden=120):
    """Das ganze Duell auf der aktuellen Strecke. neu_vorfahren: vorhandenes Netz nicht verwenden.
    sekunden: so lange darf man vorfahren, auf der Uhr (in der Zeitlupe vergeht im Spiel weniger Zeit). Ergebnis fuer stationen.duell_ergebnis."""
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
                B.fahre_selbst(X, Y, spur, nummer, hinweis, schritt="Für das Duell: Zeig ihm, wie es geht",
                               zeit=round(sekunden * train.FPS * B.ZEITLUPE))
                nummer, hinweis = nummer + 1, "Zu wenige Beispiele! Bleib auf der Straße."
            samen = random.SystemRandom().randrange(10 ** 6)
            B.ZULETZT["daten"] = {"strecke": train.strecke, "netz": lerne_nachmachen(X, Y, samen), "anzahl": len(X),
                                          "bilder": len(spur), "fahrten": B.ZULETZT["fahrten"], "crashs": B.ZULETZT["crashs"],
                                          "X": X, "Y": Y, "spur": spur, "geuebt": 0}
        daten = B.ZULETZT["daten"]
        netz = daten["netz"]
        train.sprung = False
        erg = {"daten": daten}

        def gleich_viel(neat_netz, stand):
            train.sprung = False
            erg["gleich_stand"] = stand
            erg["gleich_viel"] = _rennen(neat_netz, netz, "Gleiche Fahrzeit: Wer kommt weiter?",
                                         f"Beide {_dauer(stand['bilder'])}: NEAT in {stand['fahrten']} kurzen Fahrten, du in {daten['fahrten']}.",
                                         f"NEAT übt weiter bis Versuch {VERSUCHE}", gleich=True)
            train.sprung = False
        neat_netz, stand = lerne_neat(train.strecke, jedes_bild=lambda s, a: _neat_bild(s, a, daten["bilder"]),
                                      pause_nach=daten["bilder"], pause=gleich_viel if VERGLEICHE["gleich_viel"] else None)
        train.sprung = False
        erg["stand"] = stand
        if VERGLEICHE["rennen"]:
            titel = f"Nach {VERSUCHE} Versuchen: Wer ist schneller?"
            zeile = f"NEAT hat jetzt {_dauer(stand['bilder'])} geübt, du {_dauer(daten['bilder'])}."
            weiter = "eine Strecke, die keiner kennt" if VERGLEICHE["neue_strecke"] else "zum Ergebnis"
            while True:
                ergebnis = _rennen(neat_netz, netz, titel, zeile, weiter, ueben=True)
                if not isinstance(ergebnis, dict):
                    break
                if _uebe_kurve(daten, ergebnis):   # neues Netz: die frueheren Vergleiche galten fuer das alte
                    netz = daten["netz"]
                    erg["geuebt_danach"] = True   # das Rennen bei gleicher Fahrzeit fuhr das Netz von vor dem Ueben
                    titel = (f"Kurve {ergebnis['nr']}: altes Netz war besser" if getattr(netz, "unveraendert", False)
                             else f"Kurve {ergebnis['nr']} geübt: Wer ist schneller?")
                    zeile = f"Dein Netz hat jetzt {_dauer(daten['bilder'])} Fahrt von dir gesehen."
            erg["rennen"] = ergebnis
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


def tabelle(erg):
    """Fuer die Ergebnis-Tafel: (Spalten [(Name, Farbe)], Zeilen [(Frage, Wert je Spalte)], Saetze)."""
    s, d, k = erg["stand"], erg["daten"], erg.get("gleich_stand")
    spalten = ([("NEAT kurz", BLAU)] if k else []) + [("NEAT lang", BLAU), ("Dein Netz", GOLD)]
    wer = ([k] if k else []) + [s, d]
    zeilen, saetze = [], []
    if VERGLEICHE["aufwand"]:
        zeilen += [("Fahrzeit im Spiel", [_dauer(w["bilder"]) for w in wer]), ("Fahrten", [w["fahrten"] for w in wer]),
                   ("Crashs beim Üben", [w["crashs"] for w in wer])]
    if "gleich_viel" in erg or "rennen" in erg:
        lang = erg.get("rennen")
        kurz = erg.get("gleich_viel")
        zeilen.append(("Geübte Strecke", ([_wertung(kurz[0]) if kurz else "–"] if k else [])
                       + [_wertung(lang[0]) if lang else "–", _wertung((lang or kurz)[1])]))
    if "neue_strecke" in erg:
        a, b = erg["neue_strecke"]
        zeilen.append(("Neue Strecke", (["–"] if k else []) + [_wertung(a), _wertung(b)]))
    for name, wann in (("gleich_viel", "Gleiche Fahrzeit"), ("rennen", "NEAT übt viel länger"), ("neue_strecke", "Neue Strecke")):
        if name in erg:
            a, b = erg[name]
            beide = a.runde_fertig and b.runde_fertig
            if name == "gleich_viel" and erg.get("geuebt_danach"):
                wann = "Gleiche Fahrzeit, vor dem Üben"
            saetze.append(f"{wann}: " + {"NEAT": "NEAT", "Netz": "Dein Netz", "": "Beide"}[sieger(a, b)]
                          + ((" ist schneller." if beide else " kommt weiter.") if sieger(a, b) else " etwa gleich."))
    return spalten, zeilen, saetze
