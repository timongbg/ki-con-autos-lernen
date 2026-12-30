"""Gefuehrtes Spiel fuer Besucher: "Wie lernt eine KI?" in drei Stationen.

  1  Ohne Beispiele:      Strecke malen/scannen, 50 Autos lernen durch Ausprobieren (Evolution, train.py)
  2  Mit Beispielen:      Besucher faehrt vor, die KI sortiert die Lagen (sortieren.py), ein Netz macht ihn nach (beispiele.py)
  3  Wo KI scheitert:      vier Experimente zum Tippen und Zusehen (experimente.py)

Jede Station beginnt mit einer kurzen Erklaerung und endet mit "Das hast du gelernt".
Hier stehen nur die Bildschirme (Menue, Einfuehrung, Lektion); den Ablauf steuert start.py.
Bedienung: mit der Maus klicken oder die Taste, die auf dem Knopf steht.
"""
import sys

import neat
import pygame

import grafik
import train
from train import schreibe, GOLD, TEXT, GRAU
from sim import Auto

FACH = (120, 170, 255)   # Fachbegriffe: klein und blau, fuer alle, die es genauer wissen wollen

STATIONEN = {
    1: {"titel": "Ohne Beispiele",
        "kurz": ["Du malst eine Strecke.", "50 Autos probieren aus,", "wie man fährt.", "Niemand zeigt es ihnen."],
        "fach": "Lernen aus Belohnung: Neuroevolution (NEAT)"},
    2: {"titel": "Mit Beispielen",
        "kurz": ["Du fährst vor.", "Eine KI schaut dir zu", "und macht dich nach.", "Wo sie scheitert, übst du nochmal."],
        "fach": "Überwachtes Lernen, dazu Clustering"},
    3: {"titel": "Wo KI scheitert",
        "kurz": ["Vier kurze Experimente.", "Du tippst, was passiert,", "dann siehst du es", "und erfährst, warum."],
        "fach": "Reward Hacking, Ablation, Data Bias, Distribution Shift"},
}

EINFUEHRUNG = {
    1: ["Jedes Auto hat 5 Augen und ein kleines Gehirn.",
        "Anfangs ist das Gehirn zufällig: Die Autos fahren gegen die Wand.",
        "Die besten bekommen Kinder: Gehirne gemischt, leicht verändert.",
        "Erst tut sich wenig, dann kommen sie weiter. Ohne Beispiel!",
        "",
        "Wo sollen sie fahren?"],
    2: ["Jetzt bist du der Lehrer: Du fährst bis zu 50 Sekunden mit W A S D.",
        "Jeder Moment wird ein Beispiel: was die Augen sehen, was du tust.",
        "Erst sortiert die KI diese Situationen, ohne deine Tasten zu sehen.",
        "Dann lernt ein Netz von dir. Autos zeigen, was es schon kann:",
        "Die ersten crashen meist sofort, spätere kommen oft weiter.",
        "Scheitert es an einer Kurve, übst du genau diese Kurve nochmal.",
        "",
        "Tipp: Fahr sauber. Die KI kann auch deine Fehler lernen."],
    3: ["Vier Experimente, jedes dauert 10 bis 30 Sekunden.",
        "Erst tippst du, was passiert. Dann siehst du es.",
        "Danach steht hier, warum es so kam.",
        "",
        "Falsch belohnt: Die Punkte zählen das Falsche.",
        "Auge zu: Ein Sensor fällt aus.",
        "Einseitig geübt: In den Beispielen fehlt etwas.",
        "Auswendig gelernt: Die Strecke ändert sich."],
}
EINFUEHRUNG_FACH = {
    1: "Augen = 5 Abstandssensoren,  Gehirn = neuronales Netz (Eingaben: Abstände, Ausgaben: Lenken und Gas)",
    2: "Sortieren: Clustering (k-Means). Lernen: Netz 5-8-2, Backpropagation und Gradientenabstieg (Adam)",
    3: "Die Netze sind vorher trainiert und werden hier abgespielt.",
}

LEKTION = {
    1: ("Eine KI kann ohne Beispiele lernen.",
        ["Versuch 1 ist reiner Zufall. Alle Autos fliegen raus.",
         "Die besten bekommen Kinder: gemischt und leicht verändert.",
         "So bleibt erhalten, was klappt. Jeder Versuch sind 50 Fahrten.",
         "Das Netz lernt eine Regel: Bei welchem Abstand wohin lenken?",
         "Die hilft oft auch auf fremden Strecken, aber nicht immer."],
        "Fachbegriffe: Neuroevolution (hier NEAT). Wie Reinforcement Learning lernt sie aus Belohnung statt aus Beispielen."),
    2: ("Eine KI kann aus Beispielen lernen.",
        ["In Station 1 lernte sie aus Belohnung, hier aus deiner Fahrt.",
         "Erst rät das Netz. Beim Lernen wird es dir immer ähnlicher.",
         "Fehler, die du immer wiederholst, kann sie mitlernen.",
         "Scheitert sie an einer Stelle, helfen oft Beispiele von dort.",
         "Sortieren allein bringt ihr das Fahren nicht bei."],
        "Fachbegriffe: Clustering (unüberwacht), überwachtes Lernen, Imitationslernen. Eine Stelle nachüben: gezielt Daten sammeln."),
    3: ("Eine KI macht, was sie gelernt hat, nicht was du meinst.",
        ["Falsche Belohnung: Sie sammelt Punkte statt ans Ziel zu kommen.",
         "Fehlende Beispiele: Was sie nie gesehen hat, kann sie oft nicht.",
         "Auswendig gelernt: Ändert sich die Welt, liegt sie daneben.",
         "Von selbst merkt sie das nicht. Darum muss man sie testen."],
        "Fachbegriffe: Reward Hacking, Ablation, Data Bias, Distribution Shift"),
}


# Station 3: vier Experimente (Ablauf und Netze: experimente.py). Erst tippen, dann zusehen, dann die Aufloesung
# (Predict-Observe-Explain, White & Gunstone 1992; "Predict" in PRIMM): Wer vorher eine Vermutung abgibt, schaut genauer
# hin und merkt, wenn die KI ihn ueberrascht. Alle Zahlen in den Texten stehen in docs/messungen.md.
EXPERIMENTE = {
    "kreisen": {
        "knopf": "Falsch belohnt", "satz": "Die Autos bekommen Punkte für jeden gefahrenen Meter.", "frage": "Was lernen sie?",
        "antworten": ["Schnelle Runden fahren", "Im Kreis fahren", "Ganz langsam kriechen"], "richtig": 1,
        "titel": "Sie fahren im Kreis",
        "warum": ["Eine Runde bringt etwa 210 Punkte, dann ist Schluss.",
                  "Kreisen bringt in 15 Sekunden mehr als doppelt so viel.",
                  "Niemand hat ihnen gesagt, dass sie ins Ziel sollen.",
                  "In 30 von 30 Trainings lernten sie das Kreisen."],
        "echt": "In echt: 2016 sollte eine KI ein Bootsrennen gewinnen. Punkte gab es für Ziele auf der Strecke. "
                "Sie fuhr im Kreis, sammelte dieselben Ziele immer wieder und kam nie ins Ziel (OpenAI, CoastRunners).",
        "fach": "Fachbegriffe: Reward Hacking, Specification Gaming"},
    "augen": {
        "knopf": "Auge zu", "satz": "Ein fertiges Auto fährt sauber. Dann halten wir ihm das Auge schräg links zu.",
        "frage": "Was passiert?",
        "antworten": ["Es fährt weiter wie vorher", "Es fährt links von der Straße", "Es fährt rechts von der Straße"], "richtig": 1,
        "titel": "Es fährt zur blinden Seite",
        "warum": ["Das zugehaltene Auge meldet: alles frei. Also lenkt es dorthin.",
                  "Das Netz merkt nicht, dass ein Auge fehlt.",
                  "Ist vorne zu, bremst es vor der Kurve nicht.",
                  "Gleicher Start, gleiches Netz: Es crasht immer an derselben Stelle.",
                  "Dieses Netz ist ausgesucht. Andere kommen ohne manches Auge aus."],
        "echt": "Wozu das gut ist: Man schaltet einen Teil ab und sieht, wofür die KI ihn braucht.",
        "fach": "Fachbegriffe: Ablation, Sensorausfall"},
    "einseitig": {
        "knopf": "Einseitig geübt", "satz": "Rot hat nur Linkskurven geübt. Jetzt kommt die erste Rechtskurve.",
        "frage": "Was macht das Auto?",
        "antworten": ["Es lenkt einfach andersherum", "Es bremst und tastet sich vor", "Es fährt geradeaus oder links raus"], "richtig": 2,
        "titel": "Es fährt raus",
        "warum": ["In seinen Beispielen kam nie eine Rechtskurve vor.",
                  "Dass rechts nur gespiegelt ist, weiß das Netz nicht.",
                  "Grün hat beides geübt, mit gleich vielen Beispielen.",
                  "Von je 30 Netzen schafften die Runde: Rot linksherum 22,",
                  "rechtsherum 0. Grün rechtsherum 23."],
        "echt": "In echt: 2018 erkannten Programme das Geschlecht auf Fotos dunkelhäutiger Frauen bis zu 34,7 % falsch, "
                "bei hellhäutigen Männern höchstens 0,8 % (Gender Shades). Beispiele müssen alle Fälle zeigen.",
        "fach": "Fachbegriff: Data Bias (Verzerrung durch einseitige Daten)"},
    "auswendig": {
        "knopf": "Auswendig gelernt", "satz": "Rot hat keine Augen. Es weiß nur, wo es gerade ist. Nun wird eine Kurve verlegt.",
        "frage": "Was macht Rot?",
        "antworten": ["Es folgt der neuen Straße", "Es fährt dort, wo früher Straße war", "Es bleibt stehen"], "richtig": 1,
        "titel": "Es fährt die alte Straße",
        "warum": ["Rot hat gelernt: An diesem Ort lenke ich so.",
                  "Die neue Straße kann es nicht sehen.",
                  "Grün sieht Abstände. Seine Regel passt auch hier.",
                  "Je 30 Netze: Rot schaffte die alte Strecke 24 mal, die neue nie.",
                  "Grün schaffte beide immer."],
        "echt": "Darum prüft man eine KI immer mit Beispielen, die sie beim Üben nicht gesehen hat.",
        "fach": "Fachbegriffe: Distribution Shift, fehlende Generalisierung"},
}
gesehen = set()   # welche Experimente dieser Besucher schon hatte (start.py leert das im Menue)
TIPP = {}         # letzter Tipp je Experiment


class DekoRennen:
    """Hintergrund fuer das Menue: das Referenz-Netz (augen.REFERENZ) faehrt ein paar Runden auf der aktuellen Strecke."""

    def __init__(self, anzahl=4, abstand=45):
        import augen   # erst hier, damit stationen.py ohne Fenster importierbar bleibt
        genom, config = augen.lade_netz()
        self.netz = neat.nn.FeedForwardNetwork.create(genom, config) if genom else None
        self.autos, self.anzahl, self.abstand, self.bild = [], anzahl, abstand, 0

    def zeichne(self, schleier=165, rechts=False):
        f = train.fenster
        buehne = train.hintergrund.copy()
        if self.netz:
            if len(self.autos) < self.anzahl and self.bild % self.abstand == 0:
                self.autos.append(Auto(train.strecke))
            alt, train.fenster = train.fenster, buehne   # male_auto zeichnet ins Fenster: kurz umlenken
            try:
                for i, a in enumerate(self.autos):
                    train.steuere(a, self.netz)
                    if not a.lebt or a.runde_fertig or a.frames > 1500 or a.strecke is not train.strecke:
                        self.autos[i] = a = Auto(train.strecke)   # neue Runde
                    train.male_auto(a, grafik.ART_FARBEN[i % len(grafik.ART_FARBEN)])
            finally:
                train.fenster = alt
        # Strecke fuellt das ganze Fenster (etwas vergroessert), abgedunkelt, damit die Karten gut lesbar sind
        if rechts:   # Menue: Strecke in Originalgroesse rechtsbuendig (scharf, nicht hochskaliert)
            f.fill(train.HG)
            f.blit(buehne, (f.get_width() - buehne.get_width(), 0))
        else:
            faktor = max(f.get_width() / buehne.get_width(), f.get_height() / buehne.get_height())
            gross = pygame.transform.smoothscale(buehne, (int(buehne.get_width() * faktor),
                                                          int(buehne.get_height() * faktor)))
            f.blit(gross, ((f.get_width() - gross.get_width()) // 2, (f.get_height() - gross.get_height()) // 2))
        self.bild += 1
        dunkel = pygame.Surface(f.get_size(), pygame.SRCALPHA)
        dunkel.fill((10, 10, 16, schleier))
        f.blit(dunkel, (0, 0))


_deko = None


class Knopf:
    def __init__(self, text, taste, wert, rect, gross=False):
        self.text, self.taste, self.wert, self.rect, self.gross = text, taste, wert, pygame.Rect(rect), gross


def _tastenname(taste):
    return {pygame.K_RETURN: "Enter", pygame.K_SPACE: "Leertaste", pygame.K_BACKSPACE: "Rück"}.get(
        taste, pygame.key.name(taste).upper())


def _umbrechen(text, schrift, breite):
    """Text in Zeilen teilen, die hoechstens `breite` Pixel breit sind."""
    zeilen, zeile = [], ""
    for wort in (w for w in text.split(" ") if w):   # nur an normalen Leerzeichen trennen ("56\u00a0%" bleibt zusammen)
        probe = (zeile + " " + wort).strip()
        if schrift.size(probe)[0] > breite and zeile:
            zeilen.append(zeile)
            zeile = wort
        else:
            zeile = probe
    return zeilen + [zeile] if zeile else zeilen


def _warte(zeichne, knoepfe, knoepfe_malen=True):
    """Bildschirm zeigen, bis ein Knopf geklickt oder seine Taste gedrueckt wird. Gibt dessen Wert zurueck."""
    uhr = pygame.time.Clock()
    bild = 0
    while True:
        maus = pygame.mouse.get_pos()
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                pygame.display.toggle_fullscreen()
            elif e.type == pygame.KEYDOWN:
                for k in knoepfe:
                    if e.key == k.taste or (k.taste == pygame.K_RETURN and e.key == pygame.K_KP_ENTER):
                        return k.wert
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for k in knoepfe:
                    if k.rect.collidepoint(e.pos):
                        return k.wert
        zeichne(maus)
        for k in knoepfe if knoepfe_malen else ():
            _male_knopf(k, k.rect.collidepoint(maus))
        if bild < 8:   # sanft einblenden statt hart umschalten
            schwarz = pygame.Surface(train.fenster.get_size(), pygame.SRCALPHA)
            schwarz.fill((0, 0, 0, int(255 * (1 - bild / 8))))
            train.fenster.blit(schwarz, (0, 0))
        bild += 1
        pygame.display.flip()
        uhr.tick(60 if _deko else 30)


def _male_knopf(k, ueber):
    """Knopf: rot (wie auf dem Poster), Taste als Kaestchen vor dem Text. Unter der Maus heller mit goldenem Rand."""
    zurueck = k.taste == pygame.K_BACKSPACE
    grund = (54, 56, 70) if zurueck else train.AKZENT
    if ueber:
        grund = tuple(min(255, int(c * 1.25 + 12)) for c in grund)
    pygame.draw.rect(train.fenster, grund, k.rect, border_radius=10)
    if ueber:
        pygame.draw.rect(train.fenster, GOLD, k.rect, 2, border_radius=10)
    schrift = train.font if k.gross else train.font_klein
    taste = _tastenname(k.taste)
    tb = max(26, train.font_taste.size(taste)[0] + 14)
    breite = tb + 12 + schrift.size(k.text)[0]
    x = k.rect.centerx - breite // 2
    train.taste_kaestchen(taste, x, k.rect.centery - 14)
    schreibe(k.text, (x + tb + 12, k.rect.centery - schrift.get_height() // 2), schrift, TEXT)


TAFEL = 720   # Breite der linken Tafel; rechts davon faehrt das echte Rennen weiter


def _tafel(maus=None):
    """Hintergrund fuer alle Bildschirme ausser dem Spiel: rechts das Rennen, links eine dunkle Tafel."""
    global _deko
    if _deko is None:
        _deko = DekoRennen()
    f = train.fenster
    _deko.zeichne(schleier=40, rechts=True)
    tafel = pygame.Surface((TAFEL, f.get_height()), pygame.SRCALPHA)
    tafel.fill((12, 13, 19, 238))
    f.blit(tafel, (0, 0))
    pygame.draw.rect(f, train.AKZENT, (0, 0, f.get_width(), 6))


def _ausgeglichen(text, schrift, breite):
    """Umbruch mit moeglichst gleich langen Zeilen (kein einzelnes Wort allein in der letzten Zeile):
    die schmalste Breite suchen, bei der es noch genauso viele Zeilen bleiben (wie CSS text-wrap: balance)."""
    zeilen = _umbrechen(text, schrift, breite)
    if len(zeilen) < 2:
        return zeilen
    unten, oben = breite // 2, breite
    while unten < oben:
        mitte = (unten + oben) // 2
        if len(_umbrechen(text, schrift, mitte)) == len(zeilen):
            oben = mitte
        else:
            unten = mitte + 1
    return _umbrechen(text, schrift, oben)


def _absatz(text, x, y, schrift, farbe, breite=TAFEL - 72, abstand=None):
    """Linksbuendiger Absatz mit ausgeglichenem Umbruch. Gibt die y-Position unter dem Absatz zurueck."""
    zeile_h = abstand or schrift.get_height() + 4
    for z in _ausgeglichen(text, schrift, breite):
        schreibe(z, (x, y), schrift, farbe)
        y += zeile_h
    return y


def _kasten(text, y, farbe, rand=None):
    """Hervorgehobener Absatz in einem dunklen Kasten mit farbigem Strich links. Hoehe passt sich dem Text an.
    Gibt die y-Position unter dem Kasten zurueck."""
    breite = TAFEL - 100
    zeilen = len(_ausgeglichen(text, train.font, breite))
    h = 28 + zeilen * 31
    pygame.draw.rect(train.fenster, (36, 38, 50), (32, y + 18, TAFEL - 64, h), border_radius=6)
    pygame.draw.rect(train.fenster, rand or farbe, (32, y + 18, 5, h))
    _absatz(text, 50, y + 32, train.font, farbe, breite=breite, abstand=31)
    return y + 18 + h


def _kopfzeile(titel, nummer=None):
    """Oben links der Titel; mit Nummer der Station im roten Feld wie in der Liste im Menue."""
    x = 32
    if nummer:
        pygame.draw.rect(train.fenster, train.AKZENT, (32, 34, 64, 80), border_radius=6)
        ziffer = train.font_gross.render(str(nummer), True, TEXT)
        train.fenster.blit(ziffer, ziffer.get_rect(center=(64, 74)))
        x = 116
    schreibe(titel.upper(), (x, 44), train.font_gross, TEXT)


def menue():
    """Startbildschirm: links die drei Stationen als Liste (wie die Zeitentafel bei einem Rennen), rechts fahren
    echte Autos mit einem gelernten Netz. Gibt 1, 2 oder 3 zurueck."""
    breite = TAFEL
    zeilen_h, abstand, y0 = 140, 14, 178
    reihen = {n: pygame.Rect(32, y0 + (n - 1) * (zeilen_h + abstand), breite - 64, zeilen_h) for n in STATIONEN}
    knoepfe = [Knopf("", pygame.K_1 + n - 1, n, r) for n, r in reihen.items()]

    global _deko
    if _deko is None:
        _deko = DekoRennen()

    def zeichne(maus):
        f = train.fenster
        _tafel()
        schreibe("WIE LERNT EINE KI?", (32, 34), train.font_titelseite, TEXT)
        schreibe("Zwei Wege, wie eine KI lernt, und was dabei schiefgehen kann.", (34, 124), train.font, GRAU)
        for n, r in reihen.items():
            m = STATIONEN[n]
            ueber = r.collidepoint(maus)
            pygame.draw.rect(f, (36, 38, 50) if ueber else (24, 26, 35), r, border_radius=6)
            pygame.draw.rect(f, train.AKZENT, (r.x, r.y, 64, r.h), border_top_left_radius=6, border_bottom_left_radius=6)
            ziffer = train.font_gross.render(str(n), True, TEXT)
            f.blit(ziffer, ziffer.get_rect(center=(r.x + 32, r.centery)))
            if ueber:
                pygame.draw.rect(f, GOLD, r, 2, border_radius=6)
            x = r.x + 86
            schreibe(m["titel"].upper(), (x, r.y + 12), train.font_hud, GOLD if ueber else TEXT)
            for i, z in enumerate(_ausgeglichen(" ".join(m["kurz"]), train.font, r.right - x - 24)[:2]):
                schreibe(z, (x, r.y + 50 + i * 28), train.font, (214, 216, 226))
            schreibe(m["fach"], (x, r.y + 110), train.font_klein, FACH)
        hinweis = "Live: Diese Autos lenkt ein Netz, das fahren gelernt hat."
        b = train.font_klein.size(hinweis)[0] + 28
        x = f.get_width() - b - 24
        etikett = pygame.Surface((b, 34), pygame.SRCALPHA)
        etikett.fill((12, 13, 19, 220))
        f.blit(etikett, (x, 646))
        pygame.draw.circle(f, train.AKZENT, (x + 14, 663), 5)
        schreibe(hinweis, (x + 26, 653), train.font_klein, TEXT)
        train.leiste([("1 2 3", "Station wählen"), ("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    return _warte(zeichne, knoepfe, knoepfe_malen=False)


def einfuehrung(station, hat_strecke, hat_kamera):
    """Erklaerung der Station und Auswahl, wie es weitergeht. Gibt zurueck:
    "malen", "backup", "scan", "weiter" (letzte Strecke), ein Experiment (Station 3) oder "menue"."""
    if station == 3:
        wahl = [(e["knopf"] + (" (gesehen)" if art in gesehen else ""), pygame.K_1 + i, art)
                for i, (art, e) in enumerate(EXPERIMENTE.items())]
    else:
        wahl = [("Strecke malen", pygame.K_m, "malen"), ("Fertige Strecke", pygame.K_b, "backup")]
        if hat_kamera:
            wahl.append(("Papier scannen", pygame.K_SPACE, "scan"))
        if hat_strecke:
            wahl.insert(0, ("Letzte Strecke", pygame.K_RETURN, "weiter"))
    kb, kh = (TAFEL - 64 - 14) // 2, 56
    knoepfe = [Knopf(t, k, w, (32 + (i % 2) * (kb + 14), 500 + (i // 2) * (kh + 12), kb, kh), gross=True)
               for i, (t, k, w) in enumerate(wahl)]
    knoepfe.append(Knopf("Zurück", pygame.K_BACKSPACE, "menue", (32, 642, 170, 44)))

    def zeichne(maus):
        _tafel()
        _kopfzeile(STATIONEN[station]["titel"], station)
        y = 162
        for z in EINFUEHRUNG[station]:
            if not z:
                y += 14
                continue
            y = _absatz(z, 34, y, train.font, GOLD if z.endswith("?") else TEXT, abstand=27) + 10
        _absatz(EINFUEHRUNG_FACH[station], 34, max(y + 8, 440), train.font_klein, FACH)
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    return _warte(zeichne, knoepfe)


def tipp(art):
    """Vor dem Zusehen: Besucher tippt, was passieren wird. Gibt "weiter" oder "menue" (zurueck) zurueck."""
    e = EXPERIMENTE[art]
    knoepfe = [Knopf(t, pygame.K_1 + i, i, (32, 310 + i * 68, TAFEL - 64, 56), gross=True)
               for i, t in enumerate(e["antworten"])]
    knoepfe.append(Knopf("Zurück", pygame.K_BACKSPACE, "menue", (32, 642, 170, 44)))

    def zeichne(maus):
        _tafel()
        _kopfzeile("Was glaubst du?", 3)
        y = _absatz(e["satz"], 34, 166, train.font, TEXT)
        _absatz(e["frage"], 34, y + 10, train.font_hud, GOLD)
        _absatz("Falsch tippen ist okay. Gleich siehst du es.", 34, 524, train.font_klein, GRAU)
        train.leiste([("1 2 3", "tippen"), ("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    wahl = _warte(zeichne, knoepfe)
    if wahl == "menue":
        return "menue"
    TIPP[art] = wahl
    return "weiter"


def aufloesung(art):
    """Nach dem Zusehen: Was war los, und warum? Gibt das naechste Experiment, "nochmal", "selbst", "intro" (Auswahl)
    oder "lektion" (alle gesehen) zurueck."""
    e = EXPERIMENTE[art]
    gesehen.add(art)
    offen = [a for a in EXPERIMENTE if a not in gesehen]
    knoepfe = [Knopf(f"Weiter: {EXPERIMENTE[offen[0]]['knopf']}" if offen else "Was habe ich gelernt?", pygame.K_RETURN,
                     offen[0] if offen else "lektion", (32, 586, 380, 50), gross=True),
               Knopf("Nochmal ansehen", pygame.K_r, "nochmal", (426, 586, 262, 50)),
               Knopf("Auswahl", pygame.K_BACKSPACE, "intro", (32, 646, 170, 40))]
    if art == "augen":
        knoepfe.append(Knopf("Selbst Augen zuhalten", pygame.K_g, "selbst", (426, 646, 262, 40)))
    richtig = TIPP.get(art) == e["richtig"]

    def zeichne(maus):
        _tafel()
        _kopfzeile(e["titel"], 3)
        y = 134
        if art in TIPP:
            schreibe(f"Dein Tipp „{e['antworten'][TIPP[art]]}“ " + ("stimmt!" if richtig else "stimmt nicht."), (34, y),
                     train.font, train.GRUEN if richtig else GOLD)
        y += 42
        for z in e["warum"]:
            y = _absatz(z, 34, y, train.font, TEXT, abstand=27) + 9
        y = _kasten(e["echt"], y - 6, TEXT, rand=GOLD)
        _absatz(e["fach"], 34, y + 12, train.font_klein, FACH)
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    return _warte(zeichne, knoepfe)


def _prozent(x):
    return f"{x * 100:.0f}\u00a0%"   # geschuetztes Leerzeichen: Zahl und % bleiben in einer Zeile


def dein_ergebnis(station):
    """Ein Satz mit den echten Zahlen dieses Besuchers (oder None). So ist die Lektion nicht fuer alle gleich."""
    if station == 1 and train.verlauf:
        versuche = len(train.verlauf)
        zeiten = [(i + 1, z) for i, z in enumerate(train.rundenzeiten) if z is not None]
        if not zeiten:
            return (f"Deine Autos: {versuche} Versuche, noch keine ganze Runde (bestes Auto {_prozent(max(train.verlauf))}). "
                    "Auf unserer Teststrecke klappte die erste Runde meist nach 6 bis 21 Versuchen.")
        rekord = min(z for _, z in zeiten)
        return (f"Deine Autos: erste ganze Runde in Versuch {zeiten[0][0]}, nach {versuche} Versuchen "
                f"Rekord {train.zahl(rekord)} s.")
    if station == 2:
        import beispiele
        erg = beispiele.ZULETZT["ergebnisse"]
        if erg:
            if len(erg) == 1:
                return f"Deine KI kam mit {beispiele.ZULETZT['beispiele']} Beispielen {_prozent(erg[0])} weit."
            return (f"Deine KI kam nach jedem Lernen so weit: {', '.join(_prozent(e) for e in erg)}. "
                    "Dazwischen hast du eine Stelle geübt.")
    return None


def lektion(station):
    """Ende einer Station: "Das hast du gelernt" in einem Satz, dann zurueck ins Menue."""
    satz, zeilen, fach = LEKTION[station]
    knoepfe = [Knopf("Zum Menü", pygame.K_RETURN, "menue", (32, 600, 280, 56), gross=True)]

    def zeichne(maus):
        _tafel()
        _kopfzeile("Das hast du gelernt", station)
        y = _absatz(satz, 34, 160, train.font_hud, GOLD, abstand=34) + 12
        for z in zeilen:
            y = _absatz(z, 34, y, train.font, TEXT, abstand=27) + 10
        y = _absatz(fach, 34, y + 10, train.font_klein, FACH)
        if ergebnis:
            y = _kasten(ergebnis, y, TEXT, rand=GOLD)
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    ergebnis = dein_ergebnis(station)
    return _warte(zeichne, knoepfe)
