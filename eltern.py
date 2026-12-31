"""Station 1: zeigen, wie sich das Gehirn entwickelt. Zwischen zwei Versuchen erscheint das beste Kind mit seinen beiden
Eltern: was wurde gemischt, was hat sich geaendert, und wie weit kam wer. Alles kommt aus dem laufenden Training
(neat merkt sich die Eltern in population.reproduction.ancestors), nichts ist nachgestellt.
"""
import copy

import pygame

import stationen
import train
from train import schreibe, GOLD, TEXT, GRAU

AB = 0.05      # ab dieser Aenderung eines Gewichts zeigen wir die Verbindung als geaendert


def merke(genomes, autos):
    """Gehirne dieses Versuchs mit ihrer Strecke merken: Sie sind die Eltern des naechsten."""
    return {gid: (copy.deepcopy(g), a.anteil(), g.fitness) for (gid, g), a in zip(genomes, autos)}


def bestes_kind(genomes, autos, vorige, vorfahren):
    """(Kind, Strecke, Vater, Mutter) des besten neuen Kindes, oder None. vorige: merke() des letzten Versuchs,
    vorfahren: {Kind: (Eltern-Nummern)} aus neat. Unveraendert uebernommene Gehirne sind keine neuen Kinder."""
    kinder = [(g.fitness, a.anteil(), gid, g) for (gid, g), a in zip(genomes, autos)
              if gid not in vorige and all(e in vorige for e in vorfahren.get(gid, (None,)))]
    if not kinder:
        return None
    _, anteil, gid, kind = max(kinder, key=lambda k: k[:3])
    a, b = sorted((vorige[e] for e in vorfahren[gid]), key=lambda x: -x[2])   # das bessere Elternteil zuerst
    return kind, anteil, a, b


def aenderungen(kind, elter):
    """Was ist beim Kind anders als beim besseren Elternteil? {Verbindung: "neu" | "weg" | "staerker" | "schwaecher" |
    "gedreht"}."""
    def an(g):
        return {k: c.weight for k, c in g.connections.items() if c.enabled}
    neu, alt, wie = an(kind), an(elter), {}
    for k, w in neu.items():
        if k not in alt:
            wie[k] = "neu"
        elif abs(w - alt[k]) >= AB:
            wie[k] = "gedreht" if w * alt[k] < 0 else ("staerker" if abs(w) > abs(alt[k]) else "schwaecher")
    wie.update({k: "weg" for k in alt if k not in neu})
    return wie


def _knoten(genom, x, y, b, h):
    """Wo welcher Knoten liegt: Augen links (-1..-5), Lenken (0) und Gas (1) rechts, neue Knoten in der Mitte."""
    augen = len(train.auto_werte["winkel"]) if train.auto_werte else 5
    ort = {-1 - i: (x + 8, y + 8 + i * (h - 16) / (augen - 1)) for i in range(augen)}
    ort[1], ort[0] = (x + b - 8, y + h * 0.3), (x + b - 8, y + h * 0.7)   # Gas oben, wie im Streifen rechts
    mitte = sorted(n for n in genom.nodes if n > 1)
    for i, n in enumerate(mitte):
        ort[n] = (x + b / 2, y + h * (i + 1) / (len(mitte) + 1))
    return ort


def _gehirn(genom, x, y, b, h, geaendert=None, namen=False):
    ort = _knoten(genom, x, y, b, h)
    for k, c in genom.connections.items():
        if not c.enabled or k[0] not in ort or k[1] not in ort:
            continue
        farbe = train.POSITIV if c.weight > 0 else train.NEGATIV
        dick = 1 + min(6, int(abs(c.weight) * 5))
        if geaendert and k in geaendert:
            pygame.draw.line(train.fenster, (235, 235, 240), ort[k[0]], ort[k[1]], dick + 3)
        pygame.draw.line(train.fenster, farbe, ort[k[0]], ort[k[1]], dick)
    for n, p in ort.items():
        pygame.draw.circle(train.fenster, train.STRAHL if n < 0 else GOLD if n < 2 else TEXT, (int(p[0]), int(p[1])), 7)
    if namen:
        for i, n in enumerate(train.augen_namen(sum(k < 0 for k in ort))):
            train.schreibe_rechts(n, x - 6, ort[-1 - i][1] - 10, train.font_klein, TEXT)
        schreibe("Lenken", (x + b + 6, ort[0][1] - 10), train.font_klein, TEXT)
        schreibe("Gas", (x + b + 6, ort[1][1] - 10), train.font_klein, TEXT)


def _worte(kind, elter, wie):
    """Die zwei groessten Aenderungen in Worten."""
    namen = train.augen_namen(len(train.auto_werte["winkel"]) if train.auto_werte else 5)
    def gewicht(g, k):
        c = g.connections.get(k)
        return c.weight if c and c.enabled else 0.0
    liste = sorted(wie, key=lambda k: -abs(gewicht(kind, k) - gewicht(elter, k)))
    text = []
    for k in liste[:2]:
        von = namen[-k[0] - 1] if k[0] < 0 else "neue Zwischenstelle"
        nach = {0: "Lenken", 1: "Gas"}.get(k[1], "neue Zwischenstelle")
        was = {"neu": "neue Verbindung", "weg": "abgeschaltet", "staerker": "stärker", "schwaecher": "schwächer",
               "gedreht": "wirkt jetzt andersherum"}[wie[k]]
        text.append(f"{von} zu {nach} {was}")
    return text


def zeige(kind, anteil, vater, mutter, versuch):
    """Das Standbild ueber der Strecke. Bleibt, bis jemand die Leertaste (oder Enter, Z, Maus) drueckt."""
    hinten = train.fenster.copy()
    breite, hoehe = train.strecke.breite, train.strecke.hoehe
    wie = aenderungen(kind, vater[0])
    schleier = pygame.Surface((breite, hoehe), pygame.SRCALPHA)
    schleier.fill((10, 10, 16, 232))

    def bild():
        train.fenster.blit(hinten, (0, 0))
        train.fenster.blit(schleier, (0, 0))
        schreibe(f"SO ENTSTEHT EIN NEUES GEHIRN (VERSUCH {versuch})", (40, 20), train.font_hud, GOLD)
        gleich = vater[0] is mutter[0] or vater[0].key == mutter[0].key
        for x, name, (genom, weit, _) in ([(390, "Ein Elternteil", vater)] if gleich else
                                          [(150, "Elternteil A", vater), (630, "Elternteil B", mutter)]):
            schreibe(f"{name}: kam {weit * 100:.0f} % weit", (x - 20, 70), train.font, TEXT)
            _gehirn(genom, x, 108, 220, 130)
        schreibe("Kopie, zufällig verändert" if gleich else "gemischt und zufällig verändert", (375, 252), train.font, GRAU)
        schreibe(f"Kind: kam {anteil * 100:.0f} % weit", (400, 290), train.font_hud,
                 train.GRUEN if anteil > vater[1] + 0.005 else TEXT)
        _gehirn(kind, 330, 334, 340, 200, wie, namen=True)
        neu, aus = sum(v != "weg" for v in wie.values()), sum(v == "weg" for v in wie.values())
        erster = "diesem Elternteil" if gleich else "Elternteil A"
        train.schreibe_mittig(f"Weiß umrandet: {neu} deutlich anders als bei {erster}" + (f", {aus} weg" if aus else "")
                              if wie else f"Kaum anders als bei {erster}",
                              500, 540, train.font_klein, TEXT)
        worte = _worte(kind, vater[0], wie)
        if worte:
            train.schreibe_mittig("z. B. " + "; ".join(worte), 500, 562, train.font_klein, GRAU)
        schreibe("Mischung und Änderungen sind Zufall. Kein Auto versteht, warum es crasht.", (40, 596), train.font, TEXT)
        schreibe("Wer zufällig besser lenkt, kommt weiter und bekommt wieder Kinder.", (40, 626), train.font, TEXT)
        schreibe("Blau = plus (rechts, mehr Gas), Orange = minus (links, weniger Gas), dick = stark", (40, 664), train.font_klein, GRAU)
        train.leiste([("Leertaste", "weiter"), ("F", "Vollbild"), ("N", "Menü")], legende=False)
        pygame.display.flip()
        train.verarbeite_tasten()
        train.uhr.tick(train.FPS)

    train.weiter_taste, train.sprung = False, False
    train.klicks.clear()
    anfang = pygame.time.get_ticks()
    # ohne Besucher nicht ewig stehen bleiben: nach derselben Zeit wie der Leerlauf geht es weiter
    while not (train.weiter_taste or train.sprung or train.klicks) and pygame.time.get_ticks() - anfang < stationen.LEERLAUF * 1000:
        bild()
    train.klicks.clear()
    train.sprung, train._sprung_bis = False, None   # Z heisst hier nur "weiter", nicht das Training ueberspringen
