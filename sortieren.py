"""Clustering (k-Means): Die KI sortiert deine Beispiele in Gruppen, ohne deine Tasten zu sehen.
Gegenstueck zu beispiele.lerne: dort bekommt das Netz zu jeder Lage die richtige Antwort (ueberwachtes Lernen),
hier nur die Lagen selbst (unueberwachtes Lernen). Es gibt keine "richtige" Gruppierung zum Abgleichen;
wie viele Gruppen es gibt (K) und wie man sie nennt, entscheidet der Mensch.

k-Means (Lloyd 1982, Start nach Arthur & Vassilvitskii 2007): 1. Mittelpunkte waehlen, 2. jedes Beispiel
zum naechsten Mittelpunkt, 3. Mittelpunkte in die Mitte ihrer Gruppe, 2 und 3 wiederholen bis nichts mehr wandert.
Nur numpy, wie das Netz in beispiele.py.
"""
import numpy as np
import pygame

import grafik
import train
from train import schreibe, GOLD, TEXT, GRAU

K = 3                  # Anzahl Gruppen: unsere Wahl. Welche Gruppen entstehen, haengt von Strecke und Fahrt ab.
STARTS = 5             # k-Means kann in einer schlechten Gruppierung enden: mehrmals starten, die engste behalten
MAX_SCHRITTE = 40
UNTERSCHIED = 0.25     # so weit muessen die mittleren Lenkwerte der Gruppen auseinanderliegen (Skala -1..1), damit der Text "du drueckst je Gruppe anders" stimmt
FARBEN = grafik.ART_FARBEN[:K]


def kmeans(X, k=K, samen=0, max_schritte=MAX_SCHRITTE):
    """Ein Lauf. Gibt (Mittelpunkte, Gruppennummer je Beispiel, Verlauf) zurueck, Verlauf = [(Mittelpunkte, Gruppen)]
    nach jedem Schritt (fuer die Animation)."""
    X = np.asarray(X, float)
    zufall = np.random.default_rng(samen)
    mitte = [X[zufall.integers(len(X))]]
    for _ in range(k - 1):   # k-means++: neue Mittelpunkte moeglichst weit von den bisherigen
        abstand = np.min([((X - m) ** 2).sum(1) for m in mitte], axis=0)
        if abstand.sum() == 0:
            mitte.append(X[zufall.integers(len(X))])
        else:
            mitte.append(X[zufall.choice(len(X), p=abstand / abstand.sum())])
    mitte = np.array(mitte)
    verlauf = []
    gruppe = ((X[:, None] - mitte[None]) ** 2).sum(2).argmin(1)
    verlauf.append((mitte.copy(), gruppe))
    for _ in range(max_schritte):
        neu = np.array([X[gruppe == j].mean(0) if (gruppe == j).any() else mitte[j] for j in range(k)])
        gruppe = ((X[:, None] - neu[None]) ** 2).sum(2).argmin(1)
        verlauf.append((neu.copy(), gruppe))
        if np.allclose(neu, mitte):
            break
        mitte = neu
    return mitte, gruppe, verlauf


def bestes_kmeans(X, k=K, starts=STARTS):
    """Mehrere Starts, behalten wird der mit der kleinsten Summe quadratischer Abstaende zu den Mittelpunkten."""
    X = np.asarray(X, float)
    beste = None
    for s in range(starts):
        mitte, gruppe, verlauf = kmeans(X, k, samen=s)
        summe = float(((X - mitte[gruppe]) ** 2).sum())
        if beste is None or summe < beste[0]:
            beste = (summe, mitte, gruppe, verlauf)
    return beste[1], beste[2], beste[3]


SEITE = 0.25   # so viel mehr Platz rechts als links (oder umgekehrt) heisst: Platz-Gruppe, sonst "vorne"


def _seite(m):
    """Mehr Platz rechts (+1), links (-1) oder keins von beidem (0)? Aus dem Mittelpunkt einer Gruppe."""
    unterschied = (m[3] - m[1]) + 0.5 * (m[4] - m[0])
    return 1 if unterschied > SEITE else (-1 if unterschied < -SEITE else 0)


def ordne(mitte, gruppe, verlauf):
    """Gruppen immer gleich nummerieren (zuerst Platz links, dann vorne wenig, vorne viel, zuletzt Platz rechts), damit
    die Farben bei jeder Fahrt gleich liegen. Das ist nur Sortierung zur Anzeige; die Gruppen selbst hat k-Means gefunden."""
    reihenfolge = np.lexsort((mitte[:, 2], [_seite(m) for m in mitte]))   # erst nach Seite, dann nach Platz vorne
    rang = np.empty(len(mitte), int)
    rang[reihenfolge] = np.arange(len(mitte))
    neu_mitte = mitte[reihenfolge]
    return neu_mitte, rang[gruppe], [(m[reihenfolge], rang[g]) for m, g in verlauf]


def gruppenname(m, mittel):
    """Beschreibung aus dem Mittelpunkt einer Gruppe. Den Namen vergeben wir, nicht die KI. mittel = Mittelwert aller
    Lagen: "viel Platz vorne" heisst mehr als im Durchschnitt."""
    seite = _seite(m)
    if seite:
        return "Mehr Platz " + ("rechts" if seite > 0 else "links")
    return "Vorne viel Platz" if m[2] >= mittel[2] else "Vorne wenig Platz"


def auswerten(X, Y, mitte, gruppe):
    """Pro Gruppe: Anteil der Beispiele und was du im Schnitt gedrueckt hast (Lenken -1..1). Fuer die Anzeige."""
    Y = np.asarray(Y, float)
    return [{"anteil": float((gruppe == j).mean()),
             "lenken": float(Y[gruppe == j, 0].mean()) if (gruppe == j).any() else 0.0}
            for j in range(len(mitte))]


def _punkte(orte, gruppe):
    f = train.fenster
    for (x, y), g in zip(orte, gruppe):
        pygame.draw.circle(f, FARBEN[g], (int(x), int(y)), 3)


def zeige(X, Y, orte):
    """Schritt 2: k-Means laeuft sichtbar. Danach Enter oder Klick = weiter zum Lernen mit Tasten."""
    from beispiele import neue_tasten, streifen, titel_kasten, zeichne_strecke, zeilen_unten, zeichne_knopf, FERTIG_KNOPF
    Xa = np.asarray(X, float)
    mitte, gruppe, verlauf = ordne(*bestes_kmeans(Xa))
    stand = auswerten(Xa, Y, mitte, gruppe)
    train.klicks.clear()
    schritt, bild = 0, 0
    while True:
        tasten = neue_tasten()
        geklickt = any(FERTIG_KNOPF.move(train.strecke.breite, 0).collidepoint(p) for p in train.klicks)
        train.klicks.clear()
        fertig = schritt >= len(verlauf) - 1
        if fertig and (pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten or geklickt):
            return
        if not fertig and bild % 14 == 13:   # ca. 4 Schritte pro Sekunde
            schritt += 1
        bild += 1
        m_jetzt, g_jetzt = verlauf[schritt]
        zeichne_strecke([])
        _punkte(orte, g_jetzt)
        titel_kasten("Die KI sortiert deine Fahrt", f"{len(Xa)} Punkte: jeder ist ein Moment deiner Fahrt")
        x0, b = streifen("Sortieren", f"Schritt 2 von 5: Runde {schritt} von {len(verlauf) - 1}" if not fertig
                         else "Schritt 2 von 5: Fertig sortiert")
        for j in range(K):
            y0 = 92 + j * 116
            train.karte(x0, y0, b, 108)
            pygame.draw.circle(train.fenster, FARBEN[j], (x0 + 24, y0 + 22), 9)
            anteil = float((g_jetzt == j).mean())
            schreibe(gruppenname(m_jetzt[j], Xa.mean(0)), (x0 + 42, y0 + 8), train.font, TEXT)
            schreibe(f"{anteil * 100:.0f} % deiner Fahrt", (x0 + 16, y0 + 34), train.font_klein, (205, 207, 220))
            schreibe("Augen", (x0 + 16, y0 + 52), train.font_klein, GRAU)
            for i in range(5):   # so sehen die 5 Augen im Schnitt in dieser Gruppe
                pygame.draw.rect(train.fenster, train.KANTE, (x0 + 16 + i * 30, y0 + 72, 22, 30), border_radius=4)
                h = int(30 * float(m_jetzt[j][i]))
                pygame.draw.rect(train.fenster, train.STRAHL, (x0 + 16 + i * 30, y0 + 102 - h, 22, h), border_radius=4)
            if fertig:   # erst am Ende zeigen, was du in dieser Gruppe gedrueckt hast
                zeile_x = x0 + 184
                schreibe("Du hast gelenkt", (zeile_x, y0 + 52), train.font_klein, GRAU)
                pygame.draw.line(train.fenster, GRAU, (zeile_x, y0 + 80), (zeile_x + 140, y0 + 80), 2)
                pygame.draw.line(train.fenster, GRAU, (zeile_x + 70, y0 + 74), (zeile_x + 70, y0 + 86), 1)
                schreibe("links", (zeile_x, y0 + 87), train.font_klein, GRAU)
                train.schreibe_rechts("rechts", zeile_x + 140, y0 + 87, train.font_klein, GRAU)
                pygame.draw.circle(train.fenster, GOLD, (int(zeile_x + 70 + 66 * stand[j]["lenken"]), y0 + 80), 7)
        if fertig:
            zeichne_knopf("Weiter: KI lernen lassen", "jetzt mit deinen Tasten")
            lenken = [z["lenken"] for z in stand]
            if max(lenken) - min(lenken) >= UNTERSCHIED:
                zeilen_unten(["Wozu das Sortieren?", "Zum Vergleich: Ohne Antworten findet die",
                              "KI nur Gruppen ähnlicher Lagen. Fahren", "lernt sie erst mit deinen Tasten."])
            else:   # z. B. wer kaum lenkt: ehrlich sagen, dass die Gruppen hier nichts mit den Tasten zu tun haben
                zeilen_unten(["Wozu das Sortieren?", "Zum Vergleich: Ohne Antworten sortiert die",
                              "KI nur nach den Augen. Bei dir passen die", "Gruppen kaum zu deinen Tasten."])
        else:
            zeilen_unten(["So sortiert die KI (k-Means):", "1. Jeder Moment kommt zur ähnlichsten Gruppe.",
                          "2. Jede Gruppe wird neu gemittelt.", "Bis sich nichts mehr ändert."])
        train.leiste([("Enter", "weiter") if fertig else ("", ""), ("N", "Menü"), ("Esc", "Ende")] if fertig
                     else [("N", "Menü"), ("Esc", "Ende")])
        pygame.display.flip()
        train.uhr.tick(train.FPS)
