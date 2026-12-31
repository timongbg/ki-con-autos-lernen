# Studie: In welchem Versuch schafft NEAT die erste Runde?

Stand 31.12.2026. 30 zufällig erzeugte Strecken (`studie/zufall_*`), normale Breite, je 10 Zufallsstarts, Grenze 40 Versuche. Ein Versuch sind 50 Autos.

| Messung | Median | schon in Versuch 1 | nie bis 40 |
|---|---|---|---|
| Zufallsstarts 0 bis 9 auf jeder Strecke (`messdaten/studie.csv`) | 3 | 59 von 300 (20 %) | 0 |
| Gegenprobe: jede Strecke mit eigenen Zufallsstarts (`messdaten/studie_seeds.csv`) | 3 | 73 von 300 (24 %) | 0 |

In der ersten Messung starten alle Strecken mit denselben zehn Anfangsnetzen. Ein einziger Start (1) liefert 29 der 59 Treffer in Versuch 1. Deshalb die Gegenprobe. Für Aussagen über "Versuch 1" gilt sie. Ohne Richtungswechsel klappte Versuch 1 in 56 von 80 Läufen, mit Wechseln in 17 von 220. Die 24 % gelten nur für diese Mischung von Strecken.

## Was macht eine Strecke schwer?

Drei Kennwerte, nicht vorab registriert. Spearman-Rangkorrelation mit dem Median je Strecke (30 Strecken), in Klammern der 95-%-Bereich (Bootstrap über die Strecken).

| Kennwert | Messung 1 | Gegenprobe |
|---|---|---|
| Radius der engsten Kurve | -0,75 (-0,88 bis -0,51) | -0,62 (-0,82 bis -0,31) |
| Zahl der Richtungswechsel | +0,75 (+0,49 bis +0,90) | +0,61 (+0,25 bis +0,82) |
| Länge | +0,42 (+0,03 bis +0,74) | +0,42 (-0,01 bis +0,75) |

![Kennwerte gegen Versuch der ersten Runde (Gegenprobe)](studie.png)

- Strecken ohne Wechsel zwischen links und rechts sind leichter: Die 8 solchen Strecken brauchten im Median 1 bis 2 Versuche.
- Darüber hinaus ist das Bild uneinheitlich. Unter den 22 Strecken mit mindestens 2 Wechseln liegt rho in der Gegenprobe bei -0,05 (Wechsel) und -0,17 (Radius), in Messung 1 bei +0,36 und -0,45 (der Bereich für den Radius schließt dort null aus, in der Gegenprobe nicht).
- Der Radius ist über 80 px Weg gemittelt.
- Die Länge ist unsicher: Der Bereich reicht in der Gegenprobe bis null. Mit Korrektur für drei Vergleiche ist sie nicht gesichert.
- Radius und Wechsel hängen selbst zusammen (-0,73). Welcher von beiden wirkt, trennt diese Messung nicht.

## Was an der Teststrecke anders ist

| | Teststrecke (`track2`) | 30 Zufallsstrecken |
|---|---|---|
| engste Kurve (Radius) | 38 px | 59 bis 123 px |
| Richtungswechsel | 14 | 0 bis 6 |
| Länge | 2199 px | 1724 bis 1954 px |
| Median erste Runde | 8 (30 neue Starts) | 3 |

Die Teststrecke liegt in allen drei Kennwerten außerhalb der 30 erzeugten Strecken. Im Poster steht Median 9 aus der früheren Messung mit anderen Starts.

## Grenzen

- Die Zufallsstrecken sind glatte Wellen um eine Ellipse. Über gemalte Strecken sagen sie nichts.
- Zusammenhang ist keine Ursache.
- Gemalte Strecken (`hand_*`) sind noch nicht gemessen. Sie werden getrennt ausgewertet, mit denselben Kennwerten.

## Nachmachen

    python studie.py messen
    python studie_auswertung.py pruefen
    python studie_auswertung.py teststrecke
    python studie_auswertung.py      # braucht matplotlib
