# 100 Strecken in vier Stufen

Stand 31.12.2026. Plan: [studiendesign.md](studiendesign.md). Je 25 erzeugte Strecken (`studie4/`), Straßenbreite normal, je 10 Zufallsstarts, Grenze 40 Versuche, 50 Autos je Versuch. Hypothese vorher: Je höher die Stufe, desto später die erste Runde. "Ohne Lernen": in jedem Versuch 50 neue Netze mit den Anfangsgewichten von NEAT.

| Stufe | Wechsel links/rechts | engster Radius | Länge (Median) |
|---|---|---|---|
| leicht | 0 bis 0 | 78 bis 154 px | 1728 px |
| mittel | 2 bis 4 | 60 bis 72 px | 1858 px |
| schwer | 6 bis 8 | 50 bis 59 px | 1867 px |
| sehr schwer | 10 bis 12 | 37 bis 47 px | 1894 px |

## Ergebnis

Erst je Strecke der Median über 10 Läufe, dann der Median über 25 Strecken.

| Stufe | NEAT: Versuch | NEAT: gelöst | NEAT: in Versuch 1 | ohne Lernen: Versuch | ohne Lernen: gelöst | ohne Lernen: in Versuch 1 |
|---|---|---|---|---|---|---|
| leicht | 1 | 100 % | 82 % | 1 | 100 % | 83 % |
| mittel | 3 | 100 % | 12 % | 15,5 | 74 % | 14 % |
| schwer | 4 | 100 % | 2 % | über 40 | 37 % | 3 % |
| sehr schwer | 6 | 100 % | 1 % | über 40 | 6 % | 0 % |

![Versuch der ersten Runde je Stufe](studie4.png)

- Die Hypothese passt: Der Median steigt mit jeder Stufe.
- Leichte Strecken zeigen kein Lernen: Meist klappt schon Versuch 1, mit und ohne NEAT.
- Ab "mittel" macht das Lernen den Unterschied.

## Grenzen

- Die Stufengrenzen sind selbst gesetzt. Radius, Wechsel und Länge ändern sich zusammen; welcher Teil wirkt, trennt die Messung nicht.
- Erzeugte Strecken: Wellen um eine Ellipse. Gemalte Strecken sind eine eigene Gruppe und fehlen noch.
- "Ohne Lernen" nutzt die kleinen Anfangsgewichte von NEAT. Größere Zufallsgewichte sind nicht getestet.

## Vergleich mit gleich viel Fahrzeit (`messung_gleich.py`, `messdaten/gleich.csv`)

3 Strecken, 5 simulierte Fahrweisen, je 4 Läufe. Beim Netz zählt die Fahrt des Fahrers, bei NEAT die Zeit aller Autos zusammen. Gleiche Fahrzeit ist nicht gleiche Information: Das Netz sieht zu jedem Bild die richtige Taste, NEAT je Auto nur Punkte.

| Fahrzeit | Runde geübt: NEAT | Netz | Runde fremd: NEAT | Netz | Rundenzeit geübt: NEAT | Netz |
|---|---|---|---|---|---|---|
| 30 s | 0 von 60 | 59 von 60 | 1 von 360 | 311 von 360 | keine | 13,6 s |
| 2 min | 2 von 60 | 59 von 60 | 45 von 360 | 318 von 360 | 18,1 s | 13,7 s |
| 5 min | 15 von 60 | 59 von 60 | 122 von 360 | 323 von 360 | 15,1 s | 13,7 s |
| 10 min | 35 von 60 | 59 von 60 | 179 von 360 | 326 von 360 | 14,9 s | 13,6 s |
| 30 min | 55 von 60 | 59 von 60 | 234 von 360 | 321 von 360 | 11,7 s | 13,7 s |
| 60 min | 57 von 60 | 59 von 60 | 222 von 360 | 323 von 360 | 8,2 s | 13,6 s |

- Das Netz braucht wenig Fahrzeit und wird durch mehr kaum besser.
- NEAT braucht viel Fahrzeit. Nach 60 min ist es auf 2 von 3 Strecken schneller, auf der gescannten Papierstrecke langsamer (32,0 gegen 24,4 s).
- Rundenzeit: Median nur der geschafften Runden, alle 3 Strecken zusammen.
