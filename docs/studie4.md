# 100 Strecken in vier Stufen

Stand 31.12.2026. Plan: [studiendesign.md](studiendesign.md). Je 25 erzeugte Strecken (`studie4/`), Straßenbreite normal, je 30 Zufallsstarts, Grenze 40 Versuche, 50 Autos je Versuch. Hypothese vorher: Je höher die Stufe, desto später die erste Runde. "Ohne Lernen": in jedem Versuch 50 neue Netze mit den Anfangsgewichten von NEAT.

| Stufe | Wechsel links/rechts | engster Radius | Länge (Median) |
|---|---|---|---|
| leicht | 0 bis 0 | 78 bis 154 px | 1728 px |
| mittel | 2 bis 4 | 60 bis 72 px | 1858 px |
| schwer | 6 bis 8 | 50 bis 59 px | 1867 px |
| sehr schwer | 10 bis 12 | 37 bis 47 px | 1894 px |

Gemessen mit dem Spielstand a1a7cb9 (alte Standardwerte für Station 1). Spätere Standardwerte geben andere Zahlen.

## Ergebnis

Erst je Strecke der Median über 30 Läufe, dann der Median über 25 Strecken.

| Stufe | NEAT: Versuch | NEAT: gelöst | NEAT: in Versuch 1 | ohne Lernen: Versuch | ohne Lernen: gelöst | ohne Lernen: in Versuch 1 |
|---|---|---|---|---|---|---|
| leicht | 1 | 100 % | 82 % | 1 | 100 % | 81 % |
| mittel | 3 | 100 % | 13 % | 14 | 76 % | 13 % |
| schwer | 4 | 100 % | 2 % | über 40 | 35 % | 2 % |
| sehr schwer | 6 | 100 % | 0 % | über 40 | 5 % | 0 % |

![Versuch der ersten Runde je Stufe](studie4.png)

- Die Hypothese passt: Der Median steigt mit jeder Stufe.
- Leichte Strecken zeigen kein Lernen: Meist klappt schon Versuch 1, mit und ohne NEAT.
- Ab "mittel" macht das Lernen den Unterschied, aber vor allem bei kleinen Anfangsgewichten (Spiel: Streuung 0,2). Siehe Gegenprobe.

## Gegenprobe: größere Anfangsgewichte (`messung_breit_start.py`, `messdaten/studie4_breit.csv`)

Gleiche 100 Strecken, je 10 Zufallsstarts (die ersten 10 der Hauptmessung), andere Streuung der Anfangsgewichte (die Mutation blieb gleich). In den CSV-Dateien heißt 0: nicht gelöst. Auf der Teststrecke (`track2`, 30 Starts) mit Streuung 1,0: NEAT 5, ohne Lernen 5; mit 2,0: NEAT 4, ohne Lernen 2. Median-Versuch der ersten Runde.

| Streuung | Verfahren | leicht | mittel | schwer | sehr schwer |
|---|---|---|---|---|---|
| 0,2 (Spiel) | NEAT | 1 | 3 | 4 | 6 |
| 0,2 (Spiel) | ohne Lernen | 1 | 15,5 | über 40 | über 40 |
| 0,5 | NEAT | 1 | 2 | 2 | 3 |
| 0,5 | ohne Lernen | 1 | 2 | 3 | 6,5 |
| 1,0 | NEAT | 1 | 1 | 2 | 2 |
| 1,0 | ohne Lernen | 1 | 1 | 2 | 2,5 |
| 2,0 | NEAT | 1 | 1 | 1,5 | 2 |
| 2,0 | ohne Lernen | 1 | 1 | 1,5 | 2 |

- Ab Streuung 1,0 findet reiner Zufall die erste Runde etwa so schnell wie NEAT. Die erste Runde auf diesen Strecken ist dann eine Suchaufgabe, kein Beleg für Lernen.
- Das Spiel nutzt 0,2 mit Absicht, damit man das Lernen sieht (docs/entwicklung.md).

## Was NEAT nach der ersten Runde bringt (`messung_tempo.py`, `messdaten/studie4_tempo.csv`)

Beste Rundenzeit nach 20 Versuchen (1000 Autos). Ohne Lernen: die beste von 1000 Zufallsnetzen. Je Stufe die Strecken 01 bis 05, je 3 Starts (15 Läufe), vor der Messung so festgelegt. Median der geschafften Runden, in Klammern Läufe mit Runde.

| Streuung | Verfahren | leicht | mittel | schwer | sehr schwer |
|---|---|---|---|---|---|
| 0,2 | NEAT | 3,8 s (15) | 4,3 s (15) | 4,2 s (15) | 4,9 s (15) |
| 0,2 | ohne Lernen | 4,3 s (15) | 6,0 s (7) | 12,9 s (1) | 12,8 s (1) |
| 1,0 | NEAT | 3,8 s (15) | 4,2 s (15) | 4,1 s (15) | 4,5 s (14) |
| 1,0 | ohne Lernen | 3,8 s (15) | 4,6 s (15) | 4,5 s (15) | 9,1 s (15) |

- Auch mit großen Anfangsgewichten fährt NEAT nach 20 Versuchen im Median schneller als das beste Zufallsnetz. Auf leichten Strecken ist der Abstand fast null, auf sehr schweren etwa doppelt so schnell.
- Bei Streuung 1,0 ist NEAT in allen 59 vergleichbaren Läufen schneller; einmal (sehr schwer) schafft NEAT keine Runde, der Zufall schon.
- Nur 5 Strecken je Stufe: Wie groß der Abstand allgemein ist, bleibt unsicher.

## Grenzen

- Die Stufengrenzen sind selbst gesetzt. Radius, Wechsel und Länge ändern sich zusammen; welcher Teil wirkt, trennt die Messung nicht.
- Erzeugte Strecken: Wellen um eine Ellipse.
- Die Tabelle oben gilt für Anfangsgewichte mit Streuung 0,2.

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
