# Poster: Entscheidungen und ihre Gründe

Zum Vorbereiten auf Nachfragen. Zahlen aus [`../docs/messungen.md`](../docs/messungen.md), Gründe im Spiel in
[`../docs/entwicklung.md`](../docs/entwicklung.md). Gemessen wurde mit programmierten Testfahrern, nicht mit Menschen.

## Wie entwickelt sich das Netz bei NEAT?

1. **Start:** 50 Netze. Jedes verbindet die 5 Abstände direkt mit Gas und Lenkung, mit zufälligen Gewichten. Versteckte Knoten gibt es noch keine.
2. **Fahren:** Jedes Netz steuert ein Auto. Ein Crash oder 150 Bilder ohne neuen Checkpoint beenden die Fahrt. Kein Netz erfährt, was falsch war.
3. **Punkte:** Je erreichtem Checkpoint 1 Punkt, dazu bis 0,5 für die Nähe zum nächsten. Nur wer die Runde schafft, bekommt einen Tempo-Bonus (bis 20).
4. **Auswahl:** Die besten 20 % (10 von 50) werden Eltern. Die besten 2 kommen unverändert weiter.
5. **Kinder:** Gewichte werden aus zwei Eltern gemischt. Danach ändern sie sich leicht (Schrittweite 0,2). Manchmal kommt eine Verbindung oder ein Knoten dazu.
6. **Warum klappt das?** Ein Netz, das etwas früher gegenlenkt, kommt weiter, bekommt mehr Punkte und vererbt diese Gewichte, gemischt und leicht verändert. Nach vielen solchen Runden passt das Lenken zur Strecke.

Sehr verschiedene Netze konkurrieren in getrennten Arten (Schwelle 2,0). Die Zahlen „10 Eltern, 2 unverändert“ gelten je Art.
In 1173 von 1200 gemessenen Generationen gab es nur eine Art.

## Entscheidungen

| Entscheidung | Grund | Beleg |
|---|---|---|
| Zwei Lernwege am selben Auto | zeigt, was jeder braucht: Punkte oder Antworten | `duell.py` |
| NEAT | braucht keine Beispiele, beginnt minimal, das Wachsen lässt sich zeichnen. Ein festes Netz hätte für diese Aufgabe auch gereicht (140 von 140 fremde Runden) | Stanley und Miikkulainen 2002; `lernkurve --fest` |
| 5 Abstände statt Ort | ein Netz, das nur den Ort kennt, scheitert an der verlegten Kurve (0 von 30). Netzgröße und Lernzeit waren dabei verschieden | Station 3 |
| Checkpoints statt Meter | mit Metern kreisen 30 von 30, mit Checkpoints 0 von 30 | Station 3 |
| Tempo-Bonus | sonst bringt eine schnellere Runde nichts | `sim.py` |
| Kleine Startwerte und Mutationen | erste Runde im Median nach 9 statt 4 Versuchen, so sieht man das Lernen | `bremse` |
| Eine sichtbare Fahrt je Versuch | nichts passiert verborgen. Preis: 320 von 420 statt 139 von 140 fremde Runden | `uebung` |
| Lernziel: Taste 3 Bilder später | die weiche Lenkung lief der Taste hinterher (12 auf 199 von 300) | `lernziel` |
| Beispiele auch gespiegelt | 199 auf 249 von 300 | `lernziel` |
| 200 Lernrunden | 249 auf 277 von 300, noch in 10 Sekunden zu sehen | `runden` |
| Duell mit gleicher Fahrzeit | vorher 63 Minuten gegen 30 Sekunden | `messung_mensch.py fair` |
| Gescannte Strecke ohne Vorlage | mit Markern klappte es an der Laptop-Kamera nicht | `entwicklung.md` |
| 30 Läufe statt einem | das Ergebnis hängt vom Zufallsstart ab | Henderson u. a. 2018 |
| Grauer Grund, weiße Spalten | die drei Teile sind aus 2 m als Blöcke erkennbar | Gestaltung |
| Bild „zwei Eltern, ein Kind“ | zeigt an echten Gewichten, wie sich das Netz ändert. Seed 11, Versuch 6, bestes von 48 Kindern: 13 % und 11 % weit, Kind 53 % (ein gutes Beispiel, nicht der Durchschnitt) | `poster/eltern_bild.py` |
| Stichpunkte statt Sätze | du erklärst am Stand, das Poster muss aus 2 m lesbar sein | Gestaltung |

## Fragen, die kommen können

- **„240 von 240: ist das fair?“** Gleich ist nur die Fahrzeit. Das Netz aus Beispielen bekommt zu jedem Bild eine Antwort, NEAT eine Punktzahl je Fahrt.
- **„Warum fährt das Netz aus Beispielen öfter durch fremde Strecken?“** Nicht getrennt gemessen. Es fährt langsamer und lernt auch gespiegelte Beispiele.
- **„Ist das Reinforcement Learning?“** Nicht im engeren Sinn. Die Evolution bewertet ganze Fahrten, ohne Belohnung je Schritt und ohne Gradienten.
- **„Warum NEAT, wenn ein festes Netz reicht?“** NEAT zeigt, wie ein Netz wächst. Nötig war es für diese Aufgabe nicht.
