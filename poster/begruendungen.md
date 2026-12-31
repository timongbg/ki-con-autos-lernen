# Poster: Entscheidungen und ihre Gründe

Zum Vorbereiten auf Nachfragen. Zahlen aus [`../docs/messungen.md`](../docs/messungen.md), Gründe im Spiel in
[`../docs/entwicklung.md`](../docs/entwicklung.md). Gemessen wurde mit programmierten Testfahrern, nicht mit Menschen.

## Wie entwickelt sich das Netz bei NEAT?

1. **Start:** 50 Netze. Jedes verbindet die 5 Abstände direkt mit Gas und Lenkung, mit zufälligen Gewichten. Versteckte Knoten gibt es noch keine.
2. **Fahren:** Jedes Netz steuert ein Auto. Ein Crash oder 150 Bilder ohne neuen Checkpoint beenden die Fahrt. Kein Netz erfährt, was falsch war.
3. **Punkte:** Je erreichtem Checkpoint 1 Punkt, dazu bis 0,5 für die Nähe zum nächsten. Nur wer die Runde schafft, bekommt einen Tempo-Bonus (bis 20).
4. **Auswahl:** Die besten 20 % (10 von 50) werden Eltern. Die besten 2 kommen unverändert weiter.
5. **Kinder:** Gewichte werden aus zwei Eltern gemischt (zufällig auch zweimal dasselbe). Danach ändern sie sich leicht (Schrittweite 0,2). Manchmal kommt eine Verbindung oder ein Knoten dazu.
6. **Warum klappt das?** Ein Netz, das etwas früher gegenlenkt, kommt weiter, bekommt mehr Punkte und vererbt diese Gewichte, gemischt und leicht verändert. Nach vielen solchen Runden passt das Lenken zur Strecke.

Sehr verschiedene Netze konkurrieren in getrennten Arten (Schwelle 2,0). Die Zahlen „10 Eltern, 2 unverändert“ gelten je Art.
In 1173 von 1200 gemessenen Generationen gab es nur eine Art.

## Entscheidungen

| Entscheidung | Grund | Beleg |
|---|---|---|
| Zwei Lernwege am selben Auto | zeigt, was jeder braucht: Punkte oder Antworten | `duell.py` |
| NEAT | braucht keine Beispiele, beginnt minimal, das Wachsen lässt sich zeichnen. Ein festes Netz hätte für diese Aufgabe auch gereicht (140 von 140 fremde Runden) | Stanley und Miikkulainen 2002; `lernkurve --fest` |
| 5 Abstände statt Ort | ein Netz, das nur Ort und Richtung kennt, scheitert an der verlegten Kurve (0 von 30). Netzgröße und Lernzeit waren dabei verschieden | Station 3 |
| Checkpoints statt Meter | mit Metern kreisen 30 von 30 (20 Versuche), mit Checkpoints 0 von 30 (40 Versuche). Gemessen mit dem Skript, auf einer Strecke mit runder Fläche: auf der normalen Straße passen nur sehr enge, langsame Kreise. In einer Simulation brachten sie höchstens rund 190 Punkte, eine Runde etwa 210 | Station 3 |
| Tempo-Bonus | sonst bringt eine schnellere Runde nichts | `sim.py` |
| Kleine Startwerte und Mutationen | erste Runde im Median nach 9 statt 4 Versuchen, so sieht man das Lernen | `bremse` |
| Eine sichtbare Fahrt je Versuch | in Station 1 sieht man jede Fahrt, die zählt (außer man springt mit Z). In Station 3 werden 20 Versuche live gerechnet und höchstens drei gezeigt. Preis: in derselben Messung 122 statt 139 von 140 fremden Runden (30 neue Läufe: 320 von 420) | `uebung` |
| Lernziel: Taste 3 Bilder später | die weiche Lenkung lief der Taste hinterher (12 auf 199 von 300) | `lernziel` |
| Beispiele auch gespiegelt | 199 auf 249 von 300 | `lernziel` |
| 200 Lernrunden | 249 auf 277 von 300, noch in 10 Sekunden zu sehen | `runden` |
| Duell mit gleicher Fahrzeit | vorher 63 Minuten gegen 30 Sekunden | `messung_mensch.py fair` |
| Gescannte Strecke ohne Vorlage | mit Markern klappte es an der Laptop-Kamera nicht | `entwicklung.md` |
| 30 Läufe statt einem | das Ergebnis hängt vom Zufallsstart ab | Henderson u. a. 2018 |
| Grauer Grund, weiße Spalten | die drei Teile sind aus 2 m als Blöcke erkennbar | Gestaltung |
| Bild „zwei Eltern, ein Kind“ | zeigt an echten Gewichten, wie sich das Netz ändert. Seed 11, Versuch 6, bestes von 48 Kindern: 13 % und 11 % weit, Kind 53 % (ein gutes Beispiel, nicht der Durchschnitt) | `poster/eltern_bild.py` |
| Stichpunkte statt Sätze | du erklärst am Stand. Überschriften und Stichpunkte sind für 2 m gedacht, Bildunterschriften und Quellen für nahes Lesen | Gestaltung |
| Kurve bis Versuch 40, Spiel stoppt nach 30 | 29 von 30 Läufen schaffen die Runde bis Versuch 21, einer in 40 nie. Rot ist der Median | `lernkurve` |
| 240 Siege | 60 Paare mal 4 Zeiten (30 s, 1, 2, 3 min). Sieg heißt: weiter gekommen. Bei 4 und 5 min je 59 von 60. Die anderen Zeilen: NEAT mit 20 Versuchen (63 min) gegen 30 s | `messung_mensch.py fair`, `duell` |
| Nur Linkskurven geübt | rechts 0 von 30, mit beiden Richtungen 23 von 30. Auch links schaffen es nur 22 | `station3_einseitig.csv` |
| Rot und Grün in einem Bild | im Spiel fahren erst acht rote, dann acht grüne Autos. Das Bild zeigt je eine Spur zum Vergleich, das Kreuz markiert den Crash | Gestaltung |
| Drei von vier Experimenten | „Auge zu“ zeigt einen Sensorausfall an einem ausgesuchten Netz, darum keine Zahl auf dem Poster | `messungen.md` |
| Zeitraffer | sechsfaches Tempo, gerechnet wird dasselbe. Gezeichnet wird jedes 6. Bild, das Eltern-Bild entfällt | `train.py` |
| Linien im Netz | Auf dem Poster: Dicke = Stärke des Gewichts, Vorzeichen nicht gezeigt (im Spiel: Blau = plus, also rechts oder mehr Gas, Orange = minus). Rot beim Kind: mindestens 0,05 anders als A | `eltern.py` |

## Fragen, die kommen können

- **„240 von 240: ist das fair?“** Gleich ist nur die Fahrzeit. Das Netz aus Beispielen bekommt zu jedem Bild eine Antwort, NEAT eine Punktzahl je Fahrt.
- **„Warum fährt das Netz aus Beispielen öfter durch fremde Strecken?“** Nicht getrennt gemessen. Es fährt langsamer und lernt auch gespiegelte Beispiele.
- **„Ist das Reinforcement Learning?“** Nicht im engeren Sinn. Die Evolution bewertet ganze Fahrten, ohne Belohnung je Schritt und ohne Gradienten.
- **„Warum NEAT, wenn ein festes Netz reicht?“** NEAT zeigt, wie ein Netz wächst. Nötig war es für diese Aufgabe nicht.
- **„Sind 240 Siege 240 unabhängige Versuche?“** Nein. Es sind 60 Paare, jedes zu 4 Zeitpunkten derselben Trainings gemessen. Unabhängiger ist: 60 von 60 Paaren zu jedem der vier Zeitpunkte. Es waren drei Strecken und fünf programmierte Fahrweisen.
- **„Braucht NEAT wirklich 63 Minuten?“** Nein. 63 Minuten sind 20 Versuche, alle Autos zusammen. Bis zur ersten Runde waren es in den 29 erfolgreichen von 30 Läufen auf einer Strecke im Median 6,5 Minuten. Danach wird NEAT vor allem schneller.
- **„Was heißt gleich lang?“** Gewählt wird die Zeit am Stand in Zeitlupe (30 s bis 5 min). Die 240 Rennen umfassen 30 s bis 3 min, in Spielzeit 18 bis 108 Sekunden, für beide gleich. Die 30 Sekunden und 63 Minuten darunter sind Spielzeit.
- **„Sie spiegeln in Station 2 die Beispiele. Warum scheitert das Netz dann an Rechtskurven?“** Das Experiment in Station 3 spiegelt absichtlich nicht, so sieht man die Wirkung fehlender Daten. Spiegeln ist die Abhilfe in Station 2. Das Linkskurven-Experiment mit Spiegeln: nicht gemessen.
- **„Ist NEAT wirklich wegen des Tempo-Bonus schneller?“** Der Bonus belohnt schnelle Runden, das steht im Code. Ein Training ohne Bonus zum Vergleich: nicht gemessen. Außerdem übernimmt das andere Netz das Gas vom Testfahrer, und der fährt ohne Gastaste langsam.
- **„Ist das Netz aus Beispielen auf fremden Strecken immer besser?“** Nein. In 34 von 60 Paaren schafft es mehr fremde Strecken, in 14 gleich viele, in 12 weniger. Auf der breiten, sanften Strecke liegt NEAT vorn (58 zu 56 von 60), auf der kurvigen das Netz (60 zu 31). Kein Signifikanztest.
- **„Verraten die Checkpoints nicht schon die Lösung?“** Zum Teil. Sie liegen auf der Mittellinie und belohnen den Weg, das ist Vorwissen. Das Netz sieht sie nicht, es bekommt nur 5 Abstände. Nur Punkte für die ganze Runde: nicht gemessen.
- **„Wäre Deep RL wie PPO besser, und ginge das mit echten Autos?“** Beides nicht gemessen. Die Simulation ist einfach: keine Trägheit, kein Rutschen, kein Sensorrauschen, keine anderen Autos. Die Ergebnisse gelten nur für dieses Spiel.
- **„Im Spiel steht 0 von 8, auf dem Poster 0 von 30. Was stimmt?“** Beides. Im Spiel fährt ein Netz acht Autos, leicht verschieden aufgestellt. Auf dem Poster sind es 30 einzeln trainierte Netze.
- **„Auf meiner Strecke klappt es schon im 1. Versuch. Lernt die KI überhaupt?“** Auf leichten Strecken kann eines von 50 Zufallsnetzen zufällig passen, das sagt das Spiel dann auch. Mit engeren Kurven muss sie lernen. Die 9 Versuche gelten für unsere Teststrecke.
- **„Kreisen die Autos auch auf meiner Strecke?“** Meist. Das Spiel malt dafür eine runde Fläche an die Straße. In einem Test mit 16 zufälligen Strecken kreisten sie am Ende bei 15. Sonst sagt das Spiel das und zeigt eine Aufzeichnung.
