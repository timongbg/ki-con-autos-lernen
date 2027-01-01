# Messungen im Detail

Die Messungen laufen ohne Fenster und schreiben ihre Rohdaten nach `messdaten/`: die meisten mit
`python messungen.py <name>`, Station 2 und Duell mit `messung_mensch.py`, „Kurve üben“ mit `messung_ueben.py`,
die Straßenbreite mit `messung_breite.py`.
Stand der Zahlen: 31.12.2026, mit den Einstellungen aus `config-neat.txt` und 200 Lernrunden in Station 2. Die Gründe
für beides stehen in [`entwicklung.md`](entwicklung.md).

„Ganze Runde“ heißt: einmal um die Strecke ohne Crash. Wo nichts anderes steht, wurde auf `track2` gefahren.

## Station 1: Lernen ohne Beispiele (NEAT)

Ein Versuch ist eine Generation: 50 Autos, jedes fährt einmal. Diese Fahrt sieht man.

### Lernkurve (`lernkurve`, 30 Läufe, je 40 Versuche)

| Versuch | bestes Auto (Median) | Läufe mit ganzer Runde | Rundenzeit des besten Autos (Median) |
|---|---|---|---|
| 1 | 8 % | 0 | |
| 5 | 13 % | 0 | |
| 8 | 53 % | 13 | 15,9 s |
| 10 | 100 % | 19 | 14,0 s |
| 15 | 100 % | 27 | 11,3 s |
| 20 | 100 % | 28 | 9,1 s |
| 40 | 100 % | 29 | 6,0 s |

- Erste ganze Runde nach 6 bis 21 Versuchen, Median 9. Ein Lauf von 30 kam in 40 Versuchen nur 38 % weit.
- Bis zur ersten Runde sammeln alle Autos zusammen im Median 6,5 Minuten Fahrzeit (3,9 bis 17,5).
- Die fertigen Netze haben 1 bis 5 versteckte Knoten und 4 bis 15 Verbindungen.
- Auf 7 unbekannten Strecken, vorwärts und rückwärts, schaffen die 30 Netze 320 von 420 Runden (76 %).

### Was bremst das Lernen? (`bremse`, 30 Läufe je Einstellung)

| Einstellung | Versuche bis zur ersten ganzen Runde: Median | kleinster bis größter Wert |
|---|---|---|
| große Startwerte, große Mutationen (bis 29.12.) | 4 | 1 bis 24 |
| nur kleine Startwerte | 6 | 3 bis 25 |
| nur kleine Mutationen | 4 | 1 bis 19 |
| beides klein (jetzt) | 9 | 6 bis 20 |

### Wie viel macht die Straßenbreite aus? (`messung_breite.py`, 12 Läufe je Feld)

Versuche bis zur ersten ganzen Runde, Median. Die Mittellinie ist jeweils dieselbe.

| Strecke | schmal (32 px) | normal (40 px) | breit (56 px) |
|---|---|---|---|
| `track2` | 12,5 (2 von 12 nie in 30 Versuchen) | 8,5 | 5 |
| gemalt | 5,5 | 5,5 | 4 |
| vom Papier | 11 | 8 | 6 |

### Zufallsnetze ohne Lernen (`lerntempo`)

0 von 2000 zufälligen Startnetzen schaffen die Runde auf unserer Teststrecke. Mit den alten Startwerten waren es 4 von 2000.
Auf leichteren Strecken ist das anders: Auf 30 Zufallsstrecken gelang die Runde in 73 von 300 Läufen schon in Versuch 1
([`studie.md`](studie.md)).

### Wartezeit für Zuschauer (`dauer`, 10 Läufe)

Bis zur ersten ganzen Runde schaut man im Median 51 Sekunden zu (34 bis 95), gezählt als Fahrt bei 60 Bildern pro Sekunde.
Zeitlupe und Standbild in Versuch 1 kommen dazu. In diesen Läufen waren es 7 bis 20 Versuche.

### Netz nach kurzem Training (`frueh`, 10 Netze, vorwärts und rückwärts)

Nach 5 Versuchen 0 von 20 Runden, nach 10 Versuchen 15, nach 20 Versuchen 18. Darum fährt im Menü ein festes Netz
(`referenz_netz.pkl`).

### Festes Netz statt NEAT (`lernkurve --fest`, 10 Läufe)

Hier wächst das Netz nicht, nur die Gewichte werden vererbt und verändert (5 Eingänge, 2 Ausgänge, keine versteckten Knoten).
Erste ganze Runde nach 6 bis 13 Versuchen, Median 7,5. Rundenzeit nach 40 Versuchen 5,8 s. Auf fremden Strecken 140 von 140
Runden. Für diese Aufgabe muss das Netz also nicht wachsen. Das feste Netz schneidet hier sogar etwas besser ab als NEAT.

### Eine oder vier Fahrten je Versuch? (`uebung`, 10 Läufe, 40 Versuche)

Bis zum 30.12. fuhr jedes Auto pro Versuch vier Strecken, drei davon unsichtbar (rückwärts, schmal, beides). Damit schafften die
Netze auf fremden Strecken 139 von 140 Runden, nur mit der sichtbaren Fahrt in derselben Messung 122 von 140, in 30 neuen Läufen
320 von 420. Mehr Abwechslung beim Üben macht die Netze also allgemeiner. Im Spiel gibt es trotzdem nur noch die sichtbare Fahrt,
damit nichts verborgen passiert.

## Station 2: Lernen aus Beispielen

Gemessen mit programmierten Testfahrern, nicht mit Menschen. Es gibt zwei Sorten:

- **Regelfahrer** (`messungen.py`): Sie lenken direkt nach den 5 Augen. Das Netz sieht dasselbe wie sie, das Nachmachen ist
  deshalb leicht. *Sauber* reagiert schnell und macht selten Fehler, *schlampig* reagiert spät und crasht etwa 6-mal in
  30 Sekunden, *Ausrutscher* lenkt alle 1,5 Sekunden kurz zur Seite.
- **Vorausschauer** (`messung_mensch.py`): Sie schauen wie ein Mensch auf die Straße voraus statt auf die 5 Augen, schätzen
  die Richtung ungenau und können Tasten nur an- und ausschalten. Fünf Fahrweisen von geübt bis Anfänger, drei Strecken
  (`track2`, eine gemalte, eine vom Papier gescannte). Sie crashen im Median 13-mal in 30 Sekunden und haben keine Reaktionszeit.
  Damit sind sie ein harter Prüfstein, aber kein Ersatz für echte Fahrten.

30 Sekunden Vorfahren sind Spielzeit (1800 Bilder). Wegen der Zeitlupe dauern sie 50 Sekunden.

### Welche Antwort soll das Netz lernen? (`lernziel`, 300 Läufe je Zeile, 30 s Vorfahren)

| Lernziel | ganze Runden von 300 | mit gespiegelten Beispielen |
|---|---|---|
| Lenkung im selben Bild (bis 30.12.) | 12 | 2 |
| Taste im selben Bild | 150 | 147 |
| Taste 1 Bild später | 185 | 205 |
| Taste 2 Bilder später | 207 | 239 |
| Taste 3 Bilder später | 199 | **249** |
| Taste 4 Bilder später | 146 | 216 |
| Taste 6 Bilder später | 14 | 58 |

Alle mit 100 Lernrunden. Im Spiel gilt jetzt: Taste 3 Bilder später, gespiegelt, 200 Lernrunden. Damit sind es 277 von 300
(`track2` 83, gemalt 99, Papier 95 von je 100).

### Hilft längeres Vorfahren? (`fahrzeit`, 300 Läufe je Feld)

| Vorfahren | früheres Lernziel | jetzt |
|---|---|---|
| 10 s | 14 | 272 |
| 30 s | 12 | 277 |
| 60 s | 7 | 287 |
| 120 s | 5 | 289 |

Mit dem früheren Lernziel halfen auch zwei Minuten Beispiele nicht: Mehr Daten beheben ein falsches Lernziel nicht.

### Wie viele Lernrunden?

| Lernrunden | Vorausschauer (`runden`, von 300) | Regelfahrer (`lernrunden`, sauber / schlampig / Ausrutscher, von je 20) |
|---|---|---|
| 0 | 0 | 0 / 0 / 0 |
| 50 | 112 | 9 / 19 / 18 |
| 100 | 249 | 20 / 20 / 20 |
| 200 (im Spiel) | 277 | 20 / 20 / 20 |
| 400 | 288 | |
| 500 | | 14 / 10 / 18 |
| 1500 | 291 | 18 / 16 / 16 |

200 ist ein Kompromiss: für beide Sorten gut und auf dem Bildschirm in 10 Sekunden zu sehen. Gerechnet sind 200 Lernrunden in etwa
0,07 Sekunden. Warum die Regelfahrer bei 500 Lernrunden schlechter abschneiden, ist nicht untersucht.

### Lernt das Netz wirklich aus den Beispielen? (`lerntempo`, Regelfahrer, von 60)

| | ganze Runden |
|---|---|
| ohne Lernen | 0 |
| 10 Lernrunden | 0 |
| 30 Lernrunden | 37 |
| 200 Lernrunden | 59 |
| Antworten zufällig vertauscht | 0 |
| lineares Modell statt Netz | 1 |

Das Netz startet mit Zufallszahlen, geladen wird nichts. Nach 2 Sekunden Vorfahren schafft es 39 von 60 Runden, nach 5 Sekunden 56, nach
10 Sekunden 60. Der Knopf „Fertig“ erscheint nach 10 Sekunden.

### Eine Stelle nachüben (`ueben`, Vorausschauer)

Von 300 Netzen scheitern 23. Nach dem Üben schaffen die Runde: 5 s kurz vor dem Crash 8, 10 s dort 9, 5 s ab Start 9, 10 s ab
Start 11. Mehr Beispiele helfen also einem Teil der Netze. Dass die Stelle vor dem Crash besser ist als der Start, zeigt diese Messung nicht.
Mit dem früheren Lernziel half Üben kaum: 5, 3, 2 und 5 von 288.

Bei den Regelfahrern (`kurve`, 10 s Vorfahren) scheitern nur noch 3 von 240 Netzen, zu wenige für einen Vergleich. In der
früheren Fassung waren es 55, davon schafften nach dem Üben 4 Punkte vor dem Crash 50 die Runde, ab dem Startstrich 3.

### Warum schafft die KI eine Runde, die der Mensch nicht schafft? (`teilstrecke`, 20 Läufe je Regelfahrer)

Der Testfahrer wird immer wieder an den Start gesetzt, bevor er die Runde beendet. Das Netz sieht nur diesen Teil der Strecke.

| gesehen | sauber | schlampig | Ausrutscher |
|---|---|---|---|
| ganze Strecke | 20 | 19 | 20 |
| erste 50 % | 20 | 19 | 20 |
| erste 25 % | 19 | 20 | 20 |
| erste 15 % | 19 | 20 | 20 |

Das Netz schafft die Runde also, ohne je eine gesehen zu haben. Es lernt aus einzelnen Momenten, welche Lenkung zu welchen Abständen gehört.
Früher, ohne gespiegelte Beispiele und mit der alten Lenkung als Ziel, schafften die Netze des sauberen Fahrers nach 50 % der Strecke
0 von 20.

### Mitlenken und andere Verfahren (`korrigieren`)

Mitlenken war bis zum 30.12. im Spiel. Diese Zahlen gelten für das frühere Lernziel und 100 Lernrunden.

| | sauber | schlampig | Ausrutscher |
|---|---|---|---|
| 30 s Vorfahren | 19 | 20 | 15 |
| 60 s Vorfahren | 20 | 20 | 20 |
| 30 s Vorfahren, 2 × 15 s Mitlenken (nach DAgger) | 20 | 20 | 20 |
| Seitenwind beim Vorfahren (DART) | 20 | 20 | 20 |
| nur bei Gefahr eingreifen (HG-DAgger) | 20 | 20 | 20 |

Ganze Runden von 20. Mitlenken ist hier nicht messbar besser als genauso lang weiter vorfahren.

### Reaktionszeit und fauler Mitlenker (`reaktion`, `faul`)

- Der Testfahrer reagiert 2, 4, 7 oder 12 Bilder zu spät: Fast immer schafft die KI danach 20 von 20 Runden. Nur bei
  12 Bildern Verzögerung ohne Zeitausgleich sind es 18 / 20 / 17.
- Ein fauler Mitlenker drückt nur, wenn die KI deutlich falsch lenkt. Zählt „keine Taste“ als „geradeaus“, schafft die KI
  62 von 120 Runden. Zählt es als „passt so“ wie zuletzt im Spiel, sind es 120 von 120.

### Fremde Strecken (`fremd`, je 10 Netze)

Gelernt auf `track2`, gefahren auf 7 anderen Strecken vorwärts und rückwärts: 140 / 140 / 140 von 140 Runden (Regelfahrer).

### Sortieren (`sortieren`, k-Means mit 3 Gruppen)

- Die Gruppen unterscheiden sich im Lenken: Abstand zwischen kleinstem und größtem mittleren Lenken 0,72 / 1,51 / 0,85
  (Median, Skala −1 bis 1).
- Sie erklären nur 11 / 36 / 19 % der Unterschiede im Lenken (eta²). Sortieren allein reicht also nicht zum Fahren.
- Ein zweiter Durchlauf findet in 55 von 60 Läufen fast dieselben Gruppen (mindestens 97 % gleich zugeordnet). Darum startet das Spiel 5-mal und behält die engste
  Lösung.
- 3 Gruppen sind unsere Wahl. Einen klaren Knick, der eine Zahl vorgibt, zeigen die Daten nicht.

## Duell: NEAT gegen Nachmachen (`messung_mensch.py duell`)

60 Paare: je ein eigenes NEAT-Training mit 20 Versuchen und ein Netz aus 30 Sekunden eines Vorausschauers, auf drei Strecken. Danach fahren
beide die geübte Strecke und 6 fremde (`teststrecken/`).

| | NEAT | Netz aus Beispielen |
|---|---|---|
| Fahrzeit zum Lernen (Median) | 63 Minuten, alle Autos zusammen | 30 Sekunden |
| Crashs beim Lernen (Median) | 803 | 13 |
| Beispiele | keine | bis zu 1800 |
| Runde auf der geübten Strecke | 57 von 60 | 59 von 60 |
| Rundenzeit dort (Median) | 7,9 s | 13,6 s |
| Runden auf fremden Strecken | 228 von 360 | 311 von 360 |

NEAT fährt schneller, denn schnelle Runden geben mehr Punkte. Das andere Netz wird nicht belohnt, es übernimmt das Gas vom Vorfahren. Auf
fremden Strecken kommt es öfter an. Warum, ist nicht getrennt gemessen: Es fährt langsamer und lernt auch aus gespiegelten Beispielen.
Die erste ganze Runde schafft NEAT hier im Median in Versuch 8, in 3 von 60 Trainings gar nicht.

### Bei gleicher Fahrzeit (`messung_mensch.py fair`)

Im Duell oben hat NEAT rund 120-mal so viel Fahrzeit wie der Vorfahrende. Hier übt NEAT nur, bis alle seine Autos zusammen so lange gefahren
sind wie der Testfahrer. Dann fährt sein bestes Netz bis dahin gegen das Netz aus Beispielen. 60 Paare, drei Strecken, fünf Fahrweisen.
Die Uhrzeit läuft in Zeitlupe: 2 Minuten sind 72 Sekunden im Spiel. 10 Minuten gibt es im Spiel nicht zur Auswahl.

| Vorfahren (Uhr) | Netz: ganze Runden | Netz: Rundenzeit (Median) | Fahrten beim Vorfahren | NEAT: ganze Runden | NEAT: Strecke (Median) | NEAT: beendete Fahrten |
|---|---|---|---|---|---|---|
| 30 s | 56 von 60 | 13,8 s | 9 | 0 von 60 | 8 % | 50 |
| 1 min | 57 von 60 | 13,7 s | 17 | 0 von 60 | 8 % | 90 |
| 2 min | 59 von 60 | 13,7 s | 34 | 0 von 60 | 11 % | 150 |
| 3 min | 59 von 60 | 13,7 s | 50 | 0 von 60 | 14 % | 200 |
| 4 min | 58 von 60 | 13,7 s | 68 | 4 von 60 | 15 % | 236 |
| 5 min | 59 von 60 | 13,7 s | 85 | 5 von 60 | 23 % | 267 |
| 10 min | 59 von 60 | 13,6 s | 170 | 20 von 60 | 53 % | 341 |

Bis 3 Minuten kommt das Netz aus Beispielen in allen 240 Rennen weiter, bei 4 und 5 Minuten (im Spiel wählbar) in je 59 von 60. Längeres Vorfahren macht es nicht schneller.

Verglichen wird die Fahrzeit, nicht die Zahl der Fahrten: Eine Fahrt kann nach einer Sekunde enden oder eine ganze Runde dauern. 20 Fahrten
wären für NEAT nicht einmal ein Versuch mit 50 Autos. Gleich ist damit nur die Fahrzeit, nicht die Information: Das Netz
bekommt zu jedem Bild eine Antwort und sieht jedes Beispiel in 200 Lernrunden, NEAT bekommt eine Punktzahl je Fahrt.

## Kurve üben: hilft das? (`messung_ueben.py`)

Testfahrer, kein Mensch. Netze, die nach 30 s Vorfahren rausfliegen (176 Fälle), üben die Stelle. „Geschafft" heißt: rund 200 Pixel weiter
als die Crash-Stelle. Jede Runde Üben sind 10 s Spielzeit.

| | früher, 1 Runde | früher, 2 Runden | jetzt, 1 Runde | jetzt, 2 Runden |
|---|---|---|---|---|
| Stelle geschafft | 43 | 41 | 149 | 163 |
| danach ganze Runde | | 26 | | 84 |

Früher: ab der Straßenmitte vor der Stelle, das Netz lernt von vorn. Jetzt: Man übernimmt in genau der Lage, in der die KI ankommt
(15 bis 60 Bilder vor der Stelle), nach 5 Streckenpunkten oder einem Crash geht es dort wieder los, das Netz lernt vom alten Stand 600
Runden weiter, behalten wird der Zwischenstand, der am weitesten kommt. Ohne den Neustart nach 5 Streckenpunkten waren es 107 und 123.

**Wie belastbar:**

- 159 der 176 Fälle stammen vom Testfahrer „sauber“, der ohne Reaktionszeit fährt. Er liefert auch alle 13 Fehlschläge; die übrigen 17 Netze
  schaffen die Stelle alle.
- In einem Zusatzversuch mit 2 bis 9 Bildern Verzögerung beim Vorfahren und Üben (bei 36 Bildern je Sekunde) schafften alle Netze mit genug
  Beispielen die Stelle. Die Zahlen hängen also stark vom angenommenen Fahrer ab.
- Der Zwischenstand wird auf derselben Strecke ausgewählt, auf der gezählt wird. Weiterlernen ganz ohne neue Beispiele schaffte in einem
  Versuch mit 77 dieser Fälle schon 38.
- Nicht mit Menschen geprüft.

## Station 3: Wo KI scheitert

Drei Experimente spielen vorher trainierte Netze ab (`station3/`, erzeugt mit `station3_erzeugen.py`). „Punkte fürs Fahren“ trainiert seit dem 31.12. live; die Zahlen unten stammen vom Skript mit 30 Zufallsstartwerten. Rohdaten:
`messdaten/station3_*.csv`. Dass die gespeicherten Netze tun, was im Spiel steht, prüft `tests/test_smoke.py`.

### Falsch belohnt

Belohnung = gefahrene Strecke, 15 Sekunden Fahrzeit, `track2` mit 70 statt 40 Pixel breiter Straße, Lenkung 12° statt 6° je
Bild (`messdaten/station3_kreisen_strasse.csv`).

| Belohnung | Trainings | im Kreis | ganze Runde |
|---|---|---|---|
| gefahrene Strecke, 20 Versuche | 30 | 29 | 0 |
| Checkpoints wie in Station 1, 40 Versuche | 30 | 0 | 30 |

Das erste kreisende Auto gibt es im Median in Versuch 2 (1 bis 17). Kreisen bringt im Median 549 Punkte (1 Punkt = 10 Pixel), eine
Runde etwa 190. Auf selbst gemalten Strecken kann Kreisen auch weniger bringen als die Runde; dann sagt das Spiel das und zeigt die
Aufzeichnung.

### Auge zu

Ein zugehaltenes Auge meldet „alles frei“. Das gezeigte Netz ist unter 199 Netzen ausgesucht, die alle 16 Fahrten (8 Strecken, beide
Richtungen) schaffen: Bei ihm fehlt jedes seitliche Auge sichtbar.

| Auge aus | ganze Runden von 16 | Crash |
|---|---|---|
| keines | 16 | |
| links | 0 | 16 mal links |
| schräg links | 0 | 16 mal links |
| vorne | 8 | 5 mal links, 3 mal rechts |
| schräg rechts | 0 | 16 mal rechts |
| rechts | 0 | 16 mal rechts |

Nicht jedes Netz braucht jedes Auge. Zehn Netze aus Station 1 (`augen`, vorwärts und rückwärts, ganze Runden von 20): alle Augen 17,
ohne links 10, ohne schräg links 2, ohne vorne 0, ohne schräg rechts 3, ohne rechts 13.

### Einseitig geübt

Oval, 1800 Beispiele, 100 Lernrunden, 30 Netze je Zeile. Vorgefahren hat ein Programm.

| geübt | Linkskurven | Rechtskurven |
|---|---|---|
| nur linksherum | 22 | 0 |
| beide Richtungen, zusammen gleich viele Beispiele | 22 | 23 |

### Auswendig gelernt

Beide Netze lernen aus denselben Fahrten. Rot bekommt Ort und Richtung (4 Eingaben, 64 versteckte Knoten, 2000 Lernrunden), Grün die
5 Abstände (8 Knoten, 100 Lernrunden). Je 30 Netze:

| | `track2` | Kurve verlegt | 8 andere Fahrten |
|---|---|---|---|
| Rot: nur Ort | 24 | 0 | 0 von 240 |
| Grün: Abstände | 30 | 30 | 240 von 240 |

Netze, Größe und Lernzeit unterscheiden sich. Der Vergleich zeigt, dass Rot die neue Straße nicht nutzen kann. Er zeigt nicht, dass
allein die Eingabe den Unterschied macht.

### Gehirne lesen (`gehirne`, dieselben 10 Netze)

Gemessen wird, wie Lenken und Gas auf kleine Änderungen an jedem Auge reagieren, gemittelt über eine Runde.

- Mehr Platz schräg links: lenkt nach links, bei 8 von 10 Netzen. Zwei nutzen dieses Auge nicht zum Lenken.
- Mehr Platz schräg rechts: lenkt nach rechts, bei 9 von 10 Netzen.
- Mehr Platz vorne: mehr Gas, bei 8 von 10 Netzen.

### Frühere Fassung: Belohnung mischen (`regler`, `schummel`)

Bis zum 30.12. gab es in Station 3 Punkte fürs Nicht-Crashen, dazu einen Regler. Gemessen mit vier Fahrten je Versuch: Ab 50 %
Überlebens-Anteil fuhren die besten Autos rund 18 s statt 5,8 s pro Runde. Im Spiel ist das nicht mehr.

## Scan

Freies Blatt ohne Marker: ein echtes Kamerabild bei Gegenlicht erkannt, dazu 451 von 460 nachgestellten Bildern
(Tabelle in [`entwicklung.md`](entwicklung.md)).

## Station 2 und Duell auf den 8 Vorlagen-Strecken (1.1.2027)

`messung_studie_beispiele.py`, Daten `messdaten/studie5_vorfahren.csv`, `studie5_fair.csv`, `studie5_duell.csv`.
Strecken: studie5, je Stufe Nr. 01 und 14. Vorgefahren ist der Testfahrer aus `messung_mensch.py`, kein Mensch. Auf den
schweren Strecken schafft er selbst keine Runde.

Ganze Runden von 400 (4 Strecken x 5 Fahrweisen x 20 Läufe), Vorfahrzeit auf der Uhr:

| Vorfahren | 1 min | 2 min | 3 min |
|---|---|---|---|
| leicht und mittel | 377 | 378 | 379 |
| schwer und sehr schwer | 201 | 198 | 199 |

Die älteren Zahlen (272 bis 289 von 300) stammen von drei leichteren Strecken und gelten nicht für schwere.

Duell (3 Läufe je Strecke und Fahrweise, ohne Beispiele / mit Beispielen):

| | ohne | mit |
|---|---|---|
| Runde bei gleicher Fahrzeit (18 s Spielzeit) | 1 von 120 | 80 von 120 |
| Runde nach vollem Üben (101 min gegen 30 s Spielzeit) | 119 von 120 | 86 von 120 |
| Zeit, wo beide ankamen (86 Fälle) | 5,6 s | 13,6 s |
| Neue Strecken geschafft | 355 von 720 | 657 von 720 |
