# Messungen im Detail

Alle Messungen laufen ohne Fenster mit `python messungen.py <name>` und schreiben ihre Rohdaten nach `messdaten/`.
Stand der Zahlen: 30.12.2026, mit den Einstellungen aus `config-neat.txt` und 100 Lernrunden in Station 2. Die Gründe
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

### Zufallsnetze ohne Lernen (`lerntempo`)

0 von 2000 zufälligen Startnetzen schaffen die Runde. Mit den alten Startwerten waren es 4 von 2000.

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

Gemessen mit drei programmierten Testfahrern, nicht mit Menschen. Je 20 Läufe:

- **sauber**: reagiert schnell, selten Fehler
- **schlampig**: reagiert spät, etwa 6 Crashs in 30 Sekunden
- **Ausrutscher**: fährt sauber, lenkt aber alle 1,5 Sekunden kurz zur Seite

30 Sekunden Vorfahren sind Spielzeit (1800 Bilder). Wegen der Zeitlupe dauern sie 50 Sekunden.

### Lernt das Netz wirklich aus den Beispielen? (`lerntempo`)

| | ganze Runden von 60 |
|---|---|
| ohne Lernen | 0 |
| 10 Lernrunden | 0 |
| 30 Lernrunden | 3 |
| 100 Lernrunden | 54 |
| Antworten zufällig vertauscht | 0 |

Das Netz startet mit Zufallszahlen, geladen wird nichts. 100 Lernrunden rechnet der Computer in etwa 0,02 Sekunden. Das
Spiel streckt sie auf 10 Sekunden, damit man zuschauen kann.

Wie lange muss man vorfahren? Nach 2 Sekunden Spielzeit schafft das Netz 10 von 60 Runden, nach 5 Sekunden 30, nach
10 Sekunden 53. Der Knopf „Fertig“ erscheint deshalb nach 10 Sekunden.

### Wie viele Lernrunden? (`lernrunden`, neue Testfahrten und Startgewichte)

| Lernrunden | sauber | schlampig | Ausrutscher |
|---|---|---|---|
| 50 | 5 | 10 | 6 |
| 100 | 20 | 20 | 16 |
| 300 | 11 | 20 | 11 |
| 1500 | 7 | 8 | 1 |

Ganze Runden von 20. 100 gegen 1500 Lernrunden: 56 gegen 16 von 60 (Fisher-Test p < 0,001). Auf 7 fremden Strecken 417
gegen 346 von 420. Der Fehler sinkt nach 100 Lernrunden weiter, auch auf einer Fahrt, die das Netz nie gesehen hat
(sauber: 0,105 auf 0,073). Warum längeres Lernen schlechter fährt, ist nicht untersucht.

### Eine Stelle nachüben (`kurve`, 80 Läufe je Testfahrer)

Hier fährt der Testfahrer nur 10 Sekunden vor, damit genug Netze scheitern. Das passiert in 55 von 240 Läufen (sauber 22,
schlampig 0, Ausrutscher 33). Dann übt er 5 Sekunden nach, und ein neues Netz mit denselben Startzahlen lernt aus allen Beispielen.

| Nachüben | neue Beispiele zählen | ganze Runden von 55 |
|---|---|---|
| wieder ab dem Startstrich | dreifach | 3 |
| 2 Punkte vor dem Crash | dreifach | 17 |
| 4 Punkte vor dem Crash | einfach | 44 |
| 4 Punkte vor dem Crash (so im Spiel) | dreifach | 50 |

Die Strecke hat 40 Punkte. 4 Punkte Vorlauf wurden an 40 anderen gescheiterten Netzen ausgesucht. Einfach oder dreifach macht keinen
klaren Unterschied (Fisher-Test p = 0,18), 4 Punkte Vorlauf statt Startstrich schon (p < 0,001). Alles auf `track2`.

### Warum schafft die KI eine Runde, die der Mensch nicht schafft? (`teilstrecke`, 20 Läufe je Testfahrer)

Der Testfahrer wird immer wieder an den Start gesetzt, bevor er die Runde beendet. Das Netz sieht nur diesen Teil der Strecke.

| gesehen | sauber | schlampig | Ausrutscher |
|---|---|---|---|
| ganze Strecke | 18 | 20 | 17 |
| erste 75 % | 18 | 20 | 15 |
| erste 50 % | 0 | 20 | 9 |
| erste 25 % | 0 | 20 | 7 |
| erste 15 % | 0 | 19 | 0 |

Ganze Runden von 20. Das Netz kann die Runde also schaffen, ohne je eine gesehen zu haben. Es lernt aus einzelnen Momenten, welche
Lenkung zu welchen Abständen gehört. Beim schlampigen Fahrer reicht wenig, beim sauberen nicht. Naheliegend ist, dass der schlampige
mehr verschiedene Lagen zeigt; geprüft ist dieser Grund nicht.

### Mitlenken und andere Verfahren (`korrigieren`)

Mitlenken war bis zum 30.12. im Spiel. Jetzt übt man stattdessen eine Stelle nach.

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

Gelernt auf `track2`, gefahren auf 7 anderen Strecken vorwärts und rückwärts: 140 / 139 / 140 von 140 Runden.

### Sortieren (`sortieren`, k-Means mit 3 Gruppen)

- Die Gruppen unterscheiden sich im Lenken: Abstand zwischen kleinstem und größtem mittleren Lenken 0,66 / 0,94 / 0,63
  (Median, Skala −1 bis 1).
- Sie erklären nur 14 / 20 / 15 % der Unterschiede im Lenken (eta²). Sortieren allein reicht also nicht zum Fahren.
- Ein zweiter Durchlauf findet in 55 von 60 Läufen dieselben Gruppen. Darum startet das Spiel 5-mal und behält die engste
  Lösung.
- 3 Gruppen sind unsere Wahl. Einen klaren Knick, der eine Zahl vorgibt, zeigen die Daten nicht.

## Station 3: Wo KI scheitert

Alle vier Experimente spielen vorher trainierte Netze ab (`station3/`, erzeugt mit `station3_erzeugen.py`). Rohdaten:
`messdaten/station3_*.csv`. Dass die gespeicherten Netze tun, was im Spiel steht, prüft `tests/test_smoke.py`.

### Falsch belohnt

Belohnung = gefahrene Strecke, 15 Sekunden Fahrzeit, `track2` mit einer runden Fläche an der Straße. Auf der normalen, 40 Pixel breiten
Straße passt kein Kreis hinein, darum die Fläche.

| Belohnung | Trainings | im Kreis | ganze Runde |
|---|---|---|---|
| gefahrene Strecke, 20 Versuche | 30 | 30 | 0 |
| Checkpoints wie in Station 1, 40 Versuche | 30 | 0 | 27 |

Das erste kreisende Auto gibt es nach 1 bis 13 Versuchen, Median 4. Kreisen bringt im Median 546 Punkte (1 Punkt = 10 Pixel), eine
Runde etwa 210.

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

Freies Blatt ohne Marker, nachgestellte Kamerabilder: dunkler Stift 36 von 36 erkannt, blasser Bleistift nur
auf hellen, großen Bildern (Tabelle in [`entwicklung.md`](entwicklung.md)). Mit einer echten Laptop-Kamera ist es noch nicht geprüft.
