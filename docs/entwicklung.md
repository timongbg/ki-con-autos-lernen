# Entwicklung: was geändert wurde und warum

Jede Änderung mit Grund und Messung. Neueste zuerst. Die aktuellen Zahlen stehen als CSV in `messdaten/`, die Werte
„vorher“ in denselben Dateien im Commit 25fdaff. Verfahren und Tabellen: [`messungen.md`](messungen.md).

## 1.1.2027: Scan bei unscharfem Bild

Mit 520 künstlichen Kamerabildern geprüft (Vorlage und freies Blatt; schräg, Schatten, dunkel, Rauschen, Finger, Spiegelbild).
Bei unscharfem Bild wurde die Vorlage 9 von 10 Mal als „Linie nicht geschlossen“ abgelehnt: Der grüne Start-Pfeil färbte
die kreuzende Linie, und der Grün-Filter schnitt sie dort durch. Fast Schwarzes zählt jetzt immer als Stift. Danach 10 von 10
(weit entfernt, kleine Kamera: 6 auf 10 von 10). Offene Linien und leere Blätter werden weiter abgelehnt. Echte Kamerabilder
sind damit nicht ersetzt.

## 1.1.2027: Dritte Prüfrunde

- Wer das Kreisen auf der eigenen Strecke überspringt, bekommt kein „Tipp stimmt“ mehr.
- „Sonst passt kein Kreis“ war falsch (auch auf der normalen Straße geht ein enger Kreis): jetzt „So lohnt sich Kreisen“.
- ALVINN-Satz an die Quelle angepasst, Lernrunden-Zahl nach dem Üben, überdeckte Texte (Station 3, Duell, Gehirnanzeige).

## 1.1.2027: Zweite Prüfrunde

- Kreisen zeigt „lohnt sich“ nur noch, wenn das kreisende Auto mehr Punkte hat als eine Runde (auf langen gemalten Strecken
  war das nicht immer so, z. B. 279 gegen 340).
- Ein Auto zählt auch dann als kreisend, wenn es nach vielen Kreisen noch den Rand berührt.
- Auflösung und Duell-Ergebnis behaupten nichts mehr, was nicht passiert ist (Ersatz-Aufzeichnung, Netz nicht im Ziel,
  Crash auf der geübten Strecke).
- Duell: NEAT ist als neu trainiert beschrieben, nicht als die Autos aus Station 1.
- Leerlauf in Station 2 zählt nach einem Zeitablauf neu; Balken mit „Linie = eine Runde“; Tabelle in messungen.md aktuell.

## 1.1.2027: Korrekturen aus dem Gesamttest

- Kreisen auf gemalter Strecke: nur so weit verbreitert, dass enge Stellen nicht zusammenwachsen.
- Scan: „Wird geprüft …“, die Fehlermeldung bleibt danach 4 s stehen; die genauere Live-Meldung wird nicht überschrieben.
- Station 2 geht nach 180 s ohne Eingabe ins Menü wie die anderen Stationen.
- „Anders einstellen“ liegt auf A statt E (zweimal E übersprang die Lektion).
- Veraltete Zahlen (6 bis 21 Versuche, runde Fläche) und ein Satz im Duell-Ergebnis korrigiert; Kurvenzahlen im Duell bleiben
  über der Einblendung sichtbar.

## 1.1.2027: Kreisen sichtbar, Auge zu mit drei Tipps

- „Punkte fürs Fahren“: Vorher sah man während des Lernens nur Balken. Jetzt fährt jeder der 20 Versuche sichtbar (Versuch 1
  in Echtzeit, danach 8-fach), die Balken stehen rechts. Am Ende der letzte Versuch mit Kreisen in normalem Tempo. Zusammen
  etwa eine Minute, Enter überspringt. Die Aufzeichnung kommt nur noch, wenn in keinem Versuch ein Auto kreiste.
- „Auge zu“: Vor jedem der drei Fälle tippt der Besucher, vorher nur vor dem ersten.

## 31.12.2026: Kreisen auf der echten Straße

- „Punkte fürs Fahren“ braucht keine runde Fläche mehr. Die Fläche wirkte gestellt.
- Neue Regeln nur für dieses Experiment: Straße 70 statt 40 Pixel breit (`KREIS_BREITER`), Lenken 12 statt 6 Grad je Bild
  (`KREIS_LENKUNG`). Mit 40 Pixeln und 6 Grad kreiste im Test keines von 10 Trainings.
- Gemessen auf `track2`, je 30 Trainings (`messdaten/station3_kreisen_strasse.csv`): Punkte je Meter, 20 Versuche: 29
  kreisen am Ende, erstes Kreisen im Median in Versuch 2. Checkpoint-Punkte auf derselben Straße, 40 Versuche: 30 schaffen
  die Runde, 0 kreisen. 16 erzeugte gemalte Strecken: 14 kreisen.
- Grenzen: Breite und Lenkung wurden nach dem Ziel „es soll kreisen“ ausgesucht. Das zeigt, dass die Belohnung ausgenutzt
  wird, wenn die Regeln Kreise zulassen, nicht dass jedes Auto auf jeder Straße kreist.

## 31.12.2026: Forschungsbeispiele in Station 3 sachlicher

- "In echt" heißt jetzt "Beispiel aus der Forschung" bzw. "Einordnung".
- "Einseitig geübt" zeigt statt Gender Shades die Hautkrebs-Erkennung: Daneshjou u. a. 2022, Science Advances
  (https://pmc.ncbi.nlm.nih.gov/articles/PMC9374341). Drei Modelle waren bei dunkler Haut schlechter. Zwei ließen sich
  nachtrainieren, danach war der Unterschied weg. Grund: Hier ist belegt, dass andere Trainingsbilder die Lücke schließen.
- "Auswendig gelernt" behält Zech u. a. 2018 (Röntgenbilder aus fremden Kliniken), neu formuliert.

## 31.12.2026: Einstellungen vor Station 1, neuer Standard

- Vor dem Start von Station 1 können Besucher 7 Werte verstellen (`einstellungen.py`); das Auto wartet dabei am Start. Im Menü gilt wieder
  der Standard. Stationen 2 bis 4 nutzen die Einstellungen nicht.
- Standard in Station 1: Startgewichte 0,15, Mutation 0,25 (vorher 0,2 / 0,2), damit die erste Runde später kommt.
  Abstände werden durch 300 geteilt, damit die Sichtweite nur die Sicht ändert. Messung
  und Grenzen in [`entscheidungen.md`](entscheidungen.md). `messungen.md` beschreibt den bisherigen Standard.

## 31.12.2026: Grundentscheidungen begründet und Alternativen gemessen

- [`entscheidungen.md`](entscheidungen.md) neu: warum Autos, Sensoren, Lenken und Gas, 50 Autos, NEAT.
- `messung_varianten.py` vergleicht Alternativen. Das Spiel wurde nicht geändert.

## 31.12.2026: Unerwarteter Fehler am Stand

- Statt das Programm zu beenden, zeigt `start.py` den Fehler im Terminal und geht ins Menü zurück. Beim dritten Fehler
  innerhalb einer Minute bricht es wie bisher ab. Mit einem absichtlich ausgelösten Fehler getestet, nicht unter Windows.

## 31.12.2026: Aussagen an die Streckenstudie angepasst

- Die Studie zeigt, dass auf leichten Strecken Versuch 1 oft schon eine Runde schafft. Die Texte im Spiel sagen jetzt
  „meist“ statt „fast immer“ und „mindestens eines von 50“. Statt engerer Kurven empfehlen sie Links- und Rechtskurven,
  weil die Wirkung enger Kurven nicht getrennt belegt ist.
- `studie.md`: Anteil in Versuch 1 nach Richtungswechseln getrennt, Kennwerte als nicht vorab registriert bezeichnet,
  Grenzen genauer.

## 31.12.2026: Stolperstellen für Besucher

Gefunden beim Durchspielen aller Stationen mit programmierten Eingaben (nicht mit echten Besuchern).

- Esc führt ins Menü, beendet wird nur im Menü. Vorher schloss Esc von jedem Bild aus das Programm.
- Z „zur 1. Runde“ übersprang den Versuch mit der ersten Runde. Er wird jetzt vorab berechnet und dann gezeigt.
- Nach der ersten Runde steht in der Einblendung „Weiter: Taste E“.
- Beim Vorfahren stehen die Tasten groß auf der Strecke, solange die Startampel läuft. Die Warnung „Zu wenige
  Beispiele“ verschwindet, sobald es reicht.
- Duell: „raus“ steht erst da, wenn das Auto draußen ist.
- Das Eltern-Kind-Bild kommt nach Versuch 2 und nach der ersten Runde, nicht mehr bei jedem Rekord.
- Der Hinweis zu den Familienfarben steht oben statt unter dem Z-Knopf.
- Station 3 meldet nach dem Malen, dass die eigene Strecke gespeichert ist.

## 31.12.2026: Robustheit am Stand

- Auf Bildschirmen schmaler als 1360 oder niedriger als 850 Pixel startet das Programm im Vollbild (F schaltet um), sonst fehlt die Tastenleiste.
- Kamera fällt aus: Nach 30 fehlgeschlagenen Bildern wird sie neu geöffnet, statt ein eingefrorenes Bild zu zeigen.
- Nach 3 Minuten ohne Eingabe geht es auch beim Malen, Scannen und beim Duell-Ergebnis zurück ins Menü.
- Gesperrte Datei beim Malen und unlesbares Foto geben eine Meldung statt eines Absturzes. `train.py --zeige` nimmt ohne
  lesbares `bestes_netz.pkl` das feste Netz.
- Ziffernblock wählt auch in den Menüs. `messungen.py` meldet unbekannte Namen.
- Nicht unter Windows und nicht mit echter Kamera geprüft.

## 31.12.2026: Bilder der Anleitung und Ergebnistabelle im Duell

- Alle Bilder in der README wurden aus dem aktuellen Programm neu aufgenommen (mit dem simulierten Fahrer, nicht mit
  einem Menschen). Die alten zeigten frühere Texte und Farben.
- Duell: In der Tabelle rechts liefen „raus: 8 %“ und „Runde 11,3 s“ ineinander. In der Tabelle steht die Zeit jetzt ohne
  das Wort „Runde“. Die Schilder ausgeschiedener Autos liegen über den anderen, damit „ist raus“ lesbar bleibt.
- Station 1, Abschlussbildschirm: „alle fliegen raus“ heißt jetzt „fast immer fliegen alle raus“, weil Versuch 1 reiner
  Zufall ist.
- Nachprüfung: Bild zu Station 1 passte nicht zur Unterschrift und wurde neu aufgenommen (erste Runde in Versuch 7).
  Namensschilder weichen einander aus. Die Punktezahl im Kasten wird wie am Auto gerundet. README: Nicht jede Station
  endet mit Taste E.

## 31.12.2026: „Punkte fürs Fahren“ auf eigener Strecke

Die gemalte Strecke bekommt kurz nach dem Start dieselbe runde Fläche wie unsere, dann wird live trainiert. In einem Test mit 16 zufälligen
glatten Strecken kreisten die Autos am Ende bei 15; sonst sagt das Spiel das und zeigt die Aufzeichnung.

## 31.12.2026: Standbetrieb

- Nach 3 Minuten ohne Maus und Tasten auf einem Auswahl- oder Textbild geht es ins Menü, Netz und Strecke des vorigen Besuchers werden vergessen.
- Streckenbilder werden so geladen, dass Umlaute im Ordnerpfad unter Windows nicht stören (nachgestellt, nicht auf Windows geprüft).
- Malen in Station 3 überschreibt die Strecke aus Station 1 nicht mehr.
- Dauertest: 6 × 8 Minuten zufällige Tasten und Klicks ohne Absturz; dabei gefunden: F stürzte ab, wenn der Bildschirmtreiber kein Vollbild kann.

## 31.12.2026: Dritte Prüfrunde

- Lange Kurven: Der Neustart nach 5 Streckenpunkten lag teils mitten in der Kurve. Eine getippte Kurve wird jetzt bis zu ihrem Ende geübt.
- Vor dem Neustart steht das Auto schon sichtbar an der Startlage, mit Meldung.
- Duell: Üben löscht das Ergebnis bei gleicher Fahrzeit nicht mehr, es steht als „vor dem Üben“ da. War das alte Netz besser, steht das im Titel.
- Sätze berichtigt, die nicht zum Spiel passten (u. a. „mehr als doppelt so viel“, „10 bis 30 Sekunden“).

## 31.12.2026: Üben beginnt nach 5 Streckenpunkten von vorn

Wer sauber fährt, crasht beim Üben selten und war den größten Teil der Zeit weit hinter der Stelle. Jetzt geht es nach 5 Streckenpunkten
(oder einem Crash) wieder an der Stelle los. Gemessen: 163 statt 123 von 176 Stellen nach zwei Runden. Grenzen: [`messungen.md`](messungen.md).

## 31.12.2026: Zweite Prüfrunde

- **Einseitig und Auswendig:** Statt eines einzelnen Autos fahren acht mit demselben Netz nacheinander los, leicht verschieden aufgestellt.
  Gemessen in einem Durchlauf: Rot rechtsherum und auf der neuen Strecke 0 von 8, Grün 8 von 8. Ein Netz ist deterministisch; die acht Autos
  zeigen nur, dass das Ergebnis nicht an einer einzigen Startlage hängt.
- **Üben:** Vorher wählt man 15, 30 oder 60 Sekunden je Runde. Die geübte Kurve ist markiert. Bleibt das alte Netz das beste, steht das da,
  auch wenn es die Runde schafft.
- **Lesbarkeit:** Sortier-Karten ohne Überlappung, Punktekurve ohne Schrift auf den Balken, kürzere Auswahlknöpfe.

## 31.12.2026: Prüfdurchlauf und Korrekturen

Alle Stationen mit Tastatureingaben ohne Fenster durchgespielt (keine Abstürze). Korrigiert:

- Üben einer getippten Kurve: Kam die KI nicht bis dorthin, begann das Üben an ihrer Crashstelle. Jetzt beginnt es an der gewählten Kurve.
- Bleibt nach dem Üben der alte Netzstand der beste (im Test 31 von 117 Fällen nach einer 10-s-Runde), sagt das Spiel das jetzt.
- Nach dem Üben heißt es „Vor dem Üben“ statt „Ohne Lernen“, die Runden sind „weitere“ Lernrunden.
- Z im Eltern-Bild übersprang das Training; E/N dort verlor den gerade gezeigten Versuch.
- Eltern-Bild: gleiches Elternteil nur einmal, abgeschaltete Verbindungen getrennt gezählt, Gas oben wie im Seitenstreifen.
- Station 3: verdeckte Zeile im Intro; Auflösung „Einseitig“ auf eigener Strecke sagt, wenn beide Netze scheitern.

## 31.12.2026: Station 3 lernt live, Strecke selbst malen

**Problem.** „Falsch belohnt“ sah aus wie ein abgespieltes Video: Sprünge von Versuch 1 zu 4 zu 20, ein einzelnes blaues Auto daneben.

**Änderung.** Das Experiment heißt „Punkte fürs Fahren“ und trainiert beim Zusehen: 50 Autos, 20 Versuche, neue Zufallszahlen, rund 15 s
Rechenzeit mit Balken je Versuch. Gezeigt werden Versuch 1, der erste mit Kreisen und der letzte. Kreist am Ende keines, wird das gesagt und die
Aufzeichnung gezeigt. Das blaue Vergleichsauto ist weg. „Auge zu“ und „Einseitig geübt“ laufen auf Wunsch auf einer selbst gemalten Strecke.
Schlussmeldungen richten sich jetzt nach dem, was wirklich passiert ist.

## 31.12.2026: Station 1 zeigt, wie ein Gehirn entsteht, und hört nach 30 Versuchen auf

**Problem.** Man sah, dass die Autos besser werden, aber nicht wie. Das Training lief ohne Ende.

**Änderung.** Nach Versuch 2, 3 und jedem neuen Rekord erscheint das beste Kind mit seinen beiden Eltern: wie weit jeder kam und welche
Verbindungen sich geändert haben (`eltern.py`, die Daten stammen aus dem laufenden Training). Nach 30 Versuchen endet Station 1 und sagt, in
welchem Versuch die erste ganze Runde gelang (Versuche mal 50 Autos).

**Warum 30.** Gemessen: erste ganze Runde nach 6 bis 21 Versuchen, in 29 von 30 Läufen innerhalb von 40.

## 31.12.2026: Kurve üben wirkt jetzt

**Problem.** Eine Kurve mehrmals sauber vorgefahren, und die KI flog trotzdem an derselben Stelle raus.

**Ursache.** Kein Programmierfehler, sondern der Aufbau: Geübt wurde ab der Straßenmitte. Die KI kommt aber schief an und kennt diese Lage nicht.
Außerdem lernte das Netz jedes Mal von vorn mit denselben Zufallszahlen, die wenigen neuen Beispiele gingen unter.

**Änderung.** Beim Üben übernimmt man von der KI, kurz bevor es schwierig wird, in ihrer Lage. Danach lernt das Netz weiter statt neu, und der
beste Zwischenstand wird behalten. Nach jeder Runde Üben wählt man „Länger üben" oder „Reicht". Gleich im Duell.

**Wirkung** (Testfahrer): Stelle nach zwei Runden in 163 von 176 Fällen geschafft statt in 41 (stark vom angenommenen Fahrer abhängig). Tabelle: [`messungen.md`](messungen.md).

## 31.12.2026: Station 2 lesbar, Sortieren erklärt

**Problem.** In der Erklärung zu Station 2 lag die blaue Zeile mit den Fachbegriffen (k-Means, Netz) unter den Knöpfen und war nicht lesbar.
Beim Sortieren stand nicht da, wozu es gut ist.

**Änderung.** Kürzere Sätze, die Fachzeile liegt jetzt frei über den Knöpfen. Die Gruppenkarten haben größere Überschriften und sagen, was die
Balken sind. Unten steht, wozu sortiert wird: als Vergleich, was eine KI ohne Antworten findet (unüberwachtes Lernen), bevor sie mit Antworten lernt.

## 31.12.2026: Kurven mit Nummern

**Problem.** Eine Kurve üben ging nur über das Anklicken eines Startpunkts. Besucher sahen nicht, welche Kurve gemeint ist, und im Duell ging es gar nicht.

**Änderung.** `kurven.py` findet die Kurven aus den 40 Streckenpunkten (Knick je Punkt ab 10 Grad in eine Richtung, zusammen ab 60 Grad; eigene
Schwellen) und nummeriert sie ab dem Start. Zahl tippen = diese Kurve neu üben, in Station 2 (nach der Fahrt der KI) und im Duell (nach dem
Rennen nach 20 Versuchen). Gestartet wird 4 Punkte vor der Kurve, wie beim Vorschlag nach einem Crash. Im Duell lernt nur das eigene Netz neu; die
Vergleiche mit dem alten Netz fallen dann aus der Tabelle.

**Grenze.** Ob das Üben hilft, ist nicht garantiert (Messung in Station 2: nur 8 bis 11 von 23 gescheiterten Netzen kamen danach ins Ziel).

## 31.12.2026: Duell mit gleicher Fahrzeit

**Problem.** NEAT übte im Duell im Median 63 Minuten (alle Autos zusammen), der Vorfahrende 30 Sekunden. Der Vergleich zeigte deshalb nur NEAT
nach sehr viel Übung.

**Änderung.** Die Fahrzeit ist wählbar, in Station 2 und im Duell: 30 Sekunden oder 1 bis 5 Minuten (Uhr, in Zeitlupe). Nach dem Lernen kann man
mit „Neu vorfahren“ (Taste V) von vorn beginnen und eine andere Zeit wählen. NEAT übt zuerst genau so lange, alle Autos zusammengezählt. Dann kommt das
erste Rennen. Danach übt NEAT weiter bis Versuch 20 und fährt noch einmal gegen dasselbe Netz, dann auf einer neuen Strecke.
Die Tabelle am Ende zeigt NEAT kurz, NEAT lang und das eigene Netz nebeneinander.

**Wirkung.** Bei gleicher Fahrzeit (bis 3 Minuten) kommt das Netz aus Beispielen in 240 von 240 Rennen weiter (4 und 5 Minuten: je 59 von 60). Nach 20 Versuchen ist NEAT schneller
(Median 7,9 gegen 13,6 s). Messung: [`messungen.md`](messungen.md), Duell.

## 30.12.2026, Abend: Station 2 lernt zuverlässig, Duell, Zeitraffer

### Station 2: Das Netz lernt jetzt die Taste, nicht die nachlaufende Lenkung

**Problem.** Beim Selbstfahren scheiterte das Netz oft schon in der ersten Kurve, auch nach dem Üben dieser Kurve. Die bisherigen
Testfahrer zeigten das nicht, weil sie genau nach den 5 Augen lenken, die auch das Netz sieht. Ein neuer Testfahrer, der wie ein Mensch auf die
Straße vorausschaut, macht den Fehler sichtbar: 12 von 300 Runden.

**Ursache.** Gespeichert wurde nicht die Taste, sondern die weiche Lenkung, die ihr hinterherläuft. Sie kommt zu spät und ist im Schnitt zu
schwach. Dazu kommt: Der Mensch sieht die Kurve früher als das Netz mit seinen 5 Abständen von jetzt. Mehr Fahrzeit half nicht (120 s: 5 von 300).

**Änderung.** Lernziel ist die Taste, die 3 Bilder (0,05 s Spielzeit) später gedrückt wird. Jedes Beispiel kommt auch gespiegelt dazu
(Data Augmentation). 200 statt 100 Lernrunden.

**Wirkung.** 277 von 300 Runden, auch mit nur 10 Sekunden Vorfahren 272. Alle Vergleiche: [`messungen.md`](messungen.md), Station 2.

### Neu: Duell NEAT gegen das Netz aus Beispielen (`duell.py`)

Beide lernen auf derselben Strecke. Verglichen wird, was das Lernen gekostet hat, wer schneller fährt und wer eine unbekannte Strecke schafft.
Jeder Vergleich lässt sich in `duell.VERGLEICHE` einzeln abschalten. Sind alle aus, verschwindet das Duell aus dem Menü.

### Zeitraffer und Springen

Leertaste halten: sechsfaches Tempo, man sieht weiter alles, beim Loslassen geht es normal weiter. Z springt in Station 1 bis zur ersten ganzen
Runde, danach je 10 Versuche weiter, in Station 2 und im Duell ans Ende. Gerechnet wird in jedem Fall dasselbe.

### Station 1 und Strecke

- Die graue Linie (Durchschnitt aller 50 Autos) bleibt beschriftet. Vorher verschwand die Legende nach der ersten ganzen Runde.
- Die Straße gibt es schmal (32 Pixel), normal (40) und breit (56), beim Malen und beim Scannen.

### Station 3

- **Einseitig, Auswendig:** Vor dem Tipp steht, wer Rot und Grün sind und woraus sie gelernt haben. Es fährt immer nur ein Auto. Fliegt Rot raus,
  bleibt das Bild stehen, erst danach fährt Grün. Vorher fuhr Grün weiter und wirkte wie das rausgeflogene Auto. Das Ausrollen ins Gras
  ist nur gezeichnet, der Crash zählt am Straßenrand.
- **Falsch belohnt:** Der Punktestand steht am besten Auto. Einblendungen zeigen, wann Blau im Ziel ist und wann Gold mehr Punkte hat.
- **Auge zu:** Danach kann man alle Augen beliebig lange selbst an- und ausschalten.
- **Auswendig:** Beispiel aus der Praxis: Netze für Lungenentzündung waren in 3 von 5 Vergleichen auf Röntgenbildern fremder Krankenhäuser
  schlechter (Zech u. a. 2018, PLOS Medicine 15(11), e1002683).

## 30.12.2026 abends: Scan bei Gegenlicht

**Problem.** Vor einer echten Laptop-Kamera wurde das Blatt erkannt, die Strecke aber nicht. Auf dem gespeicherten Kamerabild sieht
man drei Ursachen: Hinter dem Blatt ist ein helles Fenster, das Blatt ist also dunkler als der Hintergrund. Von der Rückseite scheint
Druck durch, und das Blatt hat eine Falte. Die alte Suche nahm das hellste Viereck als Blatt und verwarf die Strecke, sobald
andere Striche im Bild lagen.

**Änderung.**

- Die Linie wird im ganzen Kamerabild gesucht, ohne den Blattrand zu brauchen, bei mehreren Schwellen von kräftig bis blass.
- Jeder geschlossene Ring bekommt eine Note aus drei Fragen: Liegen die Striche auf dem Ring? Ist er rundherum gezeichnet? Ist auf
  beiden Seiten dasselbe Papier? Genommen wird er ab 0,85.
- Das Blatt wird zusätzlich als glatte Fläche mit Kanten gesucht, egal ob es heller oder dunkler ist als der Hintergrund.
- Die letzten 5 nicht erkannten Bilder bleiben auf dem Rechner (`scan_fehler.png` bis `scan_fehler_5.png`, nicht im Repo).

**Wirkung.** Das echte Kamerabild wird erkannt. Dazu 460 nachgestellte Bilder: Aus dem echten Bild wurde die Linie entfernt und durch
zufällige Zeichnungen mit verschiedenen Stiften, Lücken, Abständen und Helligkeiten ersetzt.

| Zeichnung | erkannt |
|---|---|
| Filzstift, Marker, Kuli, rot, grün, unscharf, verwackelt, schräg, dunkel, kleine Auflösung | 260 von 260 |
| Bleistift | 40 von 40 |
| Bleistift, sehr blass | 19 von 20 |
| Strich mehrfach nachgezogen oder überlappendes Ende | 80 von 80 |
| Lücke im Strich, Filzstift | 18 von 20, zweimal an der Lücke ungenau |
| Lücke im Strich, Bleistift | 17 von 20 |

Bei weit entferntem Blatt sind es 17 von 20. Verdeckt ein Finger die Linie, wird nur selten etwas erkannt (2 von 20),
aber keine falsche Strecke. Leeres Blatt, Text, offene Linie und Zimmer ohne Blatt geben eine Fehlermeldung.

**Grenze.** Alle Bilder stammen aus einem Raum und von einer Kamera.

## 30.12.2026: Scan ohne Vorlage

**Problem.** Der Scan brauchte die gedruckte Vorlage mit vier Markern. Mit einer Laptop-Kamera wurden sie nicht erkannt, und eine
Zeichnung auf normalem Papier ging gar nicht.

**Lösung.** Zuerst wird die Linie direkt im Kamerabild gesucht: Linien-Filter in 16 Richtungen, dann die größte geschlossene Linie, auf
deren beiden Seiten dasselbe helle Papier liegt. Den Blattrand braucht es dafür nicht. Das ist wichtig, weil ein weißes Blatt vor
einer weißen Wand kaum einen Rand hat und Finger ihn verdecken. Ist die Linie zu blass, wird das Blatt gesucht und gerade gerückt.
Die Strichstücke werden dann zu einem Ring verbunden (kurze, glatte Lücken zuerst, danach 2-opt). Gerade Falten von Rand zu Rand
werden vorher entfernt. Die Vorlage mit Markern geht weiter.

**Geprüft** mit nachgestellten Kamerabildern aus einem Foto einer echten Zeichnung:

| Stift | Bedingungen | erkannt |
|---|---|---|
| dunkel | 1280×720, gehalten, 5 Wandfarben, je 6 Lagen | 30 von 30 |
| dunkel | gespiegelt, dunkel, unscharf, 640×480 | 6 von 6 |
| blasser Bleistift | Originalfoto, Full HD, 1280×720 quer | 4 von 4 |
| blasser Bleistift | klein im Bild, dunkel oder 640×480 | 0 von 4 |

Die nicht erkannten Bilder geben eine Fehlermeldung und keine falsche Strecke. Mit einer echten Laptop-Kamera ist es noch nicht geprüft.

## 30.12.2026: Drei Stationen überarbeitet

### Station 1: eine Fahrt pro Versuch, und die sieht man

**Problem.** Jedes Auto fuhr pro Versuch viermal, drei Fahrten davon unsichtbar. Man sah also nur ein Viertel des Trainings. Dass
Versuch 1 reiner Zufall ist, ging in unter einer Sekunde vorbei.

**Änderung.** Ein Versuch ist eine Fahrt. Versuch 1 läuft in Zeitlupe, jedes Auto zieht eine Spur. Danach zählt ein Standbild, wie viele
nach links, geradeaus und nach rechts fuhren. Mit W würfelt man neue Gehirne aus.

**Preis.** Weniger Abwechslung beim Üben: Auf fremden Strecken schaffen die Netze 320 von 420 Runden statt 139 von 140. Die
Erklärung im Spiel sagt deshalb „oft auch auf fremden Strecken, aber nicht immer“. Die erste ganze Runde kommt nach 6 bis 21
Versuchen (Median 9).

### Station 2: ab einer gewählten Stelle neu üben

**Problem.** Man konnte nur einmal vorfahren und danach mitlenken, während die KI fuhr. Beim Mitlenken folgt das Auto nicht den eigenen
Tasten, das verwirrt.

**Änderung.** Nach der Fahrt der KI klickt man eine Stelle der Strecke an, fährt ab dort bis zu 10 Sekunden Spielzeit, und ein neues Netz
lernt aus allen Beispielen. Vorgeschlagen wird ein Start 4 Punkte vor dem Crash. Das Netz startet beim Neulernen mit denselben
Zufallszahlen, für jeden Besucher aber mit anderen.

**Wirkung.** Von 55 gescheiterten Netzen schafften danach 50 die Runde. Übt man gleich lang ab dem Startstrich, sind es 3.

### Station 3: vier kurze Experimente statt Schummel-Modus

**Problem.** Mit der alten Schummel-Belohnung (Punkte fürs Nicht-Crashen) fuhren die Autos nur langsamer. Auf der schmalen Straße konnten
sie gar nicht kreisen. Das Netz beim Augen-Zuhalten brauchte einige Augen nicht, deshalb wirkte das Abschalten beliebig. Beides lief
ohne Ende weiter.

**Änderung.** Jedes Experiment läuft gleich ab: tippen, 10 bis 30 Sekunden zusehen, Auflösung mit Erklärung.

- **Falsch belohnt:** 1 Punkt pro Meter. Die Autos drehen Kreise, in 30 von 30 Trainings.
- **Auge zu:** Das Auto fährt zur blinden Seite, weil das Auge „alles frei“ meldet. Neues, ausgesuchtes Netz.
- **Einseitig geübt:** nur Linkskurven geübt, erste Rechtskurve geht schief.
- **Auswendig gelernt:** Das Netz kennt nur seinen Ort. Wird eine Kurve verlegt, fährt es die alte Straße.

**Warum abgespielt und nicht live trainiert?** Das Training dauert zu lange für einen Besuch, und ob es klappt, hängt vom Zufall ab. Im
Spiel steht deshalb immer „Vorher trainiert, hier abgespielt“.

## 30.12.2026: Lernen langsamer und sichtbar

Dieser Stand ist vom Vormittag des 30.12., noch mit vier Fahrten je Versuch, Mitlenken und Schummel-Belohnung. Was davon heute gilt,
steht im Abschnitt darüber und in [`messungen.md`](messungen.md).

### Station 1 (NEAT): kleinere Startgewichte und kleinere Mutationen

**Problem.** Mit den alten Einstellungen fuhr das erste Auto schon nach 1 bis 6 Versuchen (Median 3) eine ganze Runde.
4 von 2000 zufälligen Startnetzen schafften die Strecke ganz ohne Lernen. Zuschauer sahen dadurch kaum, dass gelernt wird.

**Ursache.** Zwei Einstellungen wirken zusammen. Mit großen Startgewichten lenken manche Zufallsnetze schon kräftig, einige
davon zufällig in die richtige Richtung. Mit großen Mutationen findet die Evolution von dort schnell eine brauchbare
Lenkung. Einzeln geändert bringt das wenig (`messungen.py bremse`, je 30 Läufe, Versuche bis zur ersten ganzen Runde):

| Einstellung | Median | kleinster bis größter Wert |
|---|---|---|
| beides groß (vorher) | 3 | 1 bis 5 |
| nur Startwerte klein | 5 | 2 bis 8 |
| nur Mutationen klein | 3 | 1 bis 10 |
| beides klein (gewählt) | 8,5 | 5 bis 14 |

Dass am Ende gleich eine ganze Runde klappt und nicht nur eine halbe, liegt am Aufbau: Das Netz sieht keine Orte, nur
5 Abstände. Eine Lenkregel, die durch viele Kurven führt, führt oft auch durch die nächste.

**Änderung** (`config-neat.txt`, für Gewichte und Schwellenwerte gleich):

| Einstellung | vorher | jetzt |
|---|---|---|
| Streuung der Startwerte (`init_stdev`) | 1,0 | 0,2 |
| Größe einer Mutation (`mutate_power`) | 0,5 | 0,2 |
| Anteil neu ausgewürfelter Werte (`replace_rate`) | 0,1 | 0,02 |

**Wirkung** (je 10 Läufe auf `track2`, damals noch vier Fahrten je Versuch):

| | vorher | jetzt |
|---|---|---|
| Zufallsnetze, die ohne Lernen eine Runde schaffen | 4 von 2000 | 0 von 2000 |
| bestes Auto in Versuch 1 (Median) | 11 % der Strecke | 8 % der Strecke |
| erste ganze Runde nach | 1–6 Versuchen, Median 3 | 5–11 Versuchen, Median 8,5 |
| 7 unbekannte Strecken, vorwärts und rückwärts | 140 von 140 | 139 von 140 |

**Nachteil.** Man schaut länger zu, bis die erste Runde gelingt: im Median 48 statt 27 Sekunden
(eigene 10 Läufe, dort 5 bis 13 Versuche).

**Einordnung.** Die Werte sind so gewählt, dass man das Lernen sehen kann. Schneller lernt NEAT mit den alten Werten.

### Station 1: Übungsfahrten zeigen statt nur nennen

**Problem.** Nach jeder sichtbaren Fahrt stand auf einem Kasten nur „Jetzt: rückwärts“ und „noch unterwegs: 36 von 50“. Das
war missverständlich: Kein Auto fährt im Rückwärtsgang, es fährt die Strecke in der anderen Richtung.

**Änderung.** Drei kleine Strecken zeigen die Fahrten „Andersherum“, „Enge Straße“ und „Eng und andersherum“. Ein Pfeil zeigt die
Fahrtrichtung, Punkte zeigen die Autos live. Das Lernen selbst ist unverändert.

**Warum es die Fahrten gibt.** Mit ihnen schaffen die Netze auf fremden Strecken 139 von 140 Runden, ohne sie 122 von 140.

### Station 2 (neuronales Netz): die Autos zeigen den Zwischenstand

**Problem.** Während das Netz lernte, sah man nur eine Fehlerkurve. Was der Fehler fürs Fahren bedeutet, blieb unklar.

**Änderung.** Alle 10 Lernrunden fährt ein Auto mit einer Kopie des Netzes los, so wie es in diesem Moment ist
(0, 10, 20 … 100 Lernrunden). Die Zahl am Auto nennt die Lernrunden, ein Balken zeigt, wie weit es kam.
Es sind die echten Zwischenstände desselben Netzes, nichts davon ist nachgestellt.

**Messung** (3 programmierte Testfahrer, je 20 Läufe): ohne Lernen 0 von 60 ganzen Runden, nach 10 Lernrunden 0,
nach 30 Lernrunden 3, nach 100 Lernrunden 54.

### Station 2: 100 statt 1500 Lernrunden

**Grund.** Mit 100 Lernrunden fährt das Netz besser als mit 1500: 54 gegen 20 von 60 Runden, mit anderen Testfahrten und
Startgewichten 56 gegen 16 von 60 (Fisher-Test p < 0,001). Der Fehler sinkt nach 100 Lernrunden trotzdem weiter, auch auf
einer Fahrt, die das Netz nie gesehen hat. Den Tasten ähnlicher zu werden heißt also nicht, besser zu fahren.
Woran das liegt, ist nicht untersucht.

**Folge für das Mitlenken.** Mit 100 Lernrunden reichen 30 Sekunden Vorfahren meist schon (19 / 20 / 15 von 20), mit
Mitlenken sind es 20 / 20 / 20. Gleich lang weiter vorfahren (60 Sekunden) bringt ebenfalls 20 / 20 / 20. Mitlenken ist also
nicht messbar besser als mehr Vorfahren. Den großen Vorsprung des Mitlenkens gab es nur bei 1500 Lernrunden (10 / 9 / 1 ohne,
20 / 14 / 13 mit).

### Station 2: Beispiele kurz vor einem Crash der KI

Drückt man beim Mitlenken nichts, wird gespeichert, was die KI selbst tut („passt so“). Kurz vor einem Crash war das aber
falsch. Diese Beispiele fallen jetzt weg. Zusammen mit den 100 Lernrunden
kommt der faule Testfahrer auf 120 von 120 Runden (vorher 54). Wie viel davon an den gelöschten Beispielen liegt, ist nicht
getrennt gemessen.

### Station 2: ein Beispiel beim Lernen zeigen

Neben dem Netz steht ein festes Beispiel aus der eigenen Fahrt. Der Ring zeigt, wie der Besucher gelenkt hat, der Punkt, was
das Netz antwortet. Beim Lernen wandert der Punkt zum Ring. So sieht man, was mit „Fehler“ gemeint ist.

### Station 2: „Fertig“ erst nach 10 Sekunden Spielzeit

Vorher ging es nach 2 Sekunden. Damit schafft das Netz nur 10 von 60 Runden, nach 10 Sekunden 53 von 60.

### Station 3: Erklärung zum Schummeln berichtigt

Vorher stand dort „Langsam ist am sichersten“. Das war nicht belegt. Der Grund steckt in der Belohnung: Jede Sekunde Fahrt gibt
Punkte, im Ziel endet die Fahrt. Wer schnell ist, sammelt weniger.

### Weitere Änderungen

- „Fehler lernt die KI mit“ heißt jetzt „kann die KI mitlernen“. Mit 100 Lernrunden ist der Unterschied nicht mehr
  eindeutig (15 gegen 19 von 20 Runden, Fisher-Test p = 0,18).
- Die Farben der Arten werden nur erklärt, wenn es mehr als eine Art gibt. Meist ist es eine.
- „Missionen“ heißen „Stationen“, `missionen.py` heißt `stationen.py`.
- Die Erklärung neben der Strecke passt sich an: zuerst „nur Zufall“, dann warum die Autos besser werden, dann warum die
  ganze Runde klappt.
- „Letzte Strecke“ in Station 1 beginnt mit neuen Zufallsnetzen. Vorher fuhren schon trainierte Autos los.
- Alle Messungen zu NEAT und zum Nachmachen sind mit den neuen Einstellungen wiederholt.
- `referenz_netz.pkl` (Station 3 und Menü) ist unverändert. Es stammt vom 21.12. und wurde mit den alten Werten trainiert.

## 29.12.2026: Lerntempo geprüft

**Frage.** Lernt das Netz in Station 2 wirklich erst aus den Beispielen, oder war es vorher schon fertig?

**Ergebnis.** Es startet mit Zufallszahlen, geladen wird nichts. Ohne Lernen schafft es 0 von 60 Runden, mit zufällig
vertauschten Antworten ebenfalls 0 von 60. Ein Grund für das Tempo dürfte sein, dass es nur 66 Zahlen
hat und in jeder Lernrunde bis zu 1800 Beispiele sieht.

**Bei NEAT** besteht ein Versuch aus 200 Fahrten (50 Autos, je 4 Fahrten). Was nach wenigen Versuchen aussieht, sind
mehrere Minuten Fahrzeit aller Autos zusammen.

**Gestrichen**, weil nicht belegt: „Die KI wird höchstens so gut wie ihr Vorbild.“
