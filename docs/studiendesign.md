# Studiendesign: NEAT auf Strecken in vier Schwierigkeitsstufen

Stand 31.12.2026, Vorschlag. Noch nichts gebaut oder gemessen.

## Name

Simulationsstudie (kontrolliertes Experiment am Computer). In der Informatik heißt das Testen eines Verfahrens auf vielen Aufgaben **Benchmarking**.

- Faktor (das, was man verändert): Schwierigkeit der Strecke, 4 Stufen.
- Zielgröße (das, was man misst): Versuch der ersten ganzen Runde.
- Wiederholungen: mehrere Zufallsstarts je Strecke.

## Wie haben es andere gemacht?

| Arbeit | Was sie taten |
|---|---|
| [Togelius & Lucas 2005](https://web-archive.southampton.ac.uk/cogprints.org/5218/1/Togelius2005Evolving.pdf) | Netze per Evolution, eine Strecke, 10 Läufe |
| [Togelius & Lucas 2006](https://web-archive.southampton.ac.uk/cogprints.org/5219/index.html) | mehrere Strecken verschiedener Schwierigkeit, Übertragen auf andere Strecken (nur Zusammenfassung gelesen) |
| [Cardamone, Loiacono, Lanzi 2010](https://re.public.polimi.it/handle/11311/573616) | NEAT im Rennsimulator TORCS, 3 Strecken: lernen, umstellen, unbekannte Strecken (nur Zusammenfassung gelesen) |
| [Cobbe u. a. 2020 (Procgen)](https://arxiv.org/pdf/1912.01588) | Level automatisch erzeugen; "leicht" und "schwer" beschreiben die Erzeugung, einzelne Level streuen stark |
| [Bartz-Beielstein u. a. 2020](https://d-nb.info/1214641016/34) | Regeln fürs Benchmarking: vielfältige Aufgaben, Hypothese vorher, viele Läufe, einfacher Vergleich wie Zufallssuche |
| [Smith-Miles & Lopes 2012](https://www.cs.ubc.ca/labs/beta/EARG/stack/2012_ComputersAndOperationResearch_SmithMiles_MeasuringInstanceDifficulty.pdf) | Schwierigkeit hängt vom Verfahren ab; Merkmale der Aufgabe helfen, sie zu erklären |

## Ergibt 4 x 25 Sinn?

Ja, mit drei Änderungen.

1. **Stufen vorher an der Form festlegen, nicht am Ergebnis.** Wer "schwer" nennt, wofür NEAT lange braucht, und dann misst, dass NEAT auf schweren lange braucht, hat nichts gezeigt.
2. **Vergleich ohne Lernen mitmessen:** jedes Mal 50 neue Zufallsnetze, keine Auswahl, keine Kinder. Sie starten mit denselben kleinen Gewichten wie NEAT: Der Vergleich heißt also "NEAT gegen Anfangsnetze". Auf leichten Strecken klappt oft schon Versuch 1. Erst der Vergleich zeigt, was das Lernen bringt.
3. **Hypothese vorher aufschreiben:** "Je höher die Stufe, desto später die erste Runde."

## Vorschlag für die Stufen

Straßenbreite immer gleich.

| Stufe | Wechsel links/rechts | engste Kurve (Radius) |
|---|---|---|
| leicht | 0 | ab 75 px |
| mittel | 2 bis 4 | 60 bis 75 px |
| schwer | 6 bis 8 | 48 bis 60 px |
| sehr schwer | 10 und mehr | 35 bis 48 px |

- Grundlage: unsere 30 Strecken (0 bis 6 Wechsel, 59 bis 123 px) und die Teststrecke (14 Wechsel, 38 px).
- Die Grenzen sind gesetzt, nicht aus der Literatur.
- Ob der Generator die zwei schweren Stufen erzeugen kann, ist nicht getestet. Er muss dafür erweitert werden.
- In den 30 gemessenen Strecken zeigt sich ab 2 Wechseln in der Gegenprobe kaum ein Zusammenhang. Die oberen Stufen könnten sich nicht trennen. Die Hypothese wird deshalb nur an neuen Strecken geprüft.
- Die Streckenlänge wird mitgeschrieben und möglichst ähnlich gehalten.
- Zwei Merkmale ändern sich zusammen. Die Studie sagt dann nicht, welches von beiden wirkt.

## Ablauf

25 Strecken je Stufe, je 10 Zufallsstarts (jede Strecke eigene, NEAT und Vergleich dieselben), Grenze 40 Versuche, einmal mit NEAT und einmal ohne Lernen: 2000 Läufe. Zuerst je Strecke der Median, dann Vergleich der Stufen (25 Werte je Stufe, nicht 250) und Anteil gelöster Läufe. Gemalte Strecken bleiben eine eigene Gruppe.

## Andere Möglichkeiten

- **Ohne Stufen:** viele gemischte Strecken, Merkmal gegen Ergebnis auftragen. Mehr Information, schwerer zu erklären.
- **Nur ein Merkmal ändern** (z. B. nur Kurvenradius). Klare Ursache, weniger wie echte Strecken.
- **Übertragen:** auf leichten lernen, auf schweren testen. Zeigt, ob das Netz fahren gelernt hat.
