# Code-Audit klecks-key, 10.12.2026, Stand a438b90

## Urteil
Das Repo ist wartbar. Die Aufgaben sind klar auf kleine Dateien verteilt, und die Importe folgen dem Bild in `ARCHITECTURE.md` bis auf wenige Stellen (Fund 9). Keine Funktion und keine Datei überschreitet eine Grenze. Die 99 Tests, die ohne Grafikkarte laufen, sind grün; die Tests mit Karte (`tests/test_card.py`) liefen für dieses Audit nicht.

Am meisten kosten heute zwei Dinge: ein alter zweiter Eingang, den kein Programm mehr benutzt, und Angaben eines Auftrags, die an vielen Stellen einzeln gelesen werden. Einen Vergleich gibt es nicht, es ist das erste Audit.

## Kennzahlen
| | letztes Audit | jetzt |
|---|---|---|
| Quelldateien | – | 21 |
| Einträge in der Bestandsliste | – | 0 (es gibt keine `structure.baseline`, keine ist nötig) |
| größte Datei (Zeilen) | – | 666 (`tests/test_service.py`); im Programm selbst 435 (`klecks_key/service.py`) |
| längste Funktion (Zeilen) | – | 42 (`main` in `klecks_key/serve.py`) |

## Funde

### 1. Der alte Eingang der Rechenschleife wird von keinem Programm mehr benutzt.
Die Schleife, die das Modell über die Bilder führt, lässt sich auch ohne den Dienst als eigenes Programm starten. `ARCHITECTURE.md` begründete das im geprüften Stand mit Klecks, das diesen Eingang noch brauche. Das stimmte nicht: Klecks hatte eine eigene Kopie der Schleife und spricht seit dem 10.12.2026 mit dem Dienst. Hier ruft nur noch ein Test den Eingang auf.

**Was es kostet:** Wer die Schleife ändert, muss Teile mitlesen und erhalten, die der Dienst nie nutzt: Freisteller, Schachbrett, Despill, Hinweisbild aus einer Datei, Fortschrittszeilen. Das Laden des Modells steht deshalb zweimal da. Der Dienst muss außerdem einzelne Teile der Schleife wieder abschalten.

**Vorschlag:** Den Eingang samt `protocol.py` entfernen, die Namen der beiden Ausgaben in `render.py` übernehmen und den Absatz unter „Known deviations“ streichen.

**Aufwand:** mittel.

**Risiko:** mittel. Der einzige Test, der die Ergebnisse des Dienstes mit der reinen Schleife vergleicht, benutzt diesen Eingang und braucht die Karte. Er muss zuerst so umgebaut werden, dass er die Schleife direkt aufruft.

Beleg:
- Eingang: `klecks_key/render.py:60-94`, `klecks_key/render.py:162-163`, `klecks_key/render.py:305-348`, `klecks_key/protocol.py:1-34`
- doppeltes Laden: `klecks_key/render.py:322-326` und `klecks_key/keeper.py:181-191`
- Abschalten im Dienst: `klecks_key/keeper.py:43`, `klecks_key/keeper.py:57-58`
- einziger Aufrufer: `tests/test_card.py:141-157`; daneben prüft `tests/test_render.py:63-84` das Hinweisbild aus einer Datei
- falsche Begründung: `ARCHITECTURE.md`, „Known deviations“, im Stand a438b90; Klecks heute: `Klecks/klecks/drivers/keyservice.py`

### 2. Wie viel Speicher ein Auftrag braucht, wird an zwei Orten gerechnet, und eine der Rechnungen läuft nie.
Laut `ARCHITECTURE.md` steht der Speicherbedarf nur in `plan.py`. Für ein Einzelbild setzt `keeper.py` die Formel aber selbst zusammen. Auch die Wahl, wie viele Bilder das Modell zusammen sieht, gibt es zweimal. Der Dienst nutzt die Fassung in `keeper.py`. Die in `plan.py` rufen hier nur Tests auf, und sie kommt zu anderen Ergebnissen: bei 20 GB in Full HD zu 48 statt 53 Bildern.

**Was es kostet:** Wer den Speicherbedarf neu misst, etwa für eine neue CorridorKey-Version, muss beide Orte finden. Die Tests prüfen dabei die Wahl, die der Dienst nicht trifft.

**Vorschlag:** Die Rechnung für das Einzelbild und die Wahl des Dienstes nach `plan.py` verschieben, die unbenutzte Wahl löschen und die Tests auf die benutzte umstellen.

**Aufwand:** klein.

**Risiko:** mittel, solange die Tests aus Fund 5 fehlen; mit ihnen gering. `plan.py` hat Tests ohne Karte, und die verschobenen Teile lassen sich dort ebenso prüfen.

Beleg:
- Bedarf: `klecks_key/plan.py:124-134` und `klecks_key/keeper.py:30`, `klecks_key/keeper.py:196-198`
- Wahl: `klecks_key/plan.py:137-142` (unbenutzt) und `klecks_key/keeper.py:254-259`
- Tests der unbenutzten Wahl: `tests/test_plan.py:92-106`
- Schrittweite der Fenster doppelt: `klecks_key/plan.py:133` und `klecks_key/keeper.py:238`

### 3. Die Angaben eines Auftrags werden an vielen Stellen einzeln gelesen, jede mit eigenem Vorgabewert.
Ein Programm schickt mit jedem Auftrag Angaben wie Größe, Auflösung oder Stärke des Hinweises. Keine Stelle liest und prüft sie einmal für alle.

Die Vorgabe für die Stärke des Hinweises steht im Code dreimal, und einmal ist sie schon anders. Der Ersatz ohne Modell (`--fake`, zum Entwickeln von Programmen) rechnet mit 1,0 und meldet dem Programm 0,95.

Weil niemand vorab prüft, fällt eine fehlende Angabe erst irgendwo in der Rechnung auf. Der Dienst hält deshalb drei allgemeine Fehlerarten immer für „die Frage war falsch“. Trifft ein eigener Programmfehler eine dieser Arten, bekommt das fragende Programm die Schuld.

**Was es kostet:** Eine neue Angabe oder ein neuer Vorgabewert berührt mehrere Dateien, und eine vergessene Stelle fällt nicht auf. Fehlermeldungen führen bei der Suche in die Irre.

**Vorschlag:** Einen Auftrag einmal in einen festen Typ mit allen Vorgaben lesen und prüfen, den `keeper.py` und `fake.py` gemeinsam benutzen; nur Fehler von dort heißen dann „falsche Frage“.

**Aufwand:** mittel.

**Risiko:** mittel. Für die Warteschlange gibt es gute Tests, für das Lesen der Angaben in `keeper.py` kaum (siehe Fund 5). Die genauere Fehlermeldung und die berichtigte Vorgabe im Ersatz ändern das Verhalten und gehören in einen eigenen PR.

Beleg:
- Vorgaben: `klecks_key/link.py:59-63`, `klecks_key/render.py:48`, `klecks_key/keeper.py:47-48`, `klecks_key/keeper.py:143`, `klecks_key/keeper.py:251`
- Abweichung: `klecks_key/fake.py:46` gegen `klecks_key/fake.py:22`
- weitere Lesestellen: `klecks_key/keeper.py:89`, `klecks_key/keeper.py:198`, `klecks_key/keeper.py:210`, `klecks_key/keeper.py:219`, `klecks_key/service.py:161`
- Fehlerarten: `klecks_key/service.py:187-194`; der Test `tests/test_service.py:311-316` hält das Verhalten fest

### 4. Ein einziges Merkmal „abgebrochen“ steht für mehrere verschiedene Dinge.
Jeder Auftrag trägt ein Merkmal `cancelled`. Es wird gesetzt, wenn das Programm abbricht, wenn es auflegt, wenn ein anderes Programm die Karte will, wenn der Auftrag abgelehnt wurde und auch, wenn er ganz normal fertig ist. Was wirklich geschah, steht in zwei weiteren Feldern, die jede Stelle richtig mitführen muss.

Das hat schon Korrekturen gekostet: Ein Programm bekam einen falschen Grund genannt (a8e6704), und das Log meldete ein Auflegen, das es nicht gab (4f05c8e).

**Was es kostet:** Jede neue Art, einen Auftrag zu beenden, verlangt, alle Stellen zu lesen, die das Merkmal setzen oder abfragen. Betroffen ist die Programmdatei, die am häufigsten geändert wird (9 von 13 Commits).

**Vorschlag:** Den Auftrag über eine einzige Funktion mit Grund beenden lassen, bei der der erste Grund gilt; „fertig“ wird ein eigener Zustand.

**Aufwand:** klein.

**Risiko:** mittel, weil mehrere Abläufe gleichzeitig darauf zugreifen. Das Verhalten ist aber gut durch Tests gedeckt (Abbruch, Auflegen, Freigabe der Karte).

Beleg:
- Felder: `klecks_key/service.py:101-104`
- gesetzt: `klecks_key/service.py:116-117`, `klecks_key/service.py:141`, `klecks_key/service.py:277`, `klecks_key/service.py:314-316`, `klecks_key/service.py:350`, `klecks_key/service.py:435`
- ausgewertet: `klecks_key/service.py:136`, `klecks_key/service.py:150-158`, `klecks_key/service.py:324-332`, `klecks_key/service.py:429-431`

### 5. Die Umrechnung zwischen Programm und Modell ist ohne Grafikkarte fast ungeprüft.
`keeper.py` verkleinert Bilder auf die Arbeitsgröße, vergrößert das Ergebnis, setzt Alpha und Vordergrund zusammen und versucht es bei vollem Speicher sparsamer noch einmal. Ohne Karte prüfen die Tests hier die Hinweise, das Aufräumen nach einem Fehler und das Laden. Das Umrechnen prüft nur der Test mit Karte, der sich bei belegter Karte selbst überspringt. Den zweiten Versuch bei vollem Speicher prüft kein Test. Eine automatische Prüfung auf dem Server (CI) hat das Repo nicht.

**Was es kostet:** Ein Umbau in dieser Datei, auch der aus Fund 2 oder 3, kann ein falsches Ergebnis liefern, ohne dass ein gewöhnlicher Testlauf es merkt.

**Vorschlag:** Vor Fund 2 und 3 Tests auf dem Prozessor ergänzen: Größe hin und zurück, Reihenfolge der Kanäle, falsche Datenmenge, zweiter Versuch bei vollem Speicher.

**Aufwand:** klein.

**Risiko:** keines, es kommen nur Tests dazu. Das Muster dafür gibt es in `tests/test_keeper.py` schon.

Beleg:
- ungeprüft: `klecks_key/keeper.py:94-110` (davon nur das Verkleinern und die falsche Datenmenge), `klecks_key/keeper.py:121-146`, `klecks_key/keeper.py:193-216`
- vorhandene Tests: `tests/test_keeper.py:50-64`, `tests/test_keeper.py:100-105`, `tests/test_keeper.py:157-163`
- nur mit Karte: `tests/test_card.py:108-120`, `tests/test_card.py:160-169`

### 6. Die größte Testdatei ist zugleich Werkzeugkasten für andere Tests und schaut dem Dienst ins Innere.
`tests/test_service.py` enthält die Tests der Warteschlange, die Tests des ganzen Programms und die Hilfen zum Starten und Verbinden. Die Tests des Logs holen sich diese Hilfen von dort. Das Verbinden als Programm ist viermal ausgeschrieben, das Überspringen der Lademeldung zweimal. An 20 Stellen lesen die Tests interne Felder des Dienstes, um auf einen Zustand zu warten.

**Was es kostet:** Die Datei wuchs bei 10 von 13 Commits und steht bei 666 von erlaubten 800 Zeilen. Wer den Dienst innen umbaut (Fund 4), muss Tests ändern, obwohl sich nach außen nichts ändert.

**Vorschlag:** Die Hilfen und das Warten auf einen Zustand in eine eigene Datei neben `tests/install.py` legen und die Tests des ganzen Programms abtrennen.

**Aufwand:** mittel, weil viel Text nur umzieht.

**Risiko:** gering, es ändern sich nur Tests.

Beleg:
- Hilfen: `tests/test_service.py:94-118`, `tests/test_service.py:620-634`, geholt in `tests/test_journal.py:8`
- Verbinden: `tests/test_service.py:77-83`, `tests/test_service.py:628-634`, `tests/test_service.py:641-647`, `tests/test_card.py:62-69`
- Lademeldung: `tests/test_service.py:108-111`, `tests/test_card.py:72-75`
- Blick ins Innere zum Beispiel: `tests/test_service.py:148`, `tests/test_service.py:284`, `tests/test_service.py:372-375`, `tests/test_service.py:399`, `tests/test_service.py:460-465`

### 7. Die Einrichtung führt die Liste der Modelle zweimal.
Eine Liste in `setup.sh` sagt, welche Modelldateien da sein müssen, eine zweite, wie viel Platz jede braucht.

**Was es kostet:** Kommt mit einer neuen CorridorKey-Version ein Modell dazu und wird die zweite Liste vergessen, zählt es ohne Meldung als 0 GB. Die Prüfung auf freien Platz lässt dann einen Download beginnen, der nicht passt.

**Vorschlag:** Die Größe direkt neben den Dateinamen in die erste Liste schreiben und die zweite streichen.

**Aufwand:** klein.

**Risiko:** gering. `tests/test_setup.py` prüft Fehlen und Platz; der Test liest die Liste aber aus dem Skript und muss mitgeändert werden.

Beleg: `setup.sh:26-32`, `setup.sh:91-102`, `tests/test_setup.py:58`, `tests/test_setup.py:171-186`.

### 8. Die Beschreibung der Nachrichten steht zweimal, und die zweite ist unvollständig.
`PROTOCOL.md` ist der Vertrag mit anderen Programmen. Der Kopf von `link.py` beschreibt dieselben Nachrichten noch einmal. Dort fehlen bei der Schätzung die Auflösung und der Speicheranteil. Dort und bei „Karte freigeben“ und „Dienst beenden“ fehlt die Kennung, die laut Vertrag jede Frage hat.

**Was es kostet:** Jede neue Angabe müsste an beiden Orten nachgetragen werden, und wer nur den Code liest, bekommt ein falsches Bild.

**Vorschlag:** Im Kopf von `link.py` nur den Aufbau einer Nachricht lassen und für die Inhalte auf `PROTOCOL.md` verweisen.

**Aufwand:** klein.

**Risiko:** keines, es ist nur Text.

Beleg: `klecks_key/link.py:3-21` (besonders `klecks_key/link.py:12-17`), `PROTOCOL.md`, Abschnitt „Jobs“.

### 9. Das Bild der Schichten zeigt drei benutzte Wege nicht.
`ARCHITECTURE.md` sagt, jeder Baustein benutze nur, worauf sein Pfeil zeigt. Auf die Speicherrechnung (`plan.py`) zeigt nur ein Pfeil von der Rechenschleife. Auch der Teil, der das Modell hält, und das Startprogramm benutzen sie direkt. Das Startprogramm benutzt außerdem die Nachrichten (`link.py`), auf die im Bild nur die Warteschlange zeigt. Ein vierter Weg, zu `protocol.py`, fällt mit Fund 1 weg.

**Was es kostet:** Wer sich an das Bild hält, sucht die Rechnung für den Dienst am falschen Ort; Fund 2 verschiebt noch mehr dorthin.

**Vorschlag:** Die drei Pfeile ins Bild aufnehmen. Das ändert den Abschnitt „Layers“ und braucht die Bestätigung des Eigentümers in Worten.

**Aufwand:** klein.

**Risiko:** keines, es ist nur Text.

Beleg: `klecks_key/keeper.py:23-24`, `klecks_key/serve.py:59-60`, `ARCHITECTURE.md`, Abschnitt „Layers“.

## Seit dem letzten Audit
Erstes Audit, es gibt keine früheren Funde. `ARCHITECTURE.md` nannte im geprüften Stand zwei bekannte Abweichungen, die jetzt in Fund 1 stehen; die Abweichung aus Fund 9 ist dort ergänzt.
