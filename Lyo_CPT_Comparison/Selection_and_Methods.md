# Bildauswahl und Vergleichsmethode: Lyo gegen CPT

## Auswertung der Ordner

Unter `H:\Daten Promotion Sicherung\SEM` liegen 80 Bilddateien: 74 TIFF und 6 PNG. Die Lyo-Dateien tragen die einheitliche Nennbezeichnung `20mg_50nm`; die CPT-Ablage enthält daneben andere Nanopartikelgrößen und -konzentrationen sowie einen zweiten, anders beschrifteten Aufnahmetermin. Für den direkten Vergleich sind nur die gemeinsamen `20mg_50nm`-Bilder geeignet. Eine Datei `bulk`, `inj` oder ein Ordnername reicht nicht aus, um unabhängige Proben-IDs abzuleiten.

Die Kontaktbögen unter `Review/` zeigen in den Lyo-Übersichtsbildern eine ungleichmäßige, lamellen- und faserartige Oberfläche mit lokalen Partikelansammlungen. Die ausgewählten Lyo-Bilder sind die nativen, kalibrierten TIFF-Aufnahmen bei 10 kx. CPT zeigt im nächstliegenden passenden Übersichtsmaßstab bei 20 kx ein feines, dichtes Netzwerk. Die Lyo-Bilder erfassen einen etwa doppelt so großen Bildausschnitt; CPT tastet mit rund 13,5 nm/px ungefähr doppelt so fein ab wie Lyo mit rund 27 nm/px.

Für den kuratierten Vergleich wurden sieben scharf fokussierte TIFF-Übersichtsbilder mit lesbarem Bildfeld und nativer Geräte-Kalibrierung gewählt:

- drei Lyo bulk: `_bulk_10kx_002`, `_bulk_10kx_006`, `_bulk_10kx_010`;
- zwei Lyo inj: `_inj_10kx_003`, `_inj_10kx_004`;
- zwei CPT: `20mg_50nm_20kx_017` und `20mg_50nm_20kx_018`.

Alle Bildnamen, Maße, Kalibrierungen, Schwellen und Auswahlgründe stehen in `Selected_Images.csv` und `Image_Selection_Audit.csv`. Die Kriterien wählen einen gemeinsamen Übersichtsausschnitt, behaupten aber keine statistisch zufällige Stichprobe. PNG-Screenshots, Cutouts und abhängige Darstellungen zählen nicht als zusätzliche SEM-Bilder. Andere Zusammensetzungen werden für diesen direkten Vergleich ausgespart, nicht pauschal als schlechte Aufnahmen bezeichnet.

## Quantitativer Plan

Die Auswertung bleibt in der vorhandenen HyPoPy-Pipeline. Die eingeblendete Skalen- und Aufnahmedatenzeile unten wird von jedem Bild abgeschnitten. Otsu bestimmt je Bild einen reproduzierbaren Intensitätsschwellenwert nach Gauß-Glättung auf einer physischen Skala von 0,027 µm; dunkle Bildbereiche sind als Poren definiert. Die EDT-Peak-Unterdrückung entspricht etwa 0,405 µm. Die Minimumfläche wird je Bild so angepasst, dass derselbe äquivalente Porendurchmesser von 0,135 µm gilt (25 px² bei Lyo, etwa 100 px² bei CPT). Die Schwelle wird zusätzlich um −10 %, −5 %, +5 % und +10 % variiert; die Primärschwelle bleibt unverändert.

Für jede Aufnahme werden Porenzahl, Porendichte auf Basis ihrer kalibrierten Bildfläche, äquivalenter Durchmesser, eingeschriebener Kreisdurchmesser, Circularity und Aspect Ratio ausgegeben. Die Vergleichsgrafik nutzt einzelne SEM-Bilder als Datenpunkte, nicht Tausende Poren als biologische Replikate. Lyo bulk, Lyo inj und CPT bleiben getrennte Gruppen; die Identität unabhängiger Proben ist unbekannt. Daher gibt es keine Inferenz oder behauptete Zahl unabhängiger Proben.

Die Filterung nach gleicher Mindestporengröße macht die Größenbeschreibung vergleichbarer, hebt den Unterschied in Bildmaßstab und Probenpräparation aber nicht auf. Die qualitative Sichtprüfung spricht für gröbere, heterogenere Lamellen und Öffnungen in Lyo und ein feineres, dichteres Fasernetz in CPT. Diese Morphologie begründet allein keinen kausalen Lyo-gegen-CPT-Effekt.

Das ausführbare Auswertungsskript ist `publication/compare_lyo_cpt.py`. Sobald die lokale Analyseausführung verfügbar ist, erzeugt es im Ordner `Results/` die Poren- und Bild-CSV-Dateien, Segmentierungsoverlays, Messgrafiken, Sensitivitätsanalyse, vollständige Einstellungen und `Comparison_Report.md`.
