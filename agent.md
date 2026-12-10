# klecks-key – Projekt-Wissen

Allgemeine Regeln: `RULES.md` (synchronisiert aus `regeln/`, nicht hier ändern).

## Zweck

Teil von Klecks (`../Klecks`), abgetrennt nur wegen der Lizenz (Eigentümer, 10.12.2026): abgeleitet von
CorridorKey 2.0. Nutzer sind Klecks und das OFX-Plugin; andere Programme sollen es nutzen können, darum ist die
Doku auf Englisch und vollständig.

## Grenzen

- Nur das freie CorridorKey 2.0; Laufzeit und Gewichte des gekauften Programms nie (dessen Lizenz, §2).
- Der Name „CorridorKey“ bleibt prominent in README und NOTICE (Lizenz §4).
- Privat. Vor jeder Veröffentlichung entscheidet der Eigentümer und klärt §2a („competing product“) mit Corridor
  Digital.
- Importiert nichts aus Klecks und umgekehrt; gesprochen wird über das Protokoll.
- Ausgabe ist nur Alpha und rohes Vordergrundbild; Despill, Freisteller und Schachbrett rechnet Klecks.

## Regeln der Schleife

- Wer Pixel ändert, hebt `LOOP_VERSION` und nennt im PR, was sich ändert, an Greenscreen-Aufnahmen gemessen.
  Rauschen zwischen zwei gleichen Läufen: Alpha höchstens 0,008.
- Die Installation von CorridorKey nie von Hand ändern, nur über `setup.sh` und `setup/autocast.patch`.

## Repository

- Nur auf Gitea (`origin`, privat), kein GitHub-Spiegel. Noch keine CI: der Merge wartet nur auf das Review. Vor jedem
  PR von Hand: die Tests (README) und `pipx run tools/structure-check.py`.
- Temporäres nach `~/.cache/claude/klecks-key/`. Keine Aufnahmen im Repo.
