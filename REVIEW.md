# Review guide

Every PR is reviewed before it is merged (`RULES.md`). The reviewer knows nothing of the session that wrote the change:
it gets the PR's intent, its diff, the repository and this file. The owner does not read code; this review is the second
reader.

## What failure looks like here

klecks-key keys footage for hours while nobody looks. A bug that matters:

- **Other pixels:** a change that makes a clip come out different without a new `LOOP_VERSION`; a dtype, colour view or
  order of the maths that departs from CorridorKey's without being named.
- **Wrong frame:** a result sent under another frame's number, a frame lost or keyed twice, state of one job in the next.
- **Memory:** a tensor kept on the card or in RAM for longer than its frames need; a window larger than what fits.
- **Hangs:** a thread that waits on the other side for ever, a job that cannot be cancelled.
- **The user's installation:** `setup.sh` changing or deleting what it did not make.
- **Licence:** CorridorKey's code, weights or footage in the repository; the name "CorridorKey" or the notice gone.
- **Lies:** README, protocol or comments the code contradicts.

## How to report

- Every finding names file and line and the concrete input or state that goes wrong. No guess without evidence.
- Each finding gets one label: **Wichtig** (must be fixed or answered before the merge), **Kleinigkeit** (optional, at
  most five) or **Bestand** (was there before this PR).
- The report starts with the count, e.g. "2 Wichtig, 1 Kleinigkeit".
