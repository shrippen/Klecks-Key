# Notice

klecks-key is derived from **CorridorKey 2.0** (Copyright (c) Corridor Digital LLC,
https://github.com/nikopueringer/CorridorKey2.0), in particular from `corridorkey/runtime.py`,
`corridorkey/video_io.py` and `infer.py`. It is under the same licence, the Corridor Key Licence 2.0 (`LICENSE`):
CC BY-NC-SA 4.0 with additional terms. klecks-key is not made or endorsed by Corridor Digital.

What the terms ask for, in short; the licence text decides:

- No resale, no repackaging as a competing product, no paid inference service (2a, 2b).
- What is released must be free of charge (2c) and under this licence (5).
- A commercial software package that includes it needs a written agreement with Corridor Digital (2d).
- Organisations with more than US $20,000,000 gross revenue need a seat of the CorridorKey plugin (3).
- The name "CorridorKey" stays in a prominent place (4).
- Pictures made with it belong to whoever made them, also for commercial work (1).

**What was changed:** a render loop that runs the model's groups per cycle of frames and makes the colour views on
the GPU, instead of passes over the whole clip with frame files in between; an empty matte is not given to the next
frames as a hint; one small correction of CorridorKey's own code (`setup/autocast.patch`).

CorridorKey itself and the models it depends on are not in this repository. `setup.sh` fetches them from their
publishers, under their own licences (`THIRD_PARTY_NOTICES.md` in the CorridorKey checkout).
