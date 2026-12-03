# Build scripts

Source for the homescapes on this site. These folders are not served on the website; they are here so any future build session can clone the repo and pick up where the last one stopped. The project handbook (in the "Quest Developer" Claude project) explains the overall pipeline.

## emberwick/

Emberwick Tower is fully procedural. Run the scripts from one working folder with `tex/`, `out/` and `prev/` subfolders, in this order:

| Step | Script | What it does |
|---|---|---|
| 1 | `tex.py` | Generates every albedo texture (stone, wood, fabrics, rug, book spines, crest, banner) into `tex/`, plus `tex/avg.json`. |
| 2 | `room.py` | Builds the whole room as numpy meshes using the helpers in `lib.py`; writes `out/parts.pkl` and placement metadata. Blender axes: X east, Y north, Z up; the fireplace is on the north wall. |
| 3 | `bake.py build` | Makes the Blender scene: joins parts into lightmap atlases A (shell, big furniture), B (props), C (cat), unwraps lightmap UVs, adds lights and light blockers. |
| 4 | `bake.py bake 2048 2048 128` | Bakes three light states per atlas: F (fire), N (night: candles + moon), D (day: sun + sky). About an hour on 2 cores. |
| 5 | `bake.py probe` | Renders day and night reflection probes. |
| 6 | `land.py day 2560 2048 10`, `land.py night 2560 2048 8` | Renders the outside panorama in eight narrow tiles per time of day (keeps memory in check; skips tiles already done). |
| 7 | `pano_post.py "" <site>/emberwick/a` | Tone-maps panorama tiles and probes into JPGs. |
| 8 | `export.py <site>/emberwick/a` | Writes `scene.bin`, `scene.json` and the encoded lightmaps. |
| 9 | `music.py` | Synthesizes the gramophone track. |
| 10 | `shot.py`, `behave.py` | Headless-browser screenshots and behaviour checks against a local copy of the site. |

Small changes: edit `room.py` without changing the number or order of parts, re-run it, then use `bake.py build reuse` and `bake.py rebake_ids` (with the changed part ids in `out/fix_ids.json`) to re-light only those parts, and `export.py` again. `build reuse` reads the previous lightmap layout from `out/lmuv_v1.pkl` (a copy of `out/lmuv.pkl` from the full bake) and the cat's from `out/lmuv_c.pkl`.

Paths inside the scripts point at `/home/claude/work/...`; adjust them to the working folder in use. The page itself is `emberwick/index.html` in this repo; its exposure and reflection settings are in `emberwick/a/tune.json`.

## Other scenes

Neon Loft, Skyline Penthouse and Orbital Lounge were built in separate sessions and their scripts have not been saved here yet.
