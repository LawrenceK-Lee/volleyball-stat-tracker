# CLAUDE.md: volleyball stat tracker (`vst`)

Python CLI that turns a volleyball match VOD from a **fixed end-line phone camera** into per-player
contact stats (serve, reception, dig, set, attack hit/tip/dump, free ball, block), rally outcomes, an
HTML report, hand-editable CSVs and an annotated video. User-facing docs are in README.md. This file
covers what you need to change the code without rereading all of it.

## Commands

```powershell
.venv\Scripts\python -m pytest -q                      # 48 tests, synthetic only, no GPU or video needed
.venv\Scripts\python -m vst calibrate match.mp4 --out calib.json --frame 300 [--net women]
.venv\Scripts\python -m vst process match.mp4 --calib calib.json [--tracknet ckpt.pt] [--no-pose] [--no-video] [--force]
.venv\Scripts\python -m vst restat out\match           # recompute stats/report after editing events.csv / rallies.csv
.venv\Scripts\python -m vst label-ball match.mp4 --start S --end E --match N --rally ID --data third_party\TrackNetV3\data
```

- Always use the venv python. Bare `python` on the dev machine is a system Python 3.9 without the deps.
- The dev venv is Python 3.9, but the user also runs it on Python 3.11+. Keep the code 3.9-compatible:
  put `from __future__ import annotations` in any file that uses `X | None` annotations.
- GPU: RTX 3070, torch 2.5.1+cu121. Extras: `.[models,dev]` (ultralytics>=8.4, supervision<0.30, torch).
- `third_party/TrackNetV3/` is an untracked clone (qaz812345/TrackNetV3), gitignored along with
  *.pt, *.mp4, out/ and videos/.

## Environment facts that drive the design (from the user, don't undo these)

- **Neighbouring courts are in frame.** Other games' balls and players get detected, so everything
  is filtered through the court-volume mask (`court_mask.py`).
- **Audio is unusable for events** because of other games' hits and whistles. Use it only for camera sync (phase 3).
- **The near server is often out of frame**, behind the camera, because the hall is small. Rally
  start doesn't require seeing the serve: a synthetic serve is inserted, and the server is the
  track that walked out of the bottom of the frame (`rally.find_server`).
- **Corners are often not visible** from the camera. Calibration therefore accepts court *lines*
  (2+ clicks anywhere along a line), not just intersection points.
- **Free balls are common**, so pose is in v1. **Tips over the block are still attacks**: pose
  decides attack vs not, and ball speed and landing only decide hit vs tip.
- **Stray balls from other courts** can cause a replayed point. A second ball whose floor
  projection is inside our court flags the rally `interrupted`, to be checked for a replay.
- **The referee is visible and gestures the winner and reason.** That's the planned outcome source
  for phase 2 (not built). `referee_zone` is already collected at calibration.

## Coordinates

Court metres: x 0–9 (left to right as seen from the camera), y 0 = near end line to 18 = far end
line, net at y=9, z up. Net top is 2.43 m (men) or 2.24 m (women). Defined in `vst/court.py`:
- `REFERENCE_POINTS`: 10 floor intersections, plus `net_top_left/right` with z=None, filled in from the net height.
- `COURT_LINES`: homogeneous lines in court metres.
- `side_of`, `in_court`.

## Pipeline (vst/pipeline.py `process`; each stage is cached in out/<video>/)

| Stage | Module | Key points |
|---|---|---|
| Calibration | `calibrate.py` | `CameraCalib` (JSON): `points_img`, `lines_img`, `H` (image→court floor), optional pose (K, rvec, tvec, focal-length search via solvePnP using net tops plus floor points derived from H), `referee_zone`. |
| Court mask | `court_mask.py` | Feet inside the court plus margins (side 2 m, end 3 m). Ball inside the volume (height 8 m, starting at the near end line, `ball_near_y=0`), plus an apparent-size check when the detector gives a size. |
| Players | `players.py` | YOLO11 FP16 (`quantize=16`; `half` is deprecated in ultralytics 8.4) plus supervision ByteTrack (supervision pinned below 0.30, where ByteTrack is deprecated). Writes `players.csv`. |
| Ball | `tracknet.py`, `ball.py` | TrackNetV3 returns all heatmap peaks (8 frames plus a median background, 512×288). Without `--tracknet`, it falls back to the YOLO sports-ball class (with a size). Tracking: Hungarian association with quadratic prediction. Tracks are linked into "chains" across contacts (`track` column = chain id). `select_rally_ball` only switches to a track that continues the trajectory. Gaps are interpolated within a chain. Writes `ball.csv`. |
| Contacts | `contacts.py` | `break_scores` = rss(one cubic) / rss(two quadratics split at f) over ±5 frames. Peaks are refined to the minimum split rss within ±3. 2D attribution uses reach regions; ties go to the player whose pose wrists are at the ball (`resolve_by_hands`). Writes `contacts.csv`. |
| 3D from 1 camera | `ballistic.py` | Between contacts the ball is a parabola with known g, so the pixel equations are linear in (c0, v). `fit_chain_contacts` fits consecutive flights jointly (continuous at contacts) with sub-frame contact-time shifts (±2.5 frames). z < 0.3 m = floor bounce. 3D attribution = nearest feet within 1.6 m. Only runs when the calibration has a pose (net tops clicked). |
| Contact type | `contact_type.py` | Features: jump, one/two-hand overhead, platform (COCO-17 keypoints), out_speed, landing_from_net, contact_z. Hand-tuned rules (`classify_rules`) or `ContactTypeModel` (HistGradientBoosting). |
| Rally grammar | `rally.py` | Touch counting per side, block window 0.5 s (a block doesn't count as a touch), synthetic serve, outcome from landing (`outcome_from_landing`). |
| Report | `report.py`, `identity.py` | `compute_stats`, jinja2 `report.html`, `stats.json`, `annotated.mp4`. `roster.json` maps track IDs to names, with thumbnails in `thumbs/`. |

`restat` reruns only the rally, stats and report steps from the (possibly hand-edited) CSVs. The
CSVs are the human-correction interface, so keep their columns stable.

## Calibration details (most recently changed area)

- `fit_homography(points_img, lines_img)` combines two kinds of click:
  - Each point correspondence gives 2 DLT rows.
  - Each click p on court line L gives 1 row, `L·(H p) = 0`.

  Both sides are normalised: Hartley normalisation on the image, and `Tc` on the court. A
  least_squares refinement in pixels follows (point reprojection error plus the click's distance to
  the projected line).
- The degeneracy check refuses the fit if `s[7] / s[0] < 5e-3`. Good click sets measured at ≥ 4e-2
  and degenerate ones at ≤ 5e-4. Don't loosen it: at 1e-6, degenerate sets produced courts 12–60 m
  off instead of an error.
- H's sign is normalised so court→image gives w > 0 for visible points. `valid` masks depend on this.
- The interactive UI (`run_interactive`) has these stages:
  - LINES (Enter skips a line, u undoes, f finishes).
  - POINTS (net tops first, floor points optional).
  - CHECK preview (Enter accepts, r goes back).
  - Referee zone.

  A `ValueError` from fitting is shown on screen and the clicks are kept; it never crashes. `_Window`
  scales clicks for large frames.
- Tests: `tests/test_calibrate.py` and `tests/test_calibrate_lines.py`. The latter has a camera that
  can't see the near corners, and drives `run_interactive` with a scripted FakeUI by monkeypatching
  the cv2 window functions.

## Testing approach

There's no real labelled footage yet. Tests project synthetic 3D rallies through a synthetic
pinhole camera (`tests/conftest.py` `SyntheticCamera(pos, target, f)`, `tests/synth.py`) and check
stats, contacts, 3D, masks and calibration. When you change thresholds, check them against those
synthetic cases. Nothing has been validated on real volleyball video yet.

## TrackNetV3 gotchas

- The public weights are badminton-only. A volleyball checkpoint has to be trained from
  `vst label-ball` data (see README).
- Its `preprocess.py` needs an empty `data/test` folder, at least 2 rallies per match folder, and pycocotools.
- `train.py` with StepLR and epochs < 3 hits a ZeroDivisionError (an upstream bug).
- Checkpoints load with `torch.load(weights_only=True)` inside `safe_globals` with a numpy
  allow-list (`tracknet._numpy_safe_globals`). Don't add an unsafe `weights_only=False` fallback.

## Status / roadmap

- Phase 1 (single camera: contacts, rally grammar, pose-based attack vs free ball, report) is built
  and unit-tested.
- Next: train the ball model, hand-label a 5-minute clip to measure accuracy, then tune
  `ContactConfig`, `ContactTypeConfig` and `RallyConfig`.
- Phase 2: a referee-signal classifier (winner, reason, replay) from the referee-zone pose after each
  rally, plus `vst label-ref`.
- Phase 3: a GoPro second angle with fisheye undistortion, audio cross-correlation sync and
  two-view triangulation.
- Known small TODOs:
  - The README's TrackNetV3 training commands use bare `python`/`pip` (they should use the venv).
  - A non-TrackNet .pt gives an unclear `KeyError`.

## Conventions

- Conventional-commit style messages (`feat:`, `fix:`). Don't commit or push unless asked.
- Keep the README's user-facing workflow in sync when you change CLI behaviour or calibration keys.
