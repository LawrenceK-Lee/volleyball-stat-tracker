# Volleyball stat tracker (`vst`)

Turns a match VOD from a fixed end-line camera into per-player contact stats (serve, reception, dig,
set, attack hit/tip/dump, free ball, block) and rally outcomes. It outputs an HTML report, CSVs you
can correct by hand, and an annotated video.

## Setup (Windows, NVIDIA GPU)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python -m pip install -e ".[models,dev]"
git clone --depth 1 https://github.com/qaz812345/TrackNetV3.git third_party/TrackNetV3
.venv\Scripts\python -m pytest            # no GPU or video needed
```

YOLO11 weights (`yolo11m.pt`, `yolo11m-pose.pt`) download automatically on first use.

## Workflow

```powershell
# 1. Calibrate once per camera position. Corners don't need to be visible:
#    - LINES: for each court line named at the top, click 2+ spots anywhere along it, or press
#      Enter to skip it. You need 2 lines across the court plus 2 sidelines (or mix with points).
#    - POINTS: click BOTH net tops (top of the net at each antenna) to enable 3D; the corner and
#      intersection points after that are optional (Enter skips). f finishes a stage, u undoes.
#    - CHECK: the fitted court is drawn in green. Enter accepts, r goes back to fix clicks.
#      If there isn't enough to fit, it says what's missing and keeps your clicks.
#    - Then draw a polygon around the referee.
.venv\Scripts\python -m vst calibrate match.mp4 --out calib.json --frame 300
#    -> also writes calib.check.jpg with the court drawn on top, so you can check it.

# 2. Process the video (each stage is cached in the output folder).
.venv\Scripts\python -m vst process match.mp4 --calib calib.json --tracknet ckpts\volleyball_tracknet.pt

# 3. Name the players: out\match\roster.json maps track IDs to names (thumbnails are in
#    out\match\thumbs). Several IDs can map to one name.
# 4. Fix any wrong events in out\match\events.csv / rallies.csv (e.g. set replayed=True),
#    then recompute the stats and report:
.venv\Scripts\python -m vst restat out\match
```

Outputs in `out/<video>/`:

- `report.html` and `stats.json`: the stats
- `events.csv` and `rallies.csv`: edit these to correct mistakes
- `annotated.mp4`
- the cached per-stage files: `players.csv`, `ball.csv`, `contacts.csv`

## The ball model (needed before real use)

The public TrackNetV3 checkpoints were trained on **badminton shuttlecocks**. They won't detect a
volleyball. Until you have a volleyball checkpoint, `process` falls back to YOLO's generic
"sports ball" class, which misses most fast or blurry balls.

To train one (these steps were checked end to end on dummy data):

1. Label rallies from your own footage (details in [Labelling the ball](#labelling-the-ball) below).
   Start with about 20 rallies spread over several matches.
2. Create an empty `third_party\TrackNetV3\data\test` folder, which `preprocess.py` requires.
3. Train with TrackNetV3's own scripts, from inside `third_party\TrackNetV3`. Run
   `pip install parse tensorboard pillow pycocotools` first, then:
   ```powershell
   python preprocess.py
   python train.py --model_name TrackNet --seq_len 8 --epochs 30 --batch_size 10 --bg_mode concat --alpha 0.5 --save_dir exp --verbose
   ```
4. Run `vst process ... --tracknet third_party\TrackNetV3\exp\TrackNet_best.pt`.

### Labelling the ball

You label one rally at a time. `vst label-ball` cuts the rally out of the full video, then opens it
frame by frame so you can click the ball.

**1. Find the rally's start and end time.** Open the video in any player and note, in seconds:
- **Start:** about 1 s before the serve. If the server is out of frame, use the moment the ball first appears.
- **End:** about 1 s after the ball hits the floor or the rally is clearly over.

For example, 1:03 to 1:11.5 is `--start 63 --end 71.5`. A typical rally is 5–15 s, which is
150–450 frames at 30 fps.

**2. Run the labeller.**
```powershell
.venv\Scripts\python -m vst label-ball videos\match1.mp4 --start 63 --end 71.5 --match 1 --rally r01 --data third_party\TrackNetV3\data
```
- `--match N`: one number per recording. Use a new number for each video, venue or camera
  position, and the same number for every rally from that video.
- `--rally`: any name that is unique within that match, such as `r01`, `r02` and so on.
- Results go to `third_party\TrackNetV3\data\train\match<N>\`:
  - the cut clip: `video\<rally>.mp4`
  - your labels: `csv\<rally>_ball.csv` (columns Frame, Visibility, X, Y)
- Rerunning the same `--match`/`--rally` reopens the saved clip and labels. That lets you review or
  fix a rally.

**3. Label every frame.** The top bar shows the frame number, this frame's state (`unlabelled`,
`ball` or `no ball`) and how many frames are done. Recent labels are drawn as small orange dots so you
can see the ball's path, and the current frame's label as a green ring. Dots near the last
label are left out, so they don't sit on top of the ball. If they get in the way of
seeing the ball, press `t` to hide them.

| Input | What it does |
|---|---|
| left-click | the ball is here; moves to the next frame |
| `n` | no ball visible in this frame; moves to the next frame |
| right-click | the ball hasn't moved since the previous frame (copies that position); moves on |
| `d` / `a` | next / previous frame without changing anything, to go back and fix a click |
| Shift+`d` / Shift+`a` | jump 10 frames forward / back without changing anything (Caps Lock must be off, or plain `d`/`a` will jump too) |
| `r` | fills gaps of up to 10 unlabelled frames between two labelled balls, in a straight line |
| `t` | hides or shows the orange trail and the green marker (press again to bring them back) |
| `s` | save |
| `q` / Esc | save and quit |

To fix a mistake, press `a` to go back to that frame and click again, or press `n`.

**Where to click.** Consistent labels matter more than speed. The model learns exactly what you
click.
- **Centre of the ball.** If it's motion-blurred into a streak, click the middle of the streak.
- **Partly hidden** (behind a hand, the net or a player): still click where the centre is. Press
  `n` only when you genuinely can't see any of the ball.
- **Our rally ball only.** Ignore balls on neighbouring courts and balls lying on the floor. If our
  ball is out of frame or fully hidden, press `n`, even if other balls are visible.
- **Ball held or still before the serve:** click it (right-click is quickest).
- **Fast flights:** clicking every 3rd–5th frame (skip with `d`), then pressing `r`, is faster. Only do this
  where the ball flies in a straight line. Never interpolate across a contact or a bounce: click
  the contact frame itself.

**You can stop part-way.** Press `q`, and later rerun the same command. It reopens at the first
frame you haven't labelled, and those frames are still `unlabelled`, so `r` can fill them. When you
quit, the labeller prints how many frames are left. Frames you never label are saved as `no ball` for
training. The list of frames still to do is kept in `csv\<rally>_ball.unlabelled.json`, which is
deleted once the rally is fully labelled.

**4. Choose rallies that cover the hard cases.** The model only learns what it sees. Aim for at
least 2 rallies per match, because TrackNetV3 holds the last rally of each match back for
validation. Across the set, include:
- different matches, halls, lighting and times of day
- serves where the server is out of frame, and high sets or free balls near the ceiling or lights
- hard driven attacks (heavy blur), tips, and blocks at the net
- the ball crossing in front of players, the referee or other courts' balls
- rallies where a ball from another court rolls through

About 20 rallies (roughly 5,000 frames, an hour or two of clicking) is enough for a first model.
If it still misses balls in some situation, label more rallies of that situation and retrain.

## How it works

| Stage | Module | Notes |
|---|---|---|
| Calibration | `calibrate.py` | Floor homography from clicked court lines and/or points (corners not needed): normalised DLT, then refinement in pixels; degenerate click sets are refused. With the net tops added, a full camera pose (focal length estimated). |
| Court mask | `court_mask.py` | Keeps players whose feet are on our court (plus margins). For the ball it also checks **apparent size**, see below. |
| Players | `players.py` | YOLO11 (FP16) + ByteTrack. Feet mapped to court metres. |
| Ball | `tracknet.py`, `ball.py` | TrackNetV3 returns every heatmap blob, not just the strongest. Tracking uses motion-predicted gating, and switches only to a new track that continues the rally ball's trajectory. Tracks broken at contacts are chained back together. |
| Contacts | `contacts.py` | A break in the ball's path: one cubic fits the window badly, while two parabolas split at the contact fit well. The top of a high set is still one parabola, so it doesn't trigger. |
| **3D from one camera** | `ballistic.py` | Between contacts the ball is a free-flying parabola with known gravity. Each pixel then gives equations that are linear in the flight's start position and velocity. Consecutive flights are fitted jointly, must meet at each contact, and contact times are refined to a fraction of a frame. Result: contact heights within about 0.1 m and positions within about 0.5 m on synthetic data. |
| Attribution | `contacts.py`, `pipeline.py` | With 3D: the nearest player's feet, and z below 0.3 m counts as a floor bounce. Without 3D: 2D reach regions, with ties broken by which player's wrists are at the ball. |
| Attack vs free ball | `contact_type.py` | Pose decides *whether* it's an attack (jump plus one-hand overhead). Ball speed and landing point decide hit vs tip, so a tip over the block is still an attack. Contact height is the fallback. Hand-tuned rules, or `ContactTypeModel` trained on labelled contacts. |
| Rally grammar | `rally.py` | Touch counting per side: block (doesn't count as a touch), reception, free-ball pass, set, attack, dump, and over-the-net free balls. A serve whose server is out of frame is inferred, and the server is the player who walked out of the bottom of the frame. |
| Outcome | `rally.py`, `pipeline.py` | From where the ball lands (in/out, which side). A second ball on our court flags the rally for a replay check. |

### What an end-line camera can't see, and how the pipeline compensates

From about 5 m behind the end line, the airspace over the near court covers almost the whole
image. So a ball on the next court can land on **exactly the same pixel** as a ball 2–3 m above our
near court. Position alone can't separate them. The pipeline compensates in four ways:

- **Size:** the neighbouring-court ball looks about 3× smaller. This is used when the detector
  reports a size; YOLO does, TrackNet doesn't.
- **Trajectory continuity:** the tracker won't jump to a ball somewhere else.
- **3D reconstruction:** the ball's fitted flight shows where it actually is.
- **Second-ball check:** a second ball only counts as an interruption if its floor projection is
  inside our court.

The planned second camera (GoPro) removes the remaining ambiguity.

## Status

Phase 1 is built and unit-tested on synthetic rallies projected through a synthetic camera. The
model wrappers have been checked on the GPU, but **nothing has been run on real volleyball footage
yet**. Next steps:

1. Train a volleyball ball model (see above).
2. Hand-label a 5-minute clip and measure contact and label accuracy.
3. Tune the thresholds in `ContactConfig`, `ContactTypeConfig` and `RallyConfig`.
4. Phase 2: referee-signal classifier (point winner, reason, replay).
5. Phase 3: GoPro sync and two-camera triangulation.
