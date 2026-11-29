# multicam-analytics

Tools for analysing athletes in **multi-camera sports video**, built around swimming: many fixed cameras around a pool,
above and below the water, each seeing only part of the pool.

The goal is one position per athlete over time (lane and distance along the pool), from which splits and speed follow.

## Modules

| Module | What it does | Status |
|---|---|---|
| `metrics` | Multi-object tracking metrics: HOTA (DetA, AssA, LocA), CLEAR MOT (MOTA, MOTP, ID switches, MT/PT/ML), identity (IDF1, IDP, IDR). Numpy + SciPy only. | done |
| `frames` | Sample frames from long videos for labelling: keep frames with people, spread over time, time-block train/val/test split, COCO export for CVAT. | done |
| `detection` | Fine-tuning an RF-DETR detector on a custom single-class dataset (COCO format), dataset building from your own + outside (YOLO / COCO) data, precision / recall / F1 per camera, mAP. | done |
| `tracking` | ByteTrack / BoT-SORT with appearance Re-ID, plus clean-up rules (people outside the field of play, mirror images, double boxes, weak / short ids), joining of broken tracks, drawing. | done |
| `lanes` | Classic computer vision lane finding from lane ropes (water by colour, rope colour + float pattern, curve fitting, ordering from the camera side), camera recognition by view (ORB + RANSAC homography) and carrying lanes over to new recordings. | done |
| `sync` | Time alignment of unsynchronised cameras: sub-frame timing from the burnt-in clock (seconds-digit ticks), movement in a grid of cells and sound onsets, pairwise lags checked in both halves, robust joint solve. | done |
| `calibration` | Camera calibration from known pool geometry (ropes, walls, floor markings), with lens distortion and **refraction at the water surface** for points on the pool floor; pool depth fitted; leave-one-out accuracy check in metres. | done |

## Install

Needs `ffmpeg` on the PATH for reading video.

```bash
pip install -e .            # core (numpy, scipy, pandas, pillow)
pip install -e ".[rfdetr]"  # + RF-DETR detector
pip install -e ".[dev]"     # + pytest
```

## Example: tracking metrics

```python
from multicam_analytics.metrics import evaluate, read_mot

scores = evaluate(read_mot("gt/gt.txt"), read_mot("my_tracker.txt"))
print(scores["HOTA"], scores["MOTA"], scores["IDF1"], scores["IDSW"])
```

Inputs are MOTChallenge / MOT 1.1 text files (`frame,id,left,top,width,height,...`) or DataFrames with the columns
`frame, id, x1, y1, x2, y2`.

## Example: frames for labelling

```bash
pip install -e ".[rfdetr]"
# frames with a person in them (COCO-pretrained RF-DETR), sure / unsure folders
python -m multicam_analytics.frames people cam1.mp4 out/people --every 1
# 50 frames spread over the video (busy + some quiet ones), train/val/test by time block
python -m multicam_analytics.frames label cam1.mp4 out/label --n 50 --gap 3
```

## Example: fine-tuning a detector

```python
from multicam_analytics.detection import add_items, read_yolo, repeat_split, split_stats, train_rfdetr

# own frames are already in dataset/{train,valid,test} (split by time); outside data goes to train only
items, stats = read_yolo("outside_dataset", prefix="ext", keep_class_ids=[0], max_images=2000)
add_items("dataset", "train", items, name="swimmer")
repeat_split("dataset", "train", 2, name="swimmer")      # more weight for your own frames
print(split_stats("dataset"))
best = train_rfdetr("dataset", "runs/rfdetr", size="large", epochs=80)
```

```bash
python -m multicam_analytics.detection eval dataset/test runs/rfdetr/checkpoint_best_total.pth --group camera
```

## Example: tracking

```bash
pip install -e ".[tracking]"
python -m multicam_analytics.tracking cam1.mp4 out/ --weights best.pth --tracker botsort --fps 10
```

The clean-up and joining also work on any tracker's output:

```python
from multicam_analytics.tracking import finalize, track_table
final = finalize(raw_rows, fps=10, field=water_mask)   # adds track_id (-1 = removed) and removed (reason)
```

## Example: lanes

```bash
python -m multicam_analytics.lanes cam1.mp4 out/ --lanes 3
```

```python
from multicam_analytics.lanes import detect_lanes, lane_of_point
res = detect_lanes(background_rgb, n=3)
lane = lane_of_point(foot_x, foot_y, res["boundaries"], res["vertical"], res["edge"])
```

## Example: syncing cameras

```python
from multicam_analytics.sync import feature, grid_motion, measure_pair, solve
import pandas as pd

sig = {cam: grid_motion(small_grey_frames[cam], frame_times[cam]) for cam in cams}       # (t, movement)
rows = [dict(a=a, b=b, **measure_pair(sig[a][0], feature(sig[a][1]), sig[b][0], feature(sig[b][1])))
        for i, a in enumerate(cams) for b in cams[i + 1:]]
errors, pairs = solve(pd.DataFrame(rows), ref=cams[0])   # clock error per camera, seconds
```

## Example: calibration

```python
import numpy as np
from multicam_analytics.calibration import Line, Point, Pool, Setup, calibrate, leave_one_out, world_line

pool = Pool(length=50, lane_widths=[2.5] * 8, depth=2.0)
lines = [Line(world_line(y, 0, 50, n=2500), rope_pixels[y], y=y) for y in pool.rope_y()]     # ropes, Z = 0
lines += [Line(world_line(y, 2, 48, n=2500), floor_pixels[y], floor=True, y=y)               # floor lines
          for y in pool.lane_centre_y()]
s = Setup(1280, 720, C0=np.array([25, -4, 6]), target=np.array([25, 5, 0]), lines=lines,
          points=[Point(np.array([15.0, 2.5, 0.0]), np.array([412.0, 388.0]))])
res = calibrate(s)
print(res.camera.f, res.camera.C, res.depth)
print(leave_one_out(s, res))          # error in metres of every item when it is left out of the fit
xy, ok = res.camera.pixel_to_plane([[640, 400]])   # picture -> pool position (m)
```

## Tests

```bash
pytest -q
```

## License

MIT
