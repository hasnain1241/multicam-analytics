# multicam-analytics

Tools for analysing athletes in **multi-camera sports video**, built around swimming: many fixed cameras around a pool,
above and below the water, each seeing only part of the pool.

The goal is one position per athlete over time (lane and distance along the pool), from which splits and speed follow.

## Modules

| Module | What it does | Status |
|---|---|---|
| `metrics` | Multi-object tracking metrics: HOTA (DetA, AssA, LocA), CLEAR MOT (MOTA, MOTP, ID switches, MT/PT/ML), identity (IDF1, IDP, IDR). Numpy + SciPy only. | done |
| `frames` | Sample frames from long videos for labelling: keep frames with people, spread over time, time-block train/val/test split. | planned |
| `detection` | Fine-tuning an RF-DETR detector on a custom single-class dataset (COCO format), tiled inference for small far-away objects. | planned |
| `tracking` | ByteTrack / BoT-SORT with appearance Re-ID, plus clean-up rules (short tracks, people outside the field of play, double boxes). | planned |
| `lanes` | Classic computer vision lane finding: lane ropes above water, floor lines below water, camera re-identification by view. | planned |
| `sync` | Time alignment of unsynchronised cameras from shared events in the video. | planned |
| `calibration` | Camera calibration from known pool geometry (ropes, walls, floor markings), with lens distortion and **refraction at the water surface** for points on the pool floor. | planned |

## Install

```bash
pip install -e .            # core (numpy, scipy, pandas)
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

## Tests

```bash
pytest -q
```

## License

MIT
