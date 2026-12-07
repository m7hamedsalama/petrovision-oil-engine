# Alert levels

| Code | Level | Severity | Colour | Sent to backend | Meaning |
|---|---|---|---|---|---|
| -1 | `old_stain` | - | grey | no | Stable for 30 min (or listed in `baseline_boxes`). Ignored until it grows 15 %. |
| 0 | `candidate` | - | blue | no | Seen once or a few times. Watching at 10 fps. |
| 1 | `suspected` | `warning` | amber `#FFC107` | **yes** | In >= 8 of the last 10 analysed frames, mean confidence >= 0.50. |
| 2 | `leak` | `critical` | red `#D32F2F` | **yes** | Suspected for >= 10 s **and** (area grew >= 15 % **or** mean confidence >= 0.70). |

* Masks on people are dropped before tracking (`person_filter`), so a worker standing in view cannot raise an alarm.
* Only `oil_leak` and `pipe_leak` can raise an alert (`tracker.leak_classes`). `water` is detected so the
  model learns the difference, but never alarms on its own.
* One alert per level change per puddle: a puddle that goes suspected -> leak sends 2 events, not one per frame.
* A suspected puddle that fades (shadow moved, water dried) goes back to candidate; if it comes back it can
  alert again.
* An old stain that starts growing becomes `suspected` again: a new leak on top of an old stain is caught.

All numbers live in `configs/default.yaml` under `tracker:` and can be overridden per site or per profile.

## What the dashboard should do

| Severity | Suggested UI action |
|---|---|
| `warning` | Amber badge on the camera tile, entry in the alert list, no sound. |
| `critical` | Red full-width banner, alarm sound, notify the shift supervisor, show `snapshot_url`. |

The live MJPEG stream (`/api/v1/cameras/{id}/stream`) already draws the masks in the same colours and a
top banner `SUSPECTED LEAK` / `LEAK CONFIRMED`.

## Planned (not implemented yet)

* Water near critical equipment as a separate low-priority `info` alert (possible coolant / water line leak).
* Per-ROI thresholds (e.g. stricter near pumps, looser in open yards).
