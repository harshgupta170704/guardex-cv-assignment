# Guardex AI: Computer Vision assignment

Two small, CPU-only computer vision programs built the way they would have to run on a factory camera: fixed CCTV view, slightly off-angle, low resolution, changing light, and an edge box with no GPU.

| | Task | Folder |
|---|---|---|
| 1 | Real-time conveyor belt counter: objects passed, speed of each object, speed of the belt | [`task1_conveyor/`](task1_conveyor) |
| 2 | Find every instance of a product in a photo without any object detector | [`task2_classical_detection/`](task2_classical_detection) |

Only `opencv-python` and `numpy`. No deep learning model, no training, no GPU.

```bash
pip install -r requirements.txt
```

---

## Task 1: conveyor belt counter

![running](docs/task1_running.jpg)

*Synthetic test clip with exact ground truth (made by `tools/make_synthetic_conveyor.py`), not real footage.*

### Run it

```bash
cd task1_conveyor
# one-time: click 4 corners of a stretch of belt whose real length and width you know
python calibrate.py --source my_belt.mp4 --length-cm 60 --width-cm 30 --out belt_config.json
# or with no window, giving the 4 corners in pixels (upstream-far, downstream-far, downstream-near, upstream-near)
python calibrate.py --source my_belt.mp4 --length-cm 60 --width-cm 30 --out belt_config.json \
       --points "102,220;980,190;1100,520;60,600"
# live window (q quit, space pause, r reset count)
python conveyor_counter.py --source my_belt.mp4 --config belt_config.json
# headless, save annotated video + logs
python conveyor_counter.py --source my_belt.mp4 --config belt_config.json --no-display \
       --out out/annotated.mp4 --log-dir out/logs
```

`--source` also takes a webcam index (`0`) or an `rtsp://` CCTV stream. A headless run prints one line per counted object as it happens, and the logs are written even if you stop it with Ctrl+C. Video files are timed from their own timestamps, so a phone video with a variable frame rate still gives the right speeds.

Anything under 2 cm across is ignored by default, so dust and belt marks are not counted. For small items such as coins, pens or batteries, calibrate with smaller limits, for example `--min-object-cm 1 --min-area-cm2 1.5` (the same two flags also work on `conveyor_counter.py` without re-calibrating). Lower limits also let through belt marks and seams: on the textured test clip, whose belt has a printed splice every 37 cm, these values count 55 objects instead of 16. Keep the limits as high as your smallest object allows.

### How it works

1. **Undo the camera angle.** The 4 clicked corners give a homography that turns the slanted view of the belt into a flat top-down strip where 1 cm is always 5 px. Every speed is then in real cm/s, and an object far from the camera is not "slower" than one close to it.
2. **Objects vs belt, without a background model.** Normal background subtraction fails on a conveyor: the belt pattern itself moves, and an object on a stopped belt fades into the background. In the top-down strip the belt looks the same all along its length, so the belt colour of each row is just the median of that row (object pixels from the last frame are replaced first). Anything far from its row's belt colour is an object. The model is rebuilt every frame, so a lamp going off is absorbed in a frame or two, and a stopped object never disappears. An opening sized from the smallest real object removes thin belt seams and dust.
3. **Touching objects.** A blob of two touching items has two hills in its distance transform with a low saddle where they touch; one long item has one ridge and no saddle. Hills with a saddle between them are split, cutting each pixel to the nearest hill edge.
4. **Tracking and counting.** Each object is tracked with a predicted position (its own speed, or the belt speed for a new one) and greedy nearest matching. When an object is hidden or merged for a few frames it keeps moving on its prediction and is picked up again. It is counted once, when it crosses the count line (with hysteresis, so jitter or a belt that rocks back never counts twice).
5. **Object speed.** A least-squares line through the last 0.6 s of positions along the belt, only while the object is fully in view (a half-visible object's centre moves at the wrong speed).
6. **Belt speed, separately.** Optical flow (Lucas-Kanade, checked forward and backward) on the belt's own texture with the objects masked out, because an object can slip or be held by a guide while the belt keeps going. Corners that are too weak to be real texture (sensor noise, JPEG blocks, which do not move with the belt) are ignored. A clean plain belt has no texture at all; then the belt speed comes from the objects riding on it, and if texture says "stopped" while all objects clearly move together, the objects win. The state shown is RUNNING / SLOWING / STOPPED / REVERSE.

Outputs: the annotated video, `count_events.csv` (time, id, speed at the moment of counting), `objects.csv` (per object min/median/max speed), `belt_speed.csv` (every 0.5 s), `summary.json`.

### Tested against ground truth

`tools/make_synthetic_conveyor.py` renders a 40 s, 720p CCTV-style clip where the right answers are known exactly: off-angle camera, sensor noise, JPEG blocks, uneven spacing, two touching pairs, one object that slips at 80 % of belt speed, the belt slowing from 16 to 9 cm/s, stopping for 3.5 s and restarting at 21 cm/s, the light dropping to about 60 % for 6.5 s, flicker and slow daylight drift. `tools/evaluate_task1.py` scores the logs.

| Clip | True count | Counted | Object speed error (mean) | Belt speed error (mean) | Stop detected |
|---|---|---|---|---|---|
| textured belt | 16 | 16 | 0.39 cm/s | 0.51 cm/s (from texture) | 16.6 to 20.3 s (true 16.5 to 20.0) |
| plain belt, no texture | 17 | 17 | 0.36 cm/s | 0.97 cm/s (from objects) | 17.2 to 20.3 s |

The slipping object was measured at 16.7 to 16.8 cm/s against a true 16.8 cm/s while the belt ran at 21 cm/s.

To reproduce the table (from the repo root; `samples/` is ignored by git):

```bash
mkdir -p samples/_test
python tools/make_synthetic_conveyor.py --out samples/_test/belt                           # row 1
python tools/make_synthetic_conveyor.py --out samples/_test/belt_plain --plain-belt --seed 11   # row 2
python task1_conveyor/conveyor_counter.py --source samples/_test/belt.mp4 --config samples/_test/belt_config.json \
       --no-display --log-dir samples/_test/logs_belt
python tools/evaluate_task1.py --gt samples/_test/belt_gt.json --logs samples/_test/logs_belt
# same two commands with belt_plain for row 2
```

The generator writes its own `belt_config.json` (the corners it rendered with), so `calibrate.py` is not needed for the synthetic clip.

Speed: about 20 to 30 ms per 720p frame on a laptop CPU (Ryzen 7 5800H), not counting video decoding or drawing, so about 35 to 50 fps; on a single thread about 30 ms. The work happens on the small top-down strip (650 x 140 px), not on the full frame. I have not measured it on an ARM board; if it needs to be faster there, lowering `px_per_cm` from 5 to 3 shrinks the strip by about 2.8x.

| Belt stopped | Lamp off |
|---|---|
| ![stopped](docs/task1_stopped.jpg) | ![lamp off](docs/task1_lamp_off.jpg) |

### Run on two internet clips (packed lanes)

I did not have a moving belt to film, so I also ran the counter on two clips from the internet. They are not filmed by me and are not in the repo: a Shutterstock preview of an apple sorting line (600x316, watermarked) and Pexels video 10576691 of oranges dropping into a bin. Their configs are in [`task1_conveyor/configs/`](task1_conveyor/configs). Nothing in them was measured: the scale comes from the fruit size (about 8 cm per apple, 7 cm per orange), so the cm/s numbers are rough.

On the apple line the lanes are packed, so the belt is almost never visible and the row-by-row belt model takes the apples for the belt (it counts 4 of the 44). Two config switches handle that:

- `"fg_mode": "colour"`: an object pixel is a colourful one (Lab chroma above `fg_chroma_min`). This works for coloured items on a grey or black belt.
- `"split_mode": "watershed"`: touching apples are separated with a marker watershed on brightness. Each existing track keeps its own marker (`ws_track_seeds`), anything that stays still in the picture, such as a watermark, is learned and removed (`ws_static_s`), and two crossings at the same spot closer than `count_gap` object lengths count once. `object_size_cm` is the expected object size.

These keys only act when `fg_mode` is `colour`. Without `fg_mode` the counter behaves exactly as before (same logs on the synthetic clips, checked byte for byte). The watershed keys have cautious defaults (`ws_track_seeds` off, `count_gap` 0, `ws_static_s` 0), so start from `configs/internet_apples.json` rather than switching on `split_mode` alone.

Results against hand counts (each count matched to a hand-counted crossing within half a second):

| Clip | Hand count | Counted | Matched | Extra counts | Missed |
|---|---|---|---|---|---|
| apple line, 2 lanes, 21.6 s | 44 | 44 | 39 | 3 | 5 |
| oranges dropping, 4.7 s | 8 | 8 | 8 | 0 | 0 |

On the apple clip the 3 extra counts are a second count on part of an apple already counted, and the 5 misses are mostly apples half hidden behind a neighbour. Of the 2 remaining counts, one is an apple that was already on the line when the clip starts and one came too early to match by time. The tuned values depend on image sharpness: the same clip upscaled 2x before running gives 38 instead of 44. In the oranges clip there is no belt, so the belt speed and state on screen mean nothing there, and the speed tags under-read the fall speed because they average over 0.6 s. With the watershed the apple clip runs at about 15 to 25 ms per frame.

```bash
python task1_conveyor/conveyor_counter.py --source <apple clip> --config task1_conveyor/configs/internet_apples.json --no-display --out apples_counted.mp4 --log-dir logs_apples
python task1_conveyor/conveyor_counter.py --source <oranges clip> --config task1_conveyor/configs/internet_oranges.json --no-display --out oranges_counted.mp4 --log-dir logs_oranges
```

### Limits I know about

- Two boxes pressed flat against each other with no gap and the same colour look like one longer box. If they came in separately they keep their own tracks and are still counted as two, but two boxes that arrive glued together are counted once.
- Objects much taller than the belt is wide lean in the off-angle view (the homography is right for the belt surface, not for the top of a tall object). Speeds are still right because the lean is the same in every frame.
- A plain belt with nothing on it gives no speed at all, which is shown as "--" rather than a guess.
- On a plain belt the belt speed is the speed of the objects on it, so one slipping object alone on the belt pulls the reading down (in the plain test clip it read 16.8 cm/s for about 2 s while the belt ran at 21).
- A wide belt joint or a big printed mark across the whole belt looks like an object, so it would be counted every time it passes.
- Colour mode (used for the internet clips) uses a fixed colour threshold, so it does not absorb a lamp switching off the way the default mode does: with the light at half, the apple clip loses most counts in that stretch. An adaptive threshold would fix it; I have not done that yet.
- In watershed mode the regions are re-cut every frame, so the speed tag on a single apple jumps around (from below 0 to several times the belt speed on the apple clip). The belt speed and the counts are not affected.
- When two crossings at the same spot fall inside `count_gap`, the first one is kept. Sometimes that is a short-lived fragment and the counted event then carries the fragment's time and speed instead of the main track's.

---

## Task 2: find every instance without a detector

![result](docs/task2_synthetic_result.jpg)

*Synthetic test photo (made by `tools/make_synthetic_fruit.py`). Real webcam results are further down.*

### Run it

```bash
cd task2_classical_detection
# draw ONE box per product, the rest is automatic (boxes are saved for reuse)
python find_objects.py --image my_photo.jpg --select apple orange --out result.jpg --debug-dir debug
# or reuse saved boxes
python find_objects.py --image my_photo.jpg --exemplars result_exemplars.json --out result.jpg
```

### Try it live with a webcam

```bash
python live_demo.py --labels apple orange
```

Hold an apple in front of the camera, press `1` and draw a box around it (ENTER). From then on every frame is searched for things that look like that apple (under 100 ms per 640x480 frame on a laptop CPU, even with a dozen items in view; 10 to 14 fps with the camera and drawing included). Press `1` again to add a second example (another apple, or the other side of it). Press `2` to teach the orange the same way, `h` to box your hand, your face or a wall of the same colour so it is treated as background, `m` to show the pixel map, `s` to save a snapshot (annotated and raw frame) to `snapshots/`, `c` to start over, `q` to quit.

A change of light or webcam exposure after teaching is corrected automatically (the whole frame getting brighter or darker by the same factor), and the same box always teaches the same model.

When you teach, two things happen automatically so that holding the product in your hand does not teach "skin" as part of it: colours inside the box that are much more common in the rest of the frame (the hand, whose skin is also on your face and arm) are dropped from the example's colour model, and everything outside the box at that moment (face, hair, shirt, wall) is learned as background. Without this, a box drawn around a pen stand held in a hand made the face match at score 0.77; with it, the face is not matched and the outline stays on the pen stand.

Screenshots from my laptop webcam (640x480, live, 10 to 14 fps, 70 to 96 ms per frame on a CPU). One apple was taught with `1` and the green fruit with `2`, which is the "orange" slot in `--labels apple orange`, so it is drawn as orange. My hand and face are in every frame and are never counted as fruit:

| ![three apples and a green fruit in one hand](docs/task2_webcam_1.png) | ![two apples and the green fruit, fingers in front](docs/task2_webcam_2.png) |
|---|---|
| apple: 3, orange: 1. Three apples and the green fruit held in one hand are all found. The apple partly hidden behind another is still found, at a lower score (0.53). | apple: 2, orange: 1. Fruit moved around; the fingers in front of the green fruit are cut out of its outline instead of being counted as fruit. |

| ![two apples, face patches rejected](docs/task2_webcam_3.png) | ![one apple and one green fruit](docs/task2_webcam_4.png) |
|---|---|
| apple: 2. Only the apple was taught. Both apples are found, and two skin patches on the face are checked and rejected (faint grey, "not a match"). | apple: 1, orange: 1. One of each held together; the apple's outline and the green fruit's are separated even though they overlap. |

It is not an "apple classifier": it finds things that look like the example it was shown. Shown a red apple, it will not call a green apple an apple. That is the point of the task: a new product, one look at it, no training.

While building it I also ran it informally on a few photos of fruit held in a hand and on darker, brighter, scaled and rotated copies (those test photos are not mine, so they are not included). It held up with the fruit in a hand; where it struggled was an apple of a different variety than the one taught, green apples against green leaves, and strong shade falling on the fruit only.

### How it works

The idea: a new product shows up tomorrow, nobody has labelled data, but an operator can draw one box around one item. Everything is learned from that one example.

1. **Learn from one example.** GrabCut (a graph cut on colour, not a detector) separates the item from the background inside the operator's box. From the item: a Lab colour histogram (fine in a and b, coarse in L so lighting matters less), an LBP texture histogram (smooth apple skin vs dimpled orange peel), its size and its shape. The pixels around it in the box and along the image border describe the background.
2. **Search.** Every pixel gets a label (background, one of the products, or "a colour nobody has seen") by picking the most likely one from the colour histograms, smoothed over neighbouring pixels. This is cheap: one table lookup per class per pixel and a blur.
3. **Separate.** Each product's mask is cleaned with filters sized from that product's own radius, then touching items are split with a distance transform weighted by brightness: a round item is lit in its middle and dark where it presses on its neighbour, so each item gets its own peak even in a tight cluster. The size of one item is known, so a blob several times that size must hold several items.
4. **Decide.** A region is a match only if colour (Bhattacharyya distance), texture (chi-square), size, proportions, outline roundness and solidity are all close to the example. Anything else is drawn grey as "not a match", and the reason (for example `proportions 0.57 vs 0.92`) is saved in the `.json` written next to the result image.

### Tested

`tools/make_synthetic_fruit.py` draws shaded apples and oranges on a wooden table with a touching pair, a cluster of three, one apple partly hidden behind an orange, shadows and uneven light, plus two decoys: a red cup (apple colour, wrong shape) and a lemon (orange-ish, wrong shape). On three seeds of this layout (3, 5 and 9; the seed changes shading, noise and apple colours): 5/5 apples and 5/5 oranges found each time (one of each is the fruit that was boxed as the example), both decoys rejected, precision and recall 1.00 (`tools/evaluate_task2.py`, IoU 0.5).

```bash
mkdir -p samples/_test
for s in 3 5 9; do
  python tools/make_synthetic_fruit.py --seed $s --out samples/_test/fruit_s$s
  python task2_classical_detection/find_objects.py --image samples/_test/fruit_s$s.jpg \
         --exemplars samples/_test/fruit_s${s}_exemplars.json --out samples/_test/fruit_s${s}_result.jpg
  python tools/evaluate_task2.py --gt samples/_test/fruit_s${s}_gt.json --pred samples/_test/fruit_s${s}_result.json
done
```

I also tried it informally on a couple of stock photos of crowded fruit bowls (not included). The weak spot is fruit pressed into a heap with no visible gap: two oranges where one hides behind the other stay one region and get rejected for their proportions. With items laid on a surface, some of them touching, it does well.

About 0.5 to 2.5 s per photo on a laptop CPU (Ryzen 7 5800H), working at 1200 px on the long side. Most of that is learning from the example boxes (GrabCut); searching is the fast part, which is why the live demo can run at 10+ fps once it has been taught.

---

## Repository layout

```
task1_conveyor/            calibrate.py, conveyor_counter.py, configs/ for the two internet clips
task2_classical_detection/ find_objects.py (photo), live_demo.py (webcam)
tools/                     synthetic test data with ground truth + evaluation scripts
docs/                      screenshots used in this README
requirements.txt           opencv-python, numpy
```

The synthetic clips and photos are only for testing against exact answers, and every image above that comes from them is marked as synthetic. The webcam screenshots in Task 2 are real. The two internet clips in Task 1 are not mine; they are credited on the demo videos.
