# Oil spill detection with YOLOv5

A 2023 biotech project that fine-tunes [YOLOv5s](https://github.com/ultralytics/yolov5) to draw bounding
boxes around oil spills in photos, mostly aerial images of water. The repository contains a small labelled dataset,
the model and dataset configs, the COCO-pretrained `yolov5s.pt` starting checkpoint, and scripts to train,
evaluate and run the detector. The detector can also read a live network stream, such as a Raspberry Pi camera.

## Repository layout

| Path | What it is |
| --- | --- |
| `scripts/train.py` | Fine-tune YOLOv5s on the dataset (wraps `yolov5/train.py`) |
| `scripts/evaluate.py` | Precision / recall / mAP on the val or test split (wraps `yolov5/val.py`) |
| `scripts/detect.py` | Run a trained model on images, folders, video, webcam or streams (wraps `yolov5/detect.py`) |
| `train.ipynb`, `detect.ipynb` | Notebook versions of the same steps, calling the scripts |
| `dataset.yaml` | YOLOv5 dataset config (relative paths, works on any OS) |
| `yolov5.yaml` | Model config: identical to the pinned `yolov5/models/yolov5s.yaml` except `nc: 1` |
| `yolov5s.pt` | COCO-pretrained YOLOv5s weights used as the starting point (14 MB) |
| `datasets/Oil Spills Dataset/` | Images and YOLO-format labels (see below) |
| `datasets/excluded/` | Images removed from training, with the reasons (see its README) |
| `verification/` | `check_dataset.py` (data integrity), `run_smoke.py` (smoke test), `run_full.py` (longer CPU run), `summarize_comet.py` (2023 logs), `logs/` and `results/` with their output |
| `yolov5/` | Git submodule: `ultralytics/yolov5` pinned at `84ec8b5` (v7.0-240, Nov 2023) |
| `runs/` | Training, evaluation and detection outputs (git-ignored) |

## Dataset

`datasets/Oil Spills Dataset/` uses the standard YOLO layout (`images/<split>/*.png`, `labels/<split>/*.txt`,
one `class cx cy w h` row per box, coordinates normalised to 0-1).

**Classes (1):** `0: Oil spill`

| Split | Images | Images with at least one spill | Background images (empty label file) | Boxes |
| --- | ---: | ---: | ---: | ---: |
| train | 159 | 83 | 76 | 86 |
| val | 22 | 17 | 5 | 17 |
| test | 20 | 8 | 12 | 8 |
| **total** | **201** | **108** | **93** | **111** |

The counts come from `python verification/check_dataset.py`, with output in
[`verification/logs/check_dataset.txt`](verification/logs/check_dataset.txt). The check fails on any error.
On the current data it reports 0 errors and confirms:

* Every image has a label file and every label file has an image (empty file = background).
* Every label row is valid YOLO: class id `0`, and the whole box (`cx ± w/2`, `cy ± h/2`) lies inside [0, 1].
* No image is shared between train, val and test as an **exact copy** (same file name or same SHA-256).
* No **near-duplicate** crosses splits, by whole-image dHash at distance 6 or less. The threshold was set by eye:
  true duplicates scored 0-3, and the closest pairs of different photos scored 7 and 9.
* No pair on a short, hand-confirmed list of differently cropped duplicates crosses splits. Whole-image hashes
  cannot catch these.
* `obj.names`, `dataset.yaml` and `yolov5.yaml` agree on 1 class.

The check also prints 11 near-duplicate **warnings within train**: background photos that appear twice. They do
not leak across splits, but they give some backgrounds extra weight. Not every flagged pair was confirmed by eye.

The same checker **fails on earlier versions of the data**:

* `master`: 14 errors ([`check_dataset_master.txt`](verification/logs/check_dataset_master.txt)).
* This branch before the December 2026 exclusions (`44766c8`): 6 errors
  ([`check_dataset_prefix_44766c8.txt`](verification/logs/check_dataset_prefix_44766c8.txt)).

Both were checked from `git archive` exports of those commits.

### Data fixes (December 2026)

* **Misfiled labels:** four label files were saved under the wrong split. The labels for val images
  `Screenshot 2023-11-05 104113/105443/105449` were in `labels/train`, and the label for train image `104133`
  was in `labels/val`. YOLOv5 pairs labels to images by path, so it treated these four spill images as
  background. Each label now sits next to its image, with contents unchanged.
* **Six train images moved to [`datasets/excluded/`](datasets/excluded/README.md):**
  * Two screenshots of the labelling tool (`110208`, `110216`). They show the same photo as labelled image
    `103907`, with the annotation box drawn into the pixels. They had no label file, so they were being trained
    as background.
  * Four background images that are near-duplicates of test images (`205749`, `205854`, `104915`, `210025`).
    The test set is unchanged.

### What the images are

* **Capture dates and the label confound:** the file names show 109 images captured on 2023-11-05 and 92 on
  2023-11-06. Before the exclusions it was 112 and 95, of 207. **All 108 spill images are from 11-05.** All 92
  images from 11-06 are background. In the training set the date predicts the label perfectly. See the
  capture-date table in `check_dataset.txt` and the Limitations section.
* Most images are aerial or drone photos of water, but not all. Some are ground-level photos of oil sheen on
  gravelly ground, for example `train/Screenshot 2023-11-05 103907.png`. This was seen in spot checks, not
  a full review.
* `obj.data`, `obj.names`, `train.txt`, `val.txt` and `test.txt` are left over from the Darknet/YOLOv4 export.
  YOLOv5 does not use them, and the list files still name the excluded images.
* The original source and licence of the photos are not recorded in this repo. Check them before you reuse or
  redistribute the images.

## Setup

Requires git and a Python version that torch 2.5.1 supports. It was tested with Python 3.12; the default
Python 3.14 on the test machine was not used because torch 2.5.1 has no wheels for it.

```bash
git clone https://github.com/shauryaUSA/oil-spills.git
cd oil-spills
git submodule update --init --depth 1        # fetches YOLOv5 at the pinned commit

python -m venv .venv                         # or: uv venv --python 3.12 .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# CPU-only PyTorch (small download). For an NVIDIA GPU, use the matching CUDA index
# from https://pytorch.org instead, e.g. .../whl/cu121
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

If you already cloned without the submodule, the `yolov5/` folder will be empty. Run the `git submodule` command above.

**Windows tip:** if the repo lives in a very deep folder, you may see `Filename too long` from git or
`DLL load failed ... filename or extension is too long` from Python. Clone to a shorter path such as `C:\src\oil-spills`.
You can also run `git -c core.longpaths=true submodule update --init --depth 1`.

### Why a pinned submodule rather than a pip package?

The project was written against YOLOv5's own `train.py` / `val.py` / `detect.py` at a specific commit. That
commit was already recorded in the repo as a gitlink, but `.gitmodules` was missing, so the code could not be
fetched. Registering it as a real submodule keeps the exact code the project was built and tuned with, and
makes it reproducible.

The alternatives were weaker fits:

* The `ultralytics` package (YOLOv8 and later) offers "YOLOv5u", a reworked anchor-free variant. Ultralytics
  documents that it is not compatible with original YOLOv5 checkpoints such as `yolov5s.pt`. This was not
  tested here.
* The third-party `yolov5` PyPI package repackages a different YOLOv5 snapshot, so it would not match the
  commit the project used.

The trade-off is that the pinned commit predates some library changes. That is why `requirements.txt` pins
`torch<2.6` (newer versions default `torch.load(weights_only=True)`), `numpy<2`, `setuptools<81`
(`pkg_resources`) and `ultralytics==8.0.207`.

## Usage

All scripts run from any directory. They fill in this project's defaults and pass any extra flags straight
through to YOLOv5. Use `--help` for options.

### Train

```bash
# Full run (GPU recommended): 100 epochs at 640 px, starting from COCO-pretrained yolov5s.pt
python scripts/train.py --epochs 100 --imgsz 640 --batch-size 16

# Quick CPU smoke test
python scripts/train.py --epochs 2 --imgsz 320 --batch-size 8 --device cpu --name smoke

# Extra YOLOv5 flags pass through, e.g. cosine LR and early stopping
python scripts/train.py --epochs 150 -- --cos-lr --patience 30
```

Outputs go to `runs/train/<name>/`. This includes `weights/best.pt`, `results.csv`, `results.png`,
PR/F1 curves and the confusion matrix.

**Comet logging (optional):** `pip install comet_ml` and set `COMET_API_KEY` in your environment.
YOLOv5 then logs runs automatically. Don't paste API keys into notebooks or commit `.comet.config`.

### Evaluate

```bash
python scripts/evaluate.py                       # best.pt of the newest *finished* training run, test split
python scripts/evaluate.py --task val --weights runs/train/exp/weights/best.pt
```

This prints precision, recall, mAP@0.5 and mAP@0.5:0.95, and saves plots to `runs/val/<name>/`.

### Detect

```bash
python scripts/detect.py                                   # test images, best.pt of the newest finished run
python scripts/detect.py --source path/to/image_or_folder --conf-thres 0.4
python scripts/detect.py --source 0                        # webcam
python scripts/detect.py --source tcp://127.0.0.1:8888     # network stream (e.g. Raspberry Pi camera)
python scripts/detect.py -- --save-txt --save-conf         # also write YOLO-format predictions
```

Annotated images and videos go to `runs/detect/<name>/`.

Without `--weights`, `evaluate.py` and `detect.py` use `best.pt` from the most recently **finished** run
in `runs/train/`. A run counts as finished when it has `results.csv`, `results.png`, `weights/last.pt` and
`weights/best.pt`; YOLOv5 writes `results.png` only when training ends. Interrupted or still-running runs are
skipped, and the chosen run and the weights' mtime are printed. The scripts never fall back to the generic
COCO `yolov5s.pt`, which has no "Oil spill" class. For runs trained with `--noplots`, pass `--weights`.

## Results

### 2023 experiment logs

The repo previously tracked 21 offline [Comet](https://www.comet.com) logs (`.cometml-runs/*.zip`) from
November 2023. `python verification/summarize_comet.py` reads them from git history and summarises them; its
output is in [`verification/logs/comet_runs_summary.txt`](verification/logs/comet_runs_summary.txt).
**None of the runs logged any training metric, so there are no 2023 accuracy numbers to report.**

* 8 archives are empty.
* 10 crashed with `Dataset not found`. The 2023 `dataset.yaml` used paths that YOLOv5 could not resolve
  (it was fixed in this version).
* 1 crashed with `FileNotFoundError`. The logged command used `--weights yolov5.pt`, probably a typo for `yolov5s.pt`.
* 2 crashed with `RuntimeError: non-positive stride is not supported`. The cause was not investigated. The
  smoke test below does not hit this error.

All 13 non-empty runs used `--batch 165 --epochs 3`. The raw logs also record the machine's hostname, local IP
and user name, so they are now untracked and git-ignored. They are still in git history.

### CPU training runs (December 2026, cleaned data)

Two longer runs were trained on CPU from the COCO-pretrained `yolov5s.pt`, on the cleaned dataset (159 train /
22 val / 20 test images). Both used 320 px and batch 16. Each was run with
`python verification/run_full.py ...`, and every number below is copied from the log named next to it in
[`verification/logs/`](verification/logs/).

**How the reported model was chosen.** The settings for each run were fixed before it started.
`cpu_full` ran 30 epochs with patience 10. Its val metrics were still rising at the last epoch and it used about
25 of the ~90 minute budget, so a second run was planned: `cpu_long`, 60 epochs with patience 15.

The selection rule was set before any test result was read. The reported model is the run whose final
`best.pt` validation has the higher YOLOv5 **val** fitness (0.1·mAP@0.5 + 0.9·mAP@0.5:0.95). Within each run,
YOLOv5 also picks `best.pt` by val fitness. The test split was never used for any choice.

| | `cpu_long` (**reported model**) | `cpu_full` (not selected) |
| --- | --- | --- |
| Settings | 60 epochs max, patience 15 | 30 epochs, patience 10 |
| Training | Early-stopped after 56 epochs, best at epoch 40; `56 epochs completed in 0.691 hours` (`long_train.txt`) | `30 epochs completed in 0.417 hours`, best at the last epoch (`full_train.txt`) |
| Weights | `runs/train/cpu_long/weights/best.pt`, SHA-256 `f17ed6c8...` (`long_weights_info.txt`) | `runs/train/cpu_full/weights/best.pt`, SHA-256 `903e83bf...` (`full_weights_info.txt`) |
| Val, final `best.pt` validation in the train log (used for selection) | P 0.987, R 0.882, mAP@0.5 0.956, mAP@0.5:0.95 0.69 → fitness 0.717 | P 0.93, R 0.785, mAP@0.5 0.935, mAP@0.5:0.95 0.609 → fitness 0.642 |
| Val, `scripts/evaluate.py --task val` | P 0.978, R 0.882, mAP@0.5 0.974, mAP@0.5:0.95 0.685 (`long_evaluate_val.txt`) | P 0.993, R 0.765, mAP@0.5 0.939, mAP@0.5:0.95 0.602 (`full_evaluate_val.txt`) |
| **Test** (20 images, 8 boxes), `scripts/evaluate.py --task test` | **P 0.721, R 0.75, mAP@0.5 0.678, mAP@0.5:0.95 0.31** (`long_evaluate_test.txt`) | P 0.892, R 0.625, mAP@0.5 0.633, mAP@0.5:0.95 0.405 (`full_evaluate_test.txt`) |
| Detect on test images at conf 0.25, matched to ground truth at IoU 0.5 | TP 3, FP 3, missed 5 of 8 (`long_detect_test.txt`, `long_detect_match.txt`) | TP 5, FP 3, missed 3 of 8 (`full_detect_test.txt`, `full_detect_match.txt`) |

How to read these numbers:

* **Val overstates performance.** The val scores (mAP@0.5 above 0.93) are far higher than test. Val has only
  17 boxes and was used to pick the checkpoint and the run, so it is optimistic.
* **Test is the honest number, and it is modest.** The reported model reaches mAP@0.5 0.678 and
  mAP@0.5:0.95 0.31 on 8 test boxes.
* **The two runs cannot be told apart on test.** The val-selected `cpu_long` is *worse* than `cpu_full` on
  test mAP@0.5:0.95 and on detections at conf 0.25. With 8 test boxes, a single box changes recall by 0.125,
  so these differences are within noise.
* **Possible date shortcut.** The model may partly be detecting the capture session rather than oil (see
  Limitations).

Two val evaluations of the same `cpu_long` weights differ slightly (0.956/0.69 vs 0.974/0.685). The final
validation inside training uses the fused, half-precision model and a different batch size.

Artifacts in [`verification/results/`](verification/results/), with no weights committed:

* `results.csv` (per-epoch losses and val metrics) for both runs.
* PR curves: val for both runs, and test for `cpu_long`.
* Four `cpu_long` detection examples, downscaled to JPEG.

#### What the `cpu_long` detections look like (test images, conf 0.25)

I looked at every annotated test image in `runs/detect/cpu_long/` and compared it with the ground-truth labels.
The match log is `long_detect_match.txt`.

* **True positives (3):** `104642`, `105139`, `105358`, at IoU 0.97, 0.75 and 0.64 and confidence 0.42-0.64.
  Example: [`TP_2023-11-05_104642.jpg`](verification/results/cpu_long/detect_examples/TP_2023-11-05_104642.jpg)
  shows an aerial orange-brown slick, boxed across nearly the whole frame. The labelled box is nearly
  full-frame as well.
* **False positive on a look-alike:** `105250` is a tanker trailing a **black smoke plume**. The model boxed the
  smoke (conf 0.31), while the labelled spill is the dark lower half of the frame, so it is both an FP and a
  miss. See [`FP_smoke_2023-11-05_105250.jpg`](verification/results/cpu_long/detect_examples/FP_smoke_2023-11-05_105250.jpg).
* **False positive on plain water:** `205306` is a background image of choppy sea, boxed as a whole frame
  (conf 0.27). See [`FP_background_2023-11-06_205306.jpg`](verification/results/cpu_long/detect_examples/FP_background_2023-11-06_205306.jpg).
* **Poor localisation:** on `105512` the box spans almost the full width, while the labelled slick is narrower.
  IoU is 0.34, so it counts as an FP plus a miss.
* **Misses with no detection (3):** `104513`, `104530`, `105546`. Example:
  [`miss_2023-11-05_104513.jpg`](verification/results/cpu_long/detect_examples/miss_2023-11-05_104513.jpg)
  shows a large, clearly visible dark slick that gets no box at conf 0.25.
* The other 11 test background images had no detections: the 10 remaining 11-06 images and `105005`, the only
  11-05 background.

**Verdict:** after about 66 minutes of CPU training across both runs (0.417 h + 0.691 h, not counting dataset
scanning and evaluation), the detector finds some large,
obvious slicks. It misses others, confuses smoke and choppy water with oil, and often boxes most of the frame.
It is a working baseline, not a usable oil spill detector.

### Smoke test (this version)

`python verification/run_smoke.py` runs the whole pipeline:

1. dataset check
2. 2-epoch, 320 px CPU fine-tune
3. evaluation on the **test** split
4. detection on the 20 test images

It saves each step's output to [`verification/logs/`](verification/logs/). The logs are cleaned before saving:
absolute paths become `<repo>`/`<home>`, colour codes and progress-bar redraws are removed, and a fixed list of
repeated environment warnings is dropped. Each log header records the count of dropped lines.

This run only proves that the pipeline works. **Two CPU epochs are far too few to learn the task, so these
are not model-quality numbers.**

| Step | Result | Evidence |
| --- | --- | --- |
| Environment | Python 3.12.16, torch 2.5.1+cpu (no CUDA), yolov5 @ `84ec8b5` | `environment.txt` |
| Dataset check | Not re-run for the smoke logs. The smoke run used the data **before** the six December 2026 exclusions (165 train images); the old checker passed it, the current checker fails it (see `check_dataset_prefix_44766c8.txt`) | — |
| Train (2 epochs, 320 px, batch 8, CPU) | Exit 0; `2 epochs completed in 0.084 hours`. Final "Validating best.pt" on val (22 images, 17 boxes): P 0.0229, R 0.588, mAP@0.5 0.0406, mAP@0.5:0.95 0.00991. This differs from the epoch-2 line in the same log (0.0194 / 0.824 / 0.0341 / 0.0108), because the per-epoch line scores the in-memory EMA model, while the final line reloads `best.pt`, fuses it and casts it to half precision (`yolov5/train.py`, around line 419). The NMS time limit noted below can also vary from run to run | `train.txt` |
| Weights used below | `runs/train/smoke/weights/best.pt`, written by this run (mtime later than the train start), SHA-256 `f0c88f31...` | `weights_info.txt` |
| Evaluate, **test** split (20 images, 8 boxes) | Exit 0; P 0.00111, R 0.625, mAP@0.5 0.02, mAP@0.5:0.95 0.00665 | `evaluate_test.txt` |
| Detect, test images, default conf 0.25 | Exit 0; 20 images processed, **0 detections** (the 2-epoch model's scores are all below 0.25) | `detect_test.txt` |
| Detect, test images, conf 0.01 (run separately with the same weights; SHA-256 re-checked) | Exit 0; detections on all 20 images, 2447 boxes in total, and 20 YOLO label files saved. At this threshold an untrained model mostly produces noise; the run only shows that drawing and saving work | `detect_test_conf0.01.txt` |

**Caveat:** the run shared a heavily loaded CPU with other jobs. YOLOv5 printed `WARNING NMS time limit ...
exceeded` during validation and testing (visible in `train.txt` and `evaluate_test.txt`). When that happens,
NMS stops early and some detections are dropped, which can lower the reported metrics further.

To get meaningful numbers, train for about 100 epochs at 640 px on a GPU (free Colab or Kaggle GPUs work).
Then run `python scripts/evaluate.py --task test` and record the result here.

## Limitations

* **Tiny dataset:** 108 positive images and 111 boxes in total (see `verification/logs/check_dataset.txt`).
  The test split has only 8 boxes, so test mAP is very noisy (one box = 0.125 recall). The differences between the
  two CPU runs on test are within this noise.
* **Capture date predicts the label (shortcut risk):** all 108 spill images were captured on 2023-11-05, and
  every 2023-11-06 image is background. In the training set the date separates spill from background
  perfectly. A model can score well by recognising the 11-06 photo session (style, sources, framing) rather
  than oil. The test set cannot rule this out, because only one test image (`105005`, an 11-05 background)
  breaks the pattern. Adding spill images from other sources and backgrounds similar to the spill photos
  would be needed to measure this.
* **Screenshots, not sensor data:** the images are RGB screenshots, with no SAR or multispectral data.
  Results will not transfer directly to satellite SAR, where most operational oil spill detection happens.
  It has not been checked whether look-alikes such as algal blooms, cloud shadows and low-wind slicks are
  included as background images. The reported model mistook a smoke plume for oil on one test image.
* **Single coarse class:** there is no distinction by thickness, type or age. Boxes are a poor fit for
  irregular slick shapes, and a segmentation model would match the task better.
* **No trained weights are shipped.** Only the COCO-pretrained `yolov5s.pt` is in the repo.
* **Pinned 2023 YOLOv5:** it is reproducible, but it needs the pins described above. Moving to a newer
  YOLOv5 commit would mean re-checking those pins.

## TODO

* Add a licence. The owner should choose one, and also confirm the licence of the dataset images.
  YOLOv5 itself is AGPL-3.0.
* Train a full model on a GPU, add its metrics to the Results section and publish `best.pt` as a GitHub
  release asset rather than committing it.
* Record the source of the images.
