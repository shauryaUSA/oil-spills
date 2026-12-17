# Oil spill detection with YOLOv5

A 2023 biotech project that fine-tunes [YOLOv5s](https://github.com/ultralytics/yolov5) to draw bounding
boxes around oil spills in aerial images of water. The repository contains a small labelled dataset,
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
| `verification/` | `check_dataset.py` (data integrity), `run_smoke.py` (end-to-end smoke test), `summarize_comet.py` (2023 logs), and `logs/` with their output |
| `yolov5/` | Git submodule: `ultralytics/yolov5` pinned at `84ec8b5` (v7.0-240, Nov 2023) |
| `runs/` | Training, evaluation and detection outputs (git-ignored) |

## Dataset

`datasets/Oil Spills Dataset/` uses the standard YOLO layout (`images/<split>/*.png`, `labels/<split>/*.txt`,
one `class cx cy w h` row per box, coordinates normalised to 0-1).

**Classes (1):** `0: Oil spill`

| Split | Images | Images with at least one spill | Background images (no boxes) | Boxes |
| --- | ---: | ---: | ---: | ---: |
| train | 165 | 83 | 82 | 86 |
| val | 22 | 17 | 5 | 17 |
| test | 20 | 8 | 12 | 8 |
| **total** | **207** | **108** | **99** | **111** |

The counts come from `python verification/check_dataset.py`, with output in
[`verification/logs/check_dataset.txt`](verification/logs/check_dataset.txt). The same check confirms:

* There is no overlap between the train, val and test splits, by filename or by SHA-256 of the image bytes.
* All label rows are valid YOLO format: class id `0`, coordinates in [0, 1].
* `obj.names`, `dataset.yaml` and `yolov5.yaml` agree on 1 class.

Notes:

* **Label fix (Dec 2026):** four label files had been saved under the wrong split. The labels for val images
  `Screenshot 2023-11-05 104113/105443/105449` were in `labels/train`, and the label for train image `104133`
  was in `labels/val`. YOLOv5 pairs labels to images by path, so it treated these four spill images as
  background. Each label now sits next to its image, with contents unchanged.
* Two train images (`Screenshot 2023-11-05 110208.png`, `110216.png`) have no label file. YOLOv5 treats them
  as background. Whether they really contain no spill has not been checked.
* Filenames indicate the images are PNG screenshots taken on 2023-11-05. The one image spot-checked
  (`test/Screenshot 2023-11-05 104513.png`) is an aerial photo of a sea surface.
* `obj.data`, `obj.names`, `train.txt`, `val.txt` and `test.txt` are left over from the Darknet/YOLOv4 export
  format. YOLOv5 does not use them. `obj.names` lists the same single class.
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
python scripts/evaluate.py                       # newest runs/train/*/weights/best.pt on the test split
python scripts/evaluate.py --task val --weights runs/train/exp/weights/best.pt
```

This prints precision, recall, mAP@0.5 and mAP@0.5:0.95, and saves plots to `runs/val/<name>/`.

### Detect

```bash
python scripts/detect.py                                   # test images, newest best.pt
python scripts/detect.py --source path/to/image_or_folder --conf-thres 0.4
python scripts/detect.py --source 0                        # webcam
python scripts/detect.py --source tcp://127.0.0.1:8888     # network stream (e.g. Raspberry Pi camera)
python scripts/detect.py -- --save-txt --save-conf         # also write YOLO-format predictions
```

Annotated images and videos go to `runs/detect/<name>/`.

`evaluate.py` and `detect.py` refuse to fall back to the generic COCO `yolov5s.pt`, because it has no
"Oil spill" class. Train first or pass `--weights`.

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
| Dataset check | 0 errors, 2 warnings (two train images without labels); no split overlap | `check_dataset.txt` |
| Train (2 epochs, 320 px, batch 8, CPU) | Exit 0; `2 epochs completed in 0.084 hours`. Val (22 images, 17 boxes) after epoch 2: P 0.0194, R 0.824, mAP@0.5 0.0341, mAP@0.5:0.95 0.0108 | `train.txt` |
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

* **Tiny dataset:** 108 positive images and 111 boxes in total (see `verification/logs/check_dataset.txt`). Expect high variance between runs and
  optimistic or unstable mAP on the 8-box test split.
* **Screenshots, not sensor data:** the images are RGB screenshots, with no SAR or multispectral data.
  Results will not transfer directly to satellite SAR, where most operational oil spill detection happens.
  It has not been checked whether look-alikes such as algal blooms, cloud shadows and low-wind slicks are
  included as background images.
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
