# Excluded images

These files used to be in `datasets/Oil Spills Dataset/images/train/`. They were moved here
(not deleted) in December 2026 so the decision can be reviewed or reverted. YOLOv5 does not read this folder.

## `annotation-tool-screenshots/`

| Image | Why excluded |
| --- | --- |
| `Screenshot 2023-11-05 110208.png` | Screenshot of the labelling tool, not a clean photo |
| `Screenshot 2023-11-05 110216.png` | Same, with the tool's selection handles and a "OIL SPILL 4 (MANUA…" tag |

* Both images show the same photo as the labelled train image `Screenshot 2023-11-05 103907.png`, with the
  annotation box drawn into the pixels.
* Neither image had a label file, so YOLOv5 trained on them as background: a visible spill marked "no oil".
* The original Darknet `train.txt` also leaves both out, while `103907` is listed.

## `near-duplicates-of-test/`

Each of these train images is a near-duplicate of a **test** image. Keeping them in train would leak test
content into training. All four were background images with empty label files, which are moved with them.
The test members stay in place, so the test set is unchanged.

| Excluded train image | Test image it duplicates | How it was found |
| --- | --- | --- |
| `Screenshot 2023-11-06 205749` | `Screenshot 2023-11-06 204518` | dHash distance 2 |
| `Screenshot 2023-11-06 205854` | `Screenshot 2023-11-06 204937` | dHash distance 0 |
| `Screenshot 2023-11-05 104915` | `Screenshot 2023-11-05 105005` | dHash distance 3 |
| `Screenshot 2023-11-06 210025` | `Screenshot 2023-11-06 205306` | Different crop of the same photo (dHash 18); confirmed by eye |

`verification/check_dataset.py` now fails if any of these pairs ends up split across train/val/test again.
