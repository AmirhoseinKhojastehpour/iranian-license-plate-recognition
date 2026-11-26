<div align="center">

# Iranian License Plate Recognition

Finds Iranian license plates in car photos, reads the Persian characters, recognises the plate type and lets a reviewer correct the result in a desktop app.

Bachelor's final project in Computer Engineering, University of Science and Culture, Tehran (grade 20/20)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.9](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11n-111F68)](https://docs.ultralytics.com/)
[![YOLOv5](https://img.shields.io/badge/YOLOv5-characters-00A3E0)](https://github.com/ultralytics/yolov5)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.13-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

<img src="docs/images/review-gui.png" alt="Review app showing the car image with the detected plate, the cropped plate and the table of recognised plates" width="900">

</div>

## Overview

License plate recognition (ALPR) is used for access control, parking management, traffic monitoring and law enforcement. Iranian plates are a harder case than most Latin-script plates. They combine Persian digits and a Persian letter in a fixed layout: two digits, a letter, three digits and a two-digit regional code under the word ایران. Private, taxi, government, diplomatic, police and temporary transit plates differ in colour and layout, and some of them use letters that general OCR models rarely see. Photos taken outside add low light, glare, oblique angles, motion blur and dirt.

In early tests, EasyOCR returned unstable and often unrelated text for real plates and was very sensitive to preprocessing. This project therefore reads the characters with an object detector, determines the plate type from colour and layout, and uses the type to correct the character string with rules. A Tkinter review app shows each result next to the image it came from, so a person can fix the cases the models get wrong.

## Features

- Plate localisation with YOLO11n, fine-tuned on 13,204 images of the IR-LPR dataset.
- Character detection with a pre-trained YOLOv5 model, sorted left to right.
- Plate-type classification (private, taxi, government, diplomatic, police, temporary transit) from LAB and HSV colour statistics plus a line check for the temporary-plate layout.
- Rule-based post-processing that separates the main number from the regional code and inserts the letters the character model misses (D, پ, الف).
- Latin output such as `37v21517` in place of mixed right-to-left text, which is easier to read, store and search.
- A review app to edit and delete records and mark them as allowed or not allowed. All records are kept in `history.json`.
- Debug files for every run (car image with the detected box, plate crop, character boxes, `result.json`) in `runs_local/`.

## System architecture

Each stage is a separate function, so a model or a rule set can be swapped without changing the others. The review app loads both models once and reuses them for every image.

```mermaid
flowchart LR
    A[Car image] --> B["Plate detector<br/>YOLO11n · best.pt"]
    B --> C["Crop with 8% padding"]
    C --> D["Plate-type classifier<br/>Hough line + LAB/HSV colour"]
    C --> E["Character detector<br/>YOLOv5 · CharsYolo.pt"]
    D --> F["Post-processing<br/>split · type rules · transliteration"]
    E --> F
    F --> G["Plate string<br/>e.g. 37v21517"]
    G --> H["Review app<br/>edit · allow / deny · delete"]
    H --> I[("runs_local/<br/>history.json")]
```

The sequence diagram shows the calls for one image and how a manual review updates the stored history.

<p align="center">
  <img src="docs/images/sequence-diagram.png" alt="Sequence diagram of the processing pipeline" width="900">
</p>

## Method

### 1. Data preparation

The plate detector was trained on the car-image training set of [IR-LPR](https://github.com/mut-deep/IR-LPR). The notebook converts its Pascal VOC (XML) annotations to YOLO labels with one class, `plate`, and holds out a random 10% of the images (seed 42) for validation.

| Split | Images | Plates |
|---|---:|---:|
| Training | 13,204 | |
| Validation | 1,467 | 1,748 |

The validation images come from IR-LPR's training split. The official IR-LPR validation and test sets were not used.

### 2. Plate detection with YOLO11n

I fine-tuned the pretrained `yolo11n.pt` with Ultralytics on a Google Colab GPU ([`plate-detector-training-phase.ipynb`](plate-detector-training-phase.ipynb)). The nano model was chosen because the finished system runs on a laptop CPU.

| Setting | Value |
|---|---|
| Image size | 640 |
| Batch size | 16 |
| Epochs | up to 300, early stopping after 20 epochs without improvement |
| Mixed precision (AMP) | on |

At inference time the box with the highest confidence (at least 0.25) is cropped with 8% extra margin on each side, so the outer characters are not cut off.

### 3. Character detection with YOLOv5

The characters are read by `CharsYolo.pt`, a YOLOv5 model for Persian plate characters published by the [Persian License Plate Recognition (PLPR)](https://github.com/truthofmatthew/persian-license-plate-recognition) project. Classic YOLOv5 models do not load with the current Ultralytics package, so the model is loaded through `torch.hub` from a local copy of the YOLOv5 repository, which the code clones on the first run. Detections below a confidence of 0.35 are dropped and the rest are sorted by their x position.

I also tried grayscale conversion, CLAHE, Gaussian blur and adaptive thresholding on the plate crop. The YOLOv5 model did worse on heavily processed images, so the final version passes the crop unchanged and relies on post-processing instead.

### 4. Plate-type classification

`classify_plate_type_from_crop_rgb()` in [`plate_pipeline.py`](plate_pipeline.py) checks the layout first and then the colour.

1. Temporary transit plates have a horizontal bar in the right-hand strip. Canny edges and a probabilistic Hough transform look for this line in the right 22% of the crop.
2. The classifier trims the border, the flag strip on the left and the right edge. If fewer than 6% of the remaining pixels have a LAB chroma above 30, the plate is white, which means private. This check keeps white plates photographed under bluish light from being labelled diplomatic.
3. Otherwise the share of each hue among the coloured pixels decides the type:

| Dominant colour | Plate type | Letter set by post-processing |
|---|---|---|
| Blue | Diplomatic / service | D |
| Green | Police | پ |
| Yellow | Taxi | |
| Red | Government | الف |
| No colour above 22% | Unknown | |

The type confidence is the margin between the strongest and the second strongest colour, scaled by the share of coloured pixels. The characters can overrule the colour: a plate with a Persian letter cannot be diplomatic, and a plate with six or more digits, no letter and no clean two-digit regional code is treated as diplomatic.

### 5. Post-processing

`postprocess_text()` turns the sorted detections into the final plate string.

1. Arabic letter forms (ك, ي) are mapped to their Persian forms (ک, ی). Labels the model gets wrong consistently can be remapped from the command line, for example `--alias ص=د`.
2. Characters to the right of 78% of the plate width belong to the regional code, of which the last two digits are kept. Government plates use 86% because one of their digits sits close to the regional strip.
3. The first non-digit is the letter position. On police and government plates the letter from the table above is written there when the type confidence is at least 0.55. When a diplomatic plate was read as digits only, D is inserted as the third character.
4. On temporary plates, two characters from the left and three from the right of the main area are kept.
5. On government plates, the command-line pipeline runs a second detection pass with a lower threshold on the area right of الف, because the digit there is often missed.
6. The letter is transliterated to Latin. Each result is stored as `37و215|17`, `37v215|17` and the compact form `37v21517` that the review app shows.

<details>
<summary>Persian to Latin letter mapping</summary>

| Persian | Latin | Persian | Latin | Persian | Latin | Persian | Latin |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| الف | a | د | d | ص | sad | ق | ghaf |
| ب | b | ذ | zal | ض | zad | ک | kaf |
| پ | p | ر | r | ط | ta | گ | gaf |
| ت | t | ز | ze | ظ | za | ل | lam |
| ث | se | ژ | zhe | ع | ein | م | m |
| ج | j | س | sin | غ | ghein | ن | n |
| چ | ch | ش | shin | ف | f | و | v |
| ح | he | خ | kh | ه | h | ی | ye |

</details>

### 6. Review app

[`plate_review_console_gui.py`](plate_review_console_gui.py) is a Tkinter app. It runs the pipeline in a background thread so the window stays responsive, and shows the car image with the detected box, the plate crop and a table of all records. Private, taxi and public plates start as allowed (green); all other types start as not allowed (red). For the selected record the reviewer can correct the plate text or type, switch it between allowed and not allowed, or delete it. A deleted record disappears from the table, but its files stay in `runs_local/`.

Every change is saved to `runs_local/history.json`, so it stays visible which results needed a human correction. The table uses the compact Latin string because mixing right-to-left letters with left-to-right digits made the character order easy to misread.

## Results

### Plate detection

Validation set (1,467 images, 1,748 plates):

| Epoch | Precision | Recall | mAP@50 | mAP@50-95 |
|---:|---:|---:|---:|---:|
| 1 | 0.737 | 0.706 | 0.633 | 0.435 |
| 12 | 0.799 | 0.718 | 0.723 | 0.547 |
| 14 | 0.824 | 0.699 | 0.728 | 0.546 |

The training log ends during epoch 15, so the model was trained for 14 full epochs of about 5.5 minutes each. `models/best.pt` is the best checkpoint of this run. Early stopping had not triggered yet, so a longer run may still improve the detector.

### Example

From left to right: detected plate, plate crop and character boxes for a test image with heavy noise. The final output is `37v21517`.

<p align="center">
  <img src="docs/images/pipeline-example.png" alt="Detected plate, plate crop and character boxes for one test image" width="800">
</p>

### Speed

Mean time per image on the CPU of an Apple Silicon MacBook Pro, measured on 50 test images:

| Stage | Time per image |
|---|---:|
| Plate detection (YOLO11n) | 53.0 ms |
| Character detection (YOLOv5) | 52.4 ms |
| Post-processing | 0.4 ms |

[`benchmark-test.py`](benchmark-test.py) times the plate detector alone. On the same 50 images it measured 57.2 ms per image and 16.3 images per second including image loading. To repeat the measurement, put `.jpg` car images into a folder `assets/benchmark-images/` and run `python benchmark-test.py`.

### Error analysis

| Error | Cause |
|---|---|
| Special letters missing or wrong (D, police and diplomatic symbols) | the character model has few or no examples of them |
| Date digits read as part of temporary plates | the validity date is printed on the plate |
| Digit next to الف missed on government plates | overlap and low contrast |
| Outer characters cut off | crop without enough margin |
| A private plate classified as temporary, which drops a digit (`207.png`: `88ghaf3540` for ۸۸ ق ۳۵۵ ۴۰) | the line check found a horizontal line on a plate without a bar |

## Repository structure

```text
iranian-license-plate-recognition/
├── plate_pipeline.py                    # detection, plate type, post-processing, command line
├── plate_review_console_gui.py          # Tkinter review app
├── benchmark-test.py                    # runtime of the plate detector
├── plate-detector-training-phase.ipynb  # Colab: label conversion and YOLO11n training
├── models/
│   ├── best.pt                          # plate detector trained in this project (YOLO11n)
│   └── CharsYolo.pt                     # character detector from PLPR (YOLOv5)
├── requirements.txt
├── environment.yml
└── LICENSE
```

`yolov5/`, `runs_local/` and `history.json` are created when the code runs and are not tracked by Git.

## Installation

Tested on macOS (Apple Silicon) with Python 3.12, PyTorch 2.9 and Ultralytics 8.4 on the CPU. Git has to be installed because the first run clones YOLOv5.

```bash
git clone https://github.com/AmirhoseinKhojastehpour/iranian-license-plate-recognition.git
cd iranian-license-plate-recognition
conda env create -f environment.yml
conda activate plateenv
```

In an existing Python 3.12 environment, `python -m pip install -r requirements.txt` installs the same pinned packages.

> [!NOTE]
> Run pip as `python -m pip` inside the active environment so the packages go to the right interpreter. On some pip versions the automatic dependency update of Ultralytics failed with an `InvalidMarker` error. Installing the pinned versions first avoids it.

Test images are not included. Any car photo works, for example one from the [IR-LPR test set](https://github.com/mut-deep/IR-LPR).

## Usage

### Review app

```bash
python plate_review_console_gui.py --best models/best.pt --chars models/CharsYolo.pt --device cpu --conf 0.35
```

These values are also the defaults, so `python plate_review_console_gui.py` without options starts the same app.

Click **انتخاب تصویر خودرو…** (select car image) and choose a photo. The result appears in the table. **ویرایش دستی** edits the selected record, **حذف رکورد** deletes it and **تغییر وضعیت مجاز/غیرمجاز** switches it between allowed and not allowed.

### Command line

`plate_pipeline.py` runs the same pipeline on a single image without the app and prints the plate:

```bash
python plate_pipeline.py --best models/best.pt --chars models/CharsYolo.pt --image path/to/car.jpg --no-show --display both
```

`--verbose` also prints every detected character, `--json` prints the result as one line of JSON, and `--save` writes the debug images to `runs_local/`.

## Limitations and future work

The character model does not cover the special letters and symbols of rare plate types, and there is little clean training data for temporary and diplomatic plates. Part of the pipeline depends on the older YOLOv5 code, which caused most of the version conflicts during setup. Temporary plates need their own layout handling to keep the validity date out of the plate number, and plate-level accuracy still has to be measured on a larger labelled test set.

Planned next steps:

- video input with tracking and a vote over several frames
- a trained plate-type classifier (for example MobileNetV3-Small) in place of the colour rules
- retraining the character model on samples corrected in the review app, including D
- faster inference with ONNX or TensorRT and INT8 quantisation
- SQLite storage with statistics and CSV export

## Acknowledgements

- Dataset: M. Rahmani, M. Sabaghian, S. M. Moghadami, M. M. Talaie, M. Naghibi and M. A. Keyvanrad, *IR-LPR: Large Scale of Iranian License Plate Recognition Dataset* ([GitHub](https://github.com/mut-deep/IR-LPR), [arXiv:2209.04680](https://arxiv.org/abs/2209.04680)), GPL-3.0.
- Character model: `CharsYolo.pt` from [Persian License Plate Recognition (PLPR)](https://github.com/truthofmatthew/persian-license-plate-recognition), GPL-3.0.
- Libraries: [Ultralytics](https://github.com/ultralytics/ultralytics), [YOLOv5](https://github.com/ultralytics/yolov5), [PyTorch](https://pytorch.org/) and [OpenCV](https://opencv.org/).

## License

The code is released under the [GNU Affero General Public License v3.0](LICENSE), the license of Ultralytics YOLO and YOLOv5. `CharsYolo.pt` and the IR-LPR dataset are distributed by their authors under GPL-3.0.
