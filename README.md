# DBOD: Drift-Budgeted Source-Free Few-Shot Object Detection

DBOD adds new classes to a trained object detector from a few labelled images per class, without access to the data
the detector was trained on. It fine-tunes the detector on the few labelled images while keeping the drift of the
original (base) classes' outputs within a budget ε, and guides the features of the new objects with exemplar vectors
computed from MAE patch tokens of the labelled objects.

**Detectors.** The method is implemented for both detectors of the paper: YOLO11 (`DBOD.py`) and Deformable DETR
(`DBOD_DETR.py`). Due to the file-size limit of the supplementary material, the demo notebook and the
checkpoints are provided for YOLO11s only; for Deformable DETR, the code is provided and the source detector is
assumed to be trained on the base classes by the user (see below).

## Contents

| File | Description |
|---|---|
| `DBOD.py` | The method: model (YOLO11 with added class rows, frozen backbone), losses (novel detection loss, exemplar guidance, output drift), training with the budget search over the penalty weight μ, inference and AP50 evaluation. Usable as a module or from the command line. |
| `DBOD_DETR.py` | The method with Deformable DETR (Hugging Face `transformers`): model, losses, training at a fixed μ (as in the paper) or with the budget search, inference and evaluation. Code only (no checkpoint, no demo). |
| `demo.ipynb` | Step-by-step demo: packages, base detector, checkpoint, data, parameters, training, visualisation, evaluation. |
| `checkpoints/base_voc_split1_yolo11s.pt` | Source detector of the paper for PASCAL VOC split 1 (YOLO11s, 15 base classes). |
| `checkpoints/adapted_voc_split1_{1,2}shot.pt` | Adapted detectors (15 base + 5 novel classes) trained by `DBOD.py` with the default settings (ε = 0.5) on `data/kshot_1shot` and `data/kshot_2shot`. Load with `DBOD.load_model(path, base_checkpoint)`, or set `USE_RELEASED = True` in the demo. |
| `checkpoints/finetune_voc_split1_{1,2}shot.pt` | Baseline for comparison, *fine-tune all* of the paper: the same detector trained on the same K-shot sets with the novel detection loss only (no drift penalty, μ = 0; no guidance). It learns the novel classes but forgets the base classes. Used in the demo's evaluation, section (h). |
| `data/kshot_1shot`, `data/kshot_2shot` | K-shot sets of VOC split 1 (standard seed-0 lists): `images/`, `annotations/`, `classes.txt` (the novel classes: bird, bus, cow, motorbike, sofa) and the MAE tokens of their objects (`mae_tokens.pt`). |
| `data/copy_paste_backgrounds` | The 36 background photos of the copy-paste experiment (supplementary material, Sec. C.10), from Wikimedia Commons; `CREDITS.md` lists the author, licence and source of each. |
| `data/test` | 88 VOC2007 test images with full annotations (every one of the 20 classes appears at least 4 times), for the demo. |
| `requirements.txt` | Python packages. |

## Installation

```bash
pip install -r requirements.txt
```

The code was tested with PyTorch 2.14 and Ultralytics 8.4.191 (pinned in `requirements.txt`, since training uses an
internal Ultralytics loss function that may change between versions).

A CUDA GPU is recommended. One training takes about 7–10 minutes on a Google Colab T4 GPU for K = 1 (12–15 minutes
for K = 10), and DBOD's budget search runs four, so the full method takes about 30–40 minutes for K = 1. On Colab,
set `workers=2` (`--workers 2` on the command line) so that data loading keeps up with the GPU.

**MAE checkpoint.** The exemplar guidance encodes each K-shot object with the MAE ViT-B/16 encoder pre-trained on
ImageNet-1k (He et al., CVPR 2022). Its weights (about 340 MB, too large to include) are the public `timm` checkpoint
`vit_base_patch16_224.mae` (a conversion of the official `mae_pretrain_vit_base.pth`), which `timm` downloads
automatically the first time tokens are computed. The tokens of the example K-shot sets are included
(`data/kshot_*/mae_tokens.pt`), so the demo runs without the MAE weights; for new K-shot data they are computed once
and cached in the same place.

## Quick start

Open `demo.ipynb`, or use the command line:

```bash
# adapt the base detector to the novel classes (budget search, eps = 0.5)
# (the novel classes are read from data/kshot_1shot/classes.txt)
python DBOD.py train --base checkpoints/base_voc_split1_yolo11s.pt --kshot data/kshot_1shot \
    --eps 0.5 --out adapted_1shot.pt

# draw the detections on test images
python DBOD.py predict --model adapted_1shot.pt --base checkpoints/base_voc_split1_yolo11s.pt \
    --images data/test/images --out vis/

# AP50 on a labelled test folder (base and novel classes)
python DBOD.py eval --model adapted_1shot.pt --base checkpoints/base_voc_split1_yolo11s.pt --test data/test
```

All training settings (`--eps`, `--alpha`, `--mu_lo`, `--mu_hi`, `--search_runs`, `--epochs`, `--lr`, ...) default to
the values of the paper; `python DBOD.py train -h` lists them.

## Released adapted models

Trained by `DBOD.py` with the default settings (ε = 0.5, budget search over μ ∈ [0.1, 10], four trainings, seed 0):

| Model | K-shot set | Selected μ | Drift on the K-shot images | bAP50 / nAP50 on `data/test` (88 images) |
|---|---|---|---|---|
| `adapted_voc_split1_1shot.pt` | `data/kshot_1shot` | 1 | 0.432 | 71.0 / 40.9 |
| `adapted_voc_split1_2shot.pt` | `data/kshot_2shot` | 1.33 | 0.463 | 74.4 / 50.8 |

On `data/test` the source detector reaches 75.2 bAP50. The fine-tune-all baselines
(`finetune_voc_split1_{1,2}shot.pt`, the paper's runs at seed 0) reach 1.2 / 43.0 (K = 1) and 1.6 / 45.4 (K = 2):
without the drift budget, almost all of the base accuracy is lost. These 88 images give only an indication; the paper's numbers
are on the full VOC2007 test set.

## Using your own data

Each data folder has this layout:

```
my_kshot/
    images/         image files (.jpg, .png, ...)
    annotations/    one Pascal VOC XML file per image, with the same file name (photo1.jpg -> photo1.xml)
    classes.txt     K-shot folders only: the novel class names, one per line
```

In each XML file, every object has a `<name>` (its class) and a `<bndbox>` with `xmin`, `ymin`, `xmax`, `ymax` in pixels;
see any file in `data/kshot_1shot/annotations/` for an example. The names in `classes.txt` must be written exactly as in
the `<name>` tags. In a K-shot folder, label the objects of the novel classes; objects of other classes may stay
unlabelled. In a test folder, label every object (base and novel classes) if you want to compute AP.

The novel classes are taken from `classes.txt`; on the command line they can also be given explicitly with
`--novel name1 name2 ...`, which overrides the file. Any Ultralytics YOLO11 detection checkpoint can serve as the base
detector (`--base`).

## Deformable DETR

`DBOD_DETR.py` uses the same data format as `DBOD.py` and needs `transformers` (5.x) and `scipy` in addition. No
Deformable DETR checkpoint is included (file size): the source detector is assumed to be a Deformable DETR already
trained by the user on the base classes, given either as a Hugging Face `DeformableDetrForObjectDetection` folder
(`save_pretrained`, class names in `config.id2label`) or as a `.pt` file `{"names": base class names, "model": state dict}`.
The paper's source detector is vanilla Deformable DETR (4 feature levels, 300 queries, no box refinement, no
two-stage) with a ResNet-50 backbone initialised from ImageNet-1k.

```bash
# adaptation at a fixed penalty weight mu (the paper's Deformable DETR setting; --search runs the budget search)
python DBOD_DETR.py train --base my_base_detr --kshot data/kshot_1shot --mu 1 --out adapted_detr_1shot.pt

# AP50 on a labelled test folder
python DBOD_DETR.py eval --model adapted_detr_1shot.pt --base my_base_detr --test data/test
```

As in the paper, the Deformable DETR adaptation trains the input projections and the class layers, for 750 iterations
of 8 images.

## Reproducing the paper

The paper's VOC results use the full VOC2007 test set (4,952 images) and the standard few-shot lists for K = 1, 2, 3,
5, 10 and three seeds. Convert the lists to the folder layout above and evaluate on VOC2007 test with
`DBOD.evaluate(model, folder, image_list=ids)`. Results vary from run to run by about the seed-to-seed spread reported
in the supplementary material.

**Random K-shot samples (appendix, Sec. C.4).** The same commands, with no other change, give the
sample study: each K-shot set includes 5 random samples, `vocsplit/seed1` to `seed5` (`box_{K}shot_{class}_train.txt`), instead of the standard seed-0 list, at
K = 1 and K = 10. For each list,
convert it to the folder layout above and train with training seed 0: YOLO11s with `DBOD.py train --eps 0.5`, and
Deformable DETR with `DBOD_DETR.py train --mu M` for M in {0.316, 1, 3.16}. The gain over LwF is
the nAP50 of a model minus the nAP50 of the LwF trade-off curve (its Pareto front, linearly interpolated) at the
model's bAP50, on VOC2007 test.

## Citation

```bibtex
@misc{nguyen2026dbod,
  title         = {{DBOD}: Drift-Budgeted Source-Free Few-Shot Object Detection},
  author        = {Nguyen, Duc Thanh},
  year          = {2026},
  eprint        = {2612.20793},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.20793}
}
```

## License

This code builds on [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and is released under the same
license. The example images are from PASCAL VOC.
