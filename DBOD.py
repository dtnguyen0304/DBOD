"""
DBOD: Drift-Budgeted Source-Free Few-Shot Object Detection (YOLO11).

A trained base detector (the "source model") is extended with new classes from K labelled images per class, without
any of the base training data. DBOD solves

    min_theta   L_N(theta) + alpha * L_con(theta)      subject to   U_T(theta) <= eps,

where L_N is the detection loss of the novel classes on the K-shot images, L_con is the exemplar guidance (an InfoNCE
loss that pulls the detector's feature of each K-shot object towards a guided vector computed from MAE patch tokens of
that object), and U_T is the drift of the base outputs (class and box logits) from the source model on the K-shot
images, weighted by the source model's confidence that an anchor is a base object. The constraint is enforced by an
outer search over the penalty weight mu: each candidate mu trains a model to completion on L_N + alpha L_con + mu U_T,
and the smallest mu whose final drift meets the budget is returned (bisection on a log scale).

Data format (see the demo notebook): a folder with images/ and annotations/ (Pascal VOC XML, one file per image,
object <name> = class name). A K-shot folder also has classes.txt, the novel class names (one per line); label only
the objects of those classes.

Command line:
    python DBOD.py train --base base_voc_split1_yolo11s.pt --kshot data/kshot_1shot --eps 0.5 --out adapted.pt
    python DBOD.py predict --model adapted.pt --images data/test/images --out vis/
    python DBOD.py eval --model adapted.pt --test data/test

This file is a self-contained re-implementation of the code used for the paper (same model, losses, augmentation and
schedule); results match the paper's up to run-to-run variation.
"""
import argparse
import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xyxy2xywh
from ultralytics.utils.tal import dist2bbox, make_anchors

SIZE = 640          # network input (square letterbox)
PAD = 114           # letterbox / mosaic padding value
N_BACKBONE = 11     # YOLO11 layers 0-10 form the frozen backbone
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# =====================================================================================================================
# Settings
# =====================================================================================================================
@dataclass
class Config:
    """Defaults are the settings of the paper (YOLO11s, every benchmark and K)."""
    eps: float = 0.5                 # drift budget
    alpha: float = 0.5               # weight of the guidance loss L_con
    tau: float = 0.1                 # InfoNCE temperature
    neg_filter: float = 0.25         # anchors the source model scores >= this for a base class are never negatives
    hard_neg_per_image: int = 64     # background hard negatives per image
    mu_lo: float = 0.1               # bracket of the outer search over mu
    mu_hi: float = 10.0
    search_runs: int = 4             # trainings of the outer search (bisection on a log scale)
    epochs: int = 30
    iters_per_epoch: int = 25
    batch: int = 16
    lr: float = 4e-4
    close_mosaic: int = 10           # no mosaic in the last epochs
    g_steps0: int = 500              # guidance-module steps before training
    g_steps: int = 100               # guidance-module steps at the start of every later epoch
    g_lr: float = 1e-3
    seed: int = 0
    workers: int = 0
    device: str = field(default_factory=default_device)


# =====================================================================================================================
# Data: Pascal VOC XML annotations
# =====================================================================================================================
def read_voc_xml(path):
    """-> [(class name, [x1, y1, x2, y2] in 0-based pixels, difficult)]"""
    objs = []
    for o in ET.parse(path).getroot().findall("object"):
        bb = o.find("bndbox")
        box = [float(bb.find(t).text) - 1 for t in ("xmin", "ymin", "xmax", "ymax")]
        d = o.find("difficult")
        objs.append((o.find("name").text.strip(), box, int(d.text) if d is not None and d.text else 0))
    return objs


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def read_classes(kshot_folder):
    """The novel class names listed in <kshot_folder>/classes.txt, one per line, in the order of the new class rows."""
    return [l.strip() for l in (Path(kshot_folder) / "classes.txt").read_text().splitlines() if l.strip()]


def load_kshot(folder, novel_names):
    """K-shot folder (images/, annotations/) -> [(image path, [(xyxy, novel class index, object id)])].
    Objects of other classes in the XML files are ignored; every listed object gets an id (its MAE token row)."""
    folder = Path(folder)
    images, n = [], 0
    for img in list_images(folder / "images"):
        objs = [(b, novel_names.index(c)) for c, b, _ in read_voc_xml(folder / "annotations" / f"{img.stem}.xml")
                if c in novel_names]
        if objs:
            images.append((img, [(b, ci, n + j) for j, (b, ci) in enumerate(objs)]))
            n += len(objs)
    if not images:
        raise ValueError(f"no object of {novel_names} in {folder}")
    return images


class KShotDataset(Dataset):
    """Training images: mosaic (except in the last `close_mosaic` epochs), random scale 0.5-1.5 and translation +-0.1,
    HSV jitter and horizontal flips. One epoch = iters_per_epoch x batch images, drawn so that every K-shot image
    appears equally often. augment=False: the K-shot images letterboxed, as they are."""

    def __init__(self, images, augment, cfg=None, close_mosaic=10, seed=0):
        self.images, self.augment = images, augment
        cfg = cfg or Config()
        self.epochs, self.close_mosaic, self.seed, self.epoch = cfg.epochs, close_mosaic, seed, 0
        self.length = cfg.iters_per_epoch * cfg.batch if augment else len(images)

    def __len__(self):
        return self.length

    def _load(self, idx):
        path, objs = self.images[idx % len(self.images)]
        img = cv2.imread(str(path))
        k = SIZE / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
        return img, [(np.array(b) * k, (ci, oid)) for b, ci, oid in objs]

    def _mosaic(self, idx, rng):
        canvas = np.full((2 * SIZE, 2 * SIZE, 3), PAD, np.uint8)
        xc, yc = (int(rng.uniform(SIZE // 2, 3 * SIZE // 2)) for _ in range(2))
        objs = []
        for q, j in enumerate([idx] + list(rng.integers(0, len(self), 3))):
            img, o = self._load(int(j))
            h, w = img.shape[:2]
            if q == 0:
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif q == 1:
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, 2 * SIZE), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif q == 2:
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(2 * SIZE, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, 2 * SIZE), min(2 * SIZE, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
            canvas[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            off = np.array([x1a - x1b, y1a - y1b] * 2)
            objs += [(b + off, r) for b, r in o]
        return canvas, objs

    def _letterbox(self, idx):
        img, objs = self._load(idx)
        canvas = np.full((SIZE, SIZE, 3), PAD, np.uint8)
        h, w = img.shape[:2]
        top, left = (SIZE - h) // 2, (SIZE - w) // 2
        canvas[top:top + h, left:left + w] = img
        off = np.array([left, top] * 2)
        return canvas, [(b + off, r) for b, r in objs]

    @staticmethod
    def _affine(img, objs, rng):
        s = rng.uniform(0.5, 1.5)
        t = rng.uniform(-0.1, 0.1, 2) * SIZE
        cin = np.array(img.shape[:2][::-1]) / 2
        M = np.float32([[s, 0, SIZE / 2 - s * cin[0] + t[0]], [0, s, SIZE / 2 - s * cin[1] + t[1]]])
        out = cv2.warpAffine(img, M, (SIZE, SIZE), borderValue=(PAD, PAD, PAD))
        area = lambda z: max(0.0, z[2] - z[0]) * max(0.0, z[3] - z[1])  # noqa: E731
        kept = []
        for b, r in objs:
            raw = np.array([b[0] * s + M[0, 2], b[1] * s + M[1, 2], b[2] * s + M[0, 2], b[3] * s + M[1, 2]])
            c = raw.clip(0, SIZE)
            frac = area(c) / max(area(raw), 1e-6)
            if frac > 0.1 and c[2] - c[0] > 2 and c[3] - c[1] > 2:
                kept.append((c, r))
        return out, kept

    @staticmethod
    def _hsv(img, rng):
        r = rng.uniform(-1, 1, 3) * np.array([0.015, 0.7, 0.4]) + 1
        hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        x = np.arange(256, dtype=np.float32)
        lut_h = ((x * r[0]) % 180).astype(np.uint8)
        lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
        lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v))), cv2.COLOR_HSV2BGR)

    def __getitem__(self, idx):
        rng = np.random.default_rng((self.seed, idx, self.epoch))
        if self.augment and self.epoch < self.epochs - self.close_mosaic:
            img, objs = self._mosaic(idx, rng)
        else:
            img, objs = self._letterbox(idx)
        if self.augment:
            img, objs = self._affine(img, objs, rng)
            img = self._hsv(img, rng)
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        if self.augment and np.random.default_rng((self.seed, idx, self.epoch, 1)).random() < 0.5:
            x = x.flip(2)
            objs = [(np.array([SIZE - b[2], b[1], SIZE - b[0], b[3]]), r) for b, r in objs]
        return x, objs


def collate(batch):
    """Ultralytics-style targets (batch_idx, class, normalised xywh) plus the object id of every box."""
    imgs, bi, cls, boxes, oid = [], [], [], [], []
    for i, (x, objs) in enumerate(batch):
        imgs.append(x)
        for b, (c, o) in objs:
            bi.append(i); cls.append(c); oid.append(o)
            boxes.append([(b[0] + b[2]) / 2 / SIZE, (b[1] + b[3]) / 2 / SIZE, (b[2] - b[0]) / SIZE, (b[3] - b[1]) / SIZE])
    return {"img": torch.stack(imgs), "batch_idx": torch.tensor(bi, dtype=torch.float32),
            "cls": torch.tensor(cls, dtype=torch.float32), "bboxes": torch.tensor(boxes, dtype=torch.float32).view(-1, 4),
            "obj": torch.tensor(oid, dtype=torch.long)}


# =====================================================================================================================
# Exemplar tokens: MAE ViT-B/16 (ImageNet-1k) patch tokens of every K-shot object
# =====================================================================================================================
MAE_MODEL = "vit_base_patch16_224.mae"
GREY = (124, 116, 104)          # ImageNet mean (BGR): the canvas around each object crop
MAE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
MAE_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def crop_canvas(img, box):
    """The object crop, longer side 224, centred on a grey 224x224 canvas, and its coverage mask."""
    x0, y0 = (max(0, int(np.floor(v))) for v in box[:2])
    x1, y1 = min(img.shape[1], int(np.ceil(box[2])) + 1), min(img.shape[0], int(np.ceil(box[3])) + 1)
    crop = img[y0:y1, x0:x1]
    k = 224 / max(crop.shape[:2])
    h, w = max(1, round(crop.shape[0] * k)), max(1, round(crop.shape[1] * k))
    crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    out = np.full((224, 224, 3), GREY, np.uint8)
    alpha = np.zeros((224, 224), np.uint8)
    py, px = (224 - h) // 2, (224 - w) // 2
    out[py:py + h, px:px + w] = crop
    alpha[py:py + h, px:px + w] = 255
    return out, alpha


def visible_patches(alpha, min_visible=4):
    """Indices of the 16x16 patches at least half covered by the crop (the grey padding is dropped)."""
    frac = (alpha > 0).reshape(14, 16, 14, 16).mean(axis=(1, 3)).reshape(-1)
    keep = np.nonzero(frac >= 0.5)[0]
    if len(keep) < min_visible:
        keep = np.argsort(-frac)[:min_visible]
    return torch.from_numpy(np.sort(keep))


@torch.no_grad()
def object_tokens(images, device):
    """-> {"tokens": (M, 196, 768), "mask": (M, 196) visible patches, "cls": (M,)} with rows in object-id order."""
    import timm
    vit = timm.create_model(MAE_MODEL, pretrained=True, num_classes=0).eval().to(device)
    objs = [(path, b, ci) for path, items in images for b, ci, _ in items]
    tokens = torch.zeros(len(objs), 196, 768, dtype=torch.float16)
    mask = torch.zeros(len(objs), 196, dtype=torch.bool)
    for i, (path, b, _) in enumerate(objs):
        canvas, alpha = crop_canvas(cv2.imread(str(path)), b)
        keep = visible_patches(alpha).to(device)
        x = torch.from_numpy(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None] / 255
        x = ((x - MAE_MEAN) / MAE_STD).to(device)
        tok = (vit.patch_embed(x) + vit.pos_embed[:, 1:])[:, keep]
        cls_tok = (vit.cls_token + vit.pos_embed[:, :1]).expand(1, -1, -1)
        out = vit.norm(vit.blocks(torch.cat([cls_tok, tok], 1)))[:, 1:]
        tokens[i, :len(keep)] = out[0].half().cpu()
        mask[i, :len(keep)] = True
    return {"tokens": tokens, "mask": mask, "cls": torch.tensor([ci for _, _, ci in objs])}


def kshot_tokens(kshot_folder, images, novel_names, device, log=print):
    """The MAE tokens of the K-shot objects, cached in <kshot_folder>/mae_tokens.pt. The cache is reused when it was
    made for the same images, boxes and classes; otherwise the tokens are computed (this needs the MAE weights, which
    timm downloads on first use) and the cache is written."""
    key = [[p.name, [[round(v, 2) for v in b] for b, _, _ in o], [novel_names[ci] for _, ci, _ in o]] for p, o in images]
    cache = Path(kshot_folder) / "mae_tokens.pt"
    if cache.exists():
        t = torch.load(cache, weights_only=True)
        if t.get("key") == json.dumps(key):
            log(f"MAE tokens loaded from {cache}")
            return t
    log("computing the MAE tokens of the K-shot objects")
    t = object_tokens(images, device)
    t["key"] = json.dumps(key)
    torch.save(t, cache)
    return t


# =====================================================================================================================
# Model: the source YOLO11 with one new row per novel class in the last classification convolution of each scale
# =====================================================================================================================
def run_layers(layers, save, x, y):
    """Ultralytics' layer routing for a slice of the network."""
    for m in layers:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in save else None)
    return x, y


def flat(maps):
    return torch.cat([m.flatten(2) for m in maps], 2)  # (B, C, anchors)


def add_class_rows(yolo, n_novel):
    """Append n_novel zero-weight rows (prior bias) to the last class convolution of each scale; base rows copied."""
    head = yolo.model.model[-1]
    n_base = head.nc
    rows = list(range(n_base)) + [None] * n_novel
    for i, branch in enumerate(head.cv3):
        old = branch[-1]
        new = nn.Conv2d(old.in_channels, len(rows), 1).to(old.weight.device, old.weight.dtype)
        with torch.no_grad():
            for j, r in enumerate(rows):
                if r is None:
                    new.weight[j].zero_()
                    new.bias[j] = math.log(5 / len(rows) / (640 / head.stride[i]) ** 2)
                else:
                    new.weight[j] = old.weight[r]
                    new.bias[j] = old.bias[r]
        branch[-1] = new
    head.nc = len(rows)
    head.no = head.nc + head.reg_max * 4


class DBODYolo(nn.Module):
    """YOLO11 with a frozen backbone (layers 0-10) and frozen batch-norm statistics; the neck and head are trained.
    forward() returns the base and novel class logits, the box logits, and the class-branch features (the input of
    the last class convolution), which are the detector's object features used by the guidance."""

    def __init__(self, base_weights, novel_names):
        super().__init__()
        yolo = YOLO(str(base_weights))
        self.base_names = list(yolo.names.values())
        self.novel_names = list(novel_names)
        self.n_base, self.n_novel = len(self.base_names), len(self.novel_names)
        add_class_rows(yolo, self.n_novel)
        det = yolo.model.float()
        self.layers, self.save = det.model, det.save
        head = self.layers[-1]
        self.register_buffer("stride", head.stride.clone())
        self.reg_max = head.reg_max
        self.register_buffer("proj", torch.arange(self.reg_max, dtype=torch.float))

    @property
    def names(self):
        return self.base_names + self.novel_names

    def set_trainable(self):
        for p in self.parameters():
            p.requires_grad_(False)
        head = self.layers[-1]
        trainable = ([p for m in self.layers[N_BACKBONE:-1] for p in m.parameters()]
                     + [p for b in (head.cv2, head.cv3) for p in b.parameters()])
        for p in trainable:
            p.requires_grad_(True)
        return trainable

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()  # the source statistics are kept
        return self

    def backbone(self, x):
        with torch.no_grad():
            return run_layers(self.layers[:N_BACKBONE], self.save, x, [])

    def neck(self, x, y):
        x, y = run_layers(self.layers[N_BACKBONE:-1], self.save, x, list(y))
        return [x if j == -1 else y[j] for j in self.layers[-1].f]

    def head(self, feats):
        head = self.layers[-1]
        box = [head.cv2[i](f) for i, f in enumerate(feats)]
        hid = [head.cv3[i][:-1](f) for i, f in enumerate(feats)]
        c = flat([head.cv3[i][-1](h) for i, h in enumerate(hid)])
        b = flat(box)
        return {"feats": feats, "base_box": b, "base_cls": c[:, :self.n_base], "novel_box": b,
                "novel_cls": c[:, self.n_base:], "novel_hid": flat(hid)}

    def forward(self, x):
        return self.head(self.neck(*self.backbone(x)))

    def decode(self, box_dist, feats):
        """(B, 4*reg_max, A) box logits -> (B, A, 4) xyxy in the 640x640 input frame."""
        anchors, strides = make_anchors(feats, self.stride, 0.5)
        b, _, a = box_dist.shape
        d = box_dist.permute(0, 2, 1).reshape(b, a, 4, self.reg_max).softmax(3) @ self.proj
        return dist2bbox(d, anchors, xywh=False) * strides


class SourceTeacher(nn.Module):
    """The frozen source model (base outputs only), run on the student's frozen backbone features."""

    def __init__(self, base_weights):
        super().__init__()
        det = YOLO(str(base_weights)).model.float().eval()
        self.layers, self.save = det.model, det.save
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x, y):
        x, y = run_layers(self.layers[N_BACKBONE:-1], self.save, x, list(y))
        head = self.layers[-1]
        feats = [x if j == -1 else y[j] for j in head.f]
        return {"base_box": flat([head.cv2[i](f) for i, f in enumerate(feats)]),
                "base_cls": flat([head.cv3[i](f) for i, f in enumerate(feats)])}


# =====================================================================================================================
# Losses
# =====================================================================================================================
class _Stub(nn.Module):
    def __init__(self, nc, stride, reg_max, device):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1, device=device))
        self.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)  # Ultralytics' default gains
        self.model = [SimpleNamespace(nc=nc, stride=stride, reg_max=reg_max)]


class NovelDetLoss:
    """L_N: Ultralytics' YOLO detection loss (task-aligned assignment, BCE, CIoU + DFL) on the novel class rows only,
    so the base rows get no gradient from the novel labels."""

    def __init__(self, model, device):
        self.crit = v8DetectionLoss(_Stub(model.n_novel, model.stride, model.reg_max, device))

    def __call__(self, out, batch):
        preds = {"boxes": out["novel_box"], "scores": out["novel_cls"], "feats": out["feats"]}
        assign, loss, _ = self.crit.get_assigned_targets_and_loss(preds, batch)
        return loss.sum(), assign


def output_drift(out, teacher_out):
    """U_T on one batch: |change| of the base class logits and box logits per anchor, averaged over outputs, then
    averaged over anchors with weights = the source model's max base-class probability (base objects count most)."""
    d = ((out["base_cls"] - teacher_out["base_cls"]).abs().mean(1)
         + (out["base_box"] - teacher_out["base_box"]).abs().mean(1))  # (B, A)
    w = teacher_out["base_cls"].detach().sigmoid().max(1).values
    return (w * d).sum() / w.sum().clamp_min(1e-12)


def object_features(out, batch, assign):
    """Mean class-branch feature over the anchors assigned to each labelled object -> (n, C), and the object rows."""
    fg, tgt_idx = assign[0], assign[1]
    hid = out["novel_hid"].permute(0, 2, 1)  # (B, A, C)
    bi = batch["batch_idx"].long()
    n = len(bi)
    if n == 0 or not fg.any():
        return hid.new_zeros(0, hid.shape[2]), torch.zeros(0, dtype=torch.long, device=hid.device)
    within = torch.zeros(n, dtype=torch.long, device=bi.device)
    for b in bi.unique():
        m = bi == b
        within[m] = torch.arange(int(m.sum()), device=bi.device)
    lut = torch.full((hid.shape[0], int(within.max()) + 1), -1, dtype=torch.long, device=bi.device)
    lut[bi, within] = torch.arange(n, device=bi.device)
    b_idx, a_idx = fg.nonzero(as_tuple=True)
    g = lut[b_idx, tgt_idx[b_idx, a_idx].clamp(max=lut.shape[1] - 1)]
    ok = g >= 0
    sums = hid.new_zeros(n, hid.shape[2]).index_add_(0, g[ok], hid[b_idx[ok], a_idx[ok]])
    cnt = torch.zeros(n, device=hid.device).index_add_(0, g[ok], torch.ones(int(ok.sum()), device=hid.device))
    keep = cnt > 0
    return sums[keep] / cnt[keep, None], keep.nonzero(as_tuple=True)[0]


def hard_negatives(out, batch, assign, k, exclude=None):
    """The k highest-scoring anchors per image that are neither assigned nor inside a labelled box, nor excluded
    (exclude: anchors the source model takes for base objects) -> their class-branch features."""
    fg, anchor_points, stride_t = assign[0], assign[3], assign[4]
    centres = anchor_points * stride_t
    inside = torch.zeros_like(fg)
    xyxy = torch.cat([batch["bboxes"][:, :2] - batch["bboxes"][:, 2:] / 2,
                      batch["bboxes"][:, :2] + batch["bboxes"][:, 2:] / 2], 1).to(fg.device) * SIZE
    for b, box in zip(batch["batch_idx"].long().tolist(), xyxy):
        inside[b] |= ((centres[:, 0] > box[0]) & (centres[:, 0] < box[2]) &
                      (centres[:, 1] > box[1]) & (centres[:, 1] < box[3]))
    if exclude is not None:
        inside |= exclude
    score = out["novel_cls"].detach().max(1).values.masked_fill(fg | inside, -1e9)
    idx = score.topk(k, dim=1).indices
    hid = out["novel_hid"].permute(0, 2, 1)
    return hid.gather(1, idx[..., None].expand(-1, -1, hid.shape[2])).reshape(-1, hid.shape[2])


class TokenGuidance(nn.Module):
    """g: MAE patch tokens of one object -> its guided vector u, in the detector's object-feature space.
    Linear + LayerNorm on every visible token, then a 2-layer pre-norm transformer over [OBJ] + tokens."""

    def __init__(self, dim_in=768, dim=128, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim_in, dim), nn.LayerNorm(dim))
        self.obj = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens, mask):
        x = torch.cat([self.obj.expand(len(tokens), -1, -1), self.proj(tokens.float())], 1)
        pad = torch.cat([mask.new_zeros(len(mask), 1), ~mask], 1)
        return self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])


def info_nce(u, pos, neg, tau):
    """Mean over the positives p of -log( e^{cos(u,p)/tau} / (e^{cos(u,p)/tau} + sum_n e^{cos(u,n)/tau}) )."""
    u = F.normalize(u, dim=1)
    s_p = F.normalize(pos, dim=1) @ u.T / tau
    s_n = torch.logsumexp(F.normalize(neg, dim=1) @ u.T / tau, 0)
    return (torch.logaddexp(s_p, s_n[None]) - s_p).mean()


def guidance_loss(U, obj_cls, pos, pos_cls, pos_obj, neg, tau):
    """L_con: for every novel class c in the batch and every object k of c, InfoNCE between its guided vector u_{c,k}
    and the features of that object (positives), against the background hard negatives and the features of the
    objects of the other novel classes; averaged over the objects of c, then over the classes."""
    terms = []
    for c in pos_cls.unique():
        same = pos_cls == c
        others = torch.cat([neg, pos[~same]])
        ts = [info_nce(U[o:o + 1], pos[pos_obj == o], others, tau)
              for o in (obj_cls == c).nonzero(as_tuple=True)[0].tolist() if (pos_obj == o).any()]
        if ts:
            terms.append(torch.stack(ts).mean())
    return torch.stack(terms).mean() if terms else None


class Guide:
    """Exemplar guidance: guided vectors U = g(MAE tokens of the K-shot objects). g is fitted with the detector frozen
    (g_steps0 steps before training, g_steps at the start of every epoch), alternating with the detector updates."""
    COLLECT_BATCHES, POS_BATCH, NEG_BATCH = 8, 512, 2048

    def __init__(self, tokens, cfg, feat_dim, teacher):
        dev = cfg.device
        self.cfg, self.teacher = cfg, teacher
        self.tok, self.mask, self.cls = tokens["tokens"].to(dev), tokens["mask"].to(dev), tokens["cls"].to(dev)
        self.g = TokenGuidance(dim=feat_dim).to(dev)
        self.opt = torch.optim.AdamW(self.g.parameters(), lr=cfg.g_lr, weight_decay=1e-2)
        self.U = None

    def sets(self, out, batch, assign, t_out):
        pos, keep = object_features(out, batch, assign)
        exclude = t_out["base_cls"].sigmoid().max(1).values >= self.cfg.neg_filter
        return pos, batch["cls"][keep].long(), batch["obj"][keep], \
            hard_negatives(out, batch, assign, self.cfg.hard_neg_per_image, exclude)

    @torch.no_grad()
    def collect(self, model, det, loader):
        model.eval()
        sets = []
        for k, batch in enumerate(loader):
            if k == self.COLLECT_BATCHES:
                break
            batch = {k: v.to(self.cfg.device) for k, v in batch.items()}
            x, y = model.backbone(batch["img"])
            out = model.head(model.neck(x, y))
            sets.append(self.sets(out, batch, det(out, batch)[1], self.teacher(x, y)))
        model.train()
        return [torch.cat(z) for z in zip(*sets)]

    def fit(self, model, det, loader, steps):
        P, Pc, Po, N = self.collect(model, det, loader)
        dev = self.cfg.device
        self.g.train()
        loss = None
        for _ in range(steps):
            i = torch.randint(len(P), (self.POS_BATCH,), device=dev)
            u = self.g(self.tok, self.mask)
            j = torch.randint(len(N), (self.NEG_BATCH,), device=dev)
            loss = guidance_loss(u, self.cls, P[i], Pc[i], Po[i], N[j], self.cfg.tau)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        self.g.eval()
        with torch.no_grad():
            self.U = self.g(self.tok, self.mask)
        return loss.item()

    def loss(self, out, batch, assign, t_out):
        s = self.sets(out, batch, assign, t_out)
        return guidance_loss(self.U, self.cls, *s, self.cfg.tau) if len(s[0]) else None


# =====================================================================================================================
# Training
# =====================================================================================================================
@torch.no_grad()
def kshot_drift(model, teacher, images, device):
    """The drift U_T of the trained model on the K-shot images as they are (no augmentation)."""
    model.eval()
    total, n = 0.0, 0
    for batch in DataLoader(KShotDataset(images, augment=False), batch_size=16, collate_fn=collate):
        x, y = model.backbone(batch["img"].to(device))
        total += float(output_drift(model.head(model.neck(x, y)), teacher(x, y))) * len(batch["img"])
        n += len(batch["img"])
    return total / n


def train_fixed_mu(base_weights, images, tokens, novel_names, mu, cfg, log=print):
    """Train one model to completion on L_N + alpha L_con + mu U_T. Returns (model, final K-shot drift)."""
    dev = cfg.device
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    model = DBODYolo(base_weights, novel_names).to(dev)
    trainable = model.set_trainable()
    model.train()
    teacher = SourceTeacher(base_weights).to(dev)
    det = NovelDetLoss(model, dev)
    guide = Guide(tokens, cfg, model.layers[-1].cv3[0][-1].in_channels, teacher) if cfg.alpha > 0 else None
    groups = [{"params": [p for p in trainable if p.ndim > 1], "weight_decay": 5e-4},
              {"params": [p for p in trainable if p.ndim <= 1], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.937, 0.999))
    ds = KShotDataset(images, augment=True, cfg=cfg, close_mosaic=cfg.close_mosaic, seed=cfg.seed)
    per_epoch = math.ceil(len(ds) / cfg.batch)
    warm = max(3 * per_epoch, 100)
    it, t0 = 0, time.time()
    say = tqdm.write if log is print else log  # prints that do not break the progress bar
    bar = tqdm(total=cfg.epochs * per_epoch, desc=f"training (mu = {mu:.3g})", unit="it", leave=False)
    for epoch in range(cfg.epochs):
        ds.epoch = epoch
        loader = DataLoader(ds, batch_size=cfg.batch, shuffle=True, num_workers=cfg.workers, collate_fn=collate,
                            generator=torch.Generator().manual_seed(cfg.seed + epoch))
        sums = {"det": 0.0, "con": 0.0, "drift": 0.0}
        for batch in loader:
            if guide is not None and it % per_epoch == 0:
                guide.fit(model, det, loader, cfg.g_steps0 if it == 0 else cfg.g_steps)
            lf = (1 - it / per_epoch / cfg.epochs) * 0.99 + 0.01  # linear decay after a warm-up
            for g in opt.param_groups:
                g["lr"] = cfg.lr * lf * min(1.0, (it + 1) / warm)
            batch = {k: v.to(dev) for k, v in batch.items()}
            x, y = model.backbone(batch["img"])
            out = model.head(model.neck(x, y))
            t_out = teacher(x, y)
            l_det, assign = det(out, batch)
            loss = l_det
            if guide is not None:
                l_con = guide.loss(out, batch, assign, t_out)
                if l_con is not None:
                    loss = loss + cfg.alpha * l_con
                    sums["con"] += l_con.item()
            u = output_drift(out, t_out)
            loss = loss + mu * u
            sums["det"] += l_det.item(); sums["drift"] += u.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 10.0)
            opt.step()
            it += 1
            bar.update(1)
            bar.set_postfix(det=f"{l_det.item():.2f}", drift=f"{u.item():.3f}")
        if (epoch + 1) % 5 == 0 or epoch == 0:
            say(f"  mu {mu:.3g} | epoch {epoch + 1}/{cfg.epochs} | " +
                " | ".join(f"{k} {v / per_epoch:.3f}" for k, v in sums.items()) + f" | {time.time() - t0:.0f}s")
    bar.close()
    return model, kshot_drift(model, teacher, images, dev)


def dbod_train(base_weights, kshot_folder, novel_names, cfg=None, log=print):
    """DBOD (Algorithm S1 of the supplementary material): bisection over log(mu) on [mu_lo, mu_hi] with
    cfg.search_runs trainings; returns the model of the smallest feasible mu (final K-shot drift <= eps). If no mu
    tried is feasible, a model is trained at mu_hi. Returns (model, info)."""
    cfg = cfg or Config()
    images = load_kshot(kshot_folder, novel_names)
    log(f"{len(images)} K-shot images, {sum(len(o) for _, o in images)} objects")
    tokens = kshot_tokens(kshot_folder, images, novel_names, cfg.device, log)
    lo, hi, best, tried = cfg.mu_lo, cfg.mu_hi, None, []
    for _ in range(cfg.search_runs):
        mu = float(f"{math.sqrt(lo * hi):.3g}")
        model, drift = train_fixed_mu(base_weights, images, tokens, novel_names, mu, cfg, log)
        ok = drift <= cfg.eps
        tried.append({"mu": mu, "drift": drift, "feasible": ok})
        log(f"mu {mu:.3g}: drift {drift:.3f} -> {'feasible' if ok else 'over budget'} (eps {cfg.eps})")
        if ok:
            hi, best = mu, (model, mu, drift)
        else:
            lo = mu
    if best is None:
        log(f"no mu tried met the budget; training at mu_hi = {cfg.mu_hi}")
        model, drift = train_fixed_mu(base_weights, images, tokens, novel_names, cfg.mu_hi, cfg, log)
        best = (model, cfg.mu_hi, drift)
        tried.append({"mu": cfg.mu_hi, "drift": drift, "feasible": drift <= cfg.eps})
    model, mu, drift = best
    return model.eval(), {"mu": mu, "drift": drift, "search": tried, "config": asdict(cfg)}


def save_model(model, path, info=None, half=True):
    """Saves the adapted weights (fp16 by default, as Ultralytics does; load_model restores fp32)."""
    sd = {k: (v.half() if half and v.is_floating_point() and k not in ("stride", "proj") else v).cpu()
          for k, v in model.state_dict().items()}  # CPU tensors: the file loads on any machine
    torch.save({"state_dict": sd, "base_names": model.base_names, "novel_names": model.novel_names,
                "info": info or {}}, path)


def load_model(path, base_weights, device=None):
    """An adapted model saved by save_model (the source checkpoint supplies the architecture)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = DBODYolo(base_weights, ck["novel_names"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device or default_device()).eval()


# =====================================================================================================================
# Inference and evaluation
# =====================================================================================================================
def letterbox(img):
    h, w = img.shape[:2]
    g = SIZE / max(h, w)
    nh, nw = round(h * g), round(w * g)
    canvas = np.full((SIZE, SIZE, 3), PAD, np.uint8)
    top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, g, (left, top)


@torch.no_grad()
def predict(model, imgs, conf=0.25, iou=0.7, max_det=300):
    """BGR images -> per image an (n, 6) array [x1, y1, x2, y2, score, class index into model.names]. Base and novel
    classes are detected jointly; each box takes its highest-scoring class."""
    dev = next(model.parameters()).device
    meta = [letterbox(im) for im in imgs]
    x = np.stack([cv2.cvtColor(m[0], cv2.COLOR_BGR2RGB) for m in meta]).transpose(0, 3, 1, 2)
    out = model(torch.from_numpy(x).to(dev).float() / 255)
    boxes = model.decode(out["base_box"], out["feats"])
    scores = torch.cat([out["base_cls"], out["novel_cls"]], 1)
    pred = torch.cat([xyxy2xywh(boxes).permute(0, 2, 1), scores.sigmoid()], 1)
    res = []
    for d, (_, g, (left, top)), im in zip(non_max_suppression(pred, conf, iou, max_det=max_det, max_time_img=10.0), meta, imgs):
        d = d.float().cpu().numpy()
        d[:, [0, 2]] = ((d[:, [0, 2]] - left) / g).clip(0, im.shape[1])
        d[:, [1, 3]] = ((d[:, [1, 3]] - top) / g).clip(0, im.shape[0])
        res.append(d)
    return res


def draw(img, dets, names, novel_names=()):
    """Boxes with class and score; novel classes in orange, base classes in blue."""
    out = img.copy()
    for x1, y1, x2, y2, s, c in dets.tolist():
        name = names[int(c)]
        col = (0, 140, 255) if name in novel_names else (200, 120, 40)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, col, 2)
        txt = f"{name} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (p1[0], max(0, p1[1] - th - 4)), (p1[0] + tw + 2, p1[1]), col, -1)
        cv2.putText(out, txt, (p1[0] + 1, max(th, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out


def voc_ap(rec, prec, use_07):
    if use_07:  # VOC07 11-point metric (used by the few-shot detection literature)
        return float(np.mean([prec[rec >= t].max() if (rec >= t).any() else 0.0 for t in np.arange(0, 1.1, 0.1)]))
    mrec, mpre = np.concatenate(([0.0], rec, [1.0])), np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _iou(box, boxes):
    ix1, iy1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    ix2, iy2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1 + 1, 0, None) * np.clip(iy2 - iy1 + 1, 0, None)
    a = (box[2] - box[0] + 1) * (box[3] - box[1] + 1)
    b = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    return inter / (a + b - inter)


def evaluate(model, test_folder, batch=16, image_list=None, log=print, predict_fn=None):
    """AP50 per class on a test folder (images/, annotations/ with every object labelled), Pascal VOC protocol:
    IoU 0.5, 'difficult' objects ignored, VOC07 11-point AP (and all-point AP). Returns a dict with per-class AP,
    bAP50 (mean over the base classes with test objects) and nAP50 (over the novel classes). predict_fn: the detector's
    prediction function (default: predict, for YOLO11; DBOD_DETR passes its own)."""
    test_folder = Path(test_folder)
    paths = list_images(test_folder / "images")
    if image_list is not None:
        keep = set(image_list)
        paths = [p for p in paths if p.stem in keep]
    names = model.names
    gts = {p.stem: read_voc_xml(test_folder / "annotations" / f"{p.stem}.xml") for p in paths}
    dets = {}
    bar = tqdm(total=len(paths), desc="evaluating", unit="img", leave=False)
    for k in range(0, len(paths), batch):
        chunk = paths[k:k + batch]
        for p, d in zip(chunk, (predict_fn or predict)(model, [cv2.imread(str(q)) for q in chunk], conf=0.001)):
            for x1, y1, x2, y2, s, c in d.tolist():
                dets.setdefault(names[int(c)], []).append((p.stem, s, [x1, y1, x2, y2]))
        bar.update(len(chunk))
    bar.close()
    per_class = {}
    for cls in names:
        R, npos = {}, 0
        for img_id, objs in gts.items():
            boxes = np.array([b for c, b, _ in objs if c == cls]).reshape(-1, 4)
            diff = np.array([d for c, _, d in objs if c == cls], dtype=bool)
            R[img_id] = (boxes, diff, np.zeros(len(boxes), dtype=bool))
            npos += int((~diff).sum())
        if npos == 0:
            continue  # no test object of this class
        cd = sorted(dets.get(cls, []), key=lambda d: -d[1])
        tp, fp = np.zeros(len(cd)), np.zeros(len(cd))
        for i, (img_id, _, box) in enumerate(cd):
            boxes, diff, used = R[img_id]
            if len(boxes) == 0:
                fp[i] = 1
                continue
            ious = _iou(np.array(box), boxes)
            j = int(ious.argmax())
            if ious[j] >= 0.5:
                if diff[j]:
                    continue
                if not used[j]:
                    tp[i], used[j] = 1, True
                else:
                    fp[i] = 1
            else:
                fp[i] = 1
        tp, fp = np.cumsum(tp), np.cumsum(fp)
        rec, prec = tp / max(npos, 1), tp / np.maximum(tp + fp, np.finfo(float).eps)
        per_class[cls] = {"AP50": 100 * voc_ap(rec, prec, True), "AP50_allpoint": 100 * voc_ap(rec, prec, False),
                          "n_objects": npos}
    mean = lambda cs: float(np.mean([per_class[c]["AP50"] for c in cs])) if cs else float("nan")  # noqa: E731
    base = [c for c in model.base_names if c in per_class]
    novel = [c for c in model.novel_names if c in per_class]
    return {"bAP50": mean(base), "nAP50": mean(novel), "per_class": per_class,
            "n_images": len(paths), "base_classes": base, "novel_classes": novel}


# =====================================================================================================================
# Command line
# =====================================================================================================================
def main():
    ap = argparse.ArgumentParser(description="DBOD: drift-budgeted source-free few-shot detection (YOLO11)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="adapt a base detector to novel classes")
    t.add_argument("--base", required=True, help="source detector (Ultralytics YOLO11 checkpoint)")
    t.add_argument("--kshot", required=True, help="K-shot folder with images/ and annotations/")
    t.add_argument("--novel", nargs="+", default=None,
                   help="novel class names, as in the annotations (default: the names in <kshot>/classes.txt)")
    t.add_argument("--out", required=True)
    for k, v in asdict(Config()).items():
        if k != "device":
            t.add_argument(f"--{k}", type=type(v), default=v)
    t.add_argument("--device", default=default_device())
    p = sub.add_parser("predict", help="detect on images and save the drawings")
    p.add_argument("--model", required=True); p.add_argument("--base", required=True)
    p.add_argument("--images", required=True); p.add_argument("--out", required=True)
    p.add_argument("--conf", type=float, default=0.25)
    e = sub.add_parser("eval", help="AP50 on a labelled test folder")
    e.add_argument("--model", required=True); e.add_argument("--base", required=True)
    e.add_argument("--test", required=True); e.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        cfg = Config(**{k: getattr(a, k) for k in asdict(Config())})
        model, info = dbod_train(a.base, a.kshot, a.novel or read_classes(a.kshot), cfg)
        save_model(model, a.out, info)
        print(f"selected mu {info['mu']:.3g}, K-shot drift {info['drift']:.3f} (eps {cfg.eps}) -> {a.out}")
    elif a.cmd == "predict":
        model = load_model(a.model, a.base)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for q in list_images(a.images):
            img = cv2.imread(str(q))
            cv2.imwrite(str(Path(a.out) / q.name), draw(img, predict(model, [img], a.conf)[0], model.names, model.novel_names))
        print(f"drawings -> {a.out}")
    else:
        model = load_model(a.model, a.base)
        r = evaluate(model, a.test)
        print(f"bAP50 {r['bAP50']:.1f} | nAP50 {r['nAP50']:.1f} ({r['n_images']} images)")
        if a.json:
            Path(a.json).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
