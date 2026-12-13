"""
DBOD with Deformable DETR (Hugging Face transformers implementation).

The method is the one of DBOD.py (YOLO11) on a query-based detector, as in the paper's Deformable DETR experiments:

    min_theta  L_N(theta) + alpha * L_con(theta) + mu * U_T(theta)

  * New classes: every decoder layer's class layer gets one row per novel class (zero weights, focal-loss prior bias);
    the base rows are copied from the source detector.
  * L_N: Hungarian matching of the queries to the K-shot boxes with costs from the novel rows only (focal class cost 1,
    L1 5, GIoU 2); sigmoid focal loss on the novel rows and L1 + GIoU on the matched boxes, on every decoder layer.
  * U_T: drift of the final decoder layer's base logits and boxes from the frozen source detector, per query, weighted
    by the source's max base-class probability (DBOD.output_drift).
  * L_con: exemplar guidance with the decoder queries in the role of YOLO's anchors: an object's positives are the
    queries matched to it (their 256-d final decoder outputs); negatives are the 64 highest-scoring unmatched queries
    per image whose box centre is outside every labelled box, minus those the source scores >= neg_filter for a base
    class, plus the positives of the other novel classes (DBOD.guidance_loss).
  * Trained parameters (as in the paper): the input projections and the class layers; the rest stays frozen.
  * Schedule: 750 iterations of 8 images (4 micro-batches of 2), AdamW 1e-4, warm-up 100 iterations then linear decay,
    gradient clip 0.1, horizontal flips and shorter side 480-640.

As in the paper, Deformable DETR is trained at fixed penalty weights mu (default 1); the budget search of DBOD.py can be
run with dbod_train(..., search=True), but AdamW leaves a floor under the drift that small budgets cannot reach.

No Deformable DETR checkpoint is included (file size). The source detector is assumed to be trained on the base classes
beforehand; load_base accepts a Hugging Face DeformableDetrForObjectDetection folder (save_pretrained, class names in
config.id2label) or a .pt file {"names": base class names, "model": state dict}.
    python DBOD_DETR.py train --base my_base_detr --kshot data/kshot_1shot --mu 1 --out adapted_detr.pt
    python DBOD_DETR.py eval --model adapted_detr.pt --base my_base_detr --test data/test
Requires `transformers` (5.x) and `scipy` in addition to the packages of DBOD.py.
"""
import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from torchvision.ops import box_convert, generalized_box_iou
from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection

import DBOD

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TRAIN_SIZES = list(range(480, 641, 32))   # shorter side during training
TEST_SIZE, MAX_SIZE = 640, 1000
FOCAL_ALPHA, FOCAL_GAMMA = 0.25, 2.0
COST = {"cls": 1.0, "l1": 5.0, "giou": 2.0}
LOG_EVERY = 25
TOP_K = 100                                 # detections per image (Deformable DETR's post-processing)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"   # Deformable attention has no MPS kernel


@dataclass
class DetrConfig:
    """Defaults: the settings of the paper's Deformable DETR experiments."""
    mu: float = 1.0
    alpha: float = 0.5
    tau: float = 0.1
    neg_filter: float = 0.25
    hard_neg_per_image: int = 64
    iters: int = 750
    batch: int = 8
    accum: int = 4                     # micro-batches per step (batch / accum images each)
    lr: float = 1e-4
    g_steps0: int = 500
    g_steps: int = 100
    g_lr: float = 1e-3
    eps: float = 0.0185                # budget, used only by dbod_train(search=True)
    mu_lo: float = 0.1
    mu_hi: float = 1000.0
    search_runs: int = 4
    seed: int = 0
    workers: int = 0
    device: str = field(default_factory=default_device)


# =====================================================================================================================
# Model
# =====================================================================================================================
def resize(img, short):
    h, w = img.shape[:2]
    k = min(short / min(h, w), MAX_SIZE / max(h, w))
    return cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_LINEAR)


def to_input(img_rgb):
    return torch.from_numpy(((img_rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


def build_model(names):
    """The architecture of the paper's Deformable DETR (4 feature levels, 300 queries, no box refinement, no two-stage,
    ResNet-50, auxiliary decoder losses, frozen batch-norm statistics) for a .pt source checkpoint."""
    cfg = DeformableDetrConfig(num_labels=len(names), id2label=dict(enumerate(names)),
                               label2id={n: i for i, n in enumerate(names)}, auxiliary_loss=True)
    cfg.backbone_config.freeze_batch_norm_2d = True
    return DeformableDetrForObjectDetection(cfg)


def load_base(path):
    """The source detector: a Hugging Face DeformableDetrForObjectDetection folder (class names from
    config.id2label), or a .pt file {"names": base class names, "model": state dict}. -> (model, base class names)"""
    if Path(path).is_dir():
        det = DeformableDetrForObjectDetection.from_pretrained(path)
        return det, [det.config.id2label[i] for i in range(det.config.num_labels)]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    det = build_model(ck["names"])
    det.load_state_dict(ck["model"])
    return det, list(ck["names"])


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


class DBODDetr(nn.Module):
    def __init__(self, base_weights, novel_names):
        super().__init__()
        self.det, self.base_names = load_base(base_weights)
        self.novel_names = list(novel_names)
        self.n_base, self.n_novel = len(self.base_names), len(self.novel_names)
        prior = -math.log((1 - 0.01) / 0.01)
        for l, c in enumerate(self.det.class_embed):
            new = nn.Linear(c.in_features, self.n_base + self.n_novel)
            with torch.no_grad():
                new.weight.zero_(); new.bias.fill_(prior)
                new.weight[:self.n_base] = c.weight; new.bias[:self.n_base] = c.bias
            self.det.class_embed[l] = new
        self.det.config.num_labels = self.n_base + self.n_novel

    @property
    def names(self):
        return self.base_names + self.novel_names

    def train(self, mode=True):
        return super().train(False)  # no dropout: the drift is measured as on the frozen source

    def set_trainable(self):
        for p in self.parameters():
            p.requires_grad_(False)
        trainable = [p for n, p in self.det.named_parameters() if n.startswith(("model.input_proj.", "class_embed."))]
        for p in trainable:
            p.requires_grad_(True)
        return trainable

    def forward(self, pix, mask):
        """-> logits (L, B, Q, C), boxes (L, B, Q, 4) normalised cxcywh, hid (L, B, Q, 256), for every decoder layer."""
        o = self.det.model(pixel_values=pix, pixel_mask=mask)
        hs, ref0, refs = o.intermediate_hidden_states, o.init_reference_points, o.intermediate_reference_points
        logits, boxes = [], []
        for l in range(hs.shape[1]):
            ref = inverse_sigmoid(ref0 if l == 0 else refs[:, l - 1])
            d = self.det.bbox_embed[l](hs[:, l])
            d = d + ref if ref.shape[-1] == 4 else torch.cat([d[..., :2] + ref, d[..., 2:]], -1)
            logits.append(self.det.class_embed[l](hs[:, l]))
            boxes.append(d.sigmoid())
        return {"logits": torch.stack(logits), "boxes": torch.stack(boxes), "hid": hs.transpose(0, 1)}


class SourceDetr(nn.Module):
    """The frozen source detector (final decoder layer outputs)."""

    def __init__(self, base_weights):
        super().__init__()
        self.det, _ = load_base(base_weights)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, pix, mask):
        o = self.det(pixel_values=pix, pixel_mask=mask)
        return {"logits": o.logits, "boxes": o.pred_boxes}


def drift_inputs(out, t_out, n_base):
    """Final-layer base outputs in the (B, channels, queries) layout of DBOD.output_drift."""
    return ({"base_cls": out["logits"][-1, ..., :n_base].transpose(1, 2), "base_box": out["boxes"][-1].transpose(1, 2)},
            {"base_cls": t_out["logits"].transpose(1, 2), "base_box": t_out["boxes"].transpose(1, 2)})


# =====================================================================================================================
# Data
# =====================================================================================================================
def pad_collate(batch):
    """Pad to the largest image (pixel_mask 1 = real pixel); boxes become relative to the padded canvas."""
    H = max(x.shape[1] for x, _ in batch)
    W = max(x.shape[2] for x, _ in batch)
    pix = torch.zeros(len(batch), 3, H, W)
    mask = torch.zeros(len(batch), H, W, dtype=torch.long)
    labels = []
    for i, (x, t) in enumerate(batch):
        h, w = x.shape[1:]
        pix[i, :, :h, :w] = x
        mask[i, :h, :w] = 1
        b = t["boxes"].clone()
        b[:, [0, 2]] *= w / W
        b[:, [1, 3]] *= h / H
        labels.append({**t, "boxes": b})
    return pix, mask, labels


class KShotDetr(Dataset):
    """K-shot images in Deformable DETR's input format; targets carry the novel class and the object id."""

    def __init__(self, images, augment, iters=0, batch=8, seed=0):
        self.images, self.augment, self.seed = images, augment, seed
        self.length = iters * batch if augment else len(images)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        path, objs = self.images[idx % len(self.images)]
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        box = np.array([o[0] for o in objs], np.float32).reshape(-1, 4)
        rng = np.random.default_rng((self.seed, idx))
        if self.augment and rng.random() < 0.5:
            img = img[:, ::-1]
            box[:, [0, 2]] = w - box[:, [2, 0]]
        img = resize(np.ascontiguousarray(img), TRAIN_SIZES[rng.integers(len(TRAIN_SIZES))] if self.augment else TEST_SIZE)
        b = np.stack([(box[:, 0] + box[:, 2]) / 2 / w, (box[:, 1] + box[:, 3]) / 2 / h,
                      (box[:, 2] - box[:, 0]) / w, (box[:, 3] - box[:, 1]) / h], 1)
        return to_input(img), {"class_labels": torch.tensor([o[1] for o in objs]), "boxes": torch.from_numpy(b),
                               "obj": torch.tensor([o[2] for o in objs])}


def to_device(pix, mask, labels, dev):
    return pix.to(dev), mask.to(dev), [{k: v.to(dev) for k, v in t.items()} for t in labels]


# =====================================================================================================================
# Losses
# =====================================================================================================================
def focal_cost(prob):
    neg = (1 - FOCAL_ALPHA) * prob ** FOCAL_GAMMA * -(1 - prob + 1e-8).log()
    pos = FOCAL_ALPHA * (1 - prob) ** FOCAL_GAMMA * -(prob + 1e-8).log()
    return pos - neg


@torch.no_grad()
def hungarian(logits, boxes, labels, n_base):
    """Per image: (query indices, target indices) minimising the matching cost on the novel rows."""
    out = []
    for lg, bx, t in zip(logits, boxes, labels):
        if len(t["boxes"]) == 0:
            out.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)))
            continue
        c = (COST["cls"] * focal_cost(lg[:, n_base:].sigmoid())[:, t["class_labels"]]
             + COST["l1"] * torch.cdist(bx, t["boxes"], p=1)
             - COST["giou"] * generalized_box_iou(box_convert(bx, "cxcywh", "xyxy"), box_convert(t["boxes"], "cxcywh", "xyxy")))
        q, j = linear_sum_assignment(c.cpu())
        out.append((torch.as_tensor(q, dtype=torch.long), torch.as_tensor(j, dtype=torch.long)))
    return out


def novel_loss(out, labels, n_base):
    """L_N: sum over the decoder layers of focal (novel rows) + 5 L1 + 2 GIoU, normalised by the number of boxes.
    Returns the loss and the final layer's matches."""
    n_boxes = max(sum(len(t["boxes"]) for t in labels), 1)
    total, match = 0.0, None
    for lg, bx in zip(out["logits"], out["boxes"]):
        match = hungarian(lg, bx, labels, n_base)
        nl = lg[..., n_base:]
        tgt = torch.zeros_like(nl)
        for b, (q, j) in enumerate(match):
            tgt[b, q.to(nl.device), labels[b]["class_labels"][j.to(nl.device)]] = 1
        p = nl.sigmoid()
        ce = F.binary_cross_entropy_with_logits(nl, tgt, reduction="none")
        p_t = p * tgt + (1 - p) * (1 - tgt)
        a_t = FOCAL_ALPHA * tgt + (1 - FOCAL_ALPHA) * (1 - tgt)
        l_cls = (a_t * ce * (1 - p_t) ** FOCAL_GAMMA).sum() / n_boxes
        src = torch.cat([bx[b, q.to(bx.device)] for b, (q, _) in enumerate(match)])
        dst = torch.cat([labels[b]["boxes"][j.to(bx.device)] for b, (_, j) in enumerate(match)])
        l1 = (src - dst).abs().sum() / n_boxes
        giou = (1 - torch.diag(generalized_box_iou(box_convert(src, "cxcywh", "xyxy"),
                                                   box_convert(dst, "cxcywh", "xyxy")))).sum() / n_boxes
        total = total + COST["cls"] * l_cls + COST["l1"] * l1 + COST["giou"] * giou
    return total, match


def guidance_sets(out, labels, match, n_base, t_out, neg_filter, k):
    """Positives: final-layer features of the matched queries (class, object id); negatives: hard unmatched queries."""
    hid, nl, bx = out["hid"][-1], out["logits"][-1, ..., n_base:], out["boxes"][-1]
    pos, pc, po, neg = [], [], [], []
    for b, (q, j) in enumerate(match):
        q, j = q.to(hid.device), j.to(hid.device)
        pos.append(hid[b, q]); pc.append(labels[b]["class_labels"][j]); po.append(labels[b]["obj"][j])
        score = nl[b].detach().sigmoid().max(1).values.clone()
        score[q] = -1e9
        g = box_convert(labels[b]["boxes"], "cxcywh", "xyxy")
        if len(g):
            cx, cy = bx[b, :, 0, None], bx[b, :, 1, None]
            score[((cx > g[:, 0]) & (cx < g[:, 2]) & (cy > g[:, 1]) & (cy < g[:, 3])).any(1)] = -1e9
        score[t_out["logits"][b].sigmoid().max(1).values >= neg_filter] = -1e9
        idx = score.topk(k).indices
        neg.append(hid[b, idx[score[idx] > -1e9]])
    return torch.cat(pos), torch.cat(pc), torch.cat(po), torch.cat(neg)


class GuideDetr:
    """Exemplar guidance on the decoder queries: U = g(MAE tokens), g refitted with the detector frozen
    (g_steps0 steps before training, g_steps every 25 iterations)."""
    COLLECT_BATCHES, POS_BATCH, NEG_BATCH = 8, 512, 2048

    def __init__(self, tokens, cfg, teacher):
        dev = cfg.device
        self.cfg, self.teacher = cfg, teacher
        self.tok, self.mask, self.cls = tokens["tokens"].to(dev), tokens["mask"].to(dev), tokens["cls"].to(dev)
        self.g = DBOD.TokenGuidance(dim=256).to(dev)
        self.opt = torch.optim.AdamW(self.g.parameters(), lr=cfg.g_lr, weight_decay=1e-2)
        self.U = None

    def sets(self, model, out, labels, match, t_out):
        return guidance_sets(out, labels, match, model.n_base, t_out, self.cfg.neg_filter, self.cfg.hard_neg_per_image)

    @torch.no_grad()
    def collect(self, model, loader, max_batches):
        sets = []
        for k, (pix, mask, labels) in enumerate(loader):
            if k == max_batches:
                break
            pix, mask, labels = to_device(pix, mask, labels, self.cfg.device)
            out = model(pix, mask)
            match = hungarian(out["logits"][-1], out["boxes"][-1], labels, model.n_base)
            sets.append(self.sets(model, out, labels, match, self.teacher(pix, mask)))
        return [torch.cat(z) for z in zip(*sets)]

    def fit(self, model, loader, steps):
        P, Pc, Po, N = self.collect(model, loader, self.COLLECT_BATCHES * self.cfg.accum)
        dev = self.cfg.device
        self.g.train()
        for _ in range(steps):
            i = torch.randint(len(P), (self.POS_BATCH,), device=dev)
            loss = DBOD.guidance_loss(self.g(self.tok, self.mask), self.cls, P[i], Pc[i], Po[i],
                                      N[torch.randint(len(N), (self.NEG_BATCH,), device=dev)], self.cfg.tau)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        self.g.eval()
        with torch.no_grad():
            self.U = self.g(self.tok, self.mask)

    def loss(self, model, out, labels, match, t_out):
        pos, pc, po, neg = self.sets(model, out, labels, match, t_out)
        return DBOD.guidance_loss(self.U, self.cls, pos, pc, po, neg, self.cfg.tau) if len(pos) else None


# =====================================================================================================================
# Training
# =====================================================================================================================
@torch.no_grad()
def kshot_drift(model, teacher, images, dev):
    """The drift U_T on the K-shot images as they are (no augmentation)."""
    total, n = 0.0, 0
    for pix, mask, labels in DataLoader(KShotDetr(images, augment=False), batch_size=4, collate_fn=pad_collate):
        pix, mask, labels = to_device(pix, mask, labels, dev)
        total += float(DBOD.output_drift(*drift_inputs(model(pix, mask), teacher(pix, mask), model.n_base))) * len(pix)
        n += len(pix)
    return total / n


def train_fixed_mu(base_weights, images, tokens, novel_names, mu, cfg, log=print):
    """One training on L_N + alpha L_con + mu U_T. Returns (model, final K-shot drift)."""
    dev = cfg.device
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    model = DBODDetr(base_weights, novel_names).to(dev)
    model.train()  # no dropout (DBODDetr.train keeps eval mode), as in the paper
    trainable = model.set_trainable()
    teacher = SourceDetr(base_weights).to(dev)
    guide = GuideDetr(tokens, cfg, teacher) if cfg.alpha > 0 else None
    groups = [{"params": [p for p in trainable if p.ndim > 1], "weight_decay": 1e-4},
              {"params": [p for p in trainable if p.ndim <= 1], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    micro = cfg.batch // cfg.accum
    loader = DataLoader(KShotDetr(images, augment=True, iters=cfg.iters, batch=cfg.batch, seed=cfg.seed),
                        batch_size=micro, shuffle=True, num_workers=cfg.workers, collate_fn=pad_collate,
                        generator=torch.Generator().manual_seed(cfg.seed), drop_last=True)
    g_loader = DataLoader(KShotDetr(images, augment=True, iters=GuideDetr.COLLECT_BATCHES, batch=cfg.batch,
                                    seed=cfg.seed + 1), batch_size=micro, collate_fn=pad_collate)
    A, warm, t0 = cfg.accum, 100, time.time()
    sums = {"det": 0.0, "con": 0.0, "drift": 0.0}
    say = tqdm.write if log is print else log
    bar = tqdm(total=cfg.iters, desc=f"training (mu = {mu:.3g})", unit="it", leave=False)
    for mi, (pix, mask, labels) in enumerate(loader):
        it, first, last = mi // A, mi % A == 0, mi % A == A - 1
        if first:
            if guide is not None and it % LOG_EVERY == 0:
                guide.fit(model, g_loader, cfg.g_steps0 if it == 0 else cfg.g_steps)
            for g in opt.param_groups:
                g["lr"] = cfg.lr * ((1 - it / cfg.iters) * 0.99 + 0.01) * min(1.0, (it + 1) / warm)
            opt.zero_grad(set_to_none=True)
        pix, mask, labels = to_device(pix, mask, labels, dev)
        out = model(pix, mask)
        t_out = teacher(pix, mask)
        l_det, match = novel_loss(out, labels, model.n_base)
        loss = l_det
        sums["det"] += l_det.item() / A
        if guide is not None:
            l_con = guide.loss(model, out, labels, match, t_out)
            if l_con is not None:
                loss = loss + cfg.alpha * l_con
                sums["con"] += l_con.item() / A
        u = DBOD.output_drift(*drift_inputs(out, t_out, model.n_base))
        loss = loss + mu * u
        sums["drift"] += u.item() / A
        (loss / A).backward()
        if not last:
            continue
        torch.nn.utils.clip_grad_norm_(trainable, 0.1)
        opt.step()
        bar.update(1)
        bar.set_postfix(det=f"{l_det.item():.2f}", drift=f"{u.item():.3f}")
        if (it + 1) % (5 * LOG_EVERY) == 0:
            say(f"  mu {mu:.3g} | iter {it + 1}/{cfg.iters} | " +
                " | ".join(f"{k} {v / (5 * LOG_EVERY):.3f}" for k, v in sums.items()) + f" | {time.time() - t0:.0f}s")
            sums = dict.fromkeys(sums, 0.0)
    bar.close()
    return model.eval(), kshot_drift(model, teacher, images, dev)


def dbod_train(base_weights, kshot_folder, novel_names=None, cfg=None, search=False, log=print):
    """Adapt a Deformable DETR source detector. search=False (the paper's setting): one training at cfg.mu.
    search=True: the bisection over log(mu) of DBOD.dbod_train with budget cfg.eps on [mu_lo, mu_hi]."""
    cfg = cfg or DetrConfig()
    novel_names = novel_names or DBOD.read_classes(kshot_folder)
    images = DBOD.load_kshot(kshot_folder, novel_names)
    log(f"{len(images)} K-shot images, {sum(len(o) for _, o in images)} objects")
    tokens = DBOD.kshot_tokens(kshot_folder, images, novel_names, cfg.device, log)
    if not search:
        model, drift = train_fixed_mu(base_weights, images, tokens, novel_names, cfg.mu, cfg, log)
        return model, {"mu": cfg.mu, "drift": drift, "config": asdict(cfg)}
    lo, hi, best, tried = cfg.mu_lo, cfg.mu_hi, None, []
    for _ in range(cfg.search_runs):
        mu = float(f"{math.sqrt(lo * hi):.3g}")
        model, drift = train_fixed_mu(base_weights, images, tokens, novel_names, mu, cfg, log)
        tried.append({"mu": mu, "drift": drift, "feasible": drift <= cfg.eps})
        log(f"mu {mu:.3g}: drift {drift:.4f} -> {'feasible' if drift <= cfg.eps else 'over budget'} (eps {cfg.eps})")
        if drift <= cfg.eps:
            hi, best = mu, (model, mu, drift)
        else:
            lo = mu
    if best is None:
        model, drift = train_fixed_mu(base_weights, images, tokens, novel_names, cfg.mu_hi, cfg, log)
        best = (model, cfg.mu_hi, drift)
    model, mu, drift = best
    return model, {"mu": mu, "drift": drift, "search": tried, "config": asdict(cfg)}


def save_model(model, path, info=None):
    sd = {k: (v.half() if v.is_floating_point() else v).cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": sd, "novel_names": model.novel_names, "info": info or {}}, path)


def load_model(path, base_weights, device=None):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = DBODDetr(base_weights, ck["novel_names"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device or default_device()).eval()


# =====================================================================================================================
# Inference and evaluation
# =====================================================================================================================
@torch.no_grad()
def predict(model, imgs, conf=0.25):
    """BGR images -> per image an (n, 6) array [x1, y1, x2, y2, score, class index into model.names]: the TOP_K
    highest (query, class) scores of the final decoder layer, at shorter side 640, kept if score >= conf."""
    dev = next(model.parameters()).device
    res = []
    for im in imgs:
        img = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        pix = to_input(resize(img, TEST_SIZE))[None].to(dev)
        out = model(pix, torch.ones(1, *pix.shape[2:], dtype=torch.long, device=dev))
        prob = out["logits"][-1, 0].sigmoid()
        score, idx = prob.flatten().topk(TOP_K)
        q, c = idx // prob.shape[1], idx % prob.shape[1]
        box = box_convert(out["boxes"][-1, 0, q], "cxcywh", "xyxy") * torch.tensor([w, h, w, h], device=dev)
        d = torch.cat([box, score[:, None], c[:, None].float()], 1).cpu().numpy()
        res.append(d[d[:, 4] >= conf])
    return res


def evaluate(model, test_folder, **kw):
    """AP50 per class, bAP50 and nAP50 on a labelled test folder (DBOD.evaluate with this detector's predictions)."""
    # every one of the TOP_K detections counts, as in the paper's evaluation (no score threshold)
    return DBOD.evaluate(model, test_folder, predict_fn=lambda m, imgs, conf: predict(m, imgs, conf=0.0), **kw)


# =====================================================================================================================
# Command line
# =====================================================================================================================
def main():
    ap = argparse.ArgumentParser(description="DBOD with Deformable DETR")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="adapt a source detector to novel classes")
    t.add_argument("--base", required=True); t.add_argument("--kshot", required=True)
    t.add_argument("--novel", nargs="+", default=None, help="default: <kshot>/classes.txt")
    t.add_argument("--out", required=True)
    t.add_argument("--search", action="store_true", help="budget search over mu (budget --eps) instead of a fixed --mu")
    for k, v in asdict(DetrConfig()).items():
        if k != "device":
            t.add_argument(f"--{k}", type=type(v), default=v)
    t.add_argument("--device", default=default_device())
    e = sub.add_parser("eval", help="AP50 on a labelled test folder")
    e.add_argument("--model", required=True); e.add_argument("--base", required=True)
    e.add_argument("--test", required=True); e.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        cfg = DetrConfig(**{k: getattr(a, k) for k in asdict(DetrConfig())})
        model, info = dbod_train(a.base, a.kshot, a.novel, cfg, search=a.search)
        save_model(model, a.out, info)
        print(f"mu {info['mu']:.3g}, K-shot drift {info['drift']:.4f} -> {a.out}")
    else:
        model = load_model(a.model, a.base)
        r = evaluate(model, a.test)
        print(f"bAP50 {r['bAP50']:.1f} | nAP50 {r['nAP50']:.1f} ({r['n_images']} images)")
        if a.json:
            Path(a.json).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
