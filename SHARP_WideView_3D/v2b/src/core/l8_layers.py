"""L8 (12/10): L7 + switchable modules M0-M6 (see ANALYSIS_1210_L8.md). Output tag: L8_TAG.

L5 (12/09): Universal VLM + Geometry + Generative Multi-Layer SHARP building on L4:
  1. Auto Hard-Perspective / Heavy-Bokeh Normal-View Rectifier (GeoCalib + SHARP + VLM trigger
     FLUX.2 Klein 4B to synthesize a crisp all-in-focus normal-perspective image before SHARP).
  2. Multi-Instance Transparent / Reflective Dual-Surface Decomposition (integrates m1_glass physics
     automatically whenever VLM detects glass/clear umbrellas/windows: curved dome shell + calibrated
     semi-transparent film + linear-light unmix + opaque behind-glass objects + background).
  3. High-Res Crisp Inpainting (LaMa 1024, crop-focused FLUX plate at 1536, adaptive strength 0.82/0.88)
     + Two-Strip Left/Right High-Res Outpainting (~2x sharper frame extensions).
  4. Deep-Receding Span Gate (area > 20% & span90_10 > 0.50 stays in SHARP continuous 3D background)
     + Wide Usoft (5x5) + GeoCalib World-Vertical Orbit Axis (|pitch| >= 12 deg).
  5. Strict preservation of all legacy scripts and outputs (l1*, l2*, l3*, l4*).
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage

SELF = Path(__file__).resolve().parent
ROOT = SELF.parents[1]
sys.path[:0] = [str(SELF), str(ROOT / "tools"), str(ROOT / "third_party" / "GeoCalib")]

import common as FC  # noqa: E402
import flux1_fill as F1  # noqa: E402
import inpaint as inp  # noqa: E402
import lift_fill as lf  # noqa: E402
import sharp_core as core  # noqa: E402
import w1_run as W  # noqa: E402
import x1_run as X  # noqa: E402
from methods import _guided_logratio, predict_with_depth  # noqa: E402
from sharp.utils.gaussians import Gaussians3D  # noqa: E402

TAG = re.sub(r"[^A-Za-z0-9_-]+", "_", os.environ.get("L8_TAG", "base"))
OUT_L8 = ROOT / "work" / "fast_ext" / "l8"
OUT = OUT_L8 / TAG
Z1 = ROOT / "work" / "fast_ext" / "z1"
SAM_DIR = ROOT / "checkpoints" / "sam2.1-hiera-large"
DAV2_DIR = ROOT / "checkpoints" / "depth-anything-v2-large"
GEOCALIB_WT = ROOT / "checkpoints" / "geocalib" / "geocalib-pinhole.tar"
_FF = ROOT / "work" / "fast_ext" / "p1" / "focal.json"
FOCAL = json.loads(_FF.read_text()) if _FF.exists() else {}

# Generic physical defaults (shared across all images)
WORK_LONG = int(os.environ.get("L5_WORK_LONG", os.environ.get("L3_WORK_LONG", "3072")))
DEG = float(os.environ.get("L5_DEG", os.environ.get("L3_DEG", "8")))
CROP = float(os.environ.get("L5_CROP", os.environ.get("L3_CROP", "0.95")))
USE_DP = os.environ.get("L3_DPFOCAL", "1") == "1"
USE_DAV2 = os.environ.get("L3_DAV2", "1") == "1"
USE_GEOCALIB = os.environ.get("L3_GEOCALIB", "1") == "1"
USE_RECTIFY = os.environ.get("L5_RECTIFY", "1") == "1"
# L8 v5 (12/11): transparent dual-surface decomposition OFF by default -- on the transparent umbrella, glass vase and
# wine glasses it ghosted the content behind the glass at +/-8 deg; as one ordinary surface they stay coherent (A/B gl0).
USE_GLASS = os.environ.get("L5_GLASS", "0") == "1"
CAMAXIS = os.environ.get("L3_CAMAXIS", "1") == "1"
PROMOTE_MID = os.environ.get("L3_PROMOTE_MID", "1") == "1"
PROMOTE_NEAR = os.environ.get("L3_PROMOTE_NEAR", "1") == "1"
RAY_TAME = float(os.environ.get("L3_RAY_TAME", "1.20"))
FRAME_BAND = float(os.environ.get("L3_FRAME_BAND", "0.015"))
PC_N = int(os.environ.get("L3_PC_N", "400000"))
VLM_VER = 50
HEAD_DOME = os.environ.get("L6_HEAD_DOME", "0") == "1"

_T0 = [time.time(), time.time()]
_RAYS: dict = {}


def _lap(tag: str) -> float:
    t = time.time()
    dt = t - _T0[1]
    print(f"LAP {tag} {dt:.1f}s (total {t - _T0[0]:.1f}s)", flush=True)
    _T0[1] = t
    return round(dt, 2)


def _trim() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


# ---------------------------------------------------------------------------------------------- VLM prompts
SCENE_ASK = """Analyze this image to decompose it into clean 3D depth layers in front of a continuous background.
Answer with JSON only in this exact schema:
{
 "style": "illustration" if drawn, painted, anime, manga, cartoon, cel-shaded, or 2D digital art; "photo" ONLY if it is a real camera photograph,
 "heavy_bokeh_or_steep_closeup": true if this is a real photograph shot close-up with steep downward/upward perspective distortion OR heavy shallow-depth-of-field bokeh blurring part of the main subjects/background; else false,
 "background": "concise description of ONLY the empty upper backdrop (walls, fence, sky, distant buildings) AND lower floor/ground/pavement surface. NEVER mention any foreground object or phrases like 'behind the statue/person'",
 "border_extensions": "inspect ONLY the LEFT and RIGHT edges for BACKGROUND elements NOT listed in objects that are partially cut off (e.g., a background person sitting naturally on a wooden bench with bent knees and shoes on the pavement, a background tree trunk extending down to the ground, or buildings/railing continuing). NEVER mention any foreground subject that you listed in objects, or empty string if only uniform background touches the left/right edges",
 "objects": [
   {
     "name": "short unique name",
     "box": [x0, y0, x1, y1],
     "appearance": "main colours, material, shape",
     "shape": "organic|rigid|porous|transparent",
     "supported_by": "name of another listed object it stands/sits on, or 'ground', or null",
     "attached_to": "name of the object it is permanently part of or glued to (like a statue's wheeled base/stand, held camera, hat), or null"
   }
 ]
}
Rules:
- List every distinct solid foreground or near-midground object standing in front of what is behind it: people, anime characters, animals, statues, rock/stone pedestals, foreground bollards/posts/barriers along the bottom, cakes/dishes, and prominent near partitions/door panels/stands/pillars.
- ALSO list any transparent/translucent foreground objects (clear plastic umbrella, glass window/pane/door, display case) with "shape": "transparent", AND list any person/object seen behind or underneath it as a SEPARATE object!
- Each person or character is ONE object (whole body, hair, clothes, glasses); never list a face, hand, hair, or clothing piece separately.
- A statue's wheeled cart/small glued base, held camera, or hat MUST have attached_to set to its owner.
- Use "rigid" for solid rocks, stone pedestals, pillars, furniture, bollards; use "porous" ONLY for see-through leafy branches/foliage/mesh; use "transparent" ONLY for clear glass/clear plastic/transparent umbrella.
- Do NOT list flat floors, flat tabletops, far walls, distant fences, sky, or porous tree foliage/branches.
- At most 8 objects. Boxes use 0-1000 image coordinates (x right, y down)."""

HEAD_ASK = """List the head of every person, anime character, animal, mascot or statue in this image. Answer with JSON only:
{"heads": [{"of": "short name", "box": [x0, y0, x1, y1]}]}
The box covers the whole head (face, hair, ears, hat). Coordinates are 0-1000 (x right, y down). If none, return {"heads": []}."""

REVIEW_ASK = """The image shows numbered coloured outlines of segmented regions:
{lst}
We are turning this into a 3D layered scene where every separate solid foreground/midground object is its own layer in front of a continuous background.
For each numbered region decide:
- "separate": a distinct solid physical object standing in front of what is behind it (person, statue, rock pedestal, bollard/post, near wooden stand/door/partition, near trunk, cake).
- "background": far scenery, porous leafy branches, continuous full-width railings/fences, or flat supporting floor/ground/wall/sky.
- "part_of": permanently attached to or dedicated small base of another listed region (e.g. a statue's wheeled platform/base, held camera, hat) -> set "of" to that region's number.
Also for "separate" regions set:
- "rank": 1 = nearest to camera, 2 = next, ...
- "supported_by": number of the separate region it stands/sits on, or null.
- "beside": number of another separate region standing/sitting right next to it at nearly the same distance from the camera (e.g., two people standing side-by-side leaning on the same railing, or two dishes next to each other), or null if clearly separated in depth.
Answer JSON list only: [{{"n": 1, "kind": "separate|background|part_of", "of": null, "rank": 1, "supported_by": null, "beside": null}}, ...]"""

_PAL = [
    (255, 50, 50), (40, 220, 40), (50, 130, 255), (255, 200, 0),
    (255, 0, 255), (0, 230, 230), (255, 128, 0), (160, 80, 255),
    (255, 255, 255), (120, 255, 120),
]


def _json_any(txt: str):
    t = (txt or "").split("</think>")[-1]
    t = re.sub(r"```(?:json)?", "", t).strip()
    pairs = []
    for o, c in (("{", "}"), ("[", "]")):
        i, k = t.find(o), t.rfind(c)
        if i >= 0 and k > i:
            pairs.append((i, o, c, i, k))
    pairs.sort(key=lambda x: x[0])
    for _, o, c, i, k in pairs:
        sub = t[i:k + 1]
        for cand in (sub, re.sub(r",\s*([}\]])", r"\1", sub)):
            try:
                return json.loads(cand)
            except json.JSONDecodeError:
                pass
    return None


def _norm_style(s: str, no_exif: bool) -> str:
    st = str(s or "").strip().lower()
    if any(tok in st for tok in ("illust", "anime", "manga", "cartoon", "draw", "paint", "cel", "comic", "art")):
        return "illustration"
    if "photo" in st:
        return "photo"
    return "illustration" if no_exif else "photo"


def _is_transparent_obj(o: dict) -> bool:
    sh = str(o.get("shape") or "").strip().lower()
    if sh == "transparent":
        return True
    txt = f"{o.get('name', '')} {o.get('appearance', '')}".lower()
    return any(tok in txt for tok in (
        "transparent", "translucent", "clear plastic", "clear umbrella",
        "vinyl umbrella", "glass window", "glass pane", "glass door",
        "glass wall", "display case", "acrylic", "windshield",
    ))


# ---------------------------------------------------------------------------------------------- External Geometry Models (DAV2 + GeoCalib)
@torch.no_grad()
def predict_dav2_disparity(img: np.ndarray, n: int = 768) -> torch.Tensor | None:
    """Run Depth Anything V2 Large (~0.8s) -> (n, n) relative disparity tensor on CUDA (higher = closer)."""
    if not (USE_DAV2 and DAV2_DIR.exists()):
        return None
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(str(DAV2_DIR))
    mdl = AutoModelForDepthEstimation.from_pretrained(str(DAV2_DIR)).cuda().eval()
    inp_d = proc(images=Image.fromarray(img), return_tensors="pt").to("cuda")
    pred = mdl(**inp_d).predicted_depth
    disp = F.interpolate(pred[:, None].float(), size=(n, n), mode="bilinear", align_corners=False)[0, 0].detach()
    del mdl, proc, inp_d, pred
    torch.cuda.empty_cache()
    return disp


def predict_da3_disparity(img: np.ndarray, od: Path, n: int = 768) -> torch.Tensor | None:
    """Depth Anything 3 (DA3MONO-LARGE) via a subprocess in envs/da3 -> (n, n) disparity on CUDA (higher = closer)."""
    import subprocess
    py = ROOT / "envs" / "da3" / "bin" / "python"
    src, dst = od / "_da3_in.png", od / "da3_disp.npy"
    Image.fromarray(img).save(src)
    torch.cuda.empty_cache()
    r = subprocess.run([str(py), str(Path(__file__).with_name("da3_depth.py")), str(src), str(dst)],
                       capture_output=True, text=True)
    print((r.stdout or "").strip()[-300:], (r.stderr or "").strip()[-300:] if r.returncode else "", flush=True)
    if r.returncode != 0 or not dst.exists():
        return None
    disp = torch.from_numpy(np.load(dst)).float().cuda()
    src.unlink(missing_ok=True)
    return F.interpolate(disp[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0]


@torch.no_grad()
def run_geocalib(img: np.ndarray, prior_focal: float | None = None) -> dict | None:
    """Run GeoCalib pinhole calibration (~0.2s) -> focal, fov, pitch_deg, roll_deg, gravity."""
    if not (USE_GEOCALIB and GEOCALIB_WT.exists() and GEOCALIB_WT.stat().st_size > 100_000_000):
        return None
    try:
        from geocalib.extractor import GeoCalib
        gc_m = GeoCalib(weights=str(GEOCALIB_WT)).cuda().eval()
        t_im = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().cuda() / 255.0
        priors = {"focal": torch.tensor([float(prior_focal)], device="cuda")} if prior_focal else None
        # 12/11: GeoCalib's NMF decoder draws unseeded torch.rand bases -> focal varied 1-2 % per run and every later
        # step (pivot, pads, depth) drifted with it. Seed it locally so a photo always gets the same calibration.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(0)
            out = gc_m.calibrate(t_im, priors=priors)
        cam, grav = out["camera"], out["gravity"]
        f_gc = float(cam.f[0, 1].item())
        h_im, w_im = img.shape[:2]
        res = {
            "f_geocalib": round(f_gc, 1),
            "fov_deg": round(float(np.degrees(2 * np.arctan(w_im / (2 * f_gc)))), 1),
            "pitch_deg": round(float(np.degrees(grav.pitch[0].item())), 2),
            "roll_deg": round(float(np.degrees(grav.roll[0].item())), 2),
            "gravity": [round(float(x), 4) for x in grav.vec3d[0].cpu().tolist()],
        }
        del gc_m, t_im, out
        torch.cuda.empty_cache()
        return res
    except Exception as e:
        print(f"GeoCalib skipped ({e})", flush=True)
        return None


# ---------------------------------------------------------------------------------------------- SAM 2.1
class Sam:
    def __init__(self):
        from transformers import Sam2Model, Sam2Processor
        self.proc = Sam2Processor.from_pretrained(SAM_DIR)
        self.model = Sam2Model.from_pretrained(SAM_DIR).cuda().eval()

    @torch.no_grad()
    def seg(self, img: np.ndarray, b, pts=None, neg_pts=None) -> tuple[np.ndarray, float]:
        pil = Image.fromarray(img)
        kw: dict = {"input_boxes": [[list(map(float, b))]]}
        if pts or neg_pts:
            p_all = [list(map(float, p)) for p in (pts or [])] + [list(map(float, p)) for p in (neg_pts or [])]
            l_all = [1] * len(pts or []) + [0] * len(neg_pts or [])
            kw["input_points"] = [[p_all]]
            kw["input_labels"] = [[l_all]]
        inp_ = self.proc(images=pil, return_tensors="pt", **kw).to("cuda")
        out = self.model(**inp_, multimask_output=True)
        ms = self.proc.post_process_masks(out.pred_masks.cpu(), inp_["original_sizes"].cpu())[0][0].numpy() > 0
        sc = out.iou_scores[0, 0].float().cpu().numpy()
        gx, gy = 0.1 * (b[2] - b[0]), 0.1 * (b[3] - b[1])
        bx = np.zeros(ms.shape[1:], bool)
        bx[max(0, int(b[1] - gy)):int(b[3] + gy) + 1, max(0, int(b[0] - gx)):int(b[2] + gx) + 1] = True
        ok = [i for i in range(len(ms)) if ms[i].any() and (ms[i] & bx).sum() >= 0.85 * ms[i].sum() and sc[i] >= sc.max() - 0.08]
        i = max(ok, key=lambda i: ms[i].sum()) if ok else int(np.argmax(sc))
        return ms[i], float(sc[i])

    @torch.no_grad()
    def seg_pts(self, img: np.ndarray, pts, neg_pts=None, box=None) -> tuple[np.ndarray, float]:
        pil = Image.fromarray(img)
        p_all = [list(map(float, p)) for p in pts] + [list(map(float, p)) for p in (neg_pts or [])]
        l_all = [1] * len(pts) + [0] * len(neg_pts or [])
        kw: dict = {"input_points": [[p_all]], "input_labels": [[l_all]]}
        if box is not None:
            kw["input_boxes"] = [[list(map(float, box))]]
        inp_ = self.proc(images=pil, return_tensors="pt", **kw).to("cuda")
        out = self.model(**inp_, multimask_output=True)
        ms = self.proc.post_process_masks(out.pred_masks.cpu(), inp_["original_sizes"].cpu())[0][0].numpy() > 0
        sc = out.iou_scores[0, 0].float().cpu().numpy()
        i = int(np.argmax(sc))
        return ms[i], float(sc[i])

    def cpu(self):
        self.model.cpu()
        torch.cuda.empty_cache()

    def cuda(self):
        self.model.cuda()

    def release(self):
        del self.model, self.proc
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------- Mask & Grid helpers
def clean_mask(m: np.ndarray, w: int, h: int, drop_small_frac: float = 0.015) -> np.ndarray:
    if not m.any():
        return m
    r = max(1, round(0.003 * max(w, h)))
    m = ndimage.binary_closing(m, iterations=r)
    m = ndimage.binary_fill_holes(m)
    mp = np.pad(m, 1, mode="constant", constant_values=False)
    for edge_slice, inner_slice in (
        ((0, slice(1, -1)), (1, slice(1, -1))),
        ((-1, slice(1, -1)), (-2, slice(1, -1))),
        ((slice(1, -1), 0), (slice(1, -1), 1)),
        ((slice(1, -1), -1), (slice(1, -1), -2)),
    ):
        line = mp[inner_slice]
        if line.any():
            gap_r = max(2, round(0.04 * len(line)))
            mp[edge_slice] = ndimage.binary_closing(line, iterations=gap_r)
    mp = ndimage.binary_fill_holes(mp)
    m = mp[1:-1, 1:-1]
    if drop_small_frac > 0:
        lab, nl = ndimage.label(m)
        if nl > 1:
            sz = ndimage.sum(m, lab, range(1, nl + 1))
            m = np.isin(lab, 1 + np.nonzero(sz >= drop_small_frac * m.sum())[0])
    return m


def erode(m: np.ndarray, r: int) -> np.ndarray:
    return ndimage.binary_erosion(m, iterations=r) if r > 0 else m


def gridm(m: np.ndarray, n: int) -> torch.Tensor:
    t = torch.from_numpy(m.astype(np.float32)).cuda()[None, None]
    return F.interpolate(t, size=(n, n), mode="area")[0, 0] > 0.5


def zgrid(g: Gaussians3D) -> tuple[torch.Tensor, int]:
    hw = g.mean_vectors.shape[1] // 2
    n = int(round(hw ** 0.5))
    return g.mean_vectors[0, :hw, 2].view(n, n), n


def zgrid_any(g: Gaussians3D, n: int) -> torch.Tensor:
    p = g.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-6)
    lo_a, hi_a, lo_b, hi_b = _RAYS["box"]
    ci = ((p[:, 0] / z - lo_a) / (hi_a - lo_a) * n).long().clamp(0, n - 1)
    ri = ((p[:, 1] / z - lo_b) / (hi_b - lo_b) * n).long().clamp(0, n - 1)
    out = torch.full((n * n,), float("inf"), device=z.device)
    out.scatter_reduce_(0, ri * n + ci, z, reduce="amin")
    return out.view(n, n)


EXTRUDE = os.environ.get("L8_EXTRUDE", "0") == "1"


@torch.no_grad()
def extrude_sides(g: Gaussians3D, n: int, zlim: torch.Tensor, info: dict) -> Gaussians3D | None:
    """L8 v6 (12/11) EXTRUDE: SHARP gives an object only its FRONT surface, so at a turned view the object reads
    as a cut-out card whose edge breaks.  Give every separated object a plausible solid side: behind each silhouette
    cell, along that cell's own camera ray, a short column of splats in the edge colour (slightly shaded) down to a
    thickness T ~ 0.35 x the object's smaller extent (clipped by the background behind).  On its own ray the column
    is hidden by the front surface at 0 deg; turning reveals it as the object's side.  No new content is invented:
    only the colour the object already has at its edge."""
    p = g.mean_vectors[0]
    if p.shape[0] < 200:
        return None
    z = p[:, 2].clamp(min=1e-6)
    lo_a, hi_a, lo_b, hi_b = _RAYS["box"]
    ci = ((p[:, 0] / z - lo_a) / (hi_a - lo_a) * n).long().clamp(0, n - 1)
    ri = ((p[:, 1] / z - lo_b) / (hi_b - lo_b) * n).long().clamp(0, n - 1)
    cell = ri * n + ci
    op = g.opacities.reshape(-1)
    zo = torch.full((n * n,), float("inf"), device=z.device).scatter_reduce_(0, cell, z, reduce="amin")
    # colour of the cell: opacity-weighted mean of the Gaussians near the front of that cell
    front = z <= 1.02 * zo[cell]
    wsum = torch.zeros(n * n, device=z.device).index_add_(0, cell[front], op[front])
    csum = torch.zeros(n * n, 3, device=z.device).index_add_(0, cell[front], g.colors[0][front] * op[front, None])
    zo, wsum = zo.view(n, n), wsum.view(n, n)
    Mo = torch.isfinite(zo) & (wsum > 0.3)
    if int(Mo.sum()) < 60:
        return None
    er = lambda m, r: -F.max_pool2d(-m.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0.5
    # v2: start one cell INSIDE the matte (the soft rim is semi-transparent; an opaque column there shows as a halo)
    core = er(Mo, 1)
    ring = core & ~er(core, 1)
    # local half-width of the object at every cell (distance to its silhouette, in cells): thin parts (legs, arms,
    # tails) get thin sides, bodies get thicker ones -> a rounded solid, not a flat card pushed into a slab
    dist = torch.zeros((n, n), device=z.device)
    m = core.clone()
    for _ in range(48):
        if not bool(m.any()):
            break
        dist += m.float()
        m = er(m, 1)
    R = 6
    hw_loc = F.max_pool2d(dist[None, None], 2 * R + 1, 1, R)[0, 0]
    C = (csum.view(n, n, 3) / wsum.clamp(min=1e-6)[..., None])
    inner = er(Mo, 3)
    src = inner if int(inner.sum()) > 30 else Mo
    Cf = torch.stack([W.pushpull(C[..., c], src) for c in range(3)], -1)
    rr, cc = torch.nonzero(ring, as_tuple=True)
    if rr.numel() == 0:
        return None
    a = lo_a + (cc.float() + 0.5) / n * (hi_a - lo_a)
    b = lo_b + (rr.float() + 0.5) / n * (hi_b - lo_b)
    ze = zo[rr, cc]
    cell_m = (hi_a - lo_a) / n * ze  # one grid cell in metres at the edge depth
    Tk = 0.8 * hw_loc[rr, cc] * cell_m  # ~ local half-width: a roughly round cross-section
    room = (0.97 * zlim[rr, cc] - ze).clamp(min=0.0)
    Tk = torch.minimum(torch.minimum(Tk, room), 0.5 * ze)
    ok = Tk > 2.0 * cell_m
    if int(ok.sum()) < 20:
        return None
    rr, cc, a, b, ze, Tk, cell_m = rr[ok], cc[ok], a[ok], b[ok], ze[ok], Tk[ok], cell_m[ok]
    S = int(np.clip(float((Tk / cell_m).quantile(0.9)), 3, 32))
    t = (torch.arange(S, device=z.device).float() + 1.0) / S
    zz = ze[:, None] + Tk[:, None] * t[None]
    mv = torch.stack([a[:, None] * zz, b[:, None] * zz, zz], -1).reshape(-1, 3)
    # needle-free: splats are thin across the ray (half a cell) and stretched ALONG it to close the column
    dvec = torch.stack([a, b, torch.ones_like(a)], -1)
    dvec = dvec / dvec.norm(dim=-1, keepdim=True)
    ax = torch.stack([-dvec[:, 1], dvec[:, 0], torch.zeros_like(a)], -1)  # z x d
    sn = ax.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    ang = torch.acos(dvec[:, 2].clamp(-1, 1))
    q = torch.cat([torch.cos(ang / 2)[:, None], torch.sin(ang / 2)[:, None] * ax / sn], -1)
    q = q[:, None, :].expand(-1, S, 4).reshape(-1, 4)
    s_xy = (0.45 * cell_m[:, None] * zz / ze[:, None])
    s_z = (0.6 * Tk / S)[:, None].expand(-1, S)
    sv = torch.stack([s_xy, s_xy, torch.maximum(s_z, s_xy)], -1).reshape(-1, 3)
    col = (Cf[rr, cc] * 0.85)[:, None, :].expand(-1, S, 3).reshape(-1, 3)
    opc = wsum[rr, cc].clamp(0.0, 0.95)[:, None].expand(-1, S).reshape(-1)
    N = mv.shape[0]
    info.update({"extrude_T_med_m": round(float(Tk.median()), 3), "extrude_cells": int(rr.numel()), "extrude_steps": S})
    return Gaussians3D(mv[None], sv[None].contiguous(), q[None].contiguous(), col[None].clamp(0, 1),
                       opc.reshape(g.opacities.shape[:1] + (N,) + g.opacities.shape[2:]))


RIGIDZ = os.environ.get("L8_RIGIDZ", "1") == "1"


@torch.no_grad()
def rigid_depth_scale(p: torch.Tensor, op: torch.Tensor, k: float = 0.6, info: dict | None = None) -> torch.Tensor:
    """L8 v6 (12/11) RIGIDZ: an object must turn as ONE piece.  Some object layers carry depth 'tails' far larger
    than the object (a 0.24 m-wide swimmer spanning 0.6 m, umbrella-crowd people spanning 10-80 m, a rock 5.5 m) and
    those tails are what smears at the turn.  Fit the object's overall depth as a plane over its image footprint
    (keeps genuinely receding objects: fences, counters), then limit the deviation from that plane to
    +-k x the object's smaller physical extent.  Returns the per-Gaussian scale along the camera ray (0-deg image
    unchanged)."""
    z = p[:, 2].clamp(min=1e-6)
    a, b = p[:, 0] / z, p[:, 1] / z
    w = (op.reshape(-1) > 0.3)
    if int(w.sum()) < 50:
        return torch.ones_like(z)
    A = torch.stack([torch.ones_like(a), a, b], -1)
    sel = w.clone()
    coef = None
    for _ in range(3):
        As, zs = A[sel], torch.log(z[sel])
        coef = torch.linalg.lstsq(As, zs[:, None]).solution[:, 0]
        r = torch.log(z) - A @ coef
        mad = float((r[w] - r[w].median()).abs().median()) + 1e-4
        sel = w & ((r - r[w].median()).abs() < 2.5 * mad)
        if int(sel.sum()) < 30:
            break
    zp = torch.exp(A @ coef)
    zmed = float(z[w].median())
    qa = torch.quantile(a[w].float(), torch.tensor([0.02, 0.98], device=a.device))
    qb = torch.quantile(b[w].float(), torch.tensor([0.02, 0.98], device=a.device))
    ext = min(float(qa[1] - qa[0]), float(qb[1] - qb[0])) * zmed
    T = max(0.02 * zmed, k * ext)
    zn = zp + (z - zp).clamp(-T, T)
    sc = zn / z
    moved = float(((sc - 1).abs() > 0.01).float().mean())
    if info is not None:
        info["rigidz_T_m"] = round(T, 3)
        info["rigidz_moved_%"] = round(100.0 * moved, 2)
    # only TAILS on an otherwise coherent object are pulled in; when the plane does not describe most of the
    # object (rock pedestals, crowds merged into one mask) the rule stays out (pulling them made streaks)
    if moved > float(os.environ.get("L8_RIGIDZ_MAXMOVE", "0.3")):
        if info is not None:
            info["rigidz_skipped"] = True
        return torch.ones_like(z)
    return sc


def scale_g(g: Gaussians3D, s) -> Gaussians3D:
    if isinstance(s, (float, int)):
        s = torch.full((g.mean_vectors.shape[1],), float(s), device=g.mean_vectors.device)
    return Gaussians3D(
        mean_vectors=(g.mean_vectors[0] * s[:, None])[None],
        singular_values=(g.singular_values[0] * s[:, None])[None],
        quaternions=g.quaternions,
        colors=g.colors,
        opacities=g.opacities,
    )


def gblur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    y = F.pad(x[None, None], (r, r, r, r), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, 1, -1))
    y = F.conv2d(y, k.view(1, 1, -1, 1))
    return y[0, 0]


def harmonic_fill(val: torch.Tensor, known: torch.Tensor, iters: int = 200) -> torch.Tensor:
    pyr = [(torch.where(known, val, torch.zeros_like(val)), known.float())]
    while min(pyr[-1][0].shape) > 48:
        v, k = pyr[-1]
        num = F.avg_pool2d((v * k)[None, None], 2, ceil_mode=True)[0, 0]
        den = F.avg_pool2d(k[None, None], 2, ceil_mode=True)[0, 0]
        pyr.append((num / den.clamp(min=1e-6), (den > 0.5).float()))
    x = None
    for v, k in reversed(pyr):
        if x is None:
            x = torch.full_like(v, float((v * k).sum() / k.sum().clamp(min=1)))
        else:
            x = F.interpolate(x[None, None], size=v.shape, mode="bilinear", align_corners=False)[0, 0]
        kb = k > 0.5
        for _ in range(iters):
            p = F.pad(x[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            x = torch.where(kb, v, 0.25 * (p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1]))
    return x


def to_canvas_grid(a: torch.Tensor, nE: int, w: int, h: int, pl: int, pt: int, mode: str = "bilinear") -> torch.Tensor:
    WE, HE = w + 2 * pl, h + 2 * pt
    c = (torch.arange(nE, device=a.device, dtype=torch.float32) + 0.5) / nE
    gx = 2 * (c * WE - pl) / w - 1
    gy = 2 * (c * HE - pt) / h - 1
    G = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], -1)[None]
    out = F.grid_sample(a.float()[None, None], G, mode=mode, align_corners=False)[0, 0]
    inside = (G[0, ..., 0].abs() <= 1) & (G[0, ..., 1].abs() <= 1)
    return torch.where(inside, out, torch.full_like(out, float("nan")))


def _hull_mask(M: np.ndarray) -> np.ndarray:
    """Filled convex hull of all True pixels of M (L8 v2 OCCU)."""
    from scipy.spatial import ConvexHull
    ys, xs = np.nonzero(M)
    if len(xs) < 10:
        return M.copy()
    pts = np.stack([xs, ys], 1)
    if len(pts) > 20000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 20000, replace=False)]
    H = Image.new("L", (M.shape[1], M.shape[0]), 0)
    try:
        hv = ConvexHull(pts).vertices
        ImageDraw.Draw(H).polygon([tuple(map(int, pts[i])) for i in hv], fill=255)
    except Exception:
        return M.copy()
    return (np.asarray(H) > 0) | M


def nearest_fill(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    if not hole.any():
        return img
    idx = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
    return img[idx[0], idx[1]]



SEAM2 = os.environ.get("L8_SEAM2", "1") == "1"
RIGIDAMODAL = os.environ.get("L8_RIGIDAMODAL", "1") == "1"


def seam_offset(v, pt, pl, hw, ww, k=6, sig_frac=0.012, decay_frac=0.08):
    """L7: smooth colour offset in the outpainted pad so its local mean meets the photo's at the frame border.
    L8 v6 (12/11, SEAM2): the old 6-px bands sat inside the FLUX feather (the first ~7 px of pad are cross-faded
    back to the edge-padded photo), so the measured step was ~0 while the real outpaint colour a few px further out
    differed by 5-8 levels -> a straight colour line in smooth skies at turned views (beach, kid+wall).  Now the pad
    band starts past the feather, both bands are wider (median), and the offset decays slowly (keeps the pad's own
    gradient, removes only the step)."""
    v = v.astype(np.float32)
    out = v.copy()
    L = max(hw, ww)
    sg, dec = sig_frac * L, decay_frac * L
    off_out = 0
    if SEAM2:
        k = max(16, round(0.02 * L))
        off_out = max(10, round(0.006 * L))
        dec = 0.25 * L
    HE, WE = v.shape[:2]
    for side in ("L", "R"):
        if pl <= 0:
            continue
        xs_in = slice(pl, pl + k) if side == "L" else slice(pl + ww - k, pl + ww)
        xs_out = (slice(max(0, pl - off_out - k), pl - off_out) if side == "L"
                  else slice(pl + ww + off_out, min(WE, pl + ww + off_out + k)))
        if SEAM2:
            diff = np.clip(np.median(v[:, xs_in], 1) - np.median(v[:, xs_out], 1), -30, 30)
        else:
            diff = v[:, xs_in].mean(1) - v[:, xs_out].mean(1)
        diff[:pt] = diff[pt]
        diff[pt + hw:] = diff[pt + hw - 1]
        diff = ndimage.gaussian_filter1d(diff, sg, axis=0)
        x = np.arange(WE)
        dist = (pl - 1 - x) if side == "L" else (x - (pl + ww))
        w = np.where(dist >= 0, np.exp(-np.maximum(dist, 0) / dec), 0.0)
        out += w[None, :, None] * diff[:, None, :]
    for side in ("T", "B"):
        if pt <= 0:
            continue
        ys_in = slice(pt, pt + k) if side == "T" else slice(pt + hw - k, pt + hw)
        ys_out = (slice(max(0, pt - off_out - k), pt - off_out) if side == "T"
                  else slice(pt + hw + off_out, min(HE, pt + hw + off_out + k)))
        if SEAM2:
            if ys_out.stop - ys_out.start < 4:
                continue
            diff = np.clip(np.median(out[ys_in], 0) - np.median(out[ys_out], 0), -30, 30)
        else:
            diff = out[ys_in].mean(0) - out[ys_out].mean(0)
        diff[:pl] = diff[pl]
        diff[pl + ww:] = diff[pl + ww - 1]
        diff = ndimage.gaussian_filter1d(diff, sg, axis=0)
        y = np.arange(HE)
        dist = (pt - 1 - y) if side == "T" else (y - (pt + hw))
        w = np.where(dist >= 0, np.exp(-np.maximum(dist, 0) / dec), 0.0)
        out += w[:, None, None] * diff[None, :, :]
    return out.clip(0, 255).round().astype(np.uint8)


def match_local_tone_and_contrast(filled: np.ndarray, orig: np.ndarray, mask: np.ndarray, ds: int = 8) -> np.ndarray:
    """Generic local mean + contrast (std) tone alignment between `filled` inside `mask` and `orig` in
    the surrounding unmasked ring. Fixes washed-out/grey-fog luminance & contrast drops on large holes
    (e.g. Kumamon's behind-fence slats)."""
    H, W = mask.shape
    m8 = mask[::ds, ::ds]
    r_ring = max(3, round(0.05 * max(H, W) / ds))
    ring8 = ndimage.binary_dilation(m8, iterations=r_ring) & ~m8
    if ring8.sum() < 20 or m8.sum() < 20:
        return filled
    F8 = filled[::ds, ::ds].astype(np.float32)
    O8 = orig[::ds, ::ds].astype(np.float32)
    # Compare filled inside a boundary band inside mask vs real pixels just outside mask
    in_band = m8 & ndimage.binary_dilation(~m8, iterations=max(3, r_ring))
    if in_band.sum() < 20:
        in_band = m8
    sg = max(3.0, 0.04 * max(H, W) / ds)

    def sm_stat(arr, wmask):
        wm = wmask.astype(np.float32)
        den = ndimage.gaussian_filter(wm, sg).clip(min=1e-4)
        mu = np.stack([ndimage.gaussian_filter(arr[..., c] * wm, sg) / den for c in range(3)], -1)
        sq = np.stack([ndimage.gaussian_filter((arr[..., c] ** 2) * wm, sg) / den for c in range(3)], -1)
        sd = np.sqrt(np.maximum(sq - mu ** 2, 1.0))
        return mu, sd, den

    mu_o, sd_o, den_o = sm_stat(O8, ring8)
    mu_f, sd_f, den_f = sm_stat(F8, in_band)
    w_conf = np.clip(np.minimum(den_o, den_f) / 0.08, 0.0, 1.0)[..., None]
    # Bounded contrast gain & brightness shift so we never clip or blow out sky gradients
    scale = np.clip(sd_o / np.maximum(sd_f, 4.0), 0.85, 1.30)
    scale = w_conf * scale + (1.0 - w_conf) * 1.0
    shift = np.clip(mu_o - mu_f * scale, -28.0, 28.0) * w_conf

    sc_t = torch.from_numpy(scale.astype(np.float32)).permute(2, 0, 1)[None]
    sh_t = torch.from_numpy(shift.astype(np.float32)).permute(2, 0, 1)[None]
    out = filled.copy()
    for ya in range(0, H, 512):
        yb = min(H, ya + 512)
        y0s, y1s = ya // ds, (yb - 1) // ds + 2
        off = ya - y0s * ds
        sc_s = F.interpolate(sc_t[:, :, y0s:y1s], scale_factor=ds, mode="bilinear", align_corners=False)[0, :, off:off + (yb - ya), :W].permute(1, 2, 0).numpy()
        sh_s = F.interpolate(sh_t[:, :, y0s:y1s], scale_factor=ds, mode="bilinear", align_corners=False)[0, :, off:off + (yb - ya), :W].permute(1, 2, 0).numpy()
        seg = np.clip(out[ya:yb].astype(np.float32) * sc_s + sh_s, 0, 255)
        out[ya:yb] = np.where(mask[ya:yb, :, None], seg, out[ya:yb]).round().astype(np.uint8)
    # Mild high-frequency micro-contrast restoration strictly inside large inpainted holes
    # when real surrounding pixels are sharper than VAE output (sd_o > 1.15 * sd_f)
    if float(np.median(sd_o[ring8])) > 1.15 * float(np.median(sd_f[in_band])):
        f32 = out.astype(np.float32)
        blur = np.stack([ndimage.gaussian_filter(f32[..., c], 1.2) for c in range(3)], -1)
        sharp_u = np.clip(f32 + 0.25 * (f32 - blur), 0, 255).round().astype(np.uint8)
        out = np.where(mask[..., None], sharp_u, out)
    return out


# ---------------------------------------------------------------------------------------------- Stage 1: VLM + SAM + Foreground/Midground Promotion

def _srgb_to_lab8(im: np.ndarray) -> np.ndarray:
    """uint8 sRGB -> uint8-packed CIELAB (L*2.55, a+128, b+128), D65."""
    c = im.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]], np.float32)
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    fx = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * fx[..., 1] - 16.0
    a = 500.0 * (fx[..., 0] - fx[..., 1])
    b = 200.0 * (fx[..., 1] - fx[..., 2])
    return np.clip(np.stack([L * 2.55, a + 128.0, b + 128.0], -1), 0, 255).round().astype(np.uint8)


def _lab8_to_srgb(lab8: np.ndarray) -> np.ndarray:
    lab = lab8.astype(np.float32)
    L, a, b = lab[..., 0] / 2.55, lab[..., 1] - 128.0, lab[..., 2] - 128.0
    fy = (L + 16.0) / 116.0
    fx, fz = fy + a / 500.0, fy - b / 200.0
    f3 = np.stack([fx, fy, fz], -1)
    xyz = np.where(f3 > 0.206893, f3 ** 3, (f3 - 16.0 / 116.0) / 7.787) * np.array([0.95047, 1.0, 1.08883], np.float32)
    Mi = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]], np.float32)
    c = np.clip(xyz @ Mi.T, 0.0, 1.0)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(c * 255.0, 0, 255).round().astype(np.uint8)


def match_local_lab(filled: np.ndarray, orig: np.ndarray, mask: np.ndarray, ds: int = 8) -> np.ndarray:
    """L6 P1: bounded local tone alignment in CIELAB. Lightness: contrast scaled AROUND the local mean (x0.85-1.25)
    plus a mean shift of at most 8 L*; colour (a*, b*): mean shift only, at most 5 units, never a chroma gain (a gain on
    a*/b* turns tiny casts into coloured rings). Statistics: real pixels in a ring just outside `mask` vs filled pixels
    in a band just inside it, smoothed over ~4% of the image. Pixels outside `mask` are returned bit-exact."""
    if not mask.any():
        return filled
    H, W = mask.shape
    m8 = mask[::ds, ::ds]
    r_ring = max(3, round(0.05 * max(H, W) / ds))
    ring8 = ndimage.binary_dilation(m8, iterations=r_ring) & ~m8
    in_band = m8 & ndimage.binary_dilation(~m8, iterations=r_ring)
    if ring8.sum() < 20 or in_band.sum() < 20:
        return filled
    LF = _srgb_to_lab8(filled).astype(np.float32)
    LO = _srgb_to_lab8(orig[::ds, ::ds]).astype(np.float32)
    L8 = LF[::ds, ::ds]
    sg = max(3.0, 0.04 * max(H, W) / ds)

    def stat(arr, wm):
        wm = wm.astype(np.float32)
        den = ndimage.gaussian_filter(wm, sg).clip(min=1e-4)
        mu = np.stack([ndimage.gaussian_filter(arr[..., c] * wm, sg) / den for c in range(3)], -1)
        sq = ndimage.gaussian_filter((arr[..., 0] ** 2) * wm, sg) / den
        return mu, np.sqrt(np.maximum(sq - mu[..., 0] ** 2, 1.0)), den

    mu_o, sd_o, den_o = stat(LO, ring8)
    mu_f, sd_f, den_f = stat(L8, in_band)
    wc = np.clip(np.minimum(den_o, den_f) / 0.08, 0.0, 1.0)
    gain = 1.0 + wc * (np.clip(sd_o / np.maximum(sd_f, 6.0), 0.85, 1.25) - 1.0)
    shift = np.stack([np.clip(mu_o[..., 0] - mu_f[..., 0], -20.0, 20.0),
                      np.clip(mu_o[..., 1] - mu_f[..., 1], -5.0, 5.0),
                      np.clip(mu_o[..., 2] - mu_f[..., 2], -5.0, 5.0)], -1) * wc[..., None]
    up = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((W, H), Image.BILINEAR))
    g_u, m_u = up(gain), up(mu_f[..., 0])
    out_lab = LF.copy()
    out_lab[..., 0] = (LF[..., 0] - m_u) * g_u + m_u + up(shift[..., 0])
    out_lab[..., 1] = LF[..., 1] + up(shift[..., 1])
    out_lab[..., 2] = LF[..., 2] + up(shift[..., 2])
    rgb = _lab8_to_srgb(np.clip(out_lab, 0, 255).round().astype(np.uint8))
    out = filled.copy()
    out[mask] = rgb[mask]
    return out

EDGE_ASK = ("This is a narrow vertical strip cut from the side edge of a picture. Ignoring people, animals and "
            "small objects, list from TOP to BOTTOM the background surfaces in it, each with its colour, as one short "
            "comma-separated phrase (for example: pale blue sky, distant green hills, turquoise sea, wet grey sand, dry "
            "golden sand). Answer with the phrase only.")


def analyze_scene_vlm(j: dict, v, tag: str = "") -> None:
    from m2_vlm import parse_json
    sfx = f"_{tag}" if tag else ""
    cf = j["od"] / f"vlm_scene{sfx}.json"
    if cf.exists():
        an = json.loads(cf.read_text())
        if an.get("_ver") == VLM_VER:
            j["an"] = an
        else:
            an = None
    else:
        an = None
    if an is None:
        if v is None:
            from m2_vlm import VLM
            v = VLM()
            j["_vlm_tmp"] = v
        txt, st = v.ask([j["img_w"]], SCENE_ASK, think=False, max_new=1500)
        an = _json_any(txt) or parse_json(txt)
        if isinstance(an, list):
            an = {"style": "photo", "background": "", "border_extensions": "", "objects": an}
        an = an if isinstance(an, dict) else {"style": "photo", "background": "", "border_extensions": "", "objects": []}
        an.setdefault("style", "photo")
        an.setdefault("heavy_bokeh_or_steep_closeup", False)
        an.setdefault("border_extensions", "")
        an["_raw"], an["_s"], an["_ver"] = txt, st["s"], VLM_VER
        cf.write_text(json.dumps(an, ensure_ascii=False, indent=1))
        j["an"] = an
        print(j["slug"], f"vlm_scene{sfx}", an.get("style"), "steep_bokeh=", an.get("heavy_bokeh_or_steep_closeup"), [o.get("name") for o in an.get("objects", [])], "| bg:", an.get("background", ""), "| border:", an.get("border_extensions", ""), flush=True)

    if os.environ.get("L8_EDGEBANDS", "0") == "1" and not tag:
        # L8 v5 (12/11) EDGEBANDS: the side outpaint only knew one global background phrase, so it continued
        # whatever blurry patch touched the frame (beach: a brown cliff reflection became a sand-coloured smear).
        # The VLM names, top to bottom, the surfaces along each side edge; the pad prompt continues those bands.
        ef = j["od"] / "vlm_edges.json"
        eb = json.loads(ef.read_text()) if ef.exists() else {}
        if not all(k in eb for k in ("L", "R")):
            if v is None:
                v = j.get("_vlm_tmp")
            if v is None:
                from m2_vlm import VLM
                v = VLM()
                j["_vlm_tmp"] = v
            im = j["img_w"]
            ws = max(32, im.shape[1] // 5)
            for sd, crop in (("L", im[:, :ws]), ("R", im[:, -ws:])):
                txt, _ = v.ask([np.ascontiguousarray(crop)], EDGE_ASK, think=False, max_new=60, long=768)
                txt = re.sub(r"[\r\n]+", " ", txt).strip().strip('"').strip(".")
                eb[sd] = txt[:200]
            ef.write_text(json.dumps(eb, ensure_ascii=False, indent=1))
        j["edge_bands"] = eb
        print(j["slug"], "edge bands", eb, flush=True)

    hf = j["od"] / f"vlm_heads{sfx}.json"
    if hf.exists():
        j["heads_an"] = json.loads(hf.read_text())
    else:
        if v is None:
            from m2_vlm import VLM
            v = VLM()
            j["_vlm_tmp"] = v
        txt, _ = v.ask([j["img_w"]], HEAD_ASK, think=False, max_new=600)
        an = _json_any(txt) or parse_json(txt)
        if isinstance(an, list):
            an = {"heads": an}
        an = an if isinstance(an, dict) else {"heads": []}
        an["_raw"] = txt
        hf.write_text(json.dumps(an, ensure_ascii=False, indent=1))
        j["heads_an"] = an


def segment_vlm_objects(j: dict, sam: Sam) -> None:
    w, h = j["ww"], j["hw"]
    img = j["img_w"]
    objs = [
        o for o in j["an"].get("objects", [])
        if isinstance(o, dict) and isinstance(o.get("box"), list) and len(o["box"]) == 4
    ]
    raw: dict = {}
    used_names: dict[str, int] = {}
    for o in objs:
        shape_str = str(o.get("shape") or "").lower()
        name_base = str(o.get("name") or "object").strip()
        if any(tok in name_base.lower() for tok in ("branch", "foliage", "leaves", "canopy", "bush", "tree canopy")):
            continue
        if shape_str == "porous" and not any(tok in name_base.lower() for tok in ("rock", "stone", "pedestal", "stump", "statue", "base", "wall", "pillar", "bollard")):
            continue
        x0, y0, x1, y1 = [float(v) for v in o["box"]]
        bx0, by0, bx1, by1 = x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h
        if bx1 - bx0 < 8 or by1 - by0 < 8:
            continue
        # Slight +4% box padding so tight VLM boxes never clip small toppings, ears, hats, or rims
        px0_, py0_ = 0.04 * (bx1 - bx0), 0.04 * (by1 - by0)
        b = [max(0.0, bx0 - px0_), max(0.0, by0 - py0_), min(w - 1.0, bx1 + px0_), min(h - 1.0, by1 + py0_)]
        m_raw, _ = sam.seg(img, b)
        m = clean_mask(m_raw, w, h)
        for _ in range(2):
            t = max(2, round(0.01 * max(w, h)))
            X0, Y0, X1, Y1 = max(0, int(b[0])), max(0, int(b[1])), min(w - 1, int(b[2])), min(h - 1, int(b[3]))
            if X1 - X0 < 4 * t or Y1 - Y0 < 4 * t:
                break
            sides = {
                "l": m[Y0:Y1, X0:X0 + t].any(1).mean() if X0 > t else 0.0,
                "r": m[Y0:Y1, X1 - t:X1].any(1).mean() if X1 < w - 1 - t else 0.0,
                "t": m[Y0:Y0 + t, X0:X1].any(0).mean() if Y0 > t else 0.0,
                "b": m[Y1 - t:Y1, X0:X1].any(0).mean() if Y1 < h - 1 - t else 0.0,
            }
            grow = [k_ for k_, val in sides.items() if val > 0.15]
            if not grow:
                break
            gx_, gy_ = 0.15 * (b[2] - b[0]), 0.15 * (b[3] - b[1])
            b = [
                max(0.0, b[0] - gx_ * ("l" in grow)),
                max(0.0, b[1] - gy_ * ("t" in grow)),
                min(w - 1.0, b[2] + gx_ * ("r" in grow)),
                min(h - 1.0, b[3] + gy_ * ("b" in grow)),
            ]
            m_raw, _ = sam.seg(img, b)
            m = clean_mask(m_raw, w, h)
        # Generic Wide Multi-Part SAM Refinement: if a wide thin box (e.g. row of bottom bollards) spans >55%
        # of frame width with aspect > 3.5 and contains >=2 disconnected pieces, re-segment each piece cleanly
        # with its own tight box so SAM's 256x256 mask grid doesn't produce 32px blocky staircases!
        bw_, bh_ = b[2] - b[0], max(1.0, b[3] - b[1])
        if bw_ > 0.55 * w and bw_ > 3.5 * bh_ and m.any():
            lab_mp, n_mp = ndimage.label(m)
            if 2 <= n_mp <= 12:
                m_ref = np.zeros_like(m)
                for cid_mp in range(1, n_mp + 1):
                    cm = lab_mp == cid_mp
                    if cm.sum() < 0.0005 * w * h:
                        continue
                    cys, cxs = np.nonzero(cm)
                    px_pad = max(8.0, 0.12 * (cxs.max() - cxs.min() + 1))
                    py_pad = max(8.0, 0.12 * (cys.max() - cys.min() + 1))
                    cb = [
                        max(0.0, float(cxs.min()) - px_pad), max(0.0, float(cys.min()) - py_pad),
                        min(w - 1.0, float(cxs.max()) + px_pad), min(h - 1.0, float(cys.max()) + py_pad),
                    ]
                    cm2, _ = sam.seg(img, cb)
                    cm2 = clean_mask(cm2, w, h, drop_small_frac=0.10)
                    if cm2.any() and cm2.sum() <= 2.5 * cm.sum():
                        m_ref |= cm2
                    else:
                        m_ref |= cm
                if m_ref.any():
                    m = m_ref
        if 0.002 < m.mean() < 0.75:
            cnt = used_names.get(name_base, 0) + 1
            used_names[name_base] = cnt
            key_name = name_base if cnt == 1 else f"{name_base}_{cnt}"
            raw[key_name] = {"m": m, "o": o, "b": b, "is_glass": _is_transparent_obj(o)}

    # Merge enclosed parts (held camera, badge) -- NEVER let a transparent object swallow an opaque subject behind it!
    for k in sorted(raw, key=lambda k: raw[k]["m"].sum()):
        for k2 in raw:
            if k2 != k and k in raw:
                if bool(raw[k].get("is_glass")) != bool(raw[k2].get("is_glass")):
                    continue
                if (raw[k]["m"] & raw[k2]["m"]).sum() > 0.72 * raw[k]["m"].sum():
                    raw[k2]["m"] |= raw[k]["m"]
                    raw[k2].setdefault("parts", []).append(k)
                    del raw[k]
                    break
    j["obj"] = raw


def review_vlm_objects(j: dict, v, tag: str = "") -> None:
    raw = j["obj"]
    keys = list(raw)
    if not keys:
        j["review"] = {}
        return
    sfx = f"_{tag}" if tag else ""
    cf = j["od"] / f"vlm_review{sfx}.json"
    img, h, w = j["img_w"], j["hw"], j["ww"]
    q = max(1, round(max(h, w) / 1400))
    sm = img[::q, ::q].copy()
    pil = Image.fromarray(sm)
    for i, k in enumerate(keys):
        m = raw[k]["m"][::q, ::q]
        edge = m & ~ndimage.binary_erosion(m, iterations=3)
        arr = np.asarray(pil).copy()
        arr[edge] = _PAL[i % len(_PAL)]
        pil = Image.fromarray(arr)
        dr = ImageDraw.Draw(pil)
        er = ndimage.binary_erosion(m, iterations=6) if m.sum() > 400 else m
        ys, xs = np.nonzero(er if er.any() else m)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        dr.rectangle([cx - 16, cy - 16, cx + 16, cy + 16], fill=(0, 0, 0))
        dr.text((cx - 8, cy - 12), str(i + 1), fill=_PAL[i % len(_PAL)], font_size=24)
    pil.save(j["od"] / f"review_in{sfx}.jpg", quality=90)
    lst = "\n".join(f"{i + 1}: {k} ({'transparent' if raw[k].get('is_glass') else raw[k]['o'].get('shape', 'rigid')})" for i, k in enumerate(keys))
    an = None
    if cf.exists():
        cached = json.loads(cf.read_text())
        if cached.get("keys") == keys and cached.get("_ver") == VLM_VER:
            an = cached
    if an is None:
        if v is None:
            from m2_vlm import VLM
            v = VLM()
            j["_vlm_tmp"] = v
        txt, _ = v.ask([np.asarray(pil)], REVIEW_ASK.format(lst=lst), think=False, max_new=700)
        an = {"keys": keys, "answer": _json_any(txt), "_raw": txt, "_ver": VLM_VER}
        cf.write_text(json.dumps(an, ensure_ascii=False, indent=1))
    ans = an.get("answer") or _json_any(an.get("_raw", "")) or []
    if isinstance(ans, dict):
        ans = ans.get("regions") or (list(ans.values())[0] if ans else [])
    dec = {}
    for a in ans if isinstance(ans, list) else []:
        try:
            idx = int(a.get("n")) - 1
        except (TypeError, ValueError, AttributeError):
            continue
        if 0 <= idx < len(keys):
            dec[keys[idx]] = a
    out = {}
    for k in keys:
        a = dec.get(k, {"kind": "separate"})
        if a.get("kind") == "background":
            del raw[k]
            out[k] = "background"
    for k in keys:
        a = dec.get(k, {})
        if k in raw and a.get("kind") == "part_of":
            try:
                ow = keys[int(a.get("of")) - 1]
            except (TypeError, ValueError, IndexError):
                ow = None
            if ow and ow in raw and ow != k and raw[k]["m"].sum() <= 0.6 * raw[ow]["m"].sum() and bool(raw[k].get("is_glass")) == bool(raw[ow].get("is_glass")):
                raw[ow]["m"] |= raw[k]["m"]
                raw[ow].setdefault("parts", []).append(k)
                del raw[k]
                out[k] = f"part_of {ow}"
    for k in keys:
        if k in raw:
            a = dec.get(k, {})
            r = a.get("rank")
            raw[k]["rank"] = int(r) if isinstance(r, (int, float)) else 99
            sb = a.get("supported_by")
            if isinstance(sb, (int, float)) and 1 <= int(sb) <= len(keys):
                sup_name = keys[int(sb) - 1]
                if sup_name in raw and sup_name != k:
                    raw[k]["supported_by"] = sup_name
            elif isinstance(raw[k]["o"].get("supported_by"), str):
                sn = raw[k]["o"]["supported_by"]
                if sn in raw and sn != k:
                    raw[k]["supported_by"] = sn
            bs = a.get("beside")
            if isinstance(bs, (int, float)) and 1 <= int(bs) <= len(keys):
                bs_name = keys[int(bs) - 1]
                if bs_name in raw and bs_name != k:
                    raw[k]["beside"] = bs_name
            out[k] = (
                f"separate rank {raw[k]['rank']}"
                + (f" on {raw[k]['supported_by']}" if raw[k].get("supported_by") else "")
                + (f" beside {raw[k]['beside']}" if raw[k].get("beside") else "")
            )
    j["review"] = out
    print(j["slug"], "review", out, flush=True)
    if RIGIDAMODAL:
        ask_occlusion(j, v if v is not None else j.get("_vlm_tmp"), pil, keys, sfx)
    if os.environ.get("L9_BEHIND", "1") == "1":
        ask_behind(j, v if v is not None else j.get("_vlm_tmp"), pil, [k for k in keys if k in raw], sfx)


BEHIND_ASK = """The image shows numbered coloured outlines of objects:
{lst}
Imagine each numbered object is lifted out of the photo. For each one, describe ONLY the background that most likely continues in the space it leaves (what is behind and under it): the surfaces, their materials, colours, patterns and any straight edges or lines that run through that space (e.g. "white tiled wall above a light oak floor", "grey paving stones with thin joints, green hedge above"). Never mention the object itself or any other object, person or animal. Max 18 words each.
Answer JSON list only: [{{"n": 1, "behind": "..."}}]"""


def ask_behind(j: dict, v, pil, keys: list, sfx: str) -> None:
    """L9 (12/13): per removed object, the VLM describes the background that continues behind it; the plate judge
    regenerates that object's hole with this local prompt as one more candidate (one scene sentence cannot describe
    a wall above a table edge, a fence behind a person and sky behind a pole at once)."""
    if not keys:
        j["behind"] = {}
        return
    cf = j["od"] / f"vlm_behind{sfx}.json"
    an = None
    if cf.exists():
        c = json.loads(cf.read_text())
        if c.get("keys") == keys and c.get("_ver") == VLM_VER:
            an = c
    if an is None:
        if v is None:
            from m2_vlm import VLM
            v = VLM()
            j["_vlm_tmp"] = v
        lst = "\n".join(f"{i + 1}: {k}" for i, k in enumerate(keys))
        txt, _ = v.ask([np.asarray(pil)], BEHIND_ASK.format(lst=lst), think=False, max_new=60 + 50 * len(keys))
        an = {"keys": keys, "answer": _json_any(txt), "_raw": txt, "_ver": VLM_VER}
        cf.write_text(json.dumps(an, ensure_ascii=False, indent=1))
    out = {}
    ans = an.get("answer") or []
    for a in ans if isinstance(ans, list) else []:
        try:
            k = keys[int(a.get("n")) - 1]
        except (TypeError, ValueError, IndexError, AttributeError):
            continue
        b = re.sub(r"\s+", " ", str(a.get("behind") or "")).strip(" .")
        if len(b) >= 6:
            out[k] = b[:200]
    j["behind"] = out
    print(j["slug"], "vlm behind", out, flush=True)


OCCL_ASK = """The image shows numbered coloured outlines of segmented objects:
{lst}
For each numbered object, look whether part of it is HIDDEN behind another object that is in front of it (e.g. a laptop partly behind flowers, a person behind another person, a car behind a pole). Do not count parts cut off by the photo border.
Answer JSON list only, one entry per object that is partly hidden (skip the others):
[{{"n": 1, "hidden_by": 2, "hidden_part": "what the hidden part most likely looks like, max 15 words (shape, colour, material, edges)"}}]
If nothing is hidden answer []."""


def ask_occlusion(j: dict, v, pil, keys: list, sfx: str) -> None:
    """L8 v6 (12/11): the VLM says which objects are partly hidden by a nearer one and what the hidden part looks
    like; the amodal step completes ONLY those (no invention for objects the VLM sees as whole), with this text in
    the generation prompt."""
    cf = j["od"] / f"vlm_occl{sfx}.json"
    an = None
    if cf.exists():
        c = json.loads(cf.read_text())
        if c.get("keys") == keys and c.get("_ver") == VLM_VER:
            an = c
    if an is None:
        if v is None:
            from m2_vlm import VLM
            v = VLM()
            j["_vlm_tmp"] = v
        lst = "\n".join(f"{i + 1}: {k}" for i, k in enumerate(keys))
        txt, _ = v.ask([np.asarray(pil)], OCCL_ASK.format(lst=lst), think=False, max_new=500)
        an = {"keys": keys, "answer": _json_any(txt), "_raw": txt, "_ver": VLM_VER}
        cf.write_text(json.dumps(an, ensure_ascii=False, indent=1))
    ans = an.get("answer") or []
    occl = {}
    for a in ans if isinstance(ans, list) else []:
        try:
            k = keys[int(a.get("n")) - 1]
            hb = a.get("hidden_by")
            hb = keys[int(hb) - 1] if isinstance(hb, (int, float)) and 1 <= int(hb) <= len(keys) else None
        except (TypeError, ValueError, IndexError, AttributeError):
            continue
        if hb != k:
            occl[k] = {"hidden_by": hb, "hidden_part": str(a.get("hidden_part") or "")[:160]}
    j["occl"] = occl
    print(j["slug"], "vlm occlusion", occl, flush=True)


def frame_cut_small_to_bg(j: dict) -> None:
    """Drop tiny (< 2%) left/right/top edge-clipped fragments (never drop bottom-touching foreground objects)."""
    w, h = j["ww"], j["hw"]
    t = max(2, round(0.004 * max(w, h)))
    for k in list(j["obj"]):
        m = j["obj"][k]["m"]
        if m.mean() >= 0.02:
            continue
        if m[:t, :].any() or m[:, :t].any() or m[:, -t:].any():
            del j["obj"][k]
            print(j["slug"], "edge-cut small -> bg:", k, flush=True)


def segment_heads(j: dict, sam: Sam) -> None:
    w, h = j["ww"], j["hw"]
    for k in j["obj"]:
        j["obj"][k]["heads"] = []
    for hd in j.get("heads_an", {}).get("heads", []):
        bx_ = (hd.get("box") or hd.get("bbox_2d")) if isinstance(hd, dict) else None
        if not (isinstance(bx_, list) and len(bx_) == 4):
            continue
        x0, y0, x1, y1 = [float(v) for v in bx_]
        b = [x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h]
        if b[2] - b[0] < 12 or b[3] - b[1] < 12:
            continue
        hm, _ = sam.seg(j["img_w"], b, [[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]])
        best, ov = None, 0
        for k, d in j["obj"].items():
            o = int((hm & d["m"]).sum())
            if o > ov:
                best, ov = k, o
        if best is None or ov < 0.5 * max(1, hm.sum()):
            continue
        j["obj"][best]["heads"].append(hm & ndimage.binary_dilation(j["obj"][best]["m"], iterations=3))


FRONT_ASK = """This image contains transparent object(s): {glass}. The people/objects seen through or under them are: {others}.
Is there any OTHER person or opaque object (for example a passer-by holding a dark umbrella, a pole, a sign) that is CLOSER
to the camera than the transparent object(s), possibly cut off by the image border? Answer with JSON only:
{{"objects": [{{"name": "short name", "box": [x0, y0, x1, y1], "shape": "organic|rigid"}}]}}
Coordinates are 0-1000 (x right, y down). Return {{"objects": []}} if there is none."""


def add_front_opaque_for_glass(j: dict, sam: Sam) -> list[str]:
    """L6 rule 4a: scenes with a transparent object get ONE extra, narrow VLM question (asked only there, so
    every other photo keeps exactly the L5 analysis): which opaque things stand in FRONT of the glass. Each is
    added as its own opaque layer so it can never be absorbed into the glass film."""
    glass = [k for k, d in j["obj"].items() if d.get("is_glass")]
    if not glass:
        return []
    w, h = j["ww"], j["hw"]
    cf = j["od"] / "vlm_front_opaque.json"
    others = [k for k, d in j["obj"].items() if not d.get("is_glass")]
    if cf.exists():
        an = json.loads(cf.read_text())
    else:
        from m2_vlm import VLM
        v = VLM()
        txt, _ = v.ask([j["img_w"]], FRONT_ASK.format(glass=", ".join(glass), others=", ".join(others) or "none"), think=False, max_new=300)
        v.release()
        _trim()
        an = _json_any(txt)
        if isinstance(an, list):  # Qwen-native grounding answer
            an = {"objects": [{"name": o.get("label") or o.get("name"), "box": o.get("bbox_2d") or o.get("box"), "shape": o.get("shape")}
                              for o in an if isinstance(o, dict)]}
        an = an if isinstance(an, dict) else {"objects": []}
        an["_raw"] = txt
        cf.write_text(json.dumps(an, ensure_ascii=False, indent=1))
    added = []
    occupied = np.zeros((h, w), bool)
    for k in others:
        occupied |= j["obj"][k]["m"]
    for o in an.get("objects", []) or []:
        bb = o.get("box") if isinstance(o, dict) else None
        if not (isinstance(bb, list) and len(bb) == 4):
            continue
        b = [bb[0] / 1000 * w, bb[1] / 1000 * h, bb[2] / 1000 * w, bb[3] / 1000 * h]
        if b[2] - b[0] < 16 or b[3] - b[1] < 16:
            continue
        # the SAM point goes to the box pixel FARTHEST from anything already segmented (the box centre often lands
        # on a subject that stands right behind the front object)
        from scipy.ndimage import distance_transform_edt as _edt
        X0, Y0, X1, Y1 = int(b[0]), int(b[1]), int(b[2]) + 1, int(b[3]) + 1
        free = ~occupied[Y0:Y1, X0:X1]
        if free.mean() < 0.15:
            continue
        dt = _edt(free)
        py, px = np.unravel_index(int(dt.argmax()), dt.shape)
        neg = None
        if (~free).mean() > 0.10:  # and a negative point deep inside the subject that is already segmented
            dn = _edt(~free)
            ny, nx = np.unravel_index(int(dn.argmax()), dn.shape)
            neg = [[X0 + float(nx), Y0 + float(ny)]]
        m, _ = sam.seg(j["img_w"], b, [[X0 + float(px), Y0 + float(py)]], neg)
        m = clean_mask(m, w, h)
        if not (0.003 < m.mean() < 0.35) or (m & ~occupied).sum() < 0.5 * m.sum():
            continue
        name = re.sub(r"[^a-zA-Z0-9 _-]", "", str(o.get("name") or "front object")).strip() or "front object"
        name = f"front {name}" if name in j["obj"] else name
        shp = str(o.get("shape") or "organic").lower()
        j["obj"][name] = {"m": m, "o": {"name": name, "box": bb, "appearance": "", "shape": "organic" if shp == "organic" else "rigid"},
                          "b": b, "is_glass": False, "rank": 99}
        m &= ~occupied
        j["obj"][name]["m"] = m
        occupied |= m
        added.append(name)
    print(j["slug"], "front opaque objects added:", added, flush=True)
    return added


HEAD_CROP_ASK = """This crop shows one {name}. Give the bounding box of its HEAD only: hair, face, ears and hat.
Do NOT include the neck, shoulders, arms or body. Answer with JSON only: {{"box": [x0, y0, x1, y1]}}
Coordinates are 0-1000 relative to THIS crop (x right, y down). If no head is visible, return {{"box": null}}."""


def _head_ok(hm: np.ndarray, om: np.ndarray) -> bool:
    """A head must be a compact part of its owner: at most 45% of the owner's height and 40% of its area."""
    if hm.sum() < 50 or om.sum() < 50:
        return False
    ys_h, _ = np.nonzero(hm)
    ys_o, _ = np.nonzero(om)
    H_o = ys_o.max() - ys_o.min() + 1
    # works for full bodies and bust shots alike: the head never reaches the owner's lowest 10%
    return ((ys_h.max() - ys_h.min() + 1) <= 0.70 * H_o and ys_h.max() < ys_o.max() - 0.10 * H_o
            and hm.sum() <= 0.60 * om.sum())


def _parse_box(txt: str):
    """Accept {"box": [...]}, Qwen-native [{"bbox_2d": [...]}] or a bare list of 4 numbers."""
    an = _json_any(txt)
    if isinstance(an, dict):
        an = an.get("box") or an.get("bbox_2d") or an.get("bbox")
    if isinstance(an, list) and an and isinstance(an[0], dict):
        an = an[0].get("bbox_2d") or an[0].get("box") or an[0].get("bbox")
    if isinstance(an, list) and len(an) == 4 and all(isinstance(x, (int, float)) for x in an):
        return [float(x) for x in an]
    return None


def _neck_split_head(om: np.ndarray) -> np.ndarray | None:
    """Geometric fallback: the head is the part of the mask above the narrowest row (the neck) found in the
    upper 12-70% of the owner's height; rejected unless the neck is clearly narrower than the head above it."""
    ys, _ = np.nonzero(om)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    H = y1 - y0
    if H < 40:
        return None
    wid = om[y0:y1].sum(1).astype(np.float32)
    wid = ndimage.uniform_filter1d(wid, max(3, H // 60))
    a, b = int(0.12 * H), int(0.70 * H)
    neck = a + int(np.argmin(wid[a:b]))
    head_w = float(wid[:neck].max()) if neck > 0 else 0.0
    if head_w <= 0 or wid[neck] > 0.85 * head_w:
        return None
    hm = om.copy()
    hm[y0 + neck:] = False
    return hm


def verify_heads(j: dict, sam: Sam) -> dict:
    """L6 rule 2a: every organic subject gets a plausible head mask. VLM whole-image head boxes are checked
    (size vs owner); failures are re-asked on a crop of that one subject (a narrower question the 4B VLM
    answers far more reliably), then fall back to the neck-split geometry. Results cached per photo."""
    w, h = j["ww"], j["hw"]
    cf = j["od"] / "vlm_heads_crop.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}
    log = {}
    v = None
    for k, d in j["obj"].items():
        if str(d["o"].get("shape") or "").lower() != "organic" or d.get("is_glass"):
            continue
        om = d["m"]
        good = [hm for hm in d.get("heads", []) if _head_ok(hm, om)]
        if good:
            d["heads"] = good
            log[k] = "vlm"
            continue
        ys, xs = np.nonzero(om)
        bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        mx, my = int(0.06 * (bx1 - bx0)), int(0.04 * (by1 - by0))
        cx0, cy0, cx1, cy1 = max(0, bx0 - mx), max(0, by0 - my), min(w, bx1 + mx), min(h, by1 + my)
        if k not in cache:
            if v is None:
                from m2_vlm import VLM
                v = VLM()
            crop = np.ascontiguousarray(j["img_w"][cy0:cy1, cx0:cx1])
            txt, _ = v.ask([crop], HEAD_CROP_ASK.format(name=k), think=False, max_new=120, long=768)
            cache[k] = {"box": _parse_box(txt), "_raw": txt}
        hm = None
        bb = cache[k].get("box") or _parse_box(cache[k].get("_raw", ""))
        if isinstance(bb, list) and len(bb) == 4:
            cw, ch = cx1 - cx0, cy1 - cy0
            b = [cx0 + bb[0] / 1000 * cw, cy0 + bb[1] / 1000 * ch, cx0 + bb[2] / 1000 * cw, cy0 + bb[3] / 1000 * ch]
            if b[2] - b[0] >= 12 and b[3] - b[1] >= 12:
                hm0, _ = sam.seg(j["img_w"], b, [[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]])
                hm = hm0 & ndimage.binary_dilation(om, iterations=3)
        if hm is not None and _head_ok(hm, om):
            d["heads"] = [hm]
            log[k] = "vlm_crop"
            continue
        # the neck-split fallback assumes an upright figure (taller than wide); never guess on lying/leaping shapes
        hm = _neck_split_head(om) if (by1 - by0) >= (bx1 - bx0) else None
        if hm is not None and _head_ok(hm, om):
            d["heads"] = [hm]
            log[k] = "neck_split"
        else:
            d["heads"] = []
            log[k] = "none"
    if v is not None:
        v.release()
        _trim()
    cf.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
    print(j["slug"], "heads:", log, flush=True)
    return log


def merge_dedicated_bases(j: dict, zw: torch.Tensor, n: int) -> list[str]:
    """Generic Rigid Base Auto-Merge: if object A rests on dedicated small base B (e.g. a statue's wheeled
    platform directly under A with similar width, area < 35% of A, and contact depth diff < 14%), merge B
    into A so there is ZERO crack between the object and its base at large angles."""
    merged = []
    obj = j["obj"]
    for k in list(obj):
        if k not in obj:
            continue
        sup = obj[k].get("supported_by")
        if not sup or sup not in obj or sup == k:
            continue
        ma, mb = obj[k]["m"], obj[sup]["m"]
        # Must touch closely
        if not (ndimage.binary_dilation(ma, iterations=6) & mb).any():
            continue
        # B must be a compact base dedicated to A (not a huge rock/table much wider than A)
        _, xa = np.nonzero(ma)
        _, xb = np.nonzero(mb)
        wa, wb = float(xa.max() - xa.min() + 1), float(xb.max() - xb.min() + 1)
        area_ratio = float(mb.sum()) / max(1.0, float(ma.sum()))
        if area_ratio <= 0.35 and wb <= 1.25 * wa:
            za = float(zw[gridm(ma, n)].median())
            zb = float(zw[gridm(mb, n)].median())
            if abs(np.log(max(1e-4, za) / max(1e-4, zb))) < 0.14:
                obj[k]["m"] = clean_mask(ma | mb, j["ww"], j["hw"])
                obj[k].setdefault("parts", []).append(sup)
                obj[k]["supported_by"] = obj[sup].get("supported_by")
                del obj[sup]
                merged.append(f"{sup} -> {k}")
                print(f"{j['slug']} merged dedicated base: {sup} -> {k}", flush=True)
    return merged


def promote_foreground_near_occluders(j: dict, zw: torch.Tensor, n: int, sam: Sam, excl_extra: np.ndarray | None = None) -> list[str]:
    """Generic Foreground Near-Depth Promotion:
    Catches ALL foreground barriers/bollards/posts in unclaimed background that stand strictly NEARER
    than the main subject (z < 0.88 * z_main) and have tight internal depth (solid, not foliage).
    Promotes them as a single clean Rank-0 foreground barrier layer so objects behind them get clean
    amodal completion and ZERO holes at the seam!"""
    if not PROMOTE_NEAR or not j["obj"]:
        return []
    w, h = j["ww"], j["hw"]
    img = j["img_w"]
    taken = np.zeros((h, w), bool)
    z_main = float("inf")
    main_area = 0
    for d in j["obj"].values():
        taken |= d["m"]
        if d["m"].sum() > main_area:
            main_area = int(d["m"].sum())
            z_main = float(zw[gridm(d["m"], n)].median())
    if excl_extra is not None and excl_extra.any():
        taken |= excl_extra
    if not np.isfinite(z_main):
        return []

    tg = gridm(taken, n).cpu().numpy()
    excl = ndimage.binary_dilation(tg, iterations=max(3, round(0.01 * n)))
    Z = zw.cpu().numpy()
    Ls = ndimage.median_filter(np.log(np.maximum(Z, 1e-4)), size=3)

    # Candidate near foreground pixels strictly nearer than main subject (excluding smooth floor slope
    # by checking either compact near barrier or sharp jump behind it)
    near_m = (~excl) & (Z < 0.88 * z_main) & (Z > 0.15 * z_main)
    near_m = ndimage.binary_opening(near_m, iterations=max(2, round(0.005 * n)))
    lab, nl = ndimage.label(near_m)
    if nl == 0:
        return []

    barrier_union = np.zeros((h, w), bool)
    n_found = 0
    for cid in range(1, nl + 1):
        comp = lab == cid
        area_frac = float(comp.mean())
        if area_frac < 0.004 or area_frac > 0.12:
            continue
        # Skip tall side-edge-clipped foreground silhouettes (e.g. defocused passer-by shoulder on left/right border);
        # bottom foreground barriers/bollards sit in the bottom 30% (y >= 0.70 * n) and stay unaffected!
        if comp[:, :2].any() or comp[:, -2:].any():
            cys_e = np.nonzero(comp)[0]
            if len(cys_e) > 0 and cys_e.min() < int(0.70 * n):
                continue
        # Must stand out cleanly from what is immediately behind/above it (not a smoothly sloping flat floor!)
        ring = ndimage.binary_dilation(comp, iterations=max(6, round(0.025 * n))) & ~comp & ~excl
        if ring.sum() < 20:
            continue
        z_c = float(np.median(Ls[comp]))
        z_ring_far = float(np.percentile(Ls[ring], 80))
        if (z_ring_far - z_c) < 0.22:  # smooth floor doesn't jump > 1.25x within 2.5% of image
            continue
        iqr_c = float(np.percentile(Ls[comp], 75) - np.percentile(Ls[comp], 25))
        if iqr_c > 0.35:
            continue

        # Segment this near foreground component cleanly via SAM 2.1
        dist_in = ndimage.distance_transform_edt(comp)
        ys, xs = np.nonzero(dist_in > max(1.5, 0.25 * dist_in.max()))
        if len(ys) < 4:
            continue
        rng = np.random.default_rng(100 + cid)
        pick = rng.choice(len(ys), size=min(3, len(ys)), replace=False)
        pos_pts = [[float((xs[p] + 0.5) / n * w), float((ys[p] + 0.5) / n * h)] for p in pick]
        far_pts_m = ring & (Ls > z_c + 0.20)
        fys, fxs = np.nonzero(far_pts_m)
        neg_pts = []
        if len(fys) >= 2:
            fpick = rng.choice(len(fys), size=min(3, len(fys)), replace=False)
            neg_pts = [[float((fxs[p] + 0.5) / n * w), float((fys[p] + 0.5) / n * h)] for p in fpick]
        rys, rxs = np.nonzero(comp)
        bx = [
            float(max(0, rxs.min() - 4) / n * w), float(max(0, rys.min() - 4) / n * h),
            float(min(n, rxs.max() + 5) / n * w), float(min(n, rys.max() + 5) / n * h),
        ]
        m_sam, iou = sam.seg_pts(img, pos_pts, neg_pts=neg_pts, box=bx)
        m_sam = clean_mask(m_sam, w, h, drop_small_frac=0.05) & ~taken
        if iou < 0.70 or m_sam.mean() < 0.003 or m_sam.mean() > 0.15:
            continue
        mg = gridm(m_sam, n).cpu().numpy()
        if float(np.percentile(Ls[mg], 75) - np.percentile(Ls[mg], 25)) > 0.38:
            continue
        if float(np.median(Z[mg])) >= 0.92 * z_main:
            continue
        barrier_union |= m_sam
        n_found += 1

    if n_found == 0 or barrier_union.mean() < 0.003:
        return []
    # If VLM already found one small bollard at similar depth, merge it into the unified foreground barrier!
    z_bar = float(zw[gridm(barrier_union, n)].median())
    for k in list(j["obj"]):
        dk = j["obj"][k]
        if dk["m"].mean() < 0.04:
            zk = float(zw[gridm(dk["m"], n)].median())
            if abs(np.log(max(1e-4, zk) / max(1e-4, z_bar))) < 0.20:
                barrier_union |= dk["m"]
                del j["obj"][k]
                print(f"{j['slug']} merged {k} into foreground_near_barrier", flush=True)
    j["obj"]["foreground_near_barrier"] = {
        "m": barrier_union,
        "o": {"name": "foreground_near_barrier", "appearance": "dark foreground posts/barrier", "shape": "rigid"},
        "b": [0, 0, w, h],
        "rank": 0,
        "promoted": True,
    }
    print(f"{j['slug']} promoted foreground_near_barrier: {n_found} pieces, area={100*barrier_union.mean():.2f}% z={z_bar:.2f}m", flush=True)
    return ["foreground_near_barrier"]


def promote_midground_occluders(j: dict, zw: torch.Tensor, n: int, sam: Sam, excl_extra: np.ndarray | None = None) -> list[str]:
    if not PROMOTE_MID:
        return []
    w, h = j["ww"], j["hw"]
    img = j["img_w"]
    taken = np.zeros((h, w), bool)
    for d in j["obj"].values():
        taken |= d["m"]
    if excl_extra is not None and excl_extra.any():
        taken |= excl_extra
    tg = gridm(taken, n).cpu().numpy()
    excl = ndimage.binary_dilation(tg, iterations=max(4, round(0.015 * n)))
    Ls = ndimage.median_filter(torch.log(zw.clamp(min=1e-4)).cpu().numpy(), size=3)

    bb = max(4, round(0.015 * n))
    valid = ~excl
    valid[:bb, :] = valid[-bb:, :] = valid[:, :bb] = valid[:, -bb:] = False

    near_cliff = np.zeros((n, n), bool)
    far_val = np.full((n, n), -np.inf, dtype=np.float32)
    for dy, dx in ((0, 3), (0, -3), (3, 0), (-3, 0)):
        L2 = np.roll(Ls, (-dy, -dx), (0, 1))
        V2 = np.roll(valid, (-dy, -dx), (0, 1))
        jump = (L2 - Ls > 0.32) & valid & V2
        near_cliff |= jump
        far_val = np.where(jump, np.maximum(far_val, L2), far_val)

    lab, nl = ndimage.label(near_cliff, structure=np.ones((3, 3)))
    if nl == 0:
        return []
    promoted: list[str] = []
    bg_z_p75 = float(np.percentile(Ls[valid], 75)) if valid.any() else float(Ls.max())

    cands = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        comp = lab[sl] == (i + 1)
        sz = int(comp.sum())
        diag = float(np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start))
        if diag >= 0.08 * n and sz >= 0.06 * n and sz <= 3.5 * diag:
            cands.append((diag, i + 1))
    cands.sort(reverse=True)

    for _, cid in cands[:4]:
        if len(promoted) >= 2:
            break
        seed = lab == cid
        z_seed = float(np.median(Ls[seed]))
        z_far = float(np.median(far_val[seed]))
        if z_seed > bg_z_p75 - 0.10 or (z_far - z_seed) < 0.30:
            continue
        near_zone = valid & (np.abs(Ls - z_seed) < 0.25)
        zlab, _ = ndimage.label(near_zone)
        seed_labs = np.unique(zlab[seed])
        seed_labs = seed_labs[seed_labs > 0]
        if len(seed_labs) == 0:
            continue
        reg = ndimage.binary_opening(np.isin(zlab, seed_labs), iterations=max(2, round(0.008 * n)))
        if not (0.025 <= float(reg.mean()) <= 0.32):
            continue
        dist_in = ndimage.distance_transform_edt(reg)
        ys, xs = np.nonzero(dist_in > max(2.0, 0.25 * dist_in.max()))
        if len(ys) < 10:
            continue
        rng = np.random.default_rng(cid)
        pick = rng.choice(len(ys), size=min(4, len(ys)), replace=False)
        pos_pts = [[float((xs[p] + 0.5) / n * w), float((ys[p] + 0.5) / n * h)] for p in pick]
        far_ring = ndimage.binary_dilation(seed, iterations=6) & valid & (Ls > z_seed + 0.25)
        fys, fxs = np.nonzero(far_ring)
        neg_pts = []
        if len(fys) >= 3:
            fpick = rng.choice(len(fys), size=min(3, len(fys)), replace=False)
            neg_pts = [[float((fxs[p] + 0.5) / n * w), float((fys[p] + 0.5) / n * h)] for p in fpick]
        rys, rxs = np.nonzero(reg)
        bx = [float(rxs.min() / n * w), float(rys.min() / n * h), float((rxs.max() + 1) / n * w), float((rys.max() + 1) / n * h)]
        m_sam, iou = sam.seg_pts(img, pos_pts, neg_pts=neg_pts, box=bx)
        m_sam = clean_mask(m_sam, w, h) & ~taken
        if iou < 0.72 or not (0.02 <= m_sam.mean() <= 0.35):
            continue
        mg = gridm(m_sam, n).cpu().numpy()
        z_m = float(np.median(Ls[mg]))
        iqr_m = float(np.percentile(Ls[mg], 75) - np.percentile(Ls[mg], 25))
        if iqr_m > 0.35:
            continue
        # Porous green foliage / tree-canopy guard: never promote leafy canopies with sky gaps out of background
        pix = img[m_sam].astype(np.int16)
        if len(pix) > 200:
            green_frac = float(((pix[:, 1] > pix[:, 0] + 6) & (pix[:, 1] > pix[:, 2] + 6)).mean())
            bright_frac = float((pix.min(axis=1) > 205).mean())
            if green_frac > 0.20 and (bright_frac > 0.03 or iqr_m > 0.22):
                print(f"{j['slug']} skipped porous foliage candidate (green={green_frac:.2f}, sky={bright_frac:.2f}, iqr={iqr_m:.2f})", flush=True)
                continue
        if float((Ls[mg] < 0.5 * (z_seed + z_far)).mean()) < 0.70 or (z_far - z_m) < 0.25:
            continue
        name = f"midground_occluder_{len(promoted) + 1}"
        j["obj"][name] = {
            "m": m_sam,
            "o": {"name": name, "appearance": "solid midground structure", "shape": "rigid"},
            "b": bx,
            "rank": 50 + len(promoted),
            "promoted": True,
        }
        taken |= m_sam
        valid &= ~mg
        promoted.append(name)
        print(f"{j['slug']} promoted {name}: area={100*m_sam.mean():.1f}% iou={iou:.2f} jump={np.exp(z_far-z_m):.2f}x", flush=True)
    return promoted


def fill_object_depth_holes(j: dict, zw: torch.Tensor, n: int) -> None:
    """Generic Depth-Guided Internal Hole / Bay Absorption:
    If SAM misses an attached accessory or dark sub-region inside an object's silhouette (e.g. a held
    camera/strap reaching the bottom border, or dark holes inside foreground bollards), fill enclosed
    bays and horizontal scanline gaps whose SHARP depth matches the object's depth ([0.50x, 1.35x] of
    object median z). Far background gaps (sky/wall behind an arm) are strictly preserved as background."""
    obj = j["obj"]
    if not obj:
        return
    h, w = j["hw"], j["ww"]
    Z_full = F.interpolate(zw[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    all_taken = np.zeros((h, w), bool)
    for d in obj.values():
        all_taken |= d["m"]
    t_edge = max(6, round(0.02 * min(h, w)))
    for k, d in obj.items():
        m = d["m"]
        ys, xs = np.nonzero(m)
        if len(ys) < 100:
            continue
        z_obj = float(zw[gridm(m, n)].median())
        obj_w = max(1, int(xs.max() - xs.min() + 1))
        obj_h = max(1, int(ys.max() - ys.min() + 1))
        # 1) Close edge bays using a 2% edge band (handles letterbox margins like 4px off bottom!)
        mp = np.pad(m, 1, mode="constant", constant_values=False)
        for edge_slice, band, span in (
            ((-1, slice(1, -1)), m[-t_edge:, :].any(axis=0), obj_w),
            ((0, slice(1, -1)), m[:t_edge, :].any(axis=0), obj_w),
            ((slice(1, -1), 0), m[:, :t_edge].any(axis=1), obj_h),
            ((slice(1, -1), -1), m[:, -t_edge:].any(axis=1), obj_h),
        ):
            if band.any():
                gap_r = max(6, round(0.18 * span))
                mp[edge_slice] = ndimage.binary_closing(band, iterations=gap_r)
        filled = ndimage.binary_fill_holes(mp)[1:-1, 1:-1]
        # 2) Horizontal scanline enclosure (catches held camera / chest bag / bollard cutouts cleanly!)
        #    Apply per connected component if the mask has wide disjoint pieces (e.g. multiple bollards)
        horiz = np.zeros_like(m)
        lab_m, nm = ndimage.label(m)
        for cid_m in range(1, nm + 1):
            cm = lab_m == cid_m
            if cm.sum() < 80:
                continue
            l_has = np.maximum.accumulate(cm, axis=1)
            r_has = np.maximum.accumulate(cm[:, ::-1], axis=1)[:, ::-1]
            horiz |= l_has & r_has & ~cm
        # Also run whole-mask horizontal & vertical enclosure when mask is a single main silhouette
        if obj_w < 0.65 * w:
            l_has = np.maximum.accumulate(m, axis=1)
            r_has = np.maximum.accumulate(m[:, ::-1], axis=1)[:, ::-1]
            horiz |= l_has & r_has & ~m
        if obj_h < 0.65 * h:
            t_has = np.maximum.accumulate(m, axis=0)
            b_has = np.maximum.accumulate(m[::-1, :], axis=0)[::-1, :]
            horiz |= t_has & b_has & ~m

        cand = (filled | horiz) & ~m & ~all_taken
        if cand.sum() < 40:
            continue
        # Keep ONLY candidate hole pixels whose physical depth matches this object (never far background!)
        near_ok = cand & (Z_full >= 0.50 * z_obj) & (Z_full <= 1.35 * z_obj)
        if near_ok.sum() > 40:
            near_ok = ndimage.binary_closing(near_ok, iterations=max(2, round(0.004 * max(w, h))))
            lab_h, _ = ndimage.label(near_ok)
            touch_m = ndimage.binary_dilation(m, iterations=max(5, round(0.006 * max(w, h))))
            keep_ids = np.unique(lab_h[touch_m])
            keep_ids = keep_ids[keep_ids > 0]
            add_h = np.isin(lab_h, keep_ids)
            if add_h.any():
                d["m"] = m | add_h
                all_taken |= add_h
                print(f"{j['slug']} depth-filled hole in {k}: +{int(add_h.sum())} px ({100*add_h.sum()/max(1,m.sum()):.1f}%)", flush=True)


def fix_seams_and_order(j: dict, zw: torch.Tensor, n: int) -> tuple[list[str], np.ndarray]:
    img, obj = j["img_w"], j["obj"]
    h, w = img.shape[:2]
    r_core = max(2, round(0.01 * max(w, h)))
    for k, d in obj.items():
        core_ = erode(d["m"], r_core)
        Mc = gridm(core_ if core_.sum() > 50 else d["m"], n)
        d["dist"] = float(zw[Mc].median())

    # Sort primarily by physical depth (rank==0 promoted near barriers first); use VLM rank only as tie-breaker
    # when two objects are within 12% in depth so VLM rank mistakes never invert true 3D occlusion!
    order = sorted(obj.keys(), key=lambda k: (0 if obj[k].get("rank", 99) == 0 else 1, obj[k]["dist"]))
    for _ in range(len(order)):
        swapped = False
        for idx in range(len(order) - 1):
            a, b = order[idx], order[idx + 1]
            if obj[a].get("rank", 99) == 0:
                continue
            za, zb = max(1e-4, obj[a]["dist"]), max(1e-4, obj[b]["dist"])
            if abs(np.log(za / zb)) < 0.12 and obj[b].get("rank", 99) < obj[a].get("rank", 99):
                order[idx], order[idx + 1] = b, a
                swapped = True
        if not swapped:
            break

    taken = np.zeros((h, w), bool)
    for k in order:
        obj[k]["vis"] = obj[k]["m"] & ~taken
        taken |= obj[k]["vis"]

    # Seam leak cleanup between adjacent objects
    work = 1024
    sc = work / max(h, w)
    ws, hs = max(8, round(w * sc)), max(8, round(h * sc))
    C = torch.from_numpy(np.asarray(Image.fromarray(img).resize((ws, hs), Image.BILINEAR), np.float32) / 255.0).cuda().permute(2, 0, 1)
    rb = max(2, round(0.02 * work))
    kw = max(5, round(0.04 * work)) | 1

    def small(m):
        return torch.from_numpy(np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((ws, hs), Image.NEAREST)) > 127).cuda()

    def dil(m, r):
        return F.max_pool2d(m.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0.5

    def lmean(m):
        mf = m.float()[None, None]
        den = F.avg_pool2d(mf, kw, 1, kw // 2)[0, 0]
        return F.avg_pool2d(C[None] * mf, kw, 1, kw // 2)[0] / den.clamp(min=1e-6), den

    for i, ka in enumerate(order):
        A = small(obj[ka]["vis"])
        if not bool(A.any()):
            continue
        ma, da = lmean(~dil(~A, 2))
        for kb in order[i + 1:]:
            B = small(obj[kb]["vis"])
            bandm = B & dil(A, rb)
            if not bool(bandm.any()):
                continue
            mb, db = lmean(B & ~dil(A, rb))
            mv = bandm & (da > 0.05) & (db > 0.05) & ((C - ma).abs().mean(0) < 0.5 * (C - mb).abs().mean(0))
            if not bool(mv.any()):
                continue
            full = np.asarray(Image.fromarray(mv.cpu().numpy().astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
            full &= obj[kb]["vis"]
            obj[kb]["vis"] = obj[kb]["vis"] & ~full
            obj[ka]["vis"] = obj[ka]["vis"] | full
    return order, taken


# ---------------------------------------------------------------------------------------------- Stage 4: Reference Depth + Bounded DAV2 Relief + Contact Protection
def plane_complete(z_known: torch.Tensor, known: torch.Tensor, unknown: torch.Tensor, f: float, cx: float, cy: float,
                   W: float, H: float, gvec, ring_frac: float = 0.15, walls: bool = True, seed: int = 0):
    """L6 P3: gravity-aware completion of background depth behind removed objects.
    * Floor: one plane whose normal IS gravity (GeoCalib), offset by 1-point RANSAC on a smoothed copy of the depth.
    * Walls / fences: on any vertical surface a vertical image line has (almost) ONE depth, so the hole takes the
      depth of the vertical surface directly above it, column by column (only when the cells above the hole really
      are vertical surfaces). A harmonic fill instead blends far fence (top) into near floor (bottom), giving every
      slat a depth ramp along its length -> the slat tilts/bends when the view turns.
    * Visible surface = the NEARER of wall and floor (true corner where the floor meets the wall).
    Returns (z_fill [nan where not filled], weight [0..1], log)."""
    from scipy.ndimage import distance_transform_edt as _edt
    n_r, n_c = z_known.shape
    dev_ = z_known.device
    log = {"used": False}
    out = torch.full_like(z_known, float("nan"))
    wgt = torch.zeros_like(z_known)
    unk_np = unknown.cpu().numpy()
    kn_np = known.cpu().numpy()
    if unk_np.sum() < 20 or kn_np.sum() < 200:
        return out, wgt, log
    sig = max(1.5, 0.01 * max(n_r, n_c))
    kf = known.float()
    lz_s = gblur(torch.log(z_known.clamp(min=1e-3)) * kf, sig) / gblur(kf, sig).clamp(min=1e-4)
    zs = torch.exp(lz_s).cpu().numpy().astype(np.float64)
    jj_g, ii_g = np.meshgrid(np.arange(n_c), np.arange(n_r))
    Rx = ((jj_g + 0.5) * W / n_c - cx) / f
    Ry = ((ii_g + 0.5) * H / n_r - cy) / f
    Pall = np.stack([Rx * zs, Ry * zs, zs], -1)
    g = np.asarray(gvec if gvec is not None else [0.0, 1.0, 0.0], float)
    g = g / max(1e-9, np.linalg.norm(g))
    dist = _edt(~unk_np)
    ring = kn_np & (dist <= ring_frac * max(n_r, n_c))
    if ring.sum() < 200:
        return out, wgt, log
    # --- floor plane (normal = gravity) ---
    Pr = Pall[ring]
    proj = Pr @ g
    rng = np.random.default_rng(seed)
    best_d, best_n = None, -1
    for k0 in rng.choice(len(Pr), min(400, len(Pr)), replace=False):
        cnt = int((np.abs(proj - proj[k0]) / Pr[:, 2] < 0.02).sum())
        if cnt > best_n:
            best_d, best_n = float(proj[k0]), cnt
    zF = np.full((n_r, n_c), np.nan)
    floor_cells = np.zeros((n_r, n_c), bool)
    if best_n >= max(120, 0.08 * len(Pr)):
        inl = np.abs(proj - best_d) / Pr[:, 2] < 0.02
        d_f = float(np.median(proj[inl]))
        floor_cells = kn_np & (np.abs(Pall @ g - d_f) / np.maximum(zs, 1e-3) < 0.02)
        ind = torch.from_numpy((floor_cells & ring).astype(np.float32)).to(dev_)
        memb = harmonic_fill(ind, torch.from_numpy(ring).to(dev_)).cpu().numpy()
        denom = g[0] * Rx + g[1] * Ry + g[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = d_f / denom
        zr = zs[ring]
        ok = unk_np & (memb > 0.2) & np.isfinite(t) & (t > 0.5 * np.percentile(zr, 1)) & (t < 3.0 * np.percentile(zr, 99))
        zF[ok] = t[ok]
        log["floor"] = {"d": round(d_f, 3), "n_in": int(inl.sum()), "ring_frac": round(float(inl.mean()), 3)}
    # --- vertical surfaces, column extrusion ---
    zWl = np.full((n_r, n_c), np.nan)
    if walls:
        # gate: above the hole the surface must be vertical-ish = its depth stays nearly constant going UP the
        # column (fence, wall, trunk). Foliage with sky gaps or a floor/ceiling changes depth along the column.
        src = kn_np & ~floor_cells
        lzs_all = np.log(np.maximum(zs, 1e-3))
        above = np.zeros_like(unk_np)
        above[:-1] = unk_np[1:] & ~unk_np[:-1]
        L_up = int(max(4, 0.10 * n_r))
        good, tot = 0, 0
        for (r_, c_) in zip(*np.nonzero(above)):
            col = src[max(0, r_ - L_up):r_ + 1, c_]
            if col.sum() < 0.5 * L_up:
                continue
            v = lzs_all[max(0, r_ - L_up):r_ + 1, c_][col]
            tot += 1
            good += int((np.percentile(v, 90) - np.percentile(v, 10)) < 0.08)
        vfrac = good / max(1, tot)
        log["wall_vertical_frac"] = round(vfrac, 3)
        log["wall_cols"] = tot
        if vfrac >= 0.5:
            lzs = np.log(np.maximum(zs, 1e-3))
            # forward-fill each column top->bottom from the last vertical-surface cell (fall back: bottom->top)
            val = np.where(src, lzs, np.nan)
            ff = val.copy()
            for r in range(1, n_r):
                m = np.isnan(ff[r]) & unk_np[r]
                ff[r, m] = ff[r - 1, m]
            zc = np.where(unk_np, ff, np.nan)  # no bottom-up fill: nothing above = no wall evidence
            # light horizontal smoothing inside the hole only (removes slat/gap flicker between columns)
            okc = np.isfinite(zc)
            if okc.any():
                num = ndimage.gaussian_filter1d(np.where(okc, zc, 0.0), max(1.0, 0.004 * n_c), axis=1)
                den = ndimage.gaussian_filter1d(okc.astype(float), max(1.0, 0.004 * n_c), axis=1)
                zc = np.where(okc, num / np.maximum(den, 1e-6), np.nan)
                zWl = np.exp(zc)
    # --- horizontal structures (benches, railings, kerbs): a row run that is bounded on BOTH sides by the same
    #     depth continues straight behind the object ---
    lzk = np.where(kn_np, np.log(np.maximum(zs, 1e-3)), np.nan)
    zRow = np.full((n_r, n_c), np.nan)
    for r_ in range(n_r):
        u = unk_np[r_]
        if not u.any():
            continue
        e = np.diff(np.concatenate([[0], u.astype(np.int8), [0]]))
        for a0, a1 in zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]):
            if a0 == 0 or a1 >= n_c:
                continue
            zl, zr_ = lzk[r_, a0 - 1], lzk[r_, a1]
            if np.isfinite(zl) and np.isfinite(zr_) and abs(zl - zr_) < 0.10:
                zRow[r_, a0:a1] = np.exp(np.linspace(zl, zr_, a1 - a0 + 2)[1:-1])
    # --- short extension of whatever borders the hole (the background just behind an outline) ---
    dd, (ri, ci) = _edt(unk_np, return_indices=True)
    zExt = np.where(unk_np & (dd <= max(2.0, 0.025 * max(n_r, n_c))), zs[ri, ci], np.nan)
    stack = np.stack([zF, zWl, zRow, zExt], 0)
    with np.errstate(all="ignore"):
        z = np.nanmin(np.where(np.isfinite(stack), stack, np.nan), 0)
    log["src_frac"] = {k: round(float((np.isfinite(v) & unk_np).sum() / max(1, unk_np.sum())), 3) for k, v in (("floor", zF), ("wall", zWl), ("row", zRow), ("ext", zExt))}
    filled = np.isfinite(z) & unk_np
    if not filled.any():
        return out, wgt, log
    out = torch.from_numpy(np.where(filled, z, np.nan)).to(dev_).float()
    wgt = torch.from_numpy(filled.astype(np.float32)).to(dev_)
    log["used"] = True
    log["filled_frac"] = round(float(filled.sum() / max(1, unk_np.sum())), 3)
    return out, wgt, log


def build_clean_reference_depths(
    zw: torch.Tensor,
    disp_dav2: torch.Tensor | None,
    obj: dict,
    order: list[str],
    taken: np.ndarray,
    style: str,
    no_exif: bool,
    f: float,
    w: int,
    h: int,
    n: int,
    stat: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Build curtain-free inverse-depth background target D_bg and per-object reference depth D_obj[k]
    fusing SHARP's metric distance with Depth Anything V2 Large's bounded anatomical 3D relief."""
    r_edge = max(3, round(0.005 * n))
    taken_g = gridm(taken, n)
    taken_dil = F.max_pool2d(taken_g.float()[None, None], 2 * r_edge + 1, 1, r_edge)[0, 0] > 0.5
    Mbg = ~taken_dil
    if int(Mbg.sum()) < 50:
        Mbg = ~taken_g

    inv_zw = 1.0 / zw.clamp(min=0.05)
    inv_bg = harmonic_fill(inv_zw, Mbg)
    z_bg_ref = (1.0 / inv_bg.clamp(min=1e-4)).clamp(min=0.05, max=zw.max() * 1.5)
    vis_bg_g = ~taken_g
    z_bg_ref = torch.where(vis_bg_g, torch.maximum(z_bg_ref, zw), z_bg_ref)

    # 12/11 fix: web-downloaded REAL photos have no EXIF too; they were getting the anime DAv2 relief (0.75)
    is_art = (style == "illustration") or (no_exif and os.environ.get("L8_ARTEXIF", "0") == "1")
    D_obj: dict[str, torch.Tensor] = {}

    for k in order:
        d = obj[k]
        Ma = gridm(d["amodal"], n)
        Vg = gridm(d["vis"], n)
        core_g = -F.max_pool2d(-Vg.float()[None, None], 2 * r_edge + 1, 1, r_edge)[0, 0] > 0.5
        if int(core_g.sum()) < 30:
            core_g = Vg
        inv_k = harmonic_fill(inv_zw, core_g)
        zk = (1.0 / inv_k.clamp(min=1e-4)).clamp(min=0.05, max=zw.max() * 1.5)

        ost = stat["objects"].setdefault(k, {})
        shape_kind = str(d["o"].get("shape") or "rigid").lower()
        is_organic = shape_kind == "organic" or bool(d.get("heads"))
        ost["shape"] = shape_kind

        # Bounded per-object Depth Anything V2 relief fusion!
        # Preserves DAV2's crisp glasses/nose/cheek/camera/hair ordering while strictly bounding
        # front-to-back depth span via tanh(u) * (0.26 * width_m) so shoulders NEVER stretch 60 cm from heads!
        if disp_dav2 is not None and is_organic and int(core_g.sum()) >= 50:
            ys_c, xs_c = torch.nonzero(core_g, as_tuple=True)
            span_x_px = float((xs_c.max() - xs_c.min() + 1).item()) * (w / n)
            span_y_px = float((ys_c.max() - ys_c.min() + 1).item()) * (h / n)
            z_med = float(zk[core_g].median())
            width_m = max(0.05, min(span_x_px, span_y_px) / f * z_med)

            # Smoothly extend DAV2 inside hidden underlap from core_g
            d_core = disp_dav2[core_g]
            d_med = float(d_core.median())
            d_iqr = max(1e-4, float(d_core.quantile(0.75) - d_core.quantile(0.25)))
            d_ext = harmonic_fill(disp_dav2, core_g)
            u_dav = (d_ext - d_med) / d_iqr
            # Bounded anatomical depth relief: +/- 0.28 * object_width_m
            z_dav_obj = (z_med - (0.28 * width_m) * torch.tanh(0.65 * u_dav)).clamp(min=0.3 * z_med, max=1.8 * z_med)

            # Weight: strong (0.75) on illustrations/EXIF-less art where SHARP flattens faces; mild (0.20) on real photos
            w_dav = float(os.environ.get("L8_DAV2_ART", "0.75")) if is_art else float(os.environ.get("L8_DAV2_PHOTO", "0"))
            zk_fused = (1.0 - w_dav) * zk + w_dav * z_dav_obj
            zk = torch.where(Ma, zk_fused, zk)
            ost["dav2_weight"] = w_dav
            ost["width_m"] = round(width_m, 3)
        else:
            ost["dav2_weight"] = 0.0

        # L6 rule 2b: head-shaped depth. A head seen from the front is rounded: from the nearest point to its
        # silhouette it recedes ~0.6x its width (nose tip -> ear plane ~10 cm on a 15 cm-wide head; anime heads
        # are drawn with the same proportion). If the reference depth inside a head is flatter than 0.45x its
        # width, an ellipsoidal cap is laid under it, keeping the fine (DAV2/SHARP) detail and its mean depth.
        head_g = torch.zeros((n, n), dtype=torch.bool, device=zk.device)
        hlog = []
        for hm in d.get("heads", []) or []:
            Hg = gridm(hm, n) & Ma
            if int(Hg.sum()) < 20:
                continue
            ys_h, xs_h = torch.nonzero(Hg, as_tuple=True)
            cyh, cxh = ys_h.float().mean(), xs_h.float().mean()
            ry = max(2.0, float(ys_h.max() - ys_h.min() + 1) / 2.0)
            rx = max(2.0, float(xs_h.max() - xs_h.min() + 1) / 2.0)
            z_h = float(zk[Hg].median())
            W_h = (2.0 * rx * (w / n)) / f * z_h
            cur = float(zk[Hg].quantile(0.90) - zk[Hg].quantile(0.05))
            rec = {"width_m": round(W_h, 3), "depth_before_m": round(cur, 3), "ratio_before": round(cur / max(1e-4, W_h), 2)}
            # the symmetric cap made 3/4-turned anime faces slide under their hair -> OFF (L5 depth kept)
            if HEAD_DOME and cur < 0.45 * W_h:
                yy = torch.arange(n, device=zk.device).float()[:, None]
                xx = torch.arange(n, device=zk.device).float()[None, :]
                rho2 = (((xx - cxh) / rx) ** 2 + ((yy - cyh) / ry) ** 2).clamp(max=1.0)
                dome = (0.60 * W_h) * (1.0 - torch.sqrt(1.0 - rho2))
                fine = (zk - gblur(zk, max(1.0, 0.25 * rx))).clamp(-0.12 * W_h, 0.12 * W_h)
                z_head = dome + fine
                z_head = z_head + (z_h - float(z_head[Hg].median()))
                wgt = gblur(Hg.float(), max(1.0, 0.08 * rx)).clamp(0.0, 1.0) * Hg.float()
                wgt = torch.maximum(wgt, (-F.max_pool2d(-Hg.float()[None, None], 3, 1, 1)[0, 0]))
                zk = torch.where(Ma, (1.0 - wgt) * zk + wgt * z_head, zk)
                rec["depth_after_m"] = round(float(zk[Hg].quantile(0.90) - zk[Hg].quantile(0.05)), 3)
            head_g |= Hg
            hlog.append(rec)
        if hlog:
            ost["heads"] = hlog
        d["_head_g"] = head_g if HEAD_DOME else torch.zeros_like(head_g)

        D_obj[k] = zk

    # VLM Side-by-Side Depth Consistency: if VLM explicitly judged two separate ORGANIC foreground subjects
    # (e.g. two people/characters/animals) as standing/sitting side-by-side ("beside") at nearly the same
    # distance, compress exaggerated >10% depth gaps smoothly toward their geometric mean (~8.5% gap) while
    # preserving front-to-back occlusion order! Never compress rigid barriers/walls into statues/rocks.
    seen_pairs: set[tuple[str, str]] = set()
    for ka in order:
        kb = obj[ka].get("beside")
        if not kb or kb not in D_obj or kb == ka:
            continue
        sh_a = str(obj[ka]["o"].get("shape") or "").lower()
        sh_b = str(obj[kb]["o"].get("shape") or "").lower()
        if not (sh_a == "organic" and sh_b == "organic"):
            continue
        pair = tuple(sorted((ka, kb)))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        ia, ib = order.index(ka), order.index(kb)
        k_front, k_back = (ka, kb) if ia < ib else (kb, ka)
        vf = gridm(obj[k_front]["vis"], n)
        vb = gridm(obj[k_back]["vis"], n)
        zf = float(D_obj[k_front][vf].median())
        zb = float(D_obj[k_back][vb].median())
        log_gap = float(np.log(max(1e-4, zb) / max(1e-4, zf)))
        if log_gap > 0.10:
            z_mid = float(np.sqrt(max(1e-4, zf * zb)))
            target_half = 0.042  # total separation ~8.8% (e.g. ~16 cm at 1.8m instead of 47 cm)
            zf_new = z_mid * float(np.exp(-target_half))
            zb_new = z_mid * float(np.exp(+target_half))
            D_obj[k_front] = D_obj[k_front] * (zf_new / max(1e-4, zf))
            D_obj[k_back] = D_obj[k_back] * (zb_new / max(1e-4, zb))
            obj[k_front]["dist"] = zf_new
            obj[k_back]["dist"] = zb_new
            stat.setdefault("beside_compressed", []).append([k_front, k_back, round(zf, 3), round(zb, 3), round(zf_new, 3), round(zb_new, 3)])
            print(f"beside depth compressed: {k_front} ({zf:.2f}->{zf_new:.2f}m) & {k_back} ({zb:.2f}->{zb_new:.2f}m)", flush=True)

    # Contact / Support Lock: align contacting objects along shared seam
    for k in order:
        sup = obj[k].get("supported_by")
        if not sup or sup not in D_obj:
            continue
        Ma = gridm(obj[k]["amodal"], n)
        Mb = gridm(obj[sup]["amodal"], n)
        seam_a = Ma & (F.max_pool2d(Mb.float()[None, None], 9, 1, 4)[0, 0] > 0.5)
        seam_b = Mb & (F.max_pool2d(Ma.float()[None, None], 9, 1, 4)[0, 0] > 0.5)
        if int(seam_a.sum()) >= 15 and int(seam_b.sum()) >= 15:
            za_s = float(D_obj[k][seam_a].median())
            zb_s = float(D_obj[sup][seam_b].median())
            ratio = zb_s / max(1e-4, za_s)
            if 0.70 <= ratio <= 1.40:
                D_obj[k] = D_obj[k] * ratio
                stat["objects"][k]["contact_lock"] = [sup, round(ratio, 3)]

    return z_bg_ref, D_obj


def lift_aligned(model, img: np.ndarray, f: float, cx: float, cy: float, depth_target: torch.Tensor, valid_mask: torch.Tensor | None = None, exact_blend: float = 0.0, blend_map: torch.Tensor | None = None) -> Gaussians3D:
    """Run SHARP aligned via DepthAlignment to `depth_target`. If `exact_blend > 0`, gently pull Gaussians
    toward `depth_target` along camera rays (0 deg unchanged) so detailed DAV2 relief survives UNet smoothing."""
    s2 = types.SimpleNamespace(left=img, f_px=f, cx0=cx, cy0=cy)
    cfg = types.SimpleNamespace(amp=None)
    tgt = F.interpolate(depth_target[None, None].float(), size=(core.INTERNAL, core.INTERNAL), mode="bilinear", align_corners=False)
    g, _ = predict_with_depth(model, s2, cfg, depth=tgt)
    z1, n = zgrid(g)
    m = valid_mask if (valid_mask is not None and int(valid_mask.sum()) > 30) else torch.ones((n, n), dtype=torch.bool, device=z1.device)
    ref_n = F.interpolate(depth_target[None, None].float(), size=(n, n), mode="bilinear", align_corners=False)[0, 0]
    s_res = float(torch.median(ref_n[m] / z1[m].clamp(min=1e-6)))
    if 0.5 < s_res < 2.0 and abs(s_res - 1.0) > 0.005:
        g = scale_g(g, s_res)
        z1, _ = zgrid(g)
    if exact_blend > 0.0 or blend_map is not None:
        hw = n * n
        cell = torch.arange(g.mean_vectors.shape[1], device="cuda") % hw
        ratio_map = (ref_n / z1.clamp(min=1e-4)).clamp(0.75, 1.35)
        eb = torch.full((n, n), float(exact_blend), device=z1.device)
        if blend_map is not None:
            bm = F.interpolate(blend_map[None, None].float(), size=(n, n), mode="bilinear", align_corners=False)[0, 0]
            eb = torch.maximum(eb, bm.clamp(0.0, 1.0))
        s_pix = (1.0 - eb) + eb * ratio_map
        g = scale_g(g, s_pix.flatten()[cell])
    return g


# ---------------------------------------------------------------------------------------------- Stage 5: Seam-Protected Edge Cleanup + Ray-Spike Taming
def bg_like_edge(img: np.ndarray, M: torch.Tensor, Mout: torch.Tensor, n: int, band: int = 2, win: int = 11) -> torch.Tensor:
    t = torch.from_numpy(img.astype(np.float32) / 255.0).cuda().permute(2, 0, 1)[None]
    C = F.interpolate(t, size=(n, n), mode="area")[0]
    inner = -F.max_pool2d(-M[None, None].float(), 2 * band + 1, 1, band)[0, 0] > 0.5

    def lmean(m):
        mf = m.float()[None, None]
        den = F.avg_pool2d(mf, win, 1, win // 2)[0, 0]
        return F.avg_pool2d(C[None] * mf, win, 1, win // 2)[0] / den.clamp(min=1e-6), den

    mo, do = lmean(inner)
    mb, db = lmean(Mout)
    return M & ~inner & (do > 0.05) & (db > 0.05) & ((C - mb).abs().mean(0) < 0.45 * (C - mo).abs().mean(0))


def keep_object_l3(g: Gaussians3D, Ma: torch.Tensor, protect_seam: torch.Tensor, f: float, w: int, stat: dict) -> Gaussians3D:
    """Extract clean object Gaussians while STRICTLY PROTECTING inter-object contact seams (`protect_seam`)
    so rotating ±8° NEVER opens cracks between touching objects."""
    z1, n = zgrid(g)
    hw = n * n
    z = g.mean_vectors[0, :, 2]
    cell = torch.arange(len(z), device="cuda") % hw
    lay2 = torch.arange(len(z), device="cuda") >= hw

    inner4 = -F.max_pool2d(-Ma.float()[None, None], 9, 1, 4)[0, 0] > 0.5
    ref_in = torch.where(inner4, z1, torch.zeros_like(z1))
    ref_max = F.max_pool2d(ref_in[None, None], 13, 1, 6)[0, 0]
    ref_min = -F.max_pool2d(-torch.where(inner4, z1, torch.full_like(z1, 1e6))[None, None], 13, 1, 6)[0, 0]
    # Never prune curtain on inter-object contact seams!
    curtain = Ma & ~inner4 & ~protect_seam & (ref_max > 0) & ((z1 > 1.07 * ref_max) | (z1 < 0.86 * ref_min))
    if os.environ.get("L8_CURTAIN", "1") == "0":
        curtain = torch.zeros_like(curtain)

    z_core = z1[inner4] if int(inner4.sum()) > 30 else z1[Ma]
    z_lo, z_hi = float(z_core.quantile(0.02)) * 0.65, float(z_core.quantile(0.98)) * 1.45
    outlier = (z < z_lo) | (z > z_hi)

    ok = Ma.flatten()[cell] & ~curtain.flatten()[cell] & ~outlier
    ok &= ~lay2 | (z <= 1.035 * z1.flatten()[cell])
    gk = lf.subset(g, torch.nonzero(ok)[:, 0])
    if os.environ.get("L8_SIL", "1") == "1" and gk.mean_vectors.shape[1] > 0:
        # SIL (L8): an object layer may only draw inside its own silhouette.  Cell selection keeps splats by the
        # pixel they came from, but a rim splat's centre can sit off that pixel ray (example: pillar/cat bottom
        # splats project onto the floor as dark blots, visible even at 0 deg).  Drop splats whose centre projects
        # outside the mask dilated by 2 cells.
        p = gk.mean_vectors[0]
        zp = p[:, 2].clamp(min=1e-6)
        lo_a, hi_a, lo_b, hi_b = _RAYS["box"]
        cf = (p[:, 0] / zp - lo_a) / (hi_a - lo_a) * n
        rf = (p[:, 1] / zp - lo_b) / (hi_b - lo_b) * n
        Md = F.max_pool2d(Ma.float()[None, None], 5, 1, 2)[0, 0] > 0.5
        inb = (cf >= 0) & (cf < n) & (rf >= 0) & (rf < n)
        ins = torch.zeros_like(inb)
        ins[inb] = Md[rf[inb].long(), cf[inb].long()]
        stat["sil_dropped_%"] = round(100.0 * float((~ins).float().mean()), 2)
        gk = lf.subset(gk, torch.nonzero(ins)[:, 0])
    stat["curtain_pruned"] = int(curtain.sum())
    stat["kept_pts"] = int(gk.mean_vectors.shape[1])

    if RAY_TAME > 0 and gk.mean_vectors.shape[1] > 0:
        p = gk.mean_vectors[0]
        zp = p[:, 2].clamp(min=1e-6)
        lo_a, hi_a, lo_b, hi_b = _RAYS["box"]
        ci = ((p[:, 0] / zp - lo_a) / (hi_a - lo_a) * n).long().clamp(0, n - 1)
        ri = ((p[:, 1] / zp - lo_b) / (hi_b - lo_b) * n).long().clamp(0, n - 1)
        inner5 = -F.max_pool2d(-Ma.float()[None, None], 11, 1, 5)[0, 0] > 0.5
        rim = (~inner5)[ri, ci]
        if bool(rim.any()):
            r_dir = p / p.norm(dim=1, keepdim=True).clamp(min=1e-9)
            Rm = FC.quat_to_rotmat(gk.quaternions[0].float())
            cos_r = (Rm * r_dir[:, :, None]).sum(dim=1).abs()
            cell_fp = zp * (w / n) / f
            cap = torch.where(cos_r > 0.45, (RAY_TAME * cell_fp)[:, None], (2.2 * cell_fp)[:, None])
            sv = gk.singular_values[0]
            sv2 = torch.where(rim[:, None], torch.minimum(sv, cap), sv)
            stat["ray_tamed_%"] = round(100.0 * float(((rim[:, None]) & (sv > cap)).any(1).float().mean()), 2)
            gk = Gaussians3D(gk.mean_vectors, sv2[None], gk.quaternions, gk.colors, gk.opacities)
    if os.environ.get("L8_M6", "0") == "1" and gk.mean_vectors.shape[1] > 0:
        # M6 (L8): inside ONE object layer, rim splats sit at the object's own surface depth. SHARP puts silhouette
        # splats between the object and whatever was behind it on the canvas; turned +-8 deg they stretch into a fringe.
        # Moved along their ray (0 deg unchanged) into [0.98 x local min, 1.02 x local max] of the object's inner depth.
        # Only this layer's splats are touched, so the background can never be pulled forward (the 12/09 failure).
        p = gk.mean_vectors[0]
        zp = p[:, 2].clamp(min=1e-6)
        lo_a, hi_a, lo_b, hi_b = _RAYS["box"]
        ci = ((p[:, 0] / zp - lo_a) / (hi_a - lo_a) * n).long().clamp(0, n - 1)
        ri = ((p[:, 1] / zp - lo_b) / (hi_b - lo_b) * n).long().clamp(0, n - 1)
        inner5 = -F.max_pool2d(-Ma.float()[None, None], 11, 1, 5)[0, 0] > 0.5
        rim = (~inner5)[ri, ci]
        zmx = ref_max[ri, ci]
        zmn = ref_min[ri, ci]
        okr = rim & (zmx > 0) & (zmn < 1e5)
        tgt = torch.minimum(torch.maximum(zp, 0.98 * zmn), 1.02 * zmx)
        fac = torch.where(okr, tgt / zp, torch.ones_like(zp))
        stat["m6_snapped_%"] = round(100.0 * float((fac != 1.0).float().mean()), 2)
        gk = scale_g(gk, fac)
    return gk


def pc_verify_and_diag(sc: Gaussians3D, lab: torch.Tensor, P: np.ndarray, f: float, w: int, h: int, out_jpg: Path) -> dict:
    from sharp.utils.color_space import linearRGB2sRGB
    xyz = sc.mean_vectors[0].float()
    op = sc.opacities[0].float().reshape(-1)
    idx = torch.nonzero((op >= 0.25) & torch.isfinite(xyz).all(1) & (xyz[:, 2] > 0))[:, 0]
    if len(idx) > 250000:
        idx = idx[torch.randperm(len(idx), generator=torch.Generator(device=idx.device).manual_seed(0), device=idx.device)[:250000]]
    pts = xyz[idx].cpu().numpy()
    rgb = (linearRGB2sRGB(sc.colors[0][idx].float().clamp(0, 1)) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()
    lb = lab[idx].cpu().numpy()

    bg_in, bg_out = pts[lb == 0], pts[lb == 2]
    diag: dict = {"pts_checked": int(len(pts))}
    if len(bg_in) > 100 and len(bg_out) > 100:
        diag["bg_in_z_med"] = round(float(np.median(bg_in[:, 2])), 3)
        diag["bg_out_z_med"] = round(float(np.median(bg_out[:, 2])), 3)
        diag["out_over_in_z"] = round(float(np.median(bg_out[:, 2]) / max(1e-4, np.median(bg_in[:, 2]))), 3)

    W2 = 480
    H2 = max(240, int(W2 * h / w))
    s = W2 / w
    LC = np.array([[150, 160, 175], [60, 140, 255], [40, 210, 130], [255, 165, 30]], np.uint8)
    tiles = []
    for title, yaw, pitch, mode in (
        ("RGB -45", -45.0, 0.0, "rgb"),
        ("RGB +45", 45.0, 0.0, "rgb"),
        ("LAY +45", 45.0, 0.0, "lab"),
        ("TOP XZ", 0.0, 75.0, "lab"),
    ):
        ty, tp = np.radians(yaw), np.radians(pitch)
        Ry = np.array([[np.cos(ty), 0, np.sin(ty)], [0, 1, 0], [-np.sin(ty), 0, np.cos(ty)]], np.float32)
        Rx = np.array([[1, 0, 0], [0, np.cos(tp), -np.sin(tp)], [0, np.sin(tp), np.cos(tp)]], np.float32)
        q = (pts - P[:3].astype(np.float32)) @ (Rx @ Ry).T + P[:3].astype(np.float32)
        f_use = f * s * (0.45 if pitch > 45 else 0.85)
        z = q[:, 2]
        m_v = z > 1e-3
        u = f_use * q[:, 0] / np.where(m_v, z, 1.0) + W2 / 2
        vv = f_use * q[:, 1] / np.where(m_v, z, 1.0) + H2 / 2
        m_v &= (u >= 0) & (u < W2 - 1) & (vv >= 0) & (vv < H2 - 1)
        ii = np.nonzero(m_v)[0]
        ii = ii[np.argsort(-z[ii])]
        canvas = np.full((H2, W2, 3), 16, np.uint8)
        col = rgb if mode == "rgb" else LC[np.minimum(lb, 3)]
        ui, vi = u[ii].astype(int), vv[ii].astype(int)
        for dy in (0, 1):
            for dx in (0, 1):
                canvas[vi + dy, ui + dx] = col[ii]
        im = Image.fromarray(canvas)
        ImageDraw.Draw(im).text((8, 6), title, fill=(255, 80, 80))
        tiles.append(im)
    sheet = Image.new("RGB", (W2 * len(tiles), H2))
    for idx_t, im in enumerate(tiles):
        sheet.paste(im, (idx_t * W2, 0))
    sheet.save(out_jpg, quality=88)
    return diag


def save_points(g: Gaussians3D, lab: torch.Tensor, path: Path, n_max: int = PC_N, min_op: float = 0.25) -> None:
    from sharp.utils.color_space import linearRGB2sRGB
    xyz = g.mean_vectors[0].float()
    op = g.opacities[0].float().reshape(-1)
    idx = torch.nonzero((op >= min_op) & torch.isfinite(xyz).all(1) & (xyz[:, 2] > 0))[:, 0]
    if len(idx) > n_max:
        idx = idx[torch.randperm(len(idx), generator=torch.Generator(device=idx.device).manual_seed(0), device=idx.device)[:n_max]]
    rgb = (linearRGB2sRGB(g.colors[0][idx].float().clamp(0, 1)) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()
    lb = lab.to(idx.device)[idx].cpu().numpy().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(np.uint32(len(idx)).tobytes())
        fh.write(xyz[idx].cpu().numpy().astype(np.float16).tobytes())
        fh.write(rgb.tobytes())
        fh.write(lb.tobytes())



def _proj_major(g: Gaussians3D, E: torch.Tensor, fpx: float) -> torch.Tensor:
    """Per-Gaussian screen-space major axis (pixels) under extrinsic E (world->camera) and focal fpx."""
    p = g.mean_vectors[0].float()
    Rw = FC.quat_to_rotmat(g.quaternions[0].float())
    sv = g.singular_values[0].float()
    Rc, tc = E[:3, :3].float(), E[:3, 3].float()
    pc = p @ Rc.T + tc
    z = pc[:, 2].clamp(min=1e-4)
    A = Rc[None] @ Rw  # world axes in camera frame, columns scaled by sv
    A = A * sv[:, None, :]
    J = torch.zeros(len(p), 2, 3, device=p.device)
    J[:, 0, 0] = fpx / z
    J[:, 1, 1] = fpx / z
    J[:, 0, 2] = -fpx * pc[:, 0] / z ** 2
    J[:, 1, 2] = -fpx * pc[:, 1] / z ** 2
    M = J @ A  # 2x3
    S2 = M @ M.transpose(1, 2)
    tr, det = S2[:, 0, 0] + S2[:, 1, 1], S2[:, 0, 0] * S2[:, 1, 1] - S2[:, 0, 1] ** 2
    lam = tr / 2 + torch.sqrt((tr ** 2 / 4 - det).clamp(min=0))
    return torch.sqrt(lam.clamp(min=0))



ST_ELONG = float(os.environ.get("ST_ELONG", "2.0"))
ST_NB = int(os.environ.get("ST_NB", "24"))
ST_BAR = float(os.environ.get("ST_BAR", "0.6"))
ST_MAXRMS = float(os.environ.get("ST_MAXRMS", "8.0"))

@torch.no_grad()
def _straighten(p, op, info, name):
    z = p[:, 2].clamp(min=1e-6)
    a, b = p[:, 0] / z, p[:, 1] / z
    w8 = op > 0.3
    X = torch.stack([a[w8], b[w8]], 1)
    mu = X.mean(0)
    C = torch.cov((X - mu).T)
    ev, evec = torch.linalg.eigh(C)
    ratio = float((ev[1] / ev[0].clamp(min=1e-12)).sqrt())
    if ratio < ST_ELONG:
        info[name] = {"elong": round(ratio, 2), "applied": False}
        return None
    e1 = evec[:, 1]
    s = (torch.stack([a, b], 1) - mu) @ e1
    lz = 1.0 / z  # a straight 3D line has inverse depth affine along its image line
    sw = s[w8]
    lo, hi = torch.quantile(sw, 0.01), torch.quantile(sw, 0.99)
    edges = torch.linspace(float(lo), float(hi), ST_NB + 1, device=p.device)
    bi = torch.bucketize(s, edges[1:-1])
    cen, med, cnt = [], [], []
    for k in range(ST_NB):
        mk = w8 & (bi == k)
        n = int(mk.sum())
        if n < 30:
            continue
        cen.append(float((edges[k] + edges[k + 1]) / 2))
        med.append(float(lz[mk].median()))
        cnt.append(n)
    if len(cen) < 6:
        info[name] = {"elong": round(ratio, 2), "applied": False, "why": "few slices"}
        return None
    cen, med = np.array(cen), np.array(med)
    # bar test: both long sides of the outline must be straight lines (pillar, pole, post, table edge), else the object
    # is a figure / cup / animal whose depth along its length is real shape, not noise
    t = (torch.stack([a, b], 1) - mu) @ evec[:, 0]
    lo_e, hi_e, sc_ = [], [], []
    for k in range(ST_NB):
        mk = w8 & (bi == k)
        if int(mk.sum()) < 30:
            continue
        tk = t[mk]
        lo_e.append(float(torch.quantile(tk, 0.03)))
        hi_e.append(float(torch.quantile(tk, 0.97)))
        sc_.append(float((edges[k] + edges[k + 1]) / 2))
    lo_e, hi_e, sc_ = np.array(lo_e), np.array(hi_e), np.array(sc_)
    L_ = float(hi - lo)
    def inl(y):
        c = np.polyfit(sc_, y, 1)
        r = np.abs(y - np.polyval(c, sc_))
        for _ in range(2):
            k = r < max(0.03 * L_, np.percentile(r, 70))
            c = np.polyfit(sc_[k], y[k], 1)
            r = np.abs(y - np.polyval(c, sc_))
        return float((r < 0.03 * L_).mean())
    bar = min(inl(lo_e), inl(hi_e))
    if bar < ST_BAR:
        info[name] = {"elong": round(ratio, 2), "bar": round(bar, 2), "applied": False}
        return None
    keep = np.ones(len(cen), bool)
    for _ in range(3):
        c1 = np.polyfit(cen[keep], med[keep], 1)
        r = med - np.polyval(c1, cen)
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
        keep = np.abs(r - np.median(r[keep])) < 3 * 1.4826 * mad + 0.002 * np.abs(med).mean()
    line = np.polyval(c1, cen)
    R = med / np.maximum(line, 1e-9)  # >1: slice sits nearer than the straight axis
    rms = 100 * float(np.sqrt(((R - 1) ** 2).mean()))
    info[name] = {"elong": round(ratio, 2), "bar": round(bar, 2), "bend_max_%": round(100 * float(np.abs(R - 1).max()), 2), "bend_rms_%": round(rms, 2)}
    if rms > ST_MAXRMS or (line <= 0).any():
        info[name]["applied"] = False
        return None
    info[name]["applied"] = True
    Rs = torch.from_numpy(np.interp(s.cpu().numpy(), cen, R)).to(p.device).float()
    return Rs  # z_new = z * med/line puts every slice median on the straight axis


@torch.no_grad()
def straight_axis(sc, segs, st):
    """12/12 v8: a rigid object whose outline is a straight bar (pillar, pole, post, trunk, table edge) is straight in
    3D. SHARP's inverse depth along its long axis wobbles a few %, which shows as a bend at +-16 deg. Each slice's
    median inverse depth along the axis is put on a robust straight line (cross-section, back layers, detail kept).
    Along camera rays only. Skipped for organic shapes, non-bar outlines and large 'bends' (real shape)."""
    if sc.mean_vectors.shape[1] != sum(c for _, c in segs):
        return sc
    shapes = {k: str((v.get("o", v) if isinstance(v, dict) else {}).get("shape") or "rigid").lower() for k, v in st.get("_shapes", {}).items()}
    m = sc.mean_vectors[0].clone()
    sv = sc.singular_values[0].clone()
    op = sc.opacities[0].reshape(-1)
    info, o = {}, 0
    for name, c in segs:
        sl = slice(o, o + c)
        o += c
        if name in ("bg", "pad", "rwi") or shapes.get(name, "rigid") != "rigid" or c < 500:
            continue
        # one object can hold disjoint pieces (a promoted occluder made of two posts): straighten each 2D component
        p_ = m[sl]
        z_ = p_[:, 2].clamp(min=1e-6)
        a_, b_ = p_[:, 0] / z_, p_[:, 1] / z_
        G = 96
        lo_a, hi_a = float(a_.min()), float(a_.max()) + 1e-6
        lo_b, hi_b = float(b_.min()), float(b_.max()) + 1e-6
        sp = max(hi_a - lo_a, hi_b - lo_b)
        ia = ((a_ - lo_a) / sp * G).long().clamp(0, G - 1)
        ib = ((b_ - lo_b) / sp * G).long().clamp(0, G - 1)
        occ = np.zeros((G, G), bool)
        good_ = (op[sl] > 0.3).cpu().numpy()
        occ[ib.cpu().numpy()[good_], ia.cpu().numpy()[good_]] = True
        labc, ncomp = ndimage.label(ndimage.binary_closing(occ, iterations=1))
        lab_g = torch.from_numpy(labc[ib.cpu().numpy(), ia.cpu().numpy()]).to(p_.device)
        base = torch.nonzero(torch.ones(c, dtype=torch.bool, device=p_.device))[:, 0] + sl.start
        for ci in range(1, ncomp + 1):
            sel = lab_g == ci
            if int(sel.sum()) < 500:
                continue
            idx = base[sel]
            nm = name if ncomp == 1 else f"{name}#{ci}"
            r = _straighten(m[idx], op[idx], info, nm)
            if r is not None:
                m[idx] = m[idx] * r[:, None]
                sv[idx] = sv[idx] * r[:, None]
    st["straight_axis"] = {k: v for k, v in info.items() if v.get("applied")}
    return Gaussians3D(m[None], sv[None], sc.quaternions, sc.colors, sc.opacities)


@torch.no_grad()
def rigid_plane(sc, segs, st, f, cx, cy, W, H):
    """12/11 v7: a rigid-amodal object's completed part (hidden by another layer at 0 deg, but its own front surface)
    takes its depth from a robust log-z plane fitted to the object's visible Gaussians, so the completion continues the
    visible surface (no V-crack where the two depth estimates meet). Only along camera rays; only if the plane fits the
    visible part (median |log residual| < 0.05)."""
    rig = set((st.get("rigid") or {}).keys())
    if not rig or sc.mean_vectors.shape[1] != sum(c for _, c in segs):
        return sc
    s0 = min(1.0, 1536 / max(W, H))
    Wb, Hb = round(W * s0), round(H * s0)
    K = core.intrinsics(f * s0, cx * s0, cy * s0)
    I4 = torch.eye(4, device="cuda")
    d0 = lf.render_full(sc, K, I4, Wb, Hb)[2].float().reshape(Hb, Wb)
    m = sc.mean_vectors[0].clone()
    sv = sc.singular_values[0].clone()
    op = sc.opacities[0].reshape(-1)
    info, o = {}, 0
    for name, c in segs:
        sl = slice(o, o + c)
        o += c
        if name not in rig:
            continue
        p = m[sl]
        z = p[:, 2].clamp(min=1e-6)
        a, b = p[:, 0] / z, p[:, 1] / z
        u = (a * f * s0 + cx * s0).long().clamp(0, Wb - 1)
        v = (b * f * s0 + cy * s0).long().clamp(0, Hb - 1)
        gs = Gaussians3D(p[None], sv[sl][None], sc.quaternions[0][sl][None], sc.colors[0][sl][None], op[sl][None])
        ds = lf.render_full(gs, K, I4, Wb, Hb)[2].float().reshape(Hb, Wb)
        hidden = (z > d0[v, u] * 1.03) & (z <= ds[v, u] * 1.03)
        vis = ~hidden & (op[sl] > 0.3)
        if vis.sum() < 200 or hidden.sum() < 50:
            continue
        A = torch.stack([torch.ones_like(a), a, b], 1)
        lz = torch.log(z)
        keep = vis.clone()
        for _ in range(3):
            cpl = torch.linalg.lstsq(A[keep], lz[keep][:, None]).solution[:, 0]
            r = lz - A @ cpl
            med = r[keep].median()
            mad = (r[keep] - med).abs().median() + 1e-6
            keep = vis & ((r - med).abs() < 2.5 * 1.4826 * mad)
        res = float((lz[vis] - A[vis] @ cpl).abs().median())
        info[name] = {"hidden": int(hidden.sum()), "res": round(res, 4), "applied": res < 0.05}
        if res >= 0.05:
            continue
        sc_ = torch.where(hidden, torch.exp(A @ cpl) / z, torch.ones_like(z))
        m[sl] = p * sc_[:, None]
        sv[sl] = sv[sl] * sc_[:, None]
    st["rigid_plane"] = info
    return Gaussians3D(m[None], sv[None], sc.quaternions, sc.colors, sc.opacities)


def render_warp_inpaint(sc: Gaussians3D, lab: torch.Tensor, Pc: np.ndarray, f: float, w: int, h: int, deg: float, st: dict, od: Path):
    """L6 P2 (Render -> find defects -> inpaint -> back-project), run once per extreme view (+-deg).
    1. stretch limit: a Gaussian whose screen footprint at the extreme view is > 2.5x its footprint at 0 deg is a
       smear (long axis hidden along the ray at 0 deg); its long axis is shortened so it is at most 2.5x. The 0 deg
       image barely changes (that axis is foreshortened there).
    2. render the extreme view; pixels that are now see-through (alpha < 0.9) are inpainted (LaMa, small slivers)
       and back-projected as small opaque splats at the depth of the FAR side of the gap (what the gap exposes is
       background), so the next render has real content there instead of a smear or a hole."""
    fpx = 1024 / max(w, h) * f
    W2, H2 = round(w * 1024 / max(w, h)), round(h * 1024 / max(w, h))
    K2 = core.intrinsics(fpx, W2 / 2, H2 / 2)
    E0 = X.P1.so.cam(Pc, 0.0)
    glass = lab == 3
    rec = {}
    with torch.no_grad():
        L0 = _proj_major(sc, E0, fpx).clamp(min=0.3)
        ratio = torch.ones_like(L0)
        for d in (-deg, deg):
            ratio = torch.maximum(ratio, _proj_major(sc, X.P1.so.cam(Pc, d), fpx) / L0)
        lim = (ratio > 2.5) & ~glass
        rec["stretch_capped_%"] = round(100.0 * float(lim.float().mean()), 3)
        if bool(lim.any()):
            sv = sc.singular_values[0].clone()
            k_ax = sv.argmax(1)
            fac = torch.where(lim, 2.5 / ratio, torch.ones_like(ratio))
            sv[torch.arange(len(sv), device=sv.device), k_ax] *= fac
            sc = Gaussians3D(sc.mean_vectors, sv[None], sc.quaternions, sc.colors, sc.opacities)
        new_parts = []
        for d in (-deg, deg):
            E = X.P1.so.cam(Pc, d)
            col, al, dep = X.P1.lf.render_full(sc, K2, E, W2, H2)
            hole = (al < 0.9).cpu().numpy()
            hole = ndimage.binary_opening(hole, iterations=1)
            frac = float(hole.mean())
            rec[f"hole_{d:+.0f}_%"] = round(100.0 * frac, 3)
            if frac < 0.0005 or frac > 0.25:
                continue
            hole_d = ndimage.binary_dilation(hole, iterations=2)
            rgb = X.P1.rf.to_u8(col)
            filled = inp.lama_inpaint(rgb, hole_d, max_side=1024)
            dn = dep.cpu().numpy()
            okd = (~hole_d) & np.isfinite(dn) & (dn > 0)
            far = ndimage.maximum_filter(np.where(okd, dn, 0.0), size=max(7, int(0.02 * max(W2, H2))))
            z_fill = np.where(far > 0, far, np.nan)
            yy, xx = np.nonzero(hole_d & np.isfinite(z_fill))
            if len(yy) < 10:
                continue
            z = torch.from_numpy(z_fill[yy, xx]).float().cuda()
            u = torch.from_numpy(xx.astype(np.float32)).cuda() + 0.5
            v = torch.from_numpy(yy.astype(np.float32)).cuda() + 0.5
            pc = torch.stack([(u - W2 / 2) / fpx * z, (v - H2 / 2) / fpx * z, z], 1)
            Rc, tc = E[:3, :3].float(), E[:3, 3].float()
            pw = (pc - tc) @ Rc  # camera -> world
            c_srgb = torch.from_numpy(filled[yy, xx].astype(np.float32) / 255.0).cuda()
            c_lin = torch.where(c_srgb <= 0.04045, c_srgb / 12.92, ((c_srgb + 0.055) / 1.055) ** 2.4)
            r_px = (z / fpx) * 0.75
            gN = Gaussians3D(
                pw[None],
                r_px[:, None].repeat(1, 3)[None],
                torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda").repeat(len(z), 1)[None],
                c_lin[None],
                torch.full((1, len(z)), 0.95, device="cuda").reshape(sc.opacities.shape[:1] + (len(z),) + sc.opacities.shape[2:]),
            )
            new_parts.append(gN)
            rec[f"added_{d:+.0f}"] = int(len(z))
            if d > 0:
                Image.fromarray(np.concatenate([rgb, np.where(hole_d[..., None], np.array([255, 0, 255], np.uint8), rgb), filled], 1)).save(od / "rwi_plus.jpg", quality=85)
        for gN in new_parts:
            sc = lf.concat(sc, gN)
            lab = torch.cat([lab, torch.full((gN.mean_vectors.shape[1],), 2, dtype=torch.uint8, device="cuda")])
    inp._LAMA = None
    torch.cuda.empty_cache()
    st["rwi"] = rec
    return sc, lab

def judge_plate(plate, plate_lama, img_w, U, taken, gen, emb, ww, hw, j, objm=None):
    """L9 (12/13) plate judge.  The hole left by a removed object is regenerated; only a band next to the object's
    outline is ever seen (the parallax at +-DEG), and that band is what shows at the turned views.  Page check of v8:
    the fill there was a ghost of the removed object (can, person, pipe) or a NEW object (cardboard box where the
    goldfish was).  Per hole component, three fills compete -- the current FLUX SDEdit plate, FLUX from noise, and a
    near-native LaMa crop -- and the one whose visible band continues the photo around it wins:
      score = colour mismatch (median CIELAB dE between the band and the photo ring next to it, per angular sector) / 8
              + ghost (edge strength on the removed outline vs the band's texture, above 1.0).
    No per-photo values; the SHARP-sharp FLUX fills are preferred on ties (LaMa +0.15)."""
    import ghost_judge as GJ
    t0 = time.time()
    lab_u, n_u = ndimage.label(U)
    if n_u == 0:
        return plate, gen
    sz = ndimage.sum(np.ones_like(U, np.float32), lab_u, index=np.arange(1, n_u + 1))
    comps = [i + 1 for i in range(n_u) if sz[i] >= 0.001 * U.size]
    if not comps:
        return plate, gen
    cands = {"cur": plate}
    if os.environ.get("L9_PJ_F10", "0") == "1":  # 12/13: from noise lost on every photo (new scenery) -> off
        cands["f10"] = gen.fill(plate_lama, U, emb["bg"], long=1280, steps=18, guidance=30.0, seed=0, strength=1.0)
    # local-prompt candidate: each hole regenerated (crop, near-native) with what the VLM says continues behind
    # the object that left it
    objm = objm or {}
    loc = plate.copy()
    n_loc = 0
    for ci in comps:
        comp = lab_u == ci
        best_k, best_o = None, 0
        for k, m in objm.items():
            if f"behind/{k}" not in emb:
                continue
            o = int((m & comp).sum())
            if o > best_o:
                best_k, best_o = k, o
        if best_k is None:
            continue
        fc = fill_crop(gen, plate_lama, comp, emb[f"behind/{best_k}"], strength=0.9, seed=0, cap=1024, steps=18)
        loc[comp] = fc[comp]
        n_loc += 1
    if n_loc:
        cands["loc"] = loc
    lam = plate.copy()
    for ci in comps:
        ys_c, xs_c = np.nonzero(lab_u == ci)
        mg = max(48, int(0.8 * max(np.ptp(ys_c), np.ptp(xs_c))))
        y0c, y1c = max(0, ys_c.min() - mg), min(hw, ys_c.max() + mg + 1)
        x0c, x1c = max(0, xs_c.min() - mg), min(ww, xs_c.max() + mg + 1)
        fc = inp.lama_inpaint(np.ascontiguousarray(img_w[y0c:y1c, x0c:x1c]), U[y0c:y1c, x0c:x1c], max_side=1024)
        sel = (lab_u[y0c:y1c, x0c:x1c] == ci)[..., None]
        lam[y0c:y1c, x0c:x1c] = np.where(sel, fc, lam[y0c:y1c, x0c:x1c])
    inp._LAMA = None
    torch.cuda.empty_cache()
    cands["lama"] = lam
    # LaMa layout + FLUX detail: the LaMa crop has no object in it, so a half-strength FLUX pass over it sharpens the
    # texture without the object prior an object-shaped empty mask gives FLUX (box / crate / bottle drawn into it)
    lsd = lam.copy()
    for ci in (comps if os.environ.get("L9_PJ_LSD", "0") == "1" else []):  # 12/12: kept the LaMa blur, never won -> off
        comp = lab_u == ci
        ek = "bg"
        best_o = 0
        for k, m in (objm or {}).items():
            o = int((m & comp).sum())
            if f"behind/{k}" in emb and o > best_o:
                ek, best_o = f"behind/{k}", o
        fc = fill_crop(gen, lam, comp, emb[ek], strength=0.5, seed=0, cap=1024, steps=18)
        lsd[comp] = fc[comp]
    if os.environ.get("L9_PJ_LSD", "0") == "1":
        cands["lsd"] = lsd
    wv = max(8, int(0.05 * max(ww, hw)))
    d_obj = ndimage.distance_transform_edt(~taken) if taken.any() else np.full(U.shape, 1e9)
    LabO = _srgb_to_lab8(img_w).astype(np.float32)
    LabO[..., 0] /= 2.55
    LabO[..., 1:] -= 128.0
    grads = {k: GJ._grad(v) for k, v in cands.items()}
    labs = {}
    for k, v in cands.items():
        q = _srgb_to_lab8(v).astype(np.float32)
        q[..., 0] /= 2.55
        q[..., 1:] -= 128.0
        labs[k] = q
    # low-frequency layout of each fill vs the LaMa continuation (LaMa cannot invent objects): a new object (box
    # where the goldfish was) or a ghost changes the coarse colour layout, a sharp texture continuation does not
    sg_lf = max(3.0, 0.015 * max(ww, hw))
    blur = {k: np.stack([ndimage.gaussian_filter(labs[k][..., c], sg_lf) for c in range(3)], -1) for k in cands}
    out = plate.copy()
    rec = {}
    PJ_VLM = os.environ.get("L9_PJ_VLM", "1") == "1"
    vv = None
    for ci in comps:
        comp = lab_u == ci
        V = comp & (d_obj <= wv)
        if V.sum() < 100:
            V = comp
        R = ndimage.binary_dilation(comp, iterations=wv) & ~U
        if R.sum() < 100:
            continue
        ys, xs = np.nonzero(comp)
        cy, cx = ys.mean(), xs.mean()
        yy, xx = np.mgrid[0:hw, 0:ww]
        bb = (slice(max(0, ys.min() - wv - 2), ys.max() + wv + 3), slice(max(0, xs.min() - wv - 2), xs.max() + wv + 3))
        ang = np.arctan2(yy[bb] - cy, xx[bb] - cx)
        sec = ((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12
        Vb, Rb = V[bb], R[bb]
        sc_ = {}
        for k in cands:
            dEs = []
            for s_ in range(12):
                vm, rm = Vb & (sec == s_), Rb & (sec == s_)
                if vm.sum() < 30 or rm.sum() < 30:
                    continue
                dEs.append(float(np.linalg.norm(labs[k][bb][vm].mean(0) - LabO[bb][rm].mean(0))))
            mism = float(np.median(dEs)) if dEs else 0.0
            gs, _ = GJ.ghost_scores(cands[k], taken & comp, comp, min_frac=0.0, gr=grads[k])
            gh = max([r for _, r, _ in gs], default=1.0)
            lfd = 0.0 if k == "lama" else float(np.median(np.linalg.norm(blur[k][V] - blur["lama"][V], axis=-1)))
            sc_[k] = round(mism / 8.0 + max(0.0, gh - 1.0) + lfd / 10.0 + (0.15 if k == "lama" else 0.0), 3)  # fallback only
        best = min(sc_, key=sc_.get)
        rec[int(ci)] = {"scores": sc_, "pick": best, "px": int(comp.sum())}
        if PJ_VLM and comp.sum() >= 0.004 * U.size and len(cands) >= 2:
            if vv is None:
                gen.release()
                torch.cuda.empty_cache()
                _trim()
                from m2_vlm import VLM
                vv = VLM()
            m_ = max(40, int(0.35 * max(np.ptp(ys), np.ptp(xs))))
            y0, y1 = max(0, ys.min() - m_), min(hw, ys.max() + m_ + 1)
            x0, x1 = max(0, xs.min() - m_), min(ww, xs.max() + m_ + 1)
            ref = img_w[y0:y1, x0:x1].copy()
            cm = comp[y0:y1, x0:x1]
            rim = cm & ~ndimage.binary_erosion(cm, iterations=max(2, round(0.006 * max(ref.shape[:2]))))
            ref[rim] = (255, 0, 0)
            keys_ = list(cands)
            pv = {k: 0.0 for k in keys_}
            nk = len(keys_)
            for r_ in range(nk):  # cyclic orders: every candidate visits every position, the position bias cancels
                order_ = keys_[r_:] + keys_[:r_]
                ims = [ref] + [np.ascontiguousarray(cands[k][y0:y1, x0:x1]) for k in order_]
                nums = ", ".join(str(i + 2) for i in range(len(order_)))
                pr = vlm_choose(vv, ims, PJ_ASK.format(nums=nums, last=len(order_) + 1), len(order_))
                for k, p_ in zip(order_, pr):
                    pv[k] += float(p_) / nk
            # who is in the hole: a fill that (re)draws a person / animal there is out if any candidate is clean
            pp = {}
            if bool((taken & comp).any()):
                ref_l = np.ascontiguousarray(cands["lama"][y0:y1, x0:x1]).copy()
                ref_l[rim] = (255, 0, 0)
                for k in keys_:
                    im_ = np.ascontiguousarray(cands[k][y0:y1, x0:x1]).copy()
                    im_[rim] = (255, 0, 0)
                    p_obj = vlm_yes(vv, [im_], PJ_PERSON)
                    p_new = 0.0 if k == "lama" else vlm_yes(vv, [ref_l, im_], PJ_NEW)  # LaMa = the empty reference
                    pp[k] = round(max(p_obj, p_new), 2)
            rec[int(ci)]["vlm"] = {k: round(v_, 2) for k, v_ in pv.items()}
            rec[int(ci)]["person"] = pp
            clean = [k for k in keys_ if pp.get(k, 0.0) < 0.5]
            best = max(clean, key=lambda k: pv[k]) if clean else min(keys_, key=lambda k: pp.get(k, 0.0) - 0.3 * pv[k])
            rec[int(ci)]["pick"] = best
        if best != "cur":
            out[comp] = cands[best][comp]
    try:  # diagnostic sheet: photo | candidates (scores in the log), one row per hole
        rows = []
        for ci in rec:
            ys, xs = np.nonzero(lab_u == ci)
            m_ = 60
            y0, y1, x0, x1 = max(0, ys.min() - m_), min(hw, ys.max() + m_), max(0, xs.min() - m_), min(ww, xs.max() + m_)
            row = np.concatenate([img_w[y0:y1, x0:x1]] + [cands[k][y0:y1, x0:x1] for k in cands], 1)
            im_ = Image.fromarray(row)
            im_.thumbnail((1800, 420))
            rows.append(im_)
        if rows:
            Wd = max(r.width for r in rows)
            sheet = Image.new("RGB", (Wd, sum(r.height for r in rows)))
            yo = 0
            for r in rows:
                sheet.paste(r, (0, yo))
                yo += r.height
            sheet.save(j["od"] / "plate_judge.jpg", quality=85)
    except Exception as e_:
        print("plate judge sheet failed:", e_, flush=True)
    if vv is not None:
        vv.release()
        del vv
        torch.cuda.empty_cache()
        _trim()
        gen = F1.Fill()
    j["plate_judge"] = {"comps": rec, "order": list(cands), "s": round(time.time() - t0, 1)}
    print(f"{j.get('slug', '')} plate judge: {j['plate_judge']}", flush=True)
    return out, gen


@torch.no_grad()
def vlm_choose(vv, images, text, n_opt):
    """Single forward pass: the reply is pre-filled with 'The best attempt is image' and the probabilities of the next
    token being 2..n_opt+1 are read (no free-text reasoning to parse)."""
    from m2_vlm import _fit
    content = [{"type": "image", "image": _fit(im, 640)} for im in images] + [{"type": "text", "text": text}]
    msgs = [{"role": "user", "content": content}]
    prompt = vv.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    prompt = prompt + "The best attempt is image "  # Qwen: ' image', ' ', digit
    inp = vv.proc(text=[prompt], images=[_fit(im, 640) for im in images], return_tensors="pt").to("cuda")
    logits = vv.model(**inp).logits[0, -1].float()
    tok = vv.proc.tokenizer
    sc = []
    for i in range(n_opt):
        e = tok.encode(f"{i + 2}", add_special_tokens=False)
        sc.append(float(logits[e[-1]]))
    p_ = torch.softmax(torch.tensor(sc), 0)
    return p_.numpy()


@torch.no_grad()
def vlm_yes(vv, images, text):
    """P(first reply token is Yes) vs No, one forward pass."""
    from m2_vlm import _fit
    content = [{"type": "image", "image": _fit(im, 640)} for im in images] + [{"type": "text", "text": text}]
    prompt = vv.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
    inp = vv.proc(text=[prompt], images=[_fit(im, 640) for im in images], return_tensors="pt").to("cuda")
    lg = vv.model(**inp).logits[0, -1].float()
    tok = vv.proc.tokenizer
    y, n = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    return float(torch.softmax(torch.stack([lg[y], lg[n]]), 0)[0])


PJ_PERSON = ("Look only inside the red outline. Is there any object or figure standing in it -- a person, body part, "
             "animal, bag, box, bottle, can, board, dish, statue, furniture piece or any other thing, even partly, "
             "blurry or ghostly? Plain background surfaces (wall, floor, table top, ground, road, sky, foliage) do not "
             "count. Answer Yes or No.")

PJ_NEW = ("Both images show the same region; the red outline marks where something was removed. In image 1 the "
          "outlined region is filled with plain background. Does image 2 show, inside the red outline, any object, "
          "pole, post, figure, sign, box or other distinct thing that image 1 does not have? Answer Yes or No.")

PJ_ASK = ("Image 1 is a photo crop; the object(s) inside the red outline will be removed. Images {nums} are attempts "
          "to fill that outlined region with the background behind it. Pick the attempt whose filled region looks most "
          "like a real, sharp continuation of the surrounding background: no remaining or ghostly part of the removed "
          "object, no NEW person, animal or object, no blur or smudge, and lines and edges continue straight. "
          "Answer with only the image number (2 to {last}).")


def render_crop(g: Gaussians3D, info: dict, Pc: np.ndarray, f: float, degs: list[float], od: Path, tag: str, crop: float = CROP, long: int = 640) -> None:
    w, h = info["w"], info["h"]
    cy0, cx0 = round(h * (1 - crop) / 2), round(w * (1 - crop) / 2)
    wc, hc = w - 2 * cx0, h - 2 * cy0
    sc = long / max(wc, hc)
    W2, H2 = round(wc * sc), round(hc * sc)
    lbc = info["letterbox"].astype(bool)[cy0:cy0 + hc, cx0:cx0 + wc]
    lb2 = np.asarray(Image.fromarray(lbc.astype(np.uint8) * 255).resize((W2, H2), Image.NEAREST)) > 127
    od.mkdir(parents=True, exist_ok=True)
    K2 = core.intrinsics(f * sc, W2 / 2, H2 / 2)
    for i, d in enumerate(degs):
        col, al, dep = X.P1.lf.render_full(g, K2, X.P1.so.cam(Pc, d), W2, H2)
        if X.BACKDROP:
            col = X.backdrop(col, al, dep)
        rgb = X.P1.rf.to_u8(col)
        cl = X.P1.ef.clay(dep, al, K2)
        if lb2.any():
            rgb[lb2] = 0
            cl[lb2] = 0
        Image.fromarray(rgb).save(od / f"{tag}_c{i:02d}.jpg", quality=86)
        Image.fromarray(cl).save(od / f"{tag}_k{i:02d}.jpg", quality=80)


def fill_crop(gen, img: np.ndarray, mask: np.ndarray, emb, strength: float = 1.0, seed: int = 0, cap: int = 1024, margin: float = 0.35, steps: int = 18, guidance: float = 24.0) -> np.ndarray:
    if not mask.any():
        return img
    H, W_ = mask.shape
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my = max(int(margin * (y1 - y0)), int(0.06 * max(H, W_)))
    mx = max(int(margin * (x1 - x0)), int(0.06 * max(H, W_)))
    y0, y1, x0, x1 = max(0, y0 - my), min(H, y1 + my), max(0, x0 - mx), min(W_, x1 + mx)
    out = img.copy()
    out[y0:y1, x0:x1] = gen.fill(
        np.ascontiguousarray(img[y0:y1, x0:x1]),
        mask[y0:y1, x0:x1],
        emb,
        strength=strength,
        guidance=guidance,
        seed=seed,
        long=min(cap, max(y1 - y0, x1 - x0)),
        steps=steps,
    )
    return out


# ---------------------------------------------------------------------------------------------- Module 1: Auto Hard-Perspective / Heavy-Bokeh Normal-View Rectifier
def rectify_steep_bokeh_view(j: dict, img_w: np.ndarray) -> tuple[np.ndarray, dict]:
    """Use FLUX.2 Klein 4B (already installed in checkpoints/flux2-klein-4b) to synthesize an all-in-focus
    balanced normal-lens perspective of steep close-up bokeh photos so SHARP recovers accurate 3D geometry."""
    hw, ww = img_w.shape[:2]
    rec_jpg = j["od"] / "rectified.jpg"
    obj_list = ", ".join(
        f"{o.get('name', '')} ({o.get('appearance', '')})"
        for o in j["an"].get("objects", [])[:6]
    )
    bg_str = str(j["an"].get("background") or "tabletop surface")
    prompt = (
        "Sharp all-in-focus photograph of the exact same scene and objects shot with a normal 50mm lens "
        "from a slightly elevated balanced three-quarter eye-level perspective so the entire scene and all "
        "objects are completely sharp and in focus, straight vertical walls and flat level surfaces, "
        f"natural lighting. Background: {bg_str}. "
        + (f"Objects: {obj_list}." if obj_list else "")
    )
    if rec_jpg.exists():
        rec = np.asarray(Image.open(rec_jpg).convert("RGB").resize((ww, hw), Image.LANCZOS))
        print(f"{j['slug']} loaded cached rectified.jpg", flush=True)
        return rec, {"cached": True, "prompt": prompt}

    import flux_fill as ff
    t0 = time.time()
    emb = ff.embed({"rect": prompt})
    _trim()
    g_kl = ff.Gen()
    sc = min(1.0, 1280.0 / max(hw, ww))
    h2 = max(16, int(round(hw * sc / 16)) * 16)
    w2 = max(16, int(round(ww * sc / 16)) * 16)
    im_r = np.asarray(Image.fromarray(img_w).resize((w2, h2), Image.LANCZOS))
    mk_r = np.ones((h2, w2), dtype=bool)
    sr = min(1.0, 1024.0 / max(hw, ww))
    ref_r = np.asarray(Image.fromarray(img_w).resize((max(16, round(ww * sr)), max(16, round(hw * sr))), Image.LANCZOS))
    out_r = g_kl._run(im_r, mk_r, emb["rect"], strength=0.85, ref=ref_r, seed=0, steps=4)
    g_kl.release()
    del g_kl, emb
    torch.cuda.empty_cache()
    _trim()
    Image.fromarray(out_r).save(rec_jpg, quality=94)
    rec = np.asarray(Image.fromarray(out_r).resize((ww, hw), Image.LANCZOS))
    dt = round(time.time() - t0, 1)
    print(f"{j['slug']} rectified steep/bokeh view via FLUX.2 Klein 4B ({w2}x{h2}) in {dt}s", flush=True)
    return rec, {"cached": False, "work": [w2, h2], "s": dt, "prompt": prompt}


# ---------------------------------------------------------------------------------------------- Module 2: Multi-Instance Transparent / Reflective Dual-Surface Decomposition
@torch.no_grad()
def decompose_transparent_layers(
    j: dict,
    gw: Gaussians3D,
    zw: torch.Tensor,
    n: int,
    f: float,
    cx_w: float,
    cy_w: float,
    glass_keys: list[str],
) -> dict:
    """Decompose detected transparent/reflective objects (clear umbrellas, glass panes/windows) into:
      1) Per-instance smooth curved front dome Zf[gk] anchored to overlapping solid holder (or P10 depth)
      2) Crisp reflective/rib/raindrop/rim front shell Gaussians slid onto Zf[gk]
      3) Calibrated semi-transparent milky/reflective film Gaussians (ALPHA=0.35, highlight-capped)
      4) Linear-light unmixed + LaMa-1024 rib-inpainted behind-glass image `img_behind` for clean behind-glass 3D."""
    import m1_glass as MG
    t0 = time.time()
    img_w = j["img_w"]
    hw, ww = img_w.shape[:2]
    obj = j["obj"]
    M_g = {gk: obj[gk]["m"] for gk in glass_keys}
    solids = [k for k in obj if k not in glass_keys]
    solid_mask = np.zeros((hw, ww), bool)
    for sk in solids:
        solid_mask |= obj[sk]["m"]

    fr = {k: MG.grid_frac(obj[k]["m"]) for k in obj}
    gst: dict = {"instances": {}}
    Zf: dict[str, torch.Tensor] = {}
    for gk in glass_keys:
        mg = fr[gk] > 0.5
        best, ov = None, 0.0
        for sk in solids:
            a = float((obj[sk]["m"] & M_g[gk]).sum()) / max(1.0, float(M_g[gk].sum()))
            if a > ov:
                best, ov = sk, a
        if best is not None and ov >= 0.03:
            sel = mg & (fr[best] > 0.5)
            anchor = float(torch.quantile(zw[sel], 0.20)) if int(sel.sum()) > 20 else float(torch.quantile(zw[mg], 0.10))
        else:
            best, anchor = None, float(torch.quantile(zw[mg], 0.10))
        phi = MG.membrane(M_g[gk])
        Zf[gk] = anchor * (MG.RIM - (MG.RIM - MG.APEX) * phi)
        gst["instances"][gk] = {
            "holder": best,
            "holder_share_%": round(100 * ov, 1),
            "anchor": round(anchor, 3),
            "area_%": round(100 * float(M_g[gk].mean()), 1),
        }

    # Order transparent instances near-to-far; push overlapping back glass >= (1 + GAP) x front
    glass_order = sorted(glass_keys, key=lambda k: gst["instances"][k]["anchor"])
    own: dict[str, np.ndarray] = {}
    taken_g = np.zeros((hw, ww), bool)
    for r, gk in enumerate(glass_order):
        sc_g = 1.0
        for fk in glass_order[:r]:
            ovg = (fr[gk] > 0.5) & (fr[fk] > 0.5)
            if int(ovg.sum()) > 20:
                sc_g = max(sc_g, (1.0 + MG.GAP) * float(torch.quantile((Zf[fk] / Zf[gk])[ovg], 0.95)))
        Zf[gk] = Zf[gk] * sc_g
        own[gk] = M_g[gk] & ~taken_g
        taken_g |= M_g[gk]
        gst["instances"][gk]["rank"] = r
        gst["instances"][gk]["pushed_back_x"] = round(sc_g, 3)

    dth = MG.depth_tophat(zw.float())
    det: dict[str, np.ndarray] = {}
    det_all = np.zeros((hw, ww), bool)
    core_all = np.zeros((hw, ww), bool)
    for gk in glass_order:
        det[gk], c_, s_ = MG.details(img_w, own[gk], M_g[gk], solid_mask, dth)
        det_all |= det[gk]
        core_all |= c_
        gst["instances"][gk].update(s_)
        gst["instances"][gk]["shell_%_of_mask"] = round(100 * float(det[gk][M_g[gk]].mean()), 1)

    # Inside opaque solids (e.g. girl's face/clothes), only inpaint thin ribs/core so facial features stay intact!
    hole = (det_all & ~solid_mask) | (core_all & solid_mask)

    # Run film calibration & capping at <= 1536 px for low VRAM (< 1.5 GB) and exact SHARP grid alignment
    sg = min(1.0, 1536.0 / max(ww, hw))
    wg, hg = max(16, round(ww * sg)), max(16, round(hw * sg))
    Kg = core.intrinsics(f * sg, cx_w * sg, cy_w * sg)
    im_g = np.asarray(Image.fromarray(img_w).resize((wg, hg), Image.LANCZOS))
    rsz_m = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((wg, hg), Image.NEAREST)) > 127
    det_all_g = rsz_m(det_all)
    hole_g = rsz_m(hole)

    films = []
    for gk in glass_order:
        G_f, s_f = MG.film(gw, im_g, rsz_m(own[gk]), rsz_m(M_g[gk]), Zf[gk], Kg, MG.ALPHA, det_all_g)
        if G_f is not None:
            films.append(G_f)
            gst["instances"][gk].update(s_f)

    im_u = img_w
    if films:
        Gf = films[0]
        for G_ in films[1:]:
            Gf = lf.concat(Gf, G_)
        xg = torch.from_numpy(im_g).float().cuda().permute(2, 0, 1) / 255.0
        okg = torch.from_numpy(~hole_g).cuda()[None]
        Gf = MG.cap_film(Gf, torch.where(okg, MG._lin(xg), torch.full_like(xg, 0.5)), Kg, wg, hg, gst)
        films = [Gf]
        Cf, Af = core.render(Gf, Kg, torch.eye(4, device="cuda"), wg, hg)
        # Upsample smooth low-frequency film render to full (hw, ww) for lossless full-res linear-light unmix!
        Cf_full = F.interpolate(Cf[None], size=(hw, ww), mode="bilinear", align_corners=False)[0]
        Af_full = F.interpolate(Af[None], size=(hw, ww), mode="bilinear", align_corners=False)[0]
        x_full = torch.from_numpy(img_w).float().cuda().permute(2, 0, 1) / 255.0
        raw_u = (MG._lin(x_full) - MG._lin(Cf_full)) / (1.0 - Af_full).clamp(min=0.05)
        out_u = torch.where(Af_full > 0.003, MG._srgb(raw_u.clamp(0.0, 1.0)), x_full)
        im_u = (out_u.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        del Cf, Af, Cf_full, Af_full, x_full, raw_u, out_u, xg, okg
        torch.cuda.empty_cache()

    img_behind = inp.lama_inpaint(im_u, hole, max_side=1024)
    inp._LAMA = None
    torch.cuda.empty_cache()

    shells = []
    hw_g = n * n
    for gk in glass_order:
        dg = F.adaptive_max_pool2d(torch.from_numpy(det[gk]).float().cuda()[None, None], (n, n))[0, 0] > 0.5
        sel = torch.nonzero(dg.flatten())[:, 0]
        if sel.numel() == 0:
            continue
        zc = Zf[gk].flatten()[sel]
        sel2 = torch.cat([sel, sel + hw_g])
        zc2 = torch.cat([zc, zc * 1.003])
        sh = lf.subset(gw, sel2)
        kk = (zc2 / sh.mean_vectors[0, :, 2].clamp(min=1e-6))[None, :, None]
        shells.append(Gaussians3D(
            mean_vectors=sh.mean_vectors * kk,
            singular_values=sh.singular_values * kk,
            quaternions=sh.quaternions,
            colors=sh.colors,
            opacities=sh.opacities,
        ))
        gst["instances"][gk]["shell_gaussians"] = int(sel2.numel())

    Image.fromarray(img_behind).save(j["od"] / "glass_behind.jpg", quality=92)
    det_vis = (img_w.astype(np.float32) * 0.45).astype(np.uint8)
    det_vis[det_all] = np.array([255, 190, 40], dtype=np.uint8)
    Image.fromarray(det_vis).save(j["od"] / "glass_det.jpg", quality=88)

    gst["s"] = round(time.time() - t0, 2)
    print(f"{j['slug']} decomposed transparent layers {glass_order} in {gst['s']}s: {gst['instances']}", flush=True)
    return {
        "keys": glass_order,
        "M": M_g,
        "Zf": {k: v.cpu() for k, v in Zf.items()},
        "shells": [G.to("cpu") for G in shells],
        "films": [G.to("cpu") for G in films],
        "img_orig": img_w.copy(),
        "img_behind": img_behind,
        "stat": gst,
        "sg": sg,
        "wg": wg,
        "hg": hg,
        "Kg": Kg.cpu(),
    }


# ---------------------------------------------------------------------------------------------- Main
# ---------------------------------------------------------------- M0: autonomy (new photos, own camera plan)
AUTOCAM = os.environ.get("L8_AUTOCAM", "0") == "1"
_VLM_FILES = ("vlm_scene.json", "vlm_scene_rect.json", "vlm_heads.json", "vlm_heads_crop.json", "vlm_review.json",
              "vlm_review_rect.json", "rectified.jpg")


def intake(arg: str) -> str | None:
    """A photo file path -> registered stem (data/photos_sharp/<stem>.png + intrinsics.json), exactly like convert.py
    registers photos: EXIF-rotated RGB and the EXIF focal (or SHARP's 30 mm default, flagged exif_focal=False)."""
    pth = Path(arg)
    if not pth.is_file():
        return None
    from sharp.utils import io as sio
    img, _, f_px = sio.load_rgb(pth)
    ex = sio.extract_exif(Image.open(pth))
    has_f = any(k in ex for k in ("FocalLengthIn35mmFilm", "FocalLenIn35mmFilm", "FocalLength"))
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", pth.stem).strip("_")
    reg = ROOT / "data" / "photos_sharp"
    meta_p = reg / "intrinsics.json"
    if not meta_p.exists():  # first photo of a fresh checkout: start an empty registry
        reg.mkdir(parents=True, exist_ok=True)
        meta_p.write_text("{}")
    meta = json.loads(meta_p.read_text())
    if stem not in meta:
        Image.fromarray(np.ascontiguousarray(img[..., :3])).save(reg / f"{stem}.png")
        h, w = img.shape[:2]
        meta[stem] = {"f_px": float(f_px), "h": int(h), "w": int(w), "src": str(pth), "exif_focal": bool(has_f)}
        meta_p.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        print(f"intake {pth.name} -> {stem} ({w}x{h}, f={f_px:.1f}, exif_focal={has_f})", flush=True)
    return stem


def load_photo_auto(stem: str) -> dict:
    """common.load_photo_and_camera without the per-photo E38 camera cache (only the photo + intrinsics)."""
    try:
        if not AUTOCAM:
            return FC.load_photo_and_camera(stem)
    except FileNotFoundError:
        pass
    meta = FC.load_photo_meta()[stem]
    slug = FC.cp.slug(stem)
    img = np.array(Image.open(FC.cp.PHOTOS / f"{stem}.png").convert("RGB"))
    return {"stem": stem, "slug": slug, "img": img, "w": int(meta["w"]), "h": int(meta["h"]),
            "f_px": float(meta["f_px"]), "letterbox": FC.detect_letterbox(img), "exif_focal": meta.get("exif_focal", True)}


def auto_camera(j: dict, zw: torch.Tensor, n: int, f: float) -> dict:
    """E38 rule R1 (subject = sqrt(area) x centrality x completeness x nearness) on the VLM+SAM objects, pivot = the
    subject's median 3-D point in the working camera frame; axis = camera vertical, the GeoCalib
    pitch >= 12 deg override at render time still applies."""
    hw, ww, cxw, cyw = j["hw"], j["ww"], j["cx_w"], j["cy_w"]
    zn = zw.cpu().numpy()
    rows, zs = {}, {}
    for k, d in j["obj"].items():
        mg = gridm(d["vis"] if "vis" in d else d["m"], n).cpu().numpy()
        if mg.sum() >= 20:
            zs[k] = float(np.median(zn[mg]))
    znear = min(zs.values()) if zs else 1.0
    for k, z in zs.items():
        m = j["obj"][k]["vis"] if "vis" in j["obj"][k] else j["obj"][k]["m"]
        ys, xs = np.nonzero(m)
        area = float(m.mean())
        cd = float(np.hypot((xs.mean() - ww / 2) / ww, (ys.mean() - hw / 2) / hw))
        e = max(2, round(0.005 * max(ww, hw)))
        cut = int(xs.min() <= e) + int(xs.max() >= ww - 1 - e) + int(ys.min() <= e)
        rows[k] = {"score": float(np.sqrt(area) * np.exp(-(cd / 0.3) ** 2) * 0.3 ** cut * np.sqrt(znear / z)),
                   "area_%": round(100 * area, 1), "z": round(z, 3), "x": float(xs.mean()), "y": float(ys.mean())}
    best = max(rows, key=lambda k: rows[k]["score"]) if rows else None
    if best is None or rows[best]["area_%"] < 2.0:
        c = slice(n // 3, 2 * n // 3)
        z = float(np.median(zn[c, c]))
        if os.environ.get("L8_PIVCAP", "1") == "1":
            # L8 v3 (12/11) PIVCAP: with no subject the frame centre may be sky/horizon (example: 264 m), so the
            # +/-8 deg orbit swung the camera ~37 m sideways and tore the whole scene; never pivot deeper than
            # twice the frame's 25th-percentile depth (no effect on the other subject-less photos).
            z = min(z, 2.0 * float(np.percentile(zn, 25)))
        x, y, name = ww / 2, hw / 2, "centre"
    else:
        z, x, y, name = rows[best]["z"], rows[best]["x"], rows[best]["y"], best
    capped = None
    if os.environ.get("L8_NEARCAP", "1") == "1":
        # L8 v6 (12/11) NEARCAP: an orbit about a deep pivot swings the camera sideways by ~z_piv*sin(deg); a
        # separated object much nearer than the pivot then sweeps across the frame and smears (example: pivot on
        # the van at 11 m, pole/bicycle at ~2-3 m -> they leave the frame at -16 and become a huge streak at +16).
        # The view should read as the scene turning as a whole: never pivot deeper than 2x the nearest sizeable
        # separated object, so its image shift stays <= the background's (pure-rotation) shift.
        near = [zs[k] for k in zs if rows[k]["area_%"] >= 0.5]
        if near and z > 2.0 * min(near):
            capped = {"from": round(z, 3), "to": round(2.0 * min(near), 3)}
            z = 2.0 * min(near)  # pivot stays on the subject's ray (P below), only its depth moves
    P = [(x - cxw) * z / f, (y - cyw) * z / f, z, 1.0, 0.0, 1.0, 0.0]
    return {"P": P, "degs": [float(d) for d in range(-int(DEG), int(DEG) + 1)], "subject": name,
            "scores": {k: round(v["score"], 4) for k, v in rows.items()}, "nearcap": capped}


def share_vlm_cache(od: Path, slug: str) -> None:
    """Every L8 tag reuses the same VLM answers (single-variable A/B): copy them from l8/base or l7 if present."""
    for src in (OUT_L8 / "base" / slug, ROOT / "work" / "fast_ext" / "l7" / slug):
        if src == od or not src.exists():
            continue
        for fn in _VLM_FILES:
            if (src / fn).exists() and not (od / fn).exists():
                (od / fn).write_bytes((src / fn).read_bytes())
        return


def main() -> int:
    args = [intake(a) or a for a in sys.argv[1:]]
    stems = FC.resolve_stems(args)
    if not stems:
        print("Usage: ./genfill.sh tools/fast_ext/l6_layers.py <stem>", flush=True)
        return 1
    z1runs = json.loads((Z1 / "runs.json").read_text())

    for stem in stems:
        _T0[0] = _T0[1] = time.time()
        W.FC_STEM[0] = stem
        info = load_photo_auto(stem)
        fk = 1.0
        fz = FOCAL.get(info["slug"]) or FOCAL.get(stem)
        NOEXIF = os.environ.get("L8_NOEXIF", "0")  # focal ablation: 1 = drop EXIF, GeoCalib estimate; 2 = drop EXIF, SHARP's 30 mm default
        if NOEXIF in ("1", "2"):
            from sharp.utils.io import convert_focallength
            print(f"{stem} focal ablation L8_NOEXIF={NOEXIF}: EXIF f={float(info['f_px']):.1f}px ignored", flush=True)
            info["exif_focal"] = False
            info["f_px"] = float(convert_focallength(info["w"], info["h"], 30.0))
            fz = None
        no_exif = bool(fz and fz.get("source") == "depth_pro")
        new_noexif = (not fz) and (not info.get("exif_focal", True))  # M0: unseen photo without EXIF focal
        no_exif = no_exif or new_noexif
        if USE_DP and no_exif and fz:
            fk = float(fz["f_new"]) / float(info["f_px"])
            info["f_px"] = float(fz["f_new"])

        s_w = WORK_LONG / max(info["w"], info["h"])
        if s_w < 1.0:
            W2_, H2_ = round(info["w"] * s_w), round(info["h"] * s_w)
            s_w = W2_ / info["w"]
            info["img"] = np.asarray(Image.fromarray(info["img"]).resize((W2_, H2_), Image.LANCZOS))
            info["letterbox"] = np.asarray(Image.fromarray(info["letterbox"].astype(np.uint8) * 255).resize((W2_, H2_), Image.NEAREST)) > 127
            info["w"], info["h"], info["f_px"] = W2_, H2_, float(info["f_px"]) * s_w

        lb = info["letterbox"].astype(bool)
        if lb.any():
            ry, rx = np.nonzero(~lb)
            y_min, y_max = int(ry.min()), int(ry.max()) + 1
            x_min, x_max = int(rx.min()), int(rx.max()) + 1
        else:
            y_min, y_max, x_min, x_max = 0, info["h"], 0, info["w"]
        img_w = np.ascontiguousarray(info["img"][y_min:y_max, x_min:x_max])
        hw, ww = img_w.shape[:2]
        f = float(info["f_px"])
        cx_w = info["w"] / 2.0 - x_min
        cy_w = info["h"] / 2.0 - y_min
        _RAYS["box"] = (-cx_w / f, (ww - cx_w) / f, -cy_w / f, (hw - cy_w) / f)

        slug = info["slug"]
        od = OUT / slug
        od.mkdir(parents=True, exist_ok=True)
        share_vlm_cache(od, slug)
        j = {
            "stem": stem, "slug": slug, "info": info, "od": od, "fk": fk,
            "img_w": img_w, "ww": ww, "hw": hw, "cx_w": cx_w, "cy_w": cy_w,
            "lb_crop": [x_min, y_min, x_max, y_max], "t": {},
        }
        print(f"=== L5 START {slug} ({ww}x{hw}, orig {info['w']}x{info['h']}, f={f:.1f}, no_exif={no_exif}) ===", flush=True)

        # ---- Step 0: GeoCalib + Initial VLM Scene Analysis + Auto Steep/Bokeh Rectifier ----
        geocalib_info = run_geocalib(img_w, prior_focal=(None if no_exif else f))
        if new_noexif and NOEXIF != "2" and geocalib_info is not None and geocalib_info.get("f_geocalib"):
            # M0: no EXIF and no cached Depth Pro focal -> GeoCalib's own focal estimate (bounded to 25-90 deg h-FOV)
            f_lo, f_hi = (max(ww, hw) / 2) / np.tan(np.radians(45.0)), (max(ww, hw) / 2) / np.tan(np.radians(12.5))
            f = float(np.clip(geocalib_info["f_geocalib"], f_lo, f_hi))
            info["f_px"] = f
            _RAYS["box"] = (-cx_w / f, (ww - cx_w) / f, -cy_w / f, (hw - cy_w) / f)
            print(f"{slug} M0 focal from GeoCalib: {f:.1f}px", flush=True)
        j["t"]["geocalib"] = _lap("geocalib")

        sc_cache = od / "vlm_scene.json"
        need_vlm_init = not (sc_cache.exists() and json.loads(sc_cache.read_text()).get("_ver") == VLM_VER and (od / "vlm_heads.json").exists())
        v = None
        if need_vlm_init:
            from m2_vlm import VLM
            v = VLM()
        analyze_scene_vlm(j, v)
        j["t"]["vlm_scene"] = _lap("vlm_scene")

        rectify_info: dict | None = None
        style_init = _norm_style(j["an"].get("style"), no_exif)
        pitch_init = abs(float(geocalib_info.get("pitch_deg", 0.0))) if geocalib_info else 0.0
        if USE_RECTIFY and style_init == "photo" and geocalib_info is not None and pitch_init >= 15.0:
            # Release VLM before quick SHARP depth probe (strictly <= 12 GB VRAM)
            if v is not None:
                v.release()
                v = None
            if j.get("_vlm_tmp") is not None:
                j.pop("_vlm_tmp").release()
            _trim()
            mdl_chk = core.load_model()
            gw_chk = core.predict(mdl_chk, img_w, f, cx=cx_w, cy=cy_w)
            zw_chk, _ = zgrid(gw_chk)
            z_p25 = float(zw_chk.quantile(0.25))
            # L8: the rectifier regenerates the whole picture (Klein), which is only worth it for what it was made
            # for -- a steep CLOSE-UP (tabletop).  Both signals are required now: geometry says close (z_p25 < 1.25 m)
            # AND the VLM says steep/bokeh.  With OR, a low-angle statue 2.5 m away got its sky replaced by an
            # invented corridor (seen on a test photo).
            if os.environ.get("L8_RECT_AND", "1") == "1":
                trigger_rect = (z_p25 < 1.25) and bool(j["an"].get("heavy_bokeh_or_steep_closeup"))
            else:
                trigger_rect = (z_p25 < 1.25) or bool(j["an"].get("heavy_bokeh_or_steep_closeup"))
            print(f"{slug} steep-view check: pitch={pitch_init:.1f}deg z_p25={z_p25:.2f}m vlm_flag={j['an'].get('heavy_bokeh_or_steep_closeup')} -> rectify={trigger_rect}", flush=True)
            if trigger_rect:
                # Preserve untouched original SHARP s12c baseline before rectifying
                r_cam0 = z1runs.get(slug) or {"P_sA": [0.0, 0.0, float(zw_chk.median()), 1.0, 0.0, 1.0, 0.0], "degs": list(range(-8, 9))}
                Pc0 = np.asarray(r_cam0.get("P_sA") or r_cam0["P_s12"], float).copy()
                Pc0[:3] *= fk
                degs0 = [float(d) for d in r_cam0["degs"] if abs(float(d)) <= DEG + 1e-6]
                if not (Z1 / slug / "s12c" / "s12c_c00.jpg").exists():
                    render_crop(gw_chk, info, Pc0, f, degs0, Z1 / slug / "s12c", "s12c")
                if not (Z1 / slug / "pc" / "s12c.bin").exists():
                    lab_s0 = torch.full((gw_chk.mean_vectors.shape[1],), 4, dtype=torch.uint8, device="cuda")
                    save_points(gw_chk, lab_s0, Z1 / slug / "pc" / "s12c.bin")
                if not (Z1 / slug / "pc" / "meta.json").exists():
                    (Z1 / slug / "pc" / "meta.json").write_text(json.dumps({
                        "P": [round(float(x), 5) for x in Pc0],
                        "f": float(f), "w": int(info["w"]), "h": int(info["h"]), "deg": float(DEG),
                    }))
            del gw_chk, zw_chk, mdl_chk
            torch.cuda.empty_cache()
            _trim()

            if trigger_rect:
                img_w, rectify_info = rectify_steep_bokeh_view(j, img_w)
                j["img_w"] = img_w
                info["img"] = info["img"].copy()
                info["img"][y_min:y_max, x_min:x_max] = img_w
                gc_rec = run_geocalib(img_w, prior_focal=None)
                if gc_rec is not None:
                    geocalib_info = gc_rec
                    f_new = float(np.clip(gc_rec["f_geocalib"], 0.65 * f, 1.50 * f))
                    rectify_info["f_before"] = round(f, 1)
                    rectify_info["f_after"] = round(f_new, 1)
                    rectify_info["geocalib_after"] = gc_rec
                    f = f_new
                    info["f_px"] = f
                    _RAYS["box"] = (-cx_w / f, (ww - cx_w) / f, -cy_w / f, (hw - cy_w) / f)
                j["t"]["rectify"] = _lap("rectify")
                analyze_scene_vlm(j, v, tag="rect")
                if j.get("_vlm_tmp") is not None:
                    v = j.pop("_vlm_tmp")
                j["t"]["vlm_scene_rect"] = _lap("vlm_scene_rect")

        # Run Depth Anything V2 Large once on final img_w (L8_RELDEPTH=da3: Depth Anything 3 mono, isolated venv)
        # 12/11: on real photos with EXIF the relief weight is 0.20 and switching it off changed nothing visible
        # (A/B dv0, 6 photos) -> skip the model there unless L8_DAV2_PHOTO > 0 is asked for.
        skip_rel = (_norm_style(j["an"].get("style"), no_exif) == "photo" and (not no_exif or os.environ.get("L8_ARTEXIF", "0") != "1")
                    and float(os.environ.get("L8_DAV2_PHOTO", "0")) <= 0.0)
        if skip_rel:
            disp_dav2 = None
        elif os.environ.get("L8_RELDEPTH", "dav2") == "da3":
            disp_dav2 = predict_da3_disparity(img_w, od, n=768)
        else:
            disp_dav2 = predict_dav2_disparity(img_w, n=768)
        disp_dav2_cpu = disp_dav2.cpu() if disp_dav2 is not None else None
        del disp_dav2
        torch.cuda.empty_cache()
        j["t"]["dav2"] = _lap("dav2")

        # ---- Step 1: SAM 2.1 + VLM Review ----
        vlm_tag = "rect" if rectify_info is not None else ""
        sam = Sam()
        segment_vlm_objects(j, sam)
        j["t"]["sam_init"] = _lap("sam_init")

        review_vlm_objects(j, v, tag=vlm_tag)
        j["t"]["vlm_review"] = _lap("vlm_review")
        if v is not None:
            v.release()
        if j.get("_vlm_tmp") is not None:
            j.pop("_vlm_tmp").release()
        _trim()

        j["front_opaque"] = add_front_opaque_for_glass(j, sam)
        frame_cut_small_to_bg(j)
        segment_heads(j, sam)
        j["head_log"] = verify_heads(j, sam)
        j["t"]["heads"] = _lap("heads")
        sam.cpu()
        _trim()

        # ---- Step 2: Whole-image SHARP + Transparent Dual-Surface + Deep-Receding Span Gate + Promotion ----
        model = core.load_model()
        gw = core.predict(model, img_w, f, cx=cx_w, cy=cy_w)
        zw, n = zgrid(gw)
        if os.environ.get("L8_TTA", "0") == "1":
            # L8 v6 test (12/11) TTA: a second SHARP pass on the mirrored photo, mirrored back; the depth TARGET used
            # for object/background alignment is the geometric mean of the two (Gaussians still come from pass 1).
            g_f = core.predict(model, np.ascontiguousarray(img_w[:, ::-1]), f, cx=float(ww) - cx_w, cy=cy_w)
            z_f = torch.flip(zgrid(g_f)[0], dims=[1])
            del g_f
            j["tta"] = {"rel_diff_med_%": round(100.0 * float(((z_f - zw).abs() / zw.clamp(min=1e-4)).median()), 2),
                        "rel_diff_p90_%": round(100.0 * float(((z_f - zw).abs() / zw.clamp(min=1e-4)).quantile(0.9)), 2)}
            zw = torch.sqrt(zw.clamp(min=1e-4) * z_f.clamp(min=1e-4))
            print(slug, "TTA", j["tta"], flush=True)
        j["t"]["sharp_whole"] = _lap("sharp_whole")
        model.cpu()
        torch.cuda.empty_cache()
        gw_orig_cpu = gw.to("cpu")

        # Module 2: Automatic Multi-Instance Transparent / Reflective Dual-Surface Decomposition
        glass_pack: dict | None = None
        glass_keys = [k for k in j["obj"] if j["obj"][k].get("is_glass") and j["obj"][k]["m"].mean() > 0.002] if USE_GLASS else []
        if glass_keys:
            import m1_glass as MG
            # L6 rule 4a: a transparent object's region never contains an opaque object standing IN FRONT of it
            # (e.g. a passer-by at the frame edge): such pixels are not seen through the film, so they are cut out
            # of the glass mask and stay their own opaque layer.
            zw_np_g = zw.cpu().numpy()
            for gk in glass_keys:
                mg_ = j["obj"][gk]["m"]
                # only things the VLM placed IN FRONT of the glass: SHARP's depth on a clear film is the scene seen
                # through it, so people under the umbrella can look "nearer" than the film and must not be cut out
                others = [k for k in j.get("front_opaque", []) if k in j["obj"] and k != gk]
                own = mg_.copy()
                for k in others:
                    own &= ~j["obj"][k]["m"]
                if own.sum() < 200:
                    continue
                z_glass = float(np.median(zw_np_g[gridm(own, n).cpu().numpy()]))
                for k in others:
                    ov_ = mg_ & j["obj"][k]["m"]
                    if ov_.sum() < 200:
                        continue
                    z_k = float(np.median(zw_np_g[gridm(j["obj"][k]["m"], n).cpu().numpy()]))
                    if z_k < 0.92 * z_glass:
                        j["obj"][gk]["m"] = mg_ & ~ndimage.binary_dilation(j["obj"][k]["m"], iterations=3)
                        mg_ = j["obj"][gk]["m"]
                        print(f"{slug} glass {gk}: cut out nearer opaque {k} (z {z_k:.2f} < glass {z_glass:.2f})", flush=True)
            glass_pack = decompose_transparent_layers(j, gw, zw, n, f, cx_w, cy_w, glass_keys)
            for gk in glass_keys:
                del j["obj"][gk]
            img_w = glass_pack["img_behind"]
            j["img_w"] = img_w
            model.cuda()
            gw = core.predict(model, img_w, f, cx=cx_w, cy=cy_w)
            zw, n = zgrid(gw)
            model.cpu()
            torch.cuda.empty_cache()
            # Replace behind-glass non-solid depth with smooth 1/z harmonic fill from outside glass+solids
            # (prevents faint residual reflections on img_behind from pulling distant street forward onto the umbrella!)
            gl_any = torch.zeros((n, n), dtype=torch.bool, device="cuda")
            for gk in glass_pack["keys"]:
                gl_any |= gridm(glass_pack["M"][gk], n)
            sol_g = torch.zeros((n, n), dtype=torch.bool, device="cuda")
            for sk in j["obj"]:
                sol_g |= gridm(j["obj"][sk]["m"], n)
            sol_dil = F.max_pool2d(sol_g.float()[None, None], 5, 1, 2)[0, 0] > 0.5
            known_bg = (~gl_any) & (~sol_dil)
            if int(known_bg.sum()) > 100:
                inv_bg_g = harmonic_fill(1.0 / zw.clamp(min=0.05), known_bg)
                z_bg_g = (1.0 / inv_bg_g.clamp(min=1e-4)).clamp(min=0.05, max=zw.max() * 1.5)
                zw = torch.where(gl_any & (~sol_g), torch.maximum(zw, z_bg_g), zw)
            # Enforce behind-glass depth strictly behind each front glass dome
            for gk in glass_pack["keys"]:
                mg_k = gridm(glass_pack["M"][gk], n)
                zf_k = glass_pack["Zf"][gk].to("cuda")
                zw = torch.where(mg_k, torch.maximum(zw, MG.BEHIND * zf_k), zw)
            j["t"]["glass_decomp"] = _lap("glass_decomp")

        # Module 4: Deep-Receding / Open-Arch Span Gate + Porous IQR Guard
        # Keeps multi-depth colonnades/tunnels/receding arches in SHARP's continuous 3D background instead of
        # tearing them with single-layer slicing, and blocks re-promoting pieces of the dropped structure!
        Lz_np = torch.log(zw.clamp(min=1e-4)).cpu().numpy()
        dropped_deep_mask = np.zeros((hw, ww), bool)
        dropped_bases: set[str] = set()
        for k_chk in list(j["obj"]):
            if j["obj"][k_chk].get("is_glass"):
                continue
            m_chk = j["obj"][k_chk]["m"]
            mg_chk = gridm(m_chk, n).cpu().numpy()
            area_chk = float(m_chk.mean())
            if mg_chk.sum() > 50 and area_chk > 0.05:
                iqr_chk = float(np.percentile(Lz_np[mg_chk], 75) - np.percentile(Lz_np[mg_chk], 25))
                span_chk = float(np.percentile(Lz_np[mg_chk], 90) - np.percentile(Lz_np[mg_chk], 10))
                ys_c, xs_c = np.nonzero(m_chk)
                bbox_fill = float(m_chk.sum()) / max(1.0, float((ys_c.max() - ys_c.min() + 1) * (xs_c.max() - xs_c.min() + 1)))
                print(f"{slug} depth-span check {k_chk}: area={100*area_chk:.1f}% iqr={iqr_chk:.2f} span90_10={span_chk:.2f} fill={bbox_fill:.2f}", flush=True)
                # 12/12 v8: an organic subject (animal, person) seen close up naturally spans a lot of depth (snout to
                # body); only the arch/colonnade/wall tests apply to rigid structures. Organic: drop only if porous.
                org_chk = str(j["obj"][k_chk]["o"].get("shape") or "rigid").lower() == "organic" and os.environ.get("L8_ORGDEEP", "1") == "1"
                if iqr_chk > 0.45 or (not org_chk and ((area_chk > 0.08 and span_chk > 0.45) or (area_chk > 0.10 and bbox_fill < 0.40 and span_chk > 0.35))):
                    print(f"{slug} dropped deep/porous/arch mask -> bg: {k_chk}", flush=True)
                    dropped_deep_mask |= ndimage.binary_dilation(m_chk, iterations=max(16, round(0.08 * max(ww, hw))))
                    dropped_bases.add(re.sub(r"_\d+$", "", k_chk).strip().lower())
                    del j["obj"][k_chk]
        if dropped_bases:
            for k_sib in list(j["obj"]):
                if j["obj"][k_sib].get("is_glass"):
                    continue
                if re.sub(r"_\d+$", "", k_sib).strip().lower() in dropped_bases:
                    print(f"{slug} dropped repeated colonnade sibling -> bg: {k_sib}", flush=True)
                    dropped_deep_mask |= ndimage.binary_dilation(j["obj"][k_sib]["m"], iterations=max(16, round(0.08 * max(ww, hw))))
                    del j["obj"][k_sib]

        fill_object_depth_holes(j, zw, n)
        merged_bases = merge_dedicated_bases(j, zw, n)
        sam.cuda()
        promoted_near = promote_foreground_near_occluders(j, zw, n, sam, excl_extra=dropped_deep_mask)
        promoted_mid = promote_midground_occluders(j, zw, n, sam, excl_extra=dropped_deep_mask)
        promoted = promoted_near + promoted_mid
        j["t"]["promote"] = _lap("promote")

        order, taken = fix_seams_and_order(j, zw, n)
        obj = j["obj"]
        # M1 (L8): soft edges. Narrow-band closed-form alpha + decontaminated colour per object (crisp edges stay
        # crisp); a wide-band alpha on the union only decides how much of the plate is cut out (thin strands too).
        M1 = os.environ.get("L8_M1", "0") == "1"
        m1_wide = None
        if M1 and taken.any():
            import m1_matting as MM
            t_m1 = time.time()
            for k in order:
                vis_k = obj[k]["vis"]
                ys_, xs_ = np.nonzero(vis_k)
                mg = max(16, round(0.03 * max(ww, hw)))
                y0_, y1_ = max(0, ys_.min() - mg), min(hw, ys_.max() + mg + 1)
                x0_, x1_ = max(0, xs_.min() - mg), min(ww, xs_.max() + mg + 1)
                a_c, F_c, st_c = MM.soft_matte(img_w[y0_:y1_, x0_:x1_], vis_k[y0_:y1_, x0_:x1_],
                                               work=round(1536 * max(y1_ - y0_, x1_ - x0_) / max(ww, hw)), band=0.006 * max(ww, hw) / max(y1_ - y0_, x1_ - x0_))
                a_k = vis_k.astype(np.float32)
                a_k[y0_:y1_, x0_:x1_] = np.where(vis_k[y0_:y1_, x0_:x1_], a_c, 0.0)  # alpha only softens INSIDE vis
                F_k = img_w.copy()
                F_k[y0_:y1_, x0_:x1_] = F_c
                obj[k]["alpha"], obj[k]["F"] = a_k, F_k
                obj[k]["m1"] = st_c
            a_w, _, st_w = MM.soft_matte(img_w, taken, work=1536, band=0.025, floor=0.12)
            m1_wide = (a_w > 0.12) & ~taken
            j["m1"] = {"wide": st_w, "extra_hole_%": round(100 * float(m1_wide.mean()), 3), "s": round(time.time() - t_m1, 1)}
            print(f"{slug} M1 matting: {j['m1']}", flush=True)

        gw_cpu = gw.to("cpu")
        zw_cpu = zw.cpu()
        del gw, zw
        sam.cpu()
        torch.cuda.empty_cache()
        _trim()

        # ---- Step 3: High-Res Crisp Background Plate + Two-Strip Outpaint + Zero-Crack Underlap/Amodal ----
        style = _norm_style(j["an"].get("style"), no_exif)
        bgd_raw = str(j["an"].get("background") or "the surrounding empty background")
        # Generic FLUX prompt hygiene: strip any "behind/around/without the <object>" phrases so FLUX never hallucinates foreground subjects into the empty background!
        bgd = re.sub(r"\b(?:behind|around|without|near|underneath|under|in front of|next to)\s+(?:the\s+)?[a-zA-Z0-9_-]+(?:\s+[a-zA-Z0-9_-]+){0,2}", "", bgd_raw, flags=re.IGNORECASE)
        bgd = re.sub(r"\s{2,}", " ", bgd).strip(" ,.")
        if len(bgd) < 8:
            bgd = "the surrounding empty background"
        b_ext = str(j["an"].get("border_extensions") or "").strip()
        # Split border_extensions into left-only vs right-only sentences so Left strip never leaks into Right strip!
        sents = [s.strip() for s in re.split(r"(?<=[.!?;])\s+", b_ext) if s.strip()]
        b_ext_L = " ".join(s for s in sents if ("left" in s.lower()) or ("right" not in s.lower())).strip()
        b_ext_R = " ".join(s for s in sents if ("right" in s.lower()) or ("left" not in s.lower())).strip()
        style_tag = "crisp anime illustration" if style == "illustration" else "sharp realistic photograph, natural texture and contrast"
        prompts = {
            "bg": f"Empty open unobstructed {bgd}. {style_tag}, exact matching color, contrast and lighting, clean empty background.",
            "pad_L": (
                f"Wide open continuous {bgd}. "
                + (f"Continuing the frame edge, from top to bottom: {j['edge_bands']['L']}. " if j.get("edge_bands", {}).get("L") else "")
                + (f"{b_ext_L} " if b_ext_L else "")
                + f"{style_tag}, matching perspective and natural lighting, seamless wide view."
            ),
            "pad_R": (
                f"Wide open continuous {bgd}. "
                + (f"Continuing the frame edge, from top to bottom: {j['edge_bands']['R']}. " if j.get("edge_bands", {}).get("R") else "")
                + (f"{b_ext_R} " if b_ext_R else "")
                + f"{style_tag}, matching perspective and natural lighting, seamless wide view."
            ),
        }
        for k in order:
            prompts[f"obj/{k}"] = f"complete {k}, {obj[k]['o'].get('appearance', '')}, {style_tag}, solid continuous surface."
            hp = (j.get("occl") or {}).get(k, {}).get("hidden_part")
            if RIGIDAMODAL and hp:
                prompts[f"obj/{k}"] = (f"the complete {k}, {obj[k]['o'].get('appearance', '')}; the part that continues "
                                       f"here: {hp}. {style_tag}, same lighting and perspective, clean straight edges.")

        for k in order:
            bk = (j.get("behind") or {}).get(k)
            if bk:
                prompts[f"behind/{k}"] = (f"{bk}. {style_tag}, exact matching colour, contrast and lighting, continuous "
                                          f"texture and straight lines, empty background, nothing else.")
        emb = F1.embed(prompts)
        j["t"]["embed"] = _lap("embed")
        _trim()

        # 3a. LaMa-768 object removal for large plate holes (768 ensures full receptive field across wide holes with zero grey ghost!)
        r_pl = max(8, round(0.025 * max(ww, hw)))
        U = ndimage.binary_dilation(taken, iterations=r_pl) if taken.any() else np.zeros((hw, ww), bool)
        if m1_wide is not None:
            U |= ndimage.binary_dilation(m1_wide, iterations=max(2, round(0.002 * max(ww, hw))))
        if os.environ.get("L8_BORDK", "1") == "1" and U.any():
            # L8 v3 (12/11) BORDK: a RIGID object cut by the left/right frame edge (table top, counter, bench, wall)
            # keeps its own pixels in the plate inside a parallax-wide band at that edge, so the orbit reveals the
            # same surface (at plate depth) instead of the wall behind it, which showed as a gap/step at the edge.
            bw = max(8, round(0.06 * ww))
            keepb = np.zeros((hw, ww), bool)
            for k in order:
                sh_k = str(obj[k]["o"].get("shape") or "rigid").lower()
                if sh_k == "organic" or obj[k].get("promoted"):
                    continue
                vk = obj[k]["vis"]
                e_px = max(3, round(0.006 * ww))  # SAM masks stop a few px short of the frame edge
                for side in (slice(0, e_px), slice(ww - e_px, ww)):
                    rows = int(vk[:, side].any(1).sum())
                    if rows >= 0.5 * max(1, int(vk.any(1).sum())):
                        band = np.zeros((hw, ww), bool)
                        band[:, side.start if side.start == 0 else ww - bw:bw if side.start == 0 else ww] = True
                        keepb |= vk & band
                        j.setdefault("bordk", []).append([k, "L" if side.start == 0 else "R"])
            if keepb.any():
                U &= ~ndimage.binary_erosion(keepb, iterations=2)
        plate_lama = inp.lama_inpaint(img_w, U, max_side=768) if U.any() else img_w.copy()

        # 3b. Pre-compute Zero-Crack Underlap texture (LaMa-1024) for 3D-PROXIMATE contacting/supporting objects
        underlap_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        r_er = max(6, round(0.006 * max(ww, hw)))
        # L6 rule 1: an underlap lip is only grown under a nearer object that really TOUCHES this one in 3D
        # (depths measured on both sides of the shared seam agree within 10%, or a support relation), and only
        # as wide as the +/-DEG orbit can ever reveal between the two seam depths (parallax), never a fixed 4.5%.
        L_px = max(ww, hw)
        zg_np = zw_cpu.numpy()
        n_g = zg_np.shape[0]
        if AUTOCAM or slug not in z1runs:
            cam_auto = auto_camera(j, zw_cpu.cuda(), n, f)
            print(f"{slug} M0 auto camera: subject={cam_auto['subject']} P={[round(x, 3) for x in cam_auto['P'][:3]]} scores={cam_auto['scores']}", flush=True)
            r_cam_u = {"P_sA": cam_auto["P"], "degs": cam_auto["degs"], "_auto": True}
            fk_u = 1.0
        else:
            r_cam_u = z1runs[slug]
            fk_u = fk
        P_u = r_cam_u.get("P_sA") or r_cam_u.get("P_s12")
        z_piv = float(P_u[2]) * fk_u if P_u else float(np.median(zg_np))
        th_orb = float(np.radians(DEG))

        def _seam_med(a_m: np.ndarray, dist_b: np.ndarray) -> float | None:
            band = a_m & (dist_b > 0.004 * L_px) & (dist_b <= 0.02 * L_px)
            ys_b, xs_b = np.nonzero(band)
            if len(ys_b) < 30:
                return None
            return float(np.median(zg_np[np.minimum(n_g - 1, ys_b * n_g // hw), np.minimum(n_g - 1, xs_b * n_g // ww)]))

        dist_vis = {k: ndimage.distance_transform_edt(~obj[k]["vis"]) for k in order}
        for idx_k, k in enumerate(order):
            vis_k = obj[k]["vis"]
            nearer_vis = np.zeros((hw, ww), bool)
            occ_band = np.zeros((hw, ww), bool)
            par_px = 0.0
            checks = []
            for k2 in order[:idx_k]:
                if int((vis_k & (dist_vis[k2] <= 0.01 * L_px)).sum()) < 50:
                    continue  # not even adjacent in the image
                sup = obj[k2].get("supported_by") == k or obj[k].get("supported_by") == k2
                za = _seam_med(vis_k, dist_vis[k2])
                zb = _seam_med(obj[k2]["vis"], dist_vis[k])
                lg = abs(np.log(za / zb)) if (za and zb) else 9.0
                touching = sup or lg < 0.10
                checks.append([k2, round(za or -1, 3), round(zb or -1, 3), round(float(lg), 3), bool(touching)])
                # L8 v2 (12/11) OCCU: a nearer object that merely OCCLUDES this one (big depth gap, e.g. a laptop
                # behind a bouquet) also gets the self-texture underlap band, else the side view shows the plate
                # through a "bite" in the back object. Band width still follows the parallax, capped at r_old.
                occu = (not touching) and os.environ.get("L8_OCCU", "1") == "1" \
                    and str(obj[k]["o"].get("shape") or "rigid").lower() != "organic"
                if occu:
                    # rigid back object: the band may only continue it INSIDE its own convex hull (never grows a
                    # new protrusion past a straight edge); organic ones keep their generative amodal path
                    if "_hull" not in obj[k]:
                        obj[k]["_hull"] = _hull_mask(vis_k)
                    occ_band |= obj[k2]["vis"] & obj[k]["_hull"]
                    if za and zb:
                        par_px = max(par_px, f * th_orb * z_piv * abs(1.0 / za - 1.0 / zb))
                if touching:
                    nearer_vis |= obj[k2]["vis"]
                    if za and zb:
                        par_px = max(par_px, f * th_orb * z_piv * abs(1.0 / za - 1.0 / zb))
            obj[k]["contact_check"] = checks
            obj[k]["_par"] = par_px
            if checks:
                print(f"{slug} contact check {k}: {checks}", flush=True)
            obj[k].pop("_hull", None)
            nearer_vis |= occ_band
            if not nearer_vis.any():
                continue
            sh_k = str(obj[k]["o"].get("shape") or "rigid").lower()
            r_old = max(14, round((0.018 if sh_k == "organic" else 0.045) * L_px))
            r_under = int(np.clip(1.5 * par_px + 0.006 * L_px, 0.008 * L_px, r_old))
            touch_u = ndimage.binary_dilation(vis_k, iterations=r_under) & nearer_vis
            if touch_u.sum() > 80:
                ext_m = vis_k | touch_u
                ys, xs = np.nonzero(ext_m)
                pad_c = max(24, r_under * 2)
                y0, y1 = max(0, int(ys.min()) - pad_c), min(hw, int(ys.max()) + pad_c)
                x0, x1 = max(0, int(xs.min()) - pad_c), min(ww, int(xs.max()) + pad_c)
                sub_vis = vis_k[y0:y1, x0:x1]
                sub_hole = touch_u[y0:y1, x0:x1]
                near_seam = ndimage.binary_dilation(sub_hole, iterations=r_er + 2)
                sub_core = sub_vis & ~near_seam
                if sub_core.sum() < 120:
                    sub_core = erode(sub_vis, max(2, r_er // 2))
                if sub_core.sum() < 80:
                    sub_core = sub_vis
                inpaint_m = sub_hole | (sub_vis & ~sub_core)
                sub_img = nearest_fill(img_w[y0:y1, x0:x1], ~sub_core)
                sub_filled = inp.lama_inpaint(sub_img, inpaint_m, max_side=1024)
                full_fill = img_w.copy()
                full_fill[y0:y1, x0:x1] = sub_filled
                underlap_data[k] = (touch_u, full_fill)

        inp._LAMA = None
        torch.cuda.empty_cache()
        _trim()

        plate_k = None
        if U.any() and os.environ.get("L8_PLATE", "f1") == "klein":
            # M2 (L8 12/11): the plate is generated FROM NOISE by FLUX.2 Klein (strength 1.0, 4 steps) instead of a
            # FLUX.1 SDEdit of the LaMa init -- SDEdit keeps the init's grey silhouette and blur (Kumamon slab, cake
            # remnants); from noise the fence/paving/box continue.  Klein's colour drift is removed by self-calibration
            # on the known ring (klein_cal), which is what showed the object's outline as a lighter/darker figure.
            import flux_fill as FK
            import klein_cal as KC
            emb_k = FK.embed({"bg": prompts["bg"]})
            _trim()
            g_k = KC.calibrate(FK.Gen(), log=j.setdefault("klein_cal", []))
            plate_k = g_k.fill(plate_lama, U, emb_k["bg"], strength=1.0, ref=None, seed=0, long=1280, steps=4)
            g_k.release() if hasattr(g_k, "release") else None
            del g_k, emb_k
            torch.cuda.empty_cache()
            _trim()
            j["t"]["plate_klein"] = _lap("plate_klein")

        gen = F1.Fill()
        j["t"]["gen_load"] = _lap("gen_load")

        # 3c. Full-context high-strength plate refinement (eliminates LaMa grey silhouette ghosts & crop seams!)
        if U.any():
            plate_str = 0.88 if (U.mean() > 0.45 and style != "illustration") else (0.84 if style == "illustration" else 0.82)
            plate_guid = 30.0 if plate_str >= 0.85 else 26.0
            if plate_k is not None:
                plate = plate_k
            else:
                plate = gen.fill(plate_lama, U, emb["bg"], long=1280, steps=18, guidance=plate_guid, seed=0, strength=plate_str)
            # L7 (12/10): the local tone match is OFF for the plate. Its gain/shift fields are confident only near the
            # mask edge, so they printed the removed object's outline into the plate as a pale/rainbow silhouette
            # (fox head on the white wall, light shafts in the cake box) -- stage1/plate_*.jpg A/B.
            if os.environ.get("L8_SMALLLAMA", "1") == "1":
                # L8 v4 (12/11) SMALLLAMA: on a SMALL removal hole the generator re-draws the object it was asked to
                # remove (example: a second swimmer beside the real one at +/-8 deg); LaMa cannot invent objects and
                # its blur is harmless at that size, so small hole components keep the LaMa plate.
                lab_u, n_u = ndimage.label(U)
                if n_u:
                    sz = ndimage.sum(np.ones_like(U, np.float32), lab_u, index=np.arange(1, n_u + 1))
                    small = np.isin(lab_u, 1 + np.nonzero(sz < 0.02 * U.size)[0])
                    base_s = plate_lama
                    if os.environ.get("L8_SMALLCROP", "1") == "1" and small.any():
                        # L8 v6 (12/11) SMALLCROP: the whole-frame LaMa runs at 768 px, so behind a small object
                        # (example: 3.3x downscale) it leaves a soft darker body-shaped smudge; at the turned
                        # views that smudge sits beside the real object at another depth and reads as the object
                        # being stretched / doubled.  Re-run LaMa on a crop around each small hole at near-native
                        # resolution so the fill is the surrounding texture, not a blurred silhouette.
                        base_s = plate_lama.copy()
                        for ci in 1 + np.nonzero(sz < 0.02 * U.size)[0]:
                            ys_c, xs_c = np.nonzero(lab_u == ci)
                            mg = max(48, int(0.8 * max(np.ptp(ys_c), np.ptp(xs_c))))
                            y0c, y1c = max(0, ys_c.min() - mg), min(hw, ys_c.max() + mg + 1)
                            x0c, x1c = max(0, xs_c.min() - mg), min(ww, xs_c.max() + mg + 1)
                            mc = U[y0c:y1c, x0c:x1c]
                            fc = inp.lama_inpaint(np.ascontiguousarray(img_w[y0c:y1c, x0c:x1c]), mc, max_side=1024)
                            sel = (lab_u[y0c:y1c, x0c:x1c] == ci)[..., None]
                            base_s[y0c:y1c, x0c:x1c] = np.where(sel, fc, base_s[y0c:y1c, x0c:x1c])
                        inp._LAMA = None
                        torch.cuda.empty_cache()
                    plate = np.where(small[..., None], base_s, plate)
                    j["small_lama_%"] = round(100.0 * float(small.mean()), 2)
            if os.environ.get("L9_PLATEJUDGE", "0") == "1" and plate_k is None:
                plate, gen = judge_plate(plate, plate_lama, img_w, U, taken, gen, emb, ww, hw, j,
                                    {k: obj[k]["vis"] for k in order if "vis" in obj[k]})
            if os.environ.get("L6_LAB", "0") == "1":
                plate = match_local_lab(plate, img_w, U)
            elif os.environ.get("L7_PLATE_TONE", "0") == "1":
                plate = match_local_tone_and_contrast(plate, img_w, U)
            r_keep = max(2, round(0.004 * max(ww, hw)))
            inner_u = ndimage.binary_dilation(taken, iterations=r_keep)
            dd_u = ndimage.distance_transform_edt(~inner_u)
            a_u = np.clip(1.0 - dd_u / max(1.0, 2.5 * r_keep), 0.0, 1.0)[..., None] * U[..., None]
            a_u = np.maximum(a_u, inner_u[..., None])
            plate = (a_u * plate + (1.0 - a_u) * img_w).round().astype(np.uint8)
        else:
            plate = img_w.copy()
        j["t"]["fill_plate"] = _lap("fill_plate")

        # 3d. Two-Strip Left/Right High-Res Outpainting with side-specific prompts (~1.8x sharper, zero left-to-right ghost!)
        hx, hy = np.arctan(ww / (2 * f)), np.arctan(hw / (2 * f))
        pl = int(np.clip(f * np.tan(min(hx + np.radians(DEG + 3), np.radians(78))) - ww / 2, 0.12 * ww, 0.45 * ww))
        pt = int(np.clip(f * np.tan(min(hy + np.radians(4), np.radians(78))) - hw / 2, 0.04 * hw, 0.18 * hw))
        WE, HE = ww + 2 * pl, hw + 2 * pt
        imgE = np.pad(plate, ((pt, pt), (pl, pl), (0, 0)), mode="edge")
        pad = np.ones((HE, WE), bool)
        pad[pt:pt + hw, pl:pl + ww] = False
        bd = max(12, round(0.03 * max(ww, hw)))
        ring = np.zeros((HE, WE), bool)
        ring[pt:pt + hw, pl:pl + ww] = True
        ring[pt + bd:pt + hw - bd, pl + bd:pl + ww - bd] = False
        # L7 (12/10): outpaint ONLY outside the photo. Regenerating the 3% ring inside the border and cross-fading it
        # back put FLUX light leaks / haze along the frame edge (duo purple stripe, torii fog column) -- stage1/pad_*.
        PAD_RING = os.environ.get("L7_PAD_RING", "0") == "1"
        ME = (pad | (ring & ~np.pad(U, ((pt, pt), (pl, pl))))) if PAD_RING else pad

        xL = min(WE, pl + int(0.55 * ww))
        xR = max(0, pl + int(0.45 * ww))
        # L8 v6 (12/11) PADPICK: an outpainted strip sometimes starts a different scene (grey wall beside a pink
        # tablecloth, deep-blue sky with cliffs beside a flat anime sky). Score each strip by how far the mean colour of
        # the band next to the photo drifts from the photo's own border band (10 row bins, median CIELAB dE); if it
        # drifts past PAD_T, try up to two more seeds and keep the most continuous one.
        bw_d = max(8, int(0.10 * ww))

        def _pad_drift(pX, side):
            Wx = pX.shape[1]
            rows = slice(pt, pt + hw)
            if side == "L":
                ph, pdd = pX[rows, pl:pl + bw_d], pX[rows, max(0, pl - 2 * bw_d):pl]
            else:
                ph, pdd = pX[rows, Wx - pl - bw_d:Wx - pl], pX[rows, Wx - pl:min(Wx, Wx - pl + 2 * bw_d)]

            def lab(x):
                q = _srgb_to_lab8(np.ascontiguousarray(x[::4, ::4])).astype(np.float32)
                q[..., 0] /= 2.55
                q[..., 1:] -= 128.0
                return q
            A, B = lab(ph), lab(pdd)
            nb = 10
            dd = [float(np.linalg.norm(A[i * A.shape[0] // nb:(i + 1) * A.shape[0] // nb].reshape(-1, 3).mean(0)
                                       - B[i * B.shape[0] // nb:(i + 1) * B.shape[0] // nb].reshape(-1, 3).mean(0)))
                  for i in range(nb)]
            return float(np.median(dd))

        PADPICK = os.environ.get("L8_PADPICK", "0") == "1"  # 12/11 rejected: no gain, illu_face grew an extra figure
        PAD_T = float(os.environ.get("L8_PAD_T", "6.0"))
        j["padpick"] = {}

        # L8 v6 test (12/11) PADLAMA: like the plate, the side strips start from a LaMa continuation of the photo and
        # FLUX repaints them at L8_PADSTR (<1), so the strip keeps the photo's colour layout instead of starting a new scene.
        PADLAMA = os.environ.get("L8_PADLAMA", "0") == "1"
        pad_str = float(os.environ.get("L8_PADSTR", "0.8")) if PADLAMA else 1.0
        if PADLAMA:
            base_E = inp.lama_inpaint(imgE, ME, max_side=768)
            imgE = np.where(ME[..., None], base_E, imgE)
            del base_E

        def _gen_side(side, img_s, m_s, e_s, seed0):
            best, tries = None, []
            for sd in [seed0] + ([seed0 + 2, seed0 + 4] if PADPICK else []):
                o_s = gen.fill(img_s, m_s, e_s, long=1280, steps=int(os.environ.get("L8_PADSTEPS", "12")), guidance=28.0, seed=sd, strength=pad_str)
                dr = _pad_drift(o_s, side)
                tries.append(round(dr, 1))
                if best is None or dr < best[0]:
                    best = (dr, o_s, sd)
                if dr <= PAD_T:
                    break
            j["padpick"][side] = {"tries": tries, "seed": best[2]}
            return best[1]

        pL = _gen_side("L", np.ascontiguousarray(imgE[:, :xL]), ME[:, :xL], emb["pad_L"], 0)
        pR = _gen_side("R", np.ascontiguousarray(imgE[:, xR:]), ME[:, xR:], emb["pad_R"], 1)
        print(slug, "padpick", j["padpick"], flush=True)
        plateE = np.empty_like(imgE)
        plateE[:, :xR] = pL[:, :xR]
        plateE[:, xL:] = pR[:, xL - xR:]
        if xL > xR:
            t_bl = np.linspace(0.0, 1.0, xL - xR, dtype=np.float32)[None, :, None]
            plateE[:, xR:xL] = ((1.0 - t_bl) * pL[:, xR:xL] + t_bl * pR[:, :xL - xR]).round().astype(np.uint8)
        del pL, pR
        if os.environ.get("L6_LAB_PAD", "0") == "1":  # 12/09 off: pink seam stripe at frame border (duo). outpainted strips: match lightness / colour cast to the frame border
            plateE = match_local_lab(plateE, imgE, pad)
        j["t"]["fill_pad"] = _lap("fill_pad")

        # Seamless smooth feathering across the 3% frame-border ring (eliminates any rectangular border seam!)
        if PAD_RING:
            dist_out = ndimage.distance_transform_edt(~pad)
            a_fr = np.clip(dist_out / max(1.0, float(bd)), 0.0, 1.0)[pt:pt + hw, pl:pl + ww, None]
            plateE[pt:pt + hw, pl:pl + ww] = (
                a_fr * plate.astype(np.float32) + (1.0 - a_fr) * plateE[pt:pt + hw, pl:pl + ww].astype(np.float32)
            ).round().astype(np.uint8)
        else:
            # gradient-domain style seam: the outpaint keeps its texture, a smooth colour offset (decaying into the
            # pad) makes its local mean equal the photo's right at the border
            plateE = seam_offset(plateE, pt, pl, hw, ww)
        Image.fromarray(plateE).save(od / "plate.jpg", quality=92)

        # 3c. Amodal completion for genuinely occluded non-supporting horizontal overlaps + Zero-Crack Underlap Lip!
        r_core = max(2, round(0.01 * max(ww, hw)))
        pics = {}
        for idx_k, k in enumerate(order):
            d = obj[k]
            vis = d["vis"]
            occluders = np.zeros((hw, ww), bool)
            for k2 in order[:idx_k]:
                if obj[k2].get("supported_by") == k:
                    continue
                ys2, _ = np.nonzero(obj[k2]["vis"])
                ys1, _ = np.nonzero(vis)
                if len(ys2) > 0 and len(ys1) > 0:
                    if np.median(ys2) < np.percentile(ys1, 15) and abs(np.log(max(1e-4, obj[k2]["dist"]) / max(1e-4, d["dist"]))) < 0.14:
                        continue
                occluders |= obj[k2]["vis"]

            ys, xs = np.nonzero(vis)
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            gx, gy = max(8, int(0.18 * (x1 - x0))), max(4, int(0.05 * (y1 - y0)))
            box = np.zeros((hw, ww), bool)
            box[max(0, y0 - gy):min(hw, y1 + gy + 1), max(0, x0 - gx):min(ww, x1 + gx + 1)] = True
            touch = ndimage.binary_dilation(vis, iterations=max(2, r_core)) & occluders
            occ = (ndimage.binary_dilation(occluders, iterations=2) & box) if touch.sum() > 40 else np.zeros_like(vis)

            canvas = plate.copy()
            canvas[vis] = (d["F"] if "F" in d else img_w)[vis]
            amodal = vis.copy()
            d["hidden_%"] = 0.0

            # Always apply clean texture-matched underlap lip first (closes support/contact cracks at ±8°!)
            if k in underlap_data:
                ul_mask, ul_img = underlap_data[k]
                amodal = amodal | ul_mask
                canvas[ul_mask] = ul_img[ul_mask]
                d["underlap_%"] = round(100.0 * float(ul_mask.sum()) / max(1, vis.sum()), 1)

            # Only run FLUX generative amodal for genuinely large occluded ORGANIC subjects (e.g. person behind
            # person) beyond the clean LaMa underlap; rigid structures use pure eroded self-texture underlap only!
            ul_m = underlap_data[k][0] if k in underlap_data else np.zeros_like(vis)
            extra_occ = occ & ~ul_m
            sh_k = str(d["o"].get("shape") or "rigid").lower()
            par_k = float(d.pop("_par", 0.0))
            rig_reg = None
            if RIGIDAMODAL and (not d.get("promoted")) and sh_k != "organic" and occ.any() and k in (j.get("occl") or {}):
                # L8 v6 (12/11) RIGIDAMODAL: a rigid object partly hidden by a nearer one (laptop behind the tulips)
                # only got the LaMa self-texture underlap, kept inside its visible hull -> at the extreme views the
                # revealed part was a torn white patch, not the rest of the laptop.  Generate its continuation, but
                # ONLY in the strip the max orbit can reveal (parallax-wide band next to the visible part); SAM on
                # the result keeps what joins the object, so nothing new grows outside that strip.
                r_band = int(np.clip(1.5 * par_k + 0.01 * L_px, 0.015 * L_px, 0.12 * L_px))
                if os.environ.get("L8_RIGIDFULL", "1") == "1":
                    # v2: the band cut the laptop's continuation in a jagged line still visible at -16 deg; the
                    # whole occluded part inside the object's box is generated, SAM keeps what joins the object
                    rig_reg = occ.copy()
                else:
                    rig_reg = occ & ndimage.binary_dilation(vis, iterations=r_band)
                if rig_reg.sum() > 0.002 * ww * hw:
                    # v2: the object's own pixels next to the occluder carry its anti-aliased edge colour (yellow
                    # tulip outlines on the grey laptop); regenerate that thin ring too
                    r_ring = max(3, round(0.003 * L_px))
                    ring_k = vis & ndimage.binary_dilation(occluders, iterations=r_ring)
                    d["_ring"] = ring_k
                    rig_reg = rig_reg | ring_k
                    extra_occ = rig_reg
                    d["rigid_amodal_band_px"] = r_band
                    j.setdefault("rigid", {})[k] = {"band_px": r_band, "ring_px": r_ring, "region_%": round(100.0 * float(rig_reg.sum()) / max(1, vis.sum()), 1)}
                else:
                    rig_reg = None
            if (not d.get("promoted")) and (sh_k == "organic" or rig_reg is not None) and extra_occ.sum() > (0.015 if rig_reg is None else 0.002) * ww * hw:
                init = canvas.copy()
                init[extra_occ] = nearest_fill(np.where(vis[..., None], img_w, 0).astype(np.uint8), ~vis)[extra_occ]
                d["_comp"] = fill_crop(gen, init, extra_occ, emb[f"obj/{k}"], strength=1.0, seed=0, cap=1024, steps=18)
                d["_occ"] = extra_occ
            d["amodal"] = amodal
            pics[k] = canvas
        j["t"]["amodal_gen"] = _lap("amodal_gen")

        gen.release()
        del gen
        _trim()

        if any("_comp" in obj[k] for k in order):
            sam.cuda()
            for k in order:
                d = obj[k]
                if "_comp" not in d:
                    continue
                comp, occ, vis = d.pop("_comp"), d.pop("_occ"), d["vis"]
                core_ = erode(vis, r_core)
                yy, xx = np.nonzero(core_ if core_.sum() > 50 else vis)
                sel = np.random.default_rng(0).choice(len(yy), size=min(4, len(yy)), replace=False)
                pts = [[float(xx[i]), float(yy[i])] for i in sel]
                ys2, xs2 = np.nonzero(vis | occ)
                m2, _ = sam.seg(comp, [xs2.min(), ys2.min(), xs2.max(), ys2.max()], pts)
                ring_k = d.pop("_ring", None)
                add = m2 & occ
                rr = max(2, round(0.006 * max(ww, hw)))
                dif = ndimage.uniform_filter(np.abs(comp.astype(np.float32) - img_w.astype(np.float32)).mean(-1), 2 * rr + 1) / 255.0
                add &= dif > 0.06
                lab_c, _ = ndimage.label(add | vis)
                keep_l = np.unique(lab_c[vis])
                add &= np.isin(lab_c, keep_l[keep_l > 0])
                amodal = d["amodal"] | add
                d["amodal"] = amodal
                d["hidden_%"] = round(100.0 * float((amodal & ~vis).sum()) / max(1, vis.sum()), 1)
                canvas = pics[k].copy()
                if ring_k is not None and os.environ.get("L8_RIGIDCOL", "1") == "1" and add.any():
                    # v3: a rigid object's hidden part has the object's own colours; FLUX continued dark shapes of the
                    # background plate across the laptop as stems.  Generated pixels outside the visible object's
                    # colour range (2-98 pct per channel, + margin) are repainted from the accepted object pixels.
                    vref = (vis & ~ring_k)
                    vc = img_w[vref].astype(np.float32)
                    lo_c = np.percentile(vc, 5, 0) - 10.0
                    hi_c = np.percentile(vc, 95, 0) + 10.0
                    # v4: a gap that SAM left between the visible part and the completion (a stem FLUX drew across
                    # the lid) showed the dark plate through the object at the turn -> enclosed gaps join the object
                    rcl = max(3, round(0.01 * L_px))
                    whole = ndimage.binary_closing(vis | add, iterations=rcl)
                    whole = ndimage.binary_fill_holes(whole) & (occ | vis)
                    gap = whole & ~vis & ~add
                    add = add | gap
                    # seam colour: the completion was a shade darker than the lid (leaf-shaped ghost) -> shift it by
                    # the median difference across the seam, fading with distance from the visible part
                    cf = comp.astype(np.float32)
                    rb = max(4, round(0.006 * L_px))
                    band_v = vref & ndimage.binary_dilation(add, iterations=rb)
                    band_a = add & ~gap & ndimage.binary_dilation(vref, iterations=rb)
                    if band_v.sum() > 50 and band_a.sum() > 50:
                        dcol = np.clip(np.median(img_w[band_v].astype(np.float32), 0) - np.median(cf[band_a], 0), -30, 30)
                        dist_v = ndimage.distance_transform_edt(~vref)
                        fade = np.exp(-dist_v / max(8.0, 0.08 * L_px))[..., None]
                        cf = np.where(add[..., None], np.clip(cf + fade * dcol, 0, 255), cf)
                        comp = cf.astype(np.uint8)
                        j.setdefault("rigid", {}).setdefault(k, {})["seam_dcol"] = [round(float(x), 1) for x in dcol]
                    bad = add & ~np.all((cf >= lo_c) & (cf <= hi_c), -1)
                    bad = (ndimage.binary_dilation(bad, iterations=2) & add) | gap
                    j.setdefault("rigid", {}).setdefault(k, {})["gap_%"] = round(100.0 * float(gap.sum()) / max(1, add.sum()), 1)
                    if bad.any():
                        good = (vref | (add & ~bad))
                        nf = nearest_fill(np.where(good[..., None], np.where(vref[..., None], img_w, comp), 0).astype(np.uint8), ~good)
                        comp = comp.copy()
                        comp[bad] = ndimage.uniform_filter(nf.astype(np.float32), (9, 9, 1))[bad].astype(np.uint8)
                    j.setdefault("rigid", {}).setdefault(k, {})["recolour_%"] = round(100.0 * float(bad.sum()) / max(1, add.sum()), 1)
                d["amodal"] = d["amodal"] | add
                d["hidden_%"] = round(100.0 * float((d["amodal"] & ~vis).sum()) / max(1, vis.sum()), 1)
                if ring_k is not None and os.environ.get("L8_RIGDBG", "0") == "1":
                    np.savez_compressed(od / f"rigdbg_{re.sub('[^A-Za-z0-9]+', '_', str(k))}.npz", comp=comp, vis=vis, occ=occ, m2=m2, add=add, ring=ring_k, img=img_w)
                canvas[add] = comp[add]
                keep_v = vis if ring_k is None else (vis & ~ring_k)
                canvas[keep_v] = (d["F"] if "F" in d else img_w)[keep_v]
                if ring_k is not None:
                    canvas[ring_k] = comp[ring_k]
                pics[k] = canvas
        sam.release()
        _trim()

        for idx_k, k in enumerate(order):
            Image.fromarray(pics[k]).save(od / f"obj_{idx_k + 1}.jpg", quality=92)

        # ---- Step 4: Unified Perspective & DepthAlignment Lifting ----
        model.cuda()
        gw = gw_cpu.to("cuda")
        zw = zw_cpu.to("cuda")
        disp_dav2 = disp_dav2_cpu.to("cuda") if disp_dav2_cpu is not None else None
        del gw_cpu, zw_cpu, disp_dav2_cpu

        st: dict = {
            "style": style,
            "no_exif": no_exif,
            "geocalib": geocalib_info,
            "rectified": rectify_info,
            "head_log": j.get("head_log", {}),
            "front_opaque": j.get("front_opaque", []),
            "bordk": j.get("bordk", []),
        "padpick": j.get("padpick"),
        "tta": j.get("tta"),
            "small_lama_%": j.get("small_lama_%"),
            "occl": j.get("occl"),
            "rigid": j.get("rigid"),
            "order": order,
            "merged_bases": merged_bases,
            "promoted": promoted,
            "lb_crop": j["lb_crop"],
            "pad_px": [pl, pt],
            "objects": {},
            "review": j.get("review", {}),
            "m1": j.get("m1"),
        }

        z_bg_ref, D_obj = build_clean_reference_depths(zw, disp_dav2, obj, order, taken, style, no_exif, f, ww, hw, n, st)
        # L6 P3: walls / fences / floors hidden behind removed objects get true planar depth (straight slats)
        gvec_bg = geocalib_info.get("gravity") if geocalib_info else None
        hole_g = gridm(taken, n) if taken.any() else torch.zeros((n, n), dtype=torch.bool, device="cuda")
        r_m = max(2, round(0.012 * n))  # SHARP depth right at a silhouette blends object and background
        hole_g = F.max_pool2d(hole_g.float()[None, None], 2 * r_m + 1, 1, r_m)[0, 0] > 0.5
        zP, wP, plog_in = plane_complete(zw, ~hole_g, hole_g, f, cx_w, cy_w, ww, hw, gvec_bg)
        if os.environ.get("L6_PLANE_DEBUG"):
            np.savez_compressed(od / "plane_dbg.npz", zw=zw.cpu().numpy(), hole=hole_g.cpu().numpy(), f=f, cx=cx_w, cy=cy_w, w=ww, h=hw, g=np.asarray(gvec_bg if gvec_bg is not None else [0, 1, 0], float))
        if plog_in.get("used") and os.environ.get("L6_PLANE", "1") == "1":
            wPs = torch.where(torch.isfinite(zP), wP, torch.zeros_like(wP))
            z_bg_ref = torch.where(torch.isfinite(zP), torch.exp((1 - wPs) * torch.log(z_bg_ref.clamp(min=1e-4)) + wPs * torch.log(zP.clamp(min=1e-4))), z_bg_ref)
        else:
            wPs = torch.zeros((n, n), device="cuda")
        st["plane_bg"] = plog_in
        print(f"{slug} plane bg: {plog_in}", flush=True)
        # L6 P3b: ground-contact lock. An object whose lowest edge is inside the frame and stands directly on the
        # visible gravity-normal floor must touch it: its depth is scaled (along camera rays, 0 deg unchanged) so its
        # base meets the floor plane; objects it carries move with it. Gate: >= 6 contact columns (>= 20% of its
        # width) where the cells just below the base are visible floor (within 3% of the plane).
        if os.environ.get("L6_GROUNDLOCK", "1") == "1" and gvec_bg is not None and plog_in.get("floor"):
            gg = np.asarray(gvec_bg, float)
            gg = gg / max(1e-9, np.linalg.norm(gg))
            d_fl = float(plog_in["floor"]["d"])
            jj_, ii_ = np.meshgrid(np.arange(n), np.arange(n))
            den_fl = gg[0] * ((jj_ + 0.5) * ww / n - cx_w) / f + gg[1] * ((ii_ + 0.5) * hw / n - cy_w) / f + gg[2]
            with np.errstate(divide="ignore", invalid="ignore"):
                zfl = np.where(den_fl * d_fl > 0, d_fl / den_fl, np.nan)
            zw_np = zw.cpu().numpy()
            hole_np = hole_g.cpu().numpy()
            kb = max(2, round(0.02 * n))
            locks = {}
            for k in order:
                if k not in D_obj:
                    continue
                Mk = gridm(obj[k]["vis"], n).cpu().numpy()
                cols = np.nonzero(Mk.any(0))[0]
                if len(cols) < 6:
                    continue
                Dk = D_obj[k].cpu().numpy()
                rat, ncont = [], 0
                for c_ in cols:
                    r_b = int(np.nonzero(Mk[:, c_])[0].max())
                    if r_b >= n - r_m - kb - 2:
                        continue  # base cut by the frame
                    rr = np.arange(r_b + r_m + 1, r_b + r_m + 1 + kb)
                    below_ok = (~hole_np[rr, c_]) & np.isfinite(zfl[rr, c_]) & (np.abs(np.log(np.maximum(zw_np[rr, c_], 1e-4) / np.maximum(zfl[rr, c_], 1e-4))) < 0.03)
                    if below_ok.mean() < 0.7 or not np.isfinite(zfl[r_b, c_]):
                        continue
                    zo = float(np.median(Dk[max(0, r_b - 1):r_b + 1, c_]))
                    if zo > 0:
                        rat.append(zfl[r_b, c_] / zo)
                        ncont += 1
                if ncont >= 6 and ncont >= 0.2 * len(cols):
                    ratio = float(np.median(rat))
                    if 0.80 <= ratio <= 1.25 and abs(np.log(ratio)) > 0.01:
                        locks[k] = round(ratio, 3)
            for k, ratio in locks.items():
                carried = [k] + [k2 for k2 in D_obj if k2 != k and obj[k2].get("supported_by") == k]
                for k2 in carried:
                    D_obj[k2] = D_obj[k2] * ratio
                    if "dist" in obj[k2]:
                        obj[k2]["dist"] = obj[k2]["dist"] * ratio
            st["ground_lock"] = locks
            print(f"{slug} ground lock: {locks}", flush=True)
        Mbg = gridm(~ndimage.binary_dilation(taken, iterations=r_pl), n) if taken.any() else torch.ones((n, n), dtype=torch.bool, device="cuda")
        Mout = gridm(~ndimage.binary_dilation(taken, iterations=2), n) if taken.any() else torch.ones((n, n), dtype=torch.bool, device="cuda")

        # 4a. Inside-frame background aligned to projective-plane-completed z_bg_ref
        #     + Planar Architectural Depth Regularization inside erased hole U (stops vertical fence slats/walls
        #       from developing wavy depth ripples under ±8° rotation!)
        gb_in = lift_aligned(model, plate, f, cx_w, cy_w, z_bg_ref, valid_mask=Mbg)
        zbg, _ = zgrid(gb_in)
        lr_bg = torch.log(zw.clamp(min=1e-4) / zbg.clamp(min=1e-4))
        fld_bg = gblur(harmonic_fill(torch.nan_to_num(lr_bg), Mbg), max(1.0, 0.008 * n))
        cellb = torch.arange(gb_in.mean_vectors.shape[1], device="cuda") % (n * n)
        gb_in = scale_g(gb_in, torch.exp(fld_bg).flatten()[cellb])
        zbg, _ = zgrid(gb_in)
        # Smoothly pull reconstructed-hole background depth (inside U) 75% toward the ripple-free 1/z harmonic
        # plane z_bg_ref, AND damp tiny high-frequency (<22%) architectural slat/wall ripples without touching
        # genuine depth cliffs (>22%, like branches over sky or railing over city)!
        Ug_f = gblur(gridm(U, n).float(), max(2.0, 0.014 * n)).clamp(0.0, 1.0)
        _wpl = float(os.environ.get("L6_PLANAR_W", "0.0"))
        lr_planar = (torch.maximum(torch.full_like(Ug_f, 0.75), _wpl * gblur(wPs, 1.5).clamp(0, 1)) * Ug_f) * torch.log(z_bg_ref.clamp(min=1e-4) / zbg.clamp(min=1e-4)).clamp(-0.35, 0.35)
        log_zbg = torch.log(zbg.clamp(min=1e-4))
        log_zbg_lo = gblur(log_zbg, max(2.0, 0.012 * n))
        diff_hf = log_zbg_lo - log_zbg
        w_ripple = (1.0 - (diff_hf.abs() / 0.24).clamp(0.0, 1.0)) ** 2
        lr_ripple = 0.65 * w_ripple * diff_hf * (1.0 - Ug_f)
        gb_in = scale_g(gb_in, torch.exp(lr_planar + lr_ripple).flatten()[cellb])
        zbg, _ = zgrid(gb_in)
        if os.environ.get("L6_PLANE_DEBUG"):
            def _lzd(z):
                q = torch.log(z.clamp(min=1e-3)); lo, hi = float(q.quantile(0.02)), float(q.quantile(0.98))
                return ((q - lo) / max(1e-4, hi - lo)).clamp(0, 1)
            zb2 = gb_in.mean_vectors[0, n * n:, 2].view(n, n)
            Image.fromarray((255 * (1 - torch.cat([_lzd(zw), _lzd(z_bg_ref), _lzd(zbg), _lzd(zb2)], 1))).byte().cpu().numpy()).save(od / "bg_depth_dbg.png")

        # 4b. Outpainted background with Non-Destructive Anti-U-Curve Continuation!
        #     Uses 0.55x floor (blocks far-sky 0.08x U-curve collapse while keeping solid 0.65x near-border
        #     tree trunks unbroken from crown to ground!) + tight border blend (sigma = 0.004 * nE).
        tgt_E = to_canvas_grid(zbg, n, ww, hw, pl, pt)
        inE = torch.isfinite(tgt_E)
        inv_tgt_E = torch.where(inE, 1.0 / tgt_E.clamp(min=0.05), torch.zeros_like(tgt_E))
        inv_E_cont = harmonic_fill(inv_tgt_E, inE)
        z_E_cont = (1.0 / inv_E_cont.clamp(min=1e-4)).clamp(min=0.05, max=zbg.max() * 1.5)
        # L6 P3 (outside the frame): planes seen at the border continue into the outpainted strips
        _nE = tgt_E.shape[0]
        zPE, wPE, plog_out = plane_complete(torch.where(inE, tgt_E, torch.zeros_like(tgt_E)), inE, ~inE, f,
                                            cx_w + pl, cy_w + pt, WE, HE, gvec_bg, ring_frac=0.10, walls=False)
        if plog_out.get("used") and os.environ.get("L6_PLANE", "1") == "1":
            okE = torch.isfinite(zPE)
            wEs = torch.where(okE, wPE, torch.zeros_like(wPE))
            z_E_cont = torch.where(okE, torch.exp((1 - wEs) * torch.log(z_E_cont.clamp(min=1e-4)) + wEs * torch.log(zPE.clamp(min=1e-4))), z_E_cont)
        st["plane_pad"] = plog_out
        print(f"{slug} plane pad: {plog_out}", flush=True)

        gE = lift_aligned(model, plateE, f, cx_w + pl, cy_w + pt, z_E_cont, valid_mask=inE)
        zbE, nE = zgrid(gE)
        lr_guided, _ = _guided_logratio(zbE[None, None], tgt_E[None, None], sigma_d=0.12)
        z_E_guided = zbE * torch.exp(lr_guided[0, 0])
        z_border_min = float(zbg.quantile(0.05))
        z_E_l5 = torch.where(
            inE,
            z_E_cont,
            torch.maximum(z_E_guided.clamp(min=0.75 * z_border_min, max=zbg.max() * 1.5), 0.55 * z_E_cont),
        )
        # L6 rule 3: depth of the outpainted border comes from what is DRAWN there. Depth Anything V2 runs on the
        # whole extended plate; its disparity is fitted to SHARP's inverse depth inside the photo (robust affine
        # fit), and only a heavily low-passed residual is carried across the frame edge, so one tree trunk gets one
        # depth from crown to ground instead of a row-by-row continuation of whatever touched the old border.
        # Falls back to the L5 rule when the fit is poor (correlation < 0.6).
        z_E_final = z_E_l5
        padfit = {"used": False}
        dispE = predict_dav2_disparity(plateE, n=nE)
        if dispE is not None and int(inE.sum()) > 200:
            inv_t = 1.0 / tgt_E[inE].clamp(min=0.05)
            dd = dispE[inE]
            keep = torch.ones_like(dd, dtype=torch.bool)
            a_f, b_f = 0.0, float(inv_t.median())
            for _ in range(3):
                A = torch.stack([dd[keep], torch.ones_like(dd[keep])], 1)
                sol = torch.linalg.lstsq(A, inv_t[keep][:, None]).solution[:, 0]
                a_f, b_f = float(sol[0]), float(sol[1])
                res = (a_f * dd + b_f - inv_t).abs()
                keep = res <= res.quantile(0.8)
            corr = float(torch.corrcoef(torch.stack([dd, inv_t]))[0, 1])
            padfit = {"a": round(a_f, 5), "b": round(b_f, 5), "corr": round(corr, 3)}
            if a_f > 0 and corr >= 0.6:
                inv_lo = 1.0 / float(zbg.max() * 1.5)
                z_dav_E = 1.0 / (a_f * dispE + b_f).clamp(min=inv_lo)
                r_E = torch.where(inE, torch.log(tgt_E.clamp(min=0.05) / z_dav_E), torch.zeros_like(z_dav_E))
                r_E = gblur(harmonic_fill(r_E, inE), max(2.0, 0.04 * nE))
                z_pad = (z_dav_E * torch.exp(r_E)).clamp(min=0.5 * z_border_min, max=zbg.max() * 1.5)
                # L6 v2 (after page check: raw DAV2 contrast tore the fox trunk and smeared torii foliage):
                # the content depth only CORRECTS the L5 continuation, never replaces it.
                #  - low-pass the correction at trunk scale, so gaps between single leaves do not become depth holes;
                #  - things may come forward (trunks, posts) more than they may recede (sky behind leaves);
                #  - the correction fades in over 3% of the plate from the photo edge, so the seam stays continuous.
                dev = torch.log(z_pad.clamp(min=1e-4) / z_E_l5.clamp(min=1e-4))
                dev = gblur(torch.where(inE, torch.zeros_like(dev), dev), max(1.5, 0.006 * nE)).clamp(-0.35, 0.12)
                from scipy.ndimage import distance_transform_edt as _edt
                ramp = torch.from_numpy(_edt((~inE).cpu().numpy())).to(dev) / max(1.0, 0.03 * nE)
                z_E_final = torch.where(inE, z_E_cont, z_E_l5 * torch.exp(dev * ramp.clamp(0, 1)))
                padfit["used"] = True
            del dispE
        st["pad_depth_fit"] = padfit
        print(f"{slug} pad depth fit: {padfit}", flush=True)
        try:
            def _lz(z):
                q = torch.nan_to_num(torch.log(z.clamp(min=1e-3)), nan=0.0)
                lo, hi = float(q.quantile(0.02)), float(q.quantile(0.98))
                return ((q - lo) / max(1e-4, hi - lo)).clamp(0, 1)
            dbg = torch.cat([_lz(z_E_l5), _lz(z_E_final)], 1)
            Image.fromarray((255 * (1 - dbg)).byte().cpu().numpy()).save(od / "pad_depth_l5_vs_l6.png")
        except Exception as e_dbg:  # diagnostic only
            print("pad depth debug image failed:", e_dbg, flush=True)
        lrE_apply = gblur(torch.log(z_E_final.clamp(min=1e-4) / zbE.clamp(min=1e-4)), max(1.0, 0.004 * nE))
        cellE = torch.arange(gE.mean_vectors.shape[1], device="cuda") % (nE * nE)
        gE = scale_g(gE, torch.exp(lrE_apply).flatten()[cellE])

        bx_e, by_e = round(FRAME_BAND * nE * ww / WE) + 2, round(FRAME_BAND * nE * hw / HE) + 2
        inC = inE & (F.max_pool2d((~inE).float()[None, None], (2 * by_e + 1, 2 * bx_e + 1), 1, (by_e, bx_e))[0, 0] < 0.5)
        idxE = torch.nonzero(~inC.flatten()[cellE])[:, 0]
        gE = lf.subset(gE, idxE)

        if os.environ.get("L8_BGSHARP", "1") == "1":
            # 12/13: away from removed objects the plate IS the photo, and whole-image SHARP there is what turns
            # cleanly (thin spokes, rails, leaves); the plate re-lift + depth re-scaling + ripple damping smeared those
            # edges into fur.  So the background layer keeps whole-image SHARP splats wherever the plate was not
            # regenerated (2 cells inside Mbg), and the plate lift only inside/around removed objects.
            e_c = 2
            keepS = Mbg.clone()
            keepS = ~(F.max_pool2d((~keepS).float()[None, None], 2 * e_c + 1, 1, e_c)[0, 0] > 0.5)
            cellw = torch.arange(gw.mean_vectors.shape[1], device="cuda") % (n * n)
            if gw.mean_vectors.shape[1] % (n * n) == 0 and int(keepS.sum()) > 0:
                kb_ = torch.nonzero(~keepS.flatten()[cellb])[:, 0]
                kw_ = torch.nonzero(keepS.flatten()[cellw])[:, 0]
                gb_in = lf.concat(lf.subset(gb_in, kb_), lf.subset(gw, kw_))
                cellb = torch.cat([cellb[kb_], cellw[kw_]])
                st["bg_sharp_%"] = round(100 * float(keepS.float().mean()), 1)
                print(f"{slug} bg keeps whole-image SHARP on {st['bg_sharp_%']}% of the frame", flush=True)
        bb_i = max(1, round(FRAME_BAND * n))
        band_i = torch.ones((n, n), dtype=torch.bool, device="cuda")
        band_i[bb_i:n - bb_i, bb_i:n - bb_i] = False
        kb = torch.nonzero(~band_i.flatten()[cellb])[:, 0]
        gb_in = lf.subset(gb_in, kb)
        cellb = cellb[kb]
        j["t"]["bg_lift"] = _lap("bg_lift")

        # 4c. Build inter-object contact seam protection masks, then lift each object via DepthAlignment
        vis_grids = {k: gridm(obj[k]["vis"], n) for k in order}
        parts = []
        for k in order:
            d = obj[k]
            Ma = gridm(d["amodal"], n)
            Vg = vis_grids[k]
            # Inter-object contact seam protection mask: any boundary touching another foreground object!
            other_dil = torch.zeros((n, n), dtype=torch.bool, device="cuda")
            for k2 in order:
                if k2 != k:
                    other_dil |= F.max_pool2d(vis_grids[k2].float()[None, None], 13, 1, 6)[0, 0] > 0.5
            protect_seam = Ma & other_dil

            D_tgt = torch.where(Ma, D_obj[k], zbg)
            ex_b = 0.65 if st["objects"][k].get("dav2_weight", 0.0) >= 0.5 else 0.0
            hg_k = d.get("_head_g")
            bmap = gblur(hg_k.float(), 1.5).clamp(0.0, 1.0) if (hg_k is not None and bool(hg_k.any())) else None
            go = lift_aligned(model, pics[k], f, cx_w, cy_w, D_tgt, valid_mask=Vg, exact_blend=ex_b, blend_map=bmap)

            # Never drop fringe on inter-object contact seams!
            bg_fringe = bg_like_edge(img_w, Ma, Mout, n, band=2) & Vg & ~protect_seam
            Ma_clean = Ma & ~bg_fringe
            st["objects"][k]["fringe_dropped"] = int(bg_fringe.sum())
            go_k = keep_object_l3(go, Ma_clean, protect_seam, f, ww, st["objects"][k])
            if "alpha" in d and go_k.mean_vectors.shape[1] > 0:
                # M1: object Gaussians on the soft rim take the matte's alpha as an opacity factor
                a_g = torch.from_numpy(d["alpha"]).to("cuda")[None, None]
                a_g = F.adaptive_avg_pool2d(a_g, (n, n))[0, 0]
                pq = go_k.mean_vectors[0]
                zq = pq[:, 2].clamp(min=1e-6)
                lo_a, hi_a, lo_b, hi_b = _RAYS["box"]
                cq = ((pq[:, 0] / zq - lo_a) / (hi_a - lo_a) * n).long().clamp(0, n - 1)
                rq = ((pq[:, 1] / zq - lo_b) / (hi_b - lo_b) * n).long().clamp(0, n - 1)
                fa = a_g[rq, cq].clamp(0.0, 1.0)
                fa = torch.where(fa > 0.02, fa, torch.ones_like(fa))  # outside the matte footprint: unchanged
                op = go_k.opacities
                go_k = Gaussians3D(go_k.mean_vectors, go_k.singular_values, go_k.quaternions, go_k.colors,
                                   (op.reshape(-1) * fa).reshape(op.shape))
                st["objects"][k]["m1_soft_pts_%"] = round(100.0 * float((fa < 0.98).float().mean()), 2)
            parts.append([k, go_k, Ma_clean, Vg])
            del go
        j["t"]["obj_lift"] = _lap("obj_lift")

        # ---- Step 5: Assemble + Occlusion Consistency + Point-Cloud Verification ----
        for i, (ki, gi, Mi, Vi) in enumerate(parts):
            if i == 0:
                continue
            zi = torch.full((n, n), float("inf"), device="cuda")
            for kk, gg, _, VV in parts[:i]:
                zz = zgrid_any(gg, n)
                zi = torch.minimum(zi, torch.where(VV, zz, torch.full_like(zz, float("inf"))))
            p = gi.mean_vectors[0]
            zp = p[:, 2].clamp(min=1e-6)
            lo_a, hi_a, lo_b, hi_b = _RAYS["box"]
            ci = ((p[:, 0] / zp - lo_a) / (hi_a - lo_a) * n).long().clamp(0, n - 1)
            ri = ((p[:, 1] / zp - lo_b) / (hi_b - lo_b) * n).long().clamp(0, n - 1)
            is_hid = (~Vi)[ri, ci]
            z_front = zi[ri, ci]
            # Keep underlap / hidden part gently behind nearer object (+2.5%) so it never pokes through at 0 deg
            need_back = is_hid & torch.isfinite(z_front) & (zp < 1.025 * z_front)
            if bool(need_back.any()):
                sc_p = torch.where(need_back, (1.025 * z_front / zp).clamp(max=1.35), torch.ones_like(zp))
                parts[i][1] = scale_g(gi, sc_p)

        zv = torch.full((n, n), float("inf"), device="cuda")
        for _, gg, _, VV in parts:
            zz = zgrid_any(gg, n)
            zv = torch.minimum(zv, torch.where(VV, zz, torch.full_like(zz, float("inf"))))
        Tg = gridm(taken, n).float()
        Usoft = F.max_pool2d(Tg[None, None], 5, 1, 2)[0, 0]
        req = torch.where(torch.isfinite(zv), torch.log(1.03 * zv / zbg.clamp(min=1e-6)).clamp(min=0), torch.zeros_like(zv))
        R_bg = max(2, round(0.012 * n))
        P_bg = torch.maximum(gblur(F.max_pool2d(req[None, None], 2 * R_bg + 1, 1, R_bg)[0, 0], R_bg / 2), req) * Usoft
        gb_in = scale_g(gb_in, torch.exp(P_bg).flatten()[cellb])
        zbg_final = zbg * torch.exp(P_bg)

        sc = lf.concat(gb_in, gE)
        segs = [("bg", int(gb_in.mean_vectors.shape[1])), ("pad", int(gE.mean_vectors.shape[1]))]
        labs = [
            torch.zeros(gb_in.mean_vectors.shape[1], dtype=torch.uint8, device="cuda"),
            torch.full((gE.mean_vectors.shape[1],), 2, dtype=torch.uint8, device="cuda"),
        ]
        lo_a, hi_a, lo_b, hi_b = _RAYS["box"]
        for kk, gg, _, _ in parts:
            if RIGIDZ and not str(kk).startswith("glass"):
                gg = scale_g(gg, rigid_depth_scale(gg.mean_vectors[0], gg.opacities, float(os.environ.get("L8_RIGIDZ_K", "0.6")), st["objects"][kk]))
            p = gg.mean_vectors[0]
            zp = p[:, 2].clamp(min=1e-6)
            ci = ((p[:, 0] / zp - lo_a) / (hi_a - lo_a) * n).long().clamp(0, n - 1)
            ri = ((p[:, 1] / zp - lo_b) / (hi_b - lo_b) * n).long().clamp(0, n - 1)
            lim = 0.98 * zbg_final[ri, ci]
            if os.environ.get("L8_RELIEF_DIAG", "0") == "1":
                # diagnostic only: object front surface vs whole-image SHARP, both on the n x n ray grid
                zo = zgrid_any(gg, n)
                okc = torch.isfinite(zo) & (zw > 0)
                if bool(okc.any()):
                    rr = torch.log(zo[okc] / zw[okc])
                    s0 = float(rr.median())
                    dv = torch.zeros_like(zo)
                    dv[okc] = rr - s0
                    a = dv.clamp(-0.15, 0.15).cpu().numpy() / 0.15
                    rgb = np.zeros(a.shape + (3,), np.uint8) + 128
                    rgb[..., 0] = np.clip(128 + 127 * a, 0, 255)
                    rgb[..., 2] = np.clip(128 - 127 * a, 0, 255)
                    rgb[~okc.cpu().numpy()] = 0
                    Image.fromarray(rgb).resize((512, 512), Image.NEAREST).save(od / f"relief_{re.sub('[^A-Za-z0-9]+', '_', str(kk))}.png")
                    st["objects"][kk]["relief_dev"] = [round(float(x), 3) for x in torch.quantile(dv[okc].float(), torch.tensor([0.02, 0.1, 0.5, 0.9, 0.98], device=dv.device)).tolist()]
            sc_c = torch.where(zp > lim, lim / zp, torch.ones_like(zp))
            st["objects"][kk]["clamped_%"] = round(100.0 * float((sc_c < 1.0).float().mean()), 2)
            gg = scale_g(gg, sc_c)
            if EXTRUDE and not str(kk).startswith("glass"):
                gx = extrude_sides(gg, n, zbg_final, st["objects"][kk])
                if gx is not None:
                    gg = lf.concat(gg, gx)
            sc = lf.concat(sc, gg)
            segs.append((str(kk), int(gg.mean_vectors.shape[1])))
            labs.append(torch.ones(gg.mean_vectors.shape[1], dtype=torch.uint8, device="cuda"))

        # Module 2 Assemble: push behind-glass Gaussians strictly behind front glass domes, lock shell colors, attach shells + films (label=3)
        if glass_pack is not None:
            import m1_glass as MG
            p_sc = sc.mean_vectors[0]
            zp_sc = p_sc[:, 2].clamp(min=1e-6)
            ci_sc = ((p_sc[:, 0] / zp_sc - lo_a) / (hi_a - lo_a) * n).long().clamp(0, n - 1)
            ri_sc = ((p_sc[:, 1] / zp_sc - lo_b) / (hi_b - lo_b) * n).long().clamp(0, n - 1)
            z_floor = torch.zeros_like(zp_sc)
            for gk in glass_pack["keys"]:
                mg_k = gridm(glass_pack["M"][gk], n)
                zf_k = glass_pack["Zf"][gk].to("cuda")
                in_gk = mg_k[ri_sc, ci_sc]
                z_floor = torch.where(in_gk, torch.maximum(z_floor, MG.BEHIND * zf_k[ri_sc, ci_sc]), z_floor)
            need_pb = (z_floor > 0) & (zp_sc < z_floor)
            if bool(need_pb.any()):
                sc = scale_g(sc, torch.where(need_pb, (z_floor / zp_sc).clamp(max=2.5), torch.ones_like(zp_sc)))
            shells_cu = [G.to("cuda") for G in glass_pack["shells"]]
            films_cu = [G.to("cuda") for G in glass_pack["films"]]
            im_orig_g = np.asarray(Image.fromarray(glass_pack["img_orig"]).resize((glass_pack["wg"], glass_pack["hg"]), Image.LANCZOS))
            shells_locked, lock_st = MG.lock_shells(sc, shells_cu, films_cu, im_orig_g, glass_pack["Kg"].to("cuda"), glass_pack["wg"], glass_pack["hg"])
            for G_gl in shells_locked + films_cu:
                sc = lf.concat(sc, G_gl)
                segs.append(("glass", int(G_gl.mean_vectors.shape[1])))
                labs.append(torch.full((G_gl.mean_vectors.shape[1],), 3, dtype=torch.uint8, device="cuda"))
            st["glass"] = {**glass_pack["stat"], "lock": lock_st}

        lab_all = torch.cat(labs)
        # L6 P1: drop "floaters" = faint, needle-shaped Gaussians whose long axis points along the viewing ray.
        # Head-on they are invisible; turned by a few degrees they become the dark streaks / specks seen at depth
        # edges. Glass films (label 3) are left alone (they are thin by design).
        if os.environ.get("L6_FLOATERS", "1") == "1":
            pz = sc.mean_vectors[0].float()
            svz = sc.singular_values[0].float()
            s_sorted, _ = torch.sort(svz, dim=1)
            elong = s_sorted[:, 2] / s_sorted[:, 1].clamp(min=1e-9)
            Rz = FC.quat_to_rotmat(sc.quaternions[0].float())
            ax = torch.gather(Rz, 2, svz.argmax(1)[:, None, None].expand(-1, 3, 1))[:, :, 0]
            rdir = pz / pz.norm(dim=1, keepdim=True).clamp(min=1e-9)
            cos_ax = (ax * rdir).sum(1).abs()
            opz = sc.opacities[0].float().reshape(-1)
            drop = (opz < 0.35) & (elong > 6.0) & (cos_ax > 0.8) & (lab_all != 3)
            frac = float(drop.float().mean())
            st["floaters_dropped_%"] = round(100.0 * frac, 3)
            if 0.0 < frac < 0.05:
                keep_i = torch.nonzero(~drop)[:, 0]
                sc = lf.subset(sc, keep_i)
                lab_all = lab_all[keep_i]
            print(f"{slug} floaters dropped: {100.0 * frac:.3f}%", flush=True)
        # L6 P1b: depth-edge "rubber sheet" snap. At a depth jump SHARP leaves splats at in-between depths; turned a
        # few degrees they stretch into a smear joining foreground and background. Each splat whose depth lies
        # strictly between the local nearest and farthest surface (and the jump is > 30%) is moved ALONG ITS RAY to
        # the closer of the two, so the 0-deg picture is unchanged and the sheet disappears.
        if os.environ.get("L6_EDGESNAP", "0") == "1":  # 12/09 A/B: off -- pulled bg splats forward over the subject at 0 deg (fox psnr0 25.3->22.0)
            pz = sc.mean_vectors[0].float()
            zz = pz[:, 2].clamp(min=1e-6)
            lo_a, hi_a, lo_b, hi_b = _RAYS["box"]
            ci_ = ((pz[:, 0] / zz - lo_a) / (hi_a - lo_a) * n).long().clamp(0, n - 1)
            ri_ = ((pz[:, 1] / zz - lo_b) / (hi_b - lo_b) * n).long().clamp(0, n - 1)
            cell = ri_ * n + ci_
            opz = sc.opacities[0].float().reshape(-1)
            solid = (opz > 0.5) & (lab_all != 3)
            lz = torch.log(zz)
            zmin = torch.full((n * n,), float("inf"), device="cuda").scatter_reduce(0, cell[solid], lz[solid], "amin")
            # judge on the VISIBLE front surface only (SHARP's second layer and occluded layers are ignored)
            zf = torch.where(torch.isfinite(zmin), zmin, torch.full_like(zmin, float("nan")))
            zf2 = zf.view(1, 1, n, n)
            rw = max(2, round(0.005 * n))
            big = torch.nan_to_num(zf2, nan=1e9)
            small = torch.nan_to_num(zf2, nan=-1e9)
            zmin_l = -F.max_pool2d(-big, 2 * rw + 1, 1, rw).view(-1)
            zmax_l = F.max_pool2d(small, 2 * rw + 1, 1, rw).view(-1)
            a_lo, a_hi, a_c = zmin_l[cell], zmax_l[cell], zmin[cell]
            front = torch.isfinite(a_c) & ((lz - a_c) < 0.05)
            mixed = (lab_all != 3) & front & (a_lo > -1e8) & (a_hi < 1e8) & ((a_hi - a_lo) > 0.262) \
                & (a_c > a_lo + 0.077) & (a_c < a_hi - 0.077)
            tgt = torch.where((lz - a_lo) < (a_hi - lz), a_lo, a_hi)
            sfac = torch.where(mixed, torch.exp(tgt - lz), torch.ones_like(lz))
            st["edge_snapped_%"] = round(100.0 * float(mixed.float().mean()), 3)
            if bool(mixed.any()) and float(mixed.float().mean()) < 0.08:
                sc = scale_g(sc, sfac)
            print(f"{slug} edge snapped: {st['edge_snapped_%']}%", flush=True)
        j["t"]["assemble"] = _lap("assemble")

        # ---- Step 6: Render ±8° + Save Point Cloud + Diagnostic Visuals ----
        r_cam = r_cam_u
        Pc = np.asarray(r_cam.get("P_sA") or r_cam["P_s12"], float).copy()
        Pc[:3] *= fk_u
        if r_cam.get("_auto"):
            st["auto_camera"] = cam_auto
        if rectify_info is not None:
            # Re-center orbit pivot onto the rectified foreground / central depth
            z_piv = float(zw[gridm(taken, n)].median()) if taken.any() else float(zw[n // 4:3 * n // 4, n // 4:3 * n // 4].median())
            Pc[:3] = [0.0, 0.0, z_piv]
        if geocalib_info is not None and abs(float(geocalib_info.get("pitch_deg", 0.0))) >= 12.0 and len(Pc) >= 7:
            gvec = np.asarray(geocalib_info["gravity"], float)
            gn = float(np.linalg.norm(gvec))
            if gn > 1e-6:
                Pc[4:7] = (-gvec / gn).tolist()
        elif CAMAXIS and len(Pc) >= 7:
            Pc[4:7] = [0.0, 1.0, 0.0]
        degs = [float(d) for d in r_cam["degs"] if abs(float(d)) <= DEG + 1e-6]
        st["degs"], st["P"] = degs, [round(float(x), 5) for x in Pc]
        # before R0: R0 reorders splats, after which the segment table no longer indexes them
        if os.environ.get("L8_STRAIGHT", "1") == "1":
            st["_shapes"] = {k: {"shape": str(obj[k]["o"].get("shape") or "rigid")} for k in obj if isinstance(obj[k], dict) and "o" in obj[k]}
            sc = straight_axis(sc, segs, st)
            st.pop("_shapes", None)
            print(f"{slug} straight axis: {st.get('straight_axis')}", flush=True)
        if os.environ.get("L9_EDGEFLAT", "1") == "1":
            # v9 (12/12): background/pad content at the left/right frame edge much nearer than the background just
            # inside the frame on the same rows (cart pole, door jamb cut by the frame) goes back along its ray to that
            # background depth: it turns with the scene instead of sweeping across the subject.  0 deg unchanged.
            import diag_edgeflat as EFL
            m2_, s2_, inf_ = EFL.edge_flat(sc.mean_vectors[0], sc.singular_values[0], sc.opacities[0].reshape(-1), segs,
                                           f, ww, hw, cx=cx_w, cy=cy_w)
            sc = Gaussians3D(m2_[None], s2_[None], sc.quaternions, sc.colors, sc.opacities)
            st["edgeflat"] = inf_
            print(f"{slug} edge flat: {inf_}", flush=True)
        if os.environ.get("L8_RIGIDPLANE", "1") == "1":
            sc = rigid_plane(sc, segs, st, f, cx_w, cy_w, ww, hw)
            print(f"{slug} rigid plane: {st.get('rigid_plane')}", flush=True)
        if os.environ.get("L8_R0", "1") == "1":
            # R0 (L8): at 0 deg the layered scene must reproduce the picture.  Wherever its 0 deg render differs
            # visibly from whole-image SHARP (which reproduces the input), the layering failed there (pruned object
            # parts, stray contact splats, ...): those splats are dropped and SHARP's own splats for that region are
            # put back -- the region falls back to SHARP's behaviour instead of showing a wrong layer.
            t_r0 = time.time()
            with torch.no_grad():
                gw_r = gw_orig_cpu.to("cuda")
                sa0 = 1024 / max(ww, hw)
                Wb, Hb = round(ww * sa0), round(hw * sa0)
                Kb = core.intrinsics(f * sa0, cx_w * sa0, cy_w * sa0)
                I4b = torch.eye(4, device="cuda")
                cS = lf.render_full(gw_r, Kb, I4b, Wb, Hb)[0].clamp(0, 1) ** (1 / 2.2)
                cL = lf.render_full(sc, Kb, I4b, Wb, Hb)[0].clamp(0, 1) ** (1 / 2.2)
                e = (cS - cL).abs().mean(0)
                e = gblur(e.float(), 1.5)
                bad = (e > 0.10).cpu().numpy()
                bad = ndimage.binary_opening(bad, iterations=1)
                labb, nb = ndimage.label(bad)
                if nb:
                    szb = ndimage.sum(bad, labb, range(1, nb + 1))
                    keepb = np.isin(labb, 1 + np.nonzero(szb >= 0.0005 * Wb * Hb)[0])
                    bad = ndimage.binary_dilation(keepb, iterations=3)
                st["r0_bad_%"] = round(100.0 * float(bad.mean()), 3)
                if bad.any():
                    badt = torch.from_numpy(bad).to("cuda")

                    def _hit(g):
                        p = g.mean_vectors[0]
                        z = p[:, 2].clamp(min=1e-6)
                        u = (p[:, 0] / z * f * sa0 + cx_w * sa0).long()
                        v_ = (p[:, 1] / z * f * sa0 + cy_w * sa0).long()
                        ok = (u >= 0) & (u < Wb) & (v_ >= 0) & (v_ < Hb) & (p[:, 2] > 0)
                        h = torch.zeros_like(ok)
                        h[ok] = badt[v_[ok], u[ok]]
                        return h

                    drop = _hit(sc)
                    add = _hit(gw_r)
                    keep_i = torch.nonzero(~drop)[:, 0]
                    add_i = torch.nonzero(add)[:, 0]
                    sc = lf.concat(lf.subset(sc, keep_i), lf.subset(gw_r, add_i))
                    lab_all = torch.cat([lab_all[keep_i], torch.full((len(add_i),), 4, dtype=lab_all.dtype, device=lab_all.device)])
                    st["r0_dropped"], st["r0_added"] = int(drop.sum()), int(len(add_i))
                del gw_r
            print(f"{slug} R0 0-deg guard: bad={st['r0_bad_%']}% ({time.time() - t_r0:.1f}s)", flush=True)
        if os.environ.get("L6_RWI", "1") == "1":
            t_rwi = time.time()
            sc, lab_all = render_warp_inpaint(sc, lab_all, Pc, f, info["w"], info["h"], DEG, st, od)
            print(f"{slug} rwi: {st.get('rwi')} ({time.time() - t_rwi:.1f}s)", flush=True)

        with torch.no_grad():
            gw_ref = gw_orig_cpu.to("cuda")
            sa = 1536 / max(ww, hw)
            Wa, Ha = round(ww * sa), round(hw * sa)
            Ka = core.intrinsics(f * sa, cx_w * sa, cy_w * sa)
            I4 = torch.eye(4, device="cuda")
            c0 = lf.render_full(gw_ref, Ka, I4, Wa, Ha)[0]
            c1 = lf.render_full(sc, Ka, I4, Wa, Ha)[0]
            st["psnr0_vs_sharp"] = round(float(-10 * torch.log10(((c0 - c1) ** 2).mean().clamp(min=1e-12))), 2)

            if os.environ.get("L6_DUMP", "0") == "1":  # stage-0 diagnostics: final 3D + fill data, no behaviour change
                n_seg = sum(c for _, c in segs)
                segs_d = segs + ([("rwi", int(sc.mean_vectors.shape[1]) - n_seg)] if sc.mean_vectors.shape[1] > n_seg else [])
                torch.save({
                    "means": sc.mean_vectors[0].float().cpu(), "sv": sc.singular_values[0].half().cpu(),
                    "quat": sc.quaternions[0].half().cpu(), "col": sc.colors[0].half().cpu(),
                    "op": sc.opacities[0].reshape(-1).half().cpu(), "lab": lab_all.cpu(), "segs": segs_d,
                    "Pc": np.asarray(Pc, float), "f": float(f), "w": int(info["w"]), "h": int(info["h"]),
                    "letterbox": np.asarray(info["letterbox"]), "degs": degs, "crop": CROP,
                }, od / "final_gs.pt")
                try:
                    np.savez_compressed(od / "fill_dbg.npz", img_w=img_w, plateE=plateE, U=U, taken=taken, pt=pt, pl=pl)
                except NameError as e:
                    print(f"{slug} fill_dbg skipped: {e}", flush=True)
                print(f"{slug} dumped final_gs.pt segs={segs_d}", flush=True)
            render_crop(sc, info, Pc, f, degs, Z1 / slug / f"l8_{TAG}", f"l8_{TAG}")
            PC_OUT = os.environ.get("L8_PC", "0") == "1"  # 12/11: point clouds are a tuning aid, not part of the output
            if PC_OUT:
                save_points(sc, lab_all, Z1 / slug / "pc" / f"l8_{TAG}.bin")
            # Auto-generate original SHARP s12c frames & point-cloud baseline for unseen photos!
            S12 = os.environ.get("L8_S12C_TAG", "s12c")  # e.g. s12c16 for the +/-16 deg baseline
            if not (Z1 / slug / S12 / f"{S12}_c00.jpg").exists():
                render_crop(gw_ref, info, Pc, f, degs, Z1 / slug / S12, S12)
            if PC_OUT and S12 == "s12c" and not (Z1 / slug / "pc" / "s12c.bin").exists():
                lab_s = torch.full((gw_ref.mean_vectors.shape[1],), 4, dtype=torch.uint8, device="cuda")
                save_points(gw_ref, lab_s, Z1 / slug / "pc" / "s12c.bin")
            if PC_OUT and not (Z1 / slug / "pc" / "meta.json").exists():
                (Z1 / slug / "pc" / "meta.json").write_text(json.dumps({
                    "P": [round(float(x), 5) for x in Pc],
                    "f": float(f), "w": int(info["w"]), "h": int(info["h"]), "deg": float(DEG),
                }))
            if PC_OUT:
                st["pc_diag"] = pc_verify_and_diag(sc, lab_all, Pc, f, info["w"], info["h"], od / "pc_diag.jpg")
            del gw_ref
        j["t"]["render_pc"] = _lap("render_pc")

        ov = (glass_pack["img_orig"] if glass_pack is not None else img_w).copy()
        rng = np.random.default_rng(7)
        for k in order:
            c_col = rng.integers(70, 255, 3)
            ov[obj[k]["vis"]] = (0.45 * ov[obj[k]["vis"]] + 0.55 * c_col).astype(np.uint8)
            hid = obj[k]["amodal"] & ~obj[k]["vis"]
            if hid.any():
                ov[hid] = (0.7 * ov[hid] + 0.3 * c_col).astype(np.uint8)
        if glass_pack is not None:
            for gk in glass_pack["keys"]:
                gm = glass_pack["M"][gk]
                ov[gm] = (0.65 * ov[gm] + 0.35 * np.array([255, 190, 40])).astype(np.uint8)
        Image.fromarray(ov).save(od / "masks.jpg", quality=90)

        for k in order:
            st["objects"][k].update({
                "dist": round(obj[k]["dist"], 3),
                "vis_%": round(100.0 * float(obj[k]["vis"].mean()), 2),
                "hidden_%": obj[k].get("hidden_%", 0.0),
                "underlap_%": obj[k].get("underlap_%", 0.0),
                "contact_check": obj[k].get("contact_check", []),
                "promoted": bool(obj[k].get("promoted", False)),
                "supported_by": obj[k].get("supported_by"),
            })
        st["seconds"] = {**j["t"], "total": round(time.time() - _T0[0], 1)}
        (od / "stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1))

        z5f = OUT_L8 / f"runs_{TAG}.json"
        allr = json.loads(z5f.read_text()) if z5f.exists() else {}
        allr[slug] = st
        z5f.write_text(json.dumps(allr, ensure_ascii=False, indent=1))
        print(f"DONE {slug} total={st['seconds']['total']}s psnr0={st['psnr0_vs_sharp']} rect={rectify_info is not None} glass={bool(glass_pack)} promoted={promoted} merged={merged_bases} pc={st.get('pc_diag')}", flush=True)

        del gw, gw_orig_cpu, sc, model, gb_in, gE, parts, disp_dav2
        torch.cuda.empty_cache()
        _trim()

    print("ALLDONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
