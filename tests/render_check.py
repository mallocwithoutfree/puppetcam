#!/usr/bin/env python3
"""Offline render checks for puppetcam (no camera, no virtual camera).

Run from the repo root:  python tests/render_check.py [--out /tmp/puppetcam_check]
Exit code 0 = all checks pass. Writes contact sheets to --out for eyeballing.

Checks (each one exists because the bug it guards against actually shipped once):
  holes     - head interior must be fully opaque (fuzz noise once punched see-through holes)
  strays    - no single-row alpha spikes (headphone cup slivers / skin slab at the mouth hinge)
  smooth    - 1-degree yaw steps change the image evenly (cups once popped in/out at a threshold)
  nose      - the CPU-projected nose point lands on the rendered nose (it pins the puppet to your face)
  felt      - no blown-out highlights on fabric: fleece is matte (the "plastic" failure)
  body      - torso interior is fully opaque
  neck      - the neck ends just past the head centre for any --neck (it once stuck out above the head)
  erase     - after the camera moves, the plate re-aligns so the erased person leaves no ghost
              (a tilted monitor webcam once pasted a shifted room into the silhouette)
  style     - auto-style facial-hair and color decisions; command-line switches override them
  hairline  - --hairline types differ as named (widow/straight > receding > bald)
  forehead  - default (receding) look: the band above the brows is not a hair helmet
  jowls     - the jaw tapers: no second bulge at the chin (chipmunk pouches)
  combover  - receding hair covers the crown (combed back), temples stay skin
  goatee    - default goatee covers the chin (a paintbrush once hung off a point)
  taper     - the hanging goatee narrows to a point (a gray felt sausage once hung off the chin)
  silk      - hanging goatee is a light silver strand mass (gray felt pile once read as a stuffed pad)
  pepper    - crown hair is salt-and-pepper (a solid brown cap once sat on the bag)
  brows     - default brows are dark (pale gray eraser-strips once sat on the bag)
  roll      - the torso tilts the same way as the head, pinned at the base of the neck
  outline   - turned, open mouth: the mouth ends inside the cheek (the hinge once split the sides)
  smile     - smiling turns the mouth up (open or closed), frowning turns it down
  mouth     - the open mouth is a cavity: depth through the opening well behind the lips (a sack read as a red pillow)
  female    - --female adds its four markers (long hair, lashes, lips, bust) and they vanish when switched off
  female_mouth - with lips on, the open mouth is still a cavity (the raised lips must not fill the gap)
  female_crown - looking up, the bob covers the crown (the face carve once cut a centre part)
  female_bob - female hair is a pancake bob, not a spherical balloon (a 0.31 crown ellipsoid once read as a 'fro)
  wizard_hat_hair - long hair must not poke through the wizard hat (crown volume once stuck through the brim)
  wizard_forehead - the band between brim and brows is skin, not hat or hair (a low cone once painted a gray forehead)
  wizard_temples  - felt hair tufts at the temples from the front (a z-cut once shaved them bald)
  wizard_beard    - long beard stays opaque looking up (a thin noisy slab once punched a hole)
  timing    - GPU head/body render cost (report only)
"""
import argparse
import math
import os
import sys
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import pyvirtualcam  # noqa: F401
except ImportError:  # harness never opens a camera; allow running without the native lib
    sys.modules["pyvirtualcam"] = types.ModuleType("pyvirtualcam")

import cv2
import numpy as np

import puppetcam as p
import puppet_style
import puppet_gpu as pg
from puppet_gpu import GpuPuppet

CFG = {"skin": p.SKIN["medium"], "hair": p.HAIR["brown"], "beard": p.HAIR["gray"], "beard_on": True,
       "glasses": True, "long": 1.0, "shirt": p.SHIRT["blue"], "pez": 0.35, "shoulders": 0.8,
       "headphones": True, "mustache": False, "full_beard": False, "brow": p.HAIR["brown"],
       "hairline": "receding", "forehead": 0.0}

# the --female preset: long face-framing hair, eyelashes, lips, bust; no facial hair / headphones
FEM = dict(CFG, headphones=False, glasses=False, hairline="straight", beard_on=False,
           hair=p.HAIR["brown"], brow=p.HAIR["brown"], shirt=p.SHIRT["red"], pez=0.3,
           female=True, long_hair=True, lashes=True, lips=True, bust=True)

# the --wizard-hat preset: the hat plus long grey hair and a long grey beard; rounder head, no glasses
WIZ = dict(CFG, headphones=False, glasses=False, hairline="straight", beard_on=False, pez=0.3,
           hair=p.HAIR["gray"], beard=p.HAIR["gray"], brow=p.HAIR["gray"],
           wizard_hat=True, long_hair=True, long_beard=True, full_beard=False, mustache=True)


def state(mouth=0.0, yaw=0.0, pitch=0.0, brow=(0.0, 0.0), corners=0.0, lid=0.35):
    return {"mouth": mouth, "lid": lid, "gaze": (0.0, 0.0), "yaw": math.radians(yaw),
            "pitch": math.radians(pitch), "brow": brow, "corners": corners}


def on_red(c, a):
    bg = np.zeros(c.shape, np.float32)
    bg[:] = (0, 0, 255)
    return (c * a[..., None] + bg * (1 - a[..., None])).astype(np.uint8)


def renderer(cfg):
    return GpuPuppet(cfg, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN)


def check_holes(r):
    worst = 0
    for mo in (0, 0.5, 1.0):
        for yaw in (-30, 0, 30):
            # headphones and glasses off here: the band arcs over the crown and the far lens frame
            # sticks past the cheek when turned; both enclose real background, which would read
            # as a false "hole" once the outline is filled
            c, a, _ = r["bare"].head(state(mo, yaw))
            solid = (a > 0.5).astype(np.uint8)
            # fill internal gaps (open mouth) so we only test the head's interior
            cnts, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(solid)
            cv2.drawContours(filled, cnts, -1, 1, -1)
            core = cv2.erode(filled, np.ones((21, 21), np.uint8)) > 0
            holes = int(((a < 0.95) & core).sum())
            worst = max(worst, holes)
    return worst == 0, f"max see-through pixels inside head: {worst}"


def check_strays(r):
    bad = []
    for mo in (0, 0.3, 0.6, 0.9):
        for pitch in (-20, -10, 0, 10, 20):
            for yaw in (-20, 0, 20):
                _, a, _ = r["g"].head(state(mo, yaw, pitch))
                w = (a > 0.05).sum(1).astype(int)
                spikes = [r for r in range(1, len(w) - 1) if w[r] - max(w[r - 1], w[r + 1]) > 12]
                if spikes:
                    bad.append((mo, pitch, yaw, spikes[:3]))
    return not bad, f"poses with stray rows: {len(bad)}/60 {bad[:3]}"


def check_smooth(r):
    prev, steps = None, []
    for yaw in range(-30, 31):
        c, a, _ = r["g"].head(state(yaw=yaw))
        img = on_red(c, a).astype(np.float32)
        if prev is not None:
            steps.append(float(np.abs(img - prev).mean()))
        prev = img
    ratio = max(steps) / float(np.median(steps))
    return ratio < 1.6, f"max/median per-degree change: {ratio:.2f} (max {max(steps):.2f})"


def check_nose(r):
    """The nose point drives horizontal placement; if the CPU projection drifts off the
    rendered nose, the puppet slides sideways against your face."""
    bad = []
    # smiling open mouth too: the upper head lifts less then, and nose_point must mirror it
    for mo, cn in ((0.0, 0.0), (0.8, 0.0), (0.8, 1.0)):
        for yaw, pitch in ((0, 0), (-30, 0), (30, 0), (0, -20), (0, 20), (25, 15)):
            c, a, n = r["g"].head(state(mo, yaw, pitch, corners=cn))
            x, y = int(round(n[0])), int(round(n[1]))
            # nose tip: opaque and skin colored (not glasses/mustache/background)
            px = c[y, x].astype(int)
            skin = np.array(CFG["skin"], int)
            hue_ok = np.argmax(px) == np.argmax(skin) and np.argmin(px) == np.argmin(skin)
            if a[y, x] < 0.99 or not hue_ok:
                bad.append((mo, yaw, pitch, tuple(px), round(float(a[y, x]), 2)))
    return not bad, f"nose points off the nose: {len(bad)}/18 {bad[:3]}"


def check_felt(r):
    """Fleece is matte: lit skin felt must never clip. (Overexposed key + fill once clipped the
    red channel on 21k face pixels: a hot, plastic look.) Eye whites may be bright; they're not felt."""
    worst = 0
    for yaw, pitch in ((0, 0), (-30, 0), (30, 10), (0, -20)):
        c, a, _ = r["bare"].head(state(0.0, yaw, pitch))
        b, g, rr = (c[..., i].astype(int) for i in range(3))
        skin = (a > 0.99) & (rr > g) & (g > b) & (rr - b > 60)        # saturated warm = skin felt
        worst = max(worst, int((skin & (rr >= 254)).sum()))
    return worst == 0, f"clipped skin pixels: {worst}"


def check_body(r):
    worst = 0
    for yaw in (-0.25, 0.0, 0.25):
        c, a, ox, oy = r["g"].body(yaw, 1.25, 0.45)
        solid = (a > 0.5).astype(np.uint8)
        core = cv2.erode(solid, np.ones((21, 21), np.uint8)) > 0
        worst = max(worst, int(((a < 0.95) & core).sum()))
    return worst == 0, f"max see-through pixels inside torso: {worst}"


def check_neck(r):
    """The neck must end just past the head centre for any --neck: a fixed-length neck (sized for the
    0.45 default) stuck out above the head at --neck 0.2. Head top is ~0.34 head units above centre."""
    bad = []
    for neck in (0.2, 0.3, 0.45, 0.6):
        size = 1.25
        c, a, ox, oy = r["g"].body(0.0, size, neck)
        unit_head = 0.55 * size                        # head units per body unit
        col = a[:, ox - 5:ox + 5].max(1)
        top = int(np.argmax(col > 0.5))                # first opaque row above the collar
        above = (oy - top) / pg.BODY_UNIT * unit_head  # neck top above the collar, head units
        centre = neck                                  # head centre above the collar, head units
        if not (centre <= above <= centre + 0.15):
            bad.append((neck, round(above - centre, 3)))
    return not bad, f"neck top vs head centre (head units, want 0..0.15): {bad or 'ok'}"


def check_erase(r):
    """Synthetic room; the camera then tilts/shifts (known homography) and a person stands in front.
    Erasing with the stale plate pastes the wrong patch of room; the aligned plate must match."""
    rng = np.random.default_rng(3)
    w, h = 1280, 720
    room = cv2.GaussianBlur(rng.integers(60, 200, (h, w, 3), dtype=np.uint8), (0, 0), 1.5)
    for _ in range(140):                                   # furniture-like edges for the matcher
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        cv2.rectangle(room, (x, y), (x + int(rng.integers(20, 160)), y + int(rng.integers(20, 120))),
                      tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    moved = np.array([[0.995, -0.03, 24.0], [0.02, 0.99, 70.0], [0.0, 0.0, 1.0]])
    truth = cv2.warpPerspective(room, moved, (w, h), borderMode=cv2.BORDER_REPLICATE)
    person = np.zeros((h, w), np.float32)
    cv2.ellipse(person, (640, 520), (230, 330), 0, 0, 360, 1.0, -1)
    frame = truth.copy()
    frame[person > 0.5] = (40, 50, 70)
    inside = cv2.erode((person > 0.5).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0

    e = p.Eraser(w, h, "/nonexistent/plate.png")
    e._set_plate(room)
    stale = np.median(cv2.absdiff(e.apply(frame.copy(), person), truth).max(-1)[inside])
    fit = e.align(frame, person)
    if fit is None:
        return False, f"align found no fit (stale residual {stale:.0f})"
    e.use_aligned(fit)
    fixed = np.median(cv2.absdiff(e.apply(frame.copy(), person), truth).max(-1)[inside])
    # no churn: once aligned, a static camera must not keep swapping in new (noisier) fits,
    # and a matching room must never be flagged as a mismatch
    churn = False
    for _ in range(3):
        churn |= e.update(e.align(frame, person)) is not None
    churn |= e.plate is None
    return fixed < 6 and not churn, (f"residual inside the silhouette: stale plate {stale:.0f}, aligned {fixed:.0f} "
                                     f"(limit 6); re-fit or drop on a static view: {churn}")


def check_plate_mismatch(r):
    """A plate from another desk can't be aligned; pasting it would put another room inside your
    silhouette. It must be dropped (erase off until b) within two checks, not used."""
    rng = np.random.default_rng(5)
    w, h = 1280, 720

    def room(seed):
        g = np.random.default_rng(seed)
        img = cv2.GaussianBlur(g.integers(60, 200, (h, w, 3), dtype=np.uint8), (0, 0), 1.5)
        for _ in range(140):
            x, y = int(g.integers(0, w - 60)), int(g.integers(0, h - 60))
            cv2.rectangle(img, (x, y), (x + int(g.integers(20, 160)), y + int(g.integers(20, 120))),
                          tuple(int(v) for v in g.integers(0, 255, 3)), -1)
        return img

    person = np.zeros((h, w), np.float32)
    cv2.ellipse(person, (640, 520), (230, 330), 0, 0, 360, 1.0, -1)
    frame = room(11)
    frame[person > 0.5] = tuple(int(v) for v in rng.integers(30, 90, 3))
    e = p.Eraser(w, h, "/nonexistent/plate.png")
    e._set_plate(room(3))                                  # yesterday's desk
    statuses = [e.update(e.align(frame, person)) for _ in range(2)]
    dropped = e.plate is None and statuses[-1] == "mismatch"
    return dropped, f"plate from another room dropped: {dropped} (statuses {statuses}, err {e.last_err})"


def check_hairline(r):
    """--hairline types must differ as named: less hair from widow/straight -> receding -> bald."""
    counts = {}
    hair = np.array(p.HAIR["white"], np.int16)
    for hl in pg.HAIRLINES:
        g = renderer(dict(CFG, hairline=hl, hair=p.HAIR["white"], headphones=False, glasses=False))
        c, a, _ = g.head(state())
        top = (np.abs(c.astype(np.int16) - hair).max(-1) < 70) & (a > 0.9)
        counts[hl] = int(top[: c.shape[0] // 2].sum())
    ok = counts["bald"] < counts["receding"] < min(counts["widow"], counts["straight"])
    # --forehead moves the hairline back: strictly less hair as it grows.
    # Pin widow: receding (the default) already has a bald front, so the steps would flatten.
    fh = []
    for fo in (0.0, 0.5, 1.0):
        g = renderer(dict(CFG, hairline="widow", forehead=fo, hair=p.HAIR["white"],
                              headphones=False, glasses=False))
        c, a, _ = g.head(state())
        top = (np.abs(c.astype(np.int16) - hair).max(-1) < 70) & (a > 0.9)
        fh.append(int(top[: c.shape[0] // 2].sum()))
    ok = ok and fh[0] > fh[1] > fh[2]
    return ok, f"hair pixels (front view, top half): {counts}; --forehead 0/0.5/1: {fh}"


def check_mouth(r):
    """The open mouth is a cavity: down the centre line, the surface seen through the opening must lie
    well behind the lips. A sack in the gap bulged forward into a lit "red pillow" (and brightness proxies
    for this misread shadowed corners, so measure depth directly with the depth debug view)."""
    g = r["g"]
    worst = 9.0
    for yaw, pitch in ((0, 0), (20, -15), (-20, 10)):
        st = state(0.9, yaw, pitch)
        c, a, n = g.head(st)
        g.debug_view = 2
        d, _, _ = g.head(st)
        g.debug_view = 0
        depth = (pg.F_HEAD - 0.5) + d[..., 2].astype(np.float32) / 255.0
        x = int(round(n[0]))
        col = depth[int(n[1]) + 20: int(n[1]) + 200, x - 2: x + 3].mean(1)
        worst = min(worst, float(col.max() - np.percentile(col, 10)))
    return worst > 0.08, f"opening depth behind the lips (head units, worst pose): {worst:.3f} (> 0.08)"


M_MOUTH = 8                     # puppet.wgsl material id
M_BUTTON = 12                   # enamel reuses the button id in the head pass


def check_outline(r):
    """Turned with the mouth open, the mouth must end inside the cheek. The rigid hinge split opened the
    sides of the head too: the mouth's cut face ran out to the outline as a seam, with a notch in the jaw.
    Measures (material debug view) the closest the mouth material gets to the near-side outline, px."""
    # no supersampling: every pixel is one ray, so ids are exact (downsampling averaged neighbouring ids,
    # e.g. brow and skin, into the mouth's). Debug-view-3 halo must encode ids too: felt albedo
    # (gray hair red ≈ 128) otherwise aliases as M_MOUTH at the silhouette.
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    worst = 1e9
    for mo, yaw, pitch in ((0.7, 25, -10), (0.7, 32, -15), (1.0, 30, 0)):
        g.debug_view = 3
        c, a, _ = g.head(state(mo, yaw, pitch))
        g.debug_view = 0
        mouth = (a > 0.999) & (np.abs(c[..., 2].astype(int) - 16 * M_MOUTH) <= 1)   # hits only (halo keeps its color)
        for y in np.nonzero(mouth.any(1))[0]:
            edge = int(np.argmax(a[y] > 0.5))
            worst = min(worst, int(np.argmax(mouth[y])) - edge)
    return worst > 8, f"closest mouth-to-outline gap, near side: {worst} px (> 8)"


def mouth_curve(g, corners, mouth=0.5):
    """Open mouth's centreline (midway between its top and bottom edges): ends minus centre, px
    (+ = ends lower = downturned). The top edge alone always arches (the upper head lifts most in the
    middle), so it can't tell a smile from a frown."""
    g.debug_view = 3
    c, a, _ = g.head(state(mouth, corners=corners))
    g.debug_view = 0
    m = (a > 0.999) & (np.abs(c[..., 2].astype(int) - 16 * M_MOUTH) <= 1)
    cols = np.nonzero(m.any(0))[0]
    mid = np.array([(np.argmax(m[:, x]) + len(m) - 1 - np.argmax(m[::-1, x])) / 2 for x in cols], np.float32)
    n = len(cols)
    centre = np.median(mid[int(0.4 * n): int(0.6 * n)])
    ends = np.median(np.concatenate([mid[: int(0.12 * n)], mid[-int(0.12 * n):]]))
    return float(ends - centre)


def check_smile(r):
    """Smiling must turn the puppet's mouth up and frowning down, open or not (the corners signal used to
    only bend the closed-mouth line; the mouth shape stayed downturned)."""
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    k = {c: mouth_curve(g, c) for c in (-1.0, 0.0, 1.0)}
    ok = k[1.0] < 0 and k[1.0] < k[0.0] - 10 and k[-1.0] > k[0.0] + 5
    return ok, f"open-mouth centreline ends below centre, px: frown {k[-1.0]:.0f} / neutral {k[0.0]:.0f} / smile {k[1.0]:.0f} (smile < 0)"


M_HAIR, M_LIP, M_LASH = 1, 13, 15        # puppet.wgsl material ids


def check_female(r):
    """--female must add the four markers and nothing when they're off: long hair framing the lower face
    (M_HAIR pixels below the jaw), eyelashes (M_LASH), lips (M_LIP), and a bust that reshapes the torso."""
    on = GpuPuppet(FEM, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    off = GpuPuppet(dict(FEM, long_hair=False, lashes=False, lips=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)

    def idmap(g, st):
        g.debug_view = 3
        c, a, _ = g.head(st)
        g.debug_view = 0
        return np.rint(c[..., 2].astype(np.float32) / 16).astype(int), a > 0.999

    ion, hon = idmap(on, state())
    ioff, hoff = idmap(off, state())
    lower = slice(int(p.OUT_H * 0.58), p.OUT_H)                 # below the jaw: where curtains hang
    hair_on = int(((ion[lower] == M_HAIR) & hon[lower]).sum())
    hair_off = int(((ioff[lower] == M_HAIR) & hoff[lower]).sum())
    # the silhouette halo ignores the debug view and keeps its felt color, so a few off-render pixels
    # alias to any id; require the feature to dominate its off count, not to be literally absent
    lash, lash0 = int(((ion == M_LASH) & hon).sum()), int(((ioff == M_LASH) & hoff).sum())
    lip, lip0 = int(((ion == M_LIP) & hon).sum()), int(((ioff == M_LIP) & hoff).sum())
    bad = []
    if hair_on < hair_off + 4000:
        bad.append(("long hair", hair_on, hair_off))
    if lash < 40 or lash < 5 * lash0:
        bad.append(("lashes", lash, lash0))
    if lip < 500 or lip < 4 * lip0:
        bad.append(("lips", lip, lip0))
    # bust reshapes the chest: the torso render must differ there with it on vs off
    gb_off = GpuPuppet(dict(FEM, bust=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN)
    c1, a1, ox, oy = on.body(0.0, 1.25, 0.45)
    c0, a0, _, _ = gb_off.body(0.0, 1.25, 0.45)
    u = pg.BODY_UNIT
    roi = (slice(oy + int(0.55 * u), oy + int(1.1 * u)), slice(ox - u // 2, ox + u // 2))
    chest = float(np.abs(on_red(c1, a1)[roi].astype(int) - on_red(c0, a0)[roi].astype(int)).mean())
    if chest < 2.0:
        bad.append(("bust", round(chest, 2)))
    return not bad, f"female markers wrong: {len(bad)} {bad[:2]} (hair {hair_on}/{hair_off}, lash {lash}, lip {lip}, bust {chest:.1f})"


def check_female_mouth(r):
    """The lips must not fill the open mouth: with --female the cavity is still a cavity (depth through the
    opening well behind the raised lips), the same invariant check_mouth makes for the male puppet."""
    g = GpuPuppet(FEM, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN)
    worst = 9.0
    for yaw, pitch in ((0, 0), (20, -15), (-20, 10)):
        st = state(0.9, yaw, pitch)
        c, a, n = g.head(st)
        g.debug_view = 2
        d, _, _ = g.head(st)
        g.debug_view = 0
        depth = (pg.F_HEAD - 0.5) + d[..., 2].astype(np.float32) / 255.0
        x = int(round(n[0]))
        col = depth[int(n[1]) + 20: int(n[1]) + 200, x - 2: x + 3].mean(1)
        worst = min(worst, float(col.max() - np.percentile(col, 10)))
    return worst > 0.08, f"female open-mouth cavity depth (lips on): {worst:.3f} (> 0.08)"


def check_female_crown(r):
    """Looking up, the female bob must cover the crown. The face carve once cut a groove that
    showed as a centre part (dark split over the forehead when the head tilted back)."""
    g = GpuPuppet(FEM, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c, a, _ = g.head(state(pitch=-18))
    g.debug_view = 0
    ids = np.rint(c[..., 2].astype(np.float32) / 16).astype(int)
    # world y 0.24..0.32: hairline to crown, centre strip. Forehead (below 0.22) is supposed to be skin.
    y0 = int(p.PADT + (p.ANCHOR[1] - 0.32) * p.S)
    y1 = int(p.PADT + (p.ANCHOR[1] - 0.24) * p.S)
    x0, x1 = p.S // 2 - 20, p.S // 2 + 20
    solid = a[y0:y1, x0:x1] > 0.999
    n = int(solid.sum())
    if n < 200:
        return False, f"crown strip empty looking up ({n} px)"
    hair = int(((ids[y0:y1, x0:x1] == M_HAIR) & solid).sum())
    share = hair / n
    return share > 0.85, f"crown hair share looking up {share:.2f} (> 0.85) {hair}/{n}"


def check_female_bob(r):
    """The female bob is a pancake, not a spherical balloon. A 0.31-radius crown ellipsoid
    once wrapped the whole upper head as a 'fro (dome drop 0.070 at |x|=0.20). The sides
    still hang to the jaw so it is a bob, not a skullcap."""
    g = GpuPuppet(FEM, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c, a, _ = g.head(state())
    g.debug_view = 0
    ids = np.rint(c[..., 2].astype(np.float32) / 16).astype(int)
    hair = (a > 0.999) & (ids == M_HAIR)
    cx = p.S // 2
    top_row = np.argmax(hair, axis=0)
    has = hair.any(0)

    def top_y(xw):
        x = cx + int(round(xw * p.S))
        if x < 0 or x >= p.S or not has[x]:
            return None
        return p.ANCHOR[1] - (top_row[x] - p.PADT) / p.S

    y0 = top_y(0.0)
    y_l, y_r = top_y(-0.20), top_y(0.20)
    if y0 is None or y_l is None or y_r is None:
        return False, f"crown silhouette missing at |x|=0.20 (y0={y0} yl={y_l} yr={y_r})"
    drop = max(y0 - y_l, y0 - y_r)
    # jaw-length hair: world y −0.16..−0.08 so the sides still hang (a skullcap has none)
    yj0 = int(p.PADT + (p.ANCHOR[1] - (-0.08)) * p.S)
    yj1 = int(p.PADT + (p.ANCHOR[1] - (-0.16)) * p.S)
    if yj0 > yj1:
        yj0, yj1 = yj1, yj0
    jaw = int(hair[yj0:yj1].sum())
    ok = drop < 0.040 and jaw > 2000
    return ok, f"bob dome drop {drop:.3f} (< 0.040) jaw hair {jaw} (> 2000)"


M_SKIN, M_BEARD, M_BROW, M_SHIRT = 0, 2, 10, 11       # puppet.wgsl material ids


def check_vulcan(r):
    """--vulcan must add pointed ears (the head silhouette widens at ear height) and upswept outer brows
    (the outer brow rides higher), and nothing when off. Bowl hairline is just --hairline straight."""
    on = GpuPuppet(dict(CFG, headphones=False, glasses=False, hairline="straight", vulcan=True),
                   p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    off = GpuPuppet(dict(CFG, headphones=False, glasses=False, hairline="straight"),
                    p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)

    def idmap(g, st):
        g.debug_view = 3
        c, a, _ = g.head(st)
        g.debug_view = 0
        return np.rint(c[..., 2].astype(np.float32) / 16).astype(int), a > 0.999

    ion, hon = idmap(on, state())
    ioff, hoff = idmap(off, state())
    # ears: skin fills the ear-tip region (narrow bands just outside the head centre, upper-mid rows)
    # that is hair or background on the bare head
    reg = np.zeros((p.OUT_H, p.S), bool)
    reg[195:320, 95:135] = True
    reg[195:320, 377:417] = True
    ear = int(((ion == M_SKIN) & hon & reg).sum()) - int(((ioff == M_SKIN) & hoff & reg).sum())

    def brow_mean(idm, h):                                 # mean row of the brow pixels
        ys = np.nonzero((idm == M_BROW) & h)[0]
        return float(ys.mean()) if ys.size else 0.0

    rise = brow_mean(ioff, hoff) - brow_mean(ion, hon)     # > 0 = vulcan brows ride higher (smaller rows)
    bad = []
    if ear < 600:
        bad.append(("ears", ear))
    if rise < 10:
        bad.append(("brow sweep", round(rise, 1)))
    return not bad, f"vulcan: ear skin px {ear}, brow rise {rise:.0f}px {bad[:2]}"


def check_wizard_hat(r):
    """--wizard-hat must add a tall brimmed hat above the crown (felt, reusing M_SHIRT in the head pass)
    and nothing when off."""
    on = GpuPuppet(dict(CFG, headphones=False, wizard_hat=True), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    off = GpuPuppet(dict(CFG, headphones=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)

    def idmap(g, st):
        g.debug_view = 3
        c, a, _ = g.head(st)
        g.debug_view = 0
        return np.rint(c[..., 2].astype(np.float32) / 16).astype(int), a > 0.999

    ion, hon = idmap(on, state())
    _, hoff = idmap(off, state())
    top = slice(0, int(p.OUT_H * 0.34))                    # headroom above the crown
    added = int((hon[top] & ~hoff[top]).sum())             # hat area the bare head lacks
    hat_mat = int(((ion == M_SHIRT) & hon).sum())          # hat uses the shirt id in head mode
    bad = []
    if added < 3000:
        bad.append(("hat area", added))
    if hat_mat < 1500:
        bad.append(("hat material", hat_mat))
    return not bad, f"wizard hat: added top pixels {added}, M_SHIRT px {hat_mat} {bad[:2]}"


def check_teeth(r):
    """--teeth adds upper and lower rows of teeth (enamel, reusing M_BUTTON in the head pass) that show
    when the mouth is open and stay hidden behind the closed lips; nothing when the flag is off."""
    on = GpuPuppet(dict(CFG, headphones=False, glasses=False, teeth=True),
                   p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    off = GpuPuppet(dict(CFG, headphones=False, glasses=False),
                    p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)

    reg = np.zeros((p.OUT_H, p.S), bool)
    reg[310:510, 171:341] = True                        # the mouth region (M_BUTTON lives only here on a head)

    def teeth_px(g, st):
        g.debug_view = 3
        c, a, _ = g.head(st)
        g.debug_view = 0
        idm = np.rint(c[..., 2].astype(np.float32) / 16).astype(int)
        return int(((idm == M_BUTTON) & (a > 0.999) & reg).sum())

    open_on = teeth_px(on, state(mouth=0.8))
    open_off = teeth_px(off, state(mouth=0.8))
    closed_on = teeth_px(on, state(mouth=0.0))
    bad = []
    if open_on < 180:
        bad.append(("open teeth px", open_on))
    if open_off != 0:
        bad.append(("teeth with flag off", open_off))
    if closed_on > 80:
        bad.append(("teeth through closed lips", closed_on))
    return not bad, f"teeth: open {open_on}px, off {open_off}px, closed {closed_on}px {bad[:2]}"


def check_wizard(r):
    """The --wizard-hat preset is a full wizard: the hat, long hair hanging below the jaw (M_HAIR) and a
    long beard hanging well below the chin (M_BEARD in the lower canvas), vs a bare-headed baseline."""
    on = GpuPuppet(WIZ, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    off = GpuPuppet(dict(WIZ, long_hair=False, long_beard=False, full_beard=False),
                    p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)

    def idmap(g, st):
        g.debug_view = 3
        c, a, _ = g.head(st)
        g.debug_view = 0
        return np.rint(c[..., 2].astype(np.float32) / 16).astype(int), a > 0.999

    ion, hon = idmap(on, state())
    ioff, hoff = idmap(off, state())
    low = slice(int(p.OUT_H * 0.72), p.OUT_H)               # well below the chin
    beard = int(((ion[low] == M_BEARD) & hon[low]).sum()) - int(((ioff[low] == M_BEARD) & hoff[low]).sum())
    # the wizard's front hair frames to the jaw (not long tails beside the beard); check total hair volume
    hair = int(((ion == M_HAIR) & hon).sum()) - int(((ioff == M_HAIR) & hoff).sum())
    hat = int(((ion == M_SHIRT) & hon).sum())
    bad = []
    if beard < 2000:
        bad.append(("long beard", beard))
    if hair < 3000:
        bad.append(("hair", hair))
    if hat < 1500:
        bad.append(("hat", hat))
    return not bad, f"wizard preset: beard px {beard}, hair px {hair}, hat px {hat} {bad[:2]}"


def check_wizard_hat_hair(r):
    """Long hair must not poke through the wizard hat. The crown hair ellipsoid once stuck through
    the brim (grey-on-grey hid it; a darker hair colour made the leak obvious). Measured as M_HAIR
    pixels in the with-hair render that land where the hat-only render is M_SHIRT."""
    hat_only = GpuPuppet(dict(WIZ, long_hair=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    both = GpuPuppet(WIZ, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    worst = 0
    for yaw in (-20, 0, 20):
        def idmap(g):
            g.debug_view = 3
            c, a, _ = g.head(state(yaw=yaw))
            g.debug_view = 0
            return np.rint(c[..., 2].astype(np.float32) / 16).astype(int), a > 0.999
        ih, ah = idmap(hat_only)
        ib, ab = idmap(both)
        hat_region = (ih == M_SHIRT) & ah
        worst = max(worst, int(((ib == M_HAIR) & ab & hat_region).sum()))
    return worst < 80, f"hair pixels through the hat (worst pose): {worst} (< 80)"


def check_wizard_forehead(r):
    """The band between the hat brim and the brows must not be hat or hair. A low wide cone once
    wrapped the forehead in gray hat felt (and the long-hair crown sat on it as bangs). Centre
    strip, front view and looking up: the pose that made the gray forehead obvious. Brows, lids
    and eyes in this band are the face; they are not the bug."""
    g = GpuPuppet(WIZ, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    # world y 0.12..0.20 is above the eyes (0.07) and below a brim that sits around 0.28
    y0 = int(p.PADT + (p.ANCHOR[1] - 0.20) * p.S)
    y1 = int(p.PADT + (p.ANCHOR[1] - 0.12) * p.S)
    x0, x1 = p.S // 2 - 28, p.S // 2 + 28
    worst = 0.0
    worst_note = ""
    for pitch in (0, -18):
        g.debug_view = 3
        c, a, _ = g.head(state(pitch=pitch))
        g.debug_view = 0
        ids = np.rint(c[..., 2].astype(np.float32) / 16).astype(int)
        solid = a[y0:y1, x0:x1] > 0.999
        n = int(solid.sum())
        if n < 80:
            return False, f"forehead strip empty at pitch {pitch} ({n} px)"
        hair = int(((ids[y0:y1, x0:x1] == M_HAIR) & solid).sum())
        hat = int(((ids[y0:y1, x0:x1] == M_SHIRT) & solid).sum())
        share = (hair + hat) / n
        if share > worst:
            worst = share
            worst_note = f"pitch {pitch}: hair {hair} hat {hat} / {n}"
    return worst < 0.20, f"forehead hat+hair share {worst:.2f} (< 0.20) {worst_note}"


def check_high_forehead(r):
    """The default head is a stuffed bag with a high forehead: the band above the brows is not a
    hair helmet. Widow-peak hair once covered this band. Heavy brows sit in the same rows, so
    this measures hair share, not skin share."""
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c, a, _ = g.head(state())
    g.debug_view = 0
    ids = np.rint(c[..., 2].astype(np.float32) / 16).astype(int)
    # world y 0.16..0.24: above the brows (~0.15), across the forehead
    y0 = int(p.PADT + (p.ANCHOR[1] - 0.24) * p.S)
    y1 = int(p.PADT + (p.ANCHOR[1] - 0.16) * p.S)
    x0, x1 = p.S // 2 - 40, p.S // 2 + 40
    solid = a[y0:y1, x0:x1] > 0.999
    n = int(solid.sum())
    if n < 200:
        return False, f"forehead strip empty ({n} px)"
    skin = int(((ids[y0:y1, x0:x1] == M_SKIN) & solid).sum())
    hair = int(((ids[y0:y1, x0:x1] == M_HAIR) & solid).sum())
    share = hair / n
    return share < 0.10, f"forehead hair share {share:.2f} (< 0.10) skin {skin} hair {hair} / {n}"


def _sil_width(a, wy, band=3):
    y = int(p.PADT + (p.ANCHOR[1] - wy) * p.S)
    row = a[max(0, y - band): y + band + 1] > 0.999
    cols = np.nonzero(row.any(0))[0]
    return int(cols[-1] - cols[0]) if len(cols) else 0


def check_jowls(r):
    """The default head is an oval bag, not a pear: the jaw tapers. Chipmunk jowl pouches once
    made a second bulge, wider at the chin than at the mouth hinge."""
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False, beard_on=False),
                  p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    _, a, _ = g.head(state())
    hinge = _sil_width(a, -0.16)
    jowl = _sil_width(a, -0.27)
    if hinge < 80:
        return False, f"hinge silhouette empty ({hinge} px)"
    ratio = jowl / hinge
    return ratio < 1.02, f"jowl/hinge {ratio:.3f} (< 1.02) jowl {jowl} hinge {hinge}"


def check_combover(r):
    """Receding hair is a comb-over: hair on the crown, skin at the temples. A bald horseshoe
    (hair only on the upper sides) and a felt helmet wrapping the forehead both failed this."""
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c, a, _ = g.head(state())
    g.debug_view = 0
    ids = np.rint(c[..., 2].astype(np.float32) / 16).astype(int)

    def band(y0w, y1w, x0w, x1w):
        y0 = int(p.PADT + (p.ANCHOR[1] - y1w) * p.S)
        y1 = int(p.PADT + (p.ANCHOR[1] - y0w) * p.S)
        if y0 > y1:
            y0, y1 = y1, y0
        cx = p.S // 2
        xa = cx + int(x0w * p.S)
        xb = cx + int(x1w * p.S)
        if xa > xb:
            xa, xb = xb, xa
        solid = a[y0:y1, xa:xb] > 0.999
        n = int(solid.sum())
        hair = int(((ids[y0:y1, xa:xb] == M_HAIR) & solid).sum())
        skin = int(((ids[y0:y1, xa:xb] == M_SKIN) & solid).sum())
        return n, hair, skin

    cn, ch, cs = band(0.26, 0.34, -0.10, 0.10)
    if cn < 200:
        return False, f"crown strip empty ({cn} px)"
    crown = ch / cn
    # temples: forehead corners, in front of the receded line (not the hair on the sides of the head)
    tn, th, ts = band(0.16, 0.22, 0.08, 0.14)
    ln, lh, ls = band(0.16, 0.22, -0.14, -0.08)
    if min(tn, ln) < 80:
        return False, f"temple strip empty L {ln} R {tn}"
    temple_hair = max(th / tn, lh / ln)
    # side hair from the front: a receding comb-over still has hair above the ears, not a tiny top cap
    sn, sh, ss = band(0.10, 0.22, 0.18, 0.26)
    side = sh / sn if sn else 0.0
    ok = crown > 0.40 and temple_hair < 0.22 and side > 0.20
    return ok, (f"crown hair {crown:.2f} (> 0.40) {ch}/{cn}; "
                f"temple hair L {lh / ln:.2f} R {th / tn:.2f} (< 0.22); "
                f"side hair {side:.2f} (> 0.20) {sh}/{sn}")


def check_goatee_width(r):
    """The goatee is a sewn-on felt pad covering the chin, not a thin paintbrush hanging off a point."""
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False, mustache=False, full_beard=False),
                  p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c, a, _ = g.head(state())
    g.debug_view = 0
    ids = np.rint(c[..., 2].astype(np.float32) / 16).astype(int)
    # world y -0.34..-0.26: the chin. Image-row grows downward, so -0.26 (higher) is y0.
    y0 = int(p.PADT + (p.ANCHOR[1] - (-0.26)) * p.S)
    y1 = int(p.PADT + (p.ANCHOR[1] - (-0.34)) * p.S)
    band = (a[y0:y1] > 0.999) & (ids[y0:y1] == M_BEARD)
    if not band.any():
        return False, "no goatee at the chin"
    cols = np.nonzero(band.any(0))[0]
    span = int(cols[-1] - cols[0])
    return span > 90, f"goatee width at chin {span} px (> 90)"


def check_brows(r):
    """Default brows are dark, heavy strips. Pale gray felt erasers once sat on the bag."""
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c3, a, _ = g.head(state())
    g.debug_view = 0
    col, _, _ = g.head(state())
    ids = np.rint(c3[..., 2].astype(np.float32) / 16).astype(int)
    y0 = int(p.PADT + (p.ANCHOR[1] - 0.20) * p.S)
    y1 = int(p.PADT + (p.ANCHOR[1] - 0.14) * p.S)
    brow = (a[y0:y1] > 0.999) & (ids[y0:y1] == M_BROW)
    n = int(brow.sum())
    if n < 250:
        return False, f"too few brow pixels {n} (> 250)"
    lit = float(col[y0:y1][brow].astype(np.float32).mean())
    return lit < 120, f"brow lightness {lit:.0f} (< 120) n={n}"


def check_goatee_taper(r):
    """The hanging goatee tapers to a point. A gray felt sausage (tip almost as wide as the chin)
    once hung off the bag; the target likeness is a long pointed beard."""
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False, mustache=False, full_beard=False),
                  p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c, a, _ = g.head(state())
    g.debug_view = 0
    ids = np.rint(c[..., 2].astype(np.float32) / 16).astype(int)

    def width(y0w, y1w):
        y0 = int(p.PADT + (p.ANCHOR[1] - y1w) * p.S)
        y1 = int(p.PADT + (p.ANCHOR[1] - y0w) * p.S)
        if y0 > y1:
            y0, y1 = y1, y0
        band = (a[y0:y1] > 0.999) & (ids[y0:y1] == M_BEARD)
        if not band.any():
            return 0
        cols = np.nonzero(band.any(0))[0]
        return int(cols[-1] - cols[0])

    chin = width(-0.34, -0.26)
    tip = width(-0.56, -0.48)
    if chin < 90:
        return False, f"chin goatee too thin {chin} px"
    if tip < 20:
        return False, f"goatee does not reach a tip (width {tip} at y -0.56..-0.48)"
    ratio = tip / chin
    return ratio < 0.55, f"goatee taper tip/chin {ratio:.3f} (< 0.55) tip {tip} chin {chin}"


def check_goatee_silk(r):
    """The hanging goatee is a light silver strand mass. Gray felt pile once read as a stuffed
    pad hanging off the chin."""
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False, mustache=False, full_beard=False),
                  p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c3, a, _ = g.head(state())
    g.debug_view = 0
    col, _, _ = g.head(state())
    ids = np.rint(c3[..., 2].astype(np.float32) / 16).astype(int)
    y0 = int(p.PADT + (p.ANCHOR[1] - (-0.36)) * p.S)
    y1 = int(p.PADT + (p.ANCHOR[1] - (-0.52)) * p.S)
    if y0 > y1:
        y0, y1 = y1, y0
    beard = (a[y0:y1] > 0.999) & (ids[y0:y1] == M_BEARD)
    n = int(beard.sum())
    if n < 400:
        return False, f"too little hanging goatee {n} (> 400)"
    lit = float(col[y0:y1][beard].astype(np.float32).mean())
    return lit > 148, f"hanging goatee lightness {lit:.0f} (> 148) n={n}"


def check_hair_pepper(r):
    """Default scalp hair is salt-and-pepper brown: gray mixed through the crown, not a solid
    brown cap. Chroma is R−B on hair pixels (brown is high, gray is near 0)."""
    g = GpuPuppet(dict(CFG, headphones=False, glasses=False), p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c3, a, _ = g.head(state())
    g.debug_view = 0
    col, _, _ = g.head(state())
    ids = np.rint(c3[..., 2].astype(np.float32) / 16).astype(int)

    def chroma(y0w, y1w, x0w, x1w):
        y0 = int(p.PADT + (p.ANCHOR[1] - y1w) * p.S)
        y1 = int(p.PADT + (p.ANCHOR[1] - y0w) * p.S)
        if y0 > y1:
            y0, y1 = y1, y0
        cx = p.S // 2
        xa, xb = cx + int(x0w * p.S), cx + int(x1w * p.S)
        if xa > xb:
            xa, xb = xb, xa
        hit = (a[y0:y1, xa:xb] > 0.999) & (ids[y0:y1, xa:xb] == M_HAIR)
        n = int(hit.sum())
        if n < 80:
            return n, 0.0
        px = col[y0:y1, xa:xb][hit].astype(np.float32)
        return n, float((px[:, 2] - px[:, 0]).mean())

    cn, cc = chroma(0.26, 0.34, -0.10, 0.10)
    ln, lc = chroma(0.10, 0.20, -0.24, -0.16)
    rn, rc = chroma(0.10, 0.20, 0.16, 0.24)
    if cn < 200:
        return False, f"crown hair empty ({cn} px)"
    if min(ln, rn) < 80:
        return False, f"side hair empty L {ln} R {rn}"
    side = 0.5 * (lc + rc)
    ok = cc < 37.0 and side < cc - 5.0
    return ok, (f"crown chroma {cc:.1f} (< 37) n={cn}; "
                f"side chroma L {lc:.1f} R {rc:.1f} (< crown-5)")


def check_wizard_temples(r):
    """Wizard long hair must show as felt tufts at the temples, beside the forehead and
    just under the brim. A hard z-cut once shaved that band bald from the front."""
    g = GpuPuppet(WIZ, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    g.debug_view = 3
    c, a, _ = g.head(state())
    g.debug_view = 0
    ids = np.rint(c[..., 2].astype(np.float32) / 16).astype(int)
    # on-face temples: world y 0.08..0.22 (brim down to the eyes), |x| 0.12..0.20
    # (wider |x| is the silhouette behind the head, which still counted after a z-cut
    # shaved the actual tufts)
    y0 = int(p.PADT + (p.ANCHOR[1] - 0.22) * p.S)
    y1 = int(p.PADT + (p.ANCHOR[1] - 0.08) * p.S)
    cx = p.S // 2
    x0 = int(0.12 * p.S)
    x1 = int(0.20 * p.S)

    def hair(xa, xb):
        return int(((ids[y0:y1, xa:xb] == M_HAIR) & (a[y0:y1, xa:xb] > 0.999)).sum())

    left = hair(cx - x1, cx - x0)
    right = hair(cx + x0, cx + x1)
    worst = min(left, right)
    return worst > 200, f"temple hair L {left} R {right} (> 200) rows {y0}:{y1}"


def check_wizard_beard(r):
    """The long beard must stay opaque when looking up. A thin noisy slab once punched a hole
    through the lower beard. Measured as interior holes of the beard silhouette, not the
    background beside the tapering tip."""
    g = GpuPuppet(WIZ, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN, ss=1)
    _, a, _ = g.head(state(pitch=-18))
    y0 = int(p.OUT_H * 0.70)
    roi = a[y0:]
    solid = (roi > 0.5).astype(np.uint8)
    cnts, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(solid)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    core = cv2.erode(filled, np.ones((7, 7), np.uint8)) > 0
    holes = int(((roi < 0.5) & core).sum())
    return holes < 80, f"beard interior holes looking up: {holes} (< 80)"


def check_roll(r):
    """The torso tilts the same way as the head and keeps its collar point pinned (the neck base)."""
    w, h, ox, oy = 400, 300, 200, 100
    c = np.zeros((h, w, 3), np.uint8)
    a = np.zeros((h, w), np.float32)
    a[oy - 60:oy - 50, ox - 3:ox + 4] = 1.0                 # a marker straight above the collar (neck top)
    rc_, ra, nox, noy = p.roll_sprite(c, a, ox, oy, 15.0)
    ys, xs = np.nonzero(ra > 0.5)
    body_dx = xs.mean() - nox
    M = p.head_matrix(640, 360, 200, 15.0, 1.0)              # head rolled +15: where does "up" go?
    up = M @ np.array((p.ANCHOR[0] * p.S, p.ANCHOR[1] * p.S + p.PADT - 50, 1.0))
    ctr = M @ np.array((p.ANCHOR[0] * p.S, p.ANCHOR[1] * p.S + p.PADT, 1.0))
    head_dx = up[0] - ctr[0]
    same = np.sign(body_dx) == np.sign(head_dx) and abs(body_dx) > 5
    # marker distance from the pivot is preserved (rotation about the collar point)
    dist = np.hypot(xs.mean() - nox, ys.mean() - noy)
    return same and abs(dist - 55) < 3, f"torso dx {body_dx:.1f} vs head dx {head_dx:.1f}; pivot distance {dist:.1f} (55)"


def check_style(r):
    """Auto-style decisions from measurements (thresholds from the owner's frames): shaved upper lip
    0.02 vs mustache 0.33+; goatee 0.39+; jaw without beard 0.12-0.21. Colors are relative to skin.
    Explicit switches must override the detected style."""
    import argparse

    def s(mu, go, jaw, hair, beard, brow, skin=(120.0, 20.0)):
        return {"mustache": mu, "goatee": go, "jaw": jaw, "skin": list(skin),
                "hair": list(hair), "beard": list(beard) if beard else None, "brow": list(brow) if brow else None}

    bad = []
    owner = puppet_style.decide([s(0.02, 0.48, 0.16, (91, 9), (87, 4.5), (57, 8.5), (121, 21))] * 3)
    if not (owner["goatee"] and not owner["mustache"] and not owner["full_beard"]
            and (owner["hair"], owner["beard"], owner["brow"]) == ("gray", "gray", "salt")):
        bad.append(("owner today", puppet_style.summary(owner)))
    full = puppet_style.decide([s(0.6, 0.9, 0.7, (30, 4), (28, 4), (25, 4))])
    if not (full["mustache"] and full["full_beard"] and full["beard"] == "black"):
        bad.append(("full dark beard", puppet_style.summary(full)))
    shaved = puppet_style.decide([s(0.03, 0.1, 0.1, (60, 18), None, (50, 16))])
    if shaved["goatee"] or shaved["mustache"] or shaved["full_beard"] or shaved["hair"] != "brown":
        bad.append(("clean-shaven brunette", puppet_style.summary(shaved)))
    if puppet_style.decide([]) is not None:
        bad.append(("no frames", "should be None"))
    flags = argparse.Namespace(hair="white", beard=None, brows=None, no_beard=True, full_beard=False,
                               mustache=True, no_mustache=False)
    lk = p.look(flags, owner)
    if lk["hair"] != p.HAIR["white"] or lk["beard_on"] or not lk["mustache"] or lk["beard"] != p.HAIR["gray"]:
        bad.append(("flags override", lk))
    return not bad, f"style decisions wrong: {len(bad)} {bad[:2]}"


def timing(r):
    st = state(0.5, 15, 5, (0.3, 0.0), 0.2)
    r["g"].head(st)  # warm-up
    t = time.perf_counter()
    for _ in range(10):
        r["g"].head(st)
    head = (time.perf_counter() - t) * 100
    t = time.perf_counter()
    r["g"].body(0.1, 1.25, 0.45)
    body = (time.perf_counter() - t) * 1000
    return True, f"GPU head: {head:.1f} ms, body: {body:.1f} ms"


def sheets(r, out):
    os.makedirs(out, exist_ok=True)
    poses = [state(), state(0.9, 0, 0, (1, 0)), state(0.3, 0, 0, (0, 1), -1), state(0.2, -25, 0, (0, 0), 1),
             state(0.9, 0, -18), state(0.0, 30, 10)]
    tiles = []
    for st in poses:
        c, a, _ = r["g"].head(st)
        tiles.append(cv2.resize(on_red(c, a), (300, int(300 * a.shape[0] / a.shape[1]))))
    cv2.imwrite(os.path.join(out, "poses.png"), np.hstack(tiles))
    bodies = []
    for yaw in (-0.25, 0.0, 0.25):
        c, a, _, _ = r["g"].body(yaw, 1.25, 0.45)
        bodies.append(cv2.resize(on_red(c, a), (400, int(400 * a.shape[0] / a.shape[1]))))
    cv2.imwrite(os.path.join(out, "body.png"), np.hstack(bodies))
    fem = GpuPuppet(FEM, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN)
    tiles = []
    for st in poses:
        c, a, _ = fem.head(st)
        tiles.append(cv2.resize(on_red(c, a), (300, int(300 * a.shape[0] / a.shape[1]))))
    cv2.imwrite(os.path.join(out, "female.png"), np.hstack(tiles))
    # vulcan (ears + brows + bowl) and wizard hat, a few poses each
    for name, extra in (("vulcan", dict(CFG, headphones=False, glasses=False, hairline="straight", vulcan=True)),
                        ("wizard_hat", WIZ),
                        ("teeth", dict(CFG, headphones=False, glasses=False, teeth=True))):
        g = GpuPuppet(extra, p.S, p.PADT, p.OUT_H, p.MOUTH_OPEN)
        tiles = []
        for st in poses:
            c, a, _ = g.head(st)
            tiles.append(cv2.resize(on_red(c, a), (300, int(300 * a.shape[0] / a.shape[1]))))
        cv2.imwrite(os.path.join(out, name + ".png"), np.hstack(tiles))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/puppetcam_check")
    args = ap.parse_args()
    r = {"g": renderer(CFG),
         "bare": renderer(dict(CFG, headphones=False, glasses=False))}
    ok_all = True
    for name, fn in (("holes", check_holes), ("strays", check_strays), ("smooth", check_smooth),
                     ("nose", check_nose), ("felt", check_felt), ("body", check_body), ("neck", check_neck), ("erase", check_erase),
                     ("plate", check_plate_mismatch), ("style", check_style),
                     ("hairline", check_hairline), ("forehead", check_high_forehead),
                     ("jowls", check_jowls), ("combover", check_combover),
                     ("goatee", check_goatee_width), ("taper", check_goatee_taper),
                     ("silk", check_goatee_silk), ("pepper", check_hair_pepper),
                     ("brows", check_brows),
                     ("roll", check_roll), ("mouth", check_mouth),
                     ("outline", check_outline), ("smile", check_smile),
                     ("female", check_female), ("female_mouth", check_female_mouth),
                     ("female_crown", check_female_crown),
                     ("female_bob", check_female_bob),
                     ("vulcan", check_vulcan), ("wizard_hat", check_wizard_hat),
                     ("wizard", check_wizard), ("wizard_hat_hair", check_wizard_hat_hair),
                     ("wizard_forehead", check_wizard_forehead),
                     ("wizard_temples", check_wizard_temples),
                     ("wizard_beard", check_wizard_beard),
                     ("teeth", check_teeth),
                     ("timing", timing)):
        ok, msg = fn(r)
        ok_all &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name:7s} {msg}")
    sheets(r, args.out)
    print(f"contact sheet: {os.path.join(args.out, 'poses.png')}")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
