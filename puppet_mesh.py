"""Sculpted 3D parametric puppet meshes, shell-fur density atlas, and wispy hair/beard strands.

Supports all puppetcam presets natively with soft sculpted anatomy, 16-shell extruded fleece fur,
and alpha-blended wispy hair/beard ribbons (zero brick bobs, sausage lips, or ruler-cut beards):
  - Default (male): longer pear-shaped foam head, subtle jowls, broad nose bridge, nasolabial
    folds, forehead worry lines, swept salt-and-pepper crown/temple hair, airy wispy goatee,
    sleek wide trapezoidal glasses.
  - --female: shorter softer heart/oval face, delicate rounded chin, smaller tapered nose, higher
    slim arched brows, curved upper lashline + outer lashes, soft sculpted muted-rose lips,
    layered wavy shoulder-length hair parted off-center, subtle bust contour.
  - --vulcan: pointed sculpted ears swept up and back, sleek upswept brows, straight fringe.
  - --wizard-hat: snug floppy conical felt hat (zero floating saucer, zero brow clipping),
    flowing wispy silver hair emerging under the brim, long wispy pointed silver beard, mustache.
  - --full-beard / --mustache: wispy layered cheek/jaw beard and feathered drooping mustache.
  - --hairline (widow/straight/receding/bald), --pez, --long, --headphones, --teeth.

Vertex layout (12 float32 = 48 bytes per vertex):
  pos.xyz, normal.xyz, color.rgb (linear), group (0=upper, 1=lower), mat_id, fur_scale
  mat_id: 0=fleece_skin, 1=fleece_shirt/hat, 2=velvet_mouth, 3=felt_tongue, 4=eye,
          5=glasses/headphones, 6=brow_fur, 7=button/teeth, 8=scalp_base/lash, 9=eyelid
"""
import math

import cv2
import numpy as np

HINGE = np.array((0.0, -0.145, -0.04), np.float32)
NOSE_TIP = np.array((0.0, -0.025, 0.305), np.float32)
EYE_C = np.array((0.072, 0.068, 0.180), np.float32)
EYE_R = 0.056
DEFAULT_LIP = (90, 75, 160)   # BGR muted berry rose


def _lin(bgr):
    return np.array([(c / 255.0) ** 2.2 for c in bgr[::-1]], np.float32)


def _compute_normals(pos, idx):
    n = np.zeros_like(pos, dtype=np.float32)
    tri = pos[idx]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    np.add.at(n, idx[:, 0], fn)
    np.add.at(n, idx[:, 1], fn)
    np.add.at(n, idx[:, 2], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-6)


def _pack_mesh(pos, idx, color_rgb, group, mat_id, fur_scale=1.0, normal=None):
    n = _compute_normals(pos, idx) if normal is None else normal
    V = len(pos)
    col = np.broadcast_to(np.asarray(color_rgb, np.float32), (V, 3))
    grp = (np.broadcast_to(np.asarray(group, np.float32).reshape(-1, 1), (V, 1))
           if np.ndim(group) else np.full((V, 1), float(group), np.float32))
    mat = np.full((V, 1), float(mat_id), np.float32)
    fsc = (np.broadcast_to(np.asarray(fur_scale, np.float32).reshape(-1, 1), (V, 1))
           if np.ndim(fur_scale) else np.full((V, 1), float(fur_scale), np.float32))
    verts = np.hstack([pos.astype(np.float32), n.astype(np.float32), col, grp, mat, fsc])
    return verts[idx.reshape(-1)]


def _uv_sphere_idx(nu, nv):
    r = np.arange(nv)[:, None]
    c = np.arange(nu)[None, :]
    a = r * (nu + 1) + c
    b = a + 1
    d = a + (nu + 1)
    e = d + 1
    t1 = np.stack([a, b, e], axis=-1).reshape(-1, 3)
    t2 = np.stack([a, e, d], axis=-1).reshape(-1, 3)
    return np.vstack([t1, t2]).astype(np.int32)


def make_shell_fur_map(size=512, seed=101):
    """Seamless 512x512 shell-fur texture (uint8 RGBA):
      R = fiber height (0..255; shell passes when layer_t <= R/255)
      G = fiber tip brightness / AO (0..255)
      B = fiber random curl tint (0..255, 128 = neutral)
      A = density coverage (0..255)
    """
    rng = np.random.default_rng(seed)
    hmap = np.zeros((size, size), np.float32)
    bright = np.full((size, size), 150.0, np.float32)
    tint = np.full((size, size), 128.0, np.float32)

    n_tufts = 26000
    xs = rng.uniform(0, size, n_tufts)
    ys = rng.uniform(0, size, n_tufts)
    hs = rng.uniform(0.32, 1.0, n_tufts) ** 0.72 * 255.0
    rs = rng.choice([1, 1, 2, 2, 3], size=n_tufts, p=[0.20, 0.34, 0.24, 0.14, 0.08])
    br = rng.uniform(140.0, 255.0, n_tufts)
    tn = rng.uniform(106.0, 152.0, n_tufts)

    for i in range(n_tufts):
        cx, cy = int(xs[i]), int(ys[i])
        rad = int(rs[i])
        hv, bv, tv = float(hs[i]), float(br[i]), float(tn[i])
        cv2.circle(hmap, (cx, cy), rad, hv, -1, cv2.LINE_AA)
        cv2.circle(bright, (cx, cy), rad, bv, -1, cv2.LINE_AA)
        cv2.circle(tint, (cx, cy), rad, tv, -1, cv2.LINE_AA)
        if cx < rad or cx >= size - rad or cy < rad or cy >= size - rad:
            for ox in (-size, 0, size):
                for oy in (-size, 0, size):
                    if ox == 0 and oy == 0:
                        continue
                    nx, ny = cx + ox, cy + oy
                    if -rad <= nx < size + rad and -rad <= ny < size + rad:
                        cv2.circle(hmap, (nx, ny), rad, hv, -1, cv2.LINE_AA)
                        cv2.circle(bright, (nx, ny), rad, bv, -1, cv2.LINE_AA)
                        cv2.circle(tint, (nx, ny), rad, tv, -1, cv2.LINE_AA)

    hmap = cv2.GaussianBlur(hmap, (3, 3), 0.55)
    hmap = np.clip((hmap - 70.0) * 1.45, 0.0, 255.0)
    return np.stack([hmap, bright, tint, np.clip(hmap * 1.15, 0.0, 255.0)], axis=-1).astype(np.uint8)


# ------------------------------------------------------------------ shared helpers

def _build_tube(pts, radii, n_seg=10, closed=False, group=0.0, mat_id=5, color=(0.04, 0.04, 0.045), fur_scale=0.0):
    pts = np.asarray(pts, np.float32)
    M = len(pts)
    if np.ndim(radii) == 0:
        radii = np.full(M, float(radii), np.float32)
    tang = np.zeros_like(pts)
    if closed:
        tang = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    else:
        tang[1:-1] = pts[2:] - pts[:-2]
        tang[0] = pts[1] - pts[0]
        tang[-1] = pts[-1] - pts[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    verts_p, verts_n = [], []
    ref = np.array((0.0, 0.0, 1.0), np.float32)
    for i in range(M):
        t = tang[i]
        rref = np.array((0.0, 1.0, 0.0), np.float32) if abs(np.dot(t, ref)) > 0.92 else ref
        uvec = np.cross(t, rref)
        uvec /= max(np.linalg.norm(uvec), 1e-6)
        vvec = np.cross(t, uvec)
        ring_n = np.cos(ang)[:, None] * uvec + np.sin(ang)[:, None] * vvec
        verts_p.append(pts[i] + ring_n * radii[i])
        verts_n.append(ring_n)
    pos = np.vstack(verts_p)
    nor = np.vstack(verts_n)
    idx = []
    stride = n_seg + 1
    limit = M if closed else M - 1
    for i in range(limit):
        i2 = (i + 1) % M
        for j in range(n_seg):
            a = i * stride + j
            b = a + 1
            d = i2 * stride + j
            e = d + 1
            idx.append((a, b, e))
            idx.append((a, e, d))
    return _pack_mesh(pos, np.asarray(idx, np.int32), color, group=group, mat_id=mat_id,
                      fur_scale=fur_scale, normal=nor)


# ------------------------------------------------------------------ sculpted head

def _build_head_shell(cfg):
    female = bool(cfg.get("female"))
    long_k = float(np.clip(cfg.get("long", 1.0), 0.0, 1.2))
    pez = float(np.clip(cfg.get("pez", 0.35), 0.0, 1.0))

    nu, nv = 96, 84
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, math.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)

    dx = np.sin(vv) * np.sin(uu)
    dy = np.cos(vv)
    dz = np.sin(vv) * np.cos(uu)
    lower = np.clip(-dy, 0.0, 1.0)

    if female:
        # soft heart/oval feminine face: wider temples/cheeks, delicate tapered chin, NO heavy jowls
        cheek_bulge = np.exp(-((dy - 0.02) / 0.34) ** 2)
        rx = 0.214 + 0.014 * cheek_bulge - 0.056 * (lower ** 1.55)
        ry = 0.292 + 0.028 * (long_k - 1.0)
        rz = 0.194 + 0.010 * cheek_bulge - 0.022 * (lower ** 1.6)
    else:
        # longer pear-shaped male head with subtle lower-cheek jowls
        cheek_bulge = np.exp(-((dy + 0.25) / 0.36) ** 2)
        jowl_bulge = np.exp(-((dy + 0.56) / 0.28) ** 2) * (np.abs(dx) ** 0.7)
        rx = 0.236 + 0.022 * cheek_bulge + 0.028 * jowl_bulge - 0.016 * (lower ** 2.6)
        ry = 0.332 + 0.030 * long_k
        rz = 0.205 + 0.016 * cheek_bulge + 0.014 * jowl_bulge

    # gentle --pez squaring (always keeps softly rounded foam corners — never an ugly raw brick)
    if pez > 0.45 and not female:
        sq = (pez - 0.45) * 0.42
        sx = np.sign(dx) * (np.abs(dx) ** (1.0 - 0.28 * sq))
        sy = np.sign(dy) * (np.abs(dy) ** (1.0 - 0.22 * sq))
        x = (dx * (1.0 - sq) + sx * sq) * rx
        y = (dy * (1.0 - sq) + sy * sq) * ry
    else:
        x = dx * rx
        y = dy * ry
    z = dz * rz

    front = np.clip((dz - 0.05) / 0.95, 0.0, 1.0)
    ax = np.abs(x)

    # subtle organic foam irregularity
    lump = (0.0035 * np.sin(x * 14.0 + y * 9.0) * np.cos(z * 11.0)
            + 0.002 * np.sin(y * 19.0 - z * 13.0)) * (0.45 if female else 1.0)
    x += dx * lump
    y += dy * lump
    z += dz * lump

    # brow ridge & glabella (soft on female, stronger on male)
    brow_y = np.exp(-((y - 0.140) / 0.036) ** 2)
    brow_x = np.exp(-(ax / 0.155) ** 2.4)
    z += (0.010 if female else 0.026) * brow_y * brow_x * front
    glabella = np.exp(-(ax / 0.022) ** 2) * np.exp(-((y - 0.145) / 0.042) ** 2)
    if not female:
        z -= 0.018 * glabella * front
        # two horizontal forehead worry creases
        for cy, depth, hw in ((0.194, 0.0075, 0.115), (0.228, 0.006, 0.095)):
            fm = np.exp(-((y - cy) / 0.009) ** 2) * np.exp(-(ax / hw) ** 2.8)
            z -= depth * fm * front

    # soft eye sockets & gentle cheek fullness
    for sx in (-1.0, 1.0):
        ex, ey = sx * EYE_C[0], EYE_C[1]
        d_eye = np.hypot((x - ex) / 0.068, (y - ey) / 0.058)
        socket = np.exp(-(d_eye ** 2.4))
        z -= (0.024 if female else 0.036) * socket * front
        if not female:
            bag = np.exp(-((x - ex) / 0.062) ** 2) * np.exp(-((y - (ey - 0.062)) / 0.024) ** 2)
            z += 0.016 * bag * front

    # nose: delicate slim button nose on female, broad tapered bridge on male
    if female:
        nt = np.clip((0.088 - y) / 0.130, 0.0, 1.0)
        nose_w = 0.018 + 0.016 * (nt ** 1.2)
        nose_mask = np.exp(-(ax / nose_w) ** 2.1) * np.exp(-(np.abs(y - 0.022) / 0.062) ** 2.2)
        tip_mask = np.exp(-(ax / 0.028) ** 2.0) * np.exp(-((y + 0.020) / 0.030) ** 2.0)
        wing_mask = np.exp(-((ax - 0.020) / 0.016) ** 2.0) * np.exp(-((y + 0.028) / 0.018) ** 2.0)
        z += (0.044 * nose_mask + 0.024 * tip_mask + 0.008 * wing_mask) * front
        nostril = np.exp(-((ax - 0.014) / 0.008) ** 2.0) * np.exp(-((y + 0.040) / 0.008) ** 2.0)
        z -= 0.006 * nostril * front
        naso = np.zeros_like(z)
    else:
        nt = np.clip((0.105 - y) / 0.175, 0.0, 1.0)
        nose_w = 0.026 + 0.030 * (nt ** 1.15)
        nose_mask = np.exp(-(ax / nose_w) ** 2.15) * np.exp(-(np.abs(y - 0.018) / 0.088) ** 2.2)
        tip_mask = np.exp(-(ax / 0.048) ** 2.0) * np.exp(-((y + 0.030) / 0.046) ** 2.0)
        wing_mask = np.exp(-((ax - 0.036) / 0.026) ** 2.0) * np.exp(-((y + 0.042) / 0.028) ** 2.0)
        z += (0.072 * nose_mask + 0.036 * tip_mask + 0.018 * wing_mask) * front
        y -= 0.012 * tip_mask * front
        nostril = np.exp(-((ax - 0.024) / 0.013) ** 2.0) * np.exp(-((y + 0.064) / 0.012) ** 2.0)
        z -= 0.015 * nostril * front
        # deep nasolabial folds
        fold_x = 0.056 + 0.56 * np.clip(-0.028 - y, 0.0, 0.18)
        fold_env = np.clip((-0.015 - y) / 0.03, 0.0, 1.0) * np.clip((y + 0.21) / 0.04, 0.0, 1.0)
        naso = np.exp(-((ax - fold_x) / 0.014) ** 2) * fold_env
        z -= 0.024 * naso * front

    # soft cheeks
    cheek_pad = np.exp(-((ax - (0.105 if female else 0.118)) / 0.062) ** 2) * np.exp(-((y + 0.042) / 0.072) ** 2)
    z += (0.022 if female else 0.028) * cheek_pad * front

    # upper-lip muzzle pad
    muzzle = np.exp(-(ax / (0.078 if female else 0.098)) ** 2.2) * np.exp(-((y + 0.110) / 0.038) ** 2)
    z += (0.014 if female else 0.022) * muzzle * front

    # sculpted mouth recess crease (soft horizontal rest on female, classic downturn on male)
    droop = 0.0 if female else 1.45
    mouth_line = -0.145 - droop * (x ** 2)
    mouth_span = np.exp(-(ax / (0.096 if female else 0.118)) ** 3.2)
    mouth_groove = np.exp(-((y - mouth_line) / 0.014) ** 2) * mouth_span
    z -= (0.022 if female else 0.032) * mouth_groove * front

    # lower lip cushion
    lower_lip = np.exp(-(ax / (0.072 if female else 0.092)) ** 2.4) * np.exp(-((y - (mouth_line - 0.024)) / 0.016) ** 2)
    z += (0.018 if female else 0.028) * lower_lip * front

    # chin cushion (+ jowls on male only)
    if female:
        chin = np.exp(-(ax / 0.076) ** 2.0) * np.exp(-((y + 0.232) / 0.068) ** 2)
        z += 0.018 * chin * front
    else:
        chin = np.exp(-(ax / 0.106) ** 2.0) * np.exp(-((y + 0.258) / 0.080) ** 2)
        jowl_pad = np.exp(-((ax - 0.142) / 0.058) ** 2) * np.exp(-((y + 0.228) / 0.068) ** 2)
        z += (0.026 * chin + 0.022 * jowl_pad) * front

    # STRICT rigid jaw vs upper group: chin/beard never detaches from the jaw!
    is_lower = (y < mouth_line).astype(np.float32)
    back_fade = np.clip((z + 0.04) / 0.14, 0.0, 1.0)
    group = np.where((z > 0.04) & (ax < 0.15), is_lower, is_lower * back_fade)

    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    idx = _uv_sphere_idx(nu, nv)

    # drop mixed upper/lower triangles inside soft mouth footprint (zero vampire fangs!)
    g_flat = group.reshape(-1)
    g0, g1, g2 = g_flat[idx[:, 0]], g_flat[idx[:, 1]], g_flat[idx[:, 2]]
    p0, p1, p2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    zc = (p0[:, 2] + p1[:, 2] + p2[:, 2]) / 3.0
    xc = (p0[:, 0] + p1[:, 0] + p2[:, 0]) / 3.0
    mw = 0.090 if female else 0.118
    mixed = (zc > 0.06) & (np.abs(xc) < mw) & (np.minimum(np.minimum(g0, g1), g2) < 0.35) & (np.maximum(np.maximum(g0, g1), g2) > 0.65)
    idx = idx[~mixed]

    skin_c = _lin(cfg["skin"])
    # subtle blush warmth on female cheeks
    col = np.broadcast_to(skin_c, (len(pos), 3)).copy()
    pf = pos[:, 2] > 0.02
    py = pos[:, 1]
    px = np.abs(pos[:, 0])
    if female:
        blush = np.exp(-((px - 0.108) / 0.055) ** 2) * np.exp(-((py + 0.032) / 0.048) ** 2) * pf
        rose = np.array((0.76, 0.30, 0.34), np.float32)
        col = col * (1.0 - 0.20 * blush[:, None]) + rose * (0.20 * blush[:, None])

    ao = (1.0
          - 0.38 * mouth_groove.reshape(-1) * pf
          - 0.12 * naso.reshape(-1) * pf
          - (0.0 if female else 0.14 * glabella.reshape(-1) * pf)
          - (0.0 if female else 0.08 * (np.exp(-((py - 0.194) / 0.008) ** 2) + np.exp(-((py - 0.228) / 0.008) ** 2)) * np.exp(-(px / 0.11) ** 2.6) * pf)
          - 0.10 * nostril.reshape(-1) * pf)
    col = col * np.clip(ao[:, None], 0.50, 1.0)
    fur_scale = 1.0 - 0.55 * mouth_groove.reshape(-1) * pf
    return _pack_mesh(pos, idx, col, group.reshape(-1), mat_id=0, fur_scale=fur_scale)


def _build_ear(side, cfg):
    skin_c = _lin(cfg["skin"])
    vulcan = bool(cfg.get("vulcan"))
    female = bool(cfg.get("female"))
    nu, nv = 24, 20
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, math.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)
    dx = np.sin(vv) * np.sin(uu)
    dy = np.cos(vv)
    dz = np.sin(vv) * np.cos(uu)
    if vulcan:
        # crisp upward-swept pointed ear
        x = dx * 0.032 + side * 0.222
        y = dy * 0.070 + 0.034
        z = dz * 0.040 - 0.018
        tip_pts = [
            (side * 0.232, 0.052, -0.020),
            (side * 0.258, 0.098, -0.036),
            (side * 0.278, 0.152, -0.056),
        ]
        tip = _build_tube(tip_pts, [0.026, 0.016, 0.003], n_seg=10, closed=False,
                          group=0.0, mat_id=0, color=skin_c, fur_scale=0.80)
        bowl = np.clip(dz, 0.0, 1.0) * np.exp(-(dy / 0.72) ** 2) * np.exp(-(dx / 0.75) ** 2)
        z -= 0.014 * bowl
        base = _pack_mesh(np.stack([x, y, z], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu, nv),
                          skin_c * (1.0 - 0.20 * bowl.reshape(-1)[:, None]), group=0.0, mat_id=0, fur_scale=0.82)
        return np.vstack([base, tip])
    ex = 0.214 if female else 0.244
    x = dx * (0.026 if female else 0.032) + side * ex
    y = dy * (0.058 if female else 0.068) + (0.026 if female else 0.032)
    z = dz * 0.040 - 0.018
    bowl = np.clip(dz, 0.0, 1.0) * np.exp(-(dy / 0.72) ** 2) * np.exp(-(dx / 0.75) ** 2)
    z -= 0.014 * bowl
    c = skin_c * (1.0 - 0.22 * bowl.reshape(-1)[:, None])
    return _pack_mesh(np.stack([x, y, z], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu, nv),
                      c, group=0.0, mat_id=0, fur_scale=0.82)


def _build_eyelid(side, cfg):
    nu, nv = 28, 16
    u = np.linspace(-math.pi * 0.52, math.pi * 0.52, nu + 1)
    v = np.linspace(0.0, math.pi * 0.40, nv + 1)
    uu, vv = np.meshgrid(u, v)
    r = EYE_R + 0.008
    x = side * EYE_C[0] + r * np.sin(vv) * np.sin(uu)
    y = EYE_C[1] + r * np.cos(vv)
    z = EYE_C[2] + r * np.sin(vv) * np.cos(uu)
    return _pack_mesh(np.stack([x, y, z], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu, nv),
                      _lin(cfg["skin"]) * 0.96, group=0.0, mat_id=9, fur_scale=0.68)


def _build_lashes(side):
    """Smooth dark upper lashline + delicate fanning outer lashes (rotates with eyelid mat_id=9)."""
    parts = []
    lash_c = (0.025, 0.020, 0.022)
    r = EYE_R + 0.013
    # continuous curved upper lashline along the lid rim
    us = np.linspace(-0.85, 0.85, 16)
    v_rim = math.pi * 0.40
    pts = []
    for u in us:
        pts.append((side * EYE_C[0] + r * math.sin(v_rim) * math.sin(u),
                    EYE_C[1] + r * math.cos(v_rim),
                    EYE_C[2] + r * math.sin(v_rim) * math.cos(u)))
    parts.append(_build_tube(pts, 0.0038, n_seg=6, closed=False, group=0.0, mat_id=9, color=lash_c, fur_scale=0.0))
    # 5 fine curled outer lashes fanning gently upward/outward
    for k in range(5):
        f = k / 4.0
        u = side * (0.18 + 0.62 * f)
        rx = side * EYE_C[0] + r * math.sin(v_rim) * math.sin(u)
        ry = EYE_C[1] + r * math.cos(v_rim)
        rz = EYE_C[2] + r * math.sin(v_rim) * math.cos(u)
        L = 0.014 + 0.010 * f
        lpts = [(rx, ry, rz),
                (rx + side * 0.008 * f, ry + 0.006 + 0.004 * f, rz + L * 0.55),
                (rx + side * 0.016 * f, ry + 0.014 + 0.006 * f, rz + L * 0.85)]
        parts.append(_build_tube(lpts, [0.0024, 0.0014, 0.0005], n_seg=5, closed=False,
                                 group=0.0, mat_id=9, color=lash_c, fur_scale=0.0))
    return np.vstack(parts)


def _build_eye(side):
    nu, nv = 32, 24
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, math.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)
    x = side * EYE_C[0] + EYE_R * np.sin(vv) * np.sin(uu)
    y = EYE_C[1] + EYE_R * np.cos(vv)
    z = EYE_C[2] + EYE_R * np.sin(vv) * np.cos(uu)
    return _pack_mesh(np.stack([x, y, z], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu, nv),
                      np.array((0.88, 0.87, 0.85), np.float32), group=0.0, mat_id=4, fur_scale=0.0)


def _build_glasses():
    parts = []
    frame_col = (0.045, 0.042, 0.048)
    for side in (-1.0, 1.0):
        loop = []
        n = 36
        for k in range(n):
            a = 2.0 * math.pi * k / n
            ca, sa = math.cos(a), math.sin(a)
            sx = math.copysign(abs(ca) ** 0.55, ca)
            sy = math.copysign(abs(sa) ** 0.55, sa)
            taper = 1.0 + 0.08 * sy
            lx = side * 0.086 + sx * 0.072 * taper
            ly = 0.072 + sy * 0.046
            lz = 0.252 - 0.85 * ((lx - side * 0.06) ** 2)
            loop.append((lx, ly, lz))
        parts.append(_build_tube(loop, 0.0068, n_seg=8, closed=True, mat_id=5, color=frame_col))
        arm = [
            (side * 0.158, 0.098, 0.236),
            (side * 0.215, 0.095, 0.145),
            (side * 0.244, 0.082, 0.035),
            (side * 0.248, 0.042, -0.055),
        ]
        parts.append(_build_tube(arm, 0.0052, n_seg=7, closed=False, mat_id=5, color=frame_col))
    bridge = [(-0.022, 0.092, 0.256), (0.0, 0.098, 0.264), (0.022, 0.092, 0.256)]
    parts.append(_build_tube(bridge, 0.0065, n_seg=8, closed=False, mat_id=5, color=frame_col))
    return np.vstack(parts)


def _build_headphones():
    parts = []
    band_c = (0.04, 0.04, 0.045)
    pad_c = (0.07, 0.07, 0.078)
    # arched headband sitting comfortably over the crown
    angs = np.linspace(-math.pi * 0.44, math.pi * 0.44, 28)
    band = [(math.sin(a) * 0.285, 0.03 + math.cos(a) * 0.355, -0.015) for a in angs]
    parts.append(_build_tube(band, 0.020, n_seg=10, closed=False, mat_id=5, color=band_c))
    for side in (-1.0, 1.0):
        # ear cup + soft cushion
        nu, nv = 24, 16
        u, v = np.meshgrid(np.linspace(0, 2 * math.pi, nu + 1), np.linspace(0, math.pi, nv + 1))
        cx = side * 0.286 + 0.038 * np.sin(v) * np.cos(u)
        cy = 0.01 + 0.095 * np.cos(v)
        cz = -0.015 + 0.088 * np.sin(v) * np.sin(u)
        parts.append(_pack_mesh(np.stack([cx, cy, cz], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu, nv),
                                band_c, group=0.0, mat_id=5, fur_scale=0.0))
        px = side * 0.258 + 0.020 * np.sin(v) * np.cos(u)
        py = 0.01 + 0.082 * np.cos(v)
        pz = -0.015 + 0.076 * np.sin(v) * np.sin(u)
        parts.append(_pack_mesh(np.stack([px, py, pz], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu, nv),
                                pad_c, group=0.0, mat_id=5, fur_scale=0.0))
    return np.vstack(parts)


def _build_brow(side, cfg):
    female = bool(cfg.get("female"))
    vulcan = bool(cfg.get("vulcan"))
    hat = bool(cfg.get("wizard_hat"))
    brow_c = _lin(cfg["brow"])
    if female:
        # slim, graceful, naturally arched feminine brows (never heavy male bars!)
        sweep = 0.026 if vulcan else 0.0
        if hat:
            sweep = min(sweep, 0.014)    # keep cleanly below the wizard hat brim
        pts = [
            (side * 0.028, 0.146, 0.214),
            (side * 0.068, 0.160, 0.212),
            (side * 0.106, 0.158 + sweep * 0.55, 0.198),
            (side * 0.138, 0.146 + sweep, 0.178),
        ]
        radii = [0.0055, 0.0072, 0.0062, 0.0038]
        return _build_tube(pts, radii, n_seg=8, closed=False, group=0.0, mat_id=6,
                           color=brow_c * 0.85, fur_scale=0.35)
    sweep = (0.042 if vulcan else 0.0)
    if hat:
        sweep = min(sweep, 0.022)
    pts = [
        (side * 0.026, 0.125, 0.218),
        (side * 0.066, 0.132 + sweep * 0.25, 0.216),
        (side * 0.112, 0.130 + sweep * 0.65, 0.203),
        (side * 0.148, 0.120 + sweep, 0.182),
    ]
    radii = [0.011, 0.013, 0.011, 0.008]
    return _build_tube(pts, radii, n_seg=10, closed=False, group=0.0, mat_id=6,
                       color=brow_c * 0.72, fur_scale=0.75)


def _build_wizard_hat(cfg):
    """Snug floppy conical felt hat seated right on the crown (zero floating saucer, zero brow clip!)."""
    hat_c = np.array((0.28, 0.29, 0.32), np.float32)
    band_c = np.array((0.14, 0.15, 0.18), np.float32)
    brim_y = 0.242 if cfg.get("female") else 0.252
    parts = []
    # gently drooping wide felt brim wrapping cleanly around the head crown
    nu, nr = 48, 12
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    r = np.linspace(0.185, 0.440, nr + 1)
    uu, rr = np.meshgrid(u, r)
    t = (rr - 0.185) / 0.255
    x = np.sin(uu) * rr
    z = np.cos(uu) * rr * 0.92 - 0.015
    # lift slightly at the front forehead so brows stay cleanly visible; droop gently at the sides/back
    front_lift = 0.036 * np.clip(np.cos(uu), 0.0, 1.0)
    y = brim_y + front_lift * (0.4 + 0.6 * t) - 0.072 * (t ** 1.75) + 0.012 * np.sin(uu * 3.0) * t
    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    idx = _uv_sphere_idx(nu, nr)
    parts.append(_pack_mesh(pos, idx, hat_c, group=0.0, mat_id=1, fur_scale=0.55))

    # floppy bent cone rising cleanly from the crown opening
    cone_pts = [
        (0.0, brim_y - 0.015, -0.018),
        (0.0, brim_y + 0.105, -0.025),
        (0.016, brim_y + 0.225, -0.048),
        (0.048, brim_y + 0.330, -0.095),
        (0.092, brim_y + 0.365, -0.155),
    ]
    cone_r = [0.215, 0.165, 0.108, 0.048, 0.008]
    parts.append(_build_tube(cone_pts, cone_r, n_seg=28, closed=False, group=0.0, mat_id=1,
                             color=hat_c, fur_scale=0.55))
    # subtle dark hatband right above the brim
    ba = np.linspace(0.0, 2.0 * math.pi, 36)
    band = [(math.sin(a) * 0.208, brim_y + 0.022, math.cos(a) * 0.198 - 0.018) for a in ba]
    parts.append(_build_tube(band, 0.018, n_seg=8, closed=True, group=0.0, mat_id=5, color=band_c))
    return np.vstack(parts)


def _build_mouth_cavity(cfg):
    female = bool(cfg.get("female"))
    nu, nv = 28, 16
    u = np.linspace(-math.pi * 0.55, math.pi * 0.55, nu + 1)
    v = np.linspace(0.0, math.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)
    w = 0.100 if female else 0.132
    x = w * np.sin(vv) * np.sin(uu)
    y = (-0.145 if female else -0.148) + (0.068 if female else 0.120) * np.cos(vv)
    z = (0.056 if female else 0.068) + (0.090 if female else 0.102) * np.sin(vv) * np.cos(uu)
    cavity = _pack_mesh(np.stack([x, y, z], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu, nv),
                        np.array((0.055, 0.006, 0.009), np.float32), group=0.5, mat_id=2, fur_scale=0.0)
    tx = (0.056 if female else 0.070) * np.sin(vv) * np.sin(uu)
    ty = -0.168 + 0.022 * np.cos(vv)
    tz = 0.118 + 0.062 * np.sin(vv) * np.cos(uu)
    tongue = _pack_mesh(np.stack([tx, ty, tz], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu, nv),
                        np.array((0.46, 0.12, 0.15), np.float32), group=1.0, mat_id=3, fur_scale=0.0)
    parts = [cavity, tongue]
    if cfg.get("teeth"):
        enamel = np.array((0.86, 0.85, 0.81), np.float32)
        for row_y, grp in ((-0.126, 0.0), (-0.158, 1.0)):
            for i in range(-3, 4):
                tx0 = i * 0.024
                tz0 = 0.180 - 1.2 * tx0 * tx0
                nu2, nv2 = 8, 6
                u2, v2 = np.meshgrid(np.linspace(0, 2 * math.pi, nu2 + 1), np.linspace(0, math.pi, nv2 + 1))
                px = tx0 + 0.009 * np.sin(v2) * np.sin(u2)
                py = row_y + 0.011 * np.cos(v2)
                pz = tz0 + 0.009 * np.sin(v2) * np.cos(u2)
                parts.append(_pack_mesh(np.stack([px, py, pz], axis=-1).reshape(-1, 3),
                                        _uv_sphere_idx(nu2, nv2), enamel, group=grp, mat_id=7, fur_scale=0.0))
    return np.vstack(parts)


def _build_lip_rims(cfg):
    female = bool(cfg.get("female"))
    if female and cfg.get("lips", True):
        lip_c = _lin(cfg.get("lip", DEFAULT_LIP))
        # soft muted rose sculpted lips (NO thick flat berry sausages!)
        xs = np.linspace(-0.092, 0.092, 28)
        upper_pts, lower_pts, up_r, lo_r = [], [], [], []
        for i, xv in enumerate(xs):
            t = i / 27.0
            yl = -0.145
            # delicate cupid's bow dip in center of upper lip
            bow = 0.005 * math.cos(xv * 62.0) * math.exp(-((xv / 0.042) ** 2))
            zv = 0.204 - 2.3 * (xv ** 2)
            upper_pts.append((xv, yl + 0.006 + bow, zv))
            lower_pts.append((xv, yl - 0.007, zv))
            env = math.sin(math.pi * t) ** 0.85
            up_r.append(0.0015 + 0.0075 * env)
            lo_r.append(0.0015 + 0.0092 * env)
        up = _build_tube(upper_pts, up_r, n_seg=10, closed=False, group=0.0, mat_id=0, color=lip_c, fur_scale=0.12)
        lo = _build_tube(lower_pts, lo_r, n_seg=10, closed=False, group=1.0, mat_id=0, color=lip_c * 1.06, fur_scale=0.12)
        return np.vstack([up, lo])

    skin_c = _lin(cfg["skin"]) * 0.96
    xs = np.linspace(-0.120, 0.120, 28)
    upper_pts, lower_pts, rads = [], [], []
    for i, xv in enumerate(xs):
        t = i / 27.0
        yl = -0.145 - 1.45 * (xv ** 2)
        zv = 0.214 - 2.35 * (xv ** 2)
        upper_pts.append((xv, yl + 0.007, zv))
        lower_pts.append((xv, yl - 0.008, zv))
        rads.append(0.002 + 0.013 * (math.sin(math.pi * t) ** 0.75))
    up = _build_tube(upper_pts, rads, n_seg=10, closed=False, group=0.0, mat_id=0, color=skin_c)
    lo = _build_tube(lower_pts, rads, n_seg=10, closed=False, group=1.0, mat_id=0, color=skin_c)
    return np.vstack([up, lo])


def build_head_mesh(cfg):
    parts = [
        _build_head_shell(cfg),
        _build_lip_rims(cfg),
        _build_ear(-1.0, cfg),
        _build_ear(1.0, cfg),
        _build_eyelid(-1.0, cfg),
        _build_eyelid(1.0, cfg),
        _build_eye(-1.0),
        _build_eye(1.0),
        _build_brow(-1.0, cfg),
        _build_brow(1.0, cfg),
        _build_mouth_cavity(cfg),
    ]
    if cfg.get("female") or cfg.get("lashes"):
        parts.append(_build_lashes(-1.0))
        parts.append(_build_lashes(1.0))
    if cfg.get("glasses", True):
        parts.append(_build_glasses())
    if cfg.get("headphones", False):
        parts.append(_build_headphones())
    if cfg.get("wizard_hat", False):
        parts.append(_build_wizard_hat(cfg))
    return np.vstack(parts).astype(np.float32)


# ------------------------------------------------------------------ sculpted torso

def build_body_mesh(cfg):
    parts = []
    shirt_c = _lin(cfg["shirt"])
    skin_c = _lin(cfg["skin"])
    female = bool(cfg.get("female"))
    bust = bool(cfg.get("bust", False))

    nu, nv = 64, 36
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, 1.0, nv + 1)
    uu, vv = np.meshgrid(u, v)
    y = -0.02 - 2.35 * vv
    w_scale = 0.86 if female else 1.0
    sh_w = (0.24 + 0.78 * np.tanh(vv * 5.2) + 0.04 * vv) * w_scale
    sh_d = 0.22 + 0.21 * np.tanh(vv * 4.4)
    chest = np.exp(-((vv - 0.30) / 0.22) ** 2) * np.clip(np.cos(uu), 0.0, 1.0)
    x = np.sin(uu) * sh_w
    z = np.cos(uu) * (sh_d + 0.08 * chest)
    if bust:
        # gentle natural bust shaping (not cartoonish)
        bm = np.exp(-((np.abs(np.sin(uu)) - 0.38) / 0.26) ** 2) * np.exp(-((vv - 0.34) / 0.14) ** 2) * np.clip(np.cos(uu), 0.0, 1.0)
        z += 0.12 * bm
    z += 0.014 * np.sin(x * 16.0) * np.clip((vv - 0.16) / 0.3, 0.0, 1.0) * np.clip(np.cos(uu), 0.0, 1.0)
    parts.append(_pack_mesh(np.stack([x, y, z], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu, nv),
                            shirt_c, group=0.0, mat_id=1, fur_scale=1.25))

    for side in (-1.0, 1.0):
        flap = [
            (side * 0.03, -0.14, 0.255),
            (side * 0.19, -0.08, 0.240),
            (side * 0.30, -0.01, 0.105),
            (side * 0.24,  0.04, -0.12),
            (0.0,          0.05, -0.21),
        ]
        parts.append(_build_tube(flap, 0.046, n_seg=10, closed=False, mat_id=1, color=shirt_c * 0.96))

    for i in range(3):
        by = -0.26 - 0.16 * i
        nu2, nv2 = 16, 12
        u2, v2 = np.meshgrid(np.linspace(0, 2 * math.pi, nu2 + 1), np.linspace(0, math.pi, nv2 + 1))
        bx = 0.028 * np.sin(v2) * np.sin(u2)
        by_ = by + 0.028 * np.cos(v2)
        bz = 0.425 + 0.014 * np.sin(v2) * np.cos(u2)
        parts.append(_pack_mesh(np.stack([bx, by_, bz], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu2, nv2),
                                (0.78, 0.78, 0.76), group=0.0, mat_id=7, fur_scale=0.0))

    # 20-ring slightly flared neck tagged group=1.0 so mesh_fur.wgsl bends it smoothly with head roll/pitch
    nu3, nv3 = 32, 20
    u3, v3 = np.meshgrid(np.linspace(0, 2 * math.pi, nu3 + 1), np.linspace(0.0, 1.0, nv3 + 1))
    nr0 = 0.158 if female else 0.195
    y_bot, y_top = -0.26, 0.60
    ny = y_bot + (y_top - y_bot) * v3
    # solid plush puppet neck: gentle flare at collar, subtle taper upward, rounded dome cap inside jaw
    t_base = np.clip((0.40 - v3) / 0.40, 0.0, 1.0)
    taper = 1.0 - 0.12 * v3 + 0.12 * (t_base ** 2)
    cap = np.sqrt(np.clip(1.0 - np.clip((v3 - 0.72) / 0.28, 0.0, 1.0) ** 2, 0.0, 1.0))
    nr = nr0 * taper * cap
    nx = nr * np.sin(u3)
    nz = nr * np.cos(u3)
    parts.append(_pack_mesh(np.stack([nx, ny, nz], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu3, nv3),
                            skin_c * 0.94, group=1.0, mat_id=0, fur_scale=0.85))

    return np.vstack(parts).astype(np.float32)


# ------------------------------------------------------------------ wispy hair, beard & mustache ribbons

def _ribbon(pts, width0, color_root, color_tip, alpha_root, alpha_tip, group, out):
    n = len(pts)
    for i in range(n - 1):
        t0 = i / (n - 1)
        t1 = (i + 1) / (n - 1)
        p0, p1 = pts[i], pts[i + 1]
        d = p1 - p0
        dn = np.linalg.norm(d)
        if dn < 1e-6:
            continue
        d /= dn
        w0 = width0 * ((1.0 - t0) ** 0.72)
        w1 = width0 * ((1.0 - t1) ** 0.82)
        c0 = color_root * (1.0 - t0) + color_tip * t0
        c1 = color_root * (1.0 - t1) + color_tip * t1
        a0 = alpha_root * (1.0 - t0 * t0) + alpha_tip * (t0 * t0)
        a1 = alpha_root * (1.0 - t1 * t1) + alpha_tip * (t1 * t1)
        out.append((*p0, *d, *c0, -w0, a0, group))
        out.append((*p0, *d, *c0,  w0, a0, group))
        out.append((*p1, *d, *c1, -w1, a1, group))
        out.append((*p1, *d, *c1,  w1, a1, group))
        out.append((*p1, *d, *c1, -w1, a1, group))
        out.append((*p0, *d, *c0,  w0, a0, group))


def _hair_palette(bgr, silver_boost=0.0):
    base = _lin(bgr)
    dark = np.clip(base * 0.52, 0.015, 0.35)
    mid = np.clip(base * 1.12, 0.04, 0.65)
    hi = np.clip(base * 1.48 + np.array((0.12, 0.10, 0.08), np.float32) * (1.0 - silver_boost)
                 + np.array((0.18, 0.18, 0.20), np.float32) * silver_boost, 0.08, 0.96)
    return dark, mid, hi


def build_mesh_strands(cfg):
    rng = np.random.default_rng(77)
    verts = []
    female = bool(cfg.get("female"))
    hat = bool(cfg.get("wizard_hat"))
    long_hair = bool(cfg.get("long_hair")) or female or hat
    hairline = cfg.get("hairline", "receding")

    # 1. HAIR
    if long_hair:
        dark_c, mid_c, hi_c = _hair_palette(cfg["hair"], silver_boost=0.8 if hat else 0.0)
        n_locks = 1850 if female else 1450
        for i in range(n_locks):
            side = -1.0 if (i % 2 == 0) else 1.0
            if female and not hat:
                # soft layered wavy shoulder-length hair parted off-center (NO flat brick top!)
                if i < 1150:
                    # flowing side curtains following a softly rounded dome (zero flat top!)
                    t_side = rng.uniform(0.0, 1.0)
                    rx0 = side * (0.02 + 0.195 * (t_side ** 0.72))
                    y0 = 0.304 - 3.1 * (rx0 * rx0) + rng.uniform(-0.010, 0.018)
                    z0 = rng.uniform(-0.04, 0.125)
                    length = rng.uniform(0.40, 0.56)
                    flare = rng.uniform(0.018, 0.052)
                    wf = rng.uniform(4.5, 8.2)
                    wp = rng.uniform(0.0, 2.0 * math.pi)
                    wa = rng.uniform(0.008, 0.020)
                    n_seg = 9
                    pts = np.empty((n_seg, 3), np.float32)
                    for k in range(n_seg):
                        t = k / (n_seg - 1)
                        env = math.sin(t * math.pi * 0.85)
                        pts[k, 0] = rx0 + side * (flare * env + 0.010 * t) + math.sin(t * wf + wp) * wa * t
                        pts[k, 1] = y0 - length * t
                        pts[k, 2] = z0 - 0.055 * (t ** 1.3) + 0.015 * math.cos(t * wf + wp) * t
                else:
                    # rounded dome crown locks curving smoothly downward from the off-center part
                    u = rng.uniform(-0.16, 0.16)
                    part_x = 0.026
                    side = -1.0 if u < part_x else 1.0
                    y0 = 0.308 - 2.6 * (u * u) + rng.uniform(-0.008, 0.018)
                    z0 = rng.uniform(-0.02, 0.125)
                    length = rng.uniform(0.26, 0.44)
                    n_seg = 7
                    pts = np.empty((n_seg, 3), np.float32)
                    for k in range(n_seg):
                        t = k / (n_seg - 1)
                        pts[k, 0] = u + side * (0.095 * (t ** 0.72) + 0.038 * t)
                        pts[k, 1] = y0 + 0.018 * math.sin(t * math.pi * 0.45) - length * (t ** 1.25)
                        pts[k, 2] = z0 - 0.08 * t
                w = rng.uniform(0.0036, 0.0072)
                a0 = rng.uniform(0.75, 0.98)
            else:
                # wizard flowing wavy hair emerging cleanly from UNDER the hat brim!
                ry0 = rng.uniform(0.11, 0.235)
                rx0 = side * (0.195 + rng.uniform(0.004, 0.048))
                z0 = rng.uniform(-0.08, 0.11)
                length = rng.uniform(0.32, 0.54)
                wf = rng.uniform(4.0, 7.5)
                wp = rng.uniform(0.0, 2.0 * math.pi)
                wa = rng.uniform(0.010, 0.026)
                n_seg = 8
                pts = np.empty((n_seg, 3), np.float32)
                for k in range(n_seg):
                    t = k / (n_seg - 1)
                    pts[k, 0] = rx0 + side * (0.032 * math.sin(t * math.pi * 0.8)) + math.sin(t * wf + wp) * wa * t
                    pts[k, 1] = ry0 - length * t
                    pts[k, 2] = z0 - 0.03 * t + 0.012 * math.cos(t * wf + wp) * t
                w = rng.uniform(0.0030, 0.0062)
                a0 = rng.uniform(0.68, 0.96)
            r = rng.random()
            cr, ct = (dark_c, mid_c) if r < 0.32 else ((mid_c, hi_c) if r < 0.78 else (mid_c * 0.9, hi_c * 1.1))
            _ribbon(pts, w, cr, np.clip(ct, 0.0, 0.98), a0, 0.0, 0.0, verts)
    elif hairline == "bald":
        # soft horseshoe fringe around the sides and back only (clean rounded bald dome!)
        dark_c, mid_c, hi_c = _hair_palette(cfg["hair"], silver_boost=0.8)
        for i in range(620):
            side = -1.0 if (i % 2 == 0) else 1.0
            ry0 = rng.uniform(-0.04, 0.12)
            rx_n = math.sqrt(max(0.15, 1.0 - (ry0 / 0.362) ** 2))
            rx0 = side * (0.236 * rx_n + 0.005)
            z0 = rng.uniform(-0.06, 0.085)
            length = rng.uniform(0.08, 0.16)
            pts = np.empty((5, 3), np.float32)
            for k in range(5):
                t = k / 4.0
                pts[k, 0] = rx0 + side * (0.024 * math.sin(t * math.pi * 0.8))
                pts[k, 1] = ry0 - 0.028 * t
                pts[k, 2] = z0 - length * t
            r = rng.random()
            cr, ct = (dark_c, mid_c) if r < 0.25 else (mid_c, hi_c)
            _ribbon(pts, rng.uniform(0.0024, 0.0052), cr, ct, rng.uniform(0.65, 0.92), 0.0, 0.0, verts)
    else:
        # short swept-back salt-and-pepper crown & temple hair (receding / straight / widow)
        dark_c, mid_c, _ = _hair_palette(cfg["hair"])
        silver_c = np.array((0.68, 0.67, 0.65), np.float32)
        for i in range(1750):
            side = -1.0 if (i % 2 == 0) else 1.0
            if rng.random() < 0.70:
                rx0 = rng.uniform(-0.185, 0.185)
                ax = abs(rx0)
                if hairline == "widow":
                    hl = 0.258 + 0.45 * rx0 * rx0 - 0.068 * max(0.0, 1.0 - ax / 0.072)
                elif hairline == "straight":
                    hl = 0.244 - 0.65 * rx0 * rx0
                else:
                    hl = 0.268 + 0.056 * np.clip((ax - 0.06) / 0.07, 0.0, 1.0) * (1.0 - np.clip((ax - 0.15) / 0.09, 0.0, 1.0))
                y0 = hl + rng.uniform(-0.012, 0.048)
                layer_lift = rng.uniform(0.008, 0.032)
                rx_n, ry_n = rx0 / 0.238, y0 / 0.362
                z0 = math.sqrt(max(0.004, 1.0 - rx_n * rx_n - ry_n * ry_n)) * 0.205
                ang0 = math.atan2(y0, z0)
                arc = rng.uniform(0.55, 1.15)
                sweep_x = math.copysign(rng.uniform(0.008, 0.038), rx0 if abs(rx0) > 0.015 else 1.0)
                pts = np.empty((6, 3), np.float32)
                for k in range(6):
                    t = k / 5.0
                    a = ang0 + arc * t
                    rx = rx0 + sweep_x * (t ** 0.85)
                    rs = math.sqrt(max(0.18, 1.0 - (rx / 0.254) ** 2))
                    ry_e = 0.360 * rs + layer_lift * math.sin(t * math.pi * 0.90)
                    rz_e = 0.206 * rs + layer_lift * math.sin(t * math.pi * 0.90)
                    pts[k, 0] = rx
                    pts[k, 1] = ry_e * math.sin(a)
                    pts[k, 2] = rz_e * math.cos(a)
                is_silver = (hairline == "receding") and rng.random() < (0.34 + 0.24 * min(ax / 0.16, 1.0))
            else:
                ry0 = rng.uniform(0.04, 0.23)
                rx_n_y = math.sqrt(max(0.08, 1.0 - (ry0 / 0.362) ** 2))
                rx_b = 0.232 * rx_n_y + 0.008
                z0 = rng.uniform(0.00, 0.105)
                length = rng.uniform(0.09, 0.16)
                lift = rng.uniform(0.003, 0.014)
                pts = np.empty((5, 3), np.float32)
                for k in range(5):
                    t = k / 4.0
                    z = z0 - length * t
                    tuck = 0.048 * max(0.0, -z)
                    pts[k, 0] = side * (rx_b - tuck + lift * math.sin(t * math.pi))
                    pts[k, 1] = ry0 + 0.014 * t
                    pts[k, 2] = z
                is_silver = (hairline == "receding") and rng.random() < 0.62
            if is_silver:
                cr, ct = mid_c * 0.65 + silver_c * 0.35, silver_c * rng.uniform(0.90, 1.15)
            else:
                cr, ct = dark_c, mid_c * rng.uniform(0.82, 1.12)
            _ribbon(pts, rng.uniform(0.0028, 0.0056), cr, ct, rng.uniform(0.72, 0.98), 0.0, 0.0, verts)

    # 2. MUSTACHE (full natural feathered strands bridging cleanly across center!)
    if cfg.get("mustache") and not female:
        dk, md, hi = _hair_palette(cfg["beard"], silver_boost=0.6)
        for i in range(560):
            side = -1.0 if (i % 2 == 0) else 1.0
            rx0 = side * rng.uniform(0.0, 0.076)
            ry0 = -0.090 - 0.65 * rx0 * rx0 + rng.uniform(-0.012, 0.012)
            rz0 = 0.242 - 2.0 * rx0 * rx0 + rng.uniform(-0.004, 0.014)
            length = rng.uniform(0.044, 0.082)
            pts = np.empty((5, 3), np.float32)
            for k in range(5):
                t = k / 4.0
                pts[k, 0] = rx0 + side * (0.028 * t)
                pts[k, 1] = ry0 - length * (t ** 1.15)
                pts[k, 2] = rz0 - 0.022 * t + 0.008 * math.sin(t * math.pi)
            r = rng.random()
            cr, ct = (dk, md) if r < 0.35 else (md, hi)
            _ribbon(pts, rng.uniform(0.0022, 0.0046), cr, ct, rng.uniform(0.68, 0.94), 0.0, 0.0, verts)

    # 3. BEARD (full wispy cheek/jaw beard, long flowing wizard beard, or airy goatee)
    if not female:
        dk, md, hi = _hair_palette(cfg["beard"], silver_boost=0.85)
        if cfg.get("long_beard"):
            for i in range(1250):
                u = rng.uniform(-1.0, 1.0)
                rx = u * 0.145
                ry = -0.192 - 0.45 * rx * rx + rng.uniform(-0.055, 0.010)
                rz = 0.214 - 1.9 * rx * rx + rng.uniform(-0.010, 0.016)
                cf = math.exp(-((rx / 0.10) ** 2))
                length = rng.uniform(0.28, 0.56) * (0.42 + 0.68 * cf)
                sway = rng.uniform(-0.036, 0.036) - rx * rng.uniform(0.05, 0.42)
                wf, wp, wa = rng.uniform(3.0, 6.8), rng.uniform(0.0, 2 * math.pi), rng.uniform(0.005, 0.018)
                pts = np.empty((7, 3), np.float32)
                for k in range(7):
                    t = k / 6.0
                    pts[k, 0] = rx + sway * (t ** 1.1) + math.sin(t * wf + wp) * wa * t
                    pts[k, 1] = ry - length * t
                    pts[k, 2] = rz - 0.025 * t + 0.016 * math.sin(t * math.pi)
                r = rng.random()
                cr, ct = (dk, md) if r < 0.22 else ((md, hi) if r < 0.68 else (hi * 0.86, np.clip(hi * 1.12, 0.0, 0.99)))
                _ribbon(pts, rng.uniform(0.0024, 0.0052), cr, ct, rng.uniform(0.62, 0.94), 0.0, 1.0, verts)
        elif cfg.get("full_beard"):
            # airy wispy full beard wrapping smoothly around cheeks & jaw (zero ruler-cut shelf!)
            for i in range(1580):
                u = rng.uniform(-1.0, 1.0)
                rx = u * 0.228
                ax = abs(rx)
                # smoothly follows cheek curve upward near the ears/sideburns!
                ry = -0.180 + 0.20 * (ax / 0.228) ** 1.65 + rng.uniform(-0.055, 0.022)
                rz = 0.226 - 2.8 * (rx ** 2) + rng.uniform(-0.010, 0.016)
                cf = math.exp(-((rx / 0.14) ** 2))
                length = rng.uniform(0.16, 0.35) * (0.50 + 0.56 * cf)
                sway = rng.uniform(-0.028, 0.028) - rx * rng.uniform(0.02, 0.26)
                wf, wp, wa = rng.uniform(2.8, 5.8), rng.uniform(0.0, 2 * math.pi), rng.uniform(0.004, 0.014)
                pts = np.empty((6, 3), np.float32)
                for k in range(6):
                    t = k / 5.0
                    pts[k, 0] = rx + sway * (t ** 1.2) + math.sin(t * wf + wp) * wa * t
                    pts[k, 1] = ry - length * t
                    pts[k, 2] = rz - 0.020 * t + 0.014 * math.sin(t * math.pi)
                r = rng.random()
                cr, ct = (dk, md) if r < 0.24 else ((md, hi) if r < 0.72 else (hi * 0.88, np.clip(hi * 1.12, 0.0, 0.99)))
                _ribbon(pts, rng.uniform(0.0022, 0.0048), cr, ct, rng.uniform(0.58, 0.92), 0.0, 1.0, verts)
        elif cfg.get("beard_on", True):
            for i in range(950):
                fly = i >= 650
                u = rng.uniform(-1.0, 1.0)
                rx = u * (0.114 if fly else 0.095) * (rng.uniform(0.55, 1.06) if fly else 1.0)
                ry = -0.192 - 0.72 * rx * rx + rng.uniform(-0.024, 0.006)
                rz = 0.214 - 2.0 * rx * rx + rng.uniform(-0.006, 0.012)
                cf = math.exp(-((rx / 0.072) ** 2))
                length = rng.uniform(0.16, 0.38) * (0.45 + 0.68 * cf) * (rng.uniform(0.68, 1.24) if fly else 1.0)
                sway = rng.uniform(-0.032, 0.032) + rx * rng.uniform(-0.35, 0.28)
                wf, wp, wa = rng.uniform(2.5, 6.2), rng.uniform(0.0, 2 * math.pi), rng.uniform(0.004, 0.016)
                out_z = rng.uniform(-0.020, 0.026)
                pts = np.empty((6, 3), np.float32)
                for k in range(6):
                    t = k / 5.0
                    pts[k, 0] = rx + sway * (t ** 1.25) + math.sin(t * wf + wp) * wa * t
                    pts[k, 1] = ry - length * t
                    pts[k, 2] = rz + out_z * (t ** 1.1) + 0.014 * math.sin(t * math.pi)
                r = rng.random()
                cr, ct = (dk, md) if r < 0.24 else ((md, hi) if r < 0.68 else (hi * 0.86, np.clip(hi * 1.14, 0.0, 1.0)))
                w = rng.uniform(0.0016, 0.0038) if not fly else rng.uniform(0.0010, 0.0024)
                a0 = rng.uniform(0.50, 0.88) if not fly else rng.uniform(0.28, 0.62)
                _ribbon(pts, w, cr, ct, a0, 0.0, 1.0, verts)

    return np.asarray(verts, np.float32) if verts else np.zeros((0, 12), np.float32)
