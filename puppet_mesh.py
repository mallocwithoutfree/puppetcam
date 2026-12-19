"""Sculpted 3D parametric puppet meshes, shell-fur density atlas, and wispy hair/goatee strands.

Pure numpy + OpenCV (no Blender/trimesh/scipy required). Generates:
  - Pear-shaped sculpted foam head with broad tapered nose bridge, deep nasolabial folds,
    puffy cheek/upper-lip pads, forehead worry creases, glabella furrow, thick eye lids,
    rounded cupped felt ears, and a hinged jaw mouth recess.
  - Matte dark flocked mouth cavity + soft rounded felt tongue.
  - Matte eyes, sleek wide trapezoidal glasses frames, thick low salt-and-pepper fur brows.
  - Plush torso with sloped shoulders, wide folded collar, placket, buttons, and neck.
  - Swept-back layered salt-and-pepper hair ribbons (rising above the crown) and airy translucent
    wispy silver goatee ribbons (NO solid opaque cone behind the beard!).
  - Seamless 512x512 shell-fur density/height/tip texture for GPU instanced multi-shell fur.

Vertex layout for solid/shell meshes (12 float32 = 48 bytes per vertex):
  pos.xyz, normal.xyz, color.rgb (linear), group (0=upper, 1=lower, 0..1 blended jaw), mat_id, uv_flag
  where mat_id: 0=fleece_skin, 1=fleece_shirt, 2=velvet_mouth, 3=felt_tongue, 4=eye, 5=glasses,
                6=brow_fur, 7=button, 8=scalp_base
"""
import math

import cv2
import numpy as np

HINGE = np.array((0.0, -0.145, -0.04), np.float32)
NOSE_TIP = np.array((0.0, -0.025, 0.305), np.float32)
EYE_C = np.array((0.072, 0.068, 0.180), np.float32)
EYE_R = 0.056


def _lin(bgr):
    return np.array([(c / 255.0) ** 2.2 for c in bgr[::-1]], np.float32)


def _compute_normals(pos, idx):
    """Smooth area-weighted vertex normals for an indexed triangle mesh."""
    n = np.zeros_like(pos, dtype=np.float32)
    tri = pos[idx]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    np.add.at(n, idx[:, 0], fn)
    np.add.at(n, idx[:, 1], fn)
    np.add.at(n, idx[:, 2], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-6)


def _pack_mesh(pos, idx, color_rgb, group, mat_id, fur_scale=1.0, normal=None):
    """Pack indexed triangle mesh into flat non-indexed vertex array (N*3, 12) float32."""
    n = _compute_normals(pos, idx) if normal is None else normal
    V = len(pos)
    col = np.broadcast_to(np.asarray(color_rgb, np.float32), (V, 3))
    grp = np.broadcast_to(np.asarray(group, np.float32).reshape(-1, 1), (V, 1)) if np.ndim(group) else np.full((V, 1), float(group), np.float32)
    mat = np.full((V, 1), float(mat_id), np.float32)
    fsc = np.broadcast_to(np.asarray(fur_scale, np.float32).reshape(-1, 1), (V, 1)) if np.ndim(fur_scale) else np.full((V, 1), float(fur_scale), np.float32)
    verts = np.hstack([pos.astype(np.float32), n.astype(np.float32), col, grp, mat, fsc])
    return verts[idx.reshape(-1)]


def _uv_sphere_idx(nu, nv):
    """Build outward-facing triangle indices for a (nv+1, nu+1) grid."""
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

    # densely packed soft plush fiber tufts across the entire tile (seamless wrap)
    n_tufts = 26000
    xs = rng.uniform(0, size, n_tufts)
    ys = rng.uniform(0, size, n_tufts)
    hs = rng.uniform(0.32, 1.0, n_tufts) ** 0.72 * 255.0
    rs = rng.choice([1, 1, 2, 2, 3], size=n_tufts, p=[0.20, 0.34, 0.24, 0.14, 0.08])
    br = rng.uniform(140.0, 255.0, n_tufts)
    tn = rng.uniform(106.0, 152.0, n_tufts)

    # vector-ish fast OpenCV stamping with wrapped edges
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

    # subtle soften so tufts feel velvety/plush, not digital salt-and-pepper
    hmap = cv2.GaussianBlur(hmap, (3, 3), 0.55)
    # boost crisp fiber peak variance
    hmap = np.clip((hmap - 70.0) * 1.45, 0.0, 255.0)
    rgba = np.stack([hmap, bright, tint, np.clip(hmap * 1.15, 0.0, 255.0)], axis=-1).astype(np.uint8)
    return rgba


# ------------------------------------------------------------------ sculpted head

def _build_head_shell(skin_bgr, hair_bgr):
    """High-res sculpted pear-shaped foam head mesh with nasolabial folds, nose bridge,
    eye socket recesses, thick brow ridge, forehead worry lines, cheek/lip pads, and chin."""
    nu, nv = 96, 84
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, math.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)

    # base sphere direction (theta around y, phi from top +y)
    dx = np.sin(vv) * np.sin(uu)
    dy = np.cos(vv)
    dz = np.sin(vv) * np.cos(uu)

    # longer pear-shaped foam head with subtle lower-cheek jowls (like the reference puppet)
    lower = np.clip(-dy, 0.0, 1.0)
    cheek_bulge = np.exp(-((dy + 0.25) / 0.36) ** 2)
    jowl_bulge = np.exp(-((dy + 0.56) / 0.28) ** 2) * (np.abs(dx) ** 0.7)
    rx = 0.236 + 0.022 * cheek_bulge + 0.028 * jowl_bulge - 0.016 * (lower ** 2.6)
    ry = 0.362
    rz = 0.205 + 0.016 * cheek_bulge + 0.014 * jowl_bulge

    x = dx * rx
    y = dy * ry
    z = dz * rz
    front = np.clip((dz - 0.05) / 0.95, 0.0, 1.0)
    ax = np.abs(x)

    # soft stuffing asymmetry / subtle handmade foam irregularity
    lump = (0.004 * np.sin(x * 14.0 + y * 9.0) * np.cos(z * 11.0)
            + 0.0025 * np.sin(y * 19.0 - z * 13.0))
    x += dx * lump
    y += dy * lump
    z += dz * lump

    # broad fleshy brow ridge & glabella furrow between the brows
    brow_y = np.exp(-((y - 0.140) / 0.036) ** 2)
    brow_x = np.exp(-(ax / 0.155) ** 2.4)
    z += 0.026 * brow_y * brow_x * front
    glabella = np.exp(-(ax / 0.022) ** 2) * np.exp(-((y - 0.145) / 0.042) ** 2)
    z -= 0.019 * glabella * front

    # two horizontal forehead worry creases (sculpted foam folds, not painted lines!)
    for cy, depth, hw in ((0.194, 0.0075, 0.115), (0.228, 0.006, 0.095)):
        fm = np.exp(-((y - cy) / 0.009) ** 2) * np.exp(-(ax / hw) ** 2.8)
        z -= depth * fm * front

    # deep soft eye sockets so the eyeballs sit *inside* sculpted fleece lids
    for sx in (-1.0, 1.0):
        ex, ey = sx * EYE_C[0], EYE_C[1]
        d_eye = np.hypot((x - ex) / 0.068, (y - ey) / 0.058)
        socket = np.exp(-(d_eye ** 2.4))
        z -= 0.036 * socket * front
        # puffy lower-eye cheek bags
        bag = np.exp(-((x - ex) / 0.062) ** 2) * np.exp(-((y - (ey - 0.062)) / 0.024) ** 2)
        z += 0.016 * bag * front

    # broad tapered nose bridge starting right *between the eyes* and hanging toward the upper lip!
    nt = np.clip((0.105 - y) / 0.175, 0.0, 1.0)
    nose_w = 0.026 + 0.030 * (nt ** 1.15)
    nose_mask = np.exp(-(ax / nose_w) ** 2.15) * np.exp(-(np.abs(y - 0.018) / 0.088) ** 2.2)
    # fuller rounded tip hanging softly downward
    tip_mask = np.exp(-(ax / 0.048) ** 2.0) * np.exp(-((y + 0.030) / 0.046) ** 2.0)
    # nostrils/wings
    wing_mask = np.exp(-((ax - 0.036) / 0.026) ** 2.0) * np.exp(-((y + 0.042) / 0.028) ** 2.0)
    z += (0.072 * nose_mask + 0.036 * tip_mask + 0.018 * wing_mask) * front
    y -= 0.012 * tip_mask * front
    # subtle nostril indents underneath
    nostril = np.exp(-((ax - 0.024) / 0.013) ** 2.0) * np.exp(-((y + 0.064) / 0.012) ** 2.0)
    z -= 0.015 * nostril * front

    # apple cheeks pushing gently forward beside the nose
    cheek_pad = np.exp(-((ax - 0.118) / 0.068) ** 2) * np.exp(-((y + 0.045) / 0.078) ** 2)
    z += 0.028 * cheek_pad * front

    # deep nasolabial folds sweeping smoothly from the nose wings down past the mouth corners
    fold_x = 0.056 + 0.56 * np.clip(-0.028 - y, 0.0, 0.18)
    fold_env = np.clip((-0.015 - y) / 0.03, 0.0, 1.0) * np.clip((y + 0.21) / 0.04, 0.0, 1.0)
    naso = np.exp(-((ax - fold_x) / 0.014) ** 2) * fold_env
    z -= 0.024 * naso * front

    # upper-lip muzzle pad puffing gently above the mouth crease
    muzzle = np.exp(-(ax / 0.098) ** 2.2) * np.exp(-((y + 0.110) / 0.038) ** 2)
    z += 0.022 * muzzle * front

    # sculpted downturned mouth recess crease (real physical groove)
    mouth_line = -0.145 - 1.45 * (x ** 2)
    mouth_span = np.exp(-(ax / 0.118) ** 3.2)
    mouth_groove = np.exp(-((y - mouth_line) / 0.014) ** 2) * mouth_span
    z -= 0.032 * mouth_groove * front

    # lower lip cushion right under the mouth slit, above the goatee root
    lower_lip = np.exp(-(ax / 0.092) ** 2.4) * np.exp(-((y - (mouth_line - 0.028)) / 0.018) ** 2)
    z += 0.028 * lower_lip * front

    # soft lower chin cushion + subtle sculpted jowl pads beside the jaw
    chin = np.exp(-(ax / 0.106) ** 2.0) * np.exp(-((y + 0.258) / 0.080) ** 2)
    jowl_pad = np.exp(-((ax - 0.142) / 0.058) ** 2) * np.exp(-((y + 0.228) / 0.068) ** 2)
    z += (0.026 * chin + 0.022 * jowl_pad) * front

    # STRICT rigid jaw vs upper group: ENTIRE chin/jaw beneath mouth_line moves rigidly with the
    # goatee (group = 1.0), so the beard can NEVER detach from the chin at any yaw/pitch/mouth angle!
    hinge_line = -0.145 - 1.45 * (x ** 2)
    is_lower = (y < hinge_line).astype(np.float32)
    # smoothly fade ONLY outside the front mouth width & well back behind the jaw corners
    back_fade = np.clip((z + 0.04) / 0.14, 0.0, 1.0)
    group = np.where((z > 0.04) & (ax < 0.15), is_lower, is_lower * back_fade)

    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    idx = _uv_sphere_idx(nu, nv)

    # drop mixed upper/lower triangles inside a SOFT oval mouth footprint (zero rectangle corners!)
    g_flat = group.reshape(-1)
    g0, g1, g2 = g_flat[idx[:, 0]], g_flat[idx[:, 1]], g_flat[idx[:, 2]]
    p0, p1, p2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    zc = (p0[:, 2] + p1[:, 2] + p2[:, 2]) / 3.0
    xc = (p0[:, 0] + p1[:, 0] + p2[:, 0]) / 3.0
    yc = (p0[:, 1] + p1[:, 1] + p2[:, 1]) / 3.0
    mixed_front = (zc > 0.06) & (np.abs(xc) < 0.118) & (np.minimum(np.minimum(g0, g1), g2) < 0.35) & (np.maximum(np.maximum(g0, g1), g2) > 0.65)
    idx = idx[~mixed_front]

    # vertex color: warm peach/tan fleece with subtle natural crevice AO & scalp-underlay darkening
    skin_c = _lin(skin_bgr)
    hair_c = _lin(hair_bgr) * 0.55
    col = np.broadcast_to(skin_c, (len(pos), 3)).copy()
    pf = pos[:, 2] > 0.02
    py = pos[:, 1]
    px = np.abs(pos[:, 0])
    # gentle darkening in folds only (keep bright warm plush fleece, not muddy shadows!)
    ao = (1.0
          - 0.42 * mouth_groove.reshape(-1) * pf
          - 0.12 * naso.reshape(-1) * pf
          - 0.14 * glabella.reshape(-1) * pf
          - 0.08 * (np.exp(-((py - 0.194) / 0.008) ** 2) + np.exp(-((py - 0.228) / 0.008) ** 2)) * np.exp(-(px / 0.11) ** 2.6) * pf
          - 0.12 * nostril.reshape(-1) * pf)
    # no bare dark-gray painted forehead band! Keep warm fleece skin right up to where the 3D hair grows
    col = col * np.clip(ao[:, None], 0.48, 1.0)
    # slightly shorter fur inside the mouth slit so the lip edge stays clean
    fur_scale = 1.0 - 0.55 * mouth_groove.reshape(-1) * pf
    return _pack_mesh(pos, idx, col, group.reshape(-1), mat_id=0, fur_scale=fur_scale)


def _build_ear(side, skin_bgr):
    """Soft rounded cupped felt ear at eye/temple height."""
    nu, nv = 24, 20
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, math.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)
    dx = np.sin(vv) * np.sin(uu)
    dy = np.cos(vv)
    dz = np.sin(vv) * np.cos(uu)
    x = dx * 0.032
    y = dy * 0.068
    z = dz * 0.044
    # subtle bowl indent facing forward
    bowl = np.clip(dz, 0.0, 1.0) * np.exp(-(dy / 0.72) ** 2) * np.exp(-(dx / 0.75) ** 2)
    z -= 0.016 * bowl
    # tilt gently backward and place right at eye/temple height
    x += side * 0.244
    y += 0.032
    z += -0.018
    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    idx = _uv_sphere_idx(nu, nv)
    c = _lin(skin_bgr) * (1.0 - 0.24 * bowl.reshape(-1)[:, None])
    return _pack_mesh(pos, idx, c, group=0.0, mat_id=0, fur_scale=0.85)


def _build_eyelid(side, skin_bgr):
    """Thick sculpted upper fleece eyelid pouch hugging the upper eyeball."""
    nu, nv = 28, 16
    u = np.linspace(-math.pi * 0.52, math.pi * 0.52, nu + 1)
    v = np.linspace(0.0, math.pi * 0.42, nv + 1)
    uu, vv = np.meshgrid(u, v)
    r = EYE_R + 0.008
    x = side * EYE_C[0] + r * np.sin(vv) * np.sin(uu)
    y = EYE_C[1] + r * np.cos(vv)
    z = EYE_C[2] + r * np.sin(vv) * np.cos(uu)
    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    idx = _uv_sphere_idx(nu, nv)
    return _pack_mesh(pos, idx, _lin(skin_bgr) * 0.96, group=0.0, mat_id=9, fur_scale=0.72)


def _build_eye(side):
    """Smooth matte off-white eyeball (pupil rendered sharply in shader from gaze uniform)."""
    nu, nv = 32, 24
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, math.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)
    x = side * EYE_C[0] + EYE_R * np.sin(vv) * np.sin(uu)
    y = EYE_C[1] + EYE_R * np.cos(vv)
    z = EYE_C[2] + EYE_R * np.sin(vv) * np.cos(uu)
    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    idx = _uv_sphere_idx(nu, nv)
    return _pack_mesh(pos, idx, np.array((0.86, 0.85, 0.83), np.float32), group=0.0, mat_id=4, fur_scale=0.0)


def _build_tube(pts, radii, n_seg=10, closed=False, group=0.0, mat_id=5, color=(0.04, 0.04, 0.045)):
    """Sweep a circular cross-section along a 3D polyline `pts` (M, 3)."""
    pts = np.asarray(pts, np.float32)
    M = len(pts)
    if np.ndim(radii) == 0:
        radii = np.full(M, float(radii), np.float32)
    # tangents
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
    idx = np.asarray(idx, np.int32)
    return _pack_mesh(pos, idx, color, group=group, mat_id=mat_id, fur_scale=0.0, normal=nor)


def _build_glasses():
    """Sleek wide slightly trapezoidal dark acetate frames spanning cleanly across the face."""
    parts = []
    frame_col = (0.045, 0.042, 0.048)
    for side in (-1.0, 1.0):
        # sleek rounded trapezoidal rim loop
        loop = []
        n = 36
        for k in range(n):
            a = 2.0 * math.pi * k / n
            ca, sa = math.cos(a), math.sin(a)
            # slightly wider on top, gently rounded corners
            sx = math.copysign(abs(ca) ** 0.55, ca)
            sy = math.copysign(abs(sa) ** 0.55, sa)
            taper = 1.0 + 0.08 * sy
            lx = side * 0.086 + sx * 0.072 * taper
            ly = 0.072 + sy * 0.046
            # slight wrap curvature following the face
            lz = 0.252 - 0.85 * ((lx - side * 0.06) ** 2)
            loop.append((lx, ly, lz))
        parts.append(_build_tube(loop, 0.0068, n_seg=8, closed=True, mat_id=5, color=frame_col))
        # temple arm curving cleanly back to the ear
        arm = [
            (side * 0.158, 0.098, 0.236),
            (side * 0.215, 0.095, 0.145),
            (side * 0.244, 0.082, 0.035),
            (side * 0.248, 0.042, -0.055),
        ]
        parts.append(_build_tube(arm, 0.0052, n_seg=7, closed=False, mat_id=5, color=frame_col))
    # sleek center bridge curving over the nose bridge
    bridge = [(-0.022, 0.092, 0.256), (0.0, 0.098, 0.264), (0.022, 0.092, 0.256)]
    parts.append(_build_tube(bridge, 0.0065, n_seg=8, closed=False, mat_id=5, color=frame_col))
    return np.vstack(parts)


def _build_brow(side, brow_bgr):
    """Sleek low sculpted fur brow tucked closely right above the glasses upper rim."""
    pts = [
        (side * 0.026, 0.125, 0.218),
        (side * 0.066, 0.132, 0.216),
        (side * 0.112, 0.130, 0.203),
        (side * 0.148, 0.120, 0.182),
    ]
    radii = [0.011, 0.013, 0.011, 0.008]
    col = _lin(brow_bgr) * 0.72
    m = _build_tube(pts, radii, n_seg=10, closed=False, group=0.0, mat_id=6, color=col)
    # modest shell fuzz so brows read as textured hair, not giant white caterpillars
    m[:, 11] = 0.75
    return m


def _build_mouth_cavity():
    """Large dark flocked velvet mouth plate + soft felt tongue filling the entire mouth opening
    (prevents bright-orange inner cheek backfaces from ever showing inside the open mouth!)."""
    nu, nv = 28, 16
    u = np.linspace(-math.pi * 0.55, math.pi * 0.55, nu + 1)
    v = np.linspace(0.0, math.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)
    # deep velvet pocket sized to match the mouth opening cleanly at max jaw open (no side bulge,
    # no orange bottom corners peeking through!)
    x = 0.132 * np.sin(vv) * np.sin(uu)
    y = -0.155 + 0.125 * np.cos(vv)
    z = 0.068 + 0.105 * np.sin(vv) * np.cos(uu)
    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    idx = _uv_sphere_idx(nu, nv)
    cavity = _pack_mesh(pos, idx, np.array((0.055, 0.006, 0.009), np.float32), group=0.5, mat_id=2, fur_scale=0.0)
    # soft felt tongue resting naturally on the lower jaw floor
    tx = 0.070 * np.sin(vv) * np.sin(uu)
    ty = -0.174 + 0.022 * np.cos(vv)
    tz = 0.122 + 0.068 * np.sin(vv) * np.cos(uu)
    tpos = np.stack([tx, ty, tz], axis=-1).reshape(-1, 3)
    tongue = _pack_mesh(tpos, idx, np.array((0.46, 0.12, 0.15), np.float32), group=1.0, mat_id=3, fur_scale=0.0)
    return np.vstack([cavity, tongue])


def _build_lip_rims(skin_bgr):
    """Tapered curved upper & lower lip rims blending smoothly into the cheeks (zero mailbox ends!)."""
    skin_c = _lin(skin_bgr) * 0.96
    xs = np.linspace(-0.120, 0.120, 28)
    upper_pts, lower_pts, rads = [], [], []
    for i, xv in enumerate(xs):
        t = i / 27.0
        yl = -0.145 - 1.45 * (xv ** 2)
        zv = 0.214 - 2.35 * (xv ** 2)
        upper_pts.append((xv, yl + 0.007, zv))
        lower_pts.append((xv, yl - 0.008, zv))
        # smooth taper to fine points at the mouth corners
        rads.append(0.002 + 0.013 * (math.sin(math.pi * t) ** 0.75))
    up = _build_tube(upper_pts, rads, n_seg=10, closed=False, group=0.0, mat_id=0, color=skin_c)
    lo = _build_tube(lower_pts, rads, n_seg=10, closed=False, group=1.0, mat_id=0, color=skin_c)
    return np.vstack([up, lo])


def build_head_mesh(cfg):
    """Build all solid + shell-fur meshes for the head."""
    parts = [
        _build_head_shell(cfg["skin"], cfg["hair"]),
        _build_lip_rims(cfg["skin"]),
        _build_ear(-1.0, cfg["skin"]),
        _build_ear(1.0, cfg["skin"]),
        _build_eyelid(-1.0, cfg["skin"]),
        _build_eyelid(1.0, cfg["skin"]),
        _build_eye(-1.0),
        _build_eye(1.0),
        _build_brow(-1.0, cfg["brow"]),
        _build_brow(1.0, cfg["brow"]),
        _build_mouth_cavity(),
    ]
    if cfg.get("glasses", True):
        parts.append(_build_glasses())
    return np.vstack(parts).astype(np.float32)


# ------------------------------------------------------------------ sculpted torso (plush shirt)

def build_body_mesh(cfg):
    """Build plush sloped-shoulder torso, wide folded collar, placket, buttons, and neck."""
    parts = []
    shirt_c = _lin(cfg["shirt"])
    skin_c = _lin(cfg["skin"])

    # torso body (grid wrapped cylinder flattened front-to-back with natural sloped shoulders)
    nu, nv = 64, 36
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, 1.0, nv + 1)
    uu, vv = np.meshgrid(u, v)
    y = -0.02 - 2.35 * vv
    # smooth shoulder flare from collar down (zero sharp elbow!)
    sh_w = 0.24 + 0.78 * np.tanh(vv * 5.2) + 0.04 * vv
    sh_d = 0.22 + 0.21 * np.tanh(vv * 4.4)
    # slight rounded chest fullness
    chest = np.exp(-((vv - 0.30) / 0.22) ** 2) * np.clip(np.cos(uu), 0.0, 1.0)
    x = np.sin(uu) * sh_w
    z = np.cos(uu) * (sh_d + 0.08 * chest)
    # gentle vertical drape folds
    z += 0.014 * np.sin(x * 16.0) * np.clip((vv - 0.16) / 0.3, 0.0, 1.0) * np.clip(np.cos(uu), 0.0, 1.0)
    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    idx = _uv_sphere_idx(nu, nv)
    parts.append(_pack_mesh(pos, idx, shirt_c, group=0.0, mat_id=1, fur_scale=1.25))

    # wide folded lapel collar sitting smoothly around the neck
    for side in (-1.0, 1.0):
        flap = [
            (side * 0.03, -0.14, 0.255),
            (side * 0.19, -0.08, 0.240),
            (side * 0.30, -0.01, 0.105),
            (side * 0.24,  0.04, -0.12),
            (0.0,          0.05, -0.21),
        ]
        parts.append(_build_tube(flap, 0.048, n_seg=10, closed=False, mat_id=1, color=shirt_c * 0.96))

    # buttons down front placket
    for i in range(3):
        by = -0.26 - 0.16 * i
        nu2, nv2 = 16, 12
        u2, v2 = np.meshgrid(np.linspace(0, 2 * math.pi, nu2 + 1), np.linspace(0, math.pi, nv2 + 1))
        bx = 0.028 * np.sin(v2) * np.sin(u2)
        by_ = by + 0.028 * np.cos(v2)
        bz = 0.425 + 0.014 * np.sin(v2) * np.cos(u2)
        parts.append(_pack_mesh(np.stack([bx, by_, bz], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu2, nv2),
                                (0.78, 0.78, 0.76), group=0.0, mat_id=7, fur_scale=0.0))

    # neck cylinder tucked cleanly inside the collar
    nu3, nv3 = 32, 8
    u3, v3 = np.meshgrid(np.linspace(0, 2 * math.pi, nu3 + 1), np.linspace(-0.25, 0.85, nv3 + 1))
    nx = 0.165 * np.sin(u3)
    ny = v3
    nz = 0.165 * np.cos(u3)
    parts.append(_pack_mesh(np.stack([nx, ny, nz], axis=-1).reshape(-1, 3), _uv_sphere_idx(nu3, nv3),
                            skin_c * 0.94, group=0.0, mat_id=0, fur_scale=0.9))

    return np.vstack(parts).astype(np.float32)


# ------------------------------------------------------------------ dense wispy hair & goatee ribbons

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


def build_mesh_strands(cfg):
    """Build dense, airy, wispy hair & goatee ribbons (NO solid cone behind the goatee!)."""
    rng = np.random.default_rng(77)
    verts = []

    # 1. Thick layered swept-back salt-and-pepper crown & temple hair (rising off the dome!)
    if cfg.get("hairline", "receding") != "bald":
        base = _lin(cfg["hair"])
        dark_c = np.clip(base * 0.45, 0.015, 0.30)
        mid_c = np.clip(base * 1.10, 0.05, 0.52)
        silver_c = np.array((0.68, 0.67, 0.65), np.float32)

        for i in range(1750):
            side = -1.0 if (i % 2 == 0) else 1.0
            zone = rng.random()
            if zone < 0.70:
                # layered swept-back crown locks starting right at the hairline of the longer head
                rx0 = rng.uniform(-0.185, 0.185)
                ax = abs(rx0)
                hl = 0.268 + 0.056 * np.clip((ax - 0.06) / 0.07, 0.0, 1.0) * (1.0 - np.clip((ax - 0.15) / 0.09, 0.0, 1.0))
                y0 = hl + rng.uniform(-0.012, 0.048)
                layer_lift = rng.uniform(0.008, 0.032)
                rx_n, ry_n = rx0 / 0.238, y0 / 0.362
                z0 = math.sqrt(max(0.004, 1.0 - rx_n * rx_n - ry_n * ry_n)) * 0.205
                ang0 = math.atan2(y0, z0)
                arc = rng.uniform(0.55, 1.15)
                sweep_x = math.copysign(rng.uniform(0.008, 0.038), rx0 if abs(rx0) > 0.015 else 1.0)
                n_seg = 6
                pts = np.empty((n_seg, 3), np.float32)
                for k in range(n_seg):
                    t = k / (n_seg - 1)
                    a = ang0 + arc * t
                    rx = rx0 + sweep_x * (t ** 0.85)
                    rs = math.sqrt(max(0.18, 1.0 - (rx / 0.254) ** 2))
                    ry_e = 0.360 * rs + layer_lift * math.sin(t * math.pi * 0.90)
                    rz_e = 0.206 * rs + layer_lift * math.sin(t * math.pi * 0.90)
                    pts[k, 0] = rx
                    pts[k, 1] = ry_e * math.sin(a)
                    pts[k, 2] = rz_e * math.cos(a)
                is_silver = rng.random() < (0.34 + 0.24 * min(ax / 0.16, 1.0))
            else:
                # temple locks hugging tightly against the tapered skull above the ears
                ry0 = rng.uniform(0.04, 0.23)
                rx_n_y = math.sqrt(max(0.08, 1.0 - (ry0 / 0.328) ** 2))
                rx_b = 0.232 * rx_n_y + 0.008
                z0 = rng.uniform(0.00, 0.105)
                length = rng.uniform(0.09, 0.16)
                lift = rng.uniform(0.003, 0.014)
                n_seg = 5
                pts = np.empty((n_seg, 3), np.float32)
                for k in range(n_seg):
                    t = k / (n_seg - 1)
                    z = z0 - length * t
                    tuck = 0.048 * max(0.0, -z)
                    pts[k, 0] = side * (rx_b - tuck + lift * math.sin(t * math.pi))
                    pts[k, 1] = ry0 + 0.014 * t
                    pts[k, 2] = z
                is_silver = rng.random() < 0.62

            if is_silver:
                cr = mid_c * 0.65 + silver_c * 0.35
                ct = silver_c * rng.uniform(0.90, 1.15)
            else:
                cr = dark_c
                ct = mid_c * rng.uniform(0.82, 1.12)
            w = rng.uniform(0.0028, 0.0056)
            _ribbon(pts, w, cr, ct, rng.uniform(0.72, 0.98), 0.0, 0.0, verts)

    # 2. Airy, translucent wispy goatee growing straight out of the chin fleece (ZERO solid cone!)
    if cfg.get("beard_on", True):
        base = _lin(cfg["beard"])
        sil_hi = np.clip(base * 1.48 + np.array((0.18, 0.18, 0.20), np.float32), 0.0, 0.98)
        sil_mid = np.clip(base * 1.05 + np.array((0.08, 0.08, 0.10), np.float32), 0.0, 0.88)
        sil_dk = np.clip(base * 0.50, 0.02, 0.48)

        for i in range(950):
            fly = i >= 650
            u = rng.uniform(-1.0, 1.0)
            rx = u * (0.114 if fly else 0.095) * (rng.uniform(0.55, 1.06) if fly else 1.0)
            # seat cleanly ON the chin face right below the lower lip (same rigid group=1.0!)
            ry = -0.192 - 0.72 * rx * rx + rng.uniform(-0.024, 0.006)
            rz = 0.214 - 2.0 * rx * rx + rng.uniform(-0.006, 0.012)
            center_f = math.exp(-((rx / 0.072) ** 2))
            length = rng.uniform(0.16, 0.38) * (0.45 + 0.68 * center_f)
            if fly:
                length *= rng.uniform(0.68, 1.24)
            sway_x = rng.uniform(-0.032, 0.032) + rx * rng.uniform(-0.35, 0.28)
            wf = rng.uniform(2.5, 6.2)
            wp = rng.uniform(0.0, 2.0 * math.pi)
            wa = rng.uniform(0.004, 0.016)
            out_z = rng.uniform(-0.020, 0.026)
            n_seg = 6
            pts = np.empty((n_seg, 3), np.float32)
            for k in range(n_seg):
                t = k / (n_seg - 1)
                pts[k, 0] = rx + sway_x * (t ** 1.25) + math.sin(t * wf + wp) * wa * t
                pts[k, 1] = ry - length * t
                pts[k, 2] = rz + out_z * (t ** 1.1) + 0.014 * math.sin(t * math.pi)
            r = rng.random()
            if r < 0.24:
                cr, ct = sil_dk, sil_mid
            elif r < 0.68:
                cr, ct = sil_mid, sil_hi
            else:
                cr, ct = sil_hi * 0.86, np.clip(sil_hi * 1.14, 0.0, 1.0)
            w = rng.uniform(0.0016, 0.0038) if not fly else rng.uniform(0.0010, 0.0024)
            a_root = rng.uniform(0.50, 0.88) if not fly else rng.uniform(0.28, 0.62)
            _ribbon(pts, w, cr, ct, a_root, 0.0, 1.0, verts)

    return np.asarray(verts, np.float32) if verts else np.zeros((0, 12), np.float32)
