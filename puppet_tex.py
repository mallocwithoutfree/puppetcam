"""Procedural high-resolution Antron-fleece mipmap texture and 3D wispy hair/beard strand geometry.

Why this exists:
  - Plain 3D vnoise() on a raymarched SDF reads as mottled cork/cardboard because its interpolated
    lattice lacks crisp individual fibers. Here we draw thousands of tightly packed curved fiber
    loops into a seamless 512x512 height/albedo/normal map with a full mipmap chain for clean,
    shimmer-free triplanar sampling on the GPU.
  - A solid SDF cone/cap cannot render wispy flyaway hairs or semi-transparent goatee edges.
    build_head_strands() builds real 3D tapered ribbon geometry for swept-back salt-and-pepper
    crown/temple hair (upper head) and feathery silver goatee strands (lower jaw hinge).
"""
import math

import cv2
import numpy as np


def make_fleece_mips(size=512, seed=42):
    """Return a list of mip levels (uint8 RGBA, HxWx4) from `size` down to 1.

    Channels:
      R = tangent normal X (0..255, 128 = 0)
      G = tangent normal Y (0..255, 128 = 0)
      B = fiber micro-height / AO (0..255)
      A = subtle per-fiber brightness variation (0..255, 128 = neutral)
    """
    rng = np.random.default_rng(seed)
    height = np.full((size, size), 108.0, np.float32)
    alb = np.full((size, size), 128.0, np.float32)

    # 3 layers of crisp curved overlapping fleece loops, wrapped seamlessly across tile edges
    n_fibers = 16000
    x0 = rng.uniform(0, size, n_fibers).astype(np.float32)
    y0 = rng.uniform(0, size, n_fibers).astype(np.float32)
    ang = rng.uniform(0, 2.0 * math.pi, n_fibers).astype(np.float32)
    length = rng.uniform(5.0, 15.0, n_fibers).astype(np.float32)
    bend = rng.uniform(-0.85, 0.85, n_fibers).astype(np.float32)
    bright = rng.uniform(165.0, 250.0, n_fibers).astype(np.float32)
    tint = rng.uniform(106.0, 156.0, n_fibers).astype(np.float32)
    thick = rng.choice([1, 1, 1, 2], size=n_fibers)

    h_buf = np.zeros((size, size), np.float32)
    a_buf = alb.copy()

    # draw in small batches using OpenCV AA polylines with edge wrapping
    for i in range(n_fibers):
        a0 = float(ang[i])
        L = float(length[i])
        b = float(bend[i])
        px, py = float(x0[i]), float(y0[i])
        pts = np.empty((4, 2), np.int32)
        for k in range(4):
            t = k / 3.0
            ak = a0 + b * t
            pts[k, 0] = int(round(px))
            pts[k, 1] = int(round(py))
            px += math.cos(ak) * (L / 3.0)
            py += math.sin(ak) * (L / 3.0)

        hv = float(bright[i])
        av = float(tint[i])
        th = int(thick[i])
        cv2.polylines(h_buf, [pts], False, hv, th, cv2.LINE_AA)
        cv2.polylines(a_buf, [pts], False, av, th, cv2.LINE_AA)
        # wrap fibers that cross tile borders so the texture tiles seamlessly
        minx, maxx = int(pts[:, 0].min()), int(pts[:, 0].max())
        miny, maxy = int(pts[:, 1].min()), int(pts[:, 1].max())
        ox_list = [0]
        oy_list = [0]
        if minx < 0:
            ox_list.append(size)
        elif maxx >= size:
            ox_list.append(-size)
        if miny < 0:
            oy_list.append(size)
        elif maxy >= size:
            oy_list.append(-size)
        if len(ox_list) > 1 or len(oy_list) > 1:
            for ox in ox_list:
                for oy in oy_list:
                    if ox == 0 and oy == 0:
                        continue
                    shifted = pts + np.array([ox, oy], np.int32)
                    cv2.polylines(h_buf, [shifted], False, hv, th, cv2.LINE_AA)
                    cv2.polylines(a_buf, [shifted], False, av, th, cv2.LINE_AA)

    # blend drawn crisp loops with uniform base (no cloudy low-frequency mottle!)
    height = np.clip(0.32 * height + 0.68 * np.maximum(h_buf, 70.0), 0.0, 255.0)
    # tiny 1-pixel soften so fibers read as plush fuzz instead of etched scratches
    height_n = cv2.GaussianBlur(height, (3, 3), 0.65)
    gx = cv2.Sobel(height_n, cv2.CV_32F, 1, 0, ksize=3) * 0.018
    gy = cv2.Sobel(height_n, cv2.CV_32F, 0, 1, ksize=3) * 0.018
    nx = np.clip(128.0 - gx * 127.0, 0.0, 255.0)
    ny = np.clip(128.0 - gy * 127.0, 0.0, 255.0)
    # micro-AO: slightly darker right in the gaps between fiber loops, bright on the loops themselves
    ao = np.clip(182.0 + (height - height.mean()) * 0.85, 115.0, 255.0)
    alb_out = np.clip(a_buf, 92.0, 172.0)

    rgba = np.stack([nx, ny, ao, alb_out], axis=-1).astype(np.uint8)
    mips = [rgba]
    cur = rgba
    while cur.shape[0] > 1:
        w = max(1, cur.shape[0] // 2)
        nxt = cv2.resize(cur, (w, w), interpolation=cv2.INTER_AREA)
        mips.append(nxt)
        cur = nxt
    return mips


# ------------------------------------------------------------------ 3D wispy strand ribbons

def _ribbon(pts, width0, color_root, color_tip, alpha_root, alpha_tip, group, out):
    """Append one tapered camera-facing-ish 3D ribbon as triangles into `out`.

    Vertex layout (12 float32 per vertex):
      pos.xyz, dir.xyz (tangent), color.rgb (linear), width_side (-1..+1), alpha, group (0=upper, 1=lower)
    """
    n = len(pts)
    for i in range(n - 1):
        t0 = i / (n - 1)
        t1 = (i + 1) / (n - 1)
        p0, p1 = pts[i], pts[i + 1]
        d = p1 - p0
        dn = np.linalg.norm(d)
        if dn < 1e-6:
            continue
        d = d / dn
        # smooth taper to a fine wispy point
        w0 = width0 * ((1.0 - t0) ** 0.78)
        w1 = width0 * ((1.0 - t1) ** 0.85)
        c0 = color_root * (1.0 - t0) + color_tip * t0
        c1 = color_root * (1.0 - t1) + color_tip * t1
        a0 = alpha_root * (1.0 - t0 * t0) + alpha_tip * (t0 * t0)
        a1 = alpha_root * (1.0 - t1 * t1) + alpha_tip * (t1 * t1)
        # two triangles forming segment quad (sides -1 and +1 expanded perpendicular to tangent in shader)
        v0l = (*p0, *d, *c0, -w0, a0, group)
        v0r = (*p0, *d, *c0,  w0, a0, group)
        v1l = (*p1, *d, *c1, -w1, a1, group)
        v1r = (*p1, *d, *c1,  w1, a1, group)
        out.append(v0l)
        out.append(v0r)
        out.append(v1l)
        out.append(v1r)
        out.append(v1l)
        out.append(v0r)


def _lin(bgr):
    return np.array([(c / 255.0) ** 2.2 for c in bgr[::-1]], np.float32)


def build_goatee_strands(beard_bgr, seed=17):
    """Build wispy hanging silver goatee strands rooted under the lower lip arch (group=1.0, lower jaw)."""
    rng = np.random.default_rng(seed)
    base = _lin(beard_bgr)
    silver_bright = np.clip(base * 1.48 + np.array((0.14, 0.14, 0.16), np.float32), 0.0, 0.96)
    silver_mid = np.clip(base * 1.10 + np.array((0.06, 0.06, 0.08), np.float32), 0.0, 0.88)
    silver_dark = np.clip(base * 0.56, 0.02, 0.55)

    verts = []
    # main wispy beard body + delicate outer flyaways
    for i in range(440):
        outer = i >= 320
        u = rng.uniform(-1.0, 1.0)
        if outer:
            # extra wispy hairs fanning slightly wider off the sides and bottom
            rx = u * rng.uniform(0.065, 0.118)
        else:
            rx = np.sign(u) * (abs(u) ** 0.78) * 0.095
        ry = -0.222 - 0.82 * rx * rx + rng.uniform(-0.026, 0.008)
        # sit right on the curved front chin surface
        rz = 0.195 - 1.9 * rx * rx + rng.uniform(-0.012, 0.018)
        if outer:
            rz += rng.uniform(0.002, 0.018)
        # natural length: longest in center, shorter/feathered at the sides
        center_fall = math.exp(-((rx / 0.072) ** 2))
        length = rng.uniform(0.18, 0.36) * (0.48 + 0.62 * center_fall)
        if outer:
            length *= rng.uniform(0.70, 1.18)
        sway_x = rng.uniform(-0.024, 0.024) + rx * rng.uniform(-0.45, 0.12)
        wave_f = rng.uniform(2.0, 5.2)
        wave_p = rng.uniform(0.0, 2.0 * math.pi)
        wave_a = rng.uniform(0.003, 0.011)
        out_z = rng.uniform(-0.028, 0.016)
        n_seg = 6
        pts = np.empty((n_seg, 3), np.float32)
        for k in range(n_seg):
            t = k / (n_seg - 1)
            pts[k, 0] = rx + sway_x * (t ** 1.35) + math.sin(t * wave_f + wave_p) * wave_a * t
            pts[k, 1] = ry - length * t
            pts[k, 2] = rz + out_z * (t ** 1.1) + 0.012 * math.sin(t * math.pi)
        # pick strand shade: mix of crisp bright silver flyaways and mid/dark depth strands
        r = rng.random()
        if r < 0.22:
            c_root, c_tip = silver_dark, silver_mid
        elif r < 0.68:
            c_root, c_tip = silver_mid, silver_bright
        else:
            c_root, c_tip = silver_bright * 0.85, np.clip(silver_bright * 1.12, 0.0, 0.98)
        w = rng.uniform(0.0022, 0.0044) if not outer else rng.uniform(0.0014, 0.0030)
        a_root = rng.uniform(0.68, 0.95) if not outer else rng.uniform(0.42, 0.80)
        _ribbon(pts, w, c_root, c_tip, a_root, 0.0, 1.0, verts)

    return np.asarray(verts, np.float32)


def build_scalp_strands(hair_bgr, hairline="receding", seed=29):
    """Build swept-back salt-and-pepper crown & temple hair strands (group=0.0, upper head)."""
    if hairline == "bald":
        return np.zeros((0, 12), np.float32)
    rng = np.random.default_rng(seed)
    base = _lin(hair_bgr)
    dark_col = np.clip(base * 0.55, 0.015, 0.35)
    mid_col = np.clip(base * 1.15, 0.04, 0.55)
    silver_col = np.array((0.58, 0.57, 0.56), np.float32)

    verts = []
    # swept-back crown & front hairline locks + fine silver temple hairs hugging the rounded skull
    n_strands = 520
    for i in range(n_strands):
        side = -1.0 if (i % 2 == 0) else 1.0
        zone = rng.random()
        if zone < 0.58:
            # crown & swept-back top hairline: hug the skull ellipsoid curve back over the top
            rx0 = rng.uniform(-0.175, 0.175)
            ax = abs(rx0)
            if hairline == "receding":
                hl = 0.258 + 0.088 * np.clip((ax - 0.05) / 0.07, 0.0, 1.0) * (1.0 - np.clip((ax - 0.14) / 0.10, 0.0, 1.0))
            elif hairline == "widow":
                hl = 0.255 + 0.5 * rx0 * rx0 - 0.07 * max(0.0, 1.0 - ax / 0.075)
            else:
                hl = 0.245 - 1.1 * rx0 * rx0
            # start slightly behind the brow-side edge of the hairline so looking up keeps forehead clean
            y0 = hl + rng.uniform(0.008, 0.045)
            rx_n, ry_n = rx0 / 0.258, (y0 + 0.03) / 0.365
            z0 = math.sqrt(max(0.005, 1.0 - rx_n * rx_n - ry_n * ry_n)) * 0.215
            # arc smoothly along the skull dome toward -z (back of head)
            ang0 = math.atan2(y0 + 0.03, z0)
            arc = rng.uniform(0.45, 0.95)
            lift = rng.uniform(0.006, 0.018)
            drift_x = math.copysign(rng.uniform(0.005, 0.025), rx0 if abs(rx0) > 0.02 else side)
            n_seg = 6
            pts = np.empty((n_seg, 3), np.float32)
            for k in range(n_seg):
                t = k / (n_seg - 1)
                a = ang0 + arc * t
                rx = rx0 + drift_x * (t * 0.6)
                r_scale = math.sqrt(max(0.18, 1.0 - (rx / 0.268) ** 2))
                ry_e = 0.362 * r_scale + lift * math.sin(t * math.pi)
                rz_e = 0.216 * r_scale + lift * math.sin(t * math.pi)
                pts[k, 0] = rx
                pts[k, 1] = -0.03 + ry_e * math.sin(a)
                pts[k, 2] = rz_e * math.cos(a)
            is_silver = rng.random() < (0.38 + 0.24 * min(ax / 0.16, 1.0))
        else:
            # temple & side-of-head swept-back wispy hairs hugging the side curve tightly
            ry0 = rng.uniform(-0.02, 0.22)
            rx_base = 0.246 - 0.15 * max(0.0, ry0 - 0.14)
            z0 = rng.uniform(-0.01, 0.115)
            length = rng.uniform(0.09, 0.15)
            lift = rng.uniform(0.004, 0.013)
            n_seg = 5
            pts = np.empty((n_seg, 3), np.float32)
            for k in range(n_seg):
                t = k / (n_seg - 1)
                z = z0 - length * t
                # tuck inward as hair wraps toward the back of the head
                tuck = 0.035 * max(0.0, -z)
                pts[k, 0] = side * (rx_base - tuck + lift * math.sin(t * math.pi))
                pts[k, 1] = ry0 + 0.012 * t
                pts[k, 2] = z
            is_silver = rng.random() < 0.62

        if is_silver:
            c_root = mid_col * 0.72 + silver_col * 0.28
            c_tip = silver_col * rng.uniform(0.90, 1.18)
        else:
            c_root = dark_col
            c_tip = mid_col * rng.uniform(0.85, 1.12)
        w = rng.uniform(0.0020, 0.0042)
        a_root = rng.uniform(0.58, 0.90)
        _ribbon(pts, w, c_root, c_tip, a_root, 0.0, 0.0, verts)

    return np.asarray(verts, np.float32)
