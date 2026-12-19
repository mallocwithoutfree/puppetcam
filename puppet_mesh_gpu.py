"""GPU sculpted 3D mesh + 16-shell extruded fleece fur + depth-tested wispy hair renderer.

Drop-in replacement for GpuPuppet (same head/body/nose_point/set_cfg/set_light contract).
Uses hardware depth24plus testing across:
  1. Solid sculpted head/body base (layer 0): fleece skin, ears, lids, brows, eyes, glasses, mouth, tongue
  2. Instanced 15 extruded plush fleece/fur shells (layers 1..15) for real silhouette fluff
  3. Alpha-blended wispy hair & goatee ribbons (depth-tested against the skull & glasses!)
"""
import math
import os

import cv2
import numpy as np
import wgpu

from puppet_mesh import (
    HINGE,
    NOSE_TIP,
    build_body_mesh,
    build_head_mesh,
    build_mesh_strands,
    make_shell_fur_map,
)

HERE = os.path.dirname(os.path.abspath(__file__))
FUR_SHADER = os.path.join(HERE, "mesh_fur.wgsl")
HAIR_SHADER = os.path.join(HERE, "hair.wgsl")

F_HEAD = 3.0
UP_ANG = 0.30
SMILE_LIFT_CUT = 0.45
BODY_UNIT = 300
BODY_W, BODY_TOP, BODY_BOT = 3.2, 1.06, 2.5
SHELL_COUNT = 16


def _rot_x(p, a):
    c, s = math.cos(a), math.sin(a)
    return np.array((p[0], p[1] * c - p[2] * s, p[1] * s + p[2] * c))


def _rot_y(p, a):
    c, s = math.cos(a), math.sin(a)
    return np.array((p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c))


class MeshPuppet:
    def __init__(self, cfg, S, padt, out_h, mouth_open, ss=1.5):
        self.cfg, self.S, self.padt, self.out_h, self.mouth_open, self.ss = cfg, S, padt, out_h, mouth_open, ss
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.dev = adapter.request_device_sync()

        # seamless 512x512 shell-fur density/height/tip texture
        fur_rgba = make_shell_fur_map(512)
        self.fur_tex = self.dev.create_texture(
            size=(512, 512, 1), format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.dev.queue.write_texture(
            {"texture": self.fur_tex, "origin": (0, 0, 0)},
            fur_rgba.tobytes(),
            {"offset": 0, "bytes_per_row": 512 * 4, "rows_per_image": 512},
            (512, 512, 1))
        self.fur_samp = self.dev.create_sampler(
            address_mode_u="repeat", address_mode_v="repeat",
            mag_filter="linear", min_filter="linear")

        self.ubuf = self.dev.create_buffer(size=16 * 16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)

        with open(FUR_SHADER) as f:
            fmod = self.dev.create_shader_module(code=f.read())
        with open(HAIR_SHADER) as f:
            hmod = self.dev.create_shader_module(code=f.read())

        vert_layout = {
            "array_stride": 12 * 4,
            "step_mode": "vertex",
            "attributes": [
                {"format": "float32x3", "offset": 0, "shader_location": 0},
                {"format": "float32x3", "offset": 12, "shader_location": 1},
                {"format": "float32x3", "offset": 24, "shader_location": 2},
                {"format": "float32", "offset": 36, "shader_location": 3},
                {"format": "float32", "offset": 40, "shader_location": 4},
                {"format": "float32", "offset": 44, "shader_location": 5},
            ],
        }
        premul_blend = {
            "color": {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"},
            "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"},
        }

        # Pass 1: opaque sculpted base (depth write on)
        self.base_pipe = self.dev.create_render_pipeline(
            layout="auto",
            vertex={"module": fmod, "entry_point": "vs", "buffers": [vert_layout]},
            fragment={"module": fmod, "entry_point": "fs",
                      "targets": [{"format": wgpu.TextureFormat.rgba8unorm}]},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list, "cull_mode": "none"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": True, "depth_compare": "less"},
        )
        # Pass 2: instanced outer fleece/fur shells (alpha-blended, depth write off)
        self.shell_pipe = self.dev.create_render_pipeline(
            layout="auto",
            vertex={"module": fmod, "entry_point": "vs", "buffers": [vert_layout]},
            fragment={"module": fmod, "entry_point": "fs",
                      "targets": [{"format": wgpu.TextureFormat.rgba8unorm, "blend": premul_blend}]},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list, "cull_mode": "none"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": False, "depth_compare": "less-equal"},
        )
        self.fur_bind = self.dev.create_bind_group(
            layout=self.base_pipe.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self.ubuf}},
                {"binding": 1, "resource": self.fur_tex.create_view()},
                {"binding": 2, "resource": self.fur_samp},
            ])
        self.shell_bind = self.dev.create_bind_group(
            layout=self.shell_pipe.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self.ubuf}},
                {"binding": 1, "resource": self.fur_tex.create_view()},
                {"binding": 2, "resource": self.fur_samp},
            ])
        # Pass 3: depth-tested wispy hair & goatee ribbons
        self.hair_pipe = self.dev.create_render_pipeline(
            layout="auto",
            vertex={"module": hmod, "entry_point": "vs", "buffers": [vert_layout]},
            fragment={"module": hmod, "entry_point": "fs",
                      "targets": [{"format": wgpu.TextureFormat.rgba8unorm, "blend": premul_blend}]},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list, "cull_mode": "none"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": False, "depth_compare": "less"},
        )
        self.hair_bind = self.dev.create_bind_group(
            layout=self.hair_pipe.get_bind_group_layout(0),
            entries=[{"binding": 0, "resource": {"buffer": self.ubuf}}])

        self.light_tint = (1.0, 0.96, 0.90)
        self.ambient_tint = (0.86, 0.90, 1.0)
        self.light_dir_x = -0.35
        self.targets = {}
        self.depths = {}
        self.debug_view = 0
        self._rebuild_meshes()

    def _rebuild_meshes(self):
        hm = build_head_mesh(self.cfg)
        self.head_vbuf = self.dev.create_buffer_with_data(data=hm.tobytes(), usage=wgpu.BufferUsage.VERTEX)
        self.head_count = len(hm)

        bm = build_body_mesh(self.cfg)
        self.body_vbuf = self.dev.create_buffer_with_data(data=bm.tobytes(), usage=wgpu.BufferUsage.VERTEX)
        self.body_count = len(bm)

        sm = build_mesh_strands(self.cfg)
        self.strand_count = len(sm)
        self.strand_vbuf = (self.dev.create_buffer_with_data(data=sm.tobytes(), usage=wgpu.BufferUsage.VERTEX)
                            if self.strand_count else None)

    def set_cfg(self, cfg):
        self.cfg = cfg
        self._rebuild_meshes()

    def set_light(self, light_tint=None, ambient_tint=None, light_dir_x=None):
        if light_tint is not None:
            self.light_tint = tuple(float(x) for x in light_tint)
        if ambient_tint is not None:
            self.ambient_tint = tuple(float(x) for x in ambient_tint)
        if light_dir_x is not None:
            self.light_dir_x = float(light_dir_x)

    def _params(self, st, mode, extra, target_h):
        mouth = st.get("mouth", 0.0)
        closed = mouth < self.mouth_open
        v = np.zeros((16, 4), np.float32)
        v[0] = (st["yaw"], st["pitch"], 0.0 if closed else mouth, st.get("lid", 0.35))
        v[1] = (*st.get("gaze", (0.0, 0.0)), *st.get("brow", (0.0, 0.0)))
        v[2] = (st.get("corners", 0.0), 0.35, 1.0, mode)
        v[7, 2:] = extra[:2]
        v[8] = extra[2:]
        v[10, 1] = float(target_h)
        v[14] = (*self.light_tint, self.light_dir_x)
        v[15] = (*self.ambient_tint, float(st.get("neck_roll", 0.0)))
        return v

    def _draw(self, w, h, params, vbuf, vcount, draw_strands=False):
        key = (w, h)
        if key not in self.targets:
            self.targets[key] = self.dev.create_texture(
                size=(w, h, 1), format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
            self.depths[key] = self.dev.create_texture(
                size=(w, h, 1), format="depth24plus",
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
        tex = self.targets[key]
        dtex = self.depths[key]
        self.dev.queue.write_buffer(self.ubuf, 0, params.tobytes())
        enc = self.dev.create_command_encoder()
        rp = enc.begin_render_pass(
            color_attachments=[{
                "view": tex.create_view(), "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store, "clear_value": (0, 0, 0, 0)}],
            depth_stencil_attachment={
                "view": dtex.create_view(), "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store, "depth_clear_value": 1.0})
        # Pass 1: opaque sculpted base
        rp.set_pipeline(self.base_pipe)
        rp.set_bind_group(0, self.fur_bind)
        rp.set_vertex_buffer(0, vbuf)
        rp.draw(vcount, 1, 0, 0)
        # Pass 2: extruded multi-shell plush fleece / fur brows (instances 1..15)
        rp.set_pipeline(self.shell_pipe)
        rp.set_bind_group(0, self.shell_bind)
        rp.set_vertex_buffer(0, vbuf)
        rp.draw(vcount, SHELL_COUNT - 1, 0, 1)
        # Pass 3: depth-tested wispy hair & goatee ribbons
        if draw_strands and self.strand_vbuf is not None and self.strand_count:
            rp.set_pipeline(self.hair_pipe)
            rp.set_bind_group(0, self.hair_bind)
            rp.set_vertex_buffer(0, self.strand_vbuf)
            rp.draw(self.strand_count)
        rp.end()
        self.dev.queue.submit([enc.finish()])
        data = self.dev.queue.read_texture({"texture": tex, "origin": (0, 0, 0), "mip_level": 0},
                                           {"offset": 0, "bytes_per_row": w * 4, "rows_per_image": h},
                                           (w, h, 1))
        return np.frombuffer(data, np.uint8).reshape(h, w, 4)

    @staticmethod
    def _unpremultiply(rgba, out_size):
        if (rgba.shape[1], rgba.shape[0]) != out_size:
            rgba = cv2.resize(rgba, out_size, interpolation=cv2.INTER_AREA)
        a = rgba[..., 3].astype(np.float32) * (1.0 / 255.0)
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        fringe = (a > 0.0) & (a < 1.0)
        bgr[fringe] = np.clip(bgr[fringe] / a[fringe][:, None], 0, 255).astype(np.uint8)
        return bgr, a

    def nose_point(self, st):
        n = NOSE_TIP.copy()
        if st.get("mouth", 0.0) >= self.mouth_open:
            lift = 1.0 - SMILE_LIFT_CUT * max(st.get("corners", 0.0), 0.0)
            n = HINGE + _rot_x(n - HINGE, -UP_ANG * st["mouth"] * lift)
        n = _rot_y(_rot_x(n, st["pitch"]), st["yaw"])
        k = F_HEAD / (F_HEAD - n[2])
        return np.array(((0.5 + n[0] * k) * self.S, (0.40 - n[1] * k) * self.S + self.padt), np.float32)

    def head(self, st):
        ss, S = self.ss, self.S
        w, h = int(S * ss), int(self.out_h * ss)
        extra = (F_HEAD, 0.0, S * ss, 0.5 * w, (0.40 * S + self.padt) * ss, 0.85)
        rgba = self._draw(w, h, self._params(st, 0.0, extra, h), self.head_vbuf, self.head_count, draw_strands=True)
        bgr, a = self._unpremultiply(rgba, (S, self.out_h))
        return bgr, a, self.nose_point(st)

    def body(self, yaw, body_size, neck, roll=0.0, pitch=0.0):
        u = BODY_UNIT
        w = int(math.ceil(BODY_W * u / 64.0)) * 64
        h = int((BODY_TOP + BODY_BOT) * u)
        ox, oy = w // 2, int(BODY_TOP * u)
        hu = 0.55 * body_size
        f = F_HEAD / hu
        st = {"yaw": yaw, "pitch": pitch, "neck_roll": roll}
        extra = (f, 0.0, u, ox, oy, 3.6)
        rgba = self._draw(w, h, self._params(st, 1.0, extra, h), self.body_vbuf, self.body_count, draw_strands=False)
        bgr, a = self._unpremultiply(rgba, (w, h))
        return bgr, a, ox, oy
