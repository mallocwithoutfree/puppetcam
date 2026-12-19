# puppetcam — handoff for Claude Code

Real-time felt-puppet webcam filter. Reads the physical webcam, tracks the face, erases the
person using a saved empty-room photo, renders an original 3-D felt puppet (head + torso) on the GPU,
and writes frames to the OBS Virtual Camera via `pyvirtualcam` for Teams/Zoom. macOS only (Metal).

```
puppetcam.py            # capture, tracking, erase, compositing, CLI (~590 lines)
puppet_gpu.py           # GpuPuppet: wgpu device, uniforms, render + readback, CPU nose projection
puppet.wgsl             # the puppet: raymarched signed-distance shapes + fleece shading
puppet_style.py         # auto-style: facial hair + hair/beard/brow colors from calibration frames
tests/render_check.py   # offline render regression harness (no camera needed; needs the GPU)
face_landmarker.task    # auto-downloaded on first run
selfie_multiclass_256x256.tflite # person segmenter, auto-downloaded on first run (16 MB)
empty_room.png          # created by pressing `b` in the preview
```

## Run

```bash
python puppetcam.py --preview            # live, with preview window + tuning keys
# new desk/room: the saved empty_room.png is detected as wrong within ~2 s and erase turns off;
# in --preview press b, step out of frame for 5 s to capture this room (the file is overwritten)
python tests/render_check.py             # offline checks; exit 0 = pass; PNG sheet in /tmp/puppetcam_check
```

Environment (pinned, verified working):

```bash
pip install mediapipe==1.2.0 pyvirtualcam==0.15.0 wgpu==0.32.0 opencv-python numpy
```

- `wgpu` 0.32.0 is a `py3-none` wheel (any CPython); it runs on Metal. Verified on an M2 Pro.

- Python 3.14 recommended. `pyvirtualcam` 0.15.0 wheels cover CPython 3.9–3.14 on macOS and Windows x64 only.
  On 3.15 it must be built from source (`git clone --recursive --branch v0.15.0 https://github.com/letmaik/pyvirtualcam`).
- `mediapipe` 1.2.0 wheels: macOS arm64, Windows x64/arm64, Linux x86_64 (manylinux). No Intel Mac.
- **Do not use `mp.solutions`** — removed in mediapipe ≥0.10.30. The code uses the Tasks API
  (`FaceLandmarker`, `ImageSegmenter`) with `RunningMode.VIDEO` and monotonic ms timestamps.
- OBS must be installed (provides the camera extension/driver); the OBS app need not run, and its own
  Virtual Camera must be stopped while puppetcam runs.
- Primary: Apple Silicon Mac. Windows x64 port written 2026-10-29 (owner chose the hybrid-segmentation
  option) but NOT yet executed on Windows: all deps have win_amd64 wheels (cp313/cp314); wgpu runs on
  DX12/Vulkan; capture uses CAP_DSHOW. The Windows mediapipe 1.2.0 build has GPU disabled (its DLL contains
  "GPU processing is disabled in build flags"; the macOS dylib has Metal code instead), hence `--seg-mode hybrid`.
- Linux x86_64 support written 2026-10-30: deps have manylinux wheels; wgpu runs on Vulkan; capture uses
  CAP_V4L2; vcam needs the v4l2loopback kernel module (`modprobe v4l2loopback`), and `main` catches the
  pyvirtualcam open error on Linux and prints that modprobe hint. `--seg-mode auto` is `gpu` only on
  `sys.platform == "darwin"`; Windows AND Linux default to `hybrid` because the Linux wheel's GPU delegate
  fails at EGL display creation off a desktop session (MediaPipe issue #5503). A Linux desktop with working
  EGL can force `--seg-mode gpu`. All platform logic keys on `sys.platform` (darwin/win32/linux).
- MediaPipe's Linux native lib (`tasks/c/libmediapipe.so`) dlopens `libEGL.so.1` + `libGLESv2.so.2` at
  Task-creation time even for CPU inference, so Linux needs `libegl1` + `libgles2` installed or it dies with
  `OSError: libEGL.so.1: cannot open shared object file` (desktops with GPU drivers already have them; a
  minimal/server/container install does not). Found 2026-10-30 testing in a clean amd64 podman container.
- Container-validated 2026-10-30 (amd64 podman, software Vulkan/lavapipe): deps install + import, `auto` ->
  `hybrid`, the hybrid CPU segmenter returns a correct (720,1280) mask, the CAP_V4L2 branch resolves,
  pyvirtualcam raises the expected RuntimeError (no loopback) that `main` handles, and wgpu gets a Vulkan
  adapter. NOT testable without real hardware: GPU render speed and the v4l2loopback vcam output path.

## Per-frame pipeline (`main`)

1. `Grabber` thread reads the camera and keeps only the newest frame (`--video` files are read in-line
   so benchmarks see every frame) → `mp.Image` (SRGB, contiguous); mediapipe timestamps = capture time.
2. `FaceLandmarker.detect_for_video` with `output_face_blendshapes=True`.
3. Empty-room capture timer (`b`, 5 s) runs before anything is drawn, so the plate is the raw frame.
4. `PersonSegmenter` is submitted before face tracking and overlaps it; person = max of the 5 person
   classes. `--seg-mode gpu` (macOS): multiclass model on MediaPipe's GPU delegate, SRGBA input.
   `hybrid` (Windows; auto fallback if GPU init fails): fast single-class `selfie_segmenter` on CPU every
   frame (~4 ms) max'ed with the multiclass mask refreshed on a second CPU thread (~124 ms, own graph
   instance); class maps for auto-style run the multiclass model synchronously on that frame. Measured on
   the Mac with `--seg-mode hybrid`: clip torso coverage mean 0.99 / min 0.98 (same as gpu), live 33.2–33.5 ms. The frame waits
   at most `SEG_WAIT` (10 ms) for its mask, else uses the previous one (job keeps running).
   `Eraser.apply`: quarter-res mask → dilate/feather → replace person pixels with `empty_room.png`,
   per-channel gain-matched to current exposure on clear background (person < 0.05).
   Mask polarity is auto-detected once against the face box.
   **Plate alignment**: about once a second, `Eraser.align` (own worker, ~90 ms) fits the as-captured
   `plate0` to the live view with ORB on clear background + RANSAC homography, and the fit is adopted
   only if it beats the current plate by ≥20 % and ≥3 levels (median |frame−plate| on clear background).
5. `measure()` → pose `(cx, cy, fh, roll, yaw, pitch, nose_x, nose_y)` and expression
   `(mouth, lid, gaze_x, gaze_y, brow_up, brow_down, corners)`; both EMA-smoothed (`Smooth`).
   First 30 detections = neutral yaw/pitch calibration (`c` to redo).
6. Head cache: `head_key` is a continuous state vector in step units (1°, 0.05 mouth/lid, 0.1 gaze/brow/
   corners); `gpu.head` re-runs only when any value moves ≥1 step from the last render (deadband, not
   rounding: rounding re-rendered 75–83 % of frames on jitter). The `GpuPuppet` is created on, and every
   render runs on, one `ThreadPoolExecutor(1)` worker; the loop keeps compositing the previous head until
   the new one lands (first head is awaited).
7. `head_matrix()` → affine M (scale `fh*scale/S`, roll, lift, then horizontal nose alignment).
8. Body: `gpu.body(yaw)` sprite (torso + neck in one 3-D render; torso turns `BODY_TURN`=0.35 of head yaw,
   re-rendered per 1.5° on the worker), rescaled to the face size, `blit`, then `cast_head_shadow`.
9. `composite()` warps/blends the head canvas inside its ROI only (`warp_roi`).
10. `vcam.send(frame)`; preview + keys.

## Auto-style (`puppet_style.py`)

- During calibration (first 30 detections, or `c`), near-frontal frames (|yaw|,|pitch| < 15° to the camera)
  are sampled: the segmenter job also returns its argmax class map, and the frame waits for its own result
  (else the slower class-map job always lands a frame late and never matches: 0/30 samples).
- Facial hair by **chroma**, not segmenter class (it labels a goatee "body-skin", brows "face-skin"): share of
  pixels with Lab chroma < 0.5 × forehead chroma per landmark region (lips cut out). Thresholds: mustache 0.2
  (shaved 0.02, mustache 0.33+), goatee 0.25 (0.39+), full beard 0.45 on the min of both jaw sides (0.12–0.21).
- Colors relative to the subject's skin lightness (exposure cancels) → felt names (`hair_name` tiers). Head hair
  = eroded hair-class median; beard = lit strands (p75) in detected regions only, minus clothes/background
  (beard color: lit strands, p90, no clothes filter: the segmenter labels a goatee "clothes"); goatee color also sampled below the chin (it hangs off the mesh).
- Not detected on purpose: skin tone (lighting swings it), head-hair coverage (owner chose a receding hairline).
- Saved to `puppet_style.json` (gitignored); later starts load it. Precedence in `look()`: defaults ← style ←
  explicit switches. No frontal frames → current look kept, hint printed. Owner's camera sits ~30° off-axis:
  face it during the first second (or press `c` in `--preview`).

## Coordinate systems — read before touching geometry

- Head output canvas is `OUT_H × S` (`S=512`) with `PADT` headroom on top and `PADB` below.
  `ANCHOR=(0.5,0.40)` (+`PADT` in output coords) is the point pinned to the real face center.
- Shader world frame: x right, **y up**, z toward the camera; 1 unit = S px (head) or `BODY_UNIT` px (body).
  Perspective camera at `(0,0,F)` looking −z (`F_HEAD=3.0`); the z=0 plane maps 1:1 onto the canvas, so the
  2-D placement code didn't change. Head pivots at the origin (= ANCHOR). World→local = `rotX(rotY(p,−yaw),−pitch)`;
  +yaw = nose toward image-right, +pitch = nose down.
- Head local landmarks: front face z≈0.20, nose tip z≈0.325, glasses z 0.285, eyes centered z 0.195 r 0.066,
  hinge `(0, −0.165, −0.06)`; top ≈ +0.34, chin ≈ −0.41, goatee tip ≈ −0.64.
- `fh` is the **3D** forehead(10)–chin(152) distance (landmark z is in x-scale units). Do not revert to the
  2D distance — it shrinks with pitch and made the neck/body stretch.
- Yaw = `atan2(dz, dx)` of cheek 234→454; pitch = `atan2(dz, dy)` of forehead→chin. MediaPipe z: smaller = closer.

## GPU puppet (`puppet.wgsl` + `puppet_gpu.py`)

One full-screen fragment pass per render; `mode` uniform picks head (`headMap`) or torso (`bodyMap`).
Render target rgba8 (premultiplied), read back, downsampled as uint8, then unpremultiplied on the fringe only.
Head renders at 1.5× supersampling (same look as 2× at output size; 2× starved the GPU segmenter); body at 1× (`BODY_UNIT`=300 px/unit, main rescales).

1. **Head shape** `headBase`: mix(ellipsoid, stuffed rounded box) by `--pez` (default 0.35, a stuffed bag;
   1 is still the Pez block), height by `--long`, a slight jaw width (0.04; 0.12 made chipmunk pouches).
   Stuffing is outward so it cannot eat the mouth-to-outline margin (`0.24 < jaw ~0.27`).
   `skull` is a lumpy stuffed bag (outward stuffing, a slight brow fold, small cheeks, a sewn-on nose tube);
   subtracts nostrils; raises a thin comb-over (`hairAmt`, by `--hairline`: default `receding` = high forehead,
   receded temples, hair on the crown; `widow` = forehead-top hairline rising over the temples with a
   0.07-deep, 0.075 half-width central peak; `straight`; `bald` = side/back fringe).
   Default hair colour is brown with salt-and-pepper mix in the scalp shader; default brows are brown.
   Scalp hair is shaded as combed-back strands (Kajiya-Kay sheen), not felt pile;
   `--female` / `--wizard-hat` long hair stays felt. `jowls` check: jaw/hinge silhouette < 1.02.
   `combover` check: crown hair share > 0.40, temple hair < 0.22. `pepper` check: crown hair chroma < 37.
   `brows` check: lightness < 120. `taper` / `silk` checks: hanging goatee narrows and is silver, not a felt pad.
2. **Upper parts** (ride the upper head, never cut): ping-pong eyes, felt lid shells (edge height from
   `lid`), brows, mustache (`--mustache` only), glasses (thin rings, bridge, temples), headphones (band, sliders, cups, pads).
   **Brows are sewn felt strips**, not hair locks: a kinked taper along `browInner`/`browMid`/`browOuter` (brow-up/down,
   `--vulcan` outer sweep, `--female` finer/arched). Shaded as fleece. **Lower parts**: goatee (chin-covering
   mass tapering to a silk point, not a felt sausage), tongue.
3. **Hinge** (`headMap`): closed mouth = one unsplit skull. Open: attached parts move rigidly with their
   half (upper rotated up `UP_ANG*mouth` 0.48, jaw down `JAW_ANG*mouth` 0.2 about `HINGE`), but the skull is
   ONE warped field: a point takes the upper or lower rotation by which side of the downturned hinge line
   `y = HINGE.y − mouthDroop()·x²` it is on, and the rotation fades to 0 toward the sides near the hinge
   (`smoothstep(0.04, mix(0.16, 0.24, pez), |x|)` × falloff `smoothstep(0.08, 0.30, |y−hinge|)`), so only the mouth opens, as a tapered lens. The y-falloff starts at 0.08 so hinge-row cuts get the full x-fade; starting at 0 left rotation on a round cheek and the cut punched through.
   Cut faces (palate, jaw floor) = mouth material; they form the cavity. A step limiter (|hq| + 0.003, only
   at/inside the skull) stops rays jumping the field discontinuity. Tongue sunk into the jaw floor.
   Mouth materials darken with depth toward the hinge.
   Diagnostics: `GpuPuppet.debug_view` 1 = false color per material, 2 = depth (red = t − (F − 0.5)),
   3 = material id (red/16; hits *and* halo, use ss=1 so ids don't average). Halo must encode ids:
   felt albedo (gray hair red ≈ 128) otherwise aliases as M_MOUTH.
4. **Fleece shading** `shade`: sRGB→linear albedo × fiber noise; bumped normal; wrap diffuse key with soft
   shadow (28-step SDF march), hemispheric fill × AO; grazing sheen instead of specular. Scalp hair (short cap,
   not a felt bob) skips the pile and uses combed-back strand noise plus Kajiya-Kay sheen. Only eyes, glasses,
   headphones and buttons get a mirror highlight. Closed mouth = stitched line along the hinge, bent by `corners`.
5. **Silhouette**: rays that miss but pass within `fuzz` of a felt surface get noisy partial alpha
   (fiber halo); hard props get none.
6. `GpuPuppet.nose_point` re-implements the hinge/rotation/projection in numpy to return the nose tip in
   output px. `HINGE`, `UP_ANG`, `NOSE`, `F_HEAD` must match the shader.

## Invariants — each one is a bug that already shipped once

| Rule | What broke without it |
|---|---|
| Closed mouth line XOR open hinge, single threshold `MOUTH_OPEN` (Python zeroes `mouth` below it) | Two mouths at small openings |
| Mouth corners must be closed (by the fading hinge; `holes` check) | Background visible through the corners of the open mouth when turned |
| No filler in the mouth gap; corners closed by the hinge rotation fading out; `mouth` check measures depth through the opening (0.212 vs 0.067 for the old pillow) | A sack bulged forward ("red pillow"); its offcut floated as a lump; flat web walls read as skin flaps |
| One warped skull, not two rotated halves unioned; rotation fully faded inside the outline (fade `mix(0.16, 0.24, pez)`; 0.24 < jaw ~0.27 on the block, earlier on a round bag); `outline` check (mouth ≥ 8 px from the near outline; screenshot version: 0) | Rigid split opened the sides: seam from mouth corner to outline + jaw notch; overlapping halves creased; a fade ending at 0.30 left a speck on the outline; a round default head (pez 0.35) put the mouth 2 px from the outline at fade 0.24. Debug-view-3 halo must encode ids (felt albedo red ≈ 128 aliased as M_MOUTH). |
| `--female` lips are a raised band carved into the skull along the mouth line, so the hinge cut parts them into an upper/lower lip; they ride the warp like the skin, never fill the gap (`female_mouth` check: cavity depth 0.208, same as male) | Lips drawn as separate geometry in the gap would reintroduce the "red pillow" / blocked-cavity bugs |
| `--female` long hair + lashes live in `upperParts` (ride the scalp, not the jaw); the hair is a pancake felt bob (flat crown, hanging sides), carved back off the frontal face so eyes/nose stay clear, then a flattened crown cap is unioned *after* the carve so looking up doesn't show a centre part (`female_crown` check: hair share > 0.85 on the crown strip at pitch −18; `female_bob` check: dome drop at \|x\|=0.20 < 0.040, jaw hair > 2000); new materials `M_LIP`=13, `M_LASH`=15 kept < 16 so debug-view-3 ids don't overflow | Hair in `lowerParts` would swing with the jaw; a face-covering curtain hides the eyes; the face carve alone cut a groove that read as a part; `M_LIP`=16 overflowed the id debug view (16·16 > 255); thin hanging curtains read as an old-woman wig; a 0.31-radius crown ellipsoid wrapped the whole upper head as a 'fro |
| `--wizard-hat` reuses `M_SHIRT`=11 in the head pass (head and body are separate renders, `g_mode`; no shirt in the head), so `albedo` branches `M_SHIRT` on `g_mode` (gray hat vs shirt color). `--vulcan` ears reuse `M_SKIN`; both hat and ears ride `upperParts` (never cut by the hinge) | A new material id would be 16 and overflow debug-view-3 (ids must stay < 16); a felt hat with a non-felt id (reusing M_PHONE/M_PAD) would get a plastic specular; geometry in `lowerParts` would swing with the jaw |
| `--wizard-hat` is a preset (CLI, overridable): the hat + `long_hair` + `long_beard` + full beard + mustache, grey by default. `long_beard` (`g_longbeard`=`v[11].w`) lives in `lowerParts` so it hangs from and swings with the jaw; the goatee block there was changed to `U(...)` (union), not overwrite, so a long beard and goatee coexist | A long beard in `upperParts` wouldn't swing with the jaw; the goatee's `r = vec2f(...)` overwrite erased a long beard set before it |
| `--wizard-hat` sits on the crown (cone from y≈0.32, plane-cut below the brim) so the forehead is skin; the front brim does not project past z≈0.14 (a visor once hid the forehead when looking up). `wizard_forehead` check: hat+hair share < 0.20 on the centre strip between brim and brows | A low wide cone wrapped the forehead in gray hat felt; long-hair crown sat on it as bangs |
| `--wizard-hat` carves long hair with an expanded hat (`max(hair, -hat+0.05)` and `max(hair, y-0.20)`); felt tufts sit at the temples under the brim. `wizard_temples` check: M_HAIR in the on-face temple band. `wizard_hat_hair` check: < 80 M_HAIR pixels where the hat-only render is M_SHIRT | Crown hair once poked through the brim; a z-cut shaved the temples bald from the front |
| `--wizard-hat` long beard is a thick felt triangle (slab flatten 1.15, tip radius 0.028, body ellipsoid) so it stays opaque looking up. `wizard_beard` check: < 80 holes in the lower beard strip at pitch −18 | A thin noisy slab punched a hole through the beard when the head looked up |
| `--vulcan` upswept brows via `g_vulcan` in `browOuter` (outer end of the felt strip rides higher); bowl fringe via `--hairline straight` set in Python plus a small `g_vulcan` drop in `hairAmt`; all gated so `g_vulcan`=0 is the default brow | Hard-coding the sweep would change every puppet's brows; a separate bowl hairline enum would duplicate `straight` |
| `--teeth` (`g_teeth`=`v[3].w`, a free lane in the skin slot) reuses `M_BUTTON`=12 for enamel (off-white, glossy, not felt; buttons are body-only, so no `g_mode` branch needed). The upper row is in `upperParts` (rides the palate) and the lower row in `lowerParts` (swings with the jaw); both recessed ~0.04 behind the lips so the closed solid skull hides the whole set | A new material id would be 16 and overflow debug-view-3 (ids must stay < 16); both rows in one part would not part when the mouth opens; teeth level with the lip front would poke through the closed mouth |
| Smile/frown (`corners` = 1.6·(smile − frown) blendshapes) bends the hinge curve itself: `mouthDroop()` = DROOP·(1 − 2.4·smile + 0.5·frown); smiling, upper lift ×(1 − 0.45) and jaw ×2.2 (open "D" grin), cheeks rise; `SMILE_LIFT_CUT` mirrored in `nose_point`; `smile` check (centreline ends: frown 50 / neutral 36 / smile −40 px) | Smile only bent the drawn closed-mouth line; open mouth identical at any expression |
| Closed mouth never splits the skull | Normal samples read the cut plane: thin line along the closed hinge |
| March out of steps while still inside the bound = hit, not miss | Rays skimming the lip edge ran out of 160 steps → partial-alpha see-through specks in the open mouth |
| Exposure: front-lit face ≈ albedo (key 0.88, fill 0.3); `felt` check counts clipped skin | Skin red channel clipped on 21k px: hot plastic look |
| Default jaw tapers (`jowls` check: silhouette at y=−0.27 / hinge y=−0.16 < 1.02) | Chipmunk pouches: a second bulge at the chin, wider than the mouth hinge |
| Receding hair is a comb-over (`combover` check: crown hair share > 0.40, temple hair < 0.22); default colour brown with salt-and-pepper mix (`pepper` check: crown chroma < 37) | Bald horseshoe (dome carve left only side hair) and a solid brown cap wrapping the forehead |
| Default brows are dark (`brows` check: mean lightness < 120) | Pale gray eraser-strips sat on the bag; the target likeness has heavy dark brows |
| Default goatee tapers to a silk point (`taper` tip/chin < 0.55, `silk` hanging lightness > 148) | A gray felt sausage hung off the chin |
| No specular on felt materials (`isFelt`); scalp hair is the exception (strand sheen, not a mirror blob) | Plastic look (owner's stated failure mode) |
| `nose_point` mirrors the shader's hinge/rotation/camera; `nose` check | Puppet slides sideways against the face |
| GPU device created on, and used only from, the render worker | (design rule: one thread owns the device) |
| Downsample premultiplied uint8, unpremultiply only `0<a<1` | 11.6 ms float conversion per head render |
| Body rigidly attached under head (`--body-follow 1`), neck length from 3D `fh`, clamp ±3 % | Stretchy neck when sitting up |
| `--neck` default 0.45 | Collar hidden behind the beard (head parked on the shoulders) |
| Neck length follows `--neck`: top = head centre + `NECK_PAST_CENTRE` (0.08 head units), capped by `BODY_TOP`; body re-renders when `--neck` changes; `neck` check | Fixed 1.0-unit neck stuck out above the head at `--neck 0.2` |
| Composite/shadow warps limited to ROI | 36 ms full-frame warps |
| Torso tilts `BODY_ROLL`=0.5 of head roll about the collar point (`roll_sprite`, 0.5° steps, cached); `roll` check | Shoulders stayed level while the head tilted (not relative) |
| Plate re-aligned to the live view; always warp `plate0`, never the warped plate | Camera tilted after `b`: erased silhouette showed a shifted room = semi-transparent "ghost" of the person |
| Adopt a new plate fit only on a real error improvement, not on "fit moved" | Static-camera fits scatter 1–7 px; swapping each in made the erased patch jiggle every second |
| Plate dropped (erase off until `b`) when no re-fit exists and the exposure-matched error stays > `PLATE_MISMATCH` (35) on 2 checks; first check at frame 5 | A plate from another desk would paste that room into the silhouette (matching plate ≈ 15, other room 54–100) |
| `use_aligned` refuses fits computed from a different `plate0` | A fit in flight during `b` would warp the old plate over the new one |
| Multiclass segmenter, not `selfie_segmenter` | Head turned → single-class model dropped the torso (16 % coverage on one live frame, <80 % on 4 % of clip frames) → real shirt strips around the puppet |
| Person = max of person classes, never 1 − background | 1 − background floors at 0.084 on empty room → zero "clear background" pixels → gain match and plate alignment silently stop |
| Never block on the segmenter beyond `SEG_WAIT` | GPU contention with the puppet renders spiked waits to 26 ms (frame p95 50 ms) |
| …except while style-sampling: wait for the frame's own class map | Late results never matched their landmarks: 0 style samples |
| Style sampled only from near-frontal frames | Turned 30°, the goatee region landed on neck shadow → light-gray goatee read "black" |

Add a check to `tests/render_check.py` for any new visual bug before fixing it.

## Performance

- M2 Pro, 1280×720, erase on (`--profile`, 2026-10-29): frame **33.3 ms = 30 fps cap**, main-thread work
  ≈ 23 ms: landmark 7.8, seg_wait 5.4–6.2 (p95 ~10), erase 5.1, body 2.3, composite 0.7, send 0.5.
  Frame p95 37–39 ms; 9–12 % of frames use the previous mask. GPU head ≈ 18–20 ms (1.5× SS), body ≈ 15–19 ms.
  The segmenter shares the GPU with the puppet: 10.7 ms alone, 17 ms with 1.5× head renders, 24.6 ms with 2×.
  Before the perf work: 80 ms/frame (13 fps) with the old 2-D renderer.
- Camera indices shift with what's attached; the OBS Virtual Camera has a number too. Never point
  `--cam` at it (feedback loop). Check with `system_profiler SPCameraDataType`.
- Blends are uint8 `cv2.blendLinear` (no float32 frame copies); `cast_head_shadow` buffers are window-sized
  and its wide blur runs at 1/4 res. Keep new per-frame work in that style.
- Benchmark: `python puppetcam.py --video clip.mp4 --profile --plate <png>` (a GIL build; a render process
  measured the same as the thread). Next wins: segmenter at lower input res; cheaper head shading
  (soft-shadow/AO step counts) if head update rate ever matters.
- Owner priority: **speed over features** (hand/arm tracking was evaluated and declined for this reason).

## CLI

| Switch | Default | Notes |
|---|---|---|
| `--skin` light/medium/tan/deep | medium | |
| `--hair`, `--beard`, `--brows` gray/salt/white/brown/black | auto (else brown / gray / brown) | override auto-style |
| `--no-beard`, `--full-beard`, `--mustache`, `--no-mustache` | auto | override detected facial hair |
| `--female` | off | preset: rounder head (`pez` 0.3 unless given), brown felt bob, eyelashes, lips, bust; softened face (smaller/narrower nose, finer arched brows, softer brow ridge, slimmer jaw, no jowls, shorter tapered chin — all gated on `g_female`); no glasses, no facial hair; headphones off. Each underlying switch still overridable |
| `--vulcan` | off | pointed ears + upswept brows + straight bowl hairline; headphones off (cups cover the ears). Independent flag, combinable with any look |
| `--wizard-hat` | off | full wizard preset: tall pointed grey felt hat + long grey hair + long grey beard + mustache; headphones and glasses off. Colour/facial-hair switches still override; combinable with any look |
| `--teeth` | off | upper + lower rows of teeth, revealed when the mouth opens, hidden behind the closed lips. Independent flag, combinable with any look |
| `--hairline` widow/straight/receding/bald | receding | not auto-detected (owner's choice); `--female`, `--vulcan` and `--wizard-hat` bump widow or receding to straight |
| `--forehead` | 0.0 | 0–1, moves the front hairline up and back; 0.35–0.5 keeps the widow's peak visible |
| `--style`, `--restyle`, `--no-auto-style` | `puppet_style.json` | style file; re-detect; ignore detection |
| `--no-glasses`, `--no-headphones`, `--no-body`, `--no-erase` | off | flags |
| `--shirt` blue/navy/red/green/plaid-gray | blue | plaid-gray is solid gray |
| `--lid` | 0.35 | 0–0.9 |
| `--scale` | 2.4 | head size vs face |
| `--pez` | 0.35 | 0 oval – 1 block; arg defaults to None → resolves to 0.35 (stuffed bag); `--female` and `--wizard-hat` round it to 0.3 unless given |
| `--long` | 1.0 | 0–1.2 |
| `--lift` | 0.15 | fraction of face height |
| `--body-size` | 0.85 | |
| `--shoulders` | 0.65 | 0.5–1.2 |
| `--neck` | 0.45 | collar below head center (0.2 tucks the head onto the collar; max ~0.62) |
| `--body-follow` | 1.0 | 1 = rigid |
| `--mouth-gain` | 2.2 | jawOpen multiplier |
| `--brow-gain` | 1.8 | |
| `--turn` | 1.0 | yaw/pitch gain |
| `--blink` | 0.45 | eyeBlink threshold |
| `--plate`, `--model`, `--seg-model` | beside script | paths; `--seg-model` defaults to the multiclass model (single-class models still work) |
| `--cam`, `--width`, `--height`, `--fps` | 0, 1280, 720, 30 | |
| `--seg-mode` auto/gpu/hybrid, `--fast-seg-model` | auto | hybrid = Windows/Linux CPU segmentation; auto = gpu on macOS only |
| `--list-cams` | off | probe indices 0–7 and exit (cross-platform; no device names) |
| `--video` | none | read a video file instead of the camera (benchmarks; not paced, every frame processed) |
| `--profile` | off | per-stage mean/p95 ms every 150 frames and on exit |
| `--preview` | off | keys: `w/s` lift, `=/-` scale, `i/k` neck, `b` plate, `c` calibrate, `q` quit |

## Backlog

- Roll gain / roll lock option (owner flagged head tilt as possibly exaggerated).
- `plaid-gray` should either become a real plaid texture or be renamed.
- Erase leaks seen live 2026-10-29 (after the alignment fix): real shirt at the frame edge where the
  segmenter misses it; faint outline on the frosted door glass where local brightness differs from the
  plate (global gain can't fix local lighting). Candidates: refresh plate pixels from clear background each
  frame; local (tiled) gain.
- Arms/hands via PoseLandmarker/HandLandmarker exist in mediapipe 1.2.0 — deferred for speed.
- MediaPipe GPU segmenter crash on macOS (seen 2026-11-02, ~10 min into a `--seg-mode gpu` live run):
  `F0000 gpu_buffer_storage_cv_pixel_buffer.cc:27 Check failed: !err Error creating pixel buffer: -6662`
  (CoreVideo `kCVReturnAllocationFailed`) inside `ImageToTensorMetalConverter::Convert` — the Metal
  CVPixelBuffer pool was exhausted during a sustained run (the segmenter and the wgpu puppet share the one
  Metal device). It is a native `abort()`, not catchable from Python. Workaround: `--seg-mode hybrid` (CPU
  segmentation, never touches the Metal pixel-buffer path; measured 30 fps on the M2 Pro, same torso
  coverage). Not yet root-caused (leak vs. transient pressure); owner chose the workaround over a code fix
  (2026-11-02). A fuller fix would default macOS to hybrid or downscale the segmenter input.

## Design guardrails

The puppet is an original design. Keep it that way: no recreations of specific named puppet characters
(including Sesame Street / Muppets characters) and no copies of specific branded product designs
(the headphones are deliberately generic). Generic practical-puppet mechanics and photorealistic
physical craft—Antron/wool fleece, Charlie sheen, foam stuffing, stitched seams, matte flocked mouth
plates, directional hair/beard fibers, woven cloth, softbox eye catchlights, backlit silhouette fuzz,
and live webcam lighting/grain matching—are encouraged and have no IP restriction.

## Owner conventions

- Lead with the answer; code blocks and exact CLI commands; moderate length.
- Every claim fact-based: measure (harness numbers, timings) rather than assert.
- Verify against the harness and a contact-sheet PNG before reporting a visual fix as done.
