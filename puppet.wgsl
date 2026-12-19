// puppetcam GPU puppet: raymarched signed-distance felt puppet (head or torso per draw).
//
// World frame: x right, y UP, z toward the camera, 1 unit = 1 head-canvas width (S px) for the
// head and 1 body unit (u px) for the torso. Perspective camera at (0, 0, F) looking down -z; the
// z = 0 plane maps 1:1 onto the output canvas, so 2-D placement code (head_matrix) is unchanged.
// Felt, not plastic: no specular on fabric, wrap diffuse, grazing sheen, fiber albedo/normal noise,
// AO, soft shadows, and a fuzzy fiber halo on the silhouette instead of a hard edge.

struct Params { v: array<vec4f, 16> };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var fleece_tex: texture_2d<f32>;
@group(0) @binding(2) var fleece_samp: sampler;

// mipmapped triplanar Antron-fleece sample (explicit LOD via px_w -> branch-safe, zero shimmer)
// returns: xy = tangent normal perturbation, z = micro-AO, w = subtle per-fiber albedo factor
fn sampleFleece(q: vec3f, n: vec3f, scale: f32, px_w: f32) -> vec4f {
    let lod = clamp(log2(max(px_w * scale * 512.0, 1.0)), 0.0, 6.0);
    let an = abs(n);
    let w = pow(an, vec3f(4.0));
    let wn = w / max(w.x + w.y + w.z, 1e-4);
    let sx = textureSampleLevel(fleece_tex, fleece_samp, q.zy * scale, lod);
    let sy = textureSampleLevel(fleece_tex, fleece_samp, q.xz * scale, lod);
    let sz = textureSampleLevel(fleece_tex, fleece_samp, q.xy * scale, lod);
    let t = sx * wn.x + sy * wn.y + sz * wn.z;
    // reconstruct world-space normal perturbation from the three axis projections
    let dx = (sx.x - 0.5) * 2.0;
    let dy = (sx.y - 0.5) * 2.0;
    let nbx = vec3f(0.0, dy, dx) * wn.x;
    let nby = vec3f((sy.x - 0.5) * 2.0, 0.0, (sy.y - 0.5) * 2.0) * wn.y;
    let nbz = vec3f((sz.x - 0.5) * 2.0, (sz.y - 0.5) * 2.0, 0.0) * wn.z;
    return vec4f(nbx + nby + nbz, t.z);
}

// returns (triplanar normal delta xyz, scalar micro-ao) plus writes albedo variation in separate call
fn sampleFleeceFull(q: vec3f, n: vec3f, scale: f32, px_w: f32) -> mat2x4<f32> {
    let lod = clamp(log2(max(px_w * scale * 512.0, 1.0)), 0.0, 6.0);
    let an = abs(n);
    let w = pow(an, vec3f(4.0));
    let wn = w / max(w.x + w.y + w.z, 1e-4);
    let sx = textureSampleLevel(fleece_tex, fleece_samp, q.zy * scale, lod);
    let sy = textureSampleLevel(fleece_tex, fleece_samp, q.xz * scale, lod);
    let sz = textureSampleLevel(fleece_tex, fleece_samp, q.xy * scale, lod);
    let nbx = vec3f(0.0, (sx.y - 0.5) * 2.0, (sx.x - 0.5) * 2.0) * wn.x;
    let nby = vec3f((sy.x - 0.5) * 2.0, 0.0, (sy.y - 0.5) * 2.0) * wn.y;
    let nbz = vec3f((sz.x - 0.5) * 2.0, (sz.y - 0.5) * 2.0, 0.0) * wn.z;
    let avg = sx * wn.x + sy * wn.y + sz * wn.z;
    return mat2x4<f32>(vec4f(nbx + nby + nbz, 0.0), vec4f(avg.z, avg.w, 0.0, 0.0));
}

// decoded parameters (set once per fragment in fs)
var<private> g_yaw: f32;
var<private> g_pitch: f32;
var<private> g_mouth: f32;      // 0 when below the MOUTH_OPEN threshold (closed line instead)
var<private> g_lid: f32;
var<private> g_gaze: vec2f;
var<private> g_brow: vec2f;     // (up, down)
var<private> g_corners: f32;
var<private> g_pez: f32;
var<private> g_long: f32;
var<private> g_mode: f32;       // 0 head, 1 body
var<private> g_beard: f32;
var<private> g_glasses: f32;
var<private> g_phones: f32;
var<private> g_shoulders: f32;
var<private> g_closed: f32;     // 1 when the mouth is a closed line
var<private> g_mustache: f32;
var<private> g_fullbeard: f32;
var<private> g_necktop: f32;    // body units above the collar
var<private> g_hairline: f32;   // 0 widow, 1 straight, 2 receding, 3 bald
var<private> g_forehead: f32;   // 0..1: front hairline moved back
var<private> g_female: f32;     // feminine shaping: narrower jaw, slimmer jowls, finer brows
var<private> g_longhair: f32;   // long face-framing hair (felt bob when female) + crown volume
var<private> g_lashes: f32;     // upper eyelashes
var<private> g_lips: f32;       // raised, tinted lips around the mouth line
var<private> g_lipcol: vec3f;   // lip albedo (linear)
var<private> g_bust: f32;       // chest shaping on the torso sprite
var<private> g_vulcan: f32;     // pointed ears + upswept brows (the bowl hairline is set in Python)
var<private> g_hat: f32;        // wizard hat: tall brimmed felt cone (reuses M_SHIRT in the head pass)
var<private> g_longbeard: f32;  // long flowing beard hanging below the chin (wizard preset)
var<private> g_teeth: f32;      // upper + lower rows of teeth (enamel, reuses M_BUTTON in the head pass)
var<private> g_ltint: vec3f;    // live room key-light tint (linear RGB)
var<private> g_atint: vec3f;    // live room ambient tint (linear RGB)
var<private> g_lx: f32;         // live room key-light x direction (-0.65..0.65)
var<private> g_plaid: f32;      // brushed flannel plaid pattern on the torso shirt

const M_SKIN = 0.0;
const M_HAIR = 1.0;
const M_BEARD = 2.0;
const M_EYE = 3.0;
const M_LID = 4.0;
const M_GLASS = 5.0;
const M_PHONE = 6.0;
const M_PAD = 7.0;
const M_MOUTH = 8.0;
const M_TONGUE = 9.0;
const M_BROW = 10.0;
const M_SHIRT = 11.0;
const M_BUTTON = 12.0;
const M_LIP = 13.0;
const M_NECK = 14.0;
const M_LASH = 15.0;

const HINGE = vec3f(0.0, -0.165, -0.06);
const UP_ANG = 0.48;
const JAW_ANG = 0.2;
const DROOP = 0.9;     // hinge line drop toward the mouth corners at rest (downturned mouth)
const SMILE_UP = 2.4;  // smile (corners = +1) turns the curve from DROOP to -1.4 * DROOP (upturned)
const FROWN_DOWN = 0.5; // frown (corners = -1) deepens it to 1.5 * DROOP
const SMILE_LIFT_CUT = 0.45; // smiling, the upper head lifts 45 % less (must match puppet_gpu.py)
const SMILE_JAW = 1.2;  // ...and the jaw drops 2.2x as far
const EYE_R = 0.066;
const EYE_C = vec3f(0.082, 0.07, 0.195);

// ------------------------------------------------------------------ helpers

fn rotX(p: vec3f, a: f32) -> vec3f {
    let c = cos(a);
    let s = sin(a);
    return vec3f(p.x, p.y * c - p.z * s, p.y * s + p.z * c);
}

fn rotY(p: vec3f, a: f32) -> vec3f {
    let c = cos(a);
    let s = sin(a);
    return vec3f(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
}

fn rotZ(p: vec3f, a: f32) -> vec3f {
    let c = cos(a);
    let s = sin(a);
    return vec3f(p.x * c - p.y * s, p.x * s + p.y * c, p.z);
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn sdSphere(p: vec3f, r: f32) -> f32 {
    return length(p) - r;
}

fn sdEllipsoid(p: vec3f, r: vec3f) -> f32 {
    let k0 = length(p / r);
    let k1 = length(p / (r * r));
    return k0 * (k0 - 1.0) / max(k1, 1e-6);
}

fn sdRoundBox(p: vec3f, b: vec3f, r: f32) -> f32 {
    let q = abs(p) - b + vec3f(r);
    return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

fn sdRoundRect(p: vec2f, b: vec2f, r: f32) -> f32 {
    let q = abs(p) - b + vec2f(r);
    return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn sdCapsule(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

// rounded cylinder along x: radius ra, half length hl, edge rounding rb
fn sdCylX(p: vec3f, ra: f32, hl: f32, rb: f32) -> f32 {
    let d = vec2f(length(p.yz) - ra + rb, abs(p.x) - hl + rb);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0))) - rb;
}

// capped cylinder along y between y0 and y1
fn sdCylY(p: vec3f, r: f32, y0: f32, y1: f32) -> f32 {
    let c = 0.5 * (y0 + y1);
    let h = 0.5 * (y1 - y0);
    let d = vec2f(length(p.xz) - r, abs(p.y - c) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}

fn U(a: vec2f, b: vec2f) -> vec2f {
    return select(b, a, a.x < b.x);
}

fn hash3(p: vec3f) -> f32 {
    let q = fract(p * 0.3183099 + vec3f(0.11, 0.17, 0.13)) * 17.0;
    return fract(q.x * q.y * q.z * (q.x + q.y + q.z));
}

fn vnoise(x: vec3f) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let w = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash3(i + vec3f(0.0, 0.0, 0.0)), hash3(i + vec3f(1.0, 0.0, 0.0)), w.x),
                   mix(hash3(i + vec3f(0.0, 1.0, 0.0)), hash3(i + vec3f(1.0, 1.0, 0.0)), w.x), w.y),
               mix(mix(hash3(i + vec3f(0.0, 0.0, 1.0)), hash3(i + vec3f(1.0, 0.0, 1.0)), w.x),
                   mix(hash3(i + vec3f(0.0, 1.0, 1.0)), hash3(i + vec3f(1.0, 1.0, 1.0)), w.x), w.y), w.z);
}

// ------------------------------------------------------------------ head (local frame, mouth closed)

// mouth line curvature: hinge line y = HINGE.y - mouthDroop() * x^2. Your smile/frown bends it, open or
// closed (it used to bend only the drawn closed-mouth line; the mouth itself stayed downturned)
fn smileUpper() -> f32 {
    return 1.0 - SMILE_LIFT_CUT * max(g_corners, 0.0);     // mirrored in puppet_gpu.nose_point
}

fn mouthDroop() -> f32 {
    return DROOP * (1.0 - SMILE_UP * max(g_corners, 0.0) + FROWN_DOWN * max(-g_corners, 0.0));
}

fn headBase(q: vec3f) -> f32 {
    let hy = (0.31 + 0.06 * g_long) * (1.0 - 0.09 * g_female);
    var c = q - vec3f(0.0, -0.03, 0.0);
    let t = clamp(-c.y / hy, -1.0, 1.0);
    c.x = c.x / (1.0 + 0.04 * (1.0 - 0.8 * g_female) * t);    // slight jaw width; 0.12 made chipmunk pouches
    // taper the whole width in a bit when female (a narrower, softer face, not a broad male skull)
    c.x = c.x / (1.0 - 0.06 * g_female);
    let e = sdEllipsoid(c, vec3f(0.25, hy, 0.21));
    // stuffed-bag rounding: even a "block" head is a sewn box of fleece, not a brick
    let b = sdRoundBox(c, vec3f(0.245, hy, 0.205), 0.14);
    return mix(e, b, g_pez) * 0.93;
}

// hair cap by --hairline (g_hairline): 0 widow's peak, 1 straight, 2 receding, 3 bald.
// All share the sides and back down to the nape (under the headphones); they differ at the front/top.
// Receding keeps hair on the crown (a comb-over); bald is the horseshoe fringe.
fn hairAmt(q: vec3f) -> f32 {
    let front = smoothstep(-0.02, 0.17, q.z);
    var front_hl = 0.0;
    if (g_hairline < 0.5) {
        // forehead top, rising slightly over the temples, dipping to a point in the middle
        front_hl = 0.255 + 0.5 * q.x * q.x - 0.07 * max(0.0, 1.0 - abs(q.x) / 0.075);
    } else if (g_hairline < 1.5) {
        // square-ish full front; a touch lower for the --vulcan bowl fringe
        front_hl = 0.245 - 1.1 * q.x * q.x - 0.03 * g_vulcan;
    } else if (g_hairline < 2.5) {
        // receding: high forehead, temples recede (M), then hair comes down the sides
        let ax = abs(q.x);
        front_hl = 0.26 + 0.09 * smoothstep(0.05, 0.12, ax) * (1.0 - smoothstep(0.14, 0.24, ax));
    } else {
        // bald: fringe around the sides; hairline sits lower at the temples
        front_hl = 0.26 - 1.4 * q.x * q.x;
    }
    // --forehead moves the front hairline up and back over the crown (bigger forehead)
    front_hl += 0.16 * g_forehead;
    var hair = smoothstep(-0.008, 0.008, q.y - mix(-0.14, front_hl, front));
    if (g_hairline > 2.5) {
        // bald: a horseshoe fringe round the sides and back, nothing on top
        hair *= 1.0 - smoothstep(0.08, 0.13, q.y);
    }
    return hair;
}

// stuffed felt bag: a lumpy fleece head with features sitting on it (brows, nose, hair), not a
// sculpted skull. Dome, a slight brow fold, cheeks, chin, a sewn-on nose, raised hair cap.
fn skull(q: vec3f) -> vec2f {
    var d = headBase(q);
    // stuffing: overstuffed bag, lumps push OUT (inward carve ate the mouth-to-outline margin)
    d -= 0.010 * max(vnoise(q * vec3f(5.2, 4.1, 5.2)) - 0.30, 0.0);
    // brow fold: a rise in the bag; a glabella furrow between the brows (milder when female)
    d = smin(d, sdEllipsoid(q - vec3f(0.0, 0.142, 0.168), vec3f(0.17, 0.038, 0.044) * vec3f(1.0, 1.0 - 0.5 * g_female, 1.0 - 0.45 * g_female)), 0.05);
    let furrow = (1.0 - smoothstep(0.010, 0.042, abs(q.x)))
               * smoothstep(0.105, 0.135, q.y) * (1.0 - smoothstep(0.175, 0.205, q.y))
               * smoothstep(0.12, 0.18, q.z) * (1.0 - 0.78 * g_female);
    d += 0.017 * furrow;
    // two gentle forehead worry creases above the brows (sculpted foam character)
    let fmask = (1.0 - smoothstep(0.06, 0.17, abs(q.x))) * smoothstep(0.10, 0.16, q.z) * (1.0 - g_female);
    let crease1 = smoothstep(0.184, 0.197, q.y) * (1.0 - smoothstep(0.204, 0.218, q.y));
    let crease2 = smoothstep(0.214, 0.226, q.y) * (1.0 - smoothstep(0.232, 0.246, q.y));
    d += (0.0085 * crease1 + 0.006 * crease2) * fmask;
    let ax = vec3f(abs(q.x), q.y, q.z);
    // cheeks: a smile pushes them up and out (apple cheeks); small, like stuffing, not nut-pouches
    let sm = max(g_corners, 0.0);
    d = smin(d, sdSphere(ax - vec3f(0.115 + 0.01 * sm - 0.012 * g_female, -0.08 + 0.035 * sm + 0.03 * g_female, 0.13 + 0.02 * sm), (0.055 + 0.012 * sm) * (1.0 - 0.14 * g_female)), 0.04);
    // chin: narrower, shorter and tapered when female (a soft chin, not a heavy male jaw)
    d = smin(d, sdEllipsoid(q - vec3f(0.0, -0.31 + 0.04 * g_female, 0.12), vec3f(0.11 * (1.0 - 0.4 * g_female), 0.08 * (1.0 - 0.15 * g_female), 0.09)), 0.05);
    // jowls: a little fabric beside the chin. Full-size pouches read as chipmunk cheeks; the outline
    // check still needs some width here so an open mouth at yaw 30° stays inside the cheek.
    let jw = 1.0 - 0.85 * g_female - 0.70 * g_hat;
    d = smin(d, sdEllipsoid(ax - vec3f(0.14 - 0.03 * g_female, -0.26, 0.10), vec3f(0.055, 0.07, 0.055) * vec3f(jw, 1.0 - 0.5 * g_female, jw)), 0.05);
    // nose: a sewn-on felt tube sitting on the bag; tip stays at z=0.325 (NOSE in puppet_gpu.py)
    let nr = 0.050 * (1.0 - 0.40 * g_female);
    d = smin(d, sdCapsule(q, vec3f(0.0, 0.015, 0.198), vec3f(0.0, -0.028, 0.325 - nr), nr), 0.016);
    d = max(d, -sdSphere(ax - vec3f(0.020, -0.055, 0.28), 0.011));
    let h = hairAmt(q) * (1.0 - g_hat * smoothstep(0.12, 0.20, q.y));
    if (h > 0.0) {
        // fuller swept-back comb-over with raised strand ridges (less flat cap)
        let strand = vnoise(q * vec3f(68.0, 18.0, 16.0));
        let ridge = vnoise(q * vec3f(145.0, 28.0, 22.0));
        let thick = mix(0.015, 0.011, smoothstep(0.04, 0.24, q.y))
                  * mix(1.0, 1.24, smoothstep(0.10, 0.20, abs(q.x)));
        d -= h * (thick + 0.0065 * strand + 0.003 * ridge);
    }
    let b = beardAmt(q);
    if (b > 0.0) {
        d -= b * (0.016 + 0.01 * vnoise(q * vec3f(80.0, 12.0, 80.0)));
    }
    let lp = lipAmt(q);
    if (lp > 0.0) {
        d -= lp * (0.010 + 0.004 * vnoise(q * vec3f(60.0, 60.0, 60.0)));
    }
    var mat = select(M_SKIN, M_BEARD, b > 0.5);
    mat = select(mat, M_HAIR, h > 0.5);
    mat = select(mat, M_LIP, lp > 0.5);
    return vec2f(d, mat);
}

// raised lip band hugging the mouth line, front of the face; cut by the mouth opening like the skull,
// so it parts into an upper and a lower lip when the mouth opens
fn lipAmt(q: vec3f) -> f32 {
    if (g_lips < 0.5) {
        return 0.0;
    }
    let line = HINGE.y - mouthDroop() * q.x * q.x;
    let band = 1.0 - smoothstep(0.0, 0.05, abs(q.y - line));
    let span = 1.0 - smoothstep(0.085, 0.115, abs(q.x));
    let front = smoothstep(0.1, 0.17, q.z);
    return band * span * front;
}

// full beard (auto-style or --full-beard): a raised fur shell over the lower face and jowls, leaving
// the upper lip to the separate mustache
fn beardAmt(q: vec3f) -> f32 {
    if (g_fullbeard < 0.5) {
        return 0.0;
    }
    let lower = 1.0 - smoothstep(-0.12, -0.09, q.y);
    let front = smoothstep(-0.06, 0.0, q.z);
    let lip = (1.0 - smoothstep(0.10, 0.13, abs(q.x))) * smoothstep(-0.185, -0.165, q.y);
    return lower * front * (1.0 - lip);
}

// brow line ends for the +x side (mirrored): brow-up raises it, brow-down pulls the inner end down
fn browInner() -> vec3f {
    // rest sits in a concerned frown (inner end lower); brow-up/down and --female still move it
    // female keeps the original z so looking-up brows do not fill the crown strip
    return vec3f(mix(0.022, 0.030, g_female),
                 0.145 + 0.03 * g_brow.x - 0.035 * g_brow.y + 0.041 * g_female,
                 mix(0.236, 0.232, g_female));
}

fn browMid() -> vec3f {
    // kink: inner third angles down, then the strip levels along the brow bone
    return vec3f(0.080, 0.166 + 0.03 * g_brow.x - 0.015 * g_brow.y + 0.036 * g_female + 0.030 * g_vulcan, 0.222);
}

fn browOuter() -> vec3f {
    // female: raised and arched (higher at the outer end); vulcan: outer tail swept up
    return vec3f(0.158, 0.168 + 0.03 * g_brow.x + 0.075 * g_vulcan + 0.048 * g_female, 0.188);
}

// tapered capsule: radius ra at a, rb at b
fn sdTaper(p: vec3f, a: vec3f, b: vec3f, ra: f32, rb: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - mix(ra, rb, h);
}

// sewn-on felt brow: a folded strip along the brow line (not hair locks).
// brow-up/down and --vulcan/--female move the ends via browInner/browOuter.
fn browFelt(ax: vec3f) -> f32 {
    let a = browInner();
    let m = browMid();
    let b = browOuter();
    let fw = 1.0 - 0.45 * g_female;
    var d: f32;
    if (g_female > 0.5) {
        // original single taper: a kinked male frown once filled the crown strip looking up
        d = sdTaper(ax, a, b, 0.016 * fw, 0.012 * fw);
        let a2 = a + vec3f(0.0, 0.010 * fw, -0.005);
        let b2 = b + vec3f(0.0, 0.007 * fw, -0.003);
        d = smin(d, sdTaper(ax, a2, b2, 0.011 * fw, 0.008 * fw), 0.008);
    } else {
        d = sdTaper(ax, a, m, 0.016, 0.014);
        d = smin(d, sdTaper(ax, m, b, 0.014, 0.010), 0.008);
        let a2 = a + vec3f(0.0, 0.007, -0.004);
        let m2 = m + vec3f(0.0, 0.005, -0.003);
        d = smin(d, sdTaper(ax, a2, m2, 0.010, 0.008), 0.006);
    }
    d -= 0.003 * vnoise(ax * vec3f(18.0, 70.0, 18.0));
    return d;
}

// long face-framing hair: volume down each side of the face plus crown/back, carved back off the
// frontal face so the eyes and nose stay clear. Rides the upper head.
// --female: a pancake felt bob (flat crown, hanging sides) — a 0.31-radius crown ellipsoid
// once wrapped the whole upper head as a 'fro. --wizard-hat: shorter, framing only to the jaw,
// plus felt tufts at the temples under the brim; the crown stays under the hat.
fn longHair(q: vec3f) -> f32 {
    let ax = vec3f(abs(q.x), q.y, q.z);
    var d: f32;
    if (g_female > 0.5) {
        // pancake bob: original side mass, flattened crown. A 0.31-radius sphere at y=0.10
        // once wrapped the whole upper head as a 'fro.
        let t = clamp((0.14 - ax.y) / 0.78, 0.0, 1.0);     // 0 at the temple .. 1 at the tail
        let cx = 0.205 - 0.03 * t;
        let halfw = mix(0.084, 0.054, t);
        d = sdRoundBox(ax - vec3f(cx, -0.14, 0.0), vec3f(halfw, 0.32, 0.14), 0.06);
        d = smin(d, sdEllipsoid(q - vec3f(0.0, 0.22, 0.00), vec3f(0.28, 0.13, 0.20)), 0.06);
        d = smin(d, sdEllipsoid(ax - vec3f(0.23, -0.10, 0.02), vec3f(0.10, 0.26, 0.14)), 0.08);
        d = max(d, -sdEllipsoid(q - vec3f(0.0, -0.05, 0.28), vec3f(0.255, 0.42, 0.18)));
        // wider, flatter crown cap AFTER the face carve so looking up doesn't show a centre part
        d = smin(d, sdEllipsoid(q - vec3f(0.0, 0.27, 0.10), vec3f(0.28, 0.105, 0.17)), 0.08);
    } else {
        let t = clamp((0.14 - ax.y) / 0.78, 0.0, 1.0);     // 0 at the temple .. 1 at the tail
        let cx = 0.22 - 0.03 * t;
        let halfw = mix(0.034 + 0.016 * g_hat, 0.014, t);
        let cyc = mix(-0.24, -0.10, g_hat);
        let cyh = mix(0.42, 0.28, g_hat);
        d = sdRoundBox(ax - vec3f(cx, cyc, 0.0), vec3f(halfw, cyh, 0.11), 0.03);
        let crh = mix(0.26, 0.14, g_hat);
        d = smin(d, sdEllipsoid(q - vec3f(0.0, mix(0.10, 0.02, g_hat), -0.03),
                                vec3f(0.26, crh, 0.26)), 0.1);
        // wizard: felt tufts at the temples, under the brim, not a curtain over the face
        var tuft = sdEllipsoid(ax - vec3f(0.19, 0.12, 0.08), vec3f(0.075, 0.085, 0.065));
        tuft = smin(tuft, sdEllipsoid(ax - vec3f(0.21, 0.00, 0.05), vec3f(0.07, 0.12, 0.07)), 0.05);
        d = smin(d, tuft + (1.0 - g_hat) * 1e3, 0.05);
        d = max(d, -sdEllipsoid(q - vec3f(0.0, -0.05, 0.28), vec3f(0.255, 0.42, 0.18)));
    }
    d -= 0.009 * vnoise(q * vec3f(55.0, 16.0, 55.0));
    return d;
}

// upper eyelashes: a short comb of fine tapered spikes along the top-front eye rim, up and outward
fn lashes(ax: vec3f) -> f32 {
    let bound = sdSphere(ax - (EYE_C + vec3f(0.0, 0.045, 0.03)), 0.085);
    if (bound > 0.02) {
        return bound;
    }
    var d = 1e3;
    for (var i = 0; i < 7; i++) {
        let f = f32(i) / 6.0;                              // inner .. outer along the lid
        let root = EYE_C + vec3f((f - 0.5) * 0.09, EYE_R * (0.42 + 0.18 * f), 0.034 + 0.012 * f);
        let dir = normalize(vec3f((f - 0.5) * 0.7, 0.45, 1.0));   // out and forward, a slight curl (not straight up)
        d = min(d, sdTaper(ax, root, root + dir * 0.022, 0.0042, 0.0006));
    }
    return d;
}

// --vulcan pointed ears: a flattened lobe on each side of the head swept to a sharp point up and back.
// ax = |x| local point; skin material, unioned so it merges with the head side
fn vulcanEars(ax: vec3f) -> f32 {
    var p = ax - vec3f(0.235, 0.0, -0.01);
    p.x *= 2.0;                                           // flatten against the skull
    var d = sdEllipsoid(p, vec3f(0.055, 0.082, 0.05));
    let tip = sdTaper(ax, vec3f(0.25, 0.04, -0.02), vec3f(0.285, 0.17, -0.06), 0.028, 0.002);
    return smin(d, tip, 0.03);
}

// --wizard-hat: a tall floppy felt hat perched on the crown. The brim sits above the brows so the
// forehead stays skin; a low wide cone once wrapped the face in gray (the "gray forehead"). Sides
// droop; the front stays up and does not project forward as a visor (looking up hid the forehead).
// The cone is plane-cut below the brim so sdTaper's base-sphere cannot wrap the face. Tip inside PADT.
// q = head local point; felt, reuses M_SHIRT (no shirt in the head pass)
fn wizardHat(q: vec3f) -> f32 {
    let R = 0.90;
    let bc = q - vec3f(0.0, 0.34 - R, 0.0);
    var brim = abs(length(bc) - R) - 0.018;
    brim = max(brim, length(vec2f(q.x, q.z / 0.70)) - 0.42);
    let front = smoothstep(-0.02, 0.14, q.z);
    brim = max(brim, mix(0.14, 0.26, front) - q.y);         // floor: 0.26 at front, 0.14 at back
    brim = max(brim, q.z - 0.14);                           // no visor past the brow depth
    var cone = sdTaper(q, vec3f(0.0, 0.32, -0.04), vec3f(0.04, 0.55, 0.04), 0.15, 0.018);
    cone = min(cone, sdTaper(q, vec3f(0.04, 0.55, 0.04), vec3f(0.09, 0.47, 0.20), 0.018, 0.0015));
    cone = max(cone, mix(0.22, 0.28, front) - q.y);          // no base-sphere wrapping the forehead
    var d = smin(brim, cone, 0.04);
    return d - 0.006 * vnoise(q * vec3f(45.0, 45.0, 45.0));
}

// one curved row of teeth: small rounded boxes repeated along x on a dental arch that curves back toward
// the corners. ymid = row centre, hy = half height. Recessed well behind the lips so a closed mouth hides
// the whole set; the opening reveals it. Enamel reuses M_BUTTON (off-white, glossy, not felt).
fn teethRow(p: vec3f, ymid: f32, hy: f32) -> f32 {
    let cell = 0.028;
    let lim = 3.0;                                       // 7 teeth across the front of the mouth
    let cx = clamp(round(p.x / cell), -lim, lim) * cell;
    let z0 = 0.155 - 0.9 * cx * cx;                      // teeth sit further back toward the corners
    return sdRoundBox(vec3f(p.x - cx, p.y - ymid, p.z - z0), vec3f(0.010, hy, 0.013), 0.003);
}

// parts that ride on the upper head (never cut by the hinge)
fn upperParts(q: vec3f) -> vec2f {
    let ax = vec3f(abs(q.x), q.y, q.z);
    // ping-pong eyes
    var r = vec2f(sdSphere(ax - EYE_C, EYE_R), M_EYE);
    if (g_teeth > 0.5) {
        r = U(r, vec2f(teethRow(q, -0.151, 0.015), M_BUTTON));   // upper row hangs from the palate
    }
    if (g_longhair > 0.5) {
        var h = longHair(q);
        if (g_hat > 0.5) {
            // under the hat: never through the brim. Temple tufts live below this plane.
            h = max(h, -wizardHat(q) + 0.05);
            h = max(h, q.y - 0.20);
        }
        r = U(r, vec2f(h, M_HAIR));
    }
    if (g_lashes > 0.5) {
        r = U(r, vec2f(lashes(ax), M_LASH));
    }
    if (g_vulcan > 0.5) {
        r = U(r, vec2f(vulcanEars(ax), M_SKIN));
    } else if (g_phones < 0.5 && g_longhair < 0.5) {
        // soft round sewn-on felt ears when headphones and long hair aren't covering the sides
        var ep = ax - vec3f(0.266, -0.028, -0.012);
        ep.x *= 1.65;
        let ear = smin(sdEllipsoid(ep, vec3f(0.058, 0.072, 0.048)),
                       sdSphere(ax - vec3f(0.272, -0.068, -0.010), 0.030), 0.02);
        r = U(r, vec2f(ear, M_SKIN));
    }
    if (g_hat > 0.5) {
        r = U(r, vec2f(wizardHat(q), M_SHIRT));       // felt; M_SHIRT is free in the head pass
    }
    // heavy upper lids: a felt shell over the top of each eye, edge height set by lid
    let edge = EYE_C.y + (1.0 - 2.0 * g_lid) * EYE_R;
    let shell = abs(sdSphere(ax - EYE_C, EYE_R + 0.004)) - 0.0035;
    r = U(r, vec2f(max(shell, edge - q.y), M_LID));
    r = U(r, vec2f(browFelt(ax), M_BROW));
    if (g_mustache > 0.5) {
        // mustache: two drooping lobes under the nose
        var mu = smin(sdCapsule(ax, vec3f(0.008, -0.122, 0.262), vec3f(0.112, -0.162, 0.205), 0.028),
                      sdSphere(ax - vec3f(0.0, -0.118, 0.255), 0.03), 0.02);
        mu -= 0.008 * vnoise(q * vec3f(90.0, 20.0, 90.0));
        r = U(r, vec2f(mu, M_BEARD));
    }
    if (g_glasses > 0.5) {
        let lc = ax - vec3f(0.086, 0.07, 0.285);
        let ring = abs(sdRoundRect(lc.xy, vec2f(0.070, 0.048), 0.008)) - 0.0045;
        let w = vec2f(ring, abs(lc.z) - 0.0045);
        var gl = min(max(w.x, w.y), 0.0) + length(max(w, vec2f(0.0)));
        gl = min(gl, sdCapsule(ax, vec3f(0.0, 0.088, 0.29), vec3f(0.02, 0.088, 0.287), 0.0045));
        gl = min(gl, sdCapsule(ax, vec3f(0.152, 0.082, 0.284), vec3f(0.262, 0.085, 0.04), 0.0042));
        r = U(r, vec2f(gl, M_GLASS));
    }
    if (g_phones > 0.5) {
        let c = q - vec3f(0.0, -0.03, -0.01);
        var band = sdRoundRect(vec2f(length(c.xy) - 0.305, c.z), vec2f(0.013, 0.036), 0.011);
        band = max(band, 0.07 - c.y);
        band = min(band, sdCapsule(ax, vec3f(0.297, 0.04, -0.01), vec3f(0.30, -0.02, -0.01), 0.015));
        let cup = sdCylX(ax - vec3f(0.30, -0.075, -0.005), 0.102, 0.042, 0.022);
        r = U(r, vec2f(min(band, cup), M_PHONE));
        r = U(r, vec2f(sdCylX(ax - vec3f(0.26, -0.075, -0.005), 0.09, 0.022, 0.018), M_PAD));
    }
    return r;
}

// long flowing beard hanging from the chin to a tapered point, below the mouth (the mustache covers the
// upper lip). Rides the jaw like the goatee, so it swings with the mouth
fn longBeard(q: vec3f) -> f32 {
    // an acute upside-down triangle: a flat top at the jaw (below the mouth) tapering straight to a single
    // long point. Not face-hugging (it does not climb the cheeks). Rides the jaw, so it swings with the mouth
    var p = q;
    p.z = (q.z - 0.13) * 1.15 + 0.13;                      // flatten front-to-back, keep enough thickness
    var d = sdTaper(p, vec3f(0.0, -0.2, 0.13), vec3f(0.0, -0.70, 0.11), 0.17, 0.028);
    d = max(d, q.y + 0.2);                                 // flat top at the jaw, below the mouth (no cap over the lip)
    d = smin(d, sdEllipsoid(q - vec3f(0.0, -0.42, 0.12), vec3f(0.10, 0.22, 0.08)), 0.06);
    return d - 0.006 * vnoise(q * vec3f(60.0, 8.0, 60.0));
}

fn lowerParts(q: vec3f) -> vec2f {
    var r = vec2f(1e3, M_BEARD);
    if (g_longbeard > 0.5) {
        r = vec2f(longBeard(q), M_BEARD);
    }
    if (g_beard > 0.5) {
        // chin mass, tapering to an organic wispy point; arched top avoids a flat ruler cut under the lip
        var gt = sdTaper(q, vec3f(0.0, -0.26, 0.16), vec3f(0.0, -0.58, 0.14), 0.108, 0.030);
        let top_arch = 0.222 + 0.9 * q.x * q.x;
        gt = max(gt, q.y + top_arch);
        gt = smin(gt, sdEllipsoid(q - vec3f(0.0, -0.36, 0.15), vec3f(0.072, 0.08, 0.048)), 0.04);
        gt = smin(gt, sdEllipsoid(q - vec3f(0.0, -0.28, 0.165), vec3f(0.118, 0.07, 0.058)), 0.045);
        let lock = vnoise(q * vec3f(52.0, 4.5, 52.0));
        let strand = vnoise(q * vec3f(110.0, 7.0, 95.0));
        gt -= 0.009 * strand + 0.005 * lock;
        r = U(r, vec2f(gt, M_BEARD));            // union (a long beard may already be set)
    }
    // tongue sunk into the jaw floor, well back from the lip (it read as a disk lolling out when seen
    // from below); hidden inside the head while closed
    r = U(r, vec2f(sdEllipsoid(q - vec3f(0.0, HINGE.y - 0.008, -0.005), vec3f(0.085, 0.03, 0.085)), M_TONGUE));
    if (g_teeth > 0.5) {
        r = U(r, vec2f(teethRow(q, -0.181, 0.015), M_BUTTON));   // lower row rides the jaw
    }
    return r;
}

fn headMap(pw: vec3f) -> vec2f {
    // world -> head local (inverse of yaw then pitch)
    let q = rotX(rotY(pw, -g_yaw), -g_pitch);
    if (g_mouth <= 0.0) {
        // closed: one solid skull. Splitting it at the hinge anyway put a thin line of wrong normals
        // along the seam (normal samples just inside the skin read the cut plane)
        return U(U(skull(q), upperParts(q)), lowerParts(q));
    }
    // upper part: rotated up about the hinge; jaw: rotated down. Attached parts (eyes, glasses,
    // headphones, beard) move rigidly with their half
    // smiling, the upper lip lifts less and the jaw drops more: flat top, deep U below
    let upA = UP_ANG * g_mouth * smileUpper();
    let jawA = JAW_ANG * g_mouth * (1.0 + SMILE_JAW * max(g_corners, 0.0));
    let qu = HINGE + rotX(q - HINGE, upA);
    let ql = HINGE + rotX(q - HINGE, -jawA);
    // the skull itself has a SOFT hinge: close to the hinge line, the rotation fades out toward the sides
    // of the head, so only the mouth opens. A rigid split opened the sides too: a dark seam running from
    // the mouth corner to the outline, and a notch where the jaw and upper outlines no longer met
    // fade must finish inside the outline. A block head (pez=1) has jaw ~0.27 so 0.24 is safe;
    // a stuffed bag (low pez) is narrower there, so the fade ends earlier.
    // y-falloff starts at 0.08 so rows on the hinge (the open mouth) get the full x-fade; starting
    // at 0 left ~10 % rotation on the round cheek and the cut punched through as a 3 px seam.
    let fade = mix(0.16, 0.24, g_pez);
    let side = smoothstep(0.04, fade, abs(q.x)) * (1.0 - smoothstep(0.08, 0.30, abs(q.y - HINGE.y)));
    let w = 1.0 - side;
    let qsu = HINGE + rotX(q - HINGE, upA * w);
    let qsl = HINGE + rotX(q - HINGE, -jawA * w);
    // ONE skull, warped: a point takes the upper or the lower rotation by which side of the (downturned)
    // hinge line it is on. Two separately rotated half-skulls overlapped wherever the rotation was
    // partial and met in a crease running from the mouth corner to the outline. Where the rotation is
    // zero (sides, near the hinge) both warps agree, so the surface is seamless; inside the mouth they
    // differ and the cut faces (palate, jaw floor) form the opening, which tapers to closed corners
    let droop = mouthDroop();
    let hq = q.y - (HINGE.y - droop * q.x * q.x);
    var qs = qsl;
    if (hq > 0.0) {
        qs = qsu;
    }
    let sk = skull(qs);
    let hs = qs.y - (HINGE.y - droop * qs.x * qs.x);       // hinge side in skull space
    let cut = select(hs, -hs, hq > 0.0);                   // > 0: crossed into the other half = gap
    var r = vec2f(max(sk.x, cut), select(sk.y, M_MOUTH, cut > sk.x));
    // the field jumps across the hinge line inside the mouth: never step across it blindly. Only inside
    // or at the skull (max with sk.x): applied in open air it read as a near miss and drew a halo "sheet"
    // sticking out of the head along the hinge line
    r.x = min(r.x, max(abs(hq) + 0.003, sk.x));
    r = U(r, upperParts(qu));
    r = U(r, lowerParts(ql));
    return r;
}

// ------------------------------------------------------------------ torso (body units, collar at origin)

fn bodyMap(pw: vec3f) -> vec2f {
    let p = rotY(pw, -g_yaw);
    let sh = g_shoulders / 0.8;
    let ax = vec3f(abs(p.x), p.y, p.z);
    var c = p;
    c.y += 0.24 * smoothstep(0.18, 1.05, ax.x);      // smooth sloping shoulders
    var d = sdRoundBox(c - vec3f(0.0, -1.32, -0.02), vec3f(0.92 * sh, 1.25, 0.30), 0.34);
    // rounded chest so the front isn't a flat slab (kept below the shoulder line)
    d = smin(d, sdEllipsoid(p - vec3f(0.0, -0.96, 0.0), vec3f(0.84 * sh, 0.82, 0.40)), 0.16);
    if (g_bust > 0.5) {
        d = smin(d, sdEllipsoid(ax - vec3f(0.28 * sh, -0.82, 0.26), vec3f(0.24, 0.20, 0.22)), 0.12);
    }
    // larger blend radius keeps the shoulder-to-sleeve transition rounded instead of lumpy
    d = smin(d, sdCapsule(ax, vec3f(0.80 * sh, -0.56, -0.02), vec3f(0.95 * sh, -2.6, 0.04), 0.22), 0.14);
    d = max(d, -sdCylY(p - vec3f(0.0, 0.0, 0.03), 0.2, -0.5, 1.0));    // neck opening
    var r = vec2f(d, M_SHIRT);
    // collar band standing up around the back of the neck
    let cb = p - vec3f(0.0, 0.0, 0.02);
    var band = sdRoundRect(vec2f(length(cb.xz) - 0.225, cb.y - 0.02), vec2f(0.024, 0.075), 0.016);
    band = max(band, cb.z - 0.1);
    r = U(r, vec2f(band, M_SHIRT));
    // collar points lying on the chest
    for (var s = -1.0; s <= 1.0; s += 2.0) {
        var f = p - vec3f(0.15 * s, -0.09, 0.27);
        f = rotX(rotZ(f, -0.6 * s), 0.45);
        r = U(r, vec2f(sdRoundBox(f, vec3f(0.15, 0.095, 0.014), 0.012), M_SHIRT));
    }
    // placket + buttons
    r = U(r, vec2f(sdRoundBox(p - vec3f(0.0, -0.4, 0.375), vec3f(0.06, 0.24, 0.014), 0.008), M_SHIRT));
    for (var i = 0; i < 3; i++) {
        let y = -0.26 - 0.15 * f32(i);
        r = U(r, vec2f(sdEllipsoid(p - vec3f(0.0, y, 0.392), vec3f(0.026, 0.026, 0.012)), M_BUTTON));
    }
    // neck, rising out of the collar to just past the head centre (set from --neck): a fixed length
    // stuck out above the head when the collar sat close under it
    r = U(r, vec2f(sdCylY(p - vec3f(0.0, 0.0, 0.03), 0.16, -0.4, g_necktop) - 0.01, M_NECK));
    return r;
}

fn map(p: vec3f) -> vec2f {
    if (g_mode < 0.5) {
        return headMap(p);
    }
    return bodyMap(p);
}

fn normalAt(p: vec3f) -> vec3f {
    let e = vec2f(1.0, -1.0) * 0.0012;
    return normalize(e.xyy * map(p + e.xyy).x + e.yyx * map(p + e.yyx).x +
                     e.yxy * map(p + e.yxy).x + e.xxx * map(p + e.xxx).x);
}

fn softShadow(ro: vec3f, rd: vec3f) -> f32 {
    var res = 1.0;
    var t = 0.006;
    for (var i = 0; i < 28; i++) {
        let h = map(ro + rd * t).x;
        res = min(res, 10.0 * h / t);
        t += clamp(h, 0.006, 0.06);
        if (res < 0.02 || t > 0.8) {
            break;
        }
    }
    return clamp(res, 0.0, 1.0);
}

fn ambientOcc(p: vec3f, n: vec3f) -> f32 {
    var occ = 0.0;
    var w = 1.0;
    for (var i = 1; i <= 5; i++) {
        let h = 0.012 * f32(i);
        occ += (h - map(p + n * h).x) * w;
        w *= 0.7;
    }
    return clamp(1.0 - 4.5 * occ, 0.0, 1.0);
}

fn srgb2lin(c: vec3f) -> vec3f {
    return pow(c, vec3f(2.2));
}

fn albedo(mat: f32) -> vec3f {
    if (mat == M_SKIN || mat == M_LID || mat == M_NECK) {
        return P.v[3].xyz;
    }
    if (mat == M_HAIR) {
        return P.v[4].xyz;
    }
    if (mat == M_BEARD) {
        return P.v[5].xyz;
    }
    if (mat == M_BROW) {
        return P.v[9].yzw;
    }
    if (mat == M_EYE) {
        return vec3f(0.85, 0.85, 0.83);
    }
    if (mat == M_GLASS) {
        return vec3f(0.035, 0.035, 0.04);
    }
    if (mat == M_PHONE) {
        return vec3f(0.03, 0.03, 0.033);
    }
    if (mat == M_PAD) {
        return vec3f(0.05, 0.05, 0.055);
    }
    if (mat == M_MOUTH) {
        return vec3f(0.16, 0.012, 0.02);
    }
    if (mat == M_TONGUE) {
        return vec3f(0.62, 0.17, 0.2);
    }
    if (mat == M_BUTTON) {
        return vec3f(0.8, 0.8, 0.78);
    }
    if (mat == M_LIP) {
        return g_lipcol;
    }
    if (mat == M_LASH) {
        return vec3f(0.02, 0.02, 0.025);
    }
    // M_SHIRT: the shirt on the torso; reused for the gray felt wizard hat on the head (no shirt there)
    if (g_mode < 0.5) {
        return vec3f(0.30, 0.31, 0.34);              // gray felt hat
    }
    return P.v[6].xyz;                                // shirt
}

fn isFelt(mat: f32) -> bool {
    // matte fabric/flocked materials: includes the cloth mouth plate and felt tongue so they never
    // pick up plastic specular highlights; only eyes, glasses, headphones and buttons/enamel are glossy
    return !(mat == M_EYE || mat == M_GLASS || mat == M_PHONE || mat == M_BUTTON);
}

// branch-safe noise attenuation using analytical world-units-per-pixel at ray distance t
fn fadeNoise(freq: f32, px_w: f32) -> f32 {
    return 1.0 - smoothstep(0.24, 0.72, freq * px_w);
}

// Charlie sheen NDF (Estevez & Kulla 2017): realistic microfiber velvet / fleece grazing glow
fn charlieSheen(ndh: f32, ndl: f32, ndv: f32, rough: f32) -> f32 {
    let r = max(rough, 0.08);
    let invR = 1.0 / r;
    let sin2h = max(1.0 - ndh * ndh, 0.0);
    let ndf = (2.0 + invR) * pow(sin2h, invR * 0.5) * 0.15915494;
    let vis = 1.0 / (4.0 * max(ndl + ndv - ndl * ndv, 0.08));
    return ndf * vis;
}

// soft rectangular window / softbox catchlight reflection for eyeballs & satin glasses
fn windowCatchlight(r: vec3f, L: vec3f) -> f32 {
    let up = vec3f(0.0, 1.0, 0.0);
    let right = normalize(cross(up, L));
    let lup = cross(L, right);
    let dx = dot(r, right);
    let dy = dot(r, lup);
    let dz = dot(r, L);
    if (dz <= 0.15) {
        return 0.0;
    }
    let rx = abs(dx / dz);
    let ry = abs(dy / dz);
    let rect = (1.0 - smoothstep(0.06, 0.105, rx)) * (1.0 - smoothstep(0.075, 0.125, ry));
    // soft secondary room window reflection on the opposite side
    let sec = pow(max(dot(r, normalize(vec3f(-L.x, 0.35, 0.78))), 0.0), 18.0) * 0.24;
    return rect * 0.95 + sec;
}

// brushed flannel plaid pattern for --shirt plaid-gray
fn flannelPlaid(uv: vec2f, base: vec3f) -> vec3f {
    let gx = fract(uv.x * 3.8);
    let gy = fract(uv.y * 3.8);
    let bandX = smoothstep(0.0, 0.05, gx) * (1.0 - smoothstep(0.28, 0.34, gx));
    let bandY = smoothstep(0.0, 0.05, gy) * (1.0 - smoothstep(0.28, 0.34, gy));
    let thinX = 1.0 - smoothstep(0.015, 0.04, abs(gx - 0.62));
    let thinY = 1.0 - smoothstep(0.015, 0.04, abs(gy - 0.62));
    var c = base;
    c = mix(c, base * 0.56, 0.52 * bandX);
    c = mix(c, base * 0.56, 0.52 * bandY);
    c = mix(c, base * 1.32 + vec3f(0.03), 0.35 * max(thinX, thinY));
    return c;
}

fn shade(p: vec3f, rd: vec3f, mat: f32, t: f32) -> vec3f {
    var n = normalAt(p);
    let n_geom = n;
    let v = -rd;
    var q = p;                                        // pattern space rides with the object
    if (g_mode < 0.5) {
        q = rotX(rotY(p, -g_yaw), -g_pitch);
    } else {
        q = rotY(p, -g_yaw) * 0.6;
    }
    let px_w = t / max(P.v[8].x * P.v[7].z, 1.0);
    let aa_fine = fadeNoise(150.0, px_w);
    let aa_strand = fadeNoise(220.0, px_w);
    let aa_weave = fadeNoise(280.0, px_w);
    var alb = albedo(mat);
    let felt = isFelt(mat);
    let is_skin = (mat == M_SKIN || mat == M_LID || mat == M_NECK);
    let is_mouth = (mat == M_MOUTH || mat == M_TONGUE);
    let is_shirt = (mat == M_SHIRT && g_mode > 0.5);
    // scalp hair (short cap, not a felt bob): combed-back strands, not fleece pile
    let scalp = (mat == M_HAIR) && (g_longhair < 0.5);
    // default goatee: silky hanging strands, not a stuffed felt pad (wizard/full stay felt)
    let short_beard = (mat == M_BEARD) && (g_longbeard < 0.5) && (g_fullbeard < 0.5);
    // long felt hair / wizard beard / full beard: directional combed fibers instead of sandy pile
    let long_fiber = felt && !scalp && !short_beard && (mat == M_HAIR || mat == M_BEARD);

    if (is_skin) {
        // real mipmapped Antron fleece (tightly packed crisp fiber loops, NO cloudy cork mottle!)
        let fl = sampleFleeceFull(q, n_geom, 3.8, px_w);
        let micro_ao = mix(0.76, 1.08, fl[1].x);
        let fiber_var = mix(0.90, 1.12, fl[1].y);
        // tiny secondary fiber sheen sparkle at close range
        let fl2 = sampleFleeceFull(q + vec3f(0.37, 0.19, 0.53), n_geom, 7.6, px_w);
        alb *= micro_ao * fiber_var * mix(0.94, 1.07, fl2[1].x);
        n = normalize(n + 0.52 * fl[0].xyz + 0.22 * fl2[0].xyz);
        // subtle tailored stitch tuck flanking the nose bridge on the head
        if (mat == M_SKIN && g_mode < 0.5) {
            let seam_d = abs(abs(q.x) - 0.048);
            let seam_y = smoothstep(-0.045, -0.015, q.y) * (1.0 - smoothstep(0.025, 0.05, q.y));
            let seam_z = smoothstep(0.18, 0.24, q.z);
            let tuck = (1.0 - smoothstep(0.001, 0.005, seam_d)) * seam_y * seam_z;
            alb *= 1.0 - 0.12 * tuck;
        }
    } else if (is_shirt) {
        if (g_plaid > 0.5) {
            alb = flannelPlaid(q.xy, alb);
        }
        // plush brushed wool/fleece shirt: mipmapped fleece loops + subtle fine weave
        let fl = sampleFleeceFull(q, n_geom, 3.2, px_w);
        let wx = sin(q.x * 520.0 + q.y * 18.0) * 0.5 + 0.5;
        let wy = sin(q.y * 520.0 - q.x * 18.0) * 0.5 + 0.5;
        let weave = ((wx + wy - 1.0) * 0.028) * aa_weave;
        alb *= mix(0.84, 1.08, fl[1].x) * mix(0.94, 1.08, fl[1].y) * (1.0 + weave);
        // subtle drape folds across chest & side torso
        let fold = sin(q.x * 13.0 + vnoise(q * 5.0) * 2.4) * smoothstep(-0.9, -0.2, q.y);
        alb *= 1.0 + 0.05 * fold;
        let bn = (vec3f(wx - 0.5, wy - 0.5, 0.0) * 0.05) * aa_weave;
        n = normalize(n + 0.36 * fl[0].xyz + bn);
        // crisp dashed topstitching along the placket edges (shirt-local x ~= +/-0.052)
        let sp = rotY(p, -g_yaw);
        let pl_edge = (1.0 - smoothstep(0.002, 0.006, abs(abs(sp.x) - 0.050)))
                    * smoothstep(-0.62, -0.58, sp.y) * (1.0 - smoothstep(-0.18, -0.15, sp.y))
                    * smoothstep(0.35, 0.37, sp.z);
        let dash = smoothstep(0.35, 0.55, sin(sp.y * 190.0));
        alb = mix(alb, alb * 1.38 + vec3f(0.04), pl_edge * dash * 0.55);
    } else if (is_mouth) {
        // dark flocked velvet/felt mouth plate & felt tongue: fine matte fuzz only, no coarse bumps
        let fq = q * 160.0;
        let flock = (vnoise(fq) - 0.5) * aa_fine;
        alb *= 1.0 + 0.08 * flock;
        // subtle darkening deeper toward the hinge so the cavity recedes naturally
        alb *= mix(0.18, 1.0, smoothstep(HINGE.z, 0.21, q.z));
    } else if (long_fiber) {
        // directional combed locks for long felt hair / wizard hair & beard
        let clump = vnoise(q * vec3f(48.0, 8.0, 48.0));
        let strand = vnoise(q * vec3f(185.0, 18.0, 185.0));
        let fine = (vnoise(q * vec3f(300.0, 32.0, 300.0)) - 0.5) * aa_strand;
        alb *= 0.62 + 0.36 * clump + 0.28 * strand + 0.16 * fine;
        n = normalize(n + 0.24 * (strand - 0.5) * vec3f(1.0, 0.12, 0.45) * aa_fine
                        + 0.12 * (clump - 0.5) * vec3f(1.0, 0.18, 0.35));
    } else if (felt && !scalp && !short_beard) {
        // remaining felt props (hat, lips): soft pile + gentle normal bump
        let fq = q * 150.0;
        let pile = (vnoise(fq) - 0.5) * aa_fine;
        alb *= 0.92 + 0.16 * pile + 0.10 * vnoise(q * 34.0);
        let b = (vec3f(vnoise(fq + vec3f(7.1, 0.0, 0.0)), vnoise(fq + vec3f(0.0, 3.7, 0.0)),
                       vnoise(fq + vec3f(0.0, 0.0, 5.3))) - vec3f(0.5)) * aa_fine;
        n = normalize(n + 0.24 * b);
    }

    if (scalp) {
        let along = q.y * 0.45 + q.z * -0.88;
        let clump = vnoise(vec3f(q.x * 42.0, along * 8.0, q.z * 6.0));
        let strand = vnoise(vec3f(q.x * 105.0, along * 18.0, q.z * 10.0));
        let wisp = smoothstep(0.62, 0.84, vnoise(vec3f(q.x * 150.0, along * 14.0, q.z * 12.0)));
        let strand2 = (vnoise(vec3f(q.x * 210.0, along * 34.0, q.y * 12.0)) - 0.5) * aa_strand;
        alb *= 0.34 + 0.24 * clump + 0.56 * strand + 0.24 * strand2;
        // stronger salt-and-pepper: crisp silver strands swept through dark brown, heavier at temples
        let pepper = smoothstep(0.30, 0.70, vnoise(q * vec3f(16.0, 4.5, 16.0)));
        let temple = smoothstep(0.06, 0.15, abs(q.x));
        let rim = (1.0 - smoothstep(0.20, 0.30, q.y)) * smoothstep(0.04, 0.16, q.z);
        alb = mix(alb, alb * vec3f(0.52, 0.52, 0.55) + vec3f(0.26), 0.48 * pepper + 0.44 * temple + 0.14 * rim + 0.38 * wisp);
        n = normalize(n + (0.34 * (strand - 0.5) + 0.18 * (clump - 0.5)) * vec3f(1.0, 0.15, 0.22));
    }
    if (short_beard) {
        let clump = vnoise(vec3f(q.x * 52.0, q.y * 5.0, q.z * 9.0));
        let strand = vnoise(vec3f(q.x * 130.0, q.y * 10.0, q.z * 15.0));
        let strand2 = (vnoise(vec3f(q.x * 240.0, q.y * 24.0, q.z * 10.0)) - 0.5) * aa_strand;
        alb *= 0.48 + 0.24 * clump + 0.50 * strand + 0.24 * strand2;
        // silver mix with wispy highlight strands, lighter toward the tip
        let hang = smoothstep(-0.28, -0.55, q.y);
        let wisp = smoothstep(0.60, 0.85, strand);
        alb = mix(alb, alb * vec3f(0.92, 0.92, 0.96) + vec3f(0.14), 0.38 + 0.34 * hang + 0.16 * wisp);
        // subtle darkening in deep crevices between locks + gentle overhang shadow under the lower lip
        let lip_ao = smoothstep(-0.275, -0.225, q.y);
        alb *= mix(0.84, 1.06, clump) * mix(1.0, 0.72, lip_ao);
        n = normalize(n + (0.32 * (strand - 0.5) + 0.20 * (clump - 0.5)) * vec3f(0.12, 1.0, 0.10));
    }
    if (mat == M_BROW) {
        let bstroke = vnoise(q * vec3f(34.0, 96.0, 34.0));
        alb *= 0.68 + 0.44 * bstroke;
        n = normalize(n + 0.22 * (bstroke - 0.5) * vec3f(0.18, 1.0, 0.18) * aa_fine);
    }
    if (mat == M_PAD) {
        // soft padded leatherette micro-grain on ear cushions
        let lq = (vnoise(q * 210.0) - 0.5) * aa_strand;
        alb *= 1.0 + 0.10 * lq;
        n = normalize(n + 0.08 * lq * vec3f(1.0, 1.0, 0.5));
    }
    if (mat == M_BUTTON && g_mode > 0.5) {
        // tiny X-stitch sewing thread in the centre of each shirt button
        let sp = rotY(p, -g_yaw);
        var bmin = 1e3;
        for (var i = 0; i < 3; i++) {
            let y = -0.26 - 0.15 * f32(i);
            bmin = min(bmin, length(sp.xy - vec2f(0.0, y)));
        }
        let d1 = abs(sp.x - (sp.y + 0.26)) ;
        let d2 = abs(sp.x + (sp.y + 0.26)) ;
        let thread = (1.0 - smoothstep(0.004, 0.009, bmin)) * (1.0 - smoothstep(0.001, 0.004, min(d1, d2)));
        alb = mix(alb, alb * 0.42, thread * 0.7);
    }
    if (mat == M_EYE) {
        let side = select(-1.0, 1.0, q.x > 0.0);
        let qu = HINGE + rotX(q - HINGE, UP_ANG * g_mouth * smileUpper());
        let ec = vec3f(EYE_C.x * side, EYE_C.y, EYE_C.z);
        let dir = normalize(qu - ec);
        let gz = normalize(vec3f(g_gaze.x * 0.45, -g_gaze.y * 0.35, 1.0));
        let k = dot(dir, gz);
        // subtle warm-gray sclera edge shading + soft contact shadow right under the lid rim
        let rim_ao = smoothstep(0.25, 0.78, dir.z);
        let lid_edge = EYE_C.y + (1.0 - 2.0 * g_lid) * EYE_R;
        let under_lid = smoothstep(-0.002, 0.018, lid_edge - qu.y);
        alb *= mix(0.76, 1.0, rim_ao) * mix(1.0, 0.78, under_lid);
        // slightly softer anti-aliased edge on the felt/painted-on pupil disk
        alb = mix(alb, vec3f(0.012), smoothstep(0.933, 0.947, k));
    }
    if (mat == M_SKIN && g_closed > 0.5 && g_mode < 0.5) {
        // closed mouth: a softly tucked, puckered fleece seam + gentle shadow beneath the lower lip
        let line = HINGE.y - mouthDroop() * q.x * q.x;
        let dy = q.y - line;
        let span = (1.0 - smoothstep(0.105, 0.130, abs(q.x))) * smoothstep(0.12, 0.17, q.z);
        let lm = (1.0 - smoothstep(0.003, 0.0075, abs(dy))) * span;
        let tuck_sh = (1.0 - smoothstep(0.002, 0.022, abs(dy + 0.008))) * span;
        alb *= (1.0 - 0.85 * lm) * (1.0 - 0.18 * tuck_sh);
    }
    if (mat == M_LIP && g_closed > 0.5 && g_mode < 0.5) {
        // seam parting the upper and lower lip of a closed mouth
        let line = HINGE.y - mouthDroop() * q.x * q.x;
        let seam = (1.0 - smoothstep(0.004, 0.009, abs(q.y - line))) * (1.0 - smoothstep(0.09, 0.11, abs(q.x)));
        alb *= 1.0 - 0.58 * seam;
    }

    let L = normalize(vec3f(g_lx, 0.55, 0.76));
    let H = normalize(L + v);
    let ndl_raw = dot(n, L);
    let ndl = max(ndl_raw, 0.0);
    let ndv = max(dot(n, v), 0.0);
    let ndh = max(dot(n, H), 0.0);
    // fleece/foam scatters light softly around the terminator
    let wrap = select(0.30, 0.36, is_skin);
    let diff = max((ndl_raw + wrap) / (1.0 + wrap), 0.0);
    let sh = softShadow(p + n_geom * 0.004, L);
    let ao = ambientOcc(p, n_geom);
    let sky = 0.55 + 0.45 * n.y;
    // exposure: a front-lit face lands near its albedo (brighter clips skin red = "hot plastic")
    var col = alb * (0.86 * diff * mix(0.34, 1.0, sh) * g_ltint +
                     0.30 * ao * sky * g_atint + 0.05 * ao);

    // subtle subsurface warmth right across the shadow terminator of thick fleece/foam skin
    if (is_skin) {
        let sss = pow(clamp(1.0 - abs(ndl_raw + 0.08), 0.0, 1.0), 3.0) * smoothstep(-0.35, 0.2, ndl_raw);
        col += alb * vec3f(0.18, 0.06, 0.025) * sss * mix(0.4, 1.0, sh) * ao;
    }

    if (scalp) {
        // dual-lobe Kajiya-Kay sheen along the comb-back; slicked hair, not felt pile
        let T = normalize(vec3f(0.10 * sign(q.x), 0.50, -0.85));
        let tl = dot(T, L);
        let tv = dot(T, v);
        let sinL = sqrt(max(1.0 - tl * tl, 0.0));
        let sinV = sqrt(max(1.0 - tv * tv, 0.0));
        let kk1 = pow(max(sinL * sinV - tl * tv, 0.0), 26.0);
        let kk2 = pow(max(sinL * sinV - tl * tv, 0.0), 9.0);
        col += (0.09 * kk1 * mix(alb, vec3f(0.76, 0.74, 0.72), 0.35)
              + 0.04 * kk2 * alb) * sh;
    } else if (short_beard) {
        let T = normalize(vec3f(0.05 * sign(q.x), -0.95, 0.10));
        let tl = dot(T, L);
        let tv = dot(T, v);
        let sinL = sqrt(max(1.0 - tl * tl, 0.0));
        let sinV = sqrt(max(1.0 - tv * tv, 0.0));
        let kk1 = pow(max(sinL * sinV - tl * tv, 0.0), 20.0);
        let kk2 = pow(max(sinL * sinV - tl * tv, 0.0), 8.0);
        col += (0.08 * kk1 * mix(alb, vec3f(0.88, 0.88, 0.92), 0.32)
              + 0.03 * kk2 * alb) * sh;
        // hanging strands sit in the chin's shadow; extra fill keeps them silver, not felt-gray
        col += 0.18 * alb * ao;
    } else if (felt) {
        // Charlie microfiber velvet sheen + soft ambient grazing rim (no mirror highlight)
        let cs = charlieSheen(ndh, ndl, ndv, select(0.55, 0.62, is_mouth));
        let rim = pow(1.0 - ndv, 2.8);
        let sheen_amt = select(0.18, 0.10, is_mouth);
        let rim_amt = select(0.28, 0.12, is_mouth);
        col += (cs * sheen_amt * g_ltint * mix(0.35, 1.0, sh) + rim * rim_amt * g_atint)
             * (alb * 0.68 + vec3f(0.035)) * ao;
    } else if (mat == M_EYE) {
        // ping-pong / glossy acrylic eye: crisp softbox window catchlight + subtle fresnel
        let r = reflect(rd, n);
        let win = windowCatchlight(r, L);
        let fres = 0.04 + 0.30 * pow(1.0 - ndv, 4.0);
        col += (0.75 * win * mix(0.65, 1.0, sh) + fres * 0.14 * g_atint) * g_ltint;
    } else if (mat == M_GLASS) {
        // satin acetate glasses frame: softer broader highlight + subtle fresnel edge
        let r = reflect(rd, n);
        let win = windowCatchlight(r, L);
        let sp = pow(max(dot(r, L), 0.0), 22.0);
        let fres = pow(1.0 - ndv, 4.0);
        col += (0.16 * sp + 0.12 * win) * sh * g_ltint + 0.08 * fres * g_atint;
    } else {
        // headphones & buttons/enamel
        let sp = pow(max(dot(reflect(-L, n), v), 0.0), 34.0);
        col += 0.18 * sp * sh * g_ltint;
    }
    return col;
}

// ------------------------------------------------------------------ entry points

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
    g_yaw = P.v[0].x;
    g_pitch = P.v[0].y;
    g_mouth = P.v[0].z;
    g_lid = P.v[0].w;
    g_gaze = P.v[1].xy;
    g_brow = P.v[1].zw;
    g_corners = P.v[2].x;
    g_pez = P.v[2].y;
    g_long = P.v[2].z;
    g_mode = P.v[2].w;
    g_beard = P.v[4].w;
    g_glasses = P.v[5].w;
    g_phones = P.v[6].w;
    g_shoulders = P.v[7].x;
    g_mustache = P.v[9].x;
    g_fullbeard = P.v[10].x;
    g_necktop = P.v[10].y;
    g_hairline = P.v[10].z;
    g_forehead = P.v[10].w;
    g_female = P.v[12].x;
    g_longhair = P.v[12].y;
    g_lashes = P.v[12].z;
    g_lips = P.v[12].w;
    g_lipcol = P.v[13].xyz;
    g_bust = P.v[13].w;
    g_vulcan = P.v[11].y;
    g_hat = P.v[11].z;
    g_longbeard = P.v[11].w;
    g_teeth = P.v[3].w;
    g_ltint = P.v[14].xyz;
    g_lx = P.v[14].w;
    g_atint = P.v[15].xyz;
    g_plaid = P.v[15].w;
    g_closed = P.v[7].y;
    let F = P.v[7].z;
    let fuzz = P.v[7].w;
    // pixel -> z=0 plane: v[8] = (px per unit, origin x px, origin y px, bound radius)
    let ppu = P.v[8].x;
    let xy = vec2f((fc.x - P.v[8].y) / ppu, -(fc.y - P.v[8].z) / ppu);
    let ro = vec3f(0.0, 0.0, F);
    let rd = normalize(vec3f(xy, -F));
    // bounding sphere around the origin
    let br = P.v[8].w;
    let bb = dot(ro, rd);
    let disc = bb * bb - dot(ro, ro) + br * br;
    if (disc < 0.0) {
        return vec4f(0.0);
    }
    var t = max(-bb - sqrt(disc), 0.0);
    let tEnd = -bb + sqrt(disc);
    var minD = 1e9;
    var tMin = t;
    var hit = false;
    for (var i = 0; i < 160; i++) {
        let h = map(ro + rd * t).x;
        if (h < minD) {
            minD = h;
            tMin = t;
        }
        if (h < 0.0003) {
            hit = true;
            break;
        }
        t += h * 0.75;
        if (t > tEnd) {
            break;
        }
    }
    // out of steps while still inside the bounds = a ray creeping along a thin edge (the lip of the
    // open mouth at a grazing angle), not a miss; treating it as a miss made see-through specks
    if (!hit && t <= tEnd) {
        hit = true;
    }
    if (hit) {
        let p = ro + rd * t;
        if (P.v[11].x > 2.5) {
            // debug view 3: material id in red (decode: round(r / 16))
            return vec4f(map(p).y * 16.0 / 255.0, 0.0, 0.0, 1.0);
        }
        if (P.v[11].x > 1.5) {
            // debug view 2: depth, encoded as (t - (F - 0.5)) in red (decode: F - 0.5 + r/255)
            return vec4f(clamp(t - (F - 0.5), 0.0, 1.0), 0.0, 0.0, 1.0);
        }
        if (P.v[11].x > 0.5) {
            // debug view 1: flat false color per material id
            let m = map(p).y;
            let hue = fract(m * 0.137) * 6.0;
            let k = clamp(vec3f(abs(hue - 3.0) - 1.0, 2.0 - abs(hue - 2.0), 2.0 - abs(hue - 4.0)), vec3f(0.0), vec3f(1.0));
            return vec4f(k * (0.5 + 0.5 * dot(normalAt(p), normalize(vec3f(-0.35, 0.55, 0.76)))), 1.0);
        }
        let col = shade(p, rd, map(p).y, t);
        return vec4f(pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
    }
    // near miss: backlit fleece fibers standing off the surface make a soft, wispy halo
    if (minD < fuzz) {
        let p = ro + rd * tMin;
        let mat = map(p).y;
        if (!isFelt(mat) || mat == M_MOUTH || mat == M_TONGUE) {
            return vec4f(0.0);
        }
        let n = vnoise(p * 340.0) * 0.55 + vnoise(p * 125.0) * 0.45;
        let a = clamp(pow(1.0 - minD / fuzz, 1.35) * (0.45 + 0.95 * n), 0.0, 1.0);
        if (P.v[11].x > 2.5) {
            // debug view 3: ids on the halo too. Felt albedo (gray hair red ≈ 128) aliased as M_MOUTH.
            return vec4f(mat * 16.0 / 255.0 * a, 0.0, 0.0, a);
        }
        let col = shade(p, rd, mat, tMin) * 1.12 + g_atint * 0.04;
        return vec4f(pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)) * a, a);
    }
    return vec4f(0.0);
}
