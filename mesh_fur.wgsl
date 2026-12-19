// Real-time 3D puppet mesh renderer: instanced 16-shell extruded fleece fur + depth-tested
// solid props (matte felt eyes, sleek acetate glasses, velvet mouth plate, felt tongue, buttons).

struct Params { v: array<vec4f, 16> };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var fur_tex: texture_2d<f32>;
@group(0) @binding(2) var fur_samp: sampler;

const HINGE = vec3f(0.0, -0.145, -0.04);
const UP_ANG = 0.30;
const JAW_ANG = 0.18;
const SMILE_LIFT_CUT = 0.45;
const SMILE_JAW = 1.2;
const EYE_C = vec3f(0.072, 0.068, 0.180);
const SHELL_COUNT = 16.0;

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

fn sampleFurTri(q: vec3f, n: vec3f, scale: f32) -> vec4f {
    let an = abs(n);
    let w = pow(an, vec3f(4.0));
    let wn = w / max(w.x + w.y + w.z, 1e-4);
    let sx = textureSampleLevel(fur_tex, fur_samp, q.zy * scale, 0.0);
    let sy = textureSampleLevel(fur_tex, fur_samp, q.xz * scale, 0.0);
    let sz = textureSampleLevel(fur_tex, fur_samp, q.xy * scale, 0.0);
    return sx * wn.x + sy * wn.y + sz * wn.z;
}

struct Vin {
    @location(0) pos: vec3f,
    @location(1) nor: vec3f,
    @location(2) col: vec3f,
    @location(3) grp: f32,
    @location(4) mat: f32,
    @location(5) fsc: f32,
};

struct Vout {
    @builtin(position) clip: vec4f,
    @location(0) lpos: vec3f,
    @location(1) wpos: vec3f,
    @location(2) lnor: vec3f,
    @location(3) wnor: vec3f,
    @location(4) col: vec3f,
    @location(5) mat: f32,
    @location(6) fsc: f32,
    @location(7) layer: f32,
};

@vertex
fn vs(in: Vin, @builtin(instance_index) inst: u32) -> Vout {
    let yaw = P.v[0].x;
    let pitch = P.v[0].y;
    let mouth = P.v[0].z;
    let lid = P.v[0].w;
    let brow_up = P.v[1].z;
    let brow_dn = P.v[1].w;
    let corners = P.v[2].x;
    let mode = P.v[2].w;
    let F = P.v[7].z;
    let ppu = P.v[8].x;
    let ox = P.v[8].y;
    let oy = P.v[8].z;
    let tw = 2.0 * ox;
    let th = max(P.v[10].y, 1.0);
    let layer_t = f32(inst) / (SHELL_COUNT - 1.0);

    var p = in.pos;
    var n = normalize(in.nor);

    // expression vertex animation (head mode only)
    if (mode < 0.5) {
        // 1. eyebrows: raise on brow_up, pull inner ends down firmly on brow_dn
        if (in.mat == 6.0) {
            let inner_w = 1.0 - smoothstep(0.025, 0.145, abs(p.x));
            p.y += 0.036 * brow_up - 0.038 * brow_dn * (0.30 + 0.70 * inner_w);
        }
        // 2. eyelids: rotate around eye center to track blink (1.0), rest (0.35), and wide (0.0)
        if (in.mat == 9.0) {
            let side = select(-1.0, 1.0, p.x > 0.0);
            let ec = vec3f(EYE_C.x * side, EYE_C.y, EYE_C.z);
            let lid_ang = (lid - 0.35) * 1.25;
            p = ec + rotX(p - ec, lid_ang);
            n = rotX(n, lid_ang);
        }
        // 3. smile / frown: smooth continuous x^2 parabola (matches original mouthDroop, zero pinching!)
        if (in.mat == 0.0 && p.z > 0.06) {
            let ax = abs(p.x);
            let u = min(ax / 0.125, 1.0);
            let env_x = 1.0 - smoothstep(0.125, 0.215, ax);
            let env_y = 1.0 - smoothstep(0.045, 0.145, abs(p.y + 0.145));
            let lift_gain = select(0.036, 0.060, corners > 0.0);
            p.y += corners * lift_gain * (u * u) * env_x * env_y;
            let sm = max(corners, 0.0);
            let cheek = smoothstep(0.05, 0.12, ax) * (1.0 - smoothstep(0.17, 0.24, ax))
                      * (1.0 - smoothstep(0.02, 0.09, abs(p.y + 0.05)));
            p.y += sm * 0.024 * cheek;
        }
    }

    // extrude plush fur shells along vertex normals (only for fleece skin, shirt, and fur brows)
    if (inst > 0u && in.fsc > 0.02) {
        let base_len = select(select(0.016, 0.048, in.mat == 1.0), 0.018, in.mat == 6.0);
        let len = base_len * in.fsc * layer_t;
        p += n * len;
        // subtle natural gravity droop on outer plush tips
        p.y -= len * 0.20 * layer_t;
    }

    // hinged mouth motion (head mode only)
    if (mode < 0.5 && mouth > 0.0) {
        let upA = UP_ANG * mouth * (1.0 - SMILE_LIFT_CUT * max(corners, 0.0));
        let jawA = JAW_ANG * mouth * (1.0 + SMILE_JAW * max(corners, 0.0));
        let ang = mix(-upA, jawA, in.grp);
        p = HINGE + rotX(p - HINGE, ang);
        n = rotX(n, ang);
    }

    // progressive foam neck bend in torso mode: anchored at collar (y<=0), follows relative head roll & pitch
    if (mode > 0.5 && in.grp > 0.5) {
        let bt = smoothstep(0.0, 0.85, p.y);
        let n_pitch = pitch * bt * 0.55;
        p = rotX(p, n_pitch);
        n = rotX(n, n_pitch);
        let n_roll = P.v[15].w * bt;
        let rc = cos(n_roll);
        let rs = sin(n_roll);
        p = vec3f(p.x * rc + p.y * rs, -p.x * rs + p.y * rc, p.z);
        n = vec3f(n.x * rc + n.y * rs, -n.x * rs + n.y * rc, n.z);
    }

    let pw = select(rotY(rotX(p, pitch), yaw), rotY(p, yaw), mode > 0.5);
    let nw = normalize(select(rotY(rotX(n, pitch), yaw), rotY(n, yaw), mode > 0.5));

    let k = F / max(F - pw.z, 0.2);
    let sx = ox + pw.x * k * ppu;
    let sy = oy - pw.y * k * ppu;
    let ndc = vec2f(sx / tw * 2.0 - 1.0, 1.0 - sy / th * 2.0);
    let dz = clamp((F - pw.z) / (F + 2.5), 0.0, 1.0);

    var o: Vout;
    o.clip = vec4f(ndc, dz, 1.0);
    o.lpos = in.pos;
    o.wpos = pw;
    o.lnor = in.nor;
    o.wnor = nw;
    o.col = in.col;
    o.mat = in.mat;
    o.fsc = in.fsc;
    o.layer = f32(inst);
    return o;
}

@fragment
fn fs(in: Vout) -> @location(0) vec4f {
    let is_shell = in.layer > 0.5;
    if (is_shell && in.fsc <= 0.02) {
        discard;
    }

    let layer_t = in.layer / (SHELL_COUNT - 1.0);
    let L = normalize(vec3f(P.v[14].w, 0.52, 0.78));
    let ltint = P.v[14].xyz;
    let atint = P.v[15].xyz;
    let v = vec3f(0.0, 0.0, 1.0);
    let n = normalize(in.wnor);
    let ndl_raw = dot(n, L);
    let ndv = max(dot(n, v), 0.0);

    var alb = in.col;
    var alpha = 1.0;

    // plush fleece / fur brows / eyelids shell-cutout sampling
    let is_fleece = (in.mat < 0.5 || in.mat == 1.0 || in.mat == 6.0 || in.mat == 9.0);
    if (is_fleece) {
        let scale = select(select(4.2, 1.9, in.mat == 1.0), 7.5, in.mat == 6.0);
        let samp = sampleFurTri(in.lpos, in.lnor, scale);
        let fiber_h = samp.x;
        let tip_b = mix(0.68, 1.30, samp.y);
        let curl_t = mix(0.88, 1.14, samp.z);
        if (is_shell) {
            if (fiber_h < layer_t * 0.94) {
                discard;
            }
            // soft feathered tip transparency on outer shells
            alpha = clamp((fiber_h - layer_t * 0.88) * 5.2, 0.0, 1.0) * mix(1.0, 0.80, layer_t);
            // gentle per-shell AO: plush bright fleece without muddy dark shadows!
            let shell_ao = mix(0.70, 1.16, pow(layer_t, 0.55));
            alb *= shell_ao * mix(0.86, 1.18, samp.y) * curl_t;
        } else {
            alb *= mix(0.84, 1.05, samp.x) * curl_t;
        }
    }

    // matte off-white eyes with solid dead-black felt pupils + gentle lid shadow
    if (in.mat == 4.0) {
        let side = select(-1.0, 1.0, in.lpos.x > 0.0);
        let ec = vec3f(EYE_C.x * side, EYE_C.y, EYE_C.z);
        let dir = normalize(in.lpos - ec);
        let gaze = P.v[1].xy;
        let gz = normalize(vec3f(gaze.x * 0.72, -gaze.y * 0.58, 1.0));
        let k = dot(dir, gz);
        // subtle upper lid & inner socket contact shadow
        let lid_y = EYE_C.y + (0.35 - P.v[0].w) * 0.055;
        let lid_ao = smoothstep(lid_y + 0.024, lid_y - 0.008, in.lpos.y);
        let rim_ao = smoothstep(0.18, 0.80, dir.z);
        alb *= mix(0.72, 1.0, rim_ao) * mix(0.76, 1.0, lid_ao);
        // dead-black felt pupil (matte, authentic hand-puppet look!)
        alb = mix(alb, vec3f(0.014, 0.013, 0.015), smoothstep(0.915, 0.935, k));
        let diff = max((ndl_raw + 0.35) / 1.35, 0.0);
        // very soft tiny room reflection only (NOT a big glossy anime dot!)
        let glint = pow(max(dot(reflect(-L, n), v), 0.0), 42.0) * 0.16;
        let col = alb * (0.78 * diff * ltint + 0.36 * atint) + glint * ltint;
        return vec4f(pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
    }

    // satin acetate glasses
    if (in.mat == 5.0) {
        let diff = max((ndl_raw + 0.25) / 1.25, 0.0);
        let sp = pow(max(dot(reflect(-L, n), v), 0.0), 28.0) * 0.26;
        let fres = pow(1.0 - ndv, 3.8) * 0.14;
        let col = alb * (0.65 * diff * ltint + 0.38 * atint) + sp * ltint + fres * atint;
        return vec4f(pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
    }

    // shirt buttons
    if (in.mat == 7.0) {
        let diff = max((ndl_raw + 0.2) / 1.2, 0.0);
        let sp = pow(max(dot(reflect(-L, n), v), 0.0), 36.0) * 0.28;
        let col = alb * (0.75 * diff * ltint + 0.32 * atint) + sp * ltint;
        return vec4f(pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
    }

    // plush wrap diffuse + bright soft ambient fill (matches evenly lit office/studio rooms!)
    let wrap = 0.62;
    let diff = max((ndl_raw + wrap) / (1.0 + wrap), 0.0);
    let sky = 0.65 + 0.35 * n.y;
    var col = alb * (0.76 * diff * ltint + 0.48 * sky * atint + 0.10);

    // warm subsurface scattering across shadow terminator on plush skin fleece / eyelids
    if (in.mat < 0.5 || in.mat == 9.0) {
        let sss = pow(clamp(1.0 - abs(ndl_raw + 0.05), 0.0, 1.0), 2.6);
        col += alb * vec3f(0.18, 0.06, 0.02) * sss;
    }

    // bright fuzzy backlit rim glow on outer plush shells
    let rim = pow(1.0 - ndv, 2.2);
    let rim_gain = select(0.28, 0.44, is_shell);
    col += rim * rim_gain * (alb * 0.85 + vec3f(0.05)) * (0.65 * ltint + 0.35 * atint);

    let srgb = pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
    return vec4f(srgb * alpha, alpha);
}
