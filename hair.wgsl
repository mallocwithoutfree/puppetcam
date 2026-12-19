// Wispy 3D tapered hair & goatee strands drawn over the raymarched head (alpha-blended,
// premultiplied RGBA matching puppet.wgsl's render target contract).

struct Params { v: array<vec4f, 16> };
@group(0) @binding(0) var<uniform> P: Params;

const HINGE = vec3f(0.0, -0.165, -0.06);
const UP_ANG = 0.30;
const JAW_ANG = 0.18;
const SMILE_LIFT_CUT = 0.45;
const SMILE_JAW = 1.2;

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

struct Vin {
    @location(0) pos: vec3f,
    @location(1) dir: vec3f,
    @location(2) col: vec3f,
    @location(3) wside: f32,
    @location(4) alpha: f32,
    @location(5) group: f32,
};

struct Vout {
    @builtin(position) clip: vec4f,
    @location(0) col: vec3f,
    @location(1) alpha: f32,
    @location(2) tdir: vec3f,
    @location(3) wpos: vec3f,
    @location(4) side: f32,
    @location(5) lpos: vec3f,
    @location(6) group: f32,
};

@vertex
fn vs(in: Vin) -> Vout {
    let yaw = P.v[0].x;
    let pitch = P.v[0].y;
    let mouth = P.v[0].z;
    let corners = P.v[2].x;
    let F = P.v[7].z;
    let ppu = P.v[8].x;
    let ox = P.v[8].y;
    let oy = P.v[8].z;
    // target size encoded in v[13].? — compute from origin: w = 2 * ox, h = canvas height
    // safer: pass exact target (w, h) in P.v[15].? no, compute NDC from viewport params passed in v[8]
    // Actually v[8].y = 0.5*w always, and for head h is stored when binding? Wait: better pass NDC directly
    // using the exact camera frustum!
    let upA = UP_ANG * mouth * (1.0 - SMILE_LIFT_CUT * max(corners, 0.0));
    let jawA = JAW_ANG * mouth * (1.0 + SMILE_JAW * max(corners, 0.0));

    var p = in.pos;
    var d = in.dir;
    if (mouth > 0.0) {
        let ang = select(-upA, jawA, in.group > 0.5);
        p = HINGE + rotX(p - HINGE, ang);
        d = rotX(d, ang);
    }
    let pw = rotY(rotX(p, pitch), yaw);
    let dw = normalize(rotY(rotX(d, pitch), yaw));

    // expand perpendicular to tangent in camera plane (mild perspective matching puppet.wgsl)
    let right_dir = normalize(vec3f(dw.y, -dw.x, 0.0) + vec3f(1e-5, 0.0, 0.0));
    let p_exp = pw + right_dir * in.wside;

    let k = F / max(F - p_exp.z, 0.2);
    let sx = ox + p_exp.x * k * ppu;
    let sy = oy - p_exp.y * k * ppu;
    // render target size packed in P.v[11] only for hair pass? No, w = 2.0 * ox; h = P.v[10].y (unused in head mode!)
    let tw = 2.0 * ox;
    let th = max(P.v[10].y, 1.0);
    let ndc = vec2f(sx / tw * 2.0 - 1.0, 1.0 - sy / th * 2.0);
    // depth in [0, 1] matching mesh_fur.wgsl so hardware depth test occludes strands accurately
    let dz = clamp((F - p_exp.z) / (F + 2.5), 0.0, 1.0);

    var o: Vout;
    o.clip = vec4f(ndc, dz, 1.0);
    o.col = in.col;
    o.alpha = in.alpha;
    o.tdir = dw;
    o.wpos = p_exp;
    o.side = sign(in.wside);
    o.lpos = in.pos;
    o.group = in.group;
    return o;
}

@fragment
fn fs(in: Vout) -> @location(0) vec4f {
    // soft feathered edge across each ribbon's width so strands look silky, never hard strips
    let edge = 1.0 - smoothstep(0.35, 1.0, abs(in.side));
    let a = clamp(in.alpha * edge, 0.0, 1.0);
    if (a < 0.01) {
        discard;
    }
    let L = normalize(vec3f(P.v[14].w, 0.55, 0.76));
    let v = vec3f(0.0, 0.0, 1.0);
    let T = normalize(in.tdir);
    let tl = dot(T, L);
    let tv = dot(T, v);
    let sinL = sqrt(max(1.0 - tl * tl, 0.0));
    let sinV = sqrt(max(1.0 - tv * tv, 0.0));
    let kk = pow(max(sinL * sinV - tl * tv, 0.0), 16.0);
    let ltint = P.v[14].xyz;
    let atint = P.v[15].xyz;
    // soft diffuse wrap around the cylinder of each fiber
    let lit = in.col * (0.72 * ltint + 0.34 * atint) + kk * 0.22 * ltint * (in.col * 0.6 + vec3f(0.28));
    let srgb = pow(clamp(lit, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
    return vec4f(srgb * a, a);
}
