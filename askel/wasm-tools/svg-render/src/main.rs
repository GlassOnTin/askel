//! Pure-Rust `W^X` `WASIp2` SVG-to-PPM-P6 Vector Renderer (`artifacts/svg-render.wasm`).
//!
//! Zero network imports, zero filesystem imports, zero external crates, zero `unsafe`:
//! - Accepts raw `<svg ...>...</svg>` (optionally prefixed with `# state: {...}` / `# fps: N`
//!   header lines, which are preserved verbatim in the `P6` output header), OR JSON
//!   `{"svg":"<svg...>","width"?:W,"height"?:H,"bg"?:"#...","state"?:{...},"fps"?:N}`, OR
//!   `invoke_wasm_tool`'s `{"input":"...","path":"...","content":"<svg...>"}` payload.
//! - Renders `<rect>` (including `rx`/`ry`), `<circle>`, `<ellipse>`, `<line>`, `<polyline>`,
//!   `<polygon>`, `<path>` (`M/m L/l H/h V/v C/c S/s Q/q T/t A/a Z/z`), `<text>` (crisp embedded
//!   ASCII vector stroke font with `text-anchor` and `dominant-baseline`), `<g>`, `<defs>` +
//!   `<linearGradient>`, inline `style="..."`, `viewBox`, and 2D affine transforms.
//! - Emits binary Netpbm `P6` (`W * H <= 307,200`, `<= 921.6 KiB` RGB) suitable for inline
//!   Kitty/Sixel terminal display, `/gfx` & `/ui` streams, `crucible:tools/compose` pipelines,
//!   and V48 `mmproj` visual self-attention.

use std::collections::HashMap;
use std::io::{self, Read, Write};

const MAX_PIXELS: usize = 360 * 240;
const DEFAULT_W: usize = 320;
const DEFAULT_H: usize = 200;
const MAX_SUBPATH_PTS: usize = 4096;

#[derive(Clone, Copy, Debug)]
struct Color {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

impl Color {
    const fn rgba(r: u8, g: u8, b: u8, a: f32) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a,
        }
    }

    const BLACK: Self = Self::rgba(0, 0, 0, 1.0);
    const TRANSPARENT: Self = Self::rgba(0, 0, 0, 0.0);

    fn with_alpha(mut self, mul: f32) -> Self {
        self.a = (self.a * mul).clamp(0.0, 1.0);
        self
    }
}

#[derive(Clone, Debug)]
struct GradStop {
    offset: f32,
    color: Color,
}

#[derive(Clone, Debug)]
struct LinearGradient {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    user_space: bool,
    stops: Vec<GradStop>,
}

impl LinearGradient {
    fn sample(&self, t: f32) -> Color {
        if self.stops.is_empty() {
            return Color::TRANSPARENT;
        }
        let tc = t.clamp(0.0, 1.0);
        if tc <= self.stops[0].offset {
            return self.stops[0].color;
        }
        for w in self.stops.windows(2) {
            if tc <= w[1].offset {
                let span = (w[1].offset - w[0].offset).max(1e-6);
                let f = ((tc - w[0].offset) / span).clamp(0.0, 1.0);
                let c0 = w[0].color;
                let c1 = w[1].color;
                return Color {
                    r: c0.r + (c1.r - c0.r) * f,
                    g: c0.g + (c1.g - c0.g) * f,
                    b: c0.b + (c1.b - c0.b) * f,
                    a: c0.a + (c1.a - c0.a) * f,
                };
            }
        }
        self.stops[self.stops.len() - 1].color
    }
}

#[derive(Clone, Debug)]
enum Paint {
    None,
    Solid(Color),
    Grad(String),
}

#[derive(Clone, Copy, Debug)]
struct Affine {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    f: f32,
}

impl Affine {
    const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            e: self.a * rhs.e + self.c * rhs.f + self.e,
            f: self.b * rhs.e + self.d * rhs.f + self.f,
        }
    }

    #[inline]
    fn apply(self, x: f32, y: f32) -> (f32, f32) {
        (self.a * x + self.c * y + self.e, self.b * x + self.d * y + self.f)
    }

    #[inline]
    fn avg_scale(self) -> f32 {
        let sx = (self.a * self.a + self.b * self.b).sqrt();
        let sy = (self.c * self.c + self.d * self.d).sqrt();
        0.5 * (sx + sy)
    }

    fn translate(tx: f32, ty: f32) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: tx,
            f: ty,
        }
    }

    fn scale(sx: f32, sy: f32) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            e: 0.0,
            f: 0.0,
        }
    }

    fn rotate(deg: f32) -> Self {
        let r = deg.to_radians();
        let (s, c) = r.sin_cos();
        Self {
            a: c,
            b: s,
            c: -s,
            d: c,
            e: 0.0,
            f: 0.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FillRule {
    NonZero,
    EvenOdd,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TextAnchor {
    Start,
    Middle,
    End,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Baseline {
    Alphabetic,
    Middle,
    Hanging,
}

#[derive(Clone, Debug)]
struct Style {
    fill: Paint,
    stroke: Paint,
    stroke_width: f32,
    opacity: f32,
    fill_opacity: f32,
    stroke_opacity: f32,
    fill_rule: FillRule,
    dasharray: Vec<f32>,
    font_size: f32,
    bold: bool,
    text_anchor: TextAnchor,
    baseline: Baseline,
    visible: bool,
    transform: Affine,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            fill: Paint::Solid(Color::BLACK),
            stroke: Paint::None,
            stroke_width: 1.0,
            opacity: 1.0,
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
            fill_rule: FillRule::NonZero,
            dasharray: Vec::new(),
            font_size: 14.0,
            bold: false,
            text_anchor: TextAnchor::Start,
            baseline: Baseline::Alphabetic,
            visible: true,
            transform: Affine::IDENTITY,
        }
    }
}

struct Canvas {
    w: usize,
    h: usize,
    buf: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize, bg: Color) -> Self {
        let r = (bg.r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let g = (bg.g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let b = (bg.b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let mut buf = vec![0u8; w * h * 3];
        for px in buf.chunks_exact_mut(3) {
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
        Self { w, h, buf }
    }

    #[inline]
    fn blend_rgb_u8(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8, a: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || a <= 1e-4 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 3;
        if a >= 0.999 {
            self.buf[idx] = r;
            self.buf[idx + 1] = g;
            self.buf[idx + 2] = b;
            return;
        }
        let inv = 1.0 - a;
        self.buf[idx] = (r as f32 * a + self.buf[idx] as f32 * inv + 0.5).min(255.0) as u8;
        self.buf[idx + 1] = (g as f32 * a + self.buf[idx + 1] as f32 * inv + 0.5).min(255.0) as u8;
        self.buf[idx + 2] = (b as f32 * a + self.buf[idx + 2] as f32 * inv + 0.5).min(255.0) as u8;
    }

    fn fill_axis_aligned_rect(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        paint: &Paint,
        grads: &HashMap<String, LinearGradient>,
        view_xf: Affine,
        alpha_mul: f32,
    ) {
        if matches!(paint, Paint::None) || alpha_mul <= 1e-4 {
            return;
        }
        let (min_x, max_x) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        let (min_y, max_y) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        let ix0 = (min_x.round() as i32).max(0) as usize;
        let ix1 = (max_x.round() as i32).min(self.w as i32).max(0) as usize;
        let iy0 = (min_y.round() as i32).max(0) as usize;
        let iy1 = (max_y.round() as i32).min(self.h as i32).max(0) as usize;
        if ix0 >= ix1 || iy0 >= iy1 {
            return;
        }
        match paint {
            Paint::None => {}
            Paint::Solid(c) => {
                let col = c.with_alpha(alpha_mul);
                let r = (col.r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let g = (col.g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let b = (col.b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                if col.a >= 0.999 {
                    for py in iy0..iy1 {
                        let row = &mut self.buf[(py * self.w + ix0) * 3..(py * self.w + ix1) * 3];
                        for px in row.chunks_exact_mut(3) {
                            px[0] = r;
                            px[1] = g;
                            px[2] = b;
                        }
                    }
                } else {
                    for py in iy0..iy1 {
                        for px in ix0..ix1 {
                            self.blend_rgb_u8(px as i32, py as i32, r, g, b, col.a);
                        }
                    }
                }
            }
            Paint::Grad(id) => {
                let Some(g) = grads.get(id) else { return };
                let (gx1, gy1, gx2, gy2) = if g.user_space {
                    let (p1x, p1y) = view_xf.apply(g.x1, g.y1);
                    let (p2x, p2y) = view_xf.apply(g.x2, g.y2);
                    (p1x, p1y, p2x, p2y)
                } else {
                    let bw = (max_x - min_x).max(1e-4);
                    let bh = (max_y - min_y).max(1e-4);
                    (
                        min_x + g.x1 * bw,
                        min_y + g.y1 * bh,
                        min_x + g.x2 * bw,
                        min_y + g.y2 * bh,
                    )
                };
                let dx = gx2 - gx1;
                let dy = gy2 - gy1;
                let denom = dx * dx + dy * dy;
                let inv_den = if denom <= 1e-6 { 0.0 } else { 1.0 / denom };
                let step_x = dx * inv_den;
                for py in iy0..iy1 {
                    let cy = py as f32 + 0.5;
                    let mut t = ((ix0 as f32 + 0.5 - gx1) * dx + (cy - gy1) * dy) * inv_den;
                    if step_x.abs() < 1e-6 {
                        // Pure vertical gradient: sample color once per scanline!
                        let col = g.sample(t).with_alpha(alpha_mul);
                        let r = (col.r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let gr = (col.g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let b = (col.b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        if col.a >= 0.999 {
                            let row = &mut self.buf[(py * self.w + ix0) * 3..(py * self.w + ix1) * 3];
                            for px in row.chunks_exact_mut(3) {
                                px[0] = r;
                                px[1] = gr;
                                px[2] = b;
                            }
                        } else {
                            for px in ix0..ix1 {
                                self.blend_rgb_u8(px as i32, py as i32, r, gr, b, col.a);
                            }
                        }
                    } else {
                        for px in ix0..ix1 {
                            let col = g.sample(t).with_alpha(alpha_mul);
                            self.blend(px as i32, py as i32, col, 1.0);
                            t += step_x;
                        }
                    }
                }
            }
        }
    }

    fn fill_circle_fast(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        paint: &Paint,
        grads: &HashMap<String, LinearGradient>,
        view_xf: Affine,
        alpha_mul: f32,
    ) {
        if matches!(paint, Paint::None) || alpha_mul <= 1e-4 || r <= 0.0 {
            return;
        }
        let r_out = r + 0.5;
        let r_in = (r - 0.5).max(0.0);
        let r_out2 = r_out * r_out;
        let r_in2 = r_in * r_in;
        let ix0 = ((cx - r_out).floor() as i32).max(0);
        let ix1 = ((cx + r_out).ceil() as i32).min(self.w as i32 - 1);
        let iy0 = ((cy - r_out).floor() as i32).max(0);
        let iy1 = ((cy + r_out).ceil() as i32).min(self.h as i32 - 1);
        if ix0 > ix1 || iy0 > iy1 {
            return;
        }
        let bbox = (cx - r, cy - r, cx + r, cy + r);
        let solid = match paint {
            Paint::Solid(c) => Some(c.with_alpha(alpha_mul)),
            _ => None,
        };
        let solid_rgb = solid.map(|c| {
            (
                (c.r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c.g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c.b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                c.a,
            )
        });
        let grad_info = match paint {
            Paint::Grad(id) => grads.get(id).map(|g| {
                let (gx1, gy1, gx2, gy2) = if g.user_space {
                    let (p1x, p1y) = view_xf.apply(g.x1, g.y1);
                    let (p2x, p2y) = view_xf.apply(g.x2, g.y2);
                    (p1x, p1y, p2x, p2y)
                } else {
                    let bw = (bbox.2 - bbox.0).max(1e-4);
                    let bh = (bbox.3 - bbox.1).max(1e-4);
                    (
                        bbox.0 + g.x1 * bw,
                        bbox.1 + g.y1 * bh,
                        bbox.0 + g.x2 * bw,
                        bbox.1 + g.y2 * bh,
                    )
                };
                let dx = gx2 - gx1;
                let dy = gy2 - gy1;
                let denom = dx * dx + dy * dy;
                let inv_den = if denom <= 1e-6 { 0.0 } else { 1.0 / denom };
                (g, gx1, gy1, dx, dy, inv_den)
            }),
            _ => None,
        };
        for py in iy0..=iy1 {
            let dy = py as f32 + 0.5 - cy;
            let dy2 = dy * dy;
            for px in ix0..=ix1 {
                let dx = px as f32 + 0.5 - cx;
                let d2 = dx * dx + dy2;
                if d2 >= r_out2 {
                    continue;
                }
                let cov = if d2 <= r_in2 {
                    1.0
                } else {
                    (r_out - d2.sqrt()).clamp(0.0, 1.0)
                };
                if let Some((sr, sg, sb, sa)) = solid_rgb {
                    self.blend_rgb_u8(px, py, sr, sg, sb, sa * cov);
                } else if let Some((g, gx1, gy1, gdx, gdy, inv_den)) = grad_info {
                    let t = ((px as f32 + 0.5 - gx1) * gdx + (py as f32 + 0.5 - gy1) * gdy) * inv_den;
                    let col = g.sample(t).with_alpha(alpha_mul);
                    self.blend(px, py, col, cov);
                }
            }
        }
    }

    #[inline]
    fn blend(&mut self, x: i32, y: i32, col: Color, cov: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let a = (col.a * cov).clamp(0.0, 1.0);
        if a <= 1e-4 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 3;
        if a >= 0.999 {
            self.buf[idx] = (col.r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            self.buf[idx + 1] = (col.g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            self.buf[idx + 2] = (col.b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            return;
        }
        let inv = 1.0 - a;
        let sr = col.r * 255.0;
        let sg = col.g * 255.0;
        let sb = col.b * 255.0;
        self.buf[idx] = (sr * a + self.buf[idx] as f32 * inv + 0.5).min(255.0) as u8;
        self.buf[idx + 1] = (sg * a + self.buf[idx + 1] as f32 * inv + 0.5).min(255.0) as u8;
        self.buf[idx + 2] = (sb * a + self.buf[idx + 2] as f32 * inv + 0.5).min(255.0) as u8;
    }

    fn resolve_paint_color(
        paint: &Paint,
        grads: &HashMap<String, LinearGradient>,
        x: f32,
        y: f32,
        bbox: (f32, f32, f32, f32),
        view_xf: Affine,
        alpha_mul: f32,
    ) -> Color {
        match paint {
            Paint::None => Color::TRANSPARENT,
            Paint::Solid(c) => c.with_alpha(alpha_mul),
            Paint::Grad(id) => {
                let Some(g) = grads.get(id) else {
                    return Color::TRANSPARENT;
                };
                let (gx1, gy1, gx2, gy2) = if g.user_space {
                    let (p1x, p1y) = view_xf.apply(g.x1, g.y1);
                    let (p2x, p2y) = view_xf.apply(g.x2, g.y2);
                    (p1x, p1y, p2x, p2y)
                } else {
                    let bw = (bbox.2 - bbox.0).max(1e-4);
                    let bh = (bbox.3 - bbox.1).max(1e-4);
                    (
                        bbox.0 + g.x1 * bw,
                        bbox.1 + g.y1 * bh,
                        bbox.0 + g.x2 * bw,
                        bbox.1 + g.y2 * bh,
                    )
                };
                let dx = gx2 - gx1;
                let dy = gy2 - gy1;
                let denom = dx * dx + dy * dy;
                let t = if denom <= 1e-6 {
                    0.0
                } else {
                    ((x - gx1) * dx + (y - gy1) * dy) / denom
                };
                g.sample(t).with_alpha(alpha_mul)
            }
        }
    }

    /// Scanline polygon fill with 2x vertical sub-scanline anti-aliasing.
    fn fill_subpaths(
        &mut self,
        subpaths: &[Vec<(f32, f32)>],
        paint: &Paint,
        grads: &HashMap<String, LinearGradient>,
        view_xf: Affine,
        alpha_mul: f32,
        rule: FillRule,
    ) {
        if matches!(paint, Paint::None) || alpha_mul <= 1e-4 {
            return;
        }
        // Fast path for a single 4-vertex axis-aligned rectangle (e.g. `<path d="M0 0H1024V1024H0Z"/>`)
        if subpaths.len() == 1 && subpaths[0].len() == 4 {
            let p = &subpaths[0];
            let eps = 1e-3;
            let is_aa = ((p[0].0 - p[1].0).abs() < eps && (p[1].1 - p[2].1).abs() < eps && (p[2].0 - p[3].0).abs() < eps && (p[3].1 - p[0].1).abs() < eps)
                || ((p[0].1 - p[1].1).abs() < eps && (p[1].0 - p[2].0).abs() < eps && (p[2].1 - p[3].1).abs() < eps && (p[3].0 - p[0].0).abs() < eps);
            if is_aa {
                let x0 = p[0].0.min(p[1].0).min(p[2].0).min(p[3].0);
                let x1 = p[0].0.max(p[1].0).max(p[2].0).max(p[3].0);
                let y0 = p[0].1.min(p[1].1).min(p[2].1).min(p[3].1);
                let y1 = p[0].1.max(p[1].1).max(p[2].1).max(p[3].1);
                self.fill_axis_aligned_rect(x0, y0, x1, y1, paint, grads, view_xf, alpha_mul);
                return;
            }
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut edges: Vec<(f32, f32, f32, f32, i32)> = Vec::new();
        for poly in subpaths {
            if poly.len() < 3 {
                continue;
            }
            for &(px, py) in poly {
                if px < min_x {
                    min_x = px;
                }
                if px > max_x {
                    max_x = px;
                }
                if py < min_y {
                    min_y = py;
                }
                if py > max_y {
                    max_y = py;
                }
            }
            let n = poly.len();
            for i in 0..n {
                let (x0, y0) = poly[i];
                let (x1, y1) = poly[(i + 1) % n];
                if (y0 - y1).abs() < 1e-5 {
                    continue;
                }
                if y0 < y1 {
                    edges.push((x0, y0, y1, (x1 - x0) / (y1 - y0), 1));
                } else {
                    edges.push((x1, y1, y0, (x0 - x1) / (y0 - y1), -1));
                }
            }
        }
        if edges.is_empty() || max_x < 0.0 || max_y < 0.0 || min_x >= self.w as f32 || min_y >= self.h as f32 {
            return;
        }
        let bbox = (min_x, min_y, max_x, max_y);
        let y_start = (min_y.floor() as i32).max(0);
        let y_end = (max_y.ceil() as i32).min(self.h as i32 - 1);
        let x_lo = (min_x.floor() as i32).max(0);
        let x_hi = (max_x.ceil() as i32).min(self.w as i32 - 1);
        if y_start > y_end || x_lo > x_hi {
            return;
        }
        let row_len = (x_hi - x_lo + 1) as usize;
        let mut hits: Vec<(f32, i32)> = Vec::with_capacity(32);
        let solid_fast = match paint {
            Paint::Solid(c) => Some(c.with_alpha(alpha_mul)),
            _ => None,
        };

        let solid_rgb_u8 = solid_fast.map(|sc| {
            (
                (sc.r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (sc.g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (sc.b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                sc.a,
            )
        });

        let is_large = edges.len() > 20 || (y_end - y_start + 1) as usize * row_len > 10_000;
        let use_fast_1x = is_large
            && (solid_rgb_u8.map(|(_, _, _, sa)| sa >= 0.999).unwrap_or(false)
                || matches!(paint, Paint::Grad(_)));
        if use_fast_1x {
            let w_i = self.w as i32;
            let solid_c = solid_rgb_u8.filter(|(_, _, _, sa)| *sa >= 0.999);
            let grad_info = match paint {
                Paint::Grad(id) => grads.get(id).map(|g| {
                    let (gx1, gy1, gx2, gy2) = if g.user_space {
                        let (p1x, p1y) = view_xf.apply(g.x1, g.y1);
                        let (p2x, p2y) = view_xf.apply(g.x2, g.y2);
                        (p1x, p1y, p2x, p2y)
                    } else {
                        let bw = (bbox.2 - bbox.0).max(1e-4);
                        let bh = (bbox.3 - bbox.1).max(1e-4);
                        (
                            bbox.0 + g.x1 * bw,
                            bbox.1 + g.y1 * bh,
                            bbox.0 + g.x2 * bw,
                            bbox.1 + g.y2 * bh,
                        )
                    };
                    let dx = gx2 - gx1;
                    let dy = gy2 - gy1;
                    let denom = dx * dx + dy * dy;
                    let inv_den = if denom <= 1e-6 { 0.0 } else { 1.0 / denom };
                    (g, gx1, gy1, dx, dy, inv_den)
                }),
                _ => None,
            };
            for py in y_start..=y_end {
                let sy = py as f32 + 0.5;
                hits.clear();
                for &(x0, y0, y1, dx_dy, dir) in &edges {
                    if sy >= y0 && sy < y1 {
                        hits.push((x0 + (sy - y0) * dx_dy, dir));
                    }
                }
                if hits.len() < 2 {
                    continue;
                }
                hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut draw_span = |mut x0: f32, mut x1: f32| {
                    if x1 < x0 {
                        std::mem::swap(&mut x0, &mut x1);
                    }
                    let ix0 = (x0.round() as i32).max(0).min(w_i) as usize;
                    let ix1 = (x1.round() as i32).max(0).min(w_i) as usize;
                    if ix0 >= ix1 {
                        return;
                    }
                    if let Some((sr, sg, sb, _)) = solid_c {
                        let row = &mut self.buf[(py as usize * self.w + ix0) * 3..(py as usize * self.w + ix1) * 3];
                        for px in row.chunks_exact_mut(3) {
                            px[0] = sr;
                            px[1] = sg;
                            px[2] = sb;
                        }
                    } else if let Some((g, gx1, gy1, gdx, gdy, inv_den)) = grad_info {
                        let step_x = gdx * inv_den;
                        let mut t = ((ix0 as f32 + 0.5 - gx1) * gdx + (sy - gy1) * gdy) * inv_den;
                        if step_x.abs() < 1e-6 {
                            let col = g.sample(t).with_alpha(alpha_mul);
                            let sr = (col.r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            let sg = (col.g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            let sb = (col.b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            if col.a >= 0.999 {
                                let row = &mut self.buf[(py as usize * self.w + ix0) * 3..(py as usize * self.w + ix1) * 3];
                                for px in row.chunks_exact_mut(3) {
                                    px[0] = sr;
                                    px[1] = sg;
                                    px[2] = sb;
                                }
                            } else {
                                for px in ix0..ix1 {
                                    self.blend_rgb_u8(px as i32, py, sr, sg, sb, col.a);
                                }
                            }
                        } else {
                            for px in ix0..ix1 {
                                let col = g.sample(t).with_alpha(alpha_mul);
                                self.blend(px as i32, py, col, 1.0);
                                t += step_x;
                            }
                        }
                    }
                };
                match rule {
                    FillRule::EvenOdd => {
                        let mut i = 0;
                        while i + 1 < hits.len() {
                            draw_span(hits[i].0, hits[i + 1].0);
                            i += 2;
                        }
                    }
                    FillRule::NonZero => {
                        let mut winding = 0i32;
                        let mut span_start = 0.0f32;
                        for &(hx, dir) in &hits {
                            let prev = winding;
                            winding += dir;
                            if prev == 0 && winding != 0 {
                                span_start = hx;
                            } else if prev != 0 && winding == 0 {
                                draw_span(span_start, hx);
                            }
                        }
                    }
                }
            }
            return;
        }

        let mut cov = vec![0.0f32; row_len];
        let sub_offsets = [0.25f32, 0.75f32];

        for py in y_start..=y_end {
            cov.fill(0.0);
            for &dy in &sub_offsets {
                let sy = py as f32 + dy;
                hits.clear();
                for &(x0, y0, y1, dx_dy, dir) in &edges {
                    if sy >= y0 && sy < y1 {
                        hits.push((x0 + (sy - y0) * dx_dy, dir));
                    }
                }
                if hits.len() < 2 {
                    continue;
                }
                hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                match rule {
                    FillRule::EvenOdd => {
                        let mut i = 0;
                        while i + 1 < hits.len() {
                            accumulate_span(&mut cov, x_lo, hits[i].0, hits[i + 1].0, 0.5);
                            i += 2;
                        }
                    }
                    FillRule::NonZero => {
                        let mut winding = 0i32;
                        let mut span_start = 0.0f32;
                        for &(hx, dir) in &hits {
                            let prev = winding;
                            winding += dir;
                            if prev == 0 && winding != 0 {
                                span_start = hx;
                            } else if prev != 0 && winding == 0 {
                                accumulate_span(&mut cov, x_lo, span_start, hx, 0.5);
                            }
                        }
                    }
                }
            }
            if let Some((sr, sg, sb, sa)) = solid_rgb_u8 {
                let row_base = (py as usize * self.w + x_lo as usize) * 3;
                if sa >= 0.999 {
                    for (i, &c) in cov.iter().enumerate() {
                        if c <= 1e-4 {
                            continue;
                        }
                        let idx = row_base + i * 3;
                        if c >= 0.999 {
                            self.buf[idx] = sr;
                            self.buf[idx + 1] = sg;
                            self.buf[idx + 2] = sb;
                        } else {
                            let inv = 1.0 - c;
                            self.buf[idx] = (sr as f32 * c + self.buf[idx] as f32 * inv + 0.5) as u8;
                            self.buf[idx + 1] = (sg as f32 * c + self.buf[idx + 1] as f32 * inv + 0.5) as u8;
                            self.buf[idx + 2] = (sb as f32 * c + self.buf[idx + 2] as f32 * inv + 0.5) as u8;
                        }
                    }
                } else {
                    for (i, &c) in cov.iter().enumerate() {
                        if c > 1e-4 {
                            self.blend_rgb_u8(x_lo + i as i32, py, sr, sg, sb, sa * c);
                        }
                    }
                }
            } else {
                for (i, &c) in cov.iter().enumerate() {
                    if c > 1e-4 {
                        let px = x_lo + i as i32;
                        let col = Self::resolve_paint_color(
                            paint,
                            grads,
                            px as f32 + 0.5,
                            py as f32 + 0.5,
                            bbox,
                            view_xf,
                            alpha_mul,
                        );
                        self.blend(px, py, col, c);
                    }
                }
            }
        }
    }

    fn stroke_polylines(
        &mut self,
        polylines: &[(Vec<(f32, f32)>, bool)],
        paint: &Paint,
        grads: &HashMap<String, LinearGradient>,
        view_xf: Affine,
        alpha_mul: f32,
        width: f32,
        dasharray: &[f32],
    ) {
        if matches!(paint, Paint::None) || alpha_mul <= 1e-4 || width <= 0.0 {
            return;
        }
        let half_w = (width * 0.5).max(0.45);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (pts, _) in polylines {
            for &(px, py) in pts {
                min_x = min_x.min(px);
                max_x = max_x.max(px);
                min_y = min_y.min(py);
                max_y = max_y.max(py);
            }
        }
        let bbox = (min_x, min_y, max_x, max_y);
        let solid_fast = match paint {
            Paint::Solid(c) => Some(c.with_alpha(alpha_mul)),
            _ => None,
        };

        let mut segs: Vec<((f32, f32), (f32, f32))> = Vec::new();
        for (pts, closed) in polylines {
            if pts.len() < 2 {
                continue;
            }
            let total_edges = if *closed { pts.len() } else { pts.len() - 1 };
            if dasharray.is_empty() {
                for i in 0..total_edges {
                    segs.push((pts[i], pts[(i + 1) % pts.len()]));
                }
            } else {
                let mut dash_idx = 0usize;
                let mut dash_rem = dasharray[0].max(0.5);
                let mut draw_on = true;
                for i in 0..total_edges {
                    let p0 = pts[i];
                    let p1 = pts[(i + 1) % pts.len()];
                    let dx = p1.0 - p0.0;
                    let dy = p1.1 - p0.1;
                    let len = (dx * dx + dy * dy).sqrt();
                    if len <= 1e-5 {
                        continue;
                    }
                    let mut pos = 0.0f32;
                    while pos < len - 1e-5 {
                        let step = dash_rem.min(len - pos);
                        let a = (p0.0 + dx * (pos / len), p0.1 + dy * (pos / len));
                        let b = (p0.0 + dx * ((pos + step) / len), p0.1 + dy * ((pos + step) / len));
                        if draw_on {
                            segs.push((a, b));
                        }
                        pos += step;
                        dash_rem -= step;
                        if dash_rem <= 1e-4 {
                            dash_idx = (dash_idx + 1) % dasharray.len();
                            dash_rem = dasharray[dash_idx].max(0.5);
                            draw_on = !draw_on;
                        }
                    }
                }
            }
        }

        // Rasterize capsule SDF per segment inside tight AABB; avoid double-darkening translucent joints
        // by only blending maximum coverage when alpha < 0.99 or using direct blend for opaque strokes.
        let r_pad = half_w + 1.0;
        let is_opaque = solid_fast.map(|c| c.a >= 0.999).unwrap_or(false);
        if is_opaque {
            let col = solid_fast.unwrap();
            for ((x0, y0), (x1, y1)) in segs {
                self.draw_capsule_opaque(x0, y0, x1, y1, half_w, r_pad, col);
            }
        } else {
            // Compute per-pixel max coverage within the whole polyline's tight clipped AABB
            let bx0 = ((min_x - r_pad).floor() as i32).max(0);
            let bx1 = ((max_x + r_pad).ceil() as i32).min(self.w as i32 - 1);
            let by0 = ((min_y - r_pad).floor() as i32).max(0);
            let by1 = ((max_y + r_pad).ceil() as i32).min(self.h as i32 - 1);
            if bx0 > bx1 || by0 > by1 {
                return;
            }
            let bw = (bx1 - bx0 + 1) as usize;
            let bh = (by1 - by0 + 1) as usize;
            let mut mask = vec![0.0f32; bw * bh];
            for ((x0, y0), (x1, y1)) in segs {
                let sx0 = ((x0.min(x1) - r_pad).floor() as i32).max(bx0);
                let sx1 = ((x0.max(x1) + r_pad).ceil() as i32).min(bx1);
                let sy0 = ((y0.min(y1) - r_pad).floor() as i32).max(by0);
                let sy1 = ((y0.max(y1) + r_pad).ceil() as i32).min(by1);
                let dx = x1 - x0;
                let dy = y1 - y0;
                let len2 = dx * dx + dy * dy;
                for py in sy0..=sy1 {
                    let cy = py as f32 + 0.5;
                    let row = (py - by0) as usize * bw;
                    for px in sx0..=sx1 {
                        let cx = px as f32 + 0.5;
                        let dist = point_seg_dist(cx, cy, x0, y0, dx, dy, len2);
                        let cov = (half_w + 0.5 - dist).clamp(0.0, 1.0);
                        let idx = row + (px - bx0) as usize;
                        if cov > mask[idx] {
                            mask[idx] = cov;
                        }
                    }
                }
            }
            for iy in 0..bh {
                let py = by0 + iy as i32;
                let row = iy * bw;
                for ix in 0..bw {
                    let cov = mask[row + ix];
                    if cov > 1e-4 {
                        let px = bx0 + ix as i32;
                        let col = if let Some(sc) = solid_fast {
                            sc
                        } else {
                            Self::resolve_paint_color(
                                paint,
                                grads,
                                px as f32 + 0.5,
                                py as f32 + 0.5,
                                bbox,
                                view_xf,
                                alpha_mul,
                            )
                        };
                        self.blend(px, py, col, cov);
                    }
                }
            }
        }
    }

    fn draw_capsule_opaque(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        half_w: f32,
        r_pad: f32,
        col: Color,
    ) {
        let sx0 = ((x0.min(x1) - r_pad).floor() as i32).max(0);
        let sx1 = ((x0.max(x1) + r_pad).ceil() as i32).min(self.w as i32 - 1);
        let sy0 = ((y0.min(y1) - r_pad).floor() as i32).max(0);
        let sy1 = ((y0.max(y1) + r_pad).ceil() as i32).min(self.h as i32 - 1);
        if sx0 > sx1 || sy0 > sy1 {
            return;
        }
        let sr = (col.r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let sg = (col.g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let sb = (col.b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = dx * dx + dy * dy;
        let r_out = half_w + 0.5;
        let r_in = (half_w - 0.5).max(0.0);
        let r_out2 = r_out * r_out;
        let r_in2 = r_in * r_in;
        for py in sy0..=sy1 {
            let cy = py as f32 + 0.5;
            for px in sx0..=sx1 {
                let cx = px as f32 + 0.5;
                let d2 = point_seg_dist2(cx, cy, x0, y0, dx, dy, len2);
                if d2 >= r_out2 {
                    continue;
                }
                let cov = if d2 <= r_in2 {
                    1.0
                } else {
                    (r_out - d2.sqrt()).clamp(0.0, 1.0)
                };
                self.blend_rgb_u8(px, py, sr, sg, sb, cov);
            }
        }
    }
}

#[inline]
fn point_seg_dist2(px: f32, py: f32, x0: f32, y0: f32, dx: f32, dy: f32, len2: f32) -> f32 {
    if len2 <= 1e-6 {
        let ex = px - x0;
        let ey = py - y0;
        return ex * ex + ey * ey;
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0);
    let qx = x0 + t * dx;
    let qy = y0 + t * dy;
    let ex = px - qx;
    let ey = py - qy;
    ex * ex + ey * ey
}

#[inline]
fn point_seg_dist(px: f32, py: f32, x0: f32, y0: f32, dx: f32, dy: f32, len2: f32) -> f32 {
    point_seg_dist2(px, py, x0, y0, dx, dy, len2).sqrt()
}

#[inline]
fn accumulate_span(cov: &mut [f32], x_lo: i32, mut x0: f32, mut x1: f32, weight: f32) {
    if x1 < x0 {
        std::mem::swap(&mut x0, &mut x1);
    }
    let lo_f = x_lo as f32;
    let hi_f = lo_f + cov.len() as f32;
    if x1 <= lo_f || x0 >= hi_f {
        return;
    }
    let a = x0.max(lo_f);
    let b = x1.min(hi_f);
    let ix0 = (a.floor() as i32 - x_lo).max(0) as usize;
    let ix1 = ((b.ceil() as i32 - x_lo).min(cov.len() as i32)).max(0) as usize;
    if ix0 >= ix1 {
        return;
    }
    if ix0 + 1 == ix1 {
        cov[ix0] += (b - a).clamp(0.0, 1.0) * weight;
        return;
    }
    let first_edge = (x_lo + ix0 as i32 + 1) as f32;
    cov[ix0] += (first_edge - a).clamp(0.0, 1.0) * weight;
    for slot in &mut cov[ix0 + 1..ix1 - 1] {
        *slot += weight;
    }
    let last_edge = (x_lo + (ix1 - 1) as i32) as f32;
    cov[ix1 - 1] += (b - last_edge).clamp(0.0, 1.0) * weight;
}

// ============================================================================
// Lightweight XML Tokenizer & DOM
// ============================================================================

#[derive(Debug)]
struct XmlNode {
    tag: String,
    attrs: Vec<(String, String)>,
    text: String,
    children: Vec<XmlNode>,
}

impl XmlNode {
    fn attr(&self, key: &str) -> Option<&str> {
        self.attrs
            .iter()
            .rev()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    }
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'&' {
            if let Some(rel) = s[i..].find(';') {
                let ent = &s[i + 1..i + rel];
                let ch = match ent {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                        u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                    }
                    _ if ent.starts_with('#') => {
                        ent[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(c) = ch {
                    out.push(c);
                    i += rel + 1;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn parse_xml(src: &str) -> Option<XmlNode> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut stack: Vec<XmlNode> = Vec::new();
    let mut root: Option<XmlNode> = None;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            if src[i..].starts_with("<!--") {
                if let Some(end) = src[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                } else {
                    break;
                }
            }
            if src[i..].starts_with("<?") {
                if let Some(end) = src[i + 2..].find("?>") {
                    i += 2 + end + 2;
                    continue;
                } else {
                    break;
                }
            }
            if src[i..].starts_with("<!") {
                if let Some(end) = src[i + 2..].find('>') {
                    i += 2 + end + 1;
                    continue;
                } else {
                    break;
                }
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                // Closing tag
                let end = src[i + 2..].find('>').map(|e| i + 2 + e).unwrap_or(bytes.len());
                let close_name = src[i + 2..end].trim();
                let close_short = close_name.rsplit(':').next().unwrap_or(close_name);
                while let Some(node) = stack.pop() {
                    let matched = node.tag.eq_ignore_ascii_case(close_short);
                    if let Some(parent) = stack.last_mut() {
                        parent.children.push(node);
                    } else {
                        root = Some(node);
                    }
                    if matched {
                        break;
                    }
                }
                i = (end + 1).min(bytes.len());
                continue;
            }

            // Opening tag
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let tag_start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'>'
                && bytes[i] != b'/'
            {
                i += 1;
            }
            let raw_tag = &src[tag_start..i];
            let tag = raw_tag.rsplit(':').next().unwrap_or(raw_tag).to_ascii_lowercase();
            let mut attrs = Vec::new();
            let mut self_closing = false;

            while i < bytes.len() {
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= bytes.len() {
                    break;
                }
                if bytes[i] == b'/' {
                    self_closing = true;
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'>' {
                        i += 1;
                    }
                    break;
                }
                if bytes[i] == b'>' {
                    i += 1;
                    break;
                }
                let k_start = i;
                while i < bytes.len()
                    && !bytes[i].is_ascii_whitespace()
                    && bytes[i] != b'='
                    && bytes[i] != b'>'
                    && bytes[i] != b'/'
                {
                    i += 1;
                }
                let k_raw = &src[k_start..i];
                let key = k_raw.rsplit(':').next().unwrap_or(k_raw).to_ascii_lowercase();
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                let mut val = String::new();
                if i < bytes.len() && bytes[i] == b'=' {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                        let q = bytes[i];
                        i += 1;
                        let v_start = i;
                        while i < bytes.len() && bytes[i] != q {
                            i += 1;
                        }
                        val = decode_entities(&src[v_start..i]);
                        if i < bytes.len() {
                            i += 1;
                        }
                    } else {
                        let v_start = i;
                        while i < bytes.len()
                            && !bytes[i].is_ascii_whitespace()
                            && bytes[i] != b'>'
                            && bytes[i] != b'/'
                        {
                            i += 1;
                        }
                        val = decode_entities(&src[v_start..i]);
                    }
                }
                if !key.is_empty() {
                    attrs.push((key, val));
                }
            }

            let node = XmlNode {
                tag,
                attrs,
                text: String::new(),
                children: Vec::new(),
            };
            if self_closing {
                if let Some(parent) = stack.last_mut() {
                    parent.children.push(node);
                } else {
                    root = Some(node);
                }
            } else {
                stack.push(node);
            }
        } else {
            let t_start = i;
            while i < bytes.len() && bytes[i] != b'<' {
                i += 1;
            }
            if let Some(top) = stack.last_mut() {
                let piece = decode_entities(&src[t_start..i]);
                top.text.push_str(&piece);
            }
        }
    }

    while let Some(node) = stack.pop() {
        if let Some(parent) = stack.last_mut() {
            parent.children.push(node);
        } else {
            root = Some(node);
        }
    }
    root
}

// ============================================================================
// Color, Transform, Length, and Style Parsers
// ============================================================================

fn parse_num_unit(s: &str) -> Option<f32> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let clean = t
        .trim_end_matches("px")
        .trim_end_matches("pt")
        .trim_end_matches("em")
        .trim_end_matches('%')
        .trim();
    clean.parse::<f32>().ok()
}

fn parse_percent_or_float(s: &str, default: f32) -> f32 {
    let t = s.trim();
    if let Some(p) = t.strip_suffix('%') {
        p.trim().parse::<f32>().map(|v| v * 0.01).unwrap_or(default)
    } else {
        t.parse::<f32>().unwrap_or(default)
    }
}

fn parse_color(raw: &str) -> Option<Color> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "none" || s == "transparent" {
        return None;
    }
    if let Some(hex) = s.strip_prefix('#') {
        let h = hex.as_bytes();
        let hex_v = |b: u8| -> Option<u8> {
            match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                _ => None,
            }
        };
        let byte2 = |hi: u8, lo: u8| -> Option<u8> { Some((hex_v(hi)? << 4) | hex_v(lo)?) };
        return match h.len() {
            3 => Some(Color::rgba(
                hex_v(h[0])? * 17,
                hex_v(h[1])? * 17,
                hex_v(h[2])? * 17,
                1.0,
            )),
            4 => Some(Color::rgba(
                hex_v(h[0])? * 17,
                hex_v(h[1])? * 17,
                hex_v(h[2])? * 17,
                (hex_v(h[3])? * 17) as f32 / 255.0,
            )),
            6 => Some(Color::rgba(
                byte2(h[0], h[1])?,
                byte2(h[2], h[3])?,
                byte2(h[4], h[5])?,
                1.0,
            )),
            8 => Some(Color::rgba(
                byte2(h[0], h[1])?,
                byte2(h[2], h[3])?,
                byte2(h[4], h[5])?,
                byte2(h[6], h[7])? as f32 / 255.0,
            )),
            _ => None,
        };
    }
    if let Some(inner) = s.strip_prefix("rgb(").and_then(|x| x.strip_suffix(')')) {
        let parts: Vec<f32> = inner
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|p| !p.is_empty())
            .filter_map(|p| {
                if let Some(pct) = p.strip_suffix('%') {
                    pct.parse::<f32>().ok().map(|v| v * 2.55)
                } else {
                    p.parse::<f32>().ok()
                }
            })
            .collect();
        if parts.len() >= 3 {
            return Some(Color::rgba(
                parts[0].clamp(0.0, 255.0) as u8,
                parts[1].clamp(0.0, 255.0) as u8,
                parts[2].clamp(0.0, 255.0) as u8,
                1.0,
            ));
        }
    }
    if let Some(inner) = s.strip_prefix("rgba(").and_then(|x| x.strip_suffix(')')) {
        let parts: Vec<f32> = inner
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|p| !p.is_empty())
            .filter_map(|p| p.parse::<f32>().ok())
            .collect();
        if parts.len() >= 4 {
            return Some(Color::rgba(
                parts[0].clamp(0.0, 255.0) as u8,
                parts[1].clamp(0.0, 255.0) as u8,
                parts[2].clamp(0.0, 255.0) as u8,
                parts[3].clamp(0.0, 1.0),
            ));
        }
    }
    let named = match s.as_str() {
        "black" => (0, 0, 0),
        "white" => (255, 255, 255),
        "red" => (239, 68, 68),
        "green" => (34, 197, 94),
        "lime" => (132, 204, 22),
        "blue" => (59, 130, 246),
        "cyan" | "aqua" => (6, 182, 212),
        "teal" => (20, 184, 166),
        "yellow" => (234, 179, 8),
        "gold" => (245, 158, 11),
        "orange" => (249, 115, 22),
        "purple" => (168, 85, 247),
        "magenta" | "fuchsia" => (217, 70, 239),
        "pink" => (236, 72, 153),
        "gray" | "grey" => (128, 128, 128),
        "darkgray" | "darkgrey" => (75, 85, 99),
        "lightgray" | "lightgrey" => (209, 213, 219),
        "silver" => (192, 192, 192),
        "navy" => (30, 58, 138),
        "slate" => (100, 116, 139),
        "brown" => (146, 64, 14),
        "indigo" => (99, 102, 241),
        _ => return None,
    };
    Some(Color::rgba(named.0, named.1, named.2, 1.0))
}

fn parse_paint(raw: &str) -> Paint {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("transparent") {
        return Paint::None;
    }
    if let Some(rest) = t.strip_prefix("url(").and_then(|s| s.strip_suffix(')')) {
        let id = rest.trim().trim_matches(|c| c == '"' || c == '\'' || c == '#');
        if !id.is_empty() {
            return Paint::Grad(id.to_string());
        }
    }
    parse_color(t).map(Paint::Solid).unwrap_or(Paint::None)
}

fn parse_nums(s: &str) -> Vec<f32> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b',') {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let start = i;
        if b[i] == b'+' || b[i] == b'-' {
            i += 1;
        }
        let mut saw_digit = false;
        while i < b.len() && b[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
        if i < b.len() && b[i] == b'.' {
            i += 1;
            while i < b.len() && b[i].is_ascii_digit() {
                saw_digit = true;
                i += 1;
            }
        }
        if saw_digit && i < b.len() && (b[i] == b'e' || b[i] == b'E') {
            let e_pos = i;
            i += 1;
            if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                i += 1;
            }
            let d_start = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i == d_start {
                i = e_pos;
            }
        }
        if saw_digit {
            if let Ok(v) = s[start..i].parse::<f32>() {
                out.push(v);
            }
        } else {
            i += 1;
        }
    }
    out
}

fn parse_transform(raw: &str) -> Affine {
    let mut xf = Affine::IDENTITY;
    let mut rest = raw.trim();
    while !rest.is_empty() {
        let Some(lp) = rest.find('(') else { break };
        let Some(rp) = rest[lp + 1..].find(')') else { break };
        let name = rest[..lp].trim().to_ascii_lowercase();
        let args = parse_nums(&rest[lp + 1..lp + 1 + rp]);
        let m = match name.as_str() {
            "translate" if !args.is_empty() => {
                Affine::translate(args[0], *args.get(1).unwrap_or(&0.0))
            }
            "scale" if !args.is_empty() => {
                Affine::scale(args[0], *args.get(1).unwrap_or(&args[0]))
            }
            "rotate" if !args.is_empty() => {
                if args.len() >= 3 {
                    Affine::translate(args[1], args[2])
                        .mul(Affine::rotate(args[0]))
                        .mul(Affine::translate(-args[1], -args[2]))
                } else {
                    Affine::rotate(args[0])
                }
            }
            "skewx" if !args.is_empty() => Affine {
                a: 1.0,
                b: 0.0,
                c: args[0].to_radians().tan(),
                d: 1.0,
                e: 0.0,
                f: 0.0,
            },
            "skewy" if !args.is_empty() => Affine {
                a: 1.0,
                b: args[0].to_radians().tan(),
                c: 0.0,
                d: 1.0,
                e: 0.0,
                f: 0.0,
            },
            "matrix" if args.len() >= 6 => Affine {
                a: args[0],
                b: args[1],
                c: args[2],
                d: args[3],
                e: args[4],
                f: args[5],
            },
            _ => Affine::IDENTITY,
        };
        xf = xf.mul(m);
        rest = rest[lp + 1 + rp + 1..].trim_start_matches(|c: char| c.is_ascii_whitespace() || c == ',');
    }
    xf
}

fn apply_style_kv(st: &mut Style, k: &str, v: &str) {
    match k {
        "fill" => st.fill = parse_paint(v),
        "stroke" => st.stroke = parse_paint(v),
        "stroke-width" => {
            if let Some(w) = parse_num_unit(v) {
                st.stroke_width = w.max(0.0);
            }
        }
        "opacity" => {
            if let Ok(a) = v.trim().parse::<f32>() {
                st.opacity *= a.clamp(0.0, 1.0);
            }
        }
        "fill-opacity" => {
            if let Ok(a) = v.trim().parse::<f32>() {
                st.fill_opacity = a.clamp(0.0, 1.0);
            }
        }
        "stroke-opacity" => {
            if let Ok(a) = v.trim().parse::<f32>() {
                st.stroke_opacity = a.clamp(0.0, 1.0);
            }
        }
        "fill-rule" => {
            st.fill_rule = if v.trim().eq_ignore_ascii_case("evenodd") {
                FillRule::EvenOdd
            } else {
                FillRule::NonZero
            };
        }
        "stroke-dasharray" => {
            let t = v.trim();
            if t.eq_ignore_ascii_case("none") {
                st.dasharray.clear();
            } else {
                let mut ns = parse_nums(t);
                if ns.len() % 2 == 1 {
                    let dup = ns.clone();
                    ns.extend(dup);
                }
                if ns.iter().all(|&x| x > 0.0) {
                    st.dasharray = ns;
                }
            }
        }
        "font-size" => {
            if let Some(sz) = parse_num_unit(v) {
                st.font_size = sz.clamp(3.0, 240.0);
            }
        }
        "font-weight" => {
            let vl = v.trim().to_ascii_lowercase();
            st.bold = vl == "bold" || vl == "bolder" || vl.parse::<u32>().map(|n| n >= 600).unwrap_or(false);
        }
        "text-anchor" => {
            st.text_anchor = match v.trim().to_ascii_lowercase().as_str() {
                "middle" => TextAnchor::Middle,
                "end" => TextAnchor::End,
                _ => TextAnchor::Start,
            };
        }
        "dominant-baseline" | "alignment-baseline" => {
            st.baseline = match v.trim().to_ascii_lowercase().as_str() {
                "middle" | "central" => Baseline::Middle,
                "hanging" | "text-before-edge" | "top" => Baseline::Hanging,
                _ => Baseline::Alphabetic,
            };
        }
        "display" => {
            if v.trim().eq_ignore_ascii_case("none") {
                st.visible = false;
            }
        }
        "visibility" => {
            if v.trim().eq_ignore_ascii_case("hidden") {
                st.visible = false;
            }
        }
        "transform" => {
            st.transform = st.transform.mul(parse_transform(v));
        }
        _ => {}
    }
}

fn derive_style(parent: &Style, node: &XmlNode) -> Style {
    let mut st = parent.clone();
    for (k, v) in &node.attrs {
        if k != "style" {
            apply_style_kv(&mut st, k, v);
        }
    }
    if let Some(css) = node.attr("style") {
        for decl in css.split(';') {
            if let Some((k, v)) = decl.split_once(':') {
                apply_style_kv(&mut st, &k.trim().to_ascii_lowercase(), v.trim());
            }
        }
    }
    st
}

// ============================================================================
// Path Flattening (M/L/H/V/C/S/Q/T/A/Z)
// ============================================================================

struct PathParser<'a> {
    s: &'a str,
    b: &'a [u8],
    i: usize,
}

impl<'a> PathParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { s, b: s.as_bytes(), i: 0 }
    }

    fn skip_sep(&mut self) {
        while self.i < self.b.len() && (self.b[self.i].is_ascii_whitespace() || self.b[self.i] == b',') {
            self.i += 1;
        }
    }

    fn peek_is_num(&mut self) -> bool {
        self.skip_sep();
        if self.i >= self.b.len() {
            return false;
        }
        let c = self.b[self.i];
        c.is_ascii_digit() || c == b'+' || c == b'-' || c == b'.'
    }

    fn next_cmd(&mut self) -> Option<u8> {
        self.skip_sep();
        if self.i < self.b.len() && self.b[self.i].is_ascii_alphabetic() {
            let c = self.b[self.i];
            self.i += 1;
            Some(c)
        } else {
            None
        }
    }

    fn next_flag(&mut self) -> Option<bool> {
        self.skip_sep();
        if self.i < self.b.len() && (self.b[self.i] == b'0' || self.b[self.i] == b'1') {
            let v = self.b[self.i] == b'1';
            self.i += 1;
            Some(v)
        } else {
            None
        }
    }

    fn next_num(&mut self) -> Option<f32> {
        self.skip_sep();
        if self.i >= self.b.len() {
            return None;
        }
        let start = self.i;
        if self.b[self.i] == b'+' || self.b[self.i] == b'-' {
            self.i += 1;
        }
        let mut saw_digit = false;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            saw_digit = true;
            self.i += 1;
        }
        if self.i < self.b.len() && self.b[self.i] == b'.' {
            self.i += 1;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                saw_digit = true;
                self.i += 1;
            }
        }
        if saw_digit && self.i < self.b.len() && (self.b[self.i] == b'e' || self.b[self.i] == b'E') {
            let ep = self.i;
            self.i += 1;
            if self.i < self.b.len() && (self.b[self.i] == b'+' || self.b[self.i] == b'-') {
                self.i += 1;
            }
            let ds = self.i;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == ds {
                self.i = ep;
            }
        }
        if !saw_digit {
            self.i = start;
            return None;
        }
        self.s[start..self.i].parse::<f32>().ok()
    }
}

fn push_pt(cur: &mut Vec<(f32, f32)>, pt: (f32, f32)) {
    if cur.len() < MAX_SUBPATH_PTS {
        cur.push(pt);
    }
}

fn flatten_cubic(
    cur: &mut Vec<(f32, f32)>,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
) {
    let steps = 16usize;
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        let mt = 1.0 - t;
        let x = mt * mt * mt * p0.0
            + 3.0 * mt * mt * t * p1.0
            + 3.0 * mt * t * t * p2.0
            + t * t * t * p3.0;
        let y = mt * mt * mt * p0.1
            + 3.0 * mt * mt * t * p1.1
            + 3.0 * mt * t * t * p2.1
            + t * t * t * p3.1;
        push_pt(cur, (x, y));
    }
}

fn flatten_quad(cur: &mut Vec<(f32, f32)>, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)) {
    let steps = 12usize;
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        let mt = 1.0 - t;
        let x = mt * mt * p0.0 + 2.0 * mt * t * p1.0 + t * t * p2.0;
        let y = mt * mt * p0.1 + 2.0 * mt * t * p1.1 + t * t * p2.1;
        push_pt(cur, (x, y));
    }
}

fn flatten_arc(
    cur: &mut Vec<(f32, f32)>,
    p0: (f32, f32),
    mut rx: f32,
    mut ry: f32,
    x_rot_deg: f32,
    large_arc: bool,
    sweep: bool,
    p1: (f32, f32),
) {
    rx = rx.abs();
    ry = ry.abs();
    if rx < 1e-5 || ry < 1e-5 || ((p0.0 - p1.0).abs() < 1e-5 && (p0.1 - p1.1).abs() < 1e-5) {
        push_pt(cur, p1);
        return;
    }
    let phi = x_rot_deg.to_radians();
    let (sin_p, cos_p) = phi.sin_cos();
    let dx2 = (p0.0 - p1.0) * 0.5;
    let dy2 = (p0.1 - p1.1) * 0.5;
    let x1p = cos_p * dx2 + sin_p * dy2;
    let y1p = -sin_p * dx2 + cos_p * dy2;

    let lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lam > 1.0 {
        let s = lam.sqrt();
        rx *= s;
        ry *= s;
    }
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let num = (rx2 * ry2 - rx2 * y1p * y1p - ry2 * x1p * x1p).max(0.0);
    let den = (rx2 * y1p * y1p + ry2 * x1p * x1p).max(1e-9);
    let coef = (num / den).sqrt() * if large_arc == sweep { -1.0 } else { 1.0 };
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);
    let cx = cos_p * cxp - sin_p * cyp + (p0.0 + p1.0) * 0.5;
    let cy = sin_p * cxp + cos_p * cyp + (p0.1 + p1.1) * 0.5;

    let angle = |ux: f32, uy: f32, vx: f32, vy: f32| -> f32 {
        let dot = ux * vx + uy * vy;
        let det = ux * vy - uy * vx;
        det.atan2(dot)
    };
    let vx1 = (x1p - cxp) / rx;
    let vy1 = (y1p - cyp) / ry;
    let vx2 = (-x1p - cxp) / rx;
    let vy2 = (-y1p - cyp) / ry;
    let theta1 = angle(1.0, 0.0, vx1, vy1);
    let mut dtheta = angle(vx1, vy1, vx2, vy2);
    if !sweep && dtheta > 0.0 {
        dtheta -= std::f32::consts::TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += std::f32::consts::TAU;
    }
    let steps = ((dtheta.abs() / (std::f32::consts::PI / 16.0)).ceil() as usize).clamp(4, 64);
    for i in 1..=steps {
        let th = theta1 + dtheta * (i as f32 / steps as f32);
        let (st, ct) = th.sin_cos();
        let ex = rx * ct;
        let ey = ry * st;
        let x = cos_p * ex - sin_p * ey + cx;
        let y = sin_p * ex + cos_p * ey + cy;
        push_pt(cur, (x, y));
    }
}

fn parse_svg_path(d: &str) -> Vec<(Vec<(f32, f32)>, bool)> {
    let mut pp = PathParser::new(d);
    let mut out: Vec<(Vec<(f32, f32)>, bool)> = Vec::new();
    let mut cur_pts: Vec<(f32, f32)> = Vec::new();
    let mut cur = (0.0f32, 0.0f32);
    let mut start = (0.0f32, 0.0f32);
    let mut last_ctrl: Option<(f32, f32)> = None;
    let mut last_cmd = 0u8;
    let mut cmd = 0u8;

    while let Some(c) = pp.next_cmd().or_else(|| if pp.peek_is_num() { Some(cmd) } else { None }) {
        cmd = c;
        match c {
            b'M' | b'm' => {
                if cur_pts.len() >= 2 {
                    out.push((std::mem::take(&mut cur_pts), false));
                } else {
                    cur_pts.clear();
                }
                let (Some(x), Some(y)) = (pp.next_num(), pp.next_num()) else { break };
                cur = if c == b'm' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                start = cur;
                push_pt(&mut cur_pts, cur);
                last_ctrl = None;
                last_cmd = c;
                cmd = if c == b'm' { b'l' } else { b'L' };
            }
            b'L' | b'l' => {
                let (Some(x), Some(y)) = (pp.next_num(), pp.next_num()) else { break };
                cur = if c == b'l' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                push_pt(&mut cur_pts, cur);
                last_ctrl = None;
                last_cmd = c;
            }
            b'H' | b'h' => {
                let Some(x) = pp.next_num() else { break };
                cur.0 = if c == b'h' { cur.0 + x } else { x };
                push_pt(&mut cur_pts, cur);
                last_ctrl = None;
                last_cmd = c;
            }
            b'V' | b'v' => {
                let Some(y) = pp.next_num() else { break };
                cur.1 = if c == b'v' { cur.1 + y } else { y };
                push_pt(&mut cur_pts, cur);
                last_ctrl = None;
                last_cmd = c;
            }
            b'C' | b'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                    pp.next_num(),
                    pp.next_num(),
                    pp.next_num(),
                    pp.next_num(),
                    pp.next_num(),
                    pp.next_num(),
                ) else {
                    break;
                };
                let (p1, p2, p3) = if c == b'c' {
                    ((cur.0 + x1, cur.1 + y1), (cur.0 + x2, cur.1 + y2), (cur.0 + x, cur.1 + y))
                } else {
                    ((x1, y1), (x2, y2), (x, y))
                };
                flatten_cubic(&mut cur_pts, cur, p1, p2, p3);
                cur = p3;
                last_ctrl = Some(p2);
                last_cmd = c;
            }
            b'S' | b's' => {
                let (Some(x2), Some(y2), Some(x), Some(y)) =
                    (pp.next_num(), pp.next_num(), pp.next_num(), pp.next_num())
                else {
                    break;
                };
                let p1 = if matches!(last_cmd, b'C' | b'c' | b'S' | b's') {
                    last_ctrl
                        .map(|lc| (2.0 * cur.0 - lc.0, 2.0 * cur.1 - lc.1))
                        .unwrap_or(cur)
                } else {
                    cur
                };
                let (p2, p3) = if c == b's' {
                    ((cur.0 + x2, cur.1 + y2), (cur.0 + x, cur.1 + y))
                } else {
                    ((x2, y2), (x, y))
                };
                flatten_cubic(&mut cur_pts, cur, p1, p2, p3);
                cur = p3;
                last_ctrl = Some(p2);
                last_cmd = c;
            }
            b'Q' | b'q' => {
                let (Some(x1), Some(y1), Some(x), Some(y)) =
                    (pp.next_num(), pp.next_num(), pp.next_num(), pp.next_num())
                else {
                    break;
                };
                let (p1, p2) = if c == b'q' {
                    ((cur.0 + x1, cur.1 + y1), (cur.0 + x, cur.1 + y))
                } else {
                    ((x1, y1), (x, y))
                };
                flatten_quad(&mut cur_pts, cur, p1, p2);
                cur = p2;
                last_ctrl = Some(p1);
                last_cmd = c;
            }
            b'T' | b't' => {
                let (Some(x), Some(y)) = (pp.next_num(), pp.next_num()) else { break };
                let p1 = if matches!(last_cmd, b'Q' | b'q' | b'T' | b't') {
                    last_ctrl
                        .map(|lc| (2.0 * cur.0 - lc.0, 2.0 * cur.1 - lc.1))
                        .unwrap_or(cur)
                } else {
                    cur
                };
                let p2 = if c == b't' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                flatten_quad(&mut cur_pts, cur, p1, p2);
                cur = p2;
                last_ctrl = Some(p1);
                last_cmd = c;
            }
            b'A' | b'a' => {
                let (Some(rx), Some(ry), Some(rot), Some(la), Some(sw), Some(x), Some(y)) = (
                    pp.next_num(),
                    pp.next_num(),
                    pp.next_num(),
                    pp.next_flag(),
                    pp.next_flag(),
                    pp.next_num(),
                    pp.next_num(),
                ) else {
                    break;
                };
                let p1 = if c == b'a' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                flatten_arc(&mut cur_pts, cur, rx, ry, rot, la, sw, p1);
                cur = p1;
                last_ctrl = None;
                last_cmd = c;
            }
            b'Z' | b'z' => {
                if cur_pts.len() >= 2 {
                    out.push((std::mem::take(&mut cur_pts), true));
                } else {
                    cur_pts.clear();
                }
                cur = start;
                last_ctrl = None;
                last_cmd = c;
            }
            _ => break,
        }
    }
    if cur_pts.len() >= 2 {
        out.push((cur_pts, false));
    }
    out
}

// ============================================================================
// Crisp Embedded Vector Stroke Font (ASCII 32..=126 on 0..6 x 0..8 cap box)
// ============================================================================
// Coordinates: x in [0, 6] left->right, y=0 cap top, y=8 baseline, y=10 descender.
// Each glyph is a list of polylines encoded as byte pairs (x, y) separated by (255, 255).

fn glyph_strokes(ch: char) -> &'static [(u8, u8)] {
    const SEP: (u8, u8) = (255, 255);
    match ch {
        'A' => &[(0, 8), (3, 0), (6, 8), SEP, (1, 5), (5, 5)],
        'B' => &[(0, 8), (0, 0), (4, 0), (5, 1), (5, 3), (4, 4), (0, 4), SEP, (4, 4), (6, 5), (6, 7), (4, 8), (0, 8)],
        'C' => &[(6, 1), (4, 0), (2, 0), (0, 2), (0, 6), (2, 8), (4, 8), (6, 7)],
        'D' => &[(0, 8), (0, 0), (3, 0), (6, 2), (6, 6), (3, 8), (0, 8)],
        'E' => &[(6, 0), (0, 0), (0, 8), (6, 8), SEP, (0, 4), (4, 4)],
        'F' => &[(6, 0), (0, 0), (0, 8), SEP, (0, 4), (4, 4)],
        'G' => &[(6, 1), (4, 0), (2, 0), (0, 2), (0, 6), (2, 8), (5, 8), (6, 6), (6, 4), (3, 4)],
        'H' => &[(0, 0), (0, 8), SEP, (6, 0), (6, 8), SEP, (0, 4), (6, 4)],
        'I' => &[(1, 0), (5, 0), SEP, (3, 0), (3, 8), SEP, (1, 8), (5, 8)],
        'J' => &[(2, 0), (6, 0), SEP, (4, 0), (4, 6), (3, 8), (1, 8), (0, 6)],
        'K' => &[(0, 0), (0, 8), SEP, (6, 0), (0, 5), SEP, (2, 3), (6, 8)],
        'L' => &[(0, 0), (0, 8), (6, 8)],
        'M' => &[(0, 8), (0, 0), (3, 4), (6, 0), (6, 8)],
        'N' => &[(0, 8), (0, 0), (6, 8), (6, 0)],
        'O' => &[(2, 0), (4, 0), (6, 2), (6, 6), (4, 8), (2, 8), (0, 6), (0, 2), (2, 0)],
        'P' => &[(0, 8), (0, 0), (4, 0), (6, 1), (6, 3), (4, 4), (0, 4)],
        'Q' => &[(2, 0), (4, 0), (6, 2), (6, 6), (4, 8), (2, 8), (0, 6), (0, 2), (2, 0), SEP, (4, 6), (6, 9)],
        'R' => &[(0, 8), (0, 0), (4, 0), (6, 1), (6, 3), (4, 4), (0, 4), SEP, (3, 4), (6, 8)],
        'S' => &[(6, 1), (4, 0), (2, 0), (0, 1), (0, 3), (2, 4), (4, 4), (6, 5), (6, 7), (4, 8), (2, 8), (0, 7)],
        'T' => &[(0, 0), (6, 0), SEP, (3, 0), (3, 8)],
        'U' => &[(0, 0), (0, 6), (2, 8), (4, 8), (6, 6), (6, 0)],
        'V' => &[(0, 0), (3, 8), (6, 0)],
        'W' => &[(0, 0), (1, 8), (3, 4), (5, 8), (6, 0)],
        'X' => &[(0, 0), (6, 8), SEP, (6, 0), (0, 8)],
        'Y' => &[(0, 0), (3, 4), (6, 0), SEP, (3, 4), (3, 8)],
        'Z' => &[(0, 0), (6, 0), (0, 8), (6, 8)],
        'a' => &[(1, 3), (4, 3), (5, 4), (5, 8), SEP, (5, 5), (1, 5), (0, 6), (0, 7), (1, 8), (4, 8), (5, 7)],
        'b' => &[(0, 0), (0, 8), SEP, (0, 4), (2, 3), (4, 3), (5, 4), (5, 7), (4, 8), (2, 8), (0, 7)],
        'c' => &[(5, 4), (4, 3), (2, 3), (0, 4), (0, 7), (2, 8), (4, 8), (5, 7)],
        'd' => &[(5, 0), (5, 8), SEP, (5, 4), (3, 3), (1, 3), (0, 4), (0, 7), (1, 8), (3, 8), (5, 7)],
        'e' => &[(0, 5), (5, 5), (5, 4), (4, 3), (2, 3), (0, 4), (0, 7), (2, 8), (5, 8)],
        'f' => &[(5, 1), (4, 0), (3, 0), (2, 1), (2, 8), SEP, (0, 3), (4, 3)],
        'g' => &[(5, 3), (5, 9), (4, 10), (1, 10), SEP, (5, 4), (3, 3), (1, 3), (0, 4), (0, 7), (1, 8), (3, 8), (5, 7)],
        'h' => &[(0, 0), (0, 8), SEP, (0, 4), (2, 3), (4, 3), (5, 4), (5, 8)],
        'i' => &[(3, 0), (3, 1), SEP, (3, 3), (3, 8)],
        'j' => &[(4, 0), (4, 1), SEP, (4, 3), (4, 9), (3, 10), (1, 10)],
        'k' => &[(0, 0), (0, 8), SEP, (5, 3), (0, 6), SEP, (2, 5), (5, 8)],
        'l' => &[(2, 0), (3, 0), (3, 8), (4, 8)],
        'm' => &[(0, 8), (0, 3), SEP, (0, 4), (1, 3), (2, 3), (3, 4), (3, 8), SEP, (3, 4), (4, 3), (5, 3), (6, 4), (6, 8)],
        'n' => &[(0, 8), (0, 3), SEP, (0, 4), (2, 3), (4, 3), (5, 4), (5, 8)],
        'o' => &[(1, 3), (4, 3), (5, 4), (5, 7), (4, 8), (1, 8), (0, 7), (0, 4), (1, 3)],
        'p' => &[(0, 10), (0, 3), SEP, (0, 4), (2, 3), (4, 3), (5, 4), (5, 7), (4, 8), (2, 8), (0, 7)],
        'q' => &[(5, 10), (5, 3), SEP, (5, 4), (3, 3), (1, 3), (0, 4), (0, 7), (1, 8), (3, 8), (5, 7)],
        'r' => &[(0, 8), (0, 3), SEP, (0, 5), (2, 3), (4, 3), (5, 4)],
        's' => &[(5, 4), (4, 3), (1, 3), (0, 4), (1, 5), (4, 6), (5, 7), (4, 8), (1, 8), (0, 7)],
        't' => &[(2, 1), (2, 7), (3, 8), (5, 8), SEP, (0, 3), (4, 3)],
        'u' => &[(0, 3), (0, 7), (1, 8), (3, 8), (5, 7), SEP, (5, 3), (5, 8)],
        'v' => &[(0, 3), (3, 8), (6, 3)],
        'w' => &[(0, 3), (1, 8), (3, 5), (5, 8), (6, 3)],
        'x' => &[(0, 3), (5, 8), SEP, (5, 3), (0, 8)],
        'y' => &[(0, 3), (3, 8), SEP, (6, 3), (2, 10), (1, 10)],
        'z' => &[(0, 3), (5, 3), (0, 8), (5, 8)],
        '0' => &[(2, 0), (4, 0), (6, 2), (6, 6), (4, 8), (2, 8), (0, 6), (0, 2), (2, 0), SEP, (1, 6), (5, 2)],
        '1' => &[(1, 2), (3, 0), (3, 8), SEP, (1, 8), (5, 8)],
        '2' => &[(0, 2), (2, 0), (4, 0), (6, 2), (6, 3), (0, 8), (6, 8)],
        '3' => &[(0, 1), (2, 0), (4, 0), (6, 1), (6, 3), (4, 4), (2, 4), SEP, (4, 4), (6, 5), (6, 7), (4, 8), (2, 8), (0, 7)],
        '4' => &[(4, 8), (4, 0), (0, 5), (6, 5)],
        '5' => &[(6, 0), (0, 0), (0, 3), (4, 3), (6, 4), (6, 7), (4, 8), (1, 8), (0, 7)],
        '6' => &[(5, 0), (2, 0), (0, 2), (0, 6), (2, 8), (4, 8), (6, 6), (6, 5), (4, 4), (0, 4)],
        '7' => &[(0, 0), (6, 0), (2, 8)],
        '8' => &[(2, 4), (0, 3), (0, 1), (2, 0), (4, 0), (6, 1), (6, 3), (4, 4), (2, 4), (0, 5), (0, 7), (2, 8), (4, 8), (6, 7), (6, 5), (4, 4)],
        '9' => &[(6, 4), (2, 4), (0, 3), (0, 1), (2, 0), (4, 0), (6, 2), (6, 6), (4, 8), (1, 8)],
        '.' => &[(2, 7), (3, 7), (3, 8), (2, 8), (2, 7)],
        ',' => &[(3, 7), (3, 8), (2, 10)],
        ':' => &[(3, 2), (3, 3), SEP, (3, 6), (3, 7)],
        ';' => &[(3, 2), (3, 3), SEP, (3, 6), (3, 8), (2, 10)],
        '!' => &[(3, 0), (3, 5), SEP, (3, 7), (3, 8)],
        '?' => &[(1, 1), (2, 0), (4, 0), (5, 1), (5, 3), (3, 4), (3, 5), SEP, (3, 7), (3, 8)],
        '-' => &[(1, 4), (5, 4)],
        '+' => &[(3, 1), (3, 7), SEP, (0, 4), (6, 4)],
        '=' => &[(0, 3), (6, 3), SEP, (0, 6), (6, 6)],
        '_' => &[(0, 9), (6, 9)],
        '/' => &[(0, 8), (6, 0)],
        '\\' => &[(0, 0), (6, 8)],
        '|' => &[(3, 0), (3, 8)],
        '<' => &[(5, 1), (1, 4), (5, 7)],
        '>' => &[(1, 1), (5, 4), (1, 7)],
        '(' => &[(4, 0), (2, 2), (2, 6), (4, 8)],
        ')' => &[(2, 0), (4, 2), (4, 6), (2, 8)],
        '[' => &[(4, 0), (2, 0), (2, 8), (4, 8)],
        ']' => &[(2, 0), (4, 0), (4, 8), (2, 8)],
        '{' => &[(4, 0), (3, 1), (3, 3), (2, 4), (3, 5), (3, 7), (4, 8)],
        '}' => &[(2, 0), (3, 1), (3, 3), (4, 4), (3, 5), (3, 7), (2, 8)],
        '%' => &[(0, 8), (6, 0), SEP, (0, 1), (2, 1), (2, 3), (0, 3), (0, 1), SEP, (4, 5), (6, 5), (6, 7), (4, 7), (4, 5)],
        '#' => &[(2, 0), (1, 8), SEP, (5, 0), (4, 8), SEP, (0, 3), (6, 3), SEP, (0, 6), (6, 6)],
        '$' => &[(5, 2), (4, 1), (1, 1), (0, 2), (1, 4), (5, 5), (6, 6), (5, 7), (1, 7), (0, 6), SEP, (3, 0), (3, 8)],
        '@' => &[(6, 7), (4, 8), (2, 8), (0, 6), (0, 2), (2, 0), (4, 0), (6, 2), (6, 5), (4, 6), (2, 5), (2, 3), (4, 2), (5, 3), (5, 5)],
        '&' => &[(6, 8), (1, 3), (1, 1), (2, 0), (4, 0), (4, 2), (0, 6), (1, 8), (3, 8), (6, 5)],
        '*' => &[(3, 1), (3, 7), SEP, (0, 2), (6, 6), SEP, (6, 2), (0, 6)],
        '^' => &[(1, 3), (3, 0), (5, 3)],
        '~' => &[(0, 5), (2, 3), (4, 5), (6, 3)],
        '\'' => &[(3, 0), (3, 2)],
        '"' => &[(2, 0), (2, 2), SEP, (4, 0), (4, 2)],
        '`' => &[(2, 0), (4, 2)],
        ' ' => &[],
        _ => &[(1, 1), (5, 1), (5, 7), (1, 7), (1, 1)],
    }
}

fn build_text_polylines(
    text: &str,
    x: f32,
    y: f32,
    font_size: f32,
    anchor: TextAnchor,
    baseline: Baseline,
    xf: Affine,
) -> Vec<(Vec<(f32, f32)>, bool)> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let scale = font_size / 8.0;
    let adv = 7.6 * scale;
    let total_w = trimmed.chars().count() as f32 * adv - 1.6 * scale;
    let x0 = match anchor {
        TextAnchor::Start => x,
        TextAnchor::Middle => x - total_w * 0.5,
        TextAnchor::End => x - total_w,
    };
    let y0 = match baseline {
        Baseline::Alphabetic => y - 8.0 * scale,
        Baseline::Middle => y - 4.0 * scale,
        Baseline::Hanging => y,
    };
    let mut out = Vec::new();
    for (idx, ch) in trimmed.chars().enumerate() {
        let cx = x0 + idx as f32 * adv;
        let strokes = glyph_strokes(ch);
        let mut poly: Vec<(f32, f32)> = Vec::new();
        for &(gx, gy) in strokes {
            if gx == 255 {
                if poly.len() >= 2 {
                    out.push((std::mem::take(&mut poly), false));
                } else {
                    poly.clear();
                }
            } else {
                let pt = xf.apply(cx + gx as f32 * scale, y0 + gy as f32 * scale);
                poly.push(pt);
            }
        }
        if poly.len() >= 2 {
            out.push((poly, false));
        }
    }
    out
}

// ============================================================================
// Shape Builders & Recursive Renderer
// ============================================================================

fn collect_defs<'a>(
    node: &'a XmlNode,
    grads: &mut HashMap<String, LinearGradient>,
    symbols: &mut HashMap<String, &'a XmlNode>,
) {
    if let Some(id) = node.attr("id") {
        if node.tag != "lineargradient" && node.tag != "radialgradient" {
            symbols.insert(id.to_string(), node);
        }
    }
    if node.tag == "lineargradient" {
        if let Some(id) = node.attr("id") {
            let user_space = node
                .attr("gradientunits")
                .map(|u| u.eq_ignore_ascii_case("userspaceonuse"))
                .unwrap_or(false);
            let x1 = node.attr("x1").map(|v| parse_percent_or_float(v, 0.0)).unwrap_or(0.0);
            let y1 = node.attr("y1").map(|v| parse_percent_or_float(v, 0.0)).unwrap_or(0.0);
            let x2 = node.attr("x2").map(|v| parse_percent_or_float(v, 1.0)).unwrap_or(1.0);
            let y2 = node.attr("y2").map(|v| parse_percent_or_float(v, 0.0)).unwrap_or(0.0);
            let mut stops = Vec::new();
            for ch in &node.children {
                if ch.tag == "stop" {
                    let offset = ch.attr("offset").map(|v| parse_percent_or_float(v, 0.0)).unwrap_or(0.0);
                    let mut col = ch.attr("stop-color").and_then(parse_color).unwrap_or(Color::BLACK);
                    let mut op = ch
                        .attr("stop-opacity")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .unwrap_or(1.0);
                    if let Some(css) = ch.attr("style") {
                        for decl in css.split(';') {
                            if let Some((k, v)) = decl.split_once(':') {
                                let kl = k.trim().to_ascii_lowercase();
                                if kl == "stop-color" {
                                    if let Some(c) = parse_color(v) {
                                        col = c;
                                    }
                                } else if kl == "stop-opacity" {
                                    if let Ok(a) = v.trim().parse::<f32>() {
                                        op = a;
                                    }
                                }
                            }
                        }
                    }
                    stops.push(GradStop {
                        offset: offset.clamp(0.0, 1.0),
                        color: col.with_alpha(op),
                    });
                }
            }
            stops.sort_by(|a, b| a.offset.total_cmp(&b.offset));
            grads.insert(
                id.to_string(),
                LinearGradient {
                    x1,
                    y1,
                    x2,
                    y2,
                    user_space,
                    stops,
                },
            );
        }
    }
    for ch in &node.children {
        collect_defs(ch, grads, symbols);
    }
}

fn ellipse_points(cx: f32, cy: f32, rx: f32, ry: f32, segs: usize) -> Vec<(f32, f32)> {
    let mut pts = Vec::with_capacity(segs);
    for i in 0..segs {
        let th = std::f32::consts::TAU * (i as f32 / segs as f32);
        pts.push((cx + rx * th.cos(), cy + ry * th.sin()));
    }
    pts
}

fn rounded_rect_points(x: f32, y: f32, w: f32, h: f32, rx: f32, ry: f32) -> Vec<(f32, f32)> {
    let rx = rx.min(w * 0.5).max(0.0);
    let ry = ry.min(h * 0.5).max(0.0);
    if rx < 0.01 && ry < 0.01 {
        return vec![(x, y), (x + w, y), (x + w, y + h), (x, y + h)];
    }
    let mut pts = Vec::with_capacity(32);
    let corners = [
        (x + w - rx, y + ry, -std::f32::consts::FRAC_PI_2, 0.0),
        (x + w - rx, y + h - ry, 0.0, std::f32::consts::FRAC_PI_2),
        (x + rx, y + h - ry, std::f32::consts::FRAC_PI_2, std::f32::consts::PI),
        (x + rx, y + ry, std::f32::consts::PI, 1.5 * std::f32::consts::PI),
    ];
    let steps = 6usize;
    for &(cx, cy, a0, a1) in &corners {
        for i in 0..=steps {
            let th = a0 + (a1 - a0) * (i as f32 / steps as f32);
            pts.push((cx + rx * th.cos(), cy + ry * th.sin()));
        }
    }
    pts
}

fn transform_polylines(
    polys: &[(Vec<(f32, f32)>, bool)],
    xf: Affine,
) -> Vec<(Vec<(f32, f32)>, bool)> {
    polys
        .iter()
        .map(|(pts, closed)| (pts.iter().map(|&(x, y)| xf.apply(x, y)).collect(), *closed))
        .collect()
}

fn render_node(
    node: &XmlNode,
    parent_style: &Style,
    canvas: &mut Canvas,
    grads: &HashMap<String, LinearGradient>,
    symbols: &HashMap<String, &XmlNode>,
    view_xf: Affine,
    use_depth: usize,
) {
    if matches!(node.tag.as_str(), "defs" | "title" | "desc" | "metadata" | "style" | "lineargradient" | "radialgradient" | "stop") {
        return;
    }
    let st = derive_style(parent_style, node);
    if !st.visible || st.opacity <= 1e-4 {
        return;
    }
    let xf = st.transform;
    let fill_a = st.opacity * st.fill_opacity;
    let stroke_a = st.opacity * st.stroke_opacity;
    let sw = st.stroke_width * xf.avg_scale();
    let scaled_dash: Vec<f32> = st.dasharray.iter().map(|&d| d * xf.avg_scale()).collect();

    let mut draw_shape = |polys: Vec<(Vec<(f32, f32)>, bool)>, can_fill: bool| {
        let xformed = transform_polylines(&polys, xf);
        if can_fill {
            let fill_polys: Vec<Vec<(f32, f32)>> = xformed.iter().map(|(p, _)| p.clone()).collect();
            canvas.fill_subpaths(&fill_polys, &st.fill, grads, view_xf, fill_a, st.fill_rule);
        }
        canvas.stroke_polylines(&xformed, &st.stroke, grads, view_xf, stroke_a, sw, &scaled_dash);
    };

    match node.tag.as_str() {
        "svg" | "g" | "a" => {
            for ch in &node.children {
                render_node(ch, &st, canvas, grads, symbols, view_xf, use_depth);
            }
        }
        "use" => {
            if use_depth < 4 {
                if let Some(href) = node.attr("href") {
                    let id = href.trim().trim_start_matches('#');
                    if let Some(&target) = symbols.get(id) {
                        let ux = node.attr("x").and_then(parse_num_unit).unwrap_or(0.0);
                        let uy = node.attr("y").and_then(parse_num_unit).unwrap_or(0.0);
                        let mut use_st = st.clone();
                        if ux != 0.0 || uy != 0.0 {
                            use_st.transform = use_st.transform.mul(Affine::translate(ux, uy));
                        }
                        render_node(target, &use_st, canvas, grads, symbols, view_xf, use_depth + 1);
                    }
                }
            }
        }
        "rect" => {
            let x = node.attr("x").and_then(parse_num_unit).unwrap_or(0.0);
            let y = node.attr("y").and_then(parse_num_unit).unwrap_or(0.0);
            let w = node.attr("width").and_then(parse_num_unit).unwrap_or(0.0);
            let h = node.attr("height").and_then(parse_num_unit).unwrap_or(0.0);
            if w > 0.0 && h > 0.0 {
                let rx_opt = node.attr("rx").and_then(parse_num_unit);
                let ry_opt = node.attr("ry").and_then(parse_num_unit);
                let rx = rx_opt.or(ry_opt).unwrap_or(0.0);
                let ry = ry_opt.or(rx_opt).unwrap_or(0.0);
                if rx < 0.01 && ry < 0.01 && xf.b.abs() < 1e-5 && xf.c.abs() < 1e-5 {
                    let (p0x, p0y) = xf.apply(x, y);
                    let (p1x, p1y) = xf.apply(x + w, y + h);
                    canvas.fill_axis_aligned_rect(p0x, p0y, p1x, p1y, &st.fill, grads, view_xf, fill_a);
                    if !matches!(st.stroke, Paint::None) {
                        let pts = vec![(x, y), (x + w, y), (x + w, y + h), (x, y + h)];
                        let xformed = transform_polylines(&[(pts, true)], xf);
                        canvas.stroke_polylines(&xformed, &st.stroke, grads, view_xf, stroke_a, sw, &scaled_dash);
                    }
                } else {
                    let pts = rounded_rect_points(x, y, w, h, rx, ry);
                    draw_shape(vec![(pts, true)], true);
                }
            }
        }
        "circle" => {
            let cx = node.attr("cx").and_then(parse_num_unit).unwrap_or(0.0);
            let cy = node.attr("cy").and_then(parse_num_unit).unwrap_or(0.0);
            let r = node.attr("r").and_then(parse_num_unit).unwrap_or(0.0);
            if r > 0.0 {
                if xf.b.abs() < 1e-5 && xf.c.abs() < 1e-5 && (xf.a.abs() - xf.d.abs()).abs() < 1e-4 {
                    let (tcx, tcy) = xf.apply(cx, cy);
                    let tr = r * xf.a.abs();
                    canvas.fill_circle_fast(tcx, tcy, tr, &st.fill, grads, view_xf, fill_a);
                    if !matches!(st.stroke, Paint::None) {
                        let segs = ((tr * 1.5) as usize).clamp(24, 96);
                        let xformed = transform_polylines(&[(ellipse_points(cx, cy, r, r, segs), true)], xf);
                        canvas.stroke_polylines(&xformed, &st.stroke, grads, view_xf, stroke_a, sw, &scaled_dash);
                    }
                } else {
                    let segs = ((r * xf.avg_scale() * 1.5) as usize).clamp(24, 96);
                    draw_shape(vec![(ellipse_points(cx, cy, r, r, segs), true)], true);
                }
            }
        }
        "ellipse" => {
            let cx = node.attr("cx").and_then(parse_num_unit).unwrap_or(0.0);
            let cy = node.attr("cy").and_then(parse_num_unit).unwrap_or(0.0);
            let rx = node.attr("rx").and_then(parse_num_unit).unwrap_or(0.0);
            let ry = node.attr("ry").and_then(parse_num_unit).unwrap_or(0.0);
            if rx > 0.0 && ry > 0.0 {
                let segs = ((rx.max(ry) * xf.avg_scale() * 1.5) as usize).clamp(24, 96);
                draw_shape(vec![(ellipse_points(cx, cy, rx, ry, segs), true)], true);
            }
        }
        "line" => {
            let x1 = node.attr("x1").and_then(parse_num_unit).unwrap_or(0.0);
            let y1 = node.attr("y1").and_then(parse_num_unit).unwrap_or(0.0);
            let x2 = node.attr("x2").and_then(parse_num_unit).unwrap_or(0.0);
            let y2 = node.attr("y2").and_then(parse_num_unit).unwrap_or(0.0);
            draw_shape(vec![(vec![(x1, y1), (x2, y2)], false)], false);
        }
        "polyline" | "polygon" => {
            if let Some(pstr) = node.attr("points") {
                let nums = parse_nums(pstr);
                let mut pts = Vec::with_capacity(nums.len() / 2);
                let mut i = 0;
                while i + 1 < nums.len() {
                    pts.push((nums[i], nums[i + 1]));
                    i += 2;
                }
                let closed = node.tag == "polygon";
                if pts.len() >= 2 {
                    draw_shape(vec![(pts, closed)], closed || !matches!(st.fill, Paint::None));
                }
            }
        }
        "path" => {
            if let Some(d) = node.attr("d") {
                let polys = parse_svg_path(d);
                if !polys.is_empty() {
                    draw_shape(polys, true);
                }
            }
        }
        "text" => {
            let x = node.attr("x").and_then(parse_num_unit).unwrap_or(0.0);
            let y = node.attr("y").and_then(parse_num_unit).unwrap_or(0.0);
            let mut full_text = node.text.clone();
            for ch in &node.children {
                if ch.tag == "tspan" {
                    full_text.push_str(&ch.text);
                }
            }
            let polys = build_text_polylines(
                &full_text,
                x,
                y,
                st.font_size,
                st.text_anchor,
                st.baseline,
                xf,
            );
            if !polys.is_empty() {
                let text_paint = if matches!(st.fill, Paint::None) {
                    &st.stroke
                } else {
                    &st.fill
                };
                let text_a = if matches!(st.fill, Paint::None) { stroke_a } else { fill_a };
                let base_w = (st.font_size * xf.avg_scale() * if st.bold { 0.14 } else { 0.10 }).clamp(1.0, 5.0);
                canvas.stroke_polylines(&polys, text_paint, grads, view_xf, text_a, base_w, &[]);
            }
        }
        _ => {
            for ch in &node.children {
                render_node(ch, &st, canvas, grads, symbols, view_xf, use_depth);
            }
        }
    }
}

// ============================================================================
// Input Parsing (Raw SVG + # state/# fps headers OR JSON wrapper)
// ============================================================================

struct RenderRequest {
    svg: String,
    width_override: Option<usize>,
    height_override: Option<usize>,
    bg: Color,
    state_header: Option<String>,
    fps_header: Option<String>,
}

fn extract_json_field_str(src: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut pos = 0usize;
    while let Some(rel) = src[pos..].find(&needle) {
        let mut i = pos + rel + needle.len();
        let b = src.as_bytes();
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] != b':' {
            pos = i;
            continue;
        }
        i += 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] != b'"' {
            return None;
        }
        i += 1;
        let mut out = String::new();
        while i < b.len() {
            match b[i] {
                b'"' => return Some(out),
                b'\\' if i + 1 < b.len() => {
                    i += 1;
                    match b[i] {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' if i + 4 < b.len() => {
                            if let Ok(code) = u32::from_str_radix(&src[i + 1..i + 5], 16) {
                                if let Some(ch) = char::from_u32(code) {
                                    out.push(ch);
                                }
                            }
                            i += 4;
                        }
                        other => out.push(other as char),
                    }
                    i += 1;
                }
                _ => {
                    let ch = src[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
        return None;
    }
    None
}

fn extract_json_field_raw(src: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut pos = 0usize;
    while let Some(rel) = src[pos..].find(&needle) {
        let mut i = pos + rel + needle.len();
        let b = src.as_bytes();
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] != b':' {
            pos = i;
            continue;
        }
        i += 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            return None;
        }
        let start = i;
        if b[i] == b'{' || b[i] == b'[' {
            let mut depth = 0i32;
            let mut in_str = false;
            while i < b.len() {
                if in_str {
                    if b[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if b[i] == b'"' {
                        in_str = false;
                    }
                } else {
                    match b[i] {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth -= 1;
                            if depth == 0 {
                                return Some(src[start..=i].to_string());
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            return None;
        } else {
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                i += 1;
            }
            return Some(src[start..i].to_string());
        }
    }
    None
}

fn parse_request(raw: &str) -> Result<RenderRequest, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty stdin; expected <svg ...>...</svg> or JSON {\"svg\": \"...\"}".into());
    }
    if trimmed.starts_with('{') {
        let svg = extract_json_field_str(trimmed, "svg")
            .or_else(|| extract_json_field_str(trimmed, "content"))
            .or_else(|| extract_json_field_str(trimmed, "input"))
            .ok_or("JSON input missing \"svg\" (or \"content\") field")?;
        let width_override = extract_json_field_raw(trimmed, "width").and_then(|v| v.parse::<usize>().ok());
        let height_override = extract_json_field_raw(trimmed, "height").and_then(|v| v.parse::<usize>().ok());
        let bg = extract_json_field_str(trimmed, "bg")
            .and_then(|c| parse_color(&c))
            .unwrap_or(Color::rgba(15, 23, 42, 1.0));
        let state_header = extract_json_field_raw(trimmed, "state");
        let fps_header = extract_json_field_raw(trimmed, "fps");
        return Ok(RenderRequest {
            svg,
            width_override,
            height_override,
            bg,
            state_header,
            fps_header,
        });
    }

    let mut state_header = None;
    let mut fps_header = None;
    let mut svg_start = 0usize;
    let mut offset = 0usize;
    for line in raw.split_inclusive('\n') {
        let lt = line.trim();
        if lt.is_empty() {
            offset += line.len();
            svg_start = offset;
            continue;
        }
        if let Some(rest) = lt.strip_prefix("# state:") {
            state_header = Some(rest.trim().to_string());
            offset += line.len();
            svg_start = offset;
            continue;
        }
        if let Some(rest) = lt.strip_prefix("# fps:") {
            fps_header = Some(rest.trim().to_string());
            offset += line.len();
            svg_start = offset;
            continue;
        }
        break;
    }
    Ok(RenderRequest {
        svg: raw[svg_start..].to_string(),
        width_override: None,
        height_override: None,
        bg: Color::rgba(15, 23, 42, 1.0),
        state_header,
        fps_header,
    })
}

fn render_svg_to_p6(raw: &str) -> Result<Vec<u8>, String> {
    let req = parse_request(raw)?;
    let root = parse_xml(&req.svg).ok_or("failed to parse SVG XML")?;
    if root.tag != "svg" {
        return Err(format!("expected <svg> root element, got <{}>", root.tag));
    }

    let vb = root.attr("viewbox").map(parse_nums).filter(|v| v.len() == 4);
    let attr_w = root.attr("width").and_then(parse_num_unit).filter(|&v| v >= 1.0);
    let attr_h = root.attr("height").and_then(parse_num_unit).filter(|&v| v >= 1.0);

    let (mut out_w, mut out_h) = match (req.width_override, req.height_override) {
        (Some(w), Some(h)) => (w.max(1), h.max(1)),
        (Some(w), None) => {
            let aspect = vb
                .as_ref()
                .map(|v| (v[3] / v[2].max(1.0)).clamp(0.1, 10.0))
                .or_else(|| attr_w.zip(attr_h).map(|(aw, ah)| ah / aw))
                .unwrap_or(DEFAULT_H as f32 / DEFAULT_W as f32);
            (w.max(1), ((w as f32 * aspect).round() as usize).max(1))
        }
        (None, Some(h)) => {
            let aspect = vb
                .as_ref()
                .map(|v| (v[2] / v[3].max(1.0)).clamp(0.1, 10.0))
                .or_else(|| attr_w.zip(attr_h).map(|(aw, ah)| aw / ah))
                .unwrap_or(DEFAULT_W as f32 / DEFAULT_H as f32);
            (((h as f32 * aspect).round() as usize).max(1), h.max(1))
        }
        (None, None) => {
            if let (Some(aw), Some(ah)) = (attr_w, attr_h) {
                (aw.round() as usize, ah.round() as usize)
            } else if let Some(ref v) = vb {
                (v[2].round().max(1.0) as usize, v[3].round().max(1.0) as usize)
            } else {
                (DEFAULT_W, DEFAULT_H)
            }
        }
    };

    if out_w * out_h > MAX_PIXELS {
        let scale = (MAX_PIXELS as f32 / (out_w * out_h) as f32).sqrt();
        out_w = ((out_w as f32 * scale).floor() as usize).max(1);
        out_h = ((out_h as f32 * scale).floor() as usize).max(1);
    }

    let view_xf = if let Some(v) = vb {
        let (vx, vy, vw, vh) = (v[0], v[1], v[2].max(1e-4), v[3].max(1e-4));
        let sx = out_w as f32 / vw;
        let sy = out_h as f32 / vh;
        let s = sx.min(sy);
        let tx = (out_w as f32 - vw * s) * 0.5 - vx * s;
        let ty = (out_h as f32 - vh * s) * 0.5 - vy * s;
        Affine {
            a: s,
            b: 0.0,
            c: 0.0,
            d: s,
            e: tx,
            f: ty,
        }
    } else if let (Some(aw), Some(ah)) = (attr_w, attr_h) {
        Affine::scale(out_w as f32 / aw.max(1.0), out_h as f32 / ah.max(1.0))
    } else {
        Affine::IDENTITY
    };

    let mut grads = HashMap::new();
    let mut symbols = HashMap::new();
    collect_defs(&root, &mut grads, &mut symbols);

    let bg = root
        .attr("data-bg")
        .and_then(parse_color)
        .unwrap_or(req.bg);
    let mut canvas = Canvas::new(out_w, out_h, bg);
    let mut base_style = Style::default();
    base_style.transform = view_xf;
    render_node(&root, &base_style, &mut canvas, &grads, &symbols, view_xf, 0);

    let mut header = String::from("P6\n");
    if let Some(st) = req.state_header {
        header.push_str("# state: ");
        header.push_str(st.replace('\n', " ").trim());
        header.push('\n');
    }
    if let Some(fps) = req.fps_header {
        header.push_str("# fps: ");
        header.push_str(fps.replace('\n', " ").trim());
        header.push('\n');
    }
    header.push_str(&format!("{out_w} {out_h}\n255\n"));

    let mut out = Vec::with_capacity(header.len() + canvas.buf.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&canvas.buf);
    Ok(out)
}

fn main() {
    let mut raw = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut raw) {
        eprintln!("svg-render stdin error: {e}");
        std::process::exit(1);
    }
    match render_svg_to_p6(&raw) {
        Ok(p6) => {
            if let Err(e) = io::stdout().write_all(&p6) {
                eprintln!("svg-render stdout error: {e}");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("svg-render error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_p6(bytes: &[u8]) -> (usize, usize, String, &[u8]) {
        assert!(bytes.starts_with(b"P6\n"));
        let mut i = 3usize;
        let mut comments = String::new();
        while i < bytes.len() && bytes[i] == b'#' {
            let nl = bytes[i..].iter().position(|&b| b == b'\n').unwrap();
            comments.push_str(std::str::from_utf8(&bytes[i..i + nl + 1]).unwrap());
            i += nl + 1;
        }
        let nl1 = bytes[i..].iter().position(|&b| b == b'\n').unwrap();
        let dims: Vec<usize> = std::str::from_utf8(&bytes[i..i + nl1])
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        i += nl1 + 1;
        assert!(bytes[i..].starts_with(b"255\n"));
        i += 4;
        let rgb = &bytes[i..];
        assert_eq!(rgb.len(), dims[0] * dims[1] * 3);
        (dims[0], dims[1], comments, rgb)
    }

    #[test]
    fn renders_shapes_gradient_path_and_text_with_state_header() {
        let input = r##"# state: {"track":1,"playing":true}
# fps: 30
<svg viewBox="0 0 160 80" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#1e3a8a"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="160" height="80" rx="6" fill="url(#bg)"/>
  <circle cx="40" cy="40" r="18" fill="#22c55e" stroke="#ffffff" stroke-width="2"/>
  <path d="M 75 55 Q 95 15 115 55 T 145 55" fill="none" stroke="#f59e0b" stroke-width="3"/>
  <text x="80" y="20" font-size="12" text-anchor="middle" fill="#ffffff">ASUS 01/05</text>
</svg>"##;
        let p6 = render_svg_to_p6(input).expect("render");
        let (w, h, comments, rgb) = parse_p6(&p6);
        assert_eq!((w, h), (160, 80));
        assert!(comments.contains("# state: {\"track\":1,\"playing\":true}"));
        assert!(comments.contains("# fps: 30"));
        // Center of green circle (40, 40) is green (#22c55e = 34, 197, 94)
        let idx = (40 * w + 40) * 3;
        assert_eq!(&rgb[idx..idx + 3], &[34, 197, 94]);
        // Gradient right side is bluer than left side
        let left_b = rgb[(70 * w + 10) * 3 + 2];
        let right_b = rgb[(70 * w + 150) * 3 + 2];
        assert!(right_b > left_b + 40);
    }

    #[test]
    fn json_wrapper_respects_size_and_bg_and_caps_max_pixels() {
        let j = r##"{"svg":"<svg viewBox='0 0 100 100'><rect x='10' y='10' width='80' height='80' fill='#ef4444'/></svg>","width":1200,"height":1200,"bg":"#ffffff","state":{"ok":true}}"##;
        let p6 = render_svg_to_p6(j).expect("render json");
        let (w, h, comments, rgb) = parse_p6(&p6);
        assert!(w * h <= MAX_PIXELS);
        assert!(comments.contains("# state: {\"ok\":true}"));
        // Corner (0, 0) is white background
        assert_eq!(&rgb[0..3], &[255, 255, 255]);
        // Center is red (#ef4444 = 239, 68, 68)
        let c = ((h / 2) * w + (w / 2)) * 3;
        assert_eq!(&rgb[c..c + 3], &[239, 68, 68]);
    }
}
