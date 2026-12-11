//! Output-size rules and clamping.
//!
//! Typing any number into the width or height field snaps it to the closest
//! size the model accepts, given the other side (for example 9999 becomes the
//! largest width allowed for the current height).

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    pub min_side: u32,
    pub max_side: u32,
    /// Maximum total pixels (width * height).
    pub max_area: u64,
    /// Maximum long side / short side.
    pub max_ratio: u32,
    /// Both sides must be a multiple of this.
    pub multiple: u32,
    /// Reference images are resized to multiples of this.
    pub reference_multiple: u32,
    /// Reference images are downscaled to at most this many pixels.
    pub max_reference_area: u64,
    /// Total reference tokens per prompt (one token per reference_multiple^2 tile).
    pub max_reference_tokens: u64,
}

impl Limits {
    pub const IDEOGRAM_46: Limits = Limits {
        min_side: 256,
        max_side: 8192,
        max_area: 4096 * 4096,
        max_ratio: 6,
        multiple: 16,
        reference_multiple: 32,
        max_reference_area: 4096 * 4096,
        max_reference_tokens: 20480,
    };
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Preset {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
}

impl Preset {
    pub const fn new(name: &'static str, width: u32, height: u32) -> Self {
        Self {
            name,
            width,
            height,
        }
    }
}

fn floor_to(v: u64, m: u64) -> u64 {
    v / m * m
}

fn ceil_to(v: u64, m: u64) -> u64 {
    v.div_ceil(m) * m
}

/// Clamp one side on its own (ignoring the other side).
pub fn clamp_alone(value: i64, l: &Limits) -> u32 {
    let m = l.multiple as i64;
    let v = value.clamp(l.min_side as i64, l.max_side as i64);
    let rounded = ((v + m / 2) / m) * m;
    rounded.clamp(
        ceil_to(l.min_side as u64, m as u64) as i64,
        floor_to(l.max_side as u64, m as u64) as i64,
    ) as u32
}

/// The allowed range for one side, given the other side.
pub fn range_for(other: u32, l: &Limits) -> (u32, u32) {
    let other = clamp_alone(other as i64, l) as u64;
    let m = l.multiple as u64;
    let hi = (l.max_side as u64)
        .min(l.max_area / other)
        .min(other * l.max_ratio as u64);
    let lo = (l.min_side as u64).max(other.div_ceil(l.max_ratio as u64));
    let hi = floor_to(hi, m);
    let lo = ceil_to(lo, m);
    if lo > hi {
        (hi as u32, hi as u32)
    } else {
        (lo as u32, hi as u32)
    }
}

/// Clamp a typed value for one side, given the other side.
pub fn clamp_side(value: i64, other: u32, l: &Limits) -> u32 {
    let (lo, hi) = range_for(other, l);
    let m = l.multiple as i64;
    let v = value.clamp(lo as i64, hi as i64);
    let rounded = ((v + m / 2) / m) * m;
    rounded.clamp(lo as i64, hi as i64) as u32
}

/// Make a (width, height) pair valid, keeping width as typed where possible.
pub fn clamp_pair(width: i64, height: i64, l: &Limits) -> (u32, u32) {
    let h = clamp_alone(height, l);
    let w = clamp_side(width, h, l);
    let h = clamp_side(h as i64, w, l);
    (w, h)
}

/// Parse what the user typed: digits only, anything else is ignored.
pub fn parse_typed(text: &str) -> Option<i64> {
    let digits: String = text.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        Some(digits.parse::<i64>().unwrap_or(i64::MAX))
    }
}

pub fn is_valid(width: u32, height: u32, l: &Limits) -> bool {
    let (w, h) = (width as u64, height as u64);
    let m = l.multiple as u64;
    w % m == 0
        && h % m == 0
        && (l.min_side as u64..=l.max_side as u64).contains(&w)
        && (l.min_side as u64..=l.max_side as u64).contains(&h)
        && w * h <= l.max_area
        && w.max(h) <= w.min(h) * l.max_ratio as u64
}

/// A reduced aspect ratio string such as "16:9".
pub fn aspect_label(width: u32, height: u32) -> String {
    fn gcd(a: u32, b: u32) -> u32 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let g = gcd(width, height).max(1);
    let (a, b) = (width / g, height / g);
    if a > 64 || b > 64 {
        format!("{:.2}:1", width as f32 / height as f32)
    } else {
        format!("{a}:{b}")
    }
}

/// The size a reference image is used at, following the model's rules:
/// scaled down to the area limit, then snapped down to the reference grid.
pub fn reference_working_size(width: u32, height: u32, l: &Limits) -> (u32, u32) {
    let (mut w, mut h) = (width as f64, height as f64);
    let area = w * h;
    if area > l.max_reference_area as f64 {
        let s = (l.max_reference_area as f64 / area).sqrt();
        w *= s;
        h *= s;
    }
    let m = l.reference_multiple as f64;
    let w = ((w / m).floor() * m).max(m) as u32;
    let h = ((h / m).floor() * m).max(m) as u32;
    (w, h)
}

/// Problems with a reference image, if any.
pub fn reference_problem(width: u32, height: u32, l: &Limits) -> Option<String> {
    let (w, h) = reference_working_size(width, height, l);
    if w < l.min_side || h < l.min_side {
        return Some(format!(
            "too small ({w}x{h} after resizing; each side must be at least {})",
            l.min_side
        ));
    }
    if w > l.max_side || h > l.max_side {
        return Some(format!("a side is over {} px", l.max_side));
    }
    if w.max(h) > w.min(h) * l.max_ratio {
        return Some(format!("aspect ratio is beyond {}:1", l.max_ratio));
    }
    None
}

pub fn reference_tokens(width: u32, height: u32, l: &Limits) -> u64 {
    let (w, h) = reference_working_size(width, height, l);
    let m = l.reference_multiple as u64;
    (w as u64 / m) * (h as u64 / m)
}

#[cfg(test)]
mod tests {
    use super::*;
    const L: Limits = Limits::IDEOGRAM_46;

    #[test]
    fn typing_huge_width_snaps_to_max_for_height() {
        // 1024 tall: ratio cap 6:1 gives 6144.
        assert_eq!(clamp_side(9999, 1024, &L), 6144);
        // 2048 tall: area cap 4096^2/2048 = 8192, ratio cap 12288, side cap 8192.
        assert_eq!(clamp_side(9999, 2048, &L), 8192);
        // 4096 tall: area cap gives 4096.
        assert_eq!(clamp_side(9999, 4096, &L), 4096);
    }

    #[test]
    fn typing_tiny_values_snaps_to_min() {
        assert_eq!(clamp_side(5, 1024, &L), 256);
        assert_eq!(clamp_side(0, 4096, &L), 688); // 4096/6 = 682.67 -> 688
    }

    #[test]
    fn rounds_to_multiple_of_16() {
        assert_eq!(clamp_side(1000, 1024, &L), 1008);
        assert_eq!(clamp_side(1031, 1024, &L), 1024);
    }

    #[test]
    fn pair_is_always_valid() {
        for &(w, h) in &[
            (9999, 9999),
            (0, 0),
            (100_000, 256),
            (256, 100_000),
            (1023, 777),
            (8192, 300),
        ] {
            let (a, b) = clamp_pair(w, h, &L);
            assert!(is_valid(a, b, &L), "{w}x{h} -> {a}x{b}");
        }
    }

    #[test]
    fn presets_are_valid() {
        for p in crate::models::IDEOGRAM_46_PRESETS {
            assert!(is_valid(p.width, p.height, &L), "{}", p.name);
        }
    }

    #[test]
    fn parse_ignores_junk() {
        assert_eq!(parse_typed("1,024 px"), Some(1024));
        assert_eq!(parse_typed("abc"), None);
        assert_eq!(parse_typed("99999999999999999999999"), Some(i64::MAX));
    }

    #[test]
    fn reference_rules() {
        assert_eq!(reference_working_size(1000, 750, &L), (992, 736));
        assert!(reference_problem(100, 100, &L).is_some());
        assert!(reference_problem(3000, 400, &L).is_some());
        assert!(reference_problem(1024, 1024, &L).is_none());
        assert_eq!(reference_tokens(1024, 1024, &L), 1024);
        let (w, h) = reference_working_size(8000, 8000, &L);
        assert!((w as u64 * h as u64) <= L.max_reference_area);
    }

    #[test]
    fn aspect_labels() {
        assert_eq!(aspect_label(1920, 1080), "16:9");
        assert_eq!(aspect_label(1024, 1024), "1:1");
    }
}
