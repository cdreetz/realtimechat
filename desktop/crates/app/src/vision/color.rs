//! Reject a proposed location when the reviewed pixels contradict its color.
//! This is a local veto, never evidence of control identity or permission.
use jpeg_decoder::{Decoder, PixelFormat};

const MAX_SIDE: usize = 1536;

pub(super) fn verify(jpeg: &[u8], color: &str, x: u16, y: u16) -> bool {
    if jpeg.len() > 360 * 1024 || x > 1000 || y > 1000 {
        return false;
    }
    let mut decoder = Decoder::new(jpeg);
    decoder.set_max_decoding_buffer_size(MAX_SIDE * MAX_SIDE * 3);
    if decoder.read_info().is_err() {
        return false;
    }
    let Some(info) = decoder.info() else {
        return false;
    };
    let (w, h) = (usize::from(info.width), usize::from(info.height));
    if info.pixel_format != PixelFormat::RGB24
        || !(32..=MAX_SIDE).contains(&w)
        || !(32..=MAX_SIDE).contains(&h)
    {
        return false;
    }
    decoder
        .decode()
        .is_ok_and(|rgb| rgb.len() == 3 * w * h && matches_fill(&rgb, w, h, color, x, y))
}

// Disjoint hue bands, with gaps at uncertain boundaries. Low-chroma pastels
// need enough channel separation to distinguish them from JPEG color bleed.
fn bucket(rgb: &[u8]) -> &'static str {
    let (r, g, b) = (i32::from(rgb[0]), i32::from(rgb[1]), i32::from(rgb[2]));
    let v = r.max(g).max(b);
    let d = v - r.min(g).min(b);
    if d <= 12 {
        return match v {
            0..=42 => "black",
            54..=166 => "gray",
            178..=211 => "silver",
            234.. => "white",
            _ => "",
        };
    }
    if d < 28 || d * 100 < v * 14 || v < 62 {
        return "";
    }
    let hue = if v == r {
        (60 * (g - b) / d).rem_euclid(360)
    } else if v == g {
        120 + 60 * (b - r) / d
    } else {
        240 + 60 * (r - g) / d
    };
    match hue {
        0..=10 | 350..=359 if g > 145 && b > 145 => "pink",
        0..=12 | 349..=359 => "red",
        13..=39 if v <= 170 => "brown",
        16..=34 if v >= 185 => "orange",
        37..=46 if d * 100 < v * 85 => "yellow",
        37..=46 => "amber",
        48..=52 if d * 100 >= v * 80 => "gold",
        48..=68 => "yellow",
        74..=126 if v > 212 && d * 100 > v * 85 => "lime",
        91..=155 => "green",
        161..=187 if v <= 165 => "teal",
        162..=176 if v >= 180 => "turquoise",
        178..=193 if v >= 180 => "cyan",
        207..=244 if v <= 138 => "navy",
        201..=244 if v >= 151 => "blue",
        249..=273 if v <= 155 => "indigo",
        261..=297 if v >= 184 => "violet",
        275..=304 if v < 184 => "purple",
        298..=322 if v >= 184 && d * 100 > v * 70 => "magenta",
        307..=346 if v >= 180 => "pink",
        _ => "",
    }
}

fn matches_fill(rgb: &[u8], w: usize, h: usize, color: &str, x: u16, y: u16) -> bool {
    let color = if color == "grey" { "gray" } else { color };
    let x = (usize::from(x) * w + 500) / 1000;
    let y = (usize::from(y) * h + 500) / 1000;
    let (dx, dy) = ((w / 56).max(8), (h / 80).max(6));
    if color.is_empty() || x < dx || y < dy || x + dx >= w || y + dy >= h {
        return false;
    }
    let at = |i: usize, j: usize| {
        let offset = 3 * (j * w + i);
        bucket(&rgb[offset..offset + 3])
    };
    // The exact center may be text. Require a majority across the patch
    // and substantial fill on all four sides, not a glyph or adjacent swatch.
    let neutral = matches!(color, "white" | "gray" | "silver" | "black");
    let mut halves = [0; 4];
    let mut chromatic = 0;
    for j in y - dy..y + dy {
        for i in x - dx..x + dx {
            let pixel = at(i, j);
            if pixel == color {
                halves[usize::from(i >= x)] += 1;
                halves[2 + usize::from(j >= y)] += 1;
            } else if !matches!(pixel, "" | "white" | "gray" | "silver" | "black") {
                chromatic += 1;
            }
        }
    }
    let area = 4 * dx * dy;
    if (halves[0] + halves[1]) * 100 < area * 55 || halves.iter().any(|&n| n * 5 < area) {
        return false;
    }
    if !neutral {
        return true;
    }
    // Avoid matching the page background or white text on a colored button.
    // Look for a contrasting boundary above AND below the proposed center.
    chromatic * 20 < area
        && (2..=8).any(|step| {
            let gap = dy * step;
            y >= gap
                && y + gap < h
                && [y - gap, y + gap].iter().all(|&row| {
                    (x - dx..x + dx)
                        .filter(|&col| at(col, row) != color)
                        .count()
                        * 3
                        >= 4 * dx
                })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CARD: &[u8] = include_bytes!("../../../../tests/fixtures/point-card.jpg");

    #[test]
    fn color_matches_button_fill_under_the_label() {
        assert!(verify(CARD, "blue", 750, 250));
        assert!(verify(CARD, "green", 750, 780));
        for (x, y, wrong) in [
            (750, 250, "green"),
            (750, 780, "blue"),
            (750, 250, "white"),
            (750, 780, "gray"),
            (500, 500, "blue"),
            (540, 830, "white"),
        ] {
            assert!(!verify(CARD, wrong, x, y));
        }
        assert!(!verify(CARD, "blue", 1001, 250));
        assert!(!verify(&CARD[..80], "blue", 750, 250));
        assert!(!verify(&vec![0; 360 * 1024 + 1], "blue", 750, 250));
    }

    #[test]
    fn observed_missing_green_predictions_fail_both_independent_checks() {
        // On the private GPU a missing green control occasionally yielded
        // the yellow Reset control. Reject even if a future label filter changes.
        let card = include_bytes!("../../../../tests/fixtures/point-no_edit.jpg");
        for (x, y) in [(243, 785), (244, 787), (250, 780)] {
            let output = format!(r#"{{"point_2d":[{x},{y}],"label":"Reset"}}"#);
            assert!(super::super::parse_point(&output).is_err());
            assert!(!verify(card, "green", x, y));
        }
        let card = include_bytes!("../../../../tests/fixtures/point-no_start.jpg");
        assert!(!verify(card, "blue", 750, 780));
    }

    #[test]
    fn rejects_mixed_fills_and_neutral_backgrounds() {
        assert_eq!(bucket(&[188, 230, 203]), "green");
        assert_eq!(bucket(&[18, 97, 214]), "blue");
        let mut image = [255; 3 * 96 * 96];
        assert!(!matches_fill(&image, 96, 96, "white", 500, 500));
        for row in 38..58 {
            for col in 28..68 {
                let offset = (row * 96 + col) * 3;
                image[offset..offset + 3].fill(129);
            }
        }
        assert!(matches_fill(&image, 96, 96, "grey", 500, 500));
        assert!(!matches_fill(&image, 96, 96, "green", 500, 500));
        for (i, pixel) in image.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            pixel.copy_from_slice(if i % 96 < 48 {
                &[188, 230, 203]
            } else {
                &[18, 97, 214]
            });
        }
        for color in ["blue", "green", "gray", "white", "unknown", ""] {
            assert!(!matches_fill(&image, 96, 96, color, 500, 500));
        }
    }
}
