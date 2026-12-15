//! Zero-dependency Lightroom `.xmp` preset parser -> `autolab` `LookProfile`.

use crate::config::{HSLBand, LookProfile};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

fn parse_xmp_attrs(xml: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let bytes = xml.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        // Look for `crs:Key="Value"`
        if bytes[i..].starts_with(b"crs:") {
            let start = i + 4;
            let mut eq = start;
            while eq < bytes.len() && bytes[eq] != b'=' && bytes[eq] != b'>' && bytes[eq] != b' ' {
                eq += 1;
            }
            if eq + 1 < bytes.len() && bytes[eq] == b'=' && bytes[eq + 1] == b'"' {
                let key = &xml[start..eq];
                let val_start = eq + 2;
                if let Some(rel_end) = xml[val_start..].find('"') {
                    let val = &xml[val_start..val_start + rel_end];
                    map.insert(key.to_string(), val.to_string());
                    i = val_start + rel_end + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    map
}

fn parse_curve_points(xml: &str, tag_name: &str) -> Vec<[f32; 2]> {
    let open = format!("<crs:{}>", tag_name);
    let close = format!("</crs:{}>", tag_name);
    let Some(s) = xml.find(&open) else {
        return Vec::new();
    };
    let rest = &xml[s + open.len()..];
    let Some(e) = rest.find(&close) else {
        return Vec::new();
    };
    let block = &rest[..e];
    let mut pts = Vec::new();
    let mut pos = 0;
    while let Some(li_s) = block[pos..].find("<rdf:li>") {
        let content_start = pos + li_s + 8;
        if let Some(li_e) = block[content_start..].find("</rdf:li>") {
            let text = block[content_start..content_start + li_e].trim();
            let mut parts = text.split(',');
            if let (Some(xs), Some(ys)) = (parts.next(), parts.next()) {
                if let (Ok(x), Ok(y)) = (xs.trim().parse::<f32>(), ys.trim().parse::<f32>()) {
                    pts.push([x, y]);
                }
            }
            pos = content_start + li_e + 9;
        } else {
            break;
        }
    }
    // Ignore trivial identity curve [[0,0], [255,255]]
    if pts.len() == 2 && pts[0] == [0.0, 0.0] && pts[1] == [255.0, 255.0] {
        return Vec::new();
    }
    pts
}

fn get_f32(map: &HashMap<String, String>, key: &str) -> f32 {
    map.get(key)
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(0.0)
}

/// Convert a Lightroom `.xmp` preset file into an `autolab` `LookProfile`.
pub fn import_xmp_file(path: &Path, name_override: Option<&str>) -> Result<LookProfile> {
    let xml = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read XMP file {}", path.display()))?;
    let attrs = parse_xmp_attrs(&xml);

    let default_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("imported_xmp")
        .to_ascii_lowercase()
        .replace(' ', "_")
        .replace('-', "_");
    let name = name_override.unwrap_or(&default_name).to_string();

    let mut prof = LookProfile::default();
    prof.name = name;
    prof.description = format!(
        "Imported from Lightroom XMP preset ({}).",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("preset.xmp")
    );

    // Keep auto-exposure gentle & mood-respecting
    prof.auto_exposure.enabled = true;
    prof.auto_exposure.target_key = 0.165;
    prof.auto_exposure.night_target_key = 0.05;
    prof.auto_exposure.highlight_protect = 0.90;
    prof.auto_exposure.ev_bias = (get_f32(&attrs, "Exposure2012") * 0.5).clamp(-0.6, 0.6);

    // Damped WB so XMP color mood survives
    prof.white_balance.auto_correct_strength = 0.15;
    prof.white_balance.temp_shift = 0.0;
    prof.white_balance.tint_shift = 0.0;

    // Camera Calibration Primaries (direct 1:1!)
    prof.calibration.red_hue = get_f32(&attrs, "RedHue");
    prof.calibration.red_sat = get_f32(&attrs, "RedSaturation");
    prof.calibration.green_hue = get_f32(&attrs, "GreenHue");
    prof.calibration.green_sat = get_f32(&attrs, "GreenSaturation");
    prof.calibration.blue_hue = get_f32(&attrs, "BlueHue");
    prof.calibration.blue_sat = get_f32(&attrs, "BlueSaturation");

    // Tone shaping
    let lr_contrast = get_f32(&attrs, "Contrast2012"); // -100..+100
    let lr_highlights = get_f32(&attrs, "Highlights2012"); // -100..+100
    let lr_shadows = get_f32(&attrs, "Shadows2012"); // -100..+100
    let lr_blacks = get_f32(&attrs, "Blacks2012"); // -100..+100
    let lr_clarity = get_f32(&attrs, "Clarity2012"); // -100..+100

    prof.tone.contrast = (1.0 + lr_contrast * 0.0025).clamp(0.82, 1.25);
    prof.tone.shadow_lift = (lr_shadows * 0.0035).clamp(-0.25, 0.35);
    prof.tone.highlight_rolloff = ((-lr_highlights) * 0.0065).clamp(0.10, 0.75);
    prof.tone.black_point = if lr_blacks < 0.0 {
        ((-lr_blacks) * 0.0006).clamp(0.0, 0.03)
    } else {
        0.0
    };
    prof.tone.micro_contrast = (lr_clarity * 0.006).clamp(-0.20, 0.25);
    // Matte toe is carried cleanly by ToneCurvePV2012 if present; otherwise gentle default
    prof.tone.matte_lift = 0.0;

    // Exact Lightroom PV2012 Tone Curves
    prof.curves.master = parse_curve_points(&xml, "ToneCurvePV2012");
    prof.curves.red = parse_curve_points(&xml, "ToneCurvePV2012Red");
    prof.curves.green = parse_curve_points(&xml, "ToneCurvePV2012Green");
    prof.curves.blue = parse_curve_points(&xml, "ToneCurvePV2012Blue");

    // Split Toning / Color Grading wheels
    prof.split_tone.shadow_hue = get_f32(&attrs, "SplitToningShadowHue");
    prof.split_tone.shadow_sat = (get_f32(&attrs, "SplitToningShadowSaturation") / 100.0).clamp(0.0, 0.35);
    prof.split_tone.highlight_hue = get_f32(&attrs, "SplitToningHighlightHue");
    prof.split_tone.highlight_sat = (get_f32(&attrs, "SplitToningHighlightSaturation") / 100.0).clamp(0.0, 0.35);
    prof.split_tone.midtone_hue = get_f32(&attrs, "ColorGradeMidtoneHue");
    prof.split_tone.midtone_sat = (get_f32(&attrs, "ColorGradeMidtoneSat") / 100.0).clamp(0.0, 0.25);
    prof.split_tone.balance = (get_f32(&attrs, "SplitToningBalance") / 100.0).clamp(-0.5, 0.5);

    // Global Color & 6-Axis HSL (Lightroom uses Aqua for Cyan)
    prof.color.saturation = (1.0 + get_f32(&attrs, "Saturation") * 0.006).clamp(0.5, 1.4);
    prof.color.vibrance = (get_f32(&attrs, "Vibrance") * 0.008).clamp(-0.3, 0.4);
    prof.color.color_density = 0.18;
    prof.color.skin_protect = 0.72;

    let band_map = [
        ("red", "Red"),
        ("orange", "Orange"),
        ("yellow", "Yellow"),
        ("green", "Green"),
        ("cyan", "Aqua"),
        ("blue", "Blue"),
    ];
    for (band_key, lr_name) in band_map {
        let h = get_f32(&attrs, &format!("HueAdjustment{}", lr_name)) * 0.35;
        let s = (1.0 + get_f32(&attrs, &format!("SaturationAdjustment{}", lr_name)) * 0.008)
            .clamp(0.15, 1.5);
        let l = (get_f32(&attrs, &format!("LuminanceAdjustment{}", lr_name)) * 0.0022)
            .clamp(-0.22, 0.22);
        prof.color.hsl.insert(
            band_key.to_string(),
            HSLBand {
                hue_shift: (h * 10.0).round() / 10.0,
                sat_scale: (s * 100.0).round() / 100.0,
                lum_shift: (l * 1000.0).round() / 1000.0,
            },
        );
    }

    // Optics: Grain + subtle bloom when Clarity < 0
    let lr_grain = get_f32(&attrs, "GrainAmount");
    let lr_grain_size = get_f32(&attrs, "GrainSize");
    prof.optics.grain_amount = (lr_grain * 0.00055).clamp(0.0, 0.045);
    prof.optics.grain_size = (1.0 + lr_grain_size * 0.012).clamp(1.0, 1.8);
    if lr_clarity < 0.0 {
        prof.optics.bloom_strength = ((-lr_clarity) * 0.010).clamp(0.04, 0.18);
        prof.optics.halation_strength = ((-lr_clarity) * 0.012).clamp(0.06, 0.22);
    } else {
        prof.optics.bloom_strength = 0.04;
        prof.optics.halation_strength = 0.06;
    }
    let vig = get_f32(&attrs, "PostCropVignetteAmount");
    prof.optics.vignette_strength = if vig < 0.0 {
        ((-vig) * 0.008).clamp(0.0, 0.35)
    } else {
        0.14
    };
    prof.optics.output_sharpen = 0.12;

    Ok(prof)
}
