//! Look profile schema, YAML loading, and CLI override merging.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoExposureConfig {
    pub enabled: bool,
    pub target_key: f32,
    pub night_target_key: f32,
    pub highkey_target_key: f32,
    pub max_ev_boost: f32,
    pub max_ev_cut: f32,
    pub highlight_protect: f32,
    pub ev_bias: f32,
}

impl Default for AutoExposureConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            target_key: 0.18,
            night_target_key: 0.09,
            highkey_target_key: 0.23,
            max_ev_boost: 2.5,
            max_ev_cut: -2.0,
            highlight_protect: 0.85,
            ev_bias: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WhiteBalanceConfig {
    pub auto_correct_strength: f32,
    pub temp_shift: f32,
    pub tint_shift: f32,
}

impl Default for WhiteBalanceConfig {
    fn default() -> Self {
        Self {
            auto_correct_strength: 0.30,
            temp_shift: 0.0,
            tint_shift: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ToneConfig {
    pub contrast: f32,
    pub shadow_lift: f32,
    pub highlights: f32,
    pub dehaze: f32,
    pub highlight_rolloff: f32,
    pub black_point: f32,
    pub matte_lift: f32,
    pub micro_contrast: f32,
}

impl Default for ToneConfig {
    fn default() -> Self {
        Self {
            contrast: 1.08,
            shadow_lift: 0.0,
            highlights: 0.0,
            dehaze: 0.0,
            highlight_rolloff: 0.35,
            black_point: 0.0,
            matte_lift: 0.02,
            micro_contrast: 0.10,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SplitToneConfig {
    pub shadow_hue: f32,
    pub shadow_sat: f32,
    pub midtone_hue: f32,
    pub midtone_sat: f32,
    pub highlight_hue: f32,
    pub highlight_sat: f32,
    pub balance: f32,
}

impl Default for SplitToneConfig {
    fn default() -> Self {
        Self {
            shadow_hue: 205.0,
            shadow_sat: 0.08,
            midtone_hue: 35.0,
            midtone_sat: 0.0,
            highlight_hue: 40.0,
            highlight_sat: 0.06,
            balance: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HSLBand {
    pub hue_shift: f32,
    pub sat_scale: f32,
    pub lum_shift: f32,
}

impl Default for HSLBand {
    fn default() -> Self {
        Self {
            hue_shift: 0.0,
            sat_scale: 1.0,
            lum_shift: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorConfig {
    pub saturation: f32,
    pub vibrance: f32,
    pub color_density: f32,
    pub skin_protect: f32,
    pub hsl: BTreeMap<String, HSLBand>,
}

impl Default for ColorConfig {
    fn default() -> Self {
        let mut hsl = BTreeMap::new();
        for name in ["red", "orange", "yellow", "green", "cyan", "blue"] {
            hsl.insert(name.to_string(), HSLBand::default());
        }
        Self {
            saturation: 1.0,
            vibrance: 0.05,
            color_density: 0.15,
            skin_protect: 0.65,
            hsl,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OpticsConfig {
    pub halation_strength: f32,
    pub halation_threshold: f32,
    pub halation_radius: f32,
    pub bloom_strength: f32,
    pub bloom_radius: f32,
    pub grain_amount: f32,
    pub grain_size: f32,
    pub vignette_strength: f32,
    pub output_sharpen: f32,
}

impl Default for OpticsConfig {
    fn default() -> Self {
        Self {
            halation_strength: 0.15,
            halation_threshold: 0.78,
            halation_radius: 14.0,
            bloom_strength: 0.08,
            bloom_radius: 28.0,
            grain_amount: 0.022,
            grain_size: 1.15,
            vignette_strength: 0.18,
            output_sharpen: 0.15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CalibrationConfig {
    /// Lightroom-style RGB primary calibration shifts (-100..+100)
    pub red_hue: f32,
    pub red_sat: f32,
    pub green_hue: f32,
    pub green_sat: f32,
    pub blue_hue: f32,
    pub blue_sat: f32,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            red_hue: 0.0,
            red_sat: 0.0,
            green_hue: 0.0,
            green_sat: 0.0,
            blue_hue: 0.0,
            blue_sat: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ToneCurvesConfig {
    /// Control points in [0..255] space, e.g. [[0, 21], [63, 64], [255, 255]].
    /// Empty = identity (no curve applied).
    pub master: Vec<[f32; 2]>,
    pub red: Vec<[f32; 2]>,
    pub green: Vec<[f32; 2]>,
    pub blue: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalMaskConfig {
    /// Luminance-aware top sky gradient EV adjustment (-1.5 .. +0.5)
    pub sky_ev: f32,
    /// Sky gradient temperature shift (-0.3 cooler blue .. +0.3 warmer golden)
    pub sky_temp: f32,
    /// Vertical extent of sky gradient from top (0.15 .. 0.65, default 0.42)
    pub sky_end_y: f32,
    /// Radial subject spotlight center X (0.0..1.0, default 0.5)
    pub subject_cx: f32,
    /// Radial subject spotlight center Y (0.0..1.0, default 0.52)
    pub subject_cy: f32,
    /// Radial subject spotlight radius (0.10..0.60, default 0.28)
    pub subject_radius: f32,
    /// Radial subject EV dodge (-0.5 .. +1.2)
    pub subject_ev: f32,
    /// Radial subject warmth shift (-0.2 .. +0.2)
    pub subject_warmth: f32,
    /// Bottom foreground gradient EV burn (-1.2 .. +0.5, funnels the eye up toward the focal point)
    pub fg_ev: f32,
    /// Vertical start of bottom foreground gradient (0.45 .. 0.90, default 0.65 -> fades from 0.65 to 1.0)
    pub fg_start_y: f32,
    /// Inverse-subject background burn (-1.8 .. 0.0, darkens everything outside subject radius to tame bright bokeh walls & create low-key cinema depth)
    pub bg_ev: f32,
}

impl Default for LocalMaskConfig {
    fn default() -> Self {
        Self {
            sky_ev: 0.0,
            sky_temp: 0.0,
            sky_end_y: 0.42,
            subject_cx: 0.5,
            subject_cy: 0.52,
            subject_radius: 0.28,
            subject_ev: 0.0,
            subject_warmth: 0.0,
            fg_ev: 0.0,
            fg_start_y: 0.65,
            bg_ev: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GeometryConfig {
    /// Horizon/vertical straightening angle in degrees (-8.0..+8.0; positive = clockwise, negative = counter-clockwise).
    /// Automatically applies exact aspect-preserving inscribed crop with zero black corners.
    pub rotate_deg: f32,
}

impl Default for GeometryConfig {
    fn default() -> Self {
        Self { rotate_deg: 0.0 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NeuralColorConfig {
    /// Path to the pixel-aligned semantic AI recolor guide (e.g., Nano Banana output).
    pub guide_path: String,
    /// Path to the exact base preview image fed into the AI recolor model (to compute exact ΔOKLab).
    pub base_path: String,
    /// Overall strength of the semantic OKLab chroma/color delta (0.0 = off, 0.78 = default, 1.0 = full).
    pub strength: f32,
    /// Fraction of broad low-frequency lighting/contrast delta (ΔL_low) to transfer alongside chroma (0.0..1.0).
    pub luma_strength: f32,
}

impl Default for NeuralColorConfig {
    fn default() -> Self {
        Self {
            guide_path: String::new(),
            base_path: String::new(),
            strength: 0.0,
            luma_strength: 0.62,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LookProfile {
    pub name: String,
    pub description: String,
    pub auto_exposure: AutoExposureConfig,
    pub white_balance: WhiteBalanceConfig,
    pub calibration: CalibrationConfig,
    pub tone: ToneConfig,
    pub curves: ToneCurvesConfig,
    pub split_tone: SplitToneConfig,
    pub color: ColorConfig,
    pub optics: OpticsConfig,
    pub local: LocalMaskConfig,
    pub geometry: GeometryConfig,
    pub neural: NeuralColorConfig,
}

impl Default for LookProfile {
    fn default() -> Self {
        Self {
            name: "neutral_film".to_string(),
            description: "Clean, scene-referred filmic baseline.".to_string(),
            auto_exposure: AutoExposureConfig::default(),
            white_balance: WhiteBalanceConfig::default(),
            calibration: CalibrationConfig::default(),
            tone: ToneConfig::default(),
            curves: ToneCurvesConfig::default(),
            split_tone: SplitToneConfig::default(),
            color: ColorConfig::default(),
            optics: OpticsConfig::default(),
            local: LocalMaskConfig::default(),
            geometry: GeometryConfig::default(),
            neural: NeuralColorConfig::default(),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct LookOverrides {
    pub ev: Option<f32>,
    pub temp: Option<f32>,
    pub tint: Option<f32>,
    pub contrast: Option<f32>,
    pub matte: Option<f32>,
    pub halation: Option<f32>,
    pub grain: Option<f32>,
}

pub fn looks_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("AUTOLAB_LOOKS_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return p;
        }
    }
    let default_project = PathBuf::from("/root/Projects/autolab/looks");
    if default_project.is_dir() {
        return default_project;
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1) {
            let candidate = ancestor.join("looks");
            if candidate.is_dir() {
                return candidate;
            }
        }
    }
    PathBuf::from("looks")
}

pub fn list_builtin_looks() -> BTreeMap<String, PathBuf> {
    let mut map = BTreeMap::new();
    let dir = looks_dir();
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("yaml") {
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    map.insert(stem.to_string(), path);
                }
            }
        }
    }
    map
}

pub fn load_look(name_or_path: &str, overrides: &LookOverrides) -> Result<LookProfile> {
    let candidate = Path::new(name_or_path);
    let yaml_path = if candidate.exists() && candidate.is_file() {
        candidate.to_path_buf()
    } else {
        let builtins = list_builtin_looks();
        match builtins.get(name_or_path) {
            Some(p) => p.clone(),
            None => {
                let avail: Vec<String> = builtins.keys().cloned().collect();
                bail!(
                    "Look '{}' not found. Built-in looks: {}",
                    name_or_path,
                    avail.join(", ")
                );
            }
        }
    };

    let content = fs::read_to_string(&yaml_path)
        .with_context(|| format!("Failed to read look file {}", yaml_path.display()))?;
    let mut profile: LookProfile = serde_yaml::from_str(&content)
        .with_context(|| format!("Failed to parse YAML in {}", yaml_path.display()))?;

    if let Some(v) = overrides.ev {
        profile.auto_exposure.ev_bias = v;
    }
    if let Some(v) = overrides.temp {
        profile.white_balance.temp_shift = v;
    }
    if let Some(v) = overrides.tint {
        profile.white_balance.tint_shift = v;
    }
    if let Some(v) = overrides.contrast {
        profile.tone.contrast = v;
    }
    if let Some(v) = overrides.matte {
        profile.tone.matte_lift = v;
    }
    if let Some(v) = overrides.halation {
        profile.optics.halation_strength = v;
    }
    if let Some(v) = overrides.grain {
        profile.optics.grain_amount = v;
    }

    Ok(profile)
}
