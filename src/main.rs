//! autolab: Zero-touch, CLI-native, pure-Rust RAW darkroom for Sony ARW -> final edit.

mod analyzer;
mod color_science;
mod config;
mod demo;
mod image_buf;
mod io_raw;
mod kitty;
mod pipeline;
mod xmp;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use config::{list_builtin_looks, load_look, LookOverrides, LookProfile};
use image_buf::{linear_to_srgb_buf, RgbBuffer};
use io_raw::{is_supported_path, load_image, load_preview_linear, save_image};
use kitty::{
    clear_via_rawcat, display_image_via_rawcat, make_comparison_image, make_grid_2x2,
    preview_file_via_rawcat, rgb_buf_to_image,
};
use pipeline::process_image;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;
use walkdir::WalkDir;

#[derive(Parser)]
#[command(
    name = "autolab",
    version,
    about = "Zero-touch, CLI-native, pure-Rust RAW darkroom for Sony ARW -> final edit.\n\nQuick usage:\n  autolab .              Automatic mode: zero-touch process current dir -> ./edits\n  autolab -i .           Interactive mode: fzf + rawcat browser (1-6 looks, Tab select, Enter export)\n  autolab                Interactive mode on current dir"
)]
struct Cli {
    /// Directory or RAW file to process automatically (or browse with -i / --interactive)
    #[arg(value_name = "TARGET")]
    target: Option<PathBuf>,

    /// Launch interactive browser/preview mode instead of automatic batch export
    #[arg(short = 'i', long = "interactive")]
    interactive: bool,

    /// Look profile for `autolab .` or `autolab -i .` (default: kohki)
    #[arg(short = 'l', long = "look", default_value = "kohki")]
    look: String,

    /// Output directory for `autolab .` or `autolab -i .` (default: ./edits)
    #[arg(short = 'o', long = "output", default_value = "./edits")]
    output: PathBuf,

    /// Optional max pixel dimension on export (e.g. 2048 for IG)
    #[arg(long = "max-edge")]
    max_edge: Option<u32>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Interactive fzf + rawcat browser: preview, compare looks, Tab-select keepers, Enter to export
    #[command(visible_alias = "b")]
    Browse {
        /// Directory to browse (defaults to current directory)
        #[arg(default_value = ".")]
        dir: PathBuf,
        /// Look applied when you press Enter to export selected files
        #[arg(short, long, default_value = "kohki")]
        look: String,
        /// Output directory for exported edits
        #[arg(short, long, default_value = "./edits")]
        output: PathBuf,
        /// Optional max pixel dimension on export (e.g. 2048 for IG)
        #[arg(long)]
        max_edge: Option<u32>,
    },

    /// Render a 2x2 grid comparing all 4 built-in looks on a single photo
    #[command(visible_aliases = ["g", "shootout"])]
    Grid {
        path: PathBuf,
        #[arg(long, default_value_t = 960)]
        max_width: u32,
        #[arg(long)]
        no_wait: bool,
        #[arg(long)]
        tmux: bool,
        #[arg(long)]
        no_tmux: bool,
    },

    /// List available built-in look profiles
    #[command(visible_alias = "l")]
    Looks,

    /// Analyze a Sony ARW (or image) without writing an output file
    #[command(visible_alias = "i")]
    Inspect {
        path: PathBuf,
        #[arg(short, long, default_value = "neutral_film")]
        look: String,
        #[arg(long)]
        half_size: bool,
        #[arg(long)]
        json_out: bool,
    },

    /// Process one or more Sony ARW files (or directories) straight to final edits
    #[command(visible_aliases = ["r", "run", "edit"])]
    Process {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(short, long, default_value = "./edits")]
        output: PathBuf,
        #[arg(short, long, default_value = "kohki")]
        look: String,
        #[arg(short, long)]
        recursive: bool,
        #[arg(long, default_value = "jpeg")]
        format: String,
        #[arg(long, default_value_t = 94)]
        quality: u8,
        #[arg(long)]
        max_edge: Option<u32>,
        #[arg(long)]
        half_size: bool,
        #[arg(long)]
        linear_cache: Option<PathBuf>,
        #[arg(long)]
        workers: Option<usize>,
        #[arg(long)]
        min_sharpness: Option<f32>,
        #[arg(long)]
        sidecar: bool,
        #[arg(long)]
        report: Option<PathBuf>,
        #[arg(long, allow_hyphen_values = true)]
        ev: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        temp: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        tint: Option<f32>,
        #[arg(long)]
        contrast: Option<f32>,
        #[arg(long)]
        matte: Option<f32>,
        #[arg(long)]
        halation: Option<f32>,
        #[arg(long)]
        grain: Option<f32>,
    },

    /// Render a Sony ARW (or image) inline in Kitty terminal over SSH
    #[command(visible_alias = "p")]
    Preview {
        path: PathBuf,
        #[arg(short, long, default_value = "kohki")]
        look: String,
        #[arg(long)]
        compare: bool,
        #[arg(long, default_value_t = 640)]
        max_width: u32,
        #[arg(long)]
        cols: Option<u32>,
        #[arg(long)]
        full_res: bool,
        #[arg(long)]
        tmux: bool,
        #[arg(long)]
        no_tmux: bool,
        #[arg(long)]
        no_wait: bool,
        #[arg(long, allow_hyphen_values = true)]
        ev: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        temp: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        tint: Option<f32>,
        #[arg(long)]
        contrast: Option<f32>,
        #[arg(long)]
        matte: Option<f32>,
        #[arg(long)]
        halation: Option<f32>,
        #[arg(long)]
        grain: Option<f32>,
    },

    /// Clear all Kitty terminal graphics from the screen
    #[command(visible_alias = "c")]
    Clear {
        #[arg(long)]
        tmux: bool,
        #[arg(long)]
        no_tmux: bool,
    },

    /// Import a Lightroom .xmp preset into an autolab YAML look profile
    #[command(name = "import-xmp")]
    ImportXmp {
        /// Path to a Lightroom .xmp preset file
        xmp_path: PathBuf,
        /// Optional name for the resulting look (defaults to filename stem)
        #[arg(short, long)]
        name: Option<String>,
        /// Output YAML path (defaults to autolab's looks/<name>.yaml)
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Generate a synthetic twilight street scene and render all built-in looks
    Demo {
        #[arg(short, long, default_value = "./autolab_demo")]
        output: PathBuf,
    },
}

#[derive(Debug, Serialize)]
struct ProcessRecord {
    source: String,
    look: String,
    is_raw: bool,
    elapsed_ms: f64,
    analysis: analyzer::SceneAnalysis,
    metadata: io_raw::ImageMetadata,
    status: String,
    output: Option<String>,
    output_size: Option<[u32; 2]>,
}

fn hash_seed(name: &str) -> u64 {
    let mut h = DefaultHasher::new();
    name.hash(&mut h);
    h.finish()
}

fn collect_inputs(inputs: &[PathBuf], recursive: bool) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for item in inputs {
        if item.is_file() {
            if is_supported_path(item) {
                files.push(item.clone());
            }
        } else if item.is_dir() {
            if !recursive {
                // Fast path: std::fs::read_dir checks extension on filename without extra stat() syscalls
                let mut dir_files: Vec<PathBuf> = std::fs::read_dir(item)
                    .into_iter()
                    .flatten()
                    .filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| is_supported_path(p))
                    .collect();
                dir_files.sort();
                files.extend(dir_files);
            } else {
                let mut dir_files: Vec<PathBuf> = WalkDir::new(item)
                    .into_iter()
                    .filter_map(|e| e.ok())
                    .map(|e| e.into_path())
                    .filter(|p| is_supported_path(p) && p.is_file())
                    .collect();
                dir_files.sort();
                files.extend(dir_files);
            }
        }
    }
    files
}

fn read_linear_cache(path: &Path) -> Option<RgbBuffer> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 8 {
        return None;
    }
    let w = u32::from_le_bytes(bytes[0..4].try_into().ok()?) as usize;
    let h = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    let expected = 8usize.checked_add(w.checked_mul(h)?.checked_mul(12)?)?;
    if bytes.len() != expected || w == 0 || h == 0 {
        return None;
    }
    let mut data = Vec::with_capacity(w * h * 3);
    for chunk in bytes[8..].chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Some(RgbBuffer::from_vec(w, h, data))
}

fn write_linear_cache(path: &Path, buf: &RgbBuffer) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut bytes = Vec::with_capacity(8 + buf.data.len() * 4);
    bytes.extend_from_slice(&(buf.width as u32).to_le_bytes());
    bytes.extend_from_slice(&(buf.height as u32).to_le_bytes());
    for &v in &buf.data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let tmp = path.with_extension(format!("lin.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &bytes).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

fn process_single(
    src_path: &Path,
    out_dir: &Path,
    look: &LookProfile,
    fmt: &str,
    quality: u8,
    max_edge: Option<u32>,
    half_size: bool,
    min_sharpness: Option<f32>,
    write_sidecar: bool,
    linear_cache: Option<&Path>,
) -> Result<ProcessRecord> {
    let t0 = Instant::now();
    let (linear_rgb, is_raw, metadata) = if let Some(buf) = linear_cache.and_then(read_linear_cache) {
        let fname = src_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("image")
            .to_string();
        let ext = src_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let meta = crate::io_raw::ImageMetadata {
            filename: fname,
            extension: ext,
            make: None,
            model: None,
            decoded_shape: [buf.height, buf.width],
        };
        (buf, crate::io_raw::is_raw_path(src_path), meta)
    } else {
        let loaded = load_image(src_path, half_size)?;
        let buf = if let Some(me) = max_edge {
            loaded.linear_rgb.downsample_to_max_edge(me as usize)
        } else {
            loaded.linear_rgb
        };
        if let Some(cp) = linear_cache {
            write_linear_cache(cp, &buf);
        }
        (buf, loaded.is_raw, loaded.metadata)
    };
    let seed = hash_seed(&metadata.filename);
    let result = process_image(&linear_rgb, look, seed);
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;

    if let Some(min_sh) = min_sharpness {
        if result.analysis.sharpness_score < min_sh {
            return Ok(ProcessRecord {
                source: src_path.display().to_string(),
                look: look.name.clone(),
                is_raw,
                elapsed_ms,
                analysis: result.analysis,
                metadata,
                status: "skipped_blurry".to_string(),
                output: None,
                output_size: None,
            });
        }
    }

    let ext = match fmt.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => "jpg",
        "png" => "png",
        "tif" | "tiff" => "tiff",
        other => bail!("Unsupported format: {}", other),
    };
    let stem = src_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    let out_path = out_dir.join(format!("{}_{}.{}", stem, look.name, ext));
    let (ow, oh) = save_image(&result.srgb, &out_path, fmt, quality, max_edge)?;

    let rec = ProcessRecord {
        source: src_path.display().to_string(),
        look: look.name.clone(),
        is_raw,
        elapsed_ms,
        analysis: result.analysis,
        metadata,
        status: "processed".to_string(),
        output: Some(out_path.display().to_string()),
        output_size: Some([ow, oh]),
    };

    if write_sidecar {
        let sidecar = out_path.with_extension("autolab.json");
        std::fs::write(&sidecar, serde_json::to_string_pretty(&rec)?)?;
    }

    Ok(rec)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let command = match cli.command {
        Some(cmd) => cmd,
        None => match (cli.target, cli.interactive) {
            // `autolab` (no args) or `autolab -i` -> Interactive browser on `.`
            (None, _) => Commands::Browse {
                dir: PathBuf::from("."),
                look: cli.look,
                output: cli.output,
                max_edge: cli.max_edge,
            },
            // `autolab -i <file>` -> Interactive compare preview; `autolab -i <dir>` -> Interactive browser
            (Some(target), true) => {
                if target.is_file() {
                    Commands::Preview {
                        path: target,
                        look: cli.look,
                        compare: true,
                        max_width: 640,
                        cols: None,
                        full_res: false,
                        tmux: false,
                        no_tmux: false,
                        no_wait: false,
                        ev: None,
                        temp: None,
                        tint: None,
                        contrast: None,
                        matte: None,
                        halation: None,
                        grain: None,
                    }
                } else {
                    Commands::Browse {
                        dir: target,
                        look: cli.look,
                        output: cli.output,
                        max_edge: cli.max_edge,
                    }
                }
            }
            // `autolab .` or `autolab <dir_or_file>` -> AUTOMATIC zero-touch batch processing!
            (Some(target), false) => Commands::Process {
                inputs: vec![target],
                output: cli.output,
                look: cli.look,
                recursive: false,
                format: "jpeg".to_string(),
                quality: 94,
                max_edge: cli.max_edge,
                half_size: false,
                linear_cache: None,
                workers: None,
                min_sharpness: None,
                sidecar: false,
                report: None,
                ev: None,
                temp: None,
                tint: None,
                contrast: None,
                matte: None,
                halation: None,
                grain: None,
            },
        },
    };

    match command {
        Commands::Browse {
            dir,
            look,
            output,
            max_edge,
        } => {
            let fzf_bin = which::which("fzf")
                .map_err(|_| anyhow::anyhow!("`fzf` is required for `autolab browse`."))?;
            let files = collect_inputs(&[dir.clone()], false);
            if files.is_empty() {
                bail!("No supported RAW or image files found in {}", dir.display());
            }

            let mut child = Command::new(fzf_bin)
                .args([
                    "--multi",
                    "--no-input",
                    "--preview=rawcat -w 640 {}",
                    "--preview-window=right:80%",
                    &format!(
                        "--header=j/k: move | Space/Tab: select | Enter: export ({}) -> {} | q: quit\n1:RAW  2:kohki  3:mighty  4:halsbana  5:neutral  6:2x2 grid",
                        look,
                        output.display()
                    ),
                    "--bind=j:down,k:up,q:abort,space:toggle+down",
                    "--bind=1:change-preview(rawcat -w 640 {})",
                    "--bind=2:change-preview(autolab preview {} -l kohki --compare --no-wait)",
                    "--bind=3:change-preview(autolab preview {} -l mighty --compare --no-wait)",
                    "--bind=4:change-preview(autolab preview {} -l halsbana --compare --no-wait)",
                    "--bind=5:change-preview(autolab preview {} -l neutral_film --compare --no-wait)",
                    "--bind=6:change-preview(autolab grid {} --no-wait)",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?;

            if let Some(mut stdin) = child.stdin.take() {
                for f in &files {
                    writeln!(stdin, "{}", f.display())?;
                }
            }

            let out = child.wait_with_output()?;
            let _ = clear_via_rawcat(None);
            if !out.status.success() {
                return Ok(());
            }

            let selected: Vec<PathBuf> = String::from_utf8_lossy(&out.stdout)
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(PathBuf::from)
                .collect();
            if selected.is_empty() {
                return Ok(());
            }

            let profile = load_look(&look, &LookOverrides::default())?;
            std::fs::create_dir_all(&output)?;
            println!(
                "Exporting {} selected file(s) with look={} -> {}",
                selected.len(),
                profile.name,
                output.display()
            );
            let t0 = Instant::now();
            let results: Vec<Result<ProcessRecord>> = selected
                .par_iter()
                .map(|f| {
                    process_single(f, &output, &profile, "jpeg", 94, max_edge, false, None, false, None)
                })
                .collect();
            for r in results {
                let rec = r?;
                println!(
                    "  ✓ {} ({}, {:+.2} EV, {:.0}ms) -> {}",
                    rec.metadata.filename,
                    rec.analysis.regime,
                    rec.analysis.recommended_ev,
                    rec.elapsed_ms,
                    rec.output.unwrap_or_default()
                );
            }
            println!("Done in {:.2}s", t0.elapsed().as_secs_f64());
        }

        Commands::Grid {
            path,
            max_width,
            no_wait,
            tmux,
            no_tmux,
        } => {
            let tmux_pt = if tmux {
                Some(true)
            } else if no_tmux {
                Some(false)
            } else {
                None
            };
            let t0 = Instant::now();
            let loaded = load_preview_linear(&path, 520)?;
            let small = loaded.linear_rgb;
            let fname = loaded.metadata.filename.clone();
            let seed = hash_seed(&fname);
            let names = ["kohki", "mighty", "halsbana", "neutral_film"];
            let profiles: Vec<LookProfile> = names
                .iter()
                .map(|n| load_look(n, &LookOverrides::default()))
                .collect::<Result<Vec<_>>>()?;

            let rendered: Vec<image::RgbImage> = profiles
                .par_iter()
                .map(|p| rgb_buf_to_image(&process_image(&small, p, seed).srgb))
                .collect();
            let grid = make_grid_2x2(
                &[
                    rendered[0].clone(),
                    rendered[1].clone(),
                    rendered[2].clone(),
                    rendered[3].clone(),
                ],
                10,
            );
            let t_proc = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "\x1b[2m{} | 2x2 Grid: [TL: kohki | TR: mighty | BL: halsbana | BR: neutral_film] | {:.0}ms\x1b[0m",
                fname, t_proc
            );
            let _ = display_image_via_rawcat(&grid, max_width, None, tmux_pt, !no_wait)?;
        }

        Commands::Looks => {
            println!("{:<14}  {}", "NAME", "DESCRIPTION");
            println!("{}", "-".repeat(78));
            for (name, _path) in list_builtin_looks() {
                if let Ok(prof) = load_look(&name, &LookOverrides::default()) {
                    let desc = prof.description.trim().replace('\n', " ");
                    println!("{:<14}  {}", name, desc);
                }
            }
        }

        Commands::Inspect {
            path,
            look,
            half_size,
            json_out,
        } => {
            let prof = load_look(&look, &LookOverrides::default())?;
            let loaded = load_image(&path, half_size)?;
            let analysis =
                analyzer::analyze_scene(&loaded.linear_rgb, &prof.auto_exposure, &prof.white_balance);
            if json_out {
                let payload = serde_json::json!({
                    "source": path.display().to_string(),
                    "is_raw": loaded.is_raw,
                    "metadata": loaded.metadata,
                    "analysis": analysis,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!("Scene Analysis: {}", loaded.metadata.filename);
                println!("  regime:           {}", analysis.regime);
                println!("  recommended_ev:   {:+.3}", analysis.recommended_ev);
                println!("  dynamic_range:    {:.2} stops", analysis.dynamic_range_stops);
                println!("  median_luma:      {:.5}", analysis.median_luma);
                println!("  sharpness_score:  {:.2}", analysis.sharpness_score);
                println!("  wb_gains:         {:?}", analysis.wb_gains);
            }
        }

        Commands::Process {
            inputs,
            output,
            look,
            recursive,
            format,
            quality,
            max_edge,
            half_size,
            linear_cache,
            workers,
            min_sharpness,
            sidecar,
            report,
            ev,
            temp,
            tint,
            contrast,
            matte,
            halation,
            grain,
        } => {
            if let Some(w) = workers {
                let _ = rayon::ThreadPoolBuilder::new()
                    .num_threads(w.max(1))
                    .build_global();
            }
            let overrides = LookOverrides {
                ev,
                temp,
                tint,
                contrast,
                matte,
                halation,
                grain,
            };
            let profile = load_look(&look, &overrides)?;
            let files = collect_inputs(&inputs, recursive);
            if files.is_empty() {
                bail!("No supported RAW or image files found.");
            }
            std::fs::create_dir_all(&output)?;
            println!(
                "autolab v{} (Rust) | look={} | files={}",
                env!("CARGO_PKG_VERSION"),
                profile.name,
                files.len()
            );

            let t_batch = Instant::now();
            let results: Vec<Result<ProcessRecord>> = files
                .par_iter()
                .map(|f| {
                    process_single(
                        f,
                        &output,
                        &profile,
                        &format,
                        quality,
                        max_edge,
                        half_size,
                        min_sharpness,
                        sidecar,
                        linear_cache.as_deref(),
                    )
                })
                .collect();

            let mut records = Vec::with_capacity(results.len());
            for r in results {
                records.push(r?);
            }
            records.sort_by(|a, b| a.source.cmp(&b.source));

            let total_s = t_batch.elapsed().as_secs_f64();
            println!(
                "\n{:<32} {:<13} {:>7} {:>6} {:>7} {:>8}  {}",
                "FILE", "REGIME", "AUTO EV", "DR", "SHARP", "TIME", "STATUS"
            );
            println!("{}", "-".repeat(88));
            for r in &records {
                let fname = Path::new(&r.source)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&r.source);
                println!(
                    "{:<32} {:<13} {:>+7.2} {:>6.1} {:>7.1} {:>6.0}ms  {}",
                    fname,
                    r.analysis.regime,
                    r.analysis.recommended_ev,
                    r.analysis.dynamic_range_stops,
                    r.analysis.sharpness_score,
                    r.elapsed_ms,
                    r.status
                );
            }
            println!("\nBatch complete in {:.2}s", total_s);

            if let Some(rp) = report {
                if let Some(parent) = rp.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let payload = serde_json::json!({
                    "look": profile,
                    "total_seconds": (total_s * 100.0).round() / 100.0,
                    "items": records,
                });
                std::fs::write(&rp, serde_json::to_string_pretty(&payload)?)?;
                println!("Report written to {}", rp.display());
            }
        }

        Commands::Preview {
            path,
            look,
            compare,
            max_width,
            cols,
            full_res,
            tmux,
            no_tmux,
            no_wait,
            ev,
            temp,
            tint,
            contrast,
            matte,
            halation,
            grain,
        } => {
            let tmux_pt = if tmux {
                Some(true)
            } else if no_tmux {
                Some(false)
            } else {
                None
            };
            let t0 = Instant::now();
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("image")
                .to_string();

            if look.eq_ignore_ascii_case("raw") {
                return preview_file_via_rawcat(
                    &path, max_width, cols, full_res, tmux_pt, !no_wait,
                );
            }

            let work_linear = if full_res {
                load_image(&path, false)?.linear_rgb
            } else {
                load_preview_linear(&path, max_width.max(720))?.linear_rgb
            };
            let overrides = LookOverrides {
                ev,
                temp,
                tint,
                contrast,
                matte,
                halation,
                grain,
            };
            let profile = load_look(&look, &overrides)?;
            let result = process_image(&work_linear, &profile, hash_seed(&fname));
            let after_im = rgb_buf_to_image(&result.srgb);

            let (out_im, eff_w) = if compare {
                let before_im = rgb_buf_to_image(&linear_to_srgb_buf(&work_linear));
                let cmp = make_comparison_image(&before_im, &after_im, 12);
                let w = if max_width == 640 { 960 } else { max_width };
                (cmp, w)
            } else {
                (after_im, max_width)
            };

            let t_proc = t0.elapsed().as_secs_f64() * 1000.0;
            let mode_lbl = if compare {
                "Before | After".to_string()
            } else {
                format!("look={}", profile.name)
            };
            eprintln!(
                "\x1b[2m{} | {} | regime={} | auto_ev={:+.2} | DR={:.1}st | proc={:.0}ms\x1b[0m",
                fname,
                mode_lbl,
                result.analysis.regime,
                result.analysis.recommended_ev,
                result.analysis.dynamic_range_stops,
                t_proc
            );
            let _ = display_image_via_rawcat(&out_im, eff_w, cols, tmux_pt, !no_wait)?;
        }

        Commands::Clear { tmux, no_tmux } => {
            let tmux_pt = if tmux {
                Some(true)
            } else if no_tmux {
                Some(false)
            } else {
                None
            };
            clear_via_rawcat(tmux_pt)?;
        }

        Commands::ImportXmp {
            xmp_path,
            name,
            output,
        } => {
            let prof = xmp::import_xmp_file(&xmp_path, name.as_deref())?;
            let out_path = output.unwrap_or_else(|| {
                config::looks_dir().join(format!("{}.yaml", prof.name))
            });
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let yaml = serde_yaml::to_string(&prof)?;
            std::fs::write(&out_path, yaml)?;
            println!(
                "Imported Lightroom XMP -> {} (look: {})",
                out_path.display(),
                prof.name
            );
        }

        Commands::Demo { output } => {
            std::fs::create_dir_all(&output)?;
            let src = demo::generate_synthetic_scene(
                &output.join("synthetic_twilight_raw.png"),
                1280,
                854,
            )?;
            println!("Generated synthetic test scene: {}", src.display());
            for (name, _) in list_builtin_looks() {
                let prof = load_look(&name, &LookOverrides::default())?;
                let rec = process_single(
                    &src, &output, &prof, "jpeg", 94, None, false, None, true, None,
                )?;
                println!(
                    "  -> {:<12} | regime={} | ev={:+.2} | {:.0}ms | {}",
                    name,
                    rec.analysis.regime,
                    rec.analysis.recommended_ev,
                    rec.elapsed_ms,
                    rec.output.unwrap_or_default()
                );
            }
        }
    }

    Ok(())
}
