# autolab (v0.2 — Pure Rust)

A zero-touch, CLI-native, **pure-Rust** scene-referred RAW darkroom built to take **Sony `.ARW`** files straight to final graded edits with **zero manual slider dragging**.

## Quick Start

```bash
# List built-in tunable looks (kohki, mighty, halsbana, neutral_film)
autolab looks

# Preview a Sony .ARW inline in Kitty terminal over SSH (fast embedded preview / graded compare)
autolab preview DSC04290.ARW -l raw
autolab preview DSC04290.ARW -l kohki --compare

# Process a folder of Sony .ARW files in parallel (Rayon across all CPU cores)
autolab process /path/to/arws -o ./edits --look kohki --max-edge 2048 --sidecar

# Override look parameters on the fly without editing YAML
autolab process DSC04290.ARW -o ./edits --look mighty --ev +0.2 --temp -0.1 --halation 0.25 --grain 0.03

# Inspect a RAW file's scene telemetry as JSON
autolab inspect DSC04290.ARW --json-out

# Run synthetic demo across all built-in looks
autolab demo -o ./demo_out
```

## Build from Source

```bash
cargo build --release
ln -sf "$(pwd)/target/release/autolab" /usr/local/bin/autolab
```

## Architecture (100% Pure Rust, Rayon-Parallel)
1. **Linear RAW Decode (`rawler 0.8`):** Pure-Rust Sony `.ARW` decoder (including Lossless Compressed) into linear float32 RGB, plus ~3ms embedded JPEG preview extraction for `autolab preview -l raw`.
2. **Scene Analysis (`src/analyzer.rs`):** Log-luminance key, dynamic range stops, Laplacian sharpness score, automatic lighting regime classification (`night_urban`, `high_key`, `high_contrast`, `balanced`), highlight-protected auto-EV, and damped Shades-of-Gray auto-WB.
3. **Rayon-Parallel Pipeline (`src/pipeline.rs`):** Linear halation + specular bloom, shadow recovery, soft-knee filmic highlight rolloff, adaptive S-curve, luminance micro-contrast, matte toe lift, 6-axis smooth HSL with skin-tone shield, subtractive color density, 3-way split toning, optical vignette, and luminance-weighted organic film grain.
4. **Kitty SSH Preview (`src/kitty.rs`):** Streams via `kitten icat` with Unicode placeholders inside `tmux` (or pure-Rust APC fallback) + keypress auto-clear.
