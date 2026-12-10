# Step 3: Synthesized Audio/DSP Signal Chain (`v1`)

[<- Step 2: Loopback browser studio & cartridges](02-web-studio-and-cartridges.md) · [Back to README](../../README.md) · [Next: Orbital slingshot & shared primitives ->](04-orbital-slingshot-reuse.md)

Scene 3 of the hero recording zooms into the **RF / Audio Spectral Analyzer** panel (`660 Hz` switched live to `1378.1 Hz`, exact FFT `BIN 32`) and pans right to its **Verified Signal Chain** call tree.

## Signal chain architecture

Instead of routing thousands of audio samples back through LLM token generation, each block in the signal chain is a small, pure `WASIp2` function with a typed `in -> out` port signature:

1. `tone_pcm` (`utf8 -> pcm`, Starter Orchestra): synthesizes deterministic `44.1 kHz` signed 16-bit mono PCM from `<freq_hz>,<duration_ms>,<amplitude>`.
2. `pcm_samples` (`pcm -> csv`, Starter Orchestra): decodes binary `s16le` PCM into normalized `[-1.0, 1.0]` floating-point samples.
3. `rf_smooth` (`csv -> csv`, custom zero-`rustc` stream kernel): one-pole IIR low-pass filter (`0.28*x + 0.72*y_prev`) locked with QuickCheck `no_trap`.
4. `num_stats` (`csv -> json`, Starter Orchestra): computes exact `count`, `min`, `max`, `mean`, `rms`, and `peak` over the filtered waveform.
5. `plot_svg` (`csv -> svg`) and `svg_render` (`svg -> p6`): rasterize vector waveforms and spectral plots into binary Netpbm `P6` frames served as `image/png` by `/api/run/<tool>`.

Why `1378.125 Hz` hits exact `BIN 32`: at a `44,100 Hz` sample rate with a `1024`-point FFT, bin spacing is `44100 / 1024 = 43.06640625 Hz`, so `32 * 43.06640625 = 1378.125 Hz` lands dead-center on bin `32` with minimal spectral leakage. The CLI demo synthesizes and processes audio; it does not measure RF input or FFT SNR.

## Build the composed signal chain from the CLI (`0` `rustc`, `0 MiB` VRAM)

You can build and test the signal chain on a supported Askel installation without a Rust toolchain:

```sh
export ASKEL_TOOLS_DIR="$(mktemp -d)"

# 1. Search the Starter Orchestra by input and output type
askel tool find "utf8 -> pcm"
askel tool find "pcm -> csv"

# 2. Forge the reusable one-pole IIR smoother (`rf_smooth`, 0 rustc)
askel tool forge rf_smooth \
  "stream: in=csv out=csv => 0.28*x + 0.72*y_prev" \
  --desc "Reusable one-pole IIR smoother for audio waveforms and scalar telemetry" \
  --sig "csv -> csv" \
  --test-in "0,10,10" \
  --test-expect "0.0000,2.8000,4.8160" \
  --quickcheck no_trap

# 3. Compose a smoothed scalar telemetry pipeline (`utf8 -> json`)
askel tool forge rf_stats \
  "pipe: tone_pcm |> pcm_samples |> rf_smooth |> num_stats" \
  --desc "Synthesize, decode, IIR-smooth, and measure RMS/peak audio metrics" \
  --test-in "660,16,0.85" \
  --test-expect "\"rms\":" \
  --test-in "1378.125,24,0.5" \
  --test-expect "\"peak\":"

# 4. Compose the visual oscilloscope pipeline (`utf8 -> p6`)
askel tool forge rf_wave_p6 \
  "pipe: tone_pcm |> pcm_samples |> rf_smooth |> plot_svg |> svg_render" \
  --desc "Render smoothed RF/audio waveform as a 320x160 Netpbm P6 frame" \
  --test-in "660,16,0.85" \
  --test-expect "P6"

# 5. Compare 660 Hz vs 1378.125 Hz (FFT BIN 32) standalone at 0 MiB VRAM
askel tool run rf_stats --input "660,16,0.85"
askel tool run rf_stats --input "1378.125,24,0.5"
askel tool run rf_wave_p6 --input "1378.125,24,0.5" -o /tmp/rf_bin32.ppm
```

## Calling existing tools from a custom Rust guest (optional, when `rustc` `wasm32-wasip2` is installed)

A custom Rust guest can call existing tools directly inside WebAssembly via the auto-injected `askel_tools::call` shim (`askel tool sdk` prints the full reference). The recording's `rf_metrics` and `rf_scope` tools add their own radix-2 FFT plotting code on top of these calls:

```rust
// Inside a custom `@src/rf_metrics.rs` guest:
let pcm = askel_tools::call("tone_pcm", b"1378.125,24,0.5")?;
let csv = askel_tools::call("pcm_samples", &pcm)?;
let smoothed = askel_tools::call("rf_smooth", &csv)?;
let stats_json = askel_tools::call("num_stats", &smoothed)?;
```

Every `askel_tools::call("<callee>", ...)` edge is recorded in the tool manifest and surfaces automatically in `GET /api/tools` so the web studio can draw the live call tree without hardcoding topology metadata.

---

[<- Step 2: Loopback browser studio & cartridges](02-web-studio-and-cartridges.md) · [Back to README](../../README.md) · [Next: Orbital slingshot & shared primitives ->](04-orbital-slingshot-reuse.md)
