# Step 1: Everyday Prompts in `askel`

[<- Back to README](../../README.md) · [Next: Loopback browser studio and `.ask` cartridges ->](02-web-studio-and-cartridges.md)

The opening scene of the hero recording starts inside an interactive `askel` session with three plain-English requests and zero coding flags.

## 1. Run interactively with a local model

Create an empty scratch directory and launch `askel`:

```sh
mkdir -p /tmp/askel-demo && cd /tmp/askel-demo
export ASKEL_TOOLS_DIR="/tmp/askel-demo-tools"

# Auto-selects GPU or CPU and loads your pulled GGUF model (see `askel models`)
askel --auto
```

At the `demo>` prompt, enter each request in plain English:

```text
demo> Summarize my daily coffee expenses: 4.50, 3.80, 5.20, 4.10, 4.90.
```

Askel invokes the built-in `num_stats` `WASIp2` tool (`csv -> json`) and reports the 5-day total (`22.50`), daily mean (`4.50`), range (`3.80-5.20`), and RMS (`4.53`).

Next, ask for an image:

```text
demo> Draw a warm sunset sky gradient and describe its colors in one sentence.
```

Askel writes and self-tests a `WASIp2` visual tool (`sunset_gradient`), folds its draft retries out of context (`cow_fold`) so only the compact tool receipt stays in memory, renders the `320x160` Netpbm `P6` image, inspects the rendered pixels through its vision encoder (`ViT`), and describes the twilight-indigo to golden-orange gradient. In terminals supporting Kitty or Sixel graphics (such as Ghostty, Kitty, WezTerm, or Konsole), the image renders inline in the terminal; you can also view any visual tool on demand with `/gfx sunset_gradient` or in a browser with `/ui sunset_gradient`.

Third, ask for a reusable signal filter:

```text
demo> Build a reusable smoothing filter for noisy sensor readings and check 0, 12, 4, 11, 6, 10.
```

Askel compiles, tests, and signs a reusable `csv -> csv` smoothing filter (`smooth_filter`), folds the scratch tokens out of active context, and runs it on `0, 12, 4, 11, 6, 10`. Type `/tools` to inspect the registered tools or `/quit` to exit.

## 2. Build equivalent tools directly from the CLI (`0 MiB` VRAM, `0` `rustc`)

Every tool forged during an interactive session is a standalone `WASIp2` component that runs without loading a language model or installing a Rust compiler. The commands below build equivalent tools from the CLI in a fresh tool store; they do not replay the recorded model session:

```sh
export ASKEL_TOOLS_DIR="$(mktemp -d)"

# 1. Daily coffee expense statistics via Starter Orchestra `num_stats`
askel tool run num_stats --input "4.50, 3.80, 5.20, 4.10, 4.90"

# 2. Forge and run the 320x160 sunset sky gradient (`0` rustc)
askel tool forge sunset_gradient \
  "shader: 320x160 r=24.0 + 231.0*v; g=20.0 + 156.0*v*v; b=112.0 - 48.0*v" \
  --desc "Warm twilight-indigo to golden-orange sunset sky gradient" \
  --test-expect "P6" \
  --quickcheck p6

askel tool run sunset_gradient -o /tmp/sunset.ppm

# 3. Forge and run a 3-point moving-average sensor smoothing filter (`0` rustc)
askel tool forge smooth_filter \
  "stream: in=csv out=csv => if(i == 0, x, if(i == 1, 0.5*(x + prev), (x + prev + prev2) / 3.0))" \
  --desc " causal 3-point moving-average filter for noisy sensor series" \
  --sig "csv -> csv" \
  --test-in "0, 12, 4, 11, 6, 10" \
  --test-expect "0.0000,6.0000,5.3333,9.0000,7.0000,9.0000" \
  --quickcheck no_trap

askel tool run smooth_filter --input "0, 12, 4, 11, 6, 10"
askel tool list
```

---

[<- Back to README](../../README.md) · [Next: Loopback browser studio and `.ask` cartridges ->](02-web-studio-and-cartridges.md)
