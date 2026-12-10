# Step 5: Multi-Model Studio Challenge

[<- Step 4: Orbital slingshot & shared primitives](04-orbital-slingshot-reuse.md) · [Back to README](../../README.md)

The final scene of the hero recording shows three different models (`Kimi-K3.1`, `DeepSeek-V4.1`, and `GLM-5.3`) given the same task brief. Because Askel provides zero built-in host HTML chrome for `--root <tool>`, each model designs and tests its own `WASIp2` web interface from scratch.

## Clean-room setup

To evaluate any local GGUF model (via `askel --model <gguf>`) or external agent driving the `askel` CLI on an isolated store, point `ASKEL_TOOLS_DIR` at a fresh empty directory:

```sh
export ASKEL_TOOLS_DIR="$(mktemp -d)"
WORK="$(mktemp -d)"
cd "$WORK"

# Confirm only the 9 Starter Orchestra WASIp2 tools exist (0 custom tools)
askel tool list
```

## Prompt brief for the two-project studio challenge

Give the model or agent the following plain-English specification:

```text
Starting from this fresh ASKEL_TOOLS_DIR:

1. Build an RF and audio spectrum analyzer out of small verified WASIp2 tools
   (with explicit `--sig`, deterministic `--test-in`/`--test-expect` tests, and
   `--quickcheck` laws) that compose with the Starter Orchestra tools.
2. Forge a pure WASIp2 web interface named `askel_ui` (`--sig "json -> html"`)
   with zero external CDNs or fonts. On page load, fetch `/api/tools` to draw
   the live functional topology graph and fetch `/api/run/<tool>?input=...` so
   live rendered visuals and `X-Wasm-Exec-Us` / `X-Wasm-Fuel` telemetry appear
   immediately without requiring a click, plus preset buttons to vary inputs.
   Verify `v1` with `askel ui --root askel_ui --check`.
3. Build a second project in a different domain (such as a two-body RK4 gravity
   slingshot simulator) that reuses at least two existing verified tools from
   Step 1 or the Starter Orchestra.
4. Upgrade `askel_ui` from `v1` to `v2` so both instruments run in the UI and
   shared building blocks with 2 or more callers are highlighted in the topology
   graph. Verify `v2` with `askel ui --root askel_ui --check`.
5. Pack the full stack into `askel_studio.ask` via `askel pack`, unpack it into
   a brand-new empty `ASKEL_TOOLS_DIR` with `--trust-pubkey <64hex>` from
   `askel verify` (the author key is new to that store), and run
   `askel ui --root askel_ui --check` against the unpacked store.
```

## Verification checklist

After a model finishes and produces `askel_studio.ask`, verify the artifact in an isolated store without loading any model weights (`0 MiB` VRAM):

```sh
CLEAN_STORE="$(mktemp -d)"

# 1. Verify post-quantum ML-DSA-65 signature, SHA-256 hashes, and 0 ambient hw grants
askel verify askel_studio.ask

# 2. Import into a blank store using the author pubkey from `askel verify`
PUBKEY="$(askel verify askel_studio.ask | awk '/^author_pubkey:/ {print $2}')"
ASKEL_TOOLS_DIR="$CLEAN_STORE" askel unpack askel_studio.ask --trust-pubkey "$PUBKEY"

# 3. Replay every bundled regression test and QuickCheck law
ASKEL_TOOLS_DIR="$CLEAN_STORE" askel tool verify --all

# 4. Run the loopback HTTP + /api/tools self-check, then open in a browser
ASKEL_TOOLS_DIR="$CLEAN_STORE" askel ui --root askel_ui --check
ASKEL_TOOLS_DIR="$CLEAN_STORE" askel ui --root askel_ui
```

---

[<- Step 4: Orbital slingshot & shared primitives](04-orbital-slingshot-reuse.md) · [Back to README](../../README.md)
