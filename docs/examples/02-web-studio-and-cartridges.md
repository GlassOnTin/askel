# Step 2: Loopback Browser Studio and Signed `.ask` Cartridges

[<- Step 1: Everyday prompts](01-everyday-prompts.md) · [Back to README](../../README.md) · [Next: Synthesized audio/DSP signal chain ->](03-rf-signal-chain.md)

Once small `WASIp2` tools are registered in the store, `askel ui --root <tool>` can mount a pure `json -> html` WebAssembly component directly at `http://127.0.0.1:18791/` with `0` host HTML chrome, and `askel pack` bundles a whole multi-tool stack into a single ML-DSA-65 signed `.ask` file.

## How `askel ui --root <tool>` works

The root UI tool itself has zero network and zero filesystem WASI imports. When a browser loads `GET /` on `127.0.0.1`, Askel passes the request metadata on `stdin` to `<tool>.wasm` and serves its `<!doctype html>` `stdout` under a strict loopback Content-Security-Policy (`default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'`).

Same-origin JavaScript inside the page can query three loopback endpoints:

- `GET /api/tools`: JSON topology graph (`tools`, arrow `sig`, `sha256`, `tests`, `quickcheck_laws`, and directed callee-to-caller `edges`).
- `GET /api/session`: runtime version, root tool name, and active tool counts.
- `GET /api/run/<tool>?input=<str>` (or `POST /api/run/<tool>`): executes `<tool>.wasm` in the `W^X` sandbox, automatically transcoding Netpbm `P6` visual outputs to `image/png` so `<img>` or `fetch()` works directly, and returning `X-Wasm-Exec-Us`, `X-Wasm-Fuel`, and `X-Wasm-Sha256` telemetry headers.

## Build a local web studio and `.ask` cartridge (`0` `rustc`, `0 MiB` VRAM)

Run the commands below in a clean terminal to forge a waveform pipeline, mount a loopback `askel_ui` web page over it, pack both into a signed `.ask` cartridge, and test unpacking into a fresh store:

```sh
export ASKEL_TOOLS_DIR="$(mktemp -d)"
WORK="$(mktemp -d)"
cd "$WORK"

# 1. Compose a 4-stage audio oscilloscope tool (`utf8 -> p6`, 0 rustc)
askel tool forge mini_scope \
  "pipe: tone_pcm |> pcm_samples |> plot_svg |> svg_render" \
  --desc "Synthesize a sine tone and render an oscilloscope P6 frame" \
  --test-in "660,12,0.85" \
  --test-expect "P6"

# 2. Write a self-contained HTML page (0 external CDNs/fonts) and forge `askel_ui`
cat > page.html <<'EOF'
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Askel WASIp2 Studio</title>
<style>
  body { margin: 24px; background: #070a0f; color: #e2e8f0; font: 14px/1.5 ui-monospace, monospace; }
  button { background: #111b2b; color: #34d399; border: 1px solid #26354d; padding: 6px 12px; cursor: pointer; }
  img { display: block; margin-top: 12px; border: 1px solid #1e293b; width: 480px; image-rendering: pixelated; }
</style>
</head>
<body>
  <h2>Self-Hosted WASIp2 Studio (0 host HTML)</h2>
  <div>
    <button onclick="setFreq('440,12,0.85')">440 Hz</button>
    <button onclick="setFreq('660,12,0.85')">660 Hz</button>
    <button onclick="setFreq('1320,12,0.85')">1320 Hz</button>
  </div>
  <img id="scope" src="/api/run/mini_scope?input=660,12,0.85" alt="oscilloscope" />
  <pre id="topo">Loading /api/tools...</pre>
  <script>
    function setFreq(v) {
      document.getElementById('scope').src = '/api/run/mini_scope?input=' + encodeURIComponent(v);
    }
    fetch('/api/tools').then(r => r.json()).then(d => {
      document.getElementById('topo').textContent =
        'topology: ' + d.tool_count + ' tools, ' + d.edge_count + ' edges';
    });
  </script>
</body>
</html>
EOF

askel tool forge askel_ui @page.html \
  --desc "Minimal self-hosted WASIp2 web studio" \
  --sig "json -> html" \
  --test-in "{}" \
  --test-expect "<!doctype html>" \
  --quickcheck no_trap

# 3. Run the automated loopback self-check (`GET /` + `GET /api/tools`)
askel ui --root askel_ui --check

# (Optional) Open interactively in your browser on http://127.0.0.1:18791/
# askel ui --root askel_ui

# 4. Pack the UI + composed pipeline into a post-quantum ML-DSA-65 signed cartridge
askel pack askel_ui mini_scope -o askel_studio.ask
askel verify askel_studio.ask
```

## Verify author-key handling in a fresh local store

Unpacking into a fresh store rejects unknown authors by default (`UntrustedAuthor`) until you explicitly pass `--trust-pubkey <64hex>` from `askel verify`. This is a local author-key check, not a cross-machine test, and it does not establish real-world author identity:

```sh
PEER_STORE="$(mktemp -d)"

# Rejected without explicit trust:
ASKEL_TOOLS_DIR="$PEER_STORE" askel unpack askel_studio.ask 2>&1 | tee reject.log
grep -q "UntrustedAuthor" reject.log || { echo "unexpected: expected UntrustedAuthor rejection"; exit 1; }

# Extract the 64-hex author public key fingerprint and import cleanly:
PUBKEY="$(askel verify askel_studio.ask | awk '/^author_pubkey:/ {print $2}')"
ASKEL_TOOLS_DIR="$PEER_STORE" askel unpack askel_studio.ask --trust-pubkey "$PUBKEY"
ASKEL_TOOLS_DIR="$PEER_STORE" askel ui --root askel_ui --check
```

---

[<- Step 1: Everyday prompts](01-everyday-prompts.md) · [Back to README](../../README.md) · [Next: Synthesized audio/DSP signal chain ->](03-rf-signal-chain.md)
