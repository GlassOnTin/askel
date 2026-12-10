# Step 4: Orbital Slingshot, Cross-Project Reuse, and `v1 -> v2` Ratchets

[<- Step 3: Synthesized audio/DSP signal chain](03-rf-signal-chain.md) · [Back to README](../../README.md) · [Next: Multi-model studio challenge ->](05-multi-model-studios.md)

Scene 4 of the hero recording upgrades the studio from `v1` to `v2`, adding a **Two-Body RK4 Gravity Slingshot** instrument alongside the RF analyzer and highlighting reused building blocks (`SHARED ×2`, `SHARED ×3`) in amber inside the topology graph.

## Why cross-project reuse matters

A chat model can also write modular code for a second project in a new domain (orbital mechanics after audio DSP). The difference in Askel is that the shared pieces become stored components with compact `in -> out` signatures:

- `rf_smooth` (`csv -> csv`), built in Step 3 for audio waveforms, is reused unchanged to smooth radial-distance telemetry along the spacecraft flyby.
- `num_stats` (`csv -> json`) is reused to extract minimum periapsis radius, peak speed, and mean radius.
- `svg_render` (`svg -> p6`) is reused to rasterize both instruments' vector viewports.

Each stored tool keeps its regression tests. When `GET /api/tools` returns the directed `edges` list, the published edges run callee-to-caller (`from` = callee, `to` = caller), so a node with two or more callers has `out_degree >= 2` and is automatically highlighted as a shared primitive.

## Build cross-project reuse and monotonic `v1 -> v2` upgrades (`0` `rustc`, `0 MiB` VRAM)

Run the script below to build two separate pipelines sharing `rf_smooth`, `num_stats`, and `svg_render`, then test Askel's monotonic regression ratchet when upgrading `askel_ui` from `v1` to `v2`. The flyby math here is a closed-form radial profile; it does not reproduce the recorded RK4 simulator:

```sh
export ASKEL_TOOLS_DIR="$(mktemp -d)"
WORK="$(mktemp -d)"
cd "$WORK"

# 1. Shared one-pole smoother (`csv -> csv`)
askel tool forge rf_smooth \
  "stream: in=csv out=csv => 0.28*x + 0.72*y_prev" \
  --desc "Shared one-pole IIR smoother" \
  --sig "csv -> csv" \
  --test-in "0,10,10" \
  --test-expect "0.0000,2.8000,4.8160" \
  --quickcheck no_trap

# 2. Project 1 (Audio): reuses `rf_smooth`, `num_stats`, `plot_svg`, `svg_render`
askel tool forge audio_metrics "pipe: tone_pcm |> pcm_samples |> rf_smooth |> num_stats" \
  --test-in "660,16,0.85" --test-expect "\"rms\":"
askel tool forge audio_scope "pipe: tone_pcm |> pcm_samples |> rf_smooth |> plot_svg |> svg_render" \
  --test-in "660,16,0.85" --test-expect "P6"

# 3. Project 2 (Flyby radial profile): ALSO reuses `rf_smooth`, `num_stats`, `plot_svg`, `svg_render`
#    Compute hyperbolic flyby radius r(x) = sqrt((x - 3)^2 + 0.9^2) for impact parameter b = 0.9 (`0` rustc)
askel tool forge flyby_radius \
  "stream: in=csv out=csv => sqrt((x - 3.0)*(x - 3.0) + 0.81)" \
  --desc "Hyperbolic flyby radial distance r(x) for impact parameter b = 0.9" \
  --sig "csv -> csv" \
  --test-in "0,3,6" \
  --test-expect "3.1321,0.9000,3.1321" \
  --quickcheck no_trap

askel tool forge orbit_metrics "pipe: flyby_radius |> rf_smooth |> num_stats" \
  --test-in "0,1,2,3,4,5,6" --test-expect "\"min\":"
askel tool forge orbit_plot "pipe: flyby_radius |> rf_smooth |> plot_svg |> svg_render" \
  --test-in "0,1,2,3,4,5,6" --test-expect "P6"

# 4. Forge `askel_ui` v1 with a v1 regression test requiring "RF Analyzer"
cat > ui_v1.html <<'EOF'
<!doctype html><html><body><h1>RF Analyzer</h1></body></html>
EOF
askel tool forge askel_ui @ui_v1.html \
  --sig "json -> html" \
  --test-in "{}" \
  --test-expect "RF Analyzer"

# 5. Demonstrate the regression ratchet: an upgrade that drops the v1 "RF Analyzer" test is rejected:
cat > ui_broken.html <<'EOF'
<!doctype html><html><body><h1>Orbital Slingshot Only</h1></body></html>
EOF
askel tool forge askel_ui @ui_broken.html \
  --sig "json -> html" \
  --test-in "{}" \
  --test-expect "Orbital Slingshot" 2>&1 | tee ratchet.log
grep -q "RegressionRatchetFailed" ratchet.log || { echo "unexpected: see ratchet.log"; exit 1; }

# 6. Upgrade `askel_ui` cleanly to v2 (passes prior v1 test + new v2 test)
cat > ui_v2.html <<'EOF'
<!doctype html><html><body><h1>RF Analyzer + Orbital Slingshot</h1></body></html>
EOF
askel tool forge askel_ui @ui_v2.html \
  --sig "json -> html" \
  --test-in "{}" \
  --test-expect "Orbital Slingshot"

# 7. Inspect version lineage (`v2 -> v1`) and verify `/api/tools` edges
askel tool history askel_ui
askel ui --root askel_ui --check
```

At any point you can atomically revert an upgrade by one step or to a specific hash with `askel tool rollback askel_ui`.

---

[<- Step 3: Synthesized audio/DSP signal chain](03-rf-signal-chain.md) · [Back to README](../../README.md) · [Next: Multi-model studio challenge ->](05-multi-model-studios.md)
