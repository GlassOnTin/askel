# Askel

**Haben Sie bereits ein LLM?** Askel verwandelt einen Prompt in ein kleines [WASIp2](https://wasi.dev/)-Werkzeug, das Sie testen, wiederverwenden und mit begrenzten Ressourcen sowie expliziten Hardwareberechtigungen ausführen können. Sie können Werkzeuge kombinieren, sie als signierte [`.ask`](../examples/02-web-studio-and-cartridges.md)-Cartridges speichern und Änderungen sowohl am Arbeitsbereich als auch am Modellzustand rückgängig machen. Damit erhalten Sie funktionierende Artefakte, die auch nach Ende des Chats nützlich bleiben.

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <b>Deutsch</b> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **Obige Schritte aufgezeichnet (klicken Sie auf einen Schritt, um ihn zu reproduzieren):**
>
> 1. **[Alltägliche Prompts](../examples/01-everyday-prompts.md)** in `$ askel`: tägliche Kaffeekosten zusammenfassen (`4.50, 3.80, 5.20, 4.10, 4.90` → `22.50` gesamt, `4.50`/Tag), einen Sonnenuntergang-Himmel-Gradienten rendern und visuell prüfen (`sunset_gradient`, `-1645` Entwurfs-Token gefaltet) und einen wiederverwendbaren gleitenden Mittelwert-Filter für rauschende Sensorsignale bauen (`smooth_filter`).
> 2. **[Browser-Studio & `.ask`-Cartridge](../examples/02-web-studio-and-cartridges.md)**: von kleinen Werkzeugen zu einer selbstgehosteten Web-UI skalieren (`askel ui --root askel_ui`, `0` Host-HTML) und ein signiertes `.ask`-Cartridge erstellen.
> 3. **[Live-RF- & Audio-Signalweg](../examples/03-rf-signal-chain.md)**: `askel_ui` v1 auf `127.0.0.1`, Umschalten von `660 Hz` auf `1378.1 Hz` (`BIN 32`) und durch den verifizierten Aufruf-Baum pannen.
> 4. **[Orbitaler Schleudergang & geteilte Primitive](../examples/04-orbital-slingshot-reuse.md)**: v2-Studio mit einem zweikörperigen RK4-Gravitationsschleudergang (`WIDE` zu `CLOSE` Vorbeiflug) erweitern, das verifizierte Blöcke (`SHARED ×2`, `SHARED ×3` in Amber) mit dem Signalweg teilt.
> 5. **[Mehrmodell-Studios](../examples/05-multi-model-studios.md)**: zwei weitere Modelle (`DeepSeek-V4.1` und `GLM-5.3`) bauen eigenständig ihre `WASIp2`-Web-Studios.

*Askel* stammt vom altnordischen *Áskell*, der Wurzel von *Haskell*, und vom finnischen *askel*, einem Schritt.

Askel beginnt nahe am Hardware-Boden: ein lokales Modell, ein Copy-on-Write-Speicherbaum, ein roher Hardware-Bus und eine WebAssembly-Sandbox. Du beschreibst, was du willst. Das Modell schreibt kleine WebAssembly-Werkzeuge, testet sie und komponiert sie zu funktionierenden Systemen.

Programmierkenntnisse sind nicht nötig. Tiefgehende Ingenieurarbeit bleibt verfügbar, wenn du sie brauchst.

Das Modell ist die Schnittstelle. Verifizierte Werkzeuge sind das Ergebnis.

## Skalierung zu komplexer Ingenieurarbeit

Große Codebasen scheitern, wenn ein Modell tausende veränderbare Zeilen gleichzeitig im Kontext halten muss. Askel baut wie eine funktionale Programmiersprache für ein Sprachmodell.

Jedes Werkzeug ist eine kleine, zustandslose, verifizierte Funktion: ein Paket-Codec, ein FFT, ein FEM-Löser, ein Parser, ein Renderer, ein Instrumenten-Controller.

Werkzeuge sind content-addressed mit kompakten `in -> out` Port-Signaturen. Mit `askel tool find` kannst du sie inspizieren und mit `pipe` komponieren. Regressionstests und QuickCheck-Eigenschafts-Ratchets lehnen Upgrades ab, die frühere Tests oder algebraische Gesetze brechen. Jede Version kann per Hash zurückgerollt werden.

Nach der Verifizierung verlassen die Interna eines Werkzeugs den aktiven Kontext. Das Modell merkt sich die kompakte Schnittstelle und den Werkzeug-Inventar und komponiert höhere Schichten aus vertrauenswürdigen Teilen, ohne den Prompt zu vergrößern.

Konkurrenzdesigns laufen auf Copy-on-Write-Zustandszweigen. Tote Zweige verwerfen sowohl ihren Zustand als auch das Gedächtnis des Modells sauber. Überlebende Zweige tragen ihre Beweise weiter.

Hardware-Antworten und gerenderte Bildschirmpixel fließen zurück in die Aufmerksamkeit des Modells, sodass es seine eigene Ausgabe prüfen und korrigieren kann. Fertige Werkzeuge können importiert, eigenständig ohne geladenes Modell ausgeführt, in signierte Einzeldatei-`.ask`-Kassetten gepackt oder als Live-Ein- und Ausgangspipes wie Stimme und Ohren angeschlossen werden.

So wächst eine reine Sprachaufforderung zu einem Gerätetreiber, einer physikalischen Simulation, einer Signalkette oder einem kompletten Instrumenten-Stack. Kleine Beweise, komponiert.

## In der Praxis

Interaktive Sitzung auf einer einzelnen GPU:

```text
askel 0.1.0 · gpu · Qwen4-35B-A3B-UD-Q4_K_XL · single-GPU · 10496 hot slots · K=2 MTP
workspace: demo · 3366 tok · 1.06 s · type a prompt or /help
demo> Summarize my daily coffee expenses: 4.50, 3.80, 5.20, 4.10, 4.90.
  -> invoke_wasm_tool(num_stats)
Your daily coffee expenses over the 5 days: Total 22.50, Average 4.50 per day (range 3.80-5.20, RMS 4.53).
(165 tok · 198.5 tok/s · 1 tool step(s))
demo> Draw a warm sunset sky gradient and describe its colors in one sentence.
  -> forge_wasm_tool(sunset_gradient)
  -> forge_wasm_tool(sunset_gradient)
  -> cow_fold: sunset_gradient (attempts=2, -1645 tokens evicted)
  -> invoke_wasm_tool(sunset_gradient)
The gradient flows from a deep twilight indigo through rich violet and soft magenta into a warm coral-pink, ending in a glowing golden-orange horizon that evokes the last light of day.
(1309 tok · 197.8 tok/s · 3 tool step(s) · 2 visual frame(s), 400 ViT tok)
```

Eigenständiges CLI-Werkzeug, das statische Arrow-Typprüfung und `.ask`-Kassetten-Signatur erzeugt:

```text
$ askel tool find "pcm -> csv"
  pcm_samples          :: pcm -> csv     v1   [pcm -> csv] Decode raw s16le PCM audio bytes into normalized [-1, 1] float samples
$ askel tool forge ema_lp "stream: in=csv out=csv => 0.4*x + 0.6*y_prev" --test-in "0, 10, 10" --test-expect "0.0000,4.0000,6.4000" --quickcheck no_trap
forged ema_lp -> v1 (1e779d08b807, 5531 B, compile=0.55 ms [in-process-wasip2-encoder (0 rustc)], aot=4.5 ms, tests=1, fuel=5677)
$ askel tool forge scope "pipe: tone_pcm |> pcm_samples |> ema_lp |> plot_svg |> svg_render" --test-in "660,12,0.85" --test-expect "P6"
forged scope -> v1 (58b2e8c5183f, 5981 B, compile=0.77 ms [in-process-wasip2-encoder (0 rustc)], aot=4.8 ms, tests=1, fuel=9212404)
$ askel pack scope -o scope.ask
packed scope.ask (367843 B, entry=scope, tools=["ema_lp", "pcm_samples", "plot_svg", "svg_render", "tone_pcm", "scope"], cas_blobs=0, author=6ba8e66e33c8, payload_sha256=7d3d114bcda2, 0 ambient hw grants)
```

Rufe `askel tool forge --help` auf, um die eingebaute `fn:`, `stream:`, `pipe:`, `shader:`, `html:` und `svg:` Null-`rustc` DSL-Referenz zu sehen. Mit `askel tool sdk` bekommst du die automatisch injizierten Rust `WASIp2` Gast-APIs (`askel_blobs`, `askel_tools`, `askel_hw`) und `CAS`-Befehle.

Falls ein Werkzeug eine UI bereitstellt, starte es mit:

```sh
askel ui --root <tool>
```

## Warum WebAssembly

`WASIp2` ist der Vertrag, der funktionale Werkzeuge auf echter Hardware haltbar macht.

**Erzwungene Reinheit.** Werkzeuge haben keinen ambienten Speicher, kein Dateisystem, kein Netzwerk und keinen Hardware-Zugriff. Ein Aufruf erhält nur die explizit übergebenen Fähigkeiten, z. B. `askel:hw/bus` für rohen I/O oder `askel:blobs/cas` für schreibgeschützte Gewichtstabellen. Werkzeuge verhalten sich wie reine Funktionen und können den Host-Zustand bei Rollbacks nicht verschmutzen.

**Deterministische Grenzen.** Write-xor-execute Maschinencode läuft mit harten Fuel- und Speicher-Limits. Schlechter Code löst in Millisekunden strukturierte Fehlermeldungen aus, anstatt die Maschine zu blockieren.

**Mikrosekunden-Komposition.** Verifizierte Werkzeuge rufen sich direkt über `askel:tools/compose` auf, ohne Zwischendaten über Token-Generierung zu leiten. Reine Werkzeuge nutzen automatische `(epoch, sha256, input)` Memoisierung.

**Bare-Metal-Portabilität.** Die gleiche `.wasm`-Binärdatei läuft heute über einen dünnen Linux-Supervisor und morgen über einen Bare-Metal-Kernel.

## Plattformen und Hardware

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **Plattformen:** Native `x86_64` und `aarch64` Linux (inklusive Raspberry Pi 5 `askel.target`), `aarch64` macOS (Apple Silicon) und `x86_64` Windows (`WASIp2` Sandbox, null-`rustc` Compiler, signierte `.ask` Cartridges und Loopback-Web-UI).
- **Rechenziele:** Multi-GPU Tensor-Parallel-CUDA (`sm_80` bis `sm_120`, `K=2 MTP`), Single-GPU quantisiertes Vulkan 1.0+ und MoltenVK, Multi-Thread-CPU (`AVX-512` und ARM64 `NEON`/`SDOT`), `Hailo-10H` PCIe NPU (`hw:hailo`), Blackwell `QMDV05_00` / `0xCAB5` CoW (PVH/KVM-Nachweis) und Raspberry Pi 5 `tryboot` Limbs. **Experimentell:** `#![no_std]` `x86_64` UEFI (`ASKEL.EFI`) wurde ausschließlich unter QEMU/OVMF getestet; das Booten auf physischen Motherboards und die Ausführung auf physischen EFI-GPUs sind nicht verifiziert ([baremetal-gates.md](../baremetal-gates.md), [EFI-Entwicklung und -Aufzeichnung](../../CONTRIBUTING.md#efi-development-and-recording)).
- **E/A und Silizium (`askel:hw/bus`):** Fähigkeits-gesteuerte Linux-Geräte, Anzeige, Kamera und Human-Seat-Busse (`USB`, `SCSI SG_IO`, `HID`, `serial`, `I2C`, `SPI`, `GPIO`, `ALSA/PipeWire PCM`, `/dev/fb0` + `evdev` Touch, `PiSP` CSI-Kamera + `hw:hailo`, `hw:tty`, `hw:gui`), plus null-`/dev` deterministisches `.hwjsonl` Replay auf Linux, macOS und Windows.

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **Aufgenommen auf Raspberry Pi 5 (`askel.target`, `363 MiB` OS-RAM):** lokales `Qwen3-1.7B` auf Cortex-A76 `SDOT` erzeugt und kombiniert eine `WASIp2` `IMX708` CSI-Kamera + `Hailo-10H` (`40 TOPS`) `resnet_v1_50` Klassifizierer aus einem einfachen englischen Prompt, klassifiziert 4 Live-Kameraszenen in `5.88-6.01 ms` pro Bild und steuert ein natives `720×1280` `/dev/fb0` HUD auf Touch-Display 2.

## Installation

Linux (`x86_64` und `aarch64`), macOS (`aarch64` Apple Silicon) und Windows (`x86_64`), aus dem Quellcode:

```sh
# Option A: Prebuilt release binary on Linux (x86_64/aarch64) or macOS (Apple Silicon):
curl -fsSL https://raw.githubusercontent.com/GlassOnTin/askel/main/install.sh | sh

# Option B: Build from source on Linux, macOS, or Windows (install git and rustup 1.97.1 first):
git clone https://github.com/GlassOnTin/askel.git
cd askel
cargo build --release --bin askel
export PATH="$PWD/target/release:$PATH"

# Verify and pull a local model matching your hardware:
askel tour                # zero-model WASIp2 + QuickCheck + .ask tour (0 MiB RAM/VRAM weights)
askel doctor              # check Tier 1-3 readiness on this machine
askel models
askel pull qwen2.5-1.5b   # ~1.5 GB RAM/VRAM (CPU, laptop iGPU, or Vulkan)
# askel pull qwen4        # ~24 GB VRAM (35B-A3B MoE shown in the recorded GPU session)
askel --auto
```

Markierte `v*` GitHub-Releases veröffentlichen vorgebaute Archive und `SHA256SUMS.txt` für Linux (`x86_64`, `aarch64`), macOS (`aarch64`) und Windows (`x86_64` `.zip`; prüfen mit `Get-FileHash -Algorithm SHA256` gegenüber `SHA256SUMS.txt`). `install.sh` prüft SHA-256-Digests vor dem Entpacken (`--version v0.1.0` legt ein genaues Tag fest), und `./host/package-release.sh` erstellt Offline-Tarballs, ohne dass `rustc` auf den Ziel-Hosts benötigt wird. Linux-Archive enthalten `askel-host`; das `x86_64`-Linux-Archiv enthält zusätzlich `ASKEL.EFI`. Die Installation kopiert diese Dateien, ohne eine ESP einzurichten oder einen Neustart durchzuführen. EFI bleibt experimentell und wurde ausschließlich unter QEMU/OVMF getestet.

Askel liefert ein 9-Werkzeug `WASIp2` Starter-Orchester und kompiliert `fn:`, `pipe:`, `stream:`, `shader:`, `html:` und `svg:` `.wasm`-Komponenten im Prozess mit `0` `rustc`. Der Host-`rustc` `wasm32-wasip2` wird nur für benutzerdefinierte Crate-Style Rust `.wasm`-Werkzeuge benötigt.

## Vor- und Nachteile gegenüber einem konventionellen OS + Agent

Ein konventionelles OS stellt einem Agenten tausende vorinstallierte Apps, Treiber, veränderbare Dateien und volle Shell-Berechtigungen bereit. Askel beginnt fast leer auf dem Hardware-Boden und baut bei Bedarf reine WebAssembly-Werkzeuge.

**Vorteile**

- Reine, content-addressed Werkzeuge mit erzwungenen Fähigkeiten, Regression-Beweisen, direkter `WASIp2`-zu-`WASIp2`-Komposition und Hash-Rollback.
- Komplexe Systeme setzen sich aus kleinen verifizierten Teilen zusammen, sodass der aktive Kontext flach bleibt, während Systeme wachsen.
- Copy-on-Write-Zustandsbaum spult Welt- und Modell-Speicher gemeinsam zurück.
- Hardware- und Pixel-Feedback lässt das Modell seine eigene Arbeit gegen die Realität prüfen; fertige Werkzeuge laufen eigenständig ohne Modell; explizite Human-Seat-Grants (`--allow-tty` / `hw:tty` und `--allow-gui` / `hw:gui`) ermöglichen `WASIp2`-Werkzeugen Linux-Terminals und Desktop-UIs wie einem Menschen zu steuern.

**Nachteile**

- Lokales Denken skaliert nur mit deinem RAM und VRAM.
- Multi-GPU-Tensor-Parallelismus und `K=2 MTP` CUDA-Graph-Kernels zielen auf NVIDIA `sm_80` bis `sm_120`.
- `--vulkan` führt single-GPU-quantisierte dense und `Qwen4` MoE Modelle auf Vulkan 1.0+ und MoltenVK aus.
- Werkzeuge haben keinen ambienten Host-Shell- oder Desktop-Zugriff, es sei denn, du gewährst explizit `hw:tty` (`--allow-tty`) oder `hw:gui` (`--allow-gui`).
- Direkte `/dev`-Hardware-Bus-Bindungen (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) und Human-Seat-Buses (`hw:tty`, `hw:gui`) erfordern Linux.

## Sprachen

Die CLI, interaktive Sitzung, Loopback-UI-Index und das README sind in 12 Sprachen verfügbar: Englisch, Chinesisch (vereinfacht), Spanisch, Hindi, Arabisch (mit RTL-UI-Layout), Portugiesisch, Bengalisch, Russisch, Japanisch, Koreanisch, Französisch und Deutsch. Askel folgt standardmäßig `ASKEL_LANG` / `LC_ALL` / `LANG` oder nimmt `--lang <code>` auf der CLI und `/lang <code>` innerhalb einer Sitzung.

Um eine Formulierung zu verbessern oder eine neue Sprache ohne lokales Rust-Build zu starten, öffne die [Übersetzungsseite](../translate.html); Änderungen werden direkt an den GitHub-Pull-Request-Editor übergeben. Siehe [Sprachen und Übersetzung](../i18n.md) für Details.

## Beweise, Vertrauen und Lizenz

- **Was Werkzeug-Beweise prüfen:** Jeder registrierte Werkzeug enthält deterministische Eingabe-/Ausgabe-Regressionstests, optionale `QuickCheck`-Eigenschaftsgesetze (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) mit Gegenbeispiel-Verkleinerung, statische `0`-Net/`0`-FS WASI-Import-Verifikation, begrenztes Fuel und NIST FIPS 204 `ML-DSA-65` Post-Quantum-Signaturen. Diese Gates fangen Regressionen, Panics und Fähigkeits-Lecks ab, statt vollständige formale Spezifikations-Äquivalenz zu beweisen.
- **Kassetten-Vertrauen:** `askel unpack <file.ask>` verifiziert `ML-DSA-65` + SHA-256-Integrität, lehnt unbekannte externe Schlüssel standardmäßig ab (`UntrustedAuthor`; nutze `--trust-pubkey <64hex>`), führt jeden gebündelten Test mit `hw_bus = None` aus und gewährt niemals ambienten Hardware-Zugriff. Hardware-Zugriff bleibt zur Laufzeit explizit.
- **Lizenz-Grenze:** Die Askel-Host-Runtime ist `AGPL-3.0-or-later`. Unabhängige `.wasm`-Werkzeuge und `.ask`-Kassetten, die du baust und über Standard-`WASIp2`/stdio-Schnittstellen austauschst, tragen deine eigene gewählte Lizenz.

Copyright (C) 2026 GlassOnTin. Siehe [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md), [verification V1-V68](../../forge/verification/), [NOTICE](../../NOTICE) und [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
