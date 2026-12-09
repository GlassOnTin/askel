# Askel

**¿Ya tienes un LLM?** Askel convierte un prompt en una pequeña herramienta [WASIp2](https://wasi.dev/) que puedes probar, reutilizar y ejecutar con límites de recursos y permisos de hardware explícitos. Puedes componer herramientas, guardarlas como cartuchos [`.ask`](../examples/02-web-studio-and-cartridges.md) firmados y revertir los cambios tanto en el espacio de trabajo como en el estado del modelo. Así obtienes artefactos funcionales que siguen siendo útiles después de que termine el chat.

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <b>Español</b> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **Pasos registrados arriba (haga clic en cualquier paso para reproducir):**
>
> 1. **[Indicaciones cotidianas](../examples/01-everyday-prompts.md)** en `$ askel`: resumir gastos diarios de café (`4.50, 3.80, 5.20, 4.10, 4.90` → `22.50` total, `4.50`/día), dibujar un degradado de cielo al atardecer que Askel renderiza y verifica visualmente (`sunset_gradient`, `-1645` tokens borrador plegados), y construir un filtro de media móvil reutilizable para lecturas de sensores ruidosos (`smooth_filter`).
> 2. **[Estudio de navegador y cartucho `.ask`](../examples/02-web-studio-and-cartridges.md)**: escalar de herramientas pequeñas a una UI web auto-alojada (`askel ui --root askel_ui`, `0` HTML host) y un cartucho `.ask` firmado.
> 3. **[Cadena de señal RF y audio en vivo](../examples/03-rf-signal-chain.md)**: `askel_ui` v1 en `127.0.0.1`, cambiando `660 Hz` a `1378.1 Hz` (`BIN 32`) y desplazándose por el árbol de llamadas verificado.
> 4. **[Propulsión orbital y primitivas compartidas](../examples/04-orbital-slingshot-reuse.md)**: estudio v2 mejorado añadiendo una propulsión gravitatoria de dos cuerpos RK4 (`WIDE` a `CLOSE`) que comparte bloques verificados (`SHARED ×2`, `SHARED ×3` en ámbar) con la cadena de señal.
> 5. **[Estudios multi-modelo](../examples/05-multi-model-studios.md)**: dos modelos adicionales (`DeepSeek-V4.1` y `GLM-5.3`) forjando independientemente sus propios estudios web `WASIp2`.

*Askel* proviene del nórdico antiguo *Áskell*, la raíz de *Haskell*, y del finlandés *askel*, que significa paso.

Askel parte cerca del nivel de hardware: un modelo local, un árbol de memoria copy-on-write, un bus de hardware crudo y un sandbox WebAssembly. describes lo que quieres. El modelo escribe pequeñas herramientas WebAssembly, las prueba y las compone en sistemas funcionales.

No se requiere conocimiento de programación. La ingeniería profunda sigue disponible cuando la necesitas.

El modelo es la interfaz. Las herramientas verificadas son el producto.

## Escalado a ingeniería compleja

Los grandes bases de código fallan cuando un modelo debe mantener miles de líneas mutables en contexto simultáneamente. Askel se construye como un lenguaje de programación funcional para un modelo de lenguaje.

Cada herramienta es una función pequeña, sin estado y verificada: un códec de paquetes, una FFT, un solucionador FEM, un analizador, un renderizador, un controlador de instrumentos.

Las herramientas están direccionadas por contenido con firmas de puerto compactas `in -> out`. Usa `askel tool find` para inspeccionarlas y `pipe` para componerlas. Las pruebas de regresión y los *ratchets* de propiedades QuickCheck rechazan actualizaciones que rompan pruebas previas o leyes algebraicas. Cualquier versión puede revertirse por su hash.

Una vez verificada, la lógica interna de la herramienta abandona el contexto activo. El modelo recuerda la interfaz compacta y el inventario de herramientas, y luego compone capas superiores a partir de partes confiables sin que el *prompt* se llene.

Los diseños competidores se ejecutan en ramas de estado copy-on-write. Las ramas muertas descartan tanto su estado como la memoria del modelo de ellas de forma limpia. Las ramas sobrevivientes llevan sus pruebas hacia adelante.

Las respuestas de hardware y los píxeles de pantalla renderizados retroalimentan la atención del modelo para que pueda comprobar y corregir su propia salida. Las herramientas terminadas pueden importarse, ejecutarse de forma independiente sin cargar el modelo, empaquetarse en cartuchos firmados de un solo archivo `.ask`, o conectarse como tuberías de entrada y salida en vivo, como voz y oídos.

Así es como una solicitud en lenguaje natural se convierte en un controlador de dispositivo, una simulación física, una cadena de señal o una pila completa de instrumentos. Pequeñas pruebas, compuestas.

## En la práctica

Sesión interactiva en una sola GPU:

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

Herramienta CLI independiente forjando, verificación estática de tipos de flecha y firma de cartucho `.ask`:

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

Ejecuta `askel tool forge --help` para la referencia DSL incorporada `fn:`, `stream:`, `pipe:`, `shader:`, `html:` y `svg:` sin `rustc`. Ejecuta `askel tool sdk` para obtener las APIs invitadas Rust `WASIp2` (`askel_blobs`, `askel_tools`, `askel_hw`) y los comandos `CAS`.

Si una herramienta expone una UI, ejecútala con:

```sh
askel ui --root <tool>
```

## Por qué WebAssembly

`WASIp2` es el contrato que permite que las herramientas funcionales operen en hardware real.

**Pureza obligatoria.** Las herramientas no tienen memoria, sistema de archivos, red ni acceso a hardware ambientales. Una llamada recibe solo las capacidades que se le pasan explícitamente, como `askel:hw/bus` para E/S cruda o `askel:blobs/cas` para tablas de pesos de solo lectura. Las herramientas se comportan como funciones puras y no pueden contaminar el estado del host entre retrocesos.

**Límites determinísticos.** El código máquina *write-xor-execute* se ejecuta con límites duros de combustible y memoria. El código erróneo se detiene en milisegundos con retroalimentación estructurada en lugar de colgar la máquina.

**Composición en microsegundos.** Las herramientas verificadas se llaman directamente mediante `askel:tools/compose` sin enrutar datos intermedios a través de la generación de tokens. Las herramientas puras usan memorización automática `(epoch, sha256, input)`.

**Portabilidad bare-metal.** El mismo binario `.wasm` se ejecuta hoy sobre un supervisor Linux ligero y mañana sobre un kernel bare-metal.

## Plataformas y hardware

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **Plataformas:** Linux nativo `x86_64` y `aarch64` (incluido Raspberry Pi 5 `askel.target`), macOS `aarch64` (Apple Silicon) y Windows `x86_64` (`WASIp2` sandbox, compiladores zero-`rustc`, cartuchos firmados `.ask` y UI web de loopback).
- **Objetivos de cómputo:** Tensor-parallel multi-GPU CUDA (`sm_80` a `sm_120`, `K=2 MTP`), Vulkan 1.0+ cuantizado de una GPU y MoltenVK, CPU multihilo (`AVX-512` y ARM64 `NEON`/`SDOT`), NPU PCIe `Hailo-10H` (`hw:hailo`), Blackwell `QMDV05_00` / `0xCAB5` CoW (evidencia PVH/KVM) y extremidades `tryboot` de Raspberry Pi 5. **Experimental:** `#![no_std]` `x86_64` UEFI (`ASKEL.EFI`) solo se ha probado con QEMU/OVMF; el arranque en una placa base física y la ejecución en una GPU EFI física no están verificados ([baremetal-gates.md](../baremetal-gates.md), [desarrollo y registro de EFI](../../CONTRIBUTING.md#efi-development-and-recording)).
- **E/S y silicio (`askel:hw/bus`):** dispositivo Linux con control de capacidades, pantalla, cámara y buses de usuario (`USB`, `SCSI SG_IO`, `HID`, `serial`, `I2C`, `SPI`, `GPIO`, `ALSA/PipeWire PCM`, `/dev/fb0` + `evdev` táctil, cámara CSI `PiSP` + `hw:hailo`, `hw:tty`, `hw:gui`), más reproducción determinista zero-`/dev` de `.hwjsonl` en Linux, macOS y Windows.

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **Grabado en Raspberry Pi 5 (`askel.target`, `363 MiB` RAM del SO):** `Qwen3-1.7B` local en Cortex-A76 `SDOT` forja y compone una cámara CSI `WASIp2` `IMX708` + `Hailo-10H` (`40 TOPS`) clasificador `resnet_v1_50` a partir de un prompt en inglés sencillo, clasificando 4 escenas de cámara en vivo en `5.88-6.01 ms` por cuadro mientras conduce un HUD nativo `720×1280` `/dev/fb0` en Touch Display 2.

## Instalación

Linux (`x86_64` y `aarch64`), macOS (`aarch64` Apple Silicon) y Windows (`x86_64`), desde el código fuente:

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

Etiquetado `v*` GitHub Releases publica archivos precompilados y `SHA256SUMS.txt` para Linux (`x86_64`, `aarch64`), macOS (`aarch64`) y Windows (`x86_64` `.zip`; verifique con `Get-FileHash -Algorithm SHA256` contra `SHA256SUMS.txt`). `install.sh` verifica los digestos SHA-256 antes de la extracción (`--version v0.1.0` fija una etiqueta exacta), y `./host/package-release.sh` empaqueta tarballs offline sin requerir `rustc` en los hosts de destino. Los archivos de Linux incluyen `askel-host`; el archivo de Linux `x86_64` también contiene `ASKEL.EFI`. La instalación copia estos archivos sin preparar una ESP ni reiniciar. EFI sigue siendo experimental y solo se ha probado con QEMU/OVMF.

Askel incluye una Orquesta Inicial `WASIp2` de 9 herramientas y compila los componentes `.wasm` `fn:`, `pipe:`, `stream:`, `shader:`, `html:` y `svg:` en proceso con `0` `rustc`. El `rustc` host `wasm32-wasip2` solo es necesario para herramientas Rust `.wasm` de estilo crate personalizadas.

## Ventajas y desventajas frente a un SO convencional + agente

Un SO convencional brinda a un agente miles de aplicaciones preinstaladas, controladores, archivos mutables y todos los permisos de tu shell. Askel parte casi vacío en el nivel de hardware y construye herramientas WebAssembly puras según se necesiten.

**Ventajas**

- Herramientas puras, direccionadas por contenido, con capacidades obligatorias, pruebas de regresión, composición directa `WASIp2`-a-`WASIp2` y retroceso por hash.
- Sistemas complejos se ensamblan a partir de pequeñas partes verificadas, por lo que el contexto activo permanece plano a medida que los sistemas crecen.
- El árbol de estado copy-on-write rebobina el estado del mundo y la memoria del modelo simultáneamente.
- La retroalimentación de hardware y píxeles permite al modelo comprobar su propio trabajo contra la realidad; las herramientas terminadas se ejecutan de forma independiente del modelo, y los permisos explícitos de asiento humano (`--allow-tty` / `hw:tty` y `--allow-gui` / `hw:gui`) permiten que las herramientas `WASIp2` manejen terminales Linux y UI de escritorio como un usuario humano.

**Desventajas**

- El razonamiento local escala con tu RAM y VRAM.
- Paralelismo tensorial multi-GPU y kernels CUDA-graph `K=2 MTP` apuntan a NVIDIA `sm_80` a `sm_120`.
- `--vulkan` ejecuta modelos cuantizados densos y MoE `Qwen4` en una sola GPU sobre Vulkan 1.0+ y MoltenVK.
- Las herramientas no tienen acceso ambientado al shell o escritorio del host a menos que concedas explícitamente `hw:tty` (`--allow-tty`) o `hw:gui` (`--allow-gui`).
- Los enlaces directos al bus de hardware `/dev` (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) y los buses de asiento humano (`hw:tty`, `hw:gui`) requieren Linux.

## Idiomas

El CLI, la sesión interactiva, el índice UI de bucle y el README están disponibles en 12 idiomas: inglés, chino (simplificado), español, hindi, árabe (con diseño UI RTL), portugués, bengalí, ruso, japonés, coreano, francés y alemán. Askel sigue `ASKEL_LANG` / `LC_ALL` / `LANG` por defecto, o acepta `--lang <code>` en el CLI y `/lang <code>` dentro de una sesión.

Para mejorar una redacción o iniciar un nuevo idioma sin una compilación local de Rust, abre la [página de traducción](../translate.html); las ediciones se envían directamente al editor de pull-request de GitHub. Consulta [Idiomas y traducción](../i18n.md) para más detalles.

## Pruebas, confianza y licencia

- **Qué verifican las pruebas de herramienta:** Cada herramienta registrada lleva casos de regresión de entrada/salida determinísticos, leyes de propiedad opcionales `QuickCheck` (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) con reducción de contraejemplos, verificación estática de importación WASI sin red/FS (`0`-net/`0`-FS), combustible limitado y firmas post-cuánticas NIST FIPS 204 `ML-DSA-65`. Estas barreras capturan regresiones, pánicos y fugas de capacidades en lugar de probar equivalencia formal completa.
- **Confianza en el cartucho:** `askel unpack <file.ask>` verifica integridad `ML-DSA-65` + SHA-256, rechaza claves externas desconocidas por defecto (`UntrustedAuthor`; pasa `--trust-pubkey <64hex>`), reproduce todas las pruebas incluidas con `hw_bus = None` y nunca concede acceso ambientado al hardware. El acceso al hardware sigue siendo explícito en tiempo de ejecución.
- **Límite de licencia:** El runtime host de Askel es `AGPL-3.0-or-later`. Las herramientas `.wasm` independientes y los cartuchos `.ask` que construyas e intercambies mediante interfaces estándar `WASIp2` / stdio llevan la licencia que elijas.

Copyright (C) 2026 GlassOnTin. Lee [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md), [verificación V1-V68](../../forge/verification/), [NOTICE](../../NOTICE) y [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
