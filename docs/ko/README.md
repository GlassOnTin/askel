# Askel

**이미 LLM이 있으신가요?** Askel은 프롬프트를 작은 [WASIp2](https://wasi.dev/) 도구로 바꿔 줍니다. 이 도구는 테스트하고 재사용할 수 있으며, 리소스 제한과 명시적인 하드웨어 권한을 적용해 실행할 수 있습니다. 도구를 조합하고, 서명된 [`.ask`](../examples/02-web-studio-and-cartridges.md) 카트리지로 저장하고, 워크스페이스와 모델 상태 양쪽의 변경 사항을 롤백할 수 있습니다. 이를 통해 실제로 동작하는 산출물을 얻을 수 있으며, 채팅이 끝난 후에도 계속 활용할 수 있습니다.

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <b>한국어</b> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **위 단계들을 기록했습니다 (단계 클릭 시 재현 가능):**
>
> 1. **[일상 프롬프트](../examples/01-everyday-prompts.md)** `$ askel`에서 일일 커피 비용을 요약(`4.50, 3.80, 5.20, 4.10, 4.90` → 총 `22.50`, 하루 `4.50`)하고, 석양 하늘 그라디언트를 그려 Askel이 직접 렌더링·시각 확인(`sunset_gradient`, `-1645` 초안 토큰 접힘), 그리고 잡음이 섞인 센서값을 위한 이동 평균 필터를 구축(`smooth_filter`).
> 2. **[브라우저 스튜디오 및 `.ask` 카트리지](../examples/02-web-studio-and-cartridges.md)**: 작은 도구에서 자체 호스팅 웹 UI로 확장(`askel ui --root askel_ui`, `0` 호스트 HTML)하고 서명된 `.ask` 카트리지를 생성.
> 3. **[실시간 RF 및 오디오 신호 체인](../examples/03-rf-signal-chain.md)**: `askel_ui` v1을 `127.0.0.1`에서 실행, `660 Hz`를 `1378.1 Hz`(`BIN 32`)로 전환하고 검증된 호출 트리를 탐색.
> 4. **[궤도 슬링샷 및 공유 프리미티브](../examples/04-orbital-slingshot-reuse.md)**: v2 스튜디오로 업그레이드해 두 물체 RK4 중력 슬링샷(`WIDE`→`CLOSE` 플라이바이)을 추가하고, 신호 체인과 검증된 블록을 공유(`SHARED ×2`, `SHARED ×3` amber).
> 5. **[다중 모델 스튜디오](../examples/05-multi-model-studios.md)**: 두 다른 모델(`DeepSeek-V4.1`와 `GLM-5.3`)이 각각 독립적으로 `WASIp2` 웹 스튜디오를 구축.

*Askel* 은 고대 노르드어 *Áskell*에서 유래했으며, 이는 *Haskell*의 어원이며 핀란드어 *askel*(걸음)과도 관련이 있습니다.

Askel 은 하드웨어 바닥과 가깝게 시작합니다: 로컬 모델, 복사-쓰기 메모리 트리, 원시 하드웨어 버스, 그리고 WebAssembly 샌드박스. 원하는 것을 설명하면 모델이 작은 WebAssembly 도구를 작성하고, 테스트하며, 이를 동작하는 시스템으로 조합합니다.

코딩 지식은 필요하지 않습니다. 깊은 엔지니어링은 필요할 때 언제든 사용할 수 있습니다.

모델이 인터페이스이며, 검증된 도구가 결과물입니다.

## 복잡한 엔지니어링으로의 확장

대규모 코드베이스는 모델이 한 번에 수천 줄의 가변 코드를 컨텍스트에 유지해야 할 때 실패합니다. Askel 은 언어 모델을 위한 함수형 프로그래밍 언어처럼 동작합니다.

각 도구는 작고 상태가 없으며 검증된 함수입니다: 패킷 코덱, FFT, FEM 솔버, 파서, 렌더러, 악기 컨트롤러 등.

도구는 `in -> out` 포트 서명을 갖는 콘텐츠 주소형입니다. `askel tool find` 로 도구를 확인하고 `pipe` 로 조합합니다. 회귀 테스트와 QuickCheck 속성 검사는 이전 테스트나 대수 법칙을 깨는 업그레이드를 거부합니다. 모든 버전은 해시로 롤백할 수 있습니다.

검증이 끝난 도구의 내부는 활성 컨텍스트에서 사라집니다. 모델은 압축된 인터페이스와 도구 목록을 기억하고, 신뢰된 부분만으로 높은 레이어를 조합해 프롬프트 혼잡을 늘리지 않습니다.

경쟁 설계는 복사-쓰기 상태 브랜치를 사용합니다. 죽은 브랜치는 상태와 모델 메모리를 깨끗이 버립니다. 살아남은 브랜치는 증명을 이어갑니다.

하드웨어 응답과 화면 픽셀은 모델의 어텐션에 다시 피드백되어 자체 출력을 검증하고 수정할 수 있게 합니다. 완성된 도구는 모델 없이도 독립 실행이 가능하고, 서명된 단일 파일 `.ask` 카트리지를 만들거나 음성·청취와 같은 실시간 입출력 파이프로 연결할 수 있습니다.

이렇게 순수 언어 요청이 디바이스 드라이버, 물리 시뮬레이션, 신호 체인, 혹은 전체 악기 스택으로 성장합니다. 작은 증명들이 조합됩니다.

## 실제 사용 예

단일 GPU에서 인터랙티브 세션:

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

독립 실행형 CLI 도구 제작, 정적 화살표 타입 검사, `.ask` 카트리지 서명:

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

내장 `fn:`, `stream:`, `pipe:`, `shader:`, `html:`, `svg:` 제로-`rustc` DSL 레퍼런스를 보려면 `askel tool forge --help` 를 실행하세요. 자동 주입된 Rust `WASIp2` 게스트 API(`askel_blobs`, `askel_tools`, `askel_hw`)와 `CAS` 명령을 보려면 `askel tool sdk` 를 실행하세요.

도구가 UI를 제공한다면 다음과 같이 실행합니다:

```sh
askel ui --root <tool>
```

## 왜 WebAssembly인가

`WASIp2` 는 함수형 도구가 실제 하드웨어에서 동작하도록 하는 계약입니다.

**순수성 강제.** 도구는 환경 메모리, 파일 시스템, 네트워크, 하드웨어 접근 권한이 전혀 없습니다. 호출은 `askel:hw/bus` 와 같이 명시적으로 전달된 능력만 받습니다. 도구는 순수 함수처럼 동작하며 롤백 시 호스트 상태를 오염시키지 않습니다.

**결정적 경계.** Write-xor-execute 기계 코드는 연료와 메모리 제한을 갖고 실행됩니다. 잘못된 코드는 밀리초 내에 구조화된 피드백으로 트랩됩니다.

**마이크로초 수준 조합.** 검증된 도구는 `askel:tools/compose` 를 통해 직접 호출되며, 토큰 생성으로 중간 데이터를 라우팅하지 않습니다. 순수 도구는 자동 `(epoch, sha256, input)` 메모이제이션을 사용합니다.

**베어 메탈 이식성.** 동일한 `.wasm` 바이너리는 오늘은 얇은 Linux 슈퍼바이저 위에서, 내일은 베어 메탈 커널 위에서 실행됩니다.

## 플랫폼 및 하드웨어

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **플랫폼:** 네이티브 `x86_64` 및 `aarch64` Linux(라즈베리 파이 5 `askel.target` 포함), `aarch64` macOS(Apple Silicon), 그리고 `x86_64` Windows(`WASIp2` 샌드박스, 제로 `rustc` 컴파일러, 서명된 `.ask` 카트리지, 루프백 웹 UI).
- **컴퓨팅 대상:** 멀티-GPU 텐서-패럴렐 CUDA(`sm_80`~`sm_120`, `K=2 MTP`), 단일-GPU 양자화 Vulkan 1.0+ 및 MoltenVK, 멀티스레드 CPU(`AVX-512` 및 ARM64 `NEON`/`SDOT`), `Hailo-10H` PCIe NPU(`hw:hailo`), Blackwell `QMDV05_00`/`0xCAB5` CoW(PVH/KVM 검증 증거), 라즈베리 파이 5 `tryboot` 리밋. **실험적:** `#![no_std]` `x86_64` UEFI(`ASKEL.EFI`)는 QEMU/OVMF에서만 테스트되었으며, 물리 마더보드 부팅과 물리 EFI GPU 실행은 검증되지 않았습니다([baremetal-gates.md](../baremetal-gates.md), [EFI 개발 및 기록](../../CONTRIBUTING.md#efi-development-and-recording)).
- **I/O 및 실리콘(`askel:hw/bus`):** 기능 제한된 Linux 디바이스, 디스플레이, 카메라, 인간-시트 버스(`USB`, `SCSI SG_IO`, `HID`, `serial`, `I2C`, `SPI`, `GPIO`, `ALSA/PipeWire PCM`, `/dev/fb0` + `evdev` 터치, `PiSP` CSI 카메라 + `hw:hailo`, `hw:tty`, `hw:gui`), 그리고 제로 ` /dev` 결정론적 `.hwjsonl` 재생을 Linux, macOS, Windows에서 지원.

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **라즈베리 파이 5(`askel.target`, `363 MiB` OS RAM)에서 기록:** 로컬 `Qwen3-1.7B`가 Cortex-A76 `SDOT`에서 `WASIp2` `IMX708` CSI 카메라와 `Hailo-10H`(`40 TOPS`) `resnet_v1_50` 분류기를 생성하고, 순수 영어 프롬프트로 4개의 실시간 카메라 장면을 프레임당 `5.88-6.01 ms`에 분류하면서 네이티브 `720×1280` `/dev/fb0` HUD를 터치 디스플레이 2에 표시합니다.

## 설치

Linux(`x86_64` 및 `aarch64`), macOS(`aarch64` Apple Silicon), Windows(`x86_64`)에서 소스 빌드:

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

`v*` 태그가 붙은 GitHub 릴리스는 Linux(`x86_64`, `aarch64`), macOS(`aarch64`), Windows(`x86_64` `.zip`)용 사전 빌드 아카이브와 `SHA256SUMS.txt`를 제공합니다(`Get-FileHash -Algorithm SHA256`로 `SHA256SUMS.txt`와 확인). `install.sh`는 추출 전에 SHA-256 다이제스트를 검증하고(`--version v0.1.0`으로 정확한 태그를 지정), `./host/package-release.sh`는 대상 호스트에 `rustc`가 없어도 오프라인 tarball을 패키징합니다. Linux 아카이브에는 `askel-host`가 포함되며, `x86_64` Linux 아카이브에는 `ASKEL.EFI`도 포함됩니다. 설치 시 ESP를 준비하거나 재부팅하지 않고 이 파일들을 복사합니다. EFI는 여전히 실험적이며 QEMU/OVMF에서만 테스트되었습니다.

Askel 은 9개의 `WASIp2` 스타터 오케스트라를 제공하며, `fn:`, `pipe:`, `stream:`, `shader:`, `html:`, `svg:` `.wasm` 컴포넌트를 `0` `rustc` 로 인프로세스 컴파일합니다. 커스텀 크레이트형 Rust `.wasm` 도구를 만들 때만 호스트 `rustc` `wasm32-wasip2` 가 필요합니다.

## 기존 OS + 에이전트와 비교한 장단점

전통적인 OS는 에이전트에게 수천 개의 사전 설치 앱, 드라이버, 가변 파일 및 전체 쉘 권한을 제공합니다. Askel 은 하드웨어 바닥에서 거의 빈 상태로 시작해 필요에 따라 순수 WebAssembly 도구를 구축합니다.

**장점**

- 순수하고 콘텐츠 주소형인 도구에 능력 제한, 회귀 증명, 직접 `WASIp2`-to-`WASIp2` 조합, 해시 롤백이 적용됩니다.
- 복잡한 시스템이 작은 검증된 부품으로 조립돼, 시스템이 커져도 활성 컨텍스트는 평평하게 유지됩니다.
- 복사-쓰기 상태 트리가 세계 상태와 모델 메모리를 함께 되감습니다.
- 하드웨어·픽셀 피드백으로 모델이 자체 작업을 현실과 비교 검증하고, 완성된 도구는 모델 없이 독립 실행되며, `--allow-tty`/`hw:tty` 및 `--allow-gui`/`hw:gui` 로 인간 사용자처럼 Linux 터미널과 데스크톱 UI를 제어할 수 있습니다.

**단점**

- 로컬 추론은 RAM·VRAM에 의존합니다.
- 다중 GPU 텐서 병렬 및 `K=2 MTP` CUDA-graph 커널은 NVIDIA `sm_80`~`sm_120`을 목표로 합니다.
- `--vulkan` 은 단일 GPU 양자화 밀집 및 `Qwen4` MoE 모델을 Vulkan 1.0+와 MoltenVK에서 실행합니다.
- 도구는 `hw:tty`(`--allow-tty`) 또는 `hw:gui`(`--allow-gui`) 를 명시적으로 부여하지 않으면 호스트 쉘이나 데스크톱 접근 권한이 없습니다.
- `/dev` 하드웨어 버스 바인딩(`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) 및 인간 좌석 버스(`hw:tty`, `hw:gui`)는 Linux에서만 지원됩니다.

## 언어 지원

CLI, 인터랙티브 세션, 루프백 UI 인덱스, README는 12개 언어로 제공됩니다: 영어, 중국어(간체), 스페인어, 힌디어, 아랍어(RTL UI 레이아웃 포함), 포르투갈어, 벵골어, 러시아어, 일본어, 한국어, 프랑스어, 독일어. 기본적으로 `ASKEL_LANG` / `LC_ALL` / `LANG` 를 따르며, CLI에서는 `--lang <code>` 로, 세션 내부에서는 `/lang <code>` 로 지정할 수 있습니다.

표현을 개선하거나 로컬 Rust 빌드 없이 새로운 언어를 시작하려면 [번역 페이지](../translate.html) 를 열어 주세요. 편집 내용은 바로 GitHub 풀 리퀘스트 편집기로 전달됩니다. 자세한 내용은 [Languages and translation](../i18n.md) 를 참고하세요.

## 증명, 신뢰 및 라이선스

- **도구 증명이 확인하는 내용:** 모든 등록 도구는 결정적 입출력 회귀 사례, 선택적 `QuickCheck` 속성 법칙(`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`)과 반례 축소, 정적 `0`-net/`0`-FS WASI 임포트 검증, 연료 제한, NIST FIPS 204 `ML-DSA-65` 포스트-양자 서명을 포함합니다. 이 게이트는 회귀, 패닉, 능력 누수를 잡아내지만 전체 형식 사양 동등성을 증명하지는 않습니다.
- **카트리지 신뢰:** `askel unpack <file.ask>` 은 `ML-DSA-65` + SHA-256 무결성을 검증하고, 기본적으로 외부 키(`UntrustedAuthor`)를 거부하며(`--trust-pubkey <64hex>` 로 허용), 번들된 모든 테스트를 `hw_bus = None` 으로 재실행하고, 환경 하드웨어 접근을 절대 부여하지 않습니다. 하드웨어 접근은 런타임에 명시적으로 허용됩니다.
- **라이선스 경계:** Askel 호스트 런타임은 `AGPL-3.0-or-later` 입니다. 사용자가 만들고 표준 `WASIp2`/stdio 인터페이스를 통해 교환하는 독립 `.wasm` 도구와 `.ask` 카트리지는 사용자가 선택한 라이선스를 가집니다.

Copyright (C) 2026 GlassOnTin. Read [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md), [verification V1-V68](../../forge/verification/), [NOTICE](../../NOTICE), and [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
