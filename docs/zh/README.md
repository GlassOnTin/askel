# Askel

**已经有 LLM 了吗？** Askel 可以将提示词转换为小型 [WASIp2](https://wasi.dev/) 工具，你可以测试和复用它，并在资源有上限、硬件权限明确的情况下运行它。你可以组合工具，将其保存为带签名的 [`.ask`](../examples/02-web-studio-and-cartridges.md) 卡匣，并回滚对工作区和模型状态所做的更改。它为你提供可实际使用的成果，聊天结束后依然有用。

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <b>简体中文</b> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **记录的步骤（点击任一步骤复现）：**
>
> 1. **[日常提示](../examples/01-everyday-prompts.md)** 在 `$ askel` 中：汇总每日咖啡支出 (`4.50, 3.80, 5.20, 4.10, 4.90` → `22.50` 总计，`4.50`/天)，绘制日落天空渐变并由 Askel 自检 (`sunset_gradient`, `-1645` 草稿令牌折叠)，以及构建可复用的移动平均滤波器用于噪声传感器读取 (`smooth_filter`)。
> 2. **[浏览器工作室与 `.ask` cartridge](../examples/02-web-studio-and-cartridges.md)**：从小工具扩展到自托管网页 UI (`askel ui --root askel_ui`, `0` 主机 HTML) 与签名的 `.ask` cartridge。
> 3. **[实时射频与音频信号链](../examples/03-rf-signal-chain.md)**：`askel_ui` v1 在 `127.0.0.1`，将 `660 Hz` 切换至 `1378.1 Hz` (`BIN 32`) 并在已验证的调用树中平移。
> 4. **[轨道弹弓与共享原语](../examples/04-orbital-slingshot-reuse.md)**：升级至 v2 工作室，添加双体 RK4 重力弹弓 (`WIDE` 到 `CLOSE` 近掠) 并与信号链共享已验证块 (`SHARED ×2`, `SHARED ×3` 为琥珀色)。
> 5. **[多模型工作室](../examples/05-multi-model-studios.md)**：另外两种模型 (`DeepSeek-V4.1` 与 `GLM-5.3`) 各自独立打造自己的 `WASIp2` 网页工作室。

*Askel* 来自古诺尔斯语 *Áskell*，是 *Haskell* 的词根，也来源于芬兰语 *askel*，意为“一步”。

Askel 从硬件底层开始：本地模型、写时复制内存树、原始硬件总线以及 WebAssembly 沙箱。你描述需求，模型生成小型 WebAssembly 工具，测试并组合成可工作的系统。

不需要任何编码知识。深度工程能力在需要时仍可使用。

模型本身即为接口。经过验证的工具即为产出。

## 扩展到复杂工程

当模型一次需要在上下文中保持数千行可变代码时，大型代码库会失效。Askel 像为语言模型设计的函数式编程语言一样构建。

每个工具都是小型、无状态、已验证的函数：数据包编解码器、FFT、有限元求解器、解析器、渲染器、仪器控制器等。

工具使用紧凑的 `in -> out` 端口签名进行内容寻址。使用 `askel tool find` 查看工具，使用 `pipe` 进行组合。回归测试和 QuickCheck 属性检查会拒绝破坏已有测试或代数律的升级。任何版本都可以通过哈希回滚。

验证后，工具的内部实现离开活动上下文。模型只记住紧凑的接口和工具清单，然后从受信任的部件组合更高层，而不会增加提示的杂乱。

竞争设计运行在写时复制的状态分支上。死分支会干净地丢弃其状态以及模型对它们的记忆。存活的分支则携带其证明向前推进。

硬件回复和渲染的屏幕像素会反馈到模型的注意力中，使其能够检查并纠正自己的输出。完成的工具可以导入、独立运行而无需加载模型，打包成签名的单文件 `.ask` 卡带，或作为实时输入输出管道（如语音和听觉）使用。

这就是普通语言请求如何演化为设备驱动、物理仿真、信号链或完整的仪器栈。小型证明，组合而成。

## 实际使用

单 GPU 的交互会话：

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

独立 CLI 工具锻造、静态箭头类型检查以及 `.ask` 卡带签名：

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

运行 `askel tool forge --help` 可查看内置的 `fn:`, `stream:`, `pipe:`, `shader:`, `html:`, `svg:` 零 `rustc` DSL 参考。运行 `askel tool sdk` 可获取自动注入的 Rust `WASIp2` 客户端 API（`askel_blobs`, `askel_tools`, `askel_hw`）和 `CAS` 命令。

如果工具提供 UI，使用以下方式运行：

```sh
askel ui --root <tool>
```

## 为什么使用 WebAssembly

`WASIp2` 是让函数式工具在真实硬件上可靠运行的契约。

**强制纯净。** 工具没有环境内存、文件系统、网络或硬件访问。调用只能获得显式传入的能力，例如原始 I/O 的 `askel:hw/bus` 或只读权重表的 `askel:blobs/cas`。工具表现为纯函数，回滚时不会污染宿主状态。

**确定性界限。** 写-xor-执行机器码在硬性燃料和内存限制下运行。错误代码在毫秒内捕获并提供结构化反馈，而不会导致机器卡死。

**微秒级组合。** 已验证的工具通过 `askel:tools/compose` 直接相互调用，无需把中间数据路由回 token 生成阶段。纯工具使用自动的 `(epoch, sha256, input)` 记忆化。

**裸金属可移植性。** 同一 `.wasm` 二进制今天可以在轻量 Linux 监督进程上运行，明天可以在裸金属内核上运行。

## 平台与硬件

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **平台：** 原生 `x86_64` 与 `aarch64` Linux（包括树莓派 5 `askel.target`），`aarch64` macOS（Apple Silicon），以及 `x86_64` Windows（`WASIp2` 沙箱、零 `rustc` 编译器、已签名 `.ask` 卡带、回环网页 UI）。
- **计算目标：** 多 GPU 张量并行 CUDA（`sm_80` 到 `sm_120`，`K=2 MTP`），单 GPU 量化 Vulkan 1.0+ 与 MoltenVK，多线程 CPU（`AVX-512` 与 ARM64 `NEON`/`SDOT`），`Hailo-10H` PCIe NPU（`hw:hailo`），Blackwell `QMDV05_00` / `0xCAB5` CoW（PVH/KVM 验证证据），和树莓派 5 `tryboot` 分支。**实验性：** `#![no_std]` `x86_64` UEFI（`ASKEL.EFI`）仅在 QEMU/OVMF 下测试；物理主板启动和物理 EFI GPU 执行均未验证（[baremetal-gates.md](../baremetal-gates.md)，[EFI 开发与记录](../../CONTRIBUTING.md#efi-development-and-recording)）。
- **I/O 与硅层（`askel:hw/bus`）：** 受能力限制的 Linux 设备、显示、摄像头和人机总线（`USB`、`SCSI SG_IO`、`HID`、`serial`、`I2C`、`SPI`、`GPIO`、`ALSA/PipeWire PCM`、`/dev/fb0` + `evdev` 触摸、`PiSP` CSI 摄像头 + `hw:hailo`、`hw:tty`、`hw:gui`），以及零 ` /dev` 确定性 `.hwjsonl` 重放，适用于 Linux、macOS 与 Windows。

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **在树莓派 5 (`askel.target`, `363 MiB` OS RAM) 上记录：** 本地 `Qwen3-1.7B` 在 Cortex-A76 `SDOT` 上锻造并组合 `WASIp2` `IMX708` CSI 摄像头 + `Hailo-10H`（`40 TOPS`）`resnet_v1_50` 分类器，依据纯英文提示，对 4 场实时摄像头画面进行 `5.88-6.01 ms` 每帧的分类，同时在触摸显示屏 2 上驱动原生 `720×1280` `/dev/fb0` HUD。

## 安装

Linux（`x86_64` 与 `aarch64`）、macOS（`aarch64` Apple Silicon）和 Windows（`x86_64`），从源码编译：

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

标记为 `v*` 的 GitHub Releases 会发布 Linux（`x86_64`、`aarch64`）、macOS（`aarch64`）以及 Windows（`x86_64` `.zip`）的预构建压缩包和 `SHA256SUMS.txt`（可使用 `Get-FileHash -Algorithm SHA256` 对照 `SHA256SUMS.txt` 验证）。`install.sh` 在解压前会验证 SHA-256 摘要（`--version v0.1.0` 固定使用特定标签），而 `./host/package-release.sh` 则在离线环境下打包 tar 包，无需目标主机上安装 `rustc`。Linux 压缩包均包含 `askel-host`；`x86_64` Linux 压缩包还包含 `ASKEL.EFI`。安装过程仅复制这些文件，不会准备 ESP，也不会重启。EFI 仍为实验性功能，且仅在 QEMU/OVMF 下测试。

Askel 附带 9 工具的 `WASIp2` 入门套件，并在进程内使用 `0` `rustc` 编译 `fn:`, `pipe:`, `stream:`, `shader:`, `html:`, `svg:` `.wasm` 组件。宿主的 `rustc` `wasm32-wasip2` 仅在自定义 crate-style Rust `.wasm` 工具时需要。

## 与传统 OS + 代理的优缺点对比

传统 OS 为代理提供数千个预装的应用、驱动、可变文件以及完整的 shell 权限。Askel 几乎从硬件底层的空白开始，根据需要构建纯 WebAssembly 工具。

**优势**

- 纯粹、内容寻址的工具，具备强制能力、回归证明、直接 `WASIp2`-to-`WASIp2` 组合以及哈希回滚。
- 复杂系统由小型已验证部件组装，系统规模增长时活动上下文保持平坦。
- 写时复制状态树可同时回滚世界状态和模型记忆。
- 硬件与像素反馈让模型能够将自己的工作与现实对照检查，完成的工具可独立运行，显式的人机座位授权（`--allow-tty` / `hw:tty`、`--allow-gui` / `hw:gui`）让 `WASIp2` 工具像人类用户一样驱动 Linux 终端和桌面 UI。

**劣势**

- 本地推理受限于 RAM 与 VRAM 大小。
- 多 GPU 张量并行和 `K=2 MTP` CUDA-graph 内核面向 NVIDIA `sm_80` 至 `sm_120`。
- `--vulkan` 在 Vulkan 1.0+ 与 MoltenVK 上运行单 GPU 量化密集和 `Qwen4` MoE 模型。
- 除非显式授权 `hw:tty`（`--allow-tty`）或 `hw:gui`（`--allow-gui`），工具没有任何宿主 shell 或桌面访问权限。
- 直接的 `/dev` 硬件总线绑定（`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`）以及人机座位总线（`hw:tty`, `hw:gui`）需要 Linux 环境。

## 语言支持

CLI、交互会话、回环 UI 索引以及 README 提供 12 种语言版本：英语、中文（简体）、西班牙语、印地语、阿拉伯语（含 RTL UI 布局）、葡萄牙语、孟加拉语、俄语、日语、韩语、法语和德语。Askel 默认遵循 `ASKEL_LANG` / `LC_ALL` / `LANG`，也可以在 CLI 上使用 `--lang <code>`，或在会话内部使用 `/lang <code>`。

若想改进表述或在没有本地 Rust 编译环境的情况下新增语言，请打开[翻译页面](../translate.html)；编辑会直接提交到 GitHub 的 pull-request 编辑器。详情请参见[语言与翻译](../i18n.md)。

## 证明、信任与许可证

- **工具证明检查内容：** 每个已注册工具携带确定性的输入/输出回归案例，可选的 `QuickCheck` 属性律（`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`）并支持反例缩小，静态 `0`-net/`0`-FS WASI 导入验证，燃料上限，以及 NIST FIPS 204 `ML-DSA-65` 后量子签名。这些门槛捕获回归、崩溃和能力泄漏，而非完整形式化规格等价证明。
- **卡带信任：** `askel unpack <file.ask>` 验证 `ML-DSA-65` + SHA-256 完整性，默认拒绝未知外部密钥（`UntrustedAuthor`；可使用 `--trust-pubkey <64hex>`），在 `hw_bus = None` 环境下重放所有捆绑测试，且永不授予环境硬件访问。硬件访问始终在运行时显式授权。
- **许可证边界：** Askel 主机运行时采用 `AGPL-3.0-or-later`。独立的 `.wasm` 工具和 `.ask` 卡带由你自行构建并通过标准 `WASIp2` / stdio 接口交换，使用你选择的许可证。

Copyright (C) 2026 GlassOnTin. 阅读 [VISION.md](../../VISION.md)、[SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md)、[AGENTS.md](../../AGENTS.md)、[verification V1-V68](../../forge/verification/)、[NOTICE](../../NOTICE) 与 [LICENSE](../../LICENSE)（AGPL-3.0-or-later）。
