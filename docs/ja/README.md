# Askel

**LLM をすでにお持ちですか？** Askel は、プロンプトを小さな [WASIp2](https://wasi.dev/) ツールに変換します。このツールはテストや再利用ができ、リソース制限と明示的なハードウェア権限を設けて実行できます。ツールを組み合わせたり、署名付き [`.ask`](../examples/02-web-studio-and-cartridges.md) カートリッジとして保存したり、ワークスペースとモデルの状態の両方に対する変更をロールバックしたりできます。チャット終了後も役立つ、実際に動作する成果物が得られます。

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <b>日本語</b> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **記録された手順（クリックで再現）:**
>
> 1. **[日常のプロンプト](../examples/01-everyday-prompts.md)** `$ askel` で：日々のコーヒー支出を集計（`4.50, 3.80, 5.20, 4.10, 4.90` → 合計 `22.50`、1日あたり `4.50`）、夕焼け空のグラデーションを描き Askel が自動で確認（`sunset_gradient`、`-1645` トークン折りたたみ）、ノイズの多いセンサーデータ用に移動平均フィルタを作成（`smooth_filter`）。
> 2. **[ブラウザスタジオと `.ask` カートリッジ](../examples/02-web-studio-and-cartridges.md)**：小規模ツールからセルフホスト型ウェブ UI に拡張（`askel ui --root askel_ui`、`0` ホスト HTML）し、署名付き `.ask` カートリッジを生成。
> 3. **[ライブRFとオーディオ信号チェーン](../examples/03-rf-signal-chain.md)**：`askel_ui` v1 を `127.0.0.1` で起動、`660 Hz` から `1378.1 Hz`（`BIN 32`）へ切り替え、検証済みコールツリーをパン。
> 4. **[軌道スリングショットと共有プリミティブ](../examples/04-orbital-slingshot-reuse.md)**：v2 スタジオに二体 RK4 重力スリングショットを追加（`WIDE` から `CLOSE` へのフライバイ）し、信号チェーンと検証済みブロックを共有（`SHARED ×2`、`SHARED ×3`）。
> 5. **[マルチモデルスタジオ](../examples/05-multi-model-studios.md)**：別モデル（`DeepSeek-V4.1` と `GLM-5.3`）がそれぞれ独自の `WASIp2` ウェブスタジオを構築。

*Askel* は古ノルド語の *Áskell*（Haskell の語源）とフィンランド語の *askel*（ステップ）に由来します。

Askel はハードウェア層に近いところから始まります。ローカルモデル、コピーオンライトのメモリツリー、ローハードウェアバス、WebAssembly サンドボックスです。欲しいものを記述すると、モデルが小さな WebAssembly ツールを書き、テストし、動作するシステムに組み立てます。

プログラミングの知識は不要です。深いエンジニアリングは必要に応じて利用できます。

インターフェースはモデルです。検証済みツールが成果物です。

## 複雑なエンジニアリングへのスケーリング

大規模コードベースは、モデルが一度に数千行の可変コードを保持しなければならないと失敗します。Askel は言語モデル向けの関数型プログラミング言語のように構築されます。

各ツールは小さく、ステートレスで、検証済みの関数です。パケットコーデック、FFT、FEM ソルバー、パーサ、レンダラ、楽器コントローラなどが該当します。

ツールはコンパクトな `in -> out` ポートシグネチャでコンテンツアドレス化されます。`askel tool find` で一覧確認し、`pipe` で組み合わせます。回帰テストと QuickCheck の性質チェックにより、既存テストや代数法則を破るアップグレードは拒否されます。任意のバージョンはハッシュでロールバック可能です。

検証が完了すると、ツール内部はアクティブコンテキストから離れます。モデルはコンパクトなインターフェースとツール在庫を記憶し、信頼できる部品だけで上位レイヤを組み立て、プロンプトの肥大化を防ぎます。

競合設計はコピーオンライトの状態分岐で動作します。不要な分岐は状態とモデルの記憶をきれいに破棄します。残存する分岐は証明を引き継ぎます。

ハードウェアからの応答や画面ピクセルはモデルの注意にフィードバックされ、出力を検証・修正できます。完成したツールはインポートして単体で実行でき、モデルをロードせずに動作し、署名済みの単一ファイル `.ask` カートリッジにパックしたり、音声やマイク入力などのライブパイプとして接続できます。

このように、単純な言語要求がデバイスドライバ、物理シミュレーション、信号チェーン、あるいはフル楽器スタックへと成長します。小さな証明が組み合わさります。

## 実際の使用例

単一 GPU での対話セッション:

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

スタンドアロン CLI ツールの鍛造、静的型チェック、`.ask` カートリッジ署名:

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

組み込みの `fn:`, `stream:`, `pipe:`, `shader:`, `html:`, `svg:` ゼロ `rustc` DSL リファレンスは `askel tool forge --help` で確認できます。自動注入される Rust `WASIp2` ゲスト API（`askel_blobs`, `askel_tools`, `askel_hw`）と `CAS` コマンドは `askel tool sdk` で取得できます。

ツールが UI を提供する場合は次のように実行します:

```sh
askel ui --root <tool>
```

## なぜ WebAssembly か

`WASIp2` は、関数型ツールが実ハードウェア上で動作するための契約です。

**純粋性の強制** ツールは環境メモリ、ファイルシステム、ネットワーク、ハードウェアへのアクセスを持ちません。呼び出しは `askel:hw/bus`（生 I/O）や `askel:blobs/cas`（読み取り専用重みテーブル）など、明示的に渡された能力だけを受け取ります。ツールは純粋関数として振る舞い、ロールバック時にホスト状態を汚染できません。

**決定的な境界** 書き込み-xor-実行コードは燃料とメモリ上限がハードに設定されます。悪質なコードはミリ秒単位で構造化されたフィードバックとしてトラップし、マシンをハングさせません。

**マイクロ秒レベルの合成** 検証済みツールは `askel:tools/compose` を介して直接呼び合い、トークン生成を経由しません。純粋ツールは自動的に `(epoch, sha256, input)` メモ化されます。

**ベアメタル移植性** 同一の `.wasm` バイナリは、現在は薄い Linux スーパーバイザ上で、将来はベアメタルカーネル上でも動作します。

## プラットフォームとハードウェア

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **プラットフォーム:** ネイティブ `x86_64` と `aarch64` Linux（Raspberry Pi 5 `askel.target` を含む）、`aarch64` macOS（Apple Silicon）、および `x86_64` Windows（`WASIp2` サンドボックス、ゼロ `rustc` コンパイラ、署名済み `.ask` カートリッジ、ループバック Web UI）。
- **コンピュート対象:** マルチ GPU テンソル並列 CUDA（`sm_80` から `sm_120`、`K=2 MTP`）、シングル GPU 量子化 Vulkan 1.0+ と MoltenVK、マルチスレッド CPU（`AVX-512` と ARM64 `NEON`/`SDOT`）、`Hailo-10H` PCIe NPU（`hw:hailo`）、Blackwell `QMDV05_00` / `0xCAB5` CoW（PVH/KVM での実証）、Raspberry Pi 5 `tryboot` リム。**実験的:** `#![no_std]` `x86_64` UEFI（`ASKEL.EFI`）は QEMU/OVMF でのみテストされています。物理マザーボードでの起動と物理 EFI GPU での実行は未検証です（[baremetal-gates.md](../baremetal-gates.md)、[EFI の開発と記録](../../CONTRIBUTING.md#efi-development-and-recording)）。
- **I/O とシリコン (`askel:hw/bus`):** 機能制御された Linux デバイス、ディスプレイ、カメラ、ヒューマンシートバス（`USB`、`SCSI SG_IO`、`HID`、`serial`、`I2C`、`SPI`、`GPIO`、`ALSA/PipeWire PCM`、`/dev/fb0` + `evdev` タッチ、`PiSP` CSI カメラ + `hw:hailo`、`hw:tty`、`hw:gui`）、さらにゼロ ` /dev` 決定論的 `.hwjsonl` 再生を Linux、macOS、Windows で提供。

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **Raspberry Pi 5 (`askel.target`、`363 MiB` OS RAM) で記録:** ローカル `Qwen3-1.7B` が Cortex-A76 `SDOT` で `WASIp2` `IMX708` CSI カメラ + `Hailo-10H`（`40 TOPS`）`resnet_v1_50` 分類器をプレーン英語プロンプトから生成し、1 フレームあたり `5.88-6.01 ms` で 4 つのライブカメラシーンを分類しながら、ネイティブ `720×1280` `/dev/fb0` HUD をタッチディスプレイ 2 に表示。

## インストール

Linux（`x86_64` と `aarch64`）、macOS（`aarch64` Apple Silicon）、Windows（`x86_64`）向けにソースからビルドできます。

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

タグ `v*` の GitHub リリースは、Linux（`x86_64`、`aarch64`）、macOS（`aarch64`）、Windows（`x86_64` の `.zip`）用の事前ビルドアーカイブと `SHA256SUMS.txt` を公開し、`Get-FileHash -Algorithm SHA256` で `SHA256SUMS.txt` と照合して検証できます。`install.sh` は抽出前に SHA-256 ダイジェストを検証し、`--version v0.1.0` で正確なタグを固定します。また、`./host/package-release.sh` はターゲットホストに `rustc` が不要なオフライン tarball をパッケージ化します。Linux アーカイブには `askel-host` が含まれ、`x86_64` Linux アーカイブには `ASKEL.EFI` も含まれます。インストールでは ESP を準備したり再起動したりせず、これらのファイルをコピーするだけです。EFI は引き続き実験的で、QEMU/OVMF でのみテストされています。

Askel は 9 ツールの `WASIp2` スタータオーケストラを提供し、`fn:`, `pipe:`, `stream:`, `shader:`, `html:`, `svg:` の `.wasm` コンポーネントをプロセス内で `0` `rustc` でコンパイルします。カスタムクレート形式の Rust `.wasm` ツールを作る場合のみ、ホスト側の `rustc` `wasm32-wasip2` が必要です。

## 従来の OS + エージェントとの比較

従来の OS はエージェントに何千もの事前インストール済みアプリ、ドライバ、可変ファイル、フルシェル権限を与えます。Askel はハードウェア層でほぼ空の状態から始まり、必要に応じて純粋な WebAssembly ツールを構築します。

**メリット**

- 純粋でコンテンツアドレス化されたツール。能力が強制され、回帰証明と直接的な `WASIp2`-to-`WASIp2` 合成、ハッシュロールバックが可能。
- 小さな検証済み部品から複雑システムを組み立てられ、システムが大きくなってもアクティブコンテキストは平坦なまま。
- コピーオンライト状態ツリーが世界状態とモデルメモリを同時に巻き戻す。
- ハードウェアとピクセルのフィードバックによりモデルが自らの出力を現実と照合でき、完成ツールはスタンドアロンで実行可能。`--allow-tty`/`hw:tty`、`--allow-gui`/`hw:gui` による明示的なヒューマンシート権限で `WASIp2` ツールが Linux ターミナルやデスクトップ UI を人間ユーザーのように操作できる。

**デメリット**

- ローカルでの推論は使用可能な RAM と VRAM に依存します。
- マルチ GPU テンソル並列と `K=2 MTP` CUDA グラフカーネルは NVIDIA `sm_80` から `sm_120` を対象とします。
- `--vulkan` は単一 GPU で量子化された密集モデルと `Qwen4` MoE モデルを Vulkan 1.0+ と MoltenVK 上で実行します。
- ツールは明示的に `hw:tty`（`--allow-tty`）や `hw:gui`（`--allow-gui`）を付与しない限り、ホストシェルやデスクトップへのアクセス権を持ちません。
- `/dev` ハードウェアバスバインディング（`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`）やヒューマンシートバス（`hw:tty`, `hw:gui`）は Linux が必要です。

## 言語対応

CLI、対話セッション、ループバック UI インデックス、README は 12 言語で利用可能です：英語、中国語（簡体字）、スペイン語、ヒンディー語、アラビア語（RTL UI レイアウト対応）、ポルトガル語、ベンガル語、ロシア語、日本語、韓国語、フランス語、ドイツ語。デフォルトは `ASKEL_LANG` / `LC_ALL` / `LANG` に従い、CLI では `--lang <code>`、セッション内では `/lang <code>` で指定できます。

表現の改善やローカル Rust ビルドなしで新言語を始めたい場合は、[translation page](../translate.html) を開いてください。編集は直接 GitHub のプルリクエストエディタに送られます。詳細は [Languages and translation](../i18n.md) を参照してください。

## 証明、信頼、ライセンス

- **ツール証明の内容**：登録されたすべてのツールは決定的な入出力回帰ケース、オプションの `QuickCheck` 性質法則（`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`）とカウンタ例縮小、静的 `0`-net/`0`-FS WASI インポート検証、燃料上限、NIST FIPS 204 `ML-DSA-65` ポスト量子署名を持ちます。これにより回帰やパニック、能力漏洩を検出しますが、完全な形式的仕様等価性を証明するわけではありません。
- **カートリッジの信頼性**：`askel unpack <file.ask>` は `ML-DSA-65` + SHA-256 の整合性を検証し、既定で外部キーは拒否します（`UntrustedAuthor`；`--trust-pubkey <64hex>` で許可）。同梱テストはすべて `hw_bus = None` で再生され、環境への暗黙的なハードウェアアクセスは付与されません。ハードウェアアクセスは実行時に明示的に要求されます。
- **ライセンス境界**：Askel のホストランタイムは `AGPL-3.0-or-later` です。独立した `.wasm` ツールや `.ask` カートリッジは、標準 `WASIp2` / stdio インターフェースを介して交換する場合、作者が選択したライセンスが適用されます。

Copyright (C) 2026 GlassOnTin. Read [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md), [verification V1-V68](../../forge/verification/), [NOTICE](../../NOTICE), and [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
