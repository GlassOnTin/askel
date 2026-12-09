# Askel

**আপনার কাছে কি ইতিমধ্যেই একটি LLM আছে?** Askel একটি প্রম্পটকে ছোট [WASIp2](https://wasi.dev/) টুলে রূপান্তরিত করে, যা আপনি পরীক্ষা করতে, পুনরায় ব্যবহার করতে এবং সীমাবদ্ধ রিসোর্স ও সুস্পষ্ট হার্ডওয়্যার অনুমতি নিয়ে চালাতে পারেন। আপনি টুলগুলো একত্রিত করতে, সেগুলো স্বাক্ষরিত [`.ask`](../examples/02-web-studio-and-cartridges.md) কার্ট্রিজ হিসেবে সংরক্ষণ করতে এবং ওয়ার্কস্পেস ও মডেলের অবস্থা দুটোতেই করা পরিবর্তন পূর্বাবস্থায় ফিরিয়ে নিতে পারেন। এটি আপনাকে এমন কার্যকর আর্টিফ্যাক্ট দেয়, যা চ্যাট শেষ হওয়ার পরও উপযোগী থাকে।

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <b>বাংলা</b>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **উপরের ধাপগুলো রেকর্ড করা হয়েছে (পুনরায় চালাতে কোনো ধাপেই ক্লিক করুন):**
>
> 1. **[দৈনন্দিন প্রম্পট](../examples/01-everyday-prompts.md)** `$ askel`-এ: দৈনিক কফি খরচের সারসংক্ষেপ (`4.50, 3.80, 5.20, 4.10, 4.90` → মোট `22.50`, প্রতিদিন `4.50`), সূর্যাস্তের আকাশের গ্রেডিয়েন্ট আঁকা (`sunset_gradient`, `-1645` ড্রাফ্ট টোকেন ভাঁজ করা) এবং শোরযুক্ত সেন্সর রিডিংয়ের জন্য পুনর্ব্যবহারযোগ্য মুভিং-এভারেজ ফিল্টার তৈরি (`smooth_filter`)।
> 2. **[ব্রাউজার স্টুডিও ও `.ask` কার্ট্রিজ](../examples/02-web-studio-and-cartridges.md)**: ছোট টুল থেকে স্ব-হোস্টেড ওয়েব UI-তে স্কেল আপ (`askel ui --root askel_ui`, `0` হোস্ট HTML) এবং স্বাক্ষরিত `.ask` কার্ট্রিজ।
> 3. **[লাইভ RF ও অডিও সিগন্যাল চেইন](../examples/03-rf-signal-chain.md)**: `askel_ui` v1 `127.0.0.1`-এ, `660 Hz` থেকে `1378.1 Hz`-এ পরিবর্তন (`BIN 32`) এবং যাচাই করা কল ট্রি জুড়ে প্যানিং।
> 4. **[কক্ষীয় স্লিংশট ও শেয়ার্ড প্রিমিটিভস](../examples/04-orbital-slingshot-reuse.md)**: v2 স্টুডিওতে দুই-দেহ RK4 গ্র্যাভিটি স্লিংশট যোগ করা (`WIDE` থেকে `CLOSE` ফ্লাইবাই) যা সিগন্যাল চেইনের সাথে যাচাই করা ব্লক শেয়ার করে (`SHARED ×2`, `SHARED ×3` অ্যাম্বারে)।
> 5. **[মাল্টি-মডেল স্টুডিওস](../examples/05-multi-model-studios.md)**: দুটি অন্য মডেল (`DeepSeek-V4.1` এবং `GLM-5.3`) স্বতন্ত্রভাবে তাদের নিজস্ব `WASIp2` ওয়েব স্টুডিও গড়ে তুলছে।

*Askel* শব্দটি পুরনো নর্স *Áskell* থেকে এসেছে, যা *Haskell* এর মূল, এবং ফিনিশ *askel*, অর্থাৎ “ধাপ”।

Askel হার্ডওয়্যার ফ্লোরের কাছাকাছি শুরু হয়: একটি লোকাল মডেল, কপি-অন-রাইট মেমরি ট্রি, একটি র' হার্ডওয়্যার বাস, এবং একটি WebAssembly স্যান্ডবক্স। আপনি যা চান তা বর্ণনা করুন। মডেল ছোট WebAssembly টুল লিখে, সেগুলো পরীক্ষা করে, এবং কাজের সিস্টেমে সংযুক্ত করে।

কোডিং জ্ঞান প্রয়োজন নেই। গভীর ইঞ্জিনিয়ারিং আপনার প্রয়োজন অনুযায়ী উপলব্ধ থাকে।

মডেলই ইন্টারফেস। যাচাই করা টুলগুলোই পণ্য।

## জটিল ইঞ্জিনিয়ারিংয়ে স্কেলিং

বড় কোডবেসে মডেলকে একসাথে হাজার হাজার পরিবর্তনশীল লাইন ধরে রাখতে হয়, যা ব্যর্থ হয়। Askel একটি ফাংশনাল প্রোগ্রামিং ভাষার মতো কাজ করে, যা ভাষা মডেলের জন্য তৈরি।

প্রতিটি টুল একটি ছোট, স্টেটলেস, যাচাই করা ফাংশন: একটি প্যাকেট কোডেক, একটি FFT, একটি FEM সলভার, একটি পার্সার, একটি রেন্ডারার, একটি ইনস্ট্রুমেন্ট কন্ট্রোলার।

টুলগুলো কন্টেন্ট-অ্যাড্রেসড এবং সংক্ষিপ্ত `in -> out` পোর্ট সিগনেচার থাকে। `askel tool find` দিয়ে সেগুলো দেখুন এবং `pipe` দিয়ে সংযুক্ত করুন। রিগ্রেশন টেস্ট এবং QuickCheck প্রপার্টি র‍্যাচেটগুলো এমন আপগ্রেড প্রত্যাখ্যান করে যা পূর্বের টেস্ট বা বীজগাণিতিক নিয়ম ভঙ্গ করে। যেকোনো সংস্করণ হ্যাশের মাধ্যমে রোলব্যাক করা যায়।

একবার যাচাই হলে, টুলের অভ্যন্তরীণ অংশ সক্রিয় কন্টেক্সটে থাকে না। মডেল সংক্ষিপ্ত ইন্টারফেস এবং টুল ইনভেন্টরি মনে রাখে, তারপর বিশ্বাসযোগ্য অংশ থেকে উচ্চ স্তরের লেয়ার সংযুক্ত করে, প্রম্পটের গুছিয়ে না বাড়িয়ে।

প্রতিযোগী ডিজাইনগুলো কপি-অন-রাইট স্টেট শাখায় চলে। মৃত শাখা তাদের স্টেট এবং মডেলের স্মৃতি উভয়ই পরিষ্কারভাবে বাদ দেয়। বেঁচে থাকা শাখা তাদের প্রমাণ সামনে নিয়ে যায়।

হার্ডওয়্যার রেপ্লাই এবং রেন্ডার করা স্ক্রিন পিক্সেল মডেলের মনোযোগে ফিরে আসে, যাতে এটি নিজের আউটপুট চেক এবং সংশোধন করতে পারে। শেষ করা টুলগুলো ইম্পোর্ট করা, মডেল লোড না করে স্ট্যান্ডঅলোন চালানো, সাইন করা একক-ফাইল `.ask` কার্ট্রিজে প্যাক করা, অথবা ভয়েস ও ইয়ার্সের মতো লাইভ ইনপুট ও আউটপুট পাইপে সংযুক্ত করা যায়।

এভাবেই একটি সাধারণ ভাষার অনুরোধ ডিভাইস ড্রাইভার, ফিজিক্স সিমুলেশন, সিগন্যাল চেইন, অথবা সম্পূর্ণ ইনস্ট্রুমেন্ট স্ট্যাকের রূপ নেয়। ছোট প্রমাণ, সংযুক্ত।

## বাস্তবে

একক GPU তে ইন্টারেক্টিভ সেশন:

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

স্ট্যান্ডঅলোন CLI টুল ফোর্জিং, স্ট্যাটিক অ্যারো টাইপ-চেকিং, এবং `.ask` কার্ট্রিজ সাইনিং:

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

`askel tool forge --help` চালিয়ে বিল্ট-ইন `fn:`, `stream:`, `pipe:`, `shader:`, `html:`, এবং `svg:` জিরো-`rustc` DSL রেফারেন্স দেখুন। `askel tool sdk` চালিয়ে স্বয়ংক্রিয়ভাবে ইনজেক্টেড রাস্ট `WASIp2` গেস্ট API (`askel_blobs`, `askel_tools`, `askel_hw`) এবং `CAS` কমান্ডগুলো পান।

যদি কোনো টুল UI প্রকাশ করে, নিম্নলিখিতভাবে চালান:

```sh
askel ui --root <tool>
```

## কেন WebAssembly

`WASIp2` হল চুক্তি, যা ফাংশনাল টুলিংকে বাস্তব হার্ডওয়্যারে ধরে রাখে।

**শুদ্ধতা নিশ্চিত।** টুলের কোনো পরিবেশগত মেমরি, ফাইলসিস্টেম, নেটওয়ার্ক, বা হার্ডওয়্যার অ্যাক্সেস নেই। একটি কল কেবল স্পষ্টভাবে পাস করা ক্ষমতা পায়, যেমন র' I/O এর জন্য `askel:hw/bus` বা রিড-অনলি ওজন টেবিলের জন্য `askel:blobs/cas`। টুলগুলো শুদ্ধ ফাংশন হিসেবে কাজ করে এবং রোলব্যাকের সময় হোস্টের স্টেট দূষণ করতে পারে না।

**নির্ধারিত সীমা।** Write-xor-execute মেশিন কোড কঠোর ফুয়েল এবং মেমরি সীমা সহ চলে। ত্রুটিপূর্ণ কোড মিলিসেকেন্ডে ট্র্যাপ হয়, যা গঠনমূলক ফিডব্যাক দেয়, মেশিন হ্যাং না করে।

**মাইক্রোসেকেন্ড কম্পোজিশন।** যাচাই করা টুলগুলো সরাসরি `askel:tools/compose` এর মাধ্যমে একে অপরকে কল করে, টোকেন জেনারেশনের মাধ্যমে মধ্যবর্তী ডেটা রাউট না করে। শুদ্ধ টুলগুলো স্বয়ংক্রিয় `(epoch, sha256, input)` মেমোইজেশন ব্যবহার করে।

**বেয়ার-মেটাল পোর্টেবিলিটি।** একই `.wasm` বাইনারি আজ পাতলা লিনাক্স সুপারভাইজরে এবং আগামীকাল বেয়ার-মেটাল কার্নেলে চালানো যায়।

## প্ল্যাটফর্ম এবং হার্ডওয়্যার

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **প্ল্যাটফর্ম:** নেটিভ `x86_64` এবং `aarch64` লিনাক্স (র‌্যাসবেরি পাই 5 `askel.target` সহ), `aarch64` macOS (অ্যাপল সিলিকন), এবং `x86_64` উইন্ডোজ (`WASIp2` স্যান্ডবক্স, জিরো-`rustc` কম্পাইলার, সাইনড `.ask` কার্ট্রিজ, এবং লুপব্যাক ওয়েব UI)।
- **কম্পিউট টার্গেট:** মাল্টি-GPU টেনসর-প্যারালেল CUDA (`sm_80` থেকে `sm_120`, `K=2 MTP`), সিঙ্গল-GPU কোয়ান্টাইজড Vulkan 1.0+ এবং MoltenVK, মাল্টি-থ্রেডেড CPU (`AVX-512` এবং ARM64 `NEON`/`SDOT`), `Hailo-10H` PCIe NPU (`hw:hailo`), ব্ল্যাকওয়েল `QMDV05_00` / `0xCAB5` CoW (PVH/KVM প্রমাণসহ), এবং র‌্যাসবেরি পাই 5 `tryboot` লিম্বস। **পরীক্ষামূলক:** `#![no_std]` `x86_64` UEFI (`ASKEL.EFI`) কেবল QEMU/OVMF-এর অধীনে পরীক্ষিত; ফিজিক্যাল মাদারবোর্ড বুট এবং ফিজিক্যাল EFI GPU এক্সিকিউশন যাচাই করা হয়নি ([baremetal-gates.md](../baremetal-gates.md), [EFI ডেভেলপমেন্ট ও রেকর্ডিং](../../CONTRIBUTING.md#efi-development-and-recording))।
- **I/O এবং সিলিকন (`askel:hw/bus`):** ক্যাপাবিলিটি-গেটেড লিনাক্স ডিভাইস, ডিসপ্লে, ক্যামেরা, এবং হিউম্যান-সিট বাস (`USB`, `SCSI SG_IO`, `HID`, `serial`, `I2C`, `SPI`, `GPIO`, `ALSA/PipeWire PCM`, `/dev/fb0` + `evdev` টাচ, `PiSP` CSI ক্যামেরা + `hw:hailo`, `hw:tty`, `hw:gui`), পাশাপাশি জিরো-`/dev` ডিটারমিনিস্টিক `.hwjsonl` রেপ্লে লিনাক্স, macOS, এবং উইন্ডোজে।

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **র‌্যাসবেরি পাই 5 (`askel.target`, `363 MiB` OS RAM) এ রেকর্ড করা:** লোকাল `Qwen3-1.7B` Cortex-A76 `SDOT` ফোর্জ এবং কম্পোজ করে `WASIp2` `IMX708` CSI ক্যামেরা + `Hailo-10H` (`40 TOPS`) `resnet_v1_50` ক্লাসিফায়ার একটি প্লেইন-ইংলিশ প্রম্পট থেকে, প্রতি ফ্রেমে `5.88-6.01 ms` সময়ে ৪টি লাইভ ক্যামেরা দৃশ্য ক্লাসিফাই করে, এবং নেটিভ `720×1280` `/dev/fb0` HUD টাচ ডিসপ্লে ২-এ চালায়।

## ইনস্টল

লিনাক্স (`x86_64` এবং `aarch64`), macOS (`aarch64` Apple Silicon), এবং উইন্ডোজ (`x86_64`) থেকে সোর্সে:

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

`v*` ট্যাগযুক্ত GitHub রিলিজগুলো লিনাক্সের জন্য (`x86_64`, `aarch64`), macOS এর জন্য (`aarch64`) এবং উইন্ডোজের জন্য (`x86_64` `.zip`) প্রি-বিল্ট আর্কাইভ এবং `SHA256SUMS.txt` প্রকাশ করে; `Get-FileHash -Algorithm SHA256` ব্যবহার করে `SHA256SUMS.txt`-এর সঙ্গে যাচাই করুন। `install.sh` এক্সট্র্যাকশনের আগে SHA-256 ডাইজেস্ট যাচাই করে (`--version v0.1.0` নির্দিষ্ট ট্যাগ নির্ধারণ করে), এবং `./host/package-release.sh` টারবল অফলাইন প্যাকেজ করে যাতে টার্গেট হোস্টে `rustc` দরকার না হয়। Linux আর্কাইভগুলোতে `askel-host` অন্তর্ভুক্ত থাকে; `x86_64` Linux আর্কাইভে আরও `ASKEL.EFI` থাকে। ইনস্টলেশন ESP প্রস্তুত না করে বা রিবুট না করেই এই ফাইলগুলো কপি করে। EFI এখনও পরীক্ষামূলক এবং কেবল QEMU/OVMF-এ পরীক্ষিত।

Askel একটি ৯-টুল `WASIp2` স্টার্টার অর্কেস্ট্রা সরবরাহ করে এবং `fn:`, `pipe:`, `stream:`, `shader:`, `html:`, এবং `svg:` `.wasm` কম্পোনেন্টগুলো ইন-প্রসেসে `0` `rustc` দিয়ে কম্পাইল করে। হোস্ট `rustc` `wasm32-wasip2` কেবল কাস্টম ক্রেট-স্টাইল রাস্ট `.wasm` টুলের জন্য প্রয়োজন।

## প্রচলিত OS + এজেন্টের তুলনায় সুবিধা ও অসুবিধা

একটি প্রচলিত OS এজেন্টকে হাজার হাজার প্রি-ইনস্টলড অ্যাপ, ড্রাইভার, পরিবর্তনশীল ফাইল, এবং পূর্ণ শেল অনুমতি দেয়। Askel হার্ডওয়্যার ফ্লোরে প্রায় শূন্য থেকে শুরু করে প্রয়োজন অনুযায়ী শুদ্ধ WebAssembly টুল তৈরি করে।

**সুবিধা**

- শুদ্ধ, কন্টেন্ট-অ্যাড্রেসড টুল, ক্ষমতা নিশ্চিত, রিগ্রেশন প্রমাণ, সরাসরি `WASIp2`-to-`WASIp2` কম্পোজিশন, এবং হ্যাশ রোলব্যাক।
- জটিল সিস্টেম ছোট যাচাই করা অংশ থেকে গঠন করে, ফলে সক্রিয় কন্টেক্সট ফ্ল্যাট থাকে যদিও সিস্টেম বাড়ে।
- কপি-অন-রাইট স্টেট ট্রি বিশ্ব স্টেট এবং মডেল মেমরি একসাথে রিভাইন্ড করে।
- হার্ডওয়্যার ও পিক্সেল ফিডব্যাক মডেলকে বাস্তবের সাথে কাজ চেক করতে দেয়, শেষ করা টুলগুলো মডেল ছাড়া স্ট্যান্ডঅলোন চালায়, এবং স্পষ্ট মানব-সিট গ্রান্ট (`--allow-tty` / `hw:tty` এবং `--allow-gui` / `hw:gui`) দিয়ে `WASIp2` টুলগুলো লিনাক্স টার্মিনাল ও ডেস্কটপ UI মানব ব্যবহারকারীর মতো চালাতে পারে।

**অসুবিধা**

- লোকাল রিজনিং আপনার RAM ও VRAM এর উপর নির্ভরশীল।
- মাল্টি-GPU টেনসর প্যারালেলিজম এবং `K=2 MTP` CUDA-গ্রাফ কের্নেল NVIDIA `sm_80` থেকে `sm_120` লক্ষ্য করে।
- `--vulkan` একক-GPU কোয়ান্টাইজড ডেন্স এবং `Qwen4` MoE মডেলকে Vulkan 1.0+ এবং MoltenVK তে চালায়।
- টুলগুলোর কোনো হোস্ট শেল বা ডেস্কটপ অ্যাক্সেস নেই, যতক্ষণ না আপনি স্পষ্টভাবে `hw:tty` (`--allow-tty`) বা `hw:gui` (`--allow-gui`) গ্রান্ট করেন।
- সরাসরি `/dev` হার্ডওয়্যার বাস বাইন্ডিং (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) এবং মানব-সিট বাস (`hw:tty`, `hw:gui`) লিনাক্সে প্রয়োজন।

## ভাষা সমূহ

CLI, ইন্টারেক্টিভ সেশন, লুপব্যাক UI ইনডেক্স, এবং README ১২টি ভাষায় উপলব্ধ: ইংরেজি, চীনা (সরলীকৃত), স্প্যানিশ, হিন্দি, আরবী (RTL UI লেআউট সহ), পর্তুগিজ, বাংলা, রুশ, জাপানি, কোরিয়ান, ফরাসি, এবং জার্মান। Askel ডিফল্টভাবে `ASKEL_LANG` / `LC_ALL` / `LANG` অনুসরণ করে, অথবা CLI তে `--lang <code>` এবং সেশনে `/lang <code>` ব্যবহার করা যায়।

কোনো বাক্যাংশ উন্নত করতে বা নতুন ভাষা যোগ করতে, স্থানীয় রাস্ট বিল্ড ছাড়াই, [অনুবাদ পৃষ্ঠা](../translate.html) খুলুন; সম্পাদনা সরাসরি গিটহাবের পুল-রিকোয়েস্ট এডিটরে যায়। বিস্তারিত জানার জন্য [ভাষা ও অনুবাদ](../i18n.md) দেখুন।

## প্রুফ, বিশ্বাস, এবং লাইসেন্স

- **টুল প্রুফ কী পরীক্ষা করে:** প্রতিটি নিবন্ধিত টুল নির্ধারিত ইনপুট/আউটপুট রিগ্রেশন কেস, ঐচ্ছিক `QuickCheck` প্রপার্টি আইন (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) সহ কounterexample শ্রিংকিং, স্ট্যাটিক `0`-net/`0`-FS WASI ইম্পোর্ট ভেরিফিকেশন, সীমিত ফুয়েল, এবং NIST FIPS 204 `ML-DSA-65` পোস্ট-কোয়ান্টাম সিগনেচার। এই গেটগুলো রিগ্রেশন, প্যানিক, এবং ক্ষমতা লিক ধরতে সাহায্য করে, পূর্ণ ফরমাল স্পেসিফিকেশন সমতা প্রমাণের বদলে।
- **কার্ট্রিজ বিশ্বাস:** `askel unpack <file.ask>` `ML-DSA-65` + SHA-256 অখণ্ডতা যাচাই করে, ডিফল্টভাবে অজানা বাহ্যিক কী প্রত্যাখ্যান করে (`UntrustedAuthor`; `--trust-pubkey <64hex>` দিয়ে অনুমোদন), `hw_bus = None` দিয়ে সব বান্ডল টেস্ট পুনরায় চালায়, এবং কখনোই পরিবেশগত হার্ডওয়্যার অ্যাক্সেস দেয় না। হার্ডওয়্যার অ্যাক্সেস রানটাইমে স্পষ্টভাবে প্রদান করতে হয়।
- **লাইসেন্স সীমা:** Askel হোস্ট রানটাইম `AGPL-3.0-or-later`। স্বাধীন `.wasm` টুল এবং আপনি তৈরি করা `.ask` কার্ট্রিজগুলো স্ট্যান্ডার্ড `WASIp2` / stdio ইন্টারফেসের মাধ্যমে আপনার পছন্দের লাইসেন্স বহন করে।

Copyright (C) 2026 GlassOnTin. Read [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md), [verification V1-V68](../../forge/verification/), [NOTICE](../../NOTICE), and [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
