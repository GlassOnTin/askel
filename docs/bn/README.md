# Askel

Haskell-এর মতো, ফাংশনাল LLM-এর জন্য। হার্ডওয়্যার-রেসিডেন্ট ভাষা মডেলের জন্য ন্যূনতম রানটাইম।

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-orange?style=flat-square" alt="License: AGPL-3.0" /></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-4c566a?style=flat-square" alt="Linux, macOS, Windows" />
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <b>বাংলা</b>
</p>

![Askel recorded session: starting from a bare TTY, forging pure WASIp2 signal and orbital physics blocks plus its own zero-host-HTML web studio, upgrading v1 to v2 with shared primitives, and showing three independent WASIp2 UI variations](../../assets/askel-hero.webp)

*Askel* শব্দটি পুরনো নর্স *Áskell* থেকে এসেছে, যা *Haskell*-এর মূল এবং ফিনিশ *askel* অর্থ “ধাপ”।

Askel হার্ডওয়্যার ফ্লোরের কাছাকাছি শুরু হয়: একটি লোকাল মডেল, কপি-অন-রাইট মেমরি ট্রি, একটি র' হার্ডওয়্যার বাস, এবং একটি WebAssembly স্যান্ডবক্স। আপনি যা চান তা বর্ণনা করুন। মডেল ছোট WebAssembly টুল লিখে, সেগুলো পরীক্ষা করে, এবং কাজের সিস্টেমে সংযুক্ত করে।

কোডিং জ্ঞান প্রয়োজন নেই। গভীর ইঞ্জিনিয়ারিং আপনার প্রয়োজনের সময় উপলব্ধ থাকে।

মডেলই ইন্টারফেস। যাচাইকৃত টুলই পণ্য।

## জটিল ইঞ্জিনিয়ারিং-এ স্কেলিং

বড় কোডবেসে মডেলকে একসাথে হাজার হাজার পরিবর্তনশীল লাইন ধরে রাখতে হয়, যা ব্যর্থ হয়। Askel একটি ভাষা মডেলের জন্য ফাংশনাল প্রোগ্রামিং ভাষার মতো গড়ে ওঠে।

প্রতিটি টুল একটি ছোট, স্টেটলেস, যাচাইকৃত ফাংশন: প্যাকেট কোডেক, FFT, FEM সলভার, পার্সার, রেন্ডারার, ইনস্ট্রুমেন্ট কন্ট্রোলার।

টুলগুলো কন্টেন্ট-অ্যাড্রেসড এবং কম্প্যাক্ট `in -> out` পোর্ট সিগনেচার থাকে। `askel tool find` দিয়ে সেগুলো দেখুন এবং `pipe` দিয়ে সংযুক্ত করুন। রিগ্রেশন টেস্ট ও QuickCheck প্রপার্টি র‍্যাচেট পূর্বের টেস্ট বা বীজগাণিতিক নিয়ম ভাঙা আপগ্রেড প্রত্যাখ্যান করে। যেকোনো ভার্সন হ্যাশের মাধ্যমে রোলব্যাক করা যায়।

একবার যাচাই হয়ে গেলে, টুলের অভ্যন্তরীণ অংশ সক্রিয় কনটেক্সট থেকে বেরিয়ে যায়। মডেল কম্প্যাক্ট ইন্টারফেস ও টুল ইনভেন্টরি মনে রাখে, তারপর বিশ্বাসযোগ্য অংশ থেকে উচ্চ স্তরের লেয়ার সংযুক্ত করে প্রম্পটের জট বাড়ায় না।

প্রতিযোগী ডিজাইনগুলো কপি-অন-রাইট স্টেট ব্রাঞ্চে চলে। মৃত ব্রাঞ্চগুলো তাদের স্টেট ও মডেলের স্মৃতি দুটোই পরিষ্কারভাবে বাদ দেয়। বেঁচে থাকা ব্রাঞ্চগুলো তাদের প্রুফ সামনে নিয়ে যায়।

হার্ডওয়্যার রেপ্লাই ও রেন্ডার করা পিক্সেল মডেলের অ্যাটেনশনে ফিরে আসে, যাতে মডেল নিজের আউটপুট চেক ও সংশোধন করতে পারে। শেষ টুলগুলো ইম্পোর্ট, স্ট্যান্ডঅ্যালোনভাবে চালানো, সাইন করা একক-ফাইল `.ask` কার্ট্রিজে প্যাক করা, অথবা ভয়েস ও ইয়ার্সের মতো লাইভ ইনপুট/আউটপুট পাইপে সংযুক্ত করা যায়।

এভাবেই একটি সাধারণ ভাষার অনুরোধ ডিভাইস ড্রাইভার, ফিজিক্স সিমুলেশন, সিগন্যাল চেইন, অথবা পূর্ণ ইনস্ট্রুমেন্ট স্ট্যাকে রূপ নেয়। ছোট প্রুফ, সংযুক্ত।

## বাস্তবে

একক GPU-তে ইন্টারেক্টিভ সেশন:

```text
askel 0.1.0 · gpu · Qwen4-35B-A3B-UD-Q4_K_XL · single-GPU · 10496 hot slots · K=2 MTP
workspace: ws · 3393 tok · 1.06 s · type a prompt or /help
> Forge a zero-rustc 160x80 P6 plasma shader named plasma_demo, invoke it at t=0.5 to inspect the frame, and describe its colors in one short sentence.
  -> forge_wasm_tool(plasma_demo)
  -> cow_fold: plasma_demo (attempts=1, -227 tokens evicted)
  -> invoke_wasm_tool(plasma_demo)
The frame rendered as a smooth, slowly shifting gradient of deep blues and purples with subtle hints of magenta and teal.
(256 tok · 156.7 tok/s · 2 tool step(s) · 2 visual frame(s), 400 ViT tok)
```

স্ট্যান্ডঅ্যালোন CLI টুল ফোর্জিং, স্ট্যাটিক অ্যারো টাইপ-চেকিং, এবং `.ask` কার্ট্রিজ সাইনিং:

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

বিল্ট-ইন `fn:`, `stream:`, `pipe:`, `shader:`, `html:`, এবং `svg:` জিরো-`rustc` DSL রেফারেন্সের জন্য `askel tool forge --help` চালান। অটো-ইনজেক্টেড Rust `WASIp2` গেস্ট API (`askel_blobs`, `askel_tools`, `askel_hw`) এবং `CAS` কমান্ডের জন্য `askel tool sdk` চালান।

যদি কোনো টুল UI প্রকাশ করে, তা চালাতে:

```sh
askel ui --root <tool>
```

## কেন WebAssembly

`WASIp2` হল চুক্তি, যা ফাংশনাল টুলিংকে বাস্তব হার্ডওয়্যারে ধরে রাখে।

**শুদ্ধতা বাধ্যতামূলক।** টুলের কোনো অ্যাম্বিয়েন্ট মেমরি, ফাইলসিস্টেম, নেটওয়ার্ক, বা হার্ডওয়্যার অ্যাক্সেস নেই। কল কেবল স্পষ্টভাবে পাস করা ক্ষমতা পায়, যেমন র' I/O-এর জন্য `askel:hw/bus` বা রিড-অনলি ওজন টেবিলের জন্য `askel:blobs/cas`। টুলগুলো শুদ্ধ ফাংশন হিসেবে কাজ করে এবং রোলব্যাকের সময় হোস্ট স্টেট দূষিত করতে পারে না।

**নির্ধারিত সীমা।** Write-xor-execute মেশিন কোড কঠোর ফুয়েল ও মেমরি সীমা সহ চলে। খারাপ কোড মিলিসেকেন্ডে ট্র্যাপ করে, মেশিন হ্যাং না করে গঠনমূলক ফিডব্যাক দেয়।

**মাইক্রোসেকেন্ড কম্পোজিশন।** যাচাইকৃত টুলগুলো সরাসরি `askel:tools/compose` দিয়ে একে অপরকে কল করে, টোকেন জেনারেশনের মাধ্যমে মধ্যবর্তী ডেটা রাউট না করে। শুদ্ধ টুলগুলো স্বয়ংক্রিয় `(epoch, sha256, input)` মেমোইজেশন ব্যবহার করে।

**বেয়ার-মেটাল পোর্টেবিলিটি।** একই `.wasm` বাইনারি আজ পাতলা Linux সুপারভাইজরে এবং আগামীকাল বেয়ার-মেটাল কার্নেলে চলে।

## ইনস্টল

Linux (`x86_64` এবং `aarch64`), macOS (`aarch64` Apple Silicon), এবং Windows (`x86_64`) থেকে সোর্স:

```sh
# Install git and rustup first.
# Optional on Linux: bubblewrap for namespace-contained cargo test.
git clone https://github.com/GlassOnTin/askel.git
cd askel
cargo build --release --bin askel
export PATH="$PWD/target/release:$PATH"
askel tour                # zero-model WASIp2 + QuickCheck + .ask tour
askel doctor              # check Tier 1-3 readiness on this machine
askel models
askel pull qwen2.5-1.5b   # or: askel pull qwen4
askel --auto
```

টার্গেট হোস্টে Rust কম্পাইলার ছাড়া ডিপ্লয় করতে, `./host/package-release.sh` দিয়ে টারবল প্যাকেজ করুন অথবা Linux ও macOS-এ `./install.sh` দিয়ে ট্যাগড GitHub রিলিজ ইনস্টল করুন, Windows-এ `.zip` আর্কাইভ ব্যবহার করুন।

Askel একটি ৯-টুল `WASIp2` স্টার্টার অর্কেস্ট্রা সরবরাহ করে এবং `fn:`, `pipe:`, `stream:`, `shader:`, `html:`, এবং `svg:` `.wasm` কম্পোনেন্ট ইন-প্রসেসে `0` `rustc` দিয়ে কম্পাইল করে। কাস্টম ক্রেট-স্টাইল Rust `.wasm` টুলের জন্য হোস্ট `rustc` `wasm32-wasip2` কেবল প্রয়োজন।

## প্রচলিত OS + এজেন্টের তুলনায় সুবিধা ও অসুবিধা

একটি প্রচলিত OS এজেন্টকে হাজার হাজার প্রি-ইনস্টলড অ্যাপ, ড্রাইভার, পরিবর্তনশীল ফাইল এবং পূর্ণ শেল পারমিশন দেয়। Askel হার্ডওয়্যার ফ্লোরে প্রায় শূন্য থেকে শুরু করে প্রয়োজন অনুযায়ী শুদ্ধ WebAssembly টুল তৈরি করে।

**সুবিধা**

- শুদ্ধ, কন্টেন্ট-অ্যাড্রেসড টুল, বাধ্যতামূলক ক্ষমতা, রিগ্রেশন প্রুফ, সরাসরি `WASIp2`-to-`WASIp2` কম্পোজিশন, এবং হ্যাশ রোলব্যাক।
- জটিল সিস্টেম ছোট যাচাইকৃত অংশ থেকে গঠিত, ফলে সক্রিয় কনটেক্সট সমতল থাকে।
- কপি-অন-রাইট স্টেট ট্রি বিশ্ব স্টেট ও মডেল মেমরি একসাথে রিভাইন্ড করে।
- হার্ডওয়্যার ও পিক্সেল ফিডব্যাক মডেলকে বাস্তবের সঙ্গে তার কাজ চেক করতে দেয়, এবং শেষ টুলগুলো স্ট্যান্ডঅ্যালোনে চালানো যায়।

**অসুবিধা**

- লোকাল রিজনিং আপনার RAM ও VRAM-এর ওপর নির্ভরশীল।
- মাল্টি-GPU টেনসর প্যারালেলিজম ও `K=2 MTP` CUDA-গ্রাফ কের্নেল NVIDIA `sm_80` থেকে `sm_120` লক্ষ্য করে।
- `--vulkan` একক-GPU কোয়ান্টাইজড ডেন্স এবং `Qwen4` MoE মডেলকে Vulkan 1.0+ ও MoltenVK-তে চালায়।
- টুলগুলো শুদ্ধ `WASIp2` কম্পোনেন্ট, পরিবর্তনশীল ডেস্কটপ GUI অ্যাপ বা অ্যাম্বিয়েন্ট হোস্ট শেল স্ক্রিপ্টের র‍্যাপার নয়।
- সরাসরি `/dev` হার্ডওয়্যার বাস বাইন্ডিং (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) Linux-এ প্রয়োজন।

## ভাষা সমূহ

CLI, ইন্টারেক্টিভ সেশন, লুপব্যাক UI ইনডেক্স, এবং README ১২টি ভাষায় উপলব্ধ: ইংরেজি, চীনা (সরলীকৃত), স্প্যানিশ, হিন্দি, আরবী (RTL UI লেআউট সহ), পর্তুগিজ, বাংলা, রুশ, জাপানি, কোরিয়ান, ফরাসি, এবং জার্মান। Askel ডিফল্টভাবে `ASKEL_LANG` / `LC_ALL` / `LANG` অনুসরণ করে, অথবা CLI-তে `--lang <code>` এবং সেশনের মধ্যে `/lang <code>` ব্যবহার করা যায়।

কোনো বাক্য উন্নত করতে বা লোকাল Rust বিল্ড ছাড়া নতুন ভাষা যোগ করতে, [অনুবাদ পৃষ্ঠা](../translate.html) খুলুন; সম্পাদনা সরাসরি GitHub-এর পুল-রিকোয়েস্ট এডিটরে যায়। বিস্তারিত জানার জন্য [Languages and translation](../i18n.md) দেখুন।

## প্রুফ, বিশ্বাস, এবং লাইসেন্স

- **টুল প্রুফ কী চেক করে:** প্রতিটি রেজিস্টার্ড টুল নির্ধারিত ইনপুট/আউটপুট রিগ্রেশন কেস, ঐচ্ছিক `QuickCheck` প্রপার্টি আইন (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) সহ কounterexample শ্রিঙ্কিং, স্ট্যাটিক `0`-net/`0`-FS WASI ইম্পোর্ট ভেরিফিকেশন, সীমিত ফুয়েল, এবং NIST FIPS 204 `ML-DSA-65` পোস্ট-কোয়ান্টাম সিগনেচার। এই গেটগুলো রিগ্রেশন, প্যানিক, এবং ক্ষমতা লিক ধরতে সাহায্য করে, পূর্ণ ফরমাল স্পেসিফিকেশন সমতা প্রমাণ নয়।
- **কার্ট্রিজ বিশ্বাস:** `askel unpack <file.ask>` `ML-DSA-65` + SHA-256 ইন্টেগ্রিটি যাচাই করে, ডিফল্টভাবে অজানা এক্সটার্নাল কী প্রত্যাখ্যান করে (`UntrustedAuthor`; `--trust-pubkey <64hex>` দিয়ে পাস করা যায়), সব বান্ডলড টেস্ট `hw_bus = None` দিয়ে পুনরায় চালায়, এবং কখনো অ্যাম্বিয়েন্ট হার্ডওয়্যার অ্যাক্সেস দেয় না। হার্ডওয়্যার অ্যাক্সেস রানটাইমে স্পষ্টভাবে উল্লেখ করতে হবে।
- **লাইসেন্স সীমানা:** Askel হোস্ট রানটাইম `AGPL-3.0-or-later`। আপনি যে স্বাধীন `.wasm` টুল ও `.ask` কার্ট্রিজ তৈরি ও স্ট্যান্ডার্ড `WASIp2` / stdio ইন্টারফেসে বিনিময় করবেন, সেগুলো আপনার নির্বাচিত লাইসেন্স বহন করবে।

Copyright (C) 2026 GlassOnTin. Read [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [AGENTS.md](../../AGENTS.md), [verification V1-V65](../../forge/verification/), [NOTICE](../../NOTICE), and [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
