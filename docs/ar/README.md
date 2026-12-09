<div dir="rtl">

# Askel

**هل لديك نموذج LLM بالفعل؟** يحوّل Askel المطالبة إلى أداة [WASIp2](https://wasi.dev/) صغيرة يمكنك اختبارها وإعادة استخدامها وتشغيلها ضمن حدود للموارد وبأذونات صريحة للعتاد. يمكنك تركيب الأدوات، وحفظها كخراطيش [`.ask`](../examples/02-web-studio-and-cartridges.md) موقّعة، والتراجع عن التغييرات في كل من مساحة العمل وحالة النموذج. ويمنحك ذلك نواتج عملية تبقى مفيدة بعد انتهاء المحادثة.

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <b>العربية</b> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **الخطوات المسجلة أعلاه (انقر أي خطوة لإعادة الإنتاج):**
>
> 1. **[أوامر يومية](../examples/01-everyday-prompts.md)** في `$ askel`: تلخيص نفقات القهوة اليومية (`4.50, 3.80, 5.20, 4.10, 4.90` → `22.50` إجمالي، `4.50`/يوم)، رسم تدرج سماء غروب الشمس الذي ينتجه Askel ويتحقق منه بصريًا (`sunset_gradient`, `-1645` رموز مسودة مطوية)، وبناء مرشح متوسط متحرك قابل لإعادة الاستخدام لقراءات المستشعر الصاخبة (`smooth_filter`).
> 2. **[استوديو المتصفح وحزمة `.ask`](../examples/02-web-studio-and-cartridges.md)**: التوسع من الأدوات الصغيرة إلى واجهة ويب مستضافة ذاتيًا (`askel ui --root askel_ui`, `0` مستضيف HTML) وحزمة `.ask` موقعة.
> 3. **[سلسلة إشارات RF وصوتية حية](../examples/03-rf-signal-chain.md)**: `askel_ui` v1 على `127.0.0.1`، تحويل `660 Hz` إلى `1378.1 Hz` (`BIN 32`) والتنقل عبر شجرة الاستدعاءات المؤكدة.
> 4. **[مقذوف مداري ومقاطع مشتركة](../examples/04-orbital-slingshot-reuse.md)**: استوديو v2 محسّن يضيف مقذوف جاذبية RK4 ثنائي الجسم (`WIDE` إلى `CLOSE`) يشارك كتلًا مؤكدة (`SHARED ×2`, `SHARED ×3` بالبرتقالي) مع سلسلة الإشارة.
> 5. **[استوديوهات نماذج متعددة](../examples/05-multi-model-studios.md)**: نموذجان آخران (`DeepSeek-V4.1` و `GLM-5.3`) يصنعان استوديوهات ويب `WASIp2` مستقلة.

*Askel* مشتق من النوردية القديمة *Áskell*، جذر *Haskell*، والفنلندية *askel*، وتعني خطوة.

يبدأ Askel قريبًا من طبقة العتاد: نموذج محلي، شجرة ذاكرة copy-on-write، ناقل عتادي خام، وصندوق رمل WebAssembly. تصف ما تريد. يكتب النموذج أدوات WebAssembly صغيرة، يختبرها، ويجمعها في أنظمة تعمل.

لا تحتاج إلى معرفة بالبرمجة. يبقى الهندسة المتعمقة متاحة عندما تريدها.

النموذج هو الواجهة. الأدوات الموثقة هي المنتج.

## التوسع إلى هندسة معقدة

تفشل قواعد الشيفرات الكبيرة عندما يضطر النموذج إلى احتواء آلاف الأسطر القابلة للتغيير في السياق دفعة واحدة. يبني Askel كلغة برمجة وظيفية للنموذج اللغوي.

كل أداة هي دالة صغيرة، لا حالة لها، ومُتحقّق منها: مُرمّز حزم، FFT، محلل FEM، محلل، مُظهر، متحكم في أداة.

الأدوات مُعنونة بالمحتوى مع توقيعات `in -> out` مختصرة. استخدم `askel tool find` لتفقدها و `pipe` لتجميعها. اختبارات الانحدار وخصائص QuickCheck ترفض الترقيات التي تكسر الاختبارات السابقة أو القوانين الجبرية. يمكن لأي نسخة الرجوع إلى الوراء عبر التجزئة.

بعد التحقق، تترك تفاصيل الأداة السياق النشط. يتذكر النموذج الواجهة المختصرة وجرد الأدوات، ثم يجمع الطبقات العليا من أجزاء موثوقة دون زيادة فوضى المطالبة.

التصاميم المنافسة تعمل على فروع حالة copy-on-write. الفروع الميتة تُهمل حالتها وذاكرة النموذج لها نظيفة. الفروع الباقية تحمل براهينها إلى الأمام.

ردود العتاد وبكسلات الشاشة المرسومة تغذي انتباه النموذج ليتمكن من فحص وتصحيح مخرجاته. يمكن للأدوات المكتملة الاستيراد، التشغيل المستقل دون تحميل النموذج، تعبئتها في حاويات `.ask` موقعة بملف واحد، أو ربطها كأنابيب إدخال وإخراج حية مثل الصوت والسمع.

بهذا يتحول طلب نصي بسيط إلى برنامج تشغيل جهاز، محاكاة فيزياء، سلسلة إشارة، أو مجموعة أدوات كاملة. براهين صغيرة، مُجمّعة.

## في الممارسة العملية

جلسة تفاعلية على وحدة معالجة رسومية واحدة:

<div dir="ltr">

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

</div>

أداة سطر أوامر مستقلة تصنع، تتحقق من النوع السهمي الساكن، وتوقّع حاوية `.ask`:

<div dir="ltr">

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

</div>

شغّل `askel tool forge --help` للحصول على مرجع DSL المدمج `fn:`, `stream:`, `pipe:`, `shader:`, `html:` و `svg:` بدون `rustc`. شغّل `askel tool sdk` للحصول على واجهات Rust `WASIp2` للضيف (`askel_blobs`, `askel_tools`, `askel_hw`) وأوامر `CAS`.

إذا كانت الأداة تعرض واجهة مستخدم، شغّلها بـ:

<div dir="ltr">

```sh
askel ui --root <tool>
```

</div>

## لماذا WebAssembly

`WASIp2` هو العقد الذي يجعل الأدوات الوظيفية تعمل على عتاد حقيقي.

**نقاء مفروض.** لا تملك الأدوات ذاكرة محيطة، نظام ملفات، شبكة، أو وصول إلى العتاد. تستقبل الاستدعاءات فقط الصلاحيات التي تُمرَّر صراحةً، مثل `askel:hw/bus` للـ I/O الخام أو `askel:blobs/cas` لجداول الأوزان للقراءة فقط. تتصرف الأدوات كدوال نقية ولا يمكنها تلويث حالة المضيف عبر عمليات الرجوع.

**حدود حتمية.** شيفرة Write-xor-execute تعمل بحدود وقود وذاكرة ثابتة. الشيفرة الخاطئة تُقَبَض في ملليثانية وتُعطي ملاحظات منظمة بدلًا من إيقاف الجهاز.

**تجميع بالميكروثانية.** الأدوات الموثقة تستدعي بعضها مباشرة عبر `askel:tools/compose` دون تمرير بيانات وسيطة عبر توليد الرموز. الأدوات النقية تستخدم تخزينًا مؤقتًا تلقائيًا `(epoch, sha256, input)`.

**قابلية نقل للعتاد الصلب.** نفس ملف `.wasm` الثنائي يعمل على مشرف لينكس خفيف اليوم وعلى نواة عتاد صلب غدًا.

## المنصات والأجهزة

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **المنصات:** لينكس أصلي `x86_64` و `aarch64` (بما في ذلك Raspberry Pi 5 `askel.target`)، macOS `aarch64` (Apple Silicon)، و Windows `x86_64` (صندوق رمل `WASIp2`، مترجمات `rustc` صفرية، خراطيش `.ask` موقعة، وواجهة ويب حلقة رجوع).
- **أهداف الحوسبة:** CUDA متوازية على عدة GPU (`sm_80` إلى `sm_120`، `K=2 MTP`)، Vulkan 1.0+ ومولتن VK على GPU واحد مُكمًّة، CPU متعدد الخيوط (`AVX-512` و ARM64 `NEON`/`SDOT`)، NPU PCIe `Hailo-10H` (`hw:hailo`)، Blackwell `QMDV05_00` / `0xCAB5` CoW (بدليل PVH/KVM)، وأذرع Raspberry Pi 5 `tryboot`. **تجريبي:** `#![no_std]` `x86_64` UEFI (`ASKEL.EFI`) مُختبر تحت QEMU/OVMF فقط؛ الإقلاع على لوحة أم فعلية والتنفيذ على GPU EFI فعلي غير موثقين ([baremetal-gates.md](../baremetal-gates.md)، [تطوير EFI وتسجيله](../../CONTRIBUTING.md#efi-development-and-recording)).
- **الإدخال/الإخراج والسليكون (`askel:hw/bus`):** جهاز لينكس مقيد بالقدرات، عرض، كاميرا، وحافلات للمستخدم البشري (`USB`، `SCSI SG_IO`، `HID`، `serial`، `I2C`، `SPI`، `GPIO`، `ALSA/PipeWire PCM`، `/dev/fb0` + لمسة `evdev`، كاميرا CSI `PiSP` + `hw:hailo`، `hw:tty`، `hw:gui`)، بالإضافة إلى إعادة تشغيل `.hwjsonl` حتمية صفرية ` /dev` على لينكس، macOS، و Windows.

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **مسجَّل على Raspberry Pi 5 (`askel.target`، `363 MiB` RAM نظام):** نموذج `Qwen3-1.7B` محلي على Cortex-A76 `SDOT` يصنع ويجمع كاميرا CSI `IMX708` `WASIp2` + NPU `Hailo-10H` (`40 TOPS`) مصنف `resnet_v1_50` من موجه إنجليزي بسيط، يصنّف 4 مشاهد كاميرا مباشرة في `5.88-6.01 ms` لكل إطار بينما يعرض HUD أصلي `720×1280` على `/dev/fb0` في Touch Display 2.

## التثبيت

لينكس (`x86_64` و `aarch64`)، macOS (`aarch64` Apple Silicon)، وويندوز (`x86_64`)، من المصدر:

<div dir="ltr">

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

</div>

تم نشر إصدارات GitHub الموسومة بـ `v*` أرشيفات مسبقة البناء وملف `SHA256SUMS.txt` لأنظمة Linux (`x86_64`، `aarch64`)، macOS (`aarch64`)، وWindows (`x86_64` `.zip`؛ تحقق باستخدام `Get-FileHash -Algorithm SHA256` مقابل `SHA256SUMS.txt`). يتحقق `install.sh` من ملخصات SHA-256 قبل الاستخراج (`--version v0.1.0` يثبت علامة محددة)، و`./host/package-release.sh` يُحزم أرشيفات tar غير متصلة بالإنترنت دون الحاجة إلى `rustc` على الأجهزة المستهدفة. تتضمن أرشيفات Linux ملف `askel-host`؛ ويحتوي أرشيف Linux `x86_64` أيضًا على `ASKEL.EFI`. تنسخ عملية التثبيت هذه الملفات دون تجهيز قسم ESP أو إعادة تشغيل الجهاز. يبقى EFI تجريبيًا ومُختبرًا فقط تحت QEMU/OVMF.

يأتي Askel مع أوركسترا `WASIp2` مبدئية مكوّنة من 9 أدوات ويُصرّف مكوّنات `fn:`, `pipe:`, `stream:`, `shader:`, `html:` و `svg:` `.wasm` داخل العملية بـ `0` `rustc`. يحتاج مترجم المضيف `rustc` `wasm32-wasip2` فقط للأدوات Rust `.wasm` المخصصة بنمط crate.

## الإيجابيات والسلبيات مقارنةً بنظام تشغيل تقليدي + وكيل

نظام تشغيل تقليدي يزوّد الوكيل بآلاف التطبيقات، برامج التشغيل، الملفات القابلة للتغيير، وصلاحيات الصدفة الكاملة. يبدأ Askel شبه فارغًا على طبقة العتاد ويبني أدوات WebAssembly نقية حسب الحاجة.

**الإيجابيات**

- أدوات نقية، مُعنونة بالمحتوى، بصلاحيات مفروضة، براهين انحدار، تجميع مباشر `WASIp2`-إلى-`WASIp2`، وعودة بالهاش.
- تُجمّع الأنظمة المعقدة من أجزاء صغيرة موثقة، لذا يبقى السياق النشط مسطحًا مع نمو الأنظمة.
- شجرة حالة copy-on-write تعيد ضبط حالة العالم وذاكرة النموذج معًا.
- تغذية عتاد وبكسلات الشاشة تسمح للنموذج بفحص عمله مقابل الواقع، وتعمل الأدوات المكتملة مستقلةً، وتسمح الأذونات الصريحة للإنسان (`--allow-tty` / `hw:tty` و `--allow-gui` / `hw:gui`) لأدوات `WASIp2` بقيادة طرفيات لينكس وواجهات سطح المكتب كالمستخدم البشري.

**السلبيات**

- التفكير المحلي يحده حجم الذاكرة RAM و VRAM المتاح.
- التوازي المتعدد الـ GPU ونوى CUDA `K=2 MTP` تستهدف NVIDIA `sm_80` إلى `sm_120`.
- `--vulkan` يشغّل نماذج كثيفة ومكمّمة `Qwen4` على Vulkan 1.0+ و MoltenVK.
- لا تملك الأدوات أي وصول إلى صَدَفة المضيف أو سطح المكتب ما لم تمنح صراحةً `hw:tty` (`--allow-tty`) أو `hw:gui` (`--allow-gui`).
- ربطات ناقل العتاد `/dev` المباشرة (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) وحافلات المستخدم البشري (`hw:tty`, `hw:gui`) تتطلب لينكس.

## اللغات

واجهة سطر الأوامر، الجلسة التفاعلية، فهرس واجهة المستخدم العكسية، وملف README متوفرة بـ 12 لغة: الإنجليزية، الصينية (المبسطة)، الإسبانية، الهندية، العربية (مع تخطيط RTL)، البرتغالية، البنغالية، الروسية، اليابانية، الكورية، الفرنسية، والألمانية. يتبع Askel المتغيّر `ASKEL_LANG` / `LC_ALL` / `LANG` افتراضيًا، أو يقبل `--lang <code>` في سطر الأوامر و `/lang <code>` داخل الجلسة.

لتحسين صياغة أو بدء لغة جديدة دون بناء Rust محلي، افتح [صفحة الترجمة](../translate.html)؛ التعديلات تُرسل مباشرة إلى محرر طلبات السحب في GitHub. راجع [اللغات والترجمة](../i18n.md) للمزيد من التفاصيل.

## البراهين، الثقة، والترخيص

- **ما تتحقّق منه براهين الأدوات:** كل أداة مسجّلة تحمل حالات انحدار إدخال/إخراج حتمية، قوانين خاصية `QuickCheck` اختيارية (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) مع تصغير الأمثلة المضادة، تحقق استيراد WASI ثابت `0`-net/`0`-FS، وقود محدود، وتوقيعات ما بعد الكم `ML-DSA-65` وفق NIST FIPS 204. هذه البوابات تلتقط الانحدارات، الأعطال، وتسرب الصلاحيات بدلاً من إثبات تكافؤ المواصفات الرسمية بالكامل.
- **ثقة الحاوية:** `askel unpack <file.ask>` يتحقق من سلامة `ML-DSA-65` + SHA-256، يرفض المفاتيح الخارجية غير المعروفة افتراضيًا (`UntrustedAuthor`; مرّر `--trust-pubkey <64hex>`)، يعيد تشغيل كل اختبار مضمّن مع `hw_bus = None`، ولا يمنح أي وصول عتادي محيطي. يبقى وصول العتاد صريحًا وقت التشغيل.
- **حد الترخيص:** وقت تشغيل مضيف Askel هو `AGPL-3.0-or-later`. الأدوات `.wasm` المستقلة وحاويات `.ask` التي تبنيها وتبادلها عبر واجهات `WASIp2` / stdio تحمل الترخيص الذي تختاره أنت.

حقوق النشر (C) 2026 GlassOnTin. اقرأ [VISION.md](../../VISION.md)، [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md)، [AGENTS.md](../../AGENTS.md)، [verification V1-V68](../../forge/verification/)، [NOTICE](../../NOTICE)، و [LICENSE](../../LICENSE) (AGPL-3.0-or-later).

</div>
