<div dir="rtl">

# Askel

مثل Haskell، للـ LLMs الوظيفية. وقت تشغيل ضئيل للنماذج اللغوية المقيمة على العتاد.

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
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <b>العربية</b> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from a bare TTY, forging pure WASIp2 signal and orbital physics blocks plus its own zero-host-HTML web studio, upgrading v1 to v2 with shared primitives, and showing three independent WASIp2 UI variations](../../assets/askel-hero.webp)

*Askel* مشتق من النوردية القديمة *Áskell*، أصل *Haskell*، والفنلندية *askel* التي تعني خطوة.

يبدأ Askel قريبًا من طبقة العتاد: نموذج محلي، شجرة ذاكرة copy-on-write، ناقل عتادي خام، وصندوق رمل WebAssembly. تصف ما تريد. يكتب النموذج أدوات WebAssembly صغيرة، يختبرها، ويجمعها في أنظمة عاملة.

لا تحتاج إلى معرفة بالبرمجة. يبقى الهندسة العميقة متاحة عندما تريدها.

النموذج هو الواجهة. الأدوات الموثقة هي المنتج.

## التوسع إلى هندسة معقدة

تفشل القواعد البرمجية الكبيرة عندما يضطر النموذج إلى احتواء آلاف الأسطر القابلة للتغيير في السياق دفعة واحدة. يبني Askel كلغة برمجة وظيفية للنموذج اللغوي.

كل أداة هي دالة صغيرة، لا حالة لها، ومُتحققة: مشفر حزم، FFT، محلل FEM، محلل، مُظهر، متحكم أداة.

الأدوات مُعنونة بالمحتوى مع توقيعات مدمجة `in -> out`. استخدم `askel tool find` لاستعراضها و `pipe` لتجميعها. اختبارات الانحدار ومقاييس QuickCheck ترفض الترقيات التي تكسر الاختبارات السابقة أو القوانين الجبرية. يمكن لأي نسخة الرجوع إلى الوراء عبر التجزئة.

بعد التحقق، تترك تفاصيل الأداة السياق النشط. يتذكر النموذج الواجهة المدمجة وجرد الأدوات، ثم يجمع طبقات أعلى من أجزاء موثوقة دون زيادة فوضى المطالبة.

التصاميم المنافسة تعمل على فروع حالة copy-on-write. الفروع الميتة تُهمل حالتها وذاكرة النموذج لها نظيفة. الفروع الباقية تحمل براهينها إلى الأمام.

ردود العتاد وبكسلات الشاشة المُرسَلة تغذي انتباه النموذج حتى يتمكن من فحص وتصحيح مخرجاته. يمكن للأدوات المكتملة الاستيراد، التشغيل المستقل دون تحميل النموذج، تعبئتها في خرطوشات `.ask` موقعة، أو ربطها كأنابيب إدخال وإخراج حية مثل الصوت والسمع.

بهذه الطريقة يتحول طلب نصي بسيط إلى برنامج تشغيل جهاز، محاكاة فيزياء، سلسلة إشارة، أو مجموعة أدوات كاملة. براهين صغيرة، مُركبة.

## في الممارسة العملية

جلسة تفاعلية على وحدة معالجة رسومية واحدة:

<div dir="ltr">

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

</div>

أداة سطر أوامر مستقلة تصنع، تتحقق من النوع السهمي الثابت، وتوقع خرطوشة `.ask`:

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

شغّل `askel tool forge --help` للحصول على مراجع DSL المدمجة `fn:`, `stream:`, `pipe:`, `shader:`, `html:` و `svg:` الصفرية `rustc`. شغّل `askel tool sdk` للحصول على واجهات Rust `WASIp2` للضيف (`askel_blobs`, `askel_tools`, `askel_hw`) وأوامر `CAS`.

إذا كانت الأداة تعرض واجهة مستخدم، شغّلها بـ:

<div dir="ltr">

```sh
askel ui --root <tool>
```

</div>

## لماذا WebAssembly

`WASIp2` هو العقد الذي يجعل الأدوات الوظيفية تعمل على العتاد الحقيقي.

**نقاء مفروض.** لا تملك الأدوات ذاكرة محيطة، نظام ملفات، شبكة، أو وصول إلى العتاد. تستقبل الاستدعاءات فقط القدرات التي تُمرَّر صراحةً، مثل `askel:hw/bus` للمدخلات/المخرجات الخام أو `askel:blobs/cas` لجداول الأوزان للقراءة فقط. تتصرف الأدوات كدوال نقية ولا يمكنها تلويث حالة المضيف عبر عمليات الرجوع.

**حدود حتمية.** شيفرة الآلة Write-xor-execute تعمل بحدود صلبة للوقود والذاكرة. الكود السيء يُقَبَض عليه خلال مليثواني كتعليق منظم بدلاً من إيقاف الجهاز.

**تجميع بالميكروثانية.** الأدوات الموثقة تستدعي بعضها مباشرة عبر `askel:tools/compose` دون تمرير البيانات المتوسطة عبر توليد الرموز. الأدوات النقية تستخدم الذاكرة التلقائية `(epoch, sha256, input)`.

**قابلية نقل على المعدن العاري.** نفس ملف `.wasm` الثنائي يعمل اليوم على مشرف لينكس خفيف وغدًا على نواة معدنية عارية.

## التثبيت

لينكس (`x86_64` و `aarch64`)، ماك OS (`aarch64` Apple Silicon)، وويندوز (`x86_64`)، من المصدر:

<div dir="ltr">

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

</div>

لنشر بدون مترجم Rust على الأنظمة المستهدفة، احزم أرشيف tar باستخدام `./host/package-release.sh` أو ثبّت إصدارًا موسومًا من GitHub عبر `./install.sh` على لينكس وماك OS، أو الأرشيف `.zip` على ويندوز.

يأتي Askel مع أوركسترا بداية `WASIp2` مكوّن من 9 أدوات ويُصرّف مكوّنات `.wasm` لـ `fn:`, `pipe:`, `stream:`, `shader:`, `html:` و `svg:` داخل العملية بـ `0` `rustc`. يحتاج مترجم المضيف `rustc` `wasm32-wasip2` فقط للأدوات `.wasm` المكتوبة بـ Rust على نمط crate مخصص.

## الإيجابيات والسلبيات مقارنةً بنظام تشغيل تقليدي + وكيل

نظام تشغيل تقليدي يزوّد الوكيل بآلاف التطبيقات، برامج التشغيل، الملفات القابلة للتغيير، وصلاحيات الصدفة الكاملة. يبدأ Askel شبه فارغًا على طبقة العتاد ويبني أدوات WebAssembly نقية حسب الحاجة.

**الإيجابيات**

- أدوات نقية، مُعنونة بالمحتوى، بقدرات مفروضة، براهين انحدار، تجميع مباشر `WASIp2`-إلى-`WASIp2`، وعودة عبر التجزئة.
- الأنظمة المعقدة تُجمّع من أجزاء صغيرة موثقة، لذا يبقى السياق النشط مسطحًا مع نمو الأنظمة.
- شجرة حالة copy-on-write تعيد عالم الحالة وذاكرة النموذج معًا.
- تغذية العتاد والبكسل تسمح للنموذج بفحص عمله مقابل الواقع، وتعمل الأدوات المكتملة مستقلةً عن النموذج.

**السلبيات**

- التفكير المحلي يحده ذاكرة RAM وVRAM المتاحة.
- التوازي المتعدد للـ GPU باستخدام نوى CUDA-graph `K=2 MTP` يستهدف NVIDIA `sm_80` إلى `sm_120`.
- `--vulkan` يشغّل نماذج كثيفة ومكمّمة على GPU واحد على Vulkan 1.0+ وMoltenVK.
- الأدوات هي مكوّنات `WASIp2` نقية وليست أغطية لتطبيقات سطح المكتب القابلة للتغيير أو سكريبتات مضيفية.
- ربط ناقل العتاد `/dev` مباشرة (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) يتطلب لينكس.

## اللغات

واجهة سطر الأوامر، الجلسة التفاعلية، فهرس واجهة UI العكسية، وREADME متوفرة بـ 12 لغة: الإنجليزية، الصينية (المبسطة)، الإسبانية، الهندية، العربية (مع تخطيط RTL)، البرتغالية، البنغالية، الروسية، اليابانية، الكورية، الفرنسية، والألمانية. يتبع Askel المتغيّر `ASKEL_LANG` / `LC_ALL` / `LANG` افتراضيًا، أو يقبل `--lang <code>` في سطر الأوامر و `/lang <code>` داخل الجلسة.

لتحسين صياغة أو بدء لغة جديدة دون بناء Rust محلي، افتح [صفحة الترجمة](../translate.html)؛ التعديلات تُرسل مباشرة إلى محرر طلب السحب على GitHub. راجع [اللغات والترجمة](../i18n.md) للمزيد من التفاصيل.

## البراهين، الثقة، والترخيص

- **ما تتحقق منه براهين الأدوات:** كل أداة مسجلة تحمل حالات انحدار إدخال/إخراج حتمية، قوانين خاصية `QuickCheck` اختيارية (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) مع تصغير أمثلة مضادة، تحقق استيراد WASI ثابت `0`-net/`0`-FS، وقود محدود، وتوقيعات ما بعد-كمية NIST FIPS 204 `ML-DSA-65`. هذه البوابات تلتقط الانحدارات، الأعطال، وتسرب القدرات بدلاً من إثبات تكافؤ المواصفات الرسمية بالكامل.
- **ثقة الخرطوشة:** `askel unpack <file.ask>` يتحقق من سلامة `ML-DSA-65` + SHA-256، يرفض المفاتيح الخارجية غير المعروفة افتراضيًا (`UntrustedAuthor`; مرّر `--trust-pubkey <64hex>`)، يعيد تشغيل كل اختبار مضمّن مع `hw_bus = None`، ولا يمنح وصولًا عشوائيًا للعتاد. يبقى وصول العتاد صريحًا وقت التشغيل.
- **حد الترخيص:** وقت تشغيل مضيف Askel هو `AGPL-3.0-or-later`. الأدوات `.wasm` المستقلة وخرطوشات `.ask` التي تبنيها وتبادلها عبر واجهات `WASIp2` / stdio تحمل الترخيص الذي تختاره أنت.

حقوق النشر (C) 2026 GlassOnTin. اقرأ [VISION.md](../../VISION.md)، [SECURITY.md](../../SECURITY.md)، [AGENTS.md](../../AGENTS.md)، [verification V1-V65](../../forge/verification/)، [NOTICE](../../NOTICE)، و[LICENSE](../../LICENSE) (AGPL-3.0-or-later).

</div>
