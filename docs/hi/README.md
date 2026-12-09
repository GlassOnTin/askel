# Askel

**क्या आपके पास पहले से कोई LLM है?** Askel किसी प्रॉम्प्ट को एक छोटे [WASIp2](https://wasi.dev/) टूल में बदल देता है, जिसे आप परख सकते हैं, दोबारा इस्तेमाल कर सकते हैं और सीमित संसाधनों तथा स्पष्ट हार्डवेयर अनुमतियों के साथ चला सकते हैं। आप टूल्स को मिला सकते हैं, उन्हें हस्ताक्षरित [`.ask`](../examples/02-web-studio-and-cartridges.md) कार्ट्रिज के रूप में सहेज सकते हैं और वर्कस्पेस और मॉडल की स्थिति दोनों में किए गए बदलावों को वापस ले सकते हैं। इससे आपको ऐसे कार्यशील आर्टिफैक्ट मिलते हैं जो चैट खत्म होने के बाद भी उपयोगी बने रहते हैं।

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <b>हिन्दी</b> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **ऊपर दर्ज किए गए चरण (किसी भी चरण पर क्लिक करके दोहराएँ):**
>
> 1. **[दैनिक प्रॉम्प्ट्स](../examples/01-everyday-prompts.md)** `$ askel` में: दैनिक कॉफ़ी खर्चों का सारांश (`4.50, 3.80, 5.20, 4.10, 4.90` → `22.50` कुल, `4.50`/दिन), एक सूर्यास्त आकाश ग्रेडिएंट बनाना जिसे Askel रेंडर करता है और स्वयं जाँचता है (`sunset_gradient`, `-1645` ड्राफ्ट टोकन फोल्डेड), और शोरयुक्त सेंसर रीडिंग्स के लिए पुन: उपयोग योग्य मूविंग-एवरेज फ़िल्टर बनाना (`smooth_filter`)।
> 2. **[ब्राउज़र स्टूडियो और `.ask` कार्ट्रिज](../examples/02-web-studio-and-cartridges.md)**: छोटे टूल्स से स्वयं-होस्टेड वेब UI तक स्केल करना (`askel ui --root askel_ui`, `0` होस्ट HTML) और एक साइन किया हुआ `.ask` कार्ट्रिज।
> 3. **[लाइव RF और ऑडियो सिग्नल चेन](../examples/03-rf-signal-chain.md)**: `askel_ui` v1 `127.0.0.1` पर, `660 Hz` को `1378.1 Hz` (`BIN 32`) में बदलना और सत्यापित कॉल ट्री में पैन करना।
> 4. **[ऑर्बिटल स्लिंगशॉट और साझा प्रिमिटिव्स](../examples/04-orbital-slingshot-reuse.md)**: v2 स्टूडियो को अपग्रेड करके दो-बॉडी RK4 ग्रैविटी स्लिंगशॉट (`WIDE` से `CLOSE` फ़्लाइबाय) जोड़ना, जो सिग्नल चेन के साथ सत्यापित ब्लॉक्स (`SHARED ×2`, `SHARED ×3` एम्बर में) साझा करता है।
> 5. **[मल्टी-मॉडल स्टूडियो](../examples/05-multi-model-studios.md)**: दो अन्य मॉडल (`DeepSeek-V4.1` और `GLM-5.3`) स्वतंत्र रूप से अपने `WASIp2` वेब स्टूडियो बनाते हैं।

*Askel* पुरानी नॉर्स *Áskell* से आया है, जो *Haskell* की जड़ है, और फ़िनिश *askel* से, जिसका अर्थ “कदम” है।

Askel हार्डवेयर के बहुत नीचे से शुरू होता है: एक स्थानीय मॉडल, कॉपी-ऑन-राइट मेमोरी ट्री, एक कच्चा हार्डवेयर बस, और एक WebAssembly सैंडबॉक्स। आप बताइए क्या चाहिए। मॉडल छोटे WebAssembly टूल लिखता है, उनका परीक्षण करता है, और उन्हें काम करने वाले सिस्टम में जोड़ता है।

कोडिंग ज्ञान की आवश्यकता नहीं है। गहरी इंजीनियरिंग तब उपलब्ध रहती है जब आप चाहें।

मॉडल ही इंटरफ़ेस है। सत्यापित टूल ही उत्पाद हैं।

## जटिल इंजीनियरिंग के लिए स्केलिंग

बड़े कोडबेस तब फेल हो जाते हैं जब मॉडल को एक ही बार में हजारों बदलने योग्य लाइनों को कंटेक्स्ट में रखना पड़ता है। Askel एक फ़ंक्शनल प्रोग्रामिंग भाषा की तरह बनता है जो भाषा मॉडल के लिए उपयुक्त हो।

हर टूल एक छोटा, स्टेटलेस, सत्यापित फ़ंक्शन है: पैकेट कोडेक, FFT, FEM सॉल्वर, पार्सर, रेंडरर, इंस्ट्रूमेंट कंट्रोलर।

टूल्स को कॉम्पैक्ट `in -> out` पोर्ट सिग्नेचर के साथ कंटेंट-एड्रेस किया जाता है। उन्हें देखना हो तो `askel tool find` उपयोग करें और जोड़ना हो तो `pipe`। रिग्रेशन टेस्ट और QuickCheck प्रॉपर्टी रैचेट अपग्रेड को अस्वीकार कर देते हैं जो पहले के टेस्ट या बीजगणितीय नियम तोड़ते हैं। कोई भी संस्करण हैश द्वारा वापस रोल-बैक किया जा सकता है।

सत्यापित होने के बाद टूल की आंतरिक बातें सक्रिय कंटेक्स्ट से बाहर हो जाती हैं। मॉडल कॉम्पैक्ट इंटरफ़ेस और टूल इन्वेंट्री को याद रखता है, फिर भरोसेमंद भागों से उच्च स्तर के लेयर बनाता है बिना प्रॉम्प्ट को गंदा किए।

प्रतिस्पर्धी डिज़ाइन कॉपी-ऑन-राइट स्टेट ब्रांच पर चलते हैं। मृत ब्रांच अपने स्टेट और मॉडल की स्मृति दोनों को साफ़-सुथरा हटाते हैं। जीवित ब्रांच अपने प्रमाण आगे ले जाते हैं।

हार्डवेयर प्रतिक्रियाएँ और रेंडर किए गए स्क्रीन पिक्सेल मॉडल की अटेंशन में वापस आते हैं ताकि वह अपने आउटपुट को जांच और सुधार सके। तैयार टूल्स को इम्पोर्ट करके, मॉडल लोड किए बिना स्टैंड-अलोन चलाया जा सकता है, साइन किए गए सिंगल-फ़ाइल `.ask` कार्ट्रिज में पैक किया जा सकता है, या आवाज़ और कान जैसी लाइव इनपुट-आउटपुट पाइप के रूप में जोड़ा जा सकता है।

इस तरह साधारण भाषा अनुरोध एक डिवाइस ड्राइवर, फ़िज़िक्स सिमुलेशन, सिग्नल चेन, या पूर्ण इंस्ट्रूमेंट स्टैक में बदल जाता है। छोटे प्रमाण, संयोजित।

## व्यवहार में

एकल GPU पर इंटरैक्टिव सत्र:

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

स्टैंड-अलोन CLI टूल फ़ोर्जिंग, स्थैतिक एरो टाइप-चेकिंग, और `.ask` कार्ट्रिज साइनिंग:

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

बिल्ट-इन `fn:`, `stream:`, `pipe:`, `shader:`, `html:`, और `svg:` ज़ीरो-`rustc` DSL रेफ़रेंस के लिए `askel tool forge --help` चलाएँ। ऑटो-इंजेक्टेड Rust `WASIp2` गेस्ट API (`askel_blobs`, `askel_tools`, `askel_hw`) और `CAS` कमांड के लिए `askel tool sdk` चलाएँ।

यदि टूल UI प्रदान करता है, तो इसे इस प्रकार चलाएँ:

```sh
askel ui --root <tool>
```

## क्यों WebAssembly

`WASIp2` वह अनुबंध है जो फ़ंक्शनल टूलिंग को वास्तविक हार्डवेयर पर टिकाऊ बनाता है।

**शुद्धता लागू।** टूल्स के पास शून्य एंबिएंट मेमोरी, फ़ाइल-सिस्टम, नेटवर्क, या हार्डवेयर एक्सेस होता है। कॉल को केवल वही क्षमताएँ मिलती हैं जो स्पष्ट रूप से पास की गई हों, जैसे कच्चे I/O के लिए `askel:hw/bus` या रीड-ओनली वेट टेबल के लिए `askel:blobs/cas`। टूल्स शुद्ध फ़ंक्शन की तरह व्यवहार करते हैं और रोल-बैक के दौरान होस्ट स्टेट को दूषित नहीं कर सकते।

**निर्धारित सीमाएँ।** Write-xor-execute मशीन कोड कठोर फ़्यूल और मेमोरी लिमिट के साथ चलता है। बुरा कोड मिलीसेकंड में ट्रैप हो जाता है और संरचित फ़ीडबैक देता है, मशीन को हैंग नहीं करता।

**माइक्रोसेकंड संयोजन।** सत्यापित टूल्स सीधे `askel:tools/compose` के माध्यम से एक-दूसरे को कॉल करते हैं, बिना टोकन जेनरेशन के माध्यम से मध्यवर्ती डेटा रूटिंग के। शुद्ध टूल्स स्वचालित `(epoch, sha256, input)` मेमोइज़ेशन का उपयोग करते हैं।

**बेयर-मेटल पोर्टेबिलिटी।** वही `.wasm` बाइनरी आज एक हल्के Linux सुपरवाइज़र पर चलती है और कल बेयर-मेटल कर्नेल पर।

## प्लेटफ़ॉर्म और हार्डवेयर

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **प्लेटफ़ॉर्म:** नेटिव `x86_64` और `aarch64` लिनक्स (रास्पबेरी पाई 5 `askel.target` सहित), `aarch64` macOS (एप्पल सिलिकॉन), और `x86_64` विंडोज़ (`WASIp2` सैंडबॉक्स, ज़ीरो-`rustc` कंपाइलर, साइन्ड `.ask` कार्ट्रिज, और लूपबैक वेब UI)।
- **कम्प्यूट टार्गेट:** मल्टी-GPU टेंसर-पैरालल CUDA (`sm_80` से `sm_120`, `K=2 MTP`), सिंगल-GPU क्वांटाइज़्ड Vulkan 1.0+ और MoltenVK, मल्टी-थ्रेडेड CPU (`AVX-512` और ARM64 `NEON`/`SDOT`), `Hailo-10H` PCIe NPU (`hw:hailo`), ब्लैकवेल `QMDV05_00` / `0xCAB5` CoW (PVH/KVM प्रमाण), और रास्पबेरी पाई 5 `tryboot` लिम्ब्स। **प्रायोगिक:** `#![no_std]` `x86_64` UEFI (`ASKEL.EFI`) का परीक्षण केवल QEMU/OVMF के अंतर्गत किया गया है; भौतिक मदरबोर्ड बूट और भौतिक EFI GPU निष्पादन सत्यापित नहीं हैं ([baremetal-gates.md](../baremetal-gates.md), [EFI विकास और रिकॉर्डिंग](../../CONTRIBUTING.md#efi-development-and-recording))।
- **I/O और सिलिकॉन (`askel:hw/bus`):** क्षमता-गेटेड लिनक्स डिवाइस, डिस्प्ले, कैमरा, और ह्यूमन-सीट बस (`USB`, `SCSI SG_IO`, `HID`, `serial`, `I2C`, `SPI`, `GPIO`, `ALSA/PipeWire PCM`, `/dev/fb0` + `evdev` टच, `PiSP` CSI कैमरा + `hw:hailo`, `hw:tty`, `hw:gui`), साथ ही ज़ीरो-`/dev` डिटरमिनिस्टिक `.hwjsonl` रीप्ले लिनक्स, macOS, और विंडोज़ पर।

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **रास्पबेरी पाई 5 (`askel.target`, `363 MiB` OS RAM) पर रिकॉर्ड किया गया:** स्थानीय `Qwen3-1.7B` Cortex-A76 `SDOT` पर फोर्ज़ और कंपोज़ करता है `WASIp2` `IMX708` CSI कैमरा + `Hailo-10H` (`40 TOPS`) `resnet_v1_50` क्लासिफायर को साधारण-अंग्रेज़ी प्रॉम्प्ट से, 4 लाइव कैमरा सीन को `5.88-6.01 ms` प्रति फ्रेम में क्लासिफ़ाई करता है जबकि नेटिव `720×1280` `/dev/fb0` HUD को टच डिस्प्ले 2 पर चलाता है।

## इंस्टॉल

Linux (`x86_64` और `aarch64`), macOS (`aarch64` Apple Silicon), और Windows (`x86_64`), स्रोत से:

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

`v*` टैग वाले GitHub रिलीज़ प्रीबिल्ट आर्काइव और `SHA256SUMS.txt` प्रकाशित करते हैं Linux (`x86_64`, `aarch64`), macOS (`aarch64`) और Windows (`x86_64` `.zip`; `Get-FileHash -Algorithm SHA256` से `SHA256SUMS.txt` के विरुद्ध सत्यापित करें) के लिए। `install.sh` निकाले जाने से पहले SHA-256 डाइजेस्ट की जाँच करता है (`--version v0.1.0` एक सटीक टैग को पिन करता है), और `./host/package-release.sh` लक्ष्य होस्ट पर `rustc` की आवश्यकता के बिना ऑफ़लाइन टारबॉल बनाता है। Linux आर्काइव में `askel-host` शामिल है; `x86_64` Linux आर्काइव में `ASKEL.EFI` भी है। इंस्टॉलेशन इन फ़ाइलों को बिना ESP तैयार किए और बिना रीबूट किए कॉपी करता है। EFI अभी भी प्रायोगिक है और केवल QEMU/OVMF पर परीक्षित है।

Askel 9-टूल `WASIp2` स्टार्टर ऑर्केस्ट्रा प्रदान करता है और `fn:`, `pipe:`, `stream:`, `shader:`, `html:`, `svg:` `.wasm` कंपोनेंट्स को इन-प्रोसेस `0` `rustc` के साथ कंपाइल करता है। कस्टम क्रेट-स्टाइल Rust `.wasm` टूल्स के लिए होस्ट `rustc` `wasm32-wasip2` केवल तभी आवश्यक है जब आप अपना टूल बनाते हैं।

## पारंपरिक OS + एजेंट की तुलना में फायदे-नुकसान

पारंपरिक OS एजेंट को हजारों प्री-इंस्टॉल्ड ऐप, ड्राइवर, बदलने योग्य फ़ाइलें और पूर्ण शेल अनुमतियाँ देता है। Askel हार्डवेयर फ़्लोर पर लगभग खाली शुरू होता है और आवश्यकता अनुसार शुद्ध WebAssembly टूल बनाता है।

**फायदे**

- शुद्ध, कंटेंट-एड्रेस्ड टूल्स, लागू क्षमताएँ, रिग्रेशन प्रूफ़, सीधे `WASIp2`-से-`WASIp2` संयोजन, और हैश रोल-बैक।
- जटिल सिस्टम छोटे सत्यापित भागों से बनते हैं, इसलिए सक्रिय कंटेक्स्ट सिस्टम के बढ़ने पर भी सपाट रहता है।
- कॉपी-ऑन-राइट स्टेट ट्री विश्व-स्टेट और मॉडल मेमोरी को साथ-साथ रीवाइंड करता है।
- हार्डवेयर और पिक्सेल फ़ीडबैक मॉडल को वास्तविकता के विरुद्ध अपने काम की जाँच करने देते हैं, तैयार टूल्स मॉडल के बिना स्टैंड-अलोन चलते हैं, और स्पष्ट मानव-सीट ग्रांट (`--allow-tty` / `hw:tty` और `--allow-gui` / `hw:gui`) `WASIp2` टूल्स को Linux टर्मिनल और डेस्कटॉप UI को मानव उपयोगकर्ता की तरह चलाने की अनुमति देते हैं।

**नुकसान**

- स्थानीय तर्क RAM और VRAM पर निर्भर करता है।
- मल्टी-GPU टेंसर पैरललिज़्म और `K=2 MTP` CUDA-ग्राफ़ कर्नेल NVIDIA `sm_80` से `sm_120` तक लक्ष्यित हैं।
- `--vulkan` एकल-GPU क्वांटाइज़्ड डेंस और `Qwen4` MoE मॉडल को Vulkan 1.0+ और MoltenVK पर चलाता है।
- टूल्स के पास शून्य एंबिएंट होस्ट शेल या डेस्कटॉप एक्सेस होता है, जब तक आप स्पष्ट रूप से `hw:tty` (`--allow-tty`) या `hw:gui` (`--allow-gui`) न दें।
- सीधे `/dev` हार्डवेयर बस बाइंडिंग (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) और मानव-सीट बस (`hw:tty`, `hw:gui`) के लिए Linux आवश्यक है।

## भाषाएँ

CLI, इंटरैक्टिव सत्र, लूपबैक UI इंडेक्स, और README 12 भाषाओं में उपलब्ध हैं: अंग्रेज़ी, चीनी (सरलीकृत), स्पेनिश, हिंदी, अरबी (RTL UI लेआउट के साथ), पुर्तगाली, बांग्ला, रूसी, जापानी, कोरियाई, फ्रेंच, और जर्मन। Askel डिफ़ॉल्ट रूप से `ASKEL_LANG` / `LC_ALL` / `LANG` का पालन करता है, या CLI पर `--lang <code>` और सत्र के भीतर `/lang <code>` ले सकता है।

किसी वाक्य को सुधारने या नई भाषा जोड़ने के लिए, बिना स्थानीय Rust बिल्ड के, [अनुवाद पृष्ठ](../translate.html) खोलें; संपादन सीधे GitHub के पुल-रिक्वेस्ट एडिटर को भेजे जाते हैं। विवरण के लिए देखें [Languages and translation](../i18n.md)।

## प्रमाण, भरोसा, और लाइसेंस

- **टूल प्रमाण क्या जांचते हैं:** प्रत्येक पंजीकृत टूल निर्धारक इनपुट/आउटपुट रिग्रेशन केस, वैकल्पिक `QuickCheck` प्रॉपर्टी नियम (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) के साथ काउंटर-एक्ज़ाम्पल श्रिंकिंग, स्थैतिक `0`-नेट/`0`-FS WASI इम्पोर्ट वेरिफिकेशन, सीमित फ़्यूल, और NIST FIPS 204 `ML-DSA-65` पोस्ट-क्वांटम सिग्नेचर। ये गेट्स रिग्रेशन, पैनिक, और क्षमता लीक को पकड़ते हैं, पूर्ण औपचारिक स्पेसिफिकेशन समानता नहीं सिद्ध करते।
- **कार्ट्रिज भरोसा:** `askel unpack <file.ask>` `ML-DSA-65` + SHA-256 इंटेग्रिटी की जाँच करता है, डिफ़ॉल्ट रूप से अज्ञात बाहरी कुंजियों को अस्वीकार करता है (`UntrustedAuthor`; `--trust-pubkey <64hex>` पास करके), प्रत्येक बंडल टेस्ट को `hw_bus = None` के साथ पुनः चलाता है, और कभी भी एंबिएंट हार्डवेयर एक्सेस नहीं देता। हार्डवेयर एक्सेस रन-टाइम पर स्पष्ट रहता है।
- **लाइसेंस सीमा:** Askel होस्ट रन-टाइम `AGPL-3.0-or-later` है। स्वतंत्र `.wasm` टूल्स और `.ask` कार्ट्रिज जिन्हें आप बनाते और मानक `WASIp2` / stdio इंटरफ़ेस के माध्यम से साझा करते हैं, आपके द्वारा चुने गए लाइसेंस के तहत होते हैं।

Copyright (C) 2026 GlassOnTin. पढ़ें [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md), [verification V1-V68](../../forge/verification/), [NOTICE](../../NOTICE), और [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
