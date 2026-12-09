# Askel

**Уже есть LLM?** Askel превращает промпт в небольшой инструмент [WASIp2](https://wasi.dev/), который можно тестировать, использовать повторно и запускать с ограничением ресурсов и явными разрешениями на доступ к оборудованию. Инструменты можно объединять, сохранять как подписанные картриджи [`.ask`](../examples/02-web-studio-and-cartridges.md) и откатывать изменения как в рабочей области, так и в состоянии модели. Вы получаете рабочие артефакты, которые остаются полезными после завершения чата.

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <b>Русский</b> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **Записанные шаги выше (нажмите любой шаг для воспроизведения):**
>
> 1. **[Повседневные подсказки](../examples/01-everyday-prompts.md)** в `$ askel`: суммирование ежедневных расходов на кофе (`4.50, 3.80, 5.20, 4.10, 4.90` → `22.50` всего, `4.50`/день), рисование градиента заката (`sunset_gradient`, `-1645` черновых токенов свернуты), и создание переиспользуемого фильтра скользящего среднего для шумных датчиков (`smooth_filter`).
> 2. **[Студия браузера и cartridge `.ask`](../examples/02-web-studio-and-cartridges.md)**: масштабирование от небольших инструментов к самохосту веб-UI (`askel ui --root askel_ui`, `0` host HTML) и подписанному cartridge `.ask`.
> 3. **[Живой RF и аудио цепочка сигналов](../examples/03-rf-signal-chain.md)**: `askel_ui` v1 на `127.0.0.1`, переключение `660 Hz` на `1378.1 Hz` (`BIN 32`) и перемещение по проверенному дереву вызовов.
> 4. **[Орбитальная сланговая тяга и общие примитивы](../examples/04-orbital-slingshot-reuse.md)**: обновлённая студия v2 с двухтельным гравитационным сланговым манёвром RK4 (`WIDE` → `CLOSE`) и общими проверенными блоками (`SHARED ×2`, `SHARED ×3` в янтаре) в цепочке сигналов.
> 5. **[Мульти-модельные студии](../examples/05-multi-model-studios.md)**: два других модели (`DeepSeek-V4.1` и `GLM-5.3`) независимо создают свои `WASIp2` веб-студии.

*Askel* происходит от древнескандинавского *Áskell*, корня *Haskell*, и финского *askel* - шаг.

Askel начинается близко к железу: локальная модель, дерево памяти copy-on-write, сырой шина-устройства и песочница WebAssembly. Вы описываете, что хотите. Модель пишет небольшие WebAssembly-инструменты, тестирует их и собирает в работающие системы.

Знания программирования не требуются. Глубокая инженерия доступна, когда она нужна.

Модель - это интерфейс. Проверенные инструменты - продукт.

## Масштабирование до сложных систем

Большие кодовые базы ломаются, когда модель должна удерживать тысячи изменяемых строк в контексте одновременно. Askel строится как функциональный язык программирования для языковой модели.

Каждый инструмент - небольшая, безсостояния, проверенная функция: кодек пакетов, FFT, решатель FEM, парсер, рендерер, контроллер прибора.

Инструменты адресуются по содержимому с компактными сигнатурами портов `in -> out`. Используйте `askel tool find` для их просмотра и `pipe` для композиции. Тесты регрессии и свойства QuickCheck отклоняют обновления, нарушающие прежние тесты или алгебраические законы. Любая версия может откатиться по хэшу.

После проверки внутренности инструмента покидают активный контекст. Модель запоминает компактный интерфейс и инвентарь инструментов, затем собирает более высокие уровни из доверенных частей без роста «мусора» в подсказке.

Конкурирующие дизайны работают на ветвях состояния copy-on-write. Мертвые ветви отбрасывают как своё состояние, так и память модели о них. Выживающие ветви переносят свои доказательства вперёд.

Ответы железа и отрисованные пиксели экрана возвращаются в внимание модели, чтобы она могла проверять и исправлять собственный вывод. Готовые инструменты могут импортироваться, запускаться автономно без загрузки модели, упаковываться в подписанные однофайловые `.ask`-картриджи или подключаться как живые входные и выходные каналы, например голос и уши.

Так обычный запрос на естественном языке превращается в драйвер устройства, физический симулятор, сигнальную цепочку или полный стек приборов. Маленькие доказательства, собранные вместе.

## На практике

Интерактивный сеанс на одной GPU:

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

Отдельный CLI-инструмент, проверка статических типов стрелок и подпись `.ask`-картриджа:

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

Запустите `askel tool forge --help` для встроенного справочника по DSL нулевого `rustc`: `fn:`, `stream:`, `pipe:`, `shader:`, `html:` и `svg:`. Запустите `askel tool sdk` для автоматически добавленных гостевых API Rust `WASIp2` (`askel_blobs`, `askel_tools`, `askel_hw`) и команд `CAS`.

Если инструмент предоставляет UI, запустите его так:

```sh
askel ui --root <tool>
```

## Почему WebAssembly

`WASIp2` - это контракт, позволяющий функциональным инструментам работать на реальном железе.

**Принудительная чистота.** Инструменты не имеют доступа к памяти, файловой системе, сети или оборудованию, кроме явно переданных возможностей, например `askel:hw/bus` для сырого ввода-вывода или `askel:blobs/cas` для только-чтения таблиц весов. Инструменты ведут себя как чистые функции и не могут загрязнять состояние хоста при откатах.

**Детерминированные ограничения.** Машинный код `write-xor-execute` работает с жёсткими лимитами топлива и памяти. Плохой код ловит исключения за миллисекунды, выдавая структурированный отклик вместо зависания машины.

**Микросекундная композиция.** Проверенные инструменты вызывают друг друга напрямую через `askel:tools/compose`, не маршрутизируя промежуточные данные через генерацию токенов. Чистые инструменты используют автоматическую мемоизацию `(epoch, sha256, input)`.

**Портируемость на уровне железа.** Один и тот же бинарный `.wasm` сегодня работает под тонким Linux-супервизором, а завтра - под bare-metal ядром.

## Платформы и оборудование

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **Платформы:** нативный `x86_64` и `aarch64` Linux (включая Raspberry Pi 5 `askel.target`), `aarch64` macOS (Apple Silicon) и `x86_64` Windows (`WASIp2` sandbox, нулевые `rustc` компиляторы, подписанные `.ask` картриджи и UI-loopback в браузере).
- **Вычислительные цели:** мульти-GPU тензор-параллельный CUDA (`sm_80`-`sm_120`, `K=2 MTP`), одиночный GPU с квантизированным Vulkan 1.0+ и MoltenVK, многопоточный CPU (`AVX-512` и ARM64 `NEON`/`SDOT`), PCIe NPU `Hailo-10H` (`hw:hailo`), Blackwell `QMDV05_00` / `0xCAB5` CoW (подтверждение в PVH/KVM) и Raspberry Pi 5 `tryboot` подсистемы. **Экспериментально:** `#![no_std]` `x86_64` UEFI (`ASKEL.EFI`) протестирован только под QEMU/OVMF; загрузка на физической материнской плате и выполнение на физическом EFI GPU не проверены ([baremetal-gates.md](../baremetal-gates.md), [разработка EFI и запись](../../CONTRIBUTING.md#efi-development-and-recording)).
- **Ввод/вывод и железо (`askel:hw/bus`):** ограниченный Linux-устройствами, дисплей, камера и шины для человека (`USB`, `SCSI SG_IO`, `HID`, `serial`, `I2C`, `SPI`, `GPIO`, `ALSA/PipeWire PCM`, `/dev/fb0` + `evdev` тач, `PiSP` CSI-камера + `hw:hailo`, `hw:tty`, `hw:gui`), плюс детерминированный `.hwjsonl`-реплей без `/dev` на Linux, macOS и Windows.

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **Записано на Raspberry Pi 5 (`askel.target`, `363 MiB` ОЗУ):** локальный `Qwen3-1.7B` на Cortex-A76 `SDOT` генерирует и собирает `WASIp2` `IMX708` CSI-камеру + `Hailo-10H` (`40 TOPS`) `resnet_v1_50` классификатор из простого английского запроса, классифицируя 4 живых сцены камеры за `5.88-6.01 ms` на кадр, выводя нативный `720×1280` `/dev/fb0` HUD на Touch Display 2.

## Установка

Linux (`x86_64` и `aarch64`), macOS (`aarch64` Apple Silicon) и Windows (`x86_64`) из исходников:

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

Теги `v*` в релизах GitHub публикуют готовые архивы и `SHA256SUMS.txt` для Linux (`x86_64`, `aarch64`), macOS (`aarch64`) и Windows (`x86_64` `.zip`; проверяйте с помощью `Get-FileHash -Algorithm SHA256` против `SHA256SUMS.txt`). `install.sh` проверяет SHA-256 дайджесты перед распаковкой (`--version v0.1.0` фиксирует точный тег), а `./host/package-release.sh` упаковывает автономные tar-файлы без необходимости `rustc` на целевых хостах. Архивы Linux включают `askel-host`; архив Linux `x86_64` также содержит `ASKEL.EFI`. Установка копирует эти файлы без подготовки ESP и перезагрузки. EFI остаётся экспериментальным и протестирован только под QEMU/OVMF.

Askel поставляется с оркестром из 9 инструментов `WASIp2` Starter Orchestra и компилирует компоненты `fn:`, `pipe:`, `stream:`, `shader:`, `html:` и `svg:` `.wasm` в процессе с `0` `rustc`. Хост-`rustc` `wasm32-wasip2` нужен только для пользовательских инструментов Rust в виде crate-стиля `.wasm`.

## Плюсы и минусы по сравнению с обычной ОС + агентом

Обычная ОС предоставляет агенту тысячи предустановленных приложений, драйверов, изменяемых файлов и полные права оболочки. Askel начинается почти пустым на уровне железа и создает чистые WebAssembly-инструменты по мере необходимости.

**Плюсы**

- Чистые, адресуемые по содержимому инструменты с принудительными возможностями, доказательствами регрессии, прямой композицией `WASIp2`-to-`WASIp2` и откатом по хэшу.
- Сложные системы собираются из небольших проверенных частей, поэтому активный контекст остаётся плоским по мере роста системы.
- Дерево состояния copy-on-write откатывает состояние мира и память модели одновременно.
- Обратная связь от железа и пикселей позволяет модели проверять свою работу против реальности, готовые инструменты работают автономно, а явные разрешения человека (`--allow-tty` / `hw:tty` и `--allow-gui` / `hw:gui`) позволяют инструментам `WASIp2` управлять терминалами Linux и графическими UI как пользователь.

**Минусы**

- Локальное рассуждение ограничено объёмом RAM и VRAM.
- Параллелизм на нескольких GPU и ядра CUDA-graph `K=2 MTP` ориентированы на NVIDIA `sm_80`-`sm_120`.
- `--vulkan` запускает одногпутные квантизированные плотные и `Qwen4` MoE модели на Vulkan 1.0+ и MoltenVK.
- Инструменты не имеют доступа к оболочке или рабочему столу хоста, если явно не предоставить `hw:tty` (`--allow-tty`) или `hw:gui` (`--allow-gui`).
- Прямые привязки к шине `/dev` (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) и человеческим шинам (`hw:tty`, `hw:gui`) требуют Linux.

## Языки

CLI, интерактивный сеанс, индекс UI-обратной связи и README доступны на 12 языках: английском, китайском (упрощённом), испанском, хинди, арабском (с RTL-разметкой UI), португальском, бенгальском, русском, японском, корейском, французском и немецком. Askel по умолчанию следует переменным `ASKEL_LANG` / `LC_ALL` / `LANG`, либо принимает `--lang <code>` в CLI и `/lang <code>` внутри сеанса.

Чтобы улучшить формулировку или добавить новый язык без локальной сборки Rust, откройте [страницу перевода](../translate.html); правки сразу попадают в редактор pull-request GitHub. См. [Languages and translation](../i18n.md) для деталей.

## Доказательства, доверие и лицензия

- **Что проверяют доказательства инструментов:** Каждый зарегистрированный инструмент содержит детерминированные случаи регрессии ввода/вывода, опциональные свойства QuickCheck (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) с уменьшением контрпримеров, статическую проверку импорта WASI `0`-net/`0`-FS, ограниченное топливо и подписи пост-квантовые NIST FIPS 204 `ML-DSA-65`. Эти проверки ловят регрессии, паники и утечки возможностей, а не доказывают полную формальную эквивалентность спецификации.
- **Доверие к картриджу:** `askel unpack <file.ask>` проверяет целостность `ML-DSA-65` + SHA-256, по умолчанию отклоняет неизвестные внешние ключи (`UntrustedAuthor`; используйте `--trust-pubkey <64hex>`), воспроизводит каждый встроенный тест с `hw_bus = None` и никогда не предоставляет окружённый доступ к железу. Доступ к железу остаётся явным во время выполнения.
- **Лицензионные границы:** Среда выполнения Askel host лицензирована под `AGPL-3.0-or-later`. Независимые `.wasm`-инструменты и `.ask`-картриджи, которые вы создаёте и распространяете через стандартные интерфейсы `WASIp2` / stdio, могут иметь любую выбранную вами лицензию.

Copyright (C) 2026 GlassOnTin. Читайте [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md), [verification V1-V68](../../forge/verification/), [NOTICE](../../NOTICE) и [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
