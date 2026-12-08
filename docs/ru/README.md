# Askel

Как Haskell, но для функциональных LLM. Минимальная среда выполнения для моделей, работающих непосредственно на железе.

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
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <b>Русский</b> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from a bare TTY, forging pure WASIp2 signal and orbital physics blocks plus its own zero-host-HTML web studio, upgrading v1 to v2 with shared primitives, and showing three independent WASIp2 UI variations](../../assets/askel-hero.webp)

> **Записанные шаги:** **(1)** Bare TTY запускает 9-струнный оркестр `WASIp2` с `0` пользовательскими инструментами. **(2)** Формируется RF- и аудиосигнальная цепочка (`rf_smooth` за `0.88 ms` без `rustc`, `rf_metrics`, `rf_scope`) и собственная веб-студия (`askel_ui` v1, `0` хост-HTML). **(3)** Живой `askel_ui` v1 на `127.0.0.1`: переключение с `660 Hz` на `1378.1 Hz` (`BIN 32`) и навигация по проверенному дереву вызовов и топологии из 13 инструментов. **(4)** В TTY создаётся двухтельный RK4-симулятор орбит (`orbit_sim`, `orbit_view`), переиспользующий `rf_smooth`, `num_stats` и `svg_render`, обновляется `askel_ui` до v2 и упаковывается `askel_studio.ask`. **(5)** Живой `askel_ui` v2 управляет обоими инструментами (`WIDE` к `CLOSE` сленгшот), переиспользованные примитивы подсвечены янтарём (`SHARED ×2`, `SHARED ×3`). **(6)** Две другие модели (`DeepSeek-V4.1` и `GLM-5.3`) независимо создают свои `WASIp2` веб-студии из того же запроса.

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
workspace: ws · 3393 tok · 1.06 s · type a prompt or /help
> Forge a zero-rustc 160x80 P6 plasma shader named plasma_demo, invoke it at t=0.5 to inspect the frame, and describe its colors in one short sentence.
  -> forge_wasm_tool(plasma_demo)
  -> cow_fold: plasma_demo (attempts=1, -227 tokens evicted)
  -> invoke_wasm_tool(plasma_demo)
The frame rendered as a smooth, slowly shifting gradient of deep blues and purples with subtle hints of magenta and teal.
(256 tok · 156.7 tok/s · 2 tool step(s) · 2 visual frame(s), 400 ViT tok)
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

## Установка

Linux (`x86_64` и `aarch64`), macOS (`aarch64` Apple Silicon) и Windows (`x86_64`) из исходников:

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

Чтобы развернуть без компилятора Rust на целевых хостах, упакуйте tar-архив с помощью `./host/package-release.sh` или установите помеченный релиз GitHub через `./install.sh` на Linux и macOS, либо архив `.zip` на Windows.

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

Copyright (C) 2026 GlassOnTin. Читайте [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [AGENTS.md](../../AGENTS.md), [verification V1-V66](../../forge/verification/), [NOTICE](../../NOTICE) и [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
