# Askel

**Vous avez déjà un LLM ?** Askel transforme une invite en un petit outil [WASIp2](https://wasi.dev/) que vous pouvez tester, réutiliser et exécuter avec des ressources limitées et des autorisations matérielles explicites. Vous pouvez composer des outils, les enregistrer sous forme de cartouches [`.ask`](../examples/02-web-studio-and-cartridges.md) signées et annuler les modifications apportées à l’espace de travail comme à l’état du modèle. Vous obtenez ainsi des artefacts fonctionnels qui restent utiles une fois la conversation terminée.

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <b>Français</b> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **Étapes enregistrées ci-dessus (cliquez sur une étape pour reproduire) :**
>
> 1. **[Prompts quotidiens](../examples/01-everyday-prompts.md)** dans `$ askel` : résumé des dépenses café du jour (`4.50, 3.80, 5.20, 4.10, 4.90` → `22.50` total, `4.50`/jour), création d’un dégradé de ciel au coucher du soleil que Askel rend et vérifie (`sunset_gradient`, `-1645` jetons brouillon pliés), et construction d’un filtre moyenne mobile réutilisable pour des relevés de capteur bruyants (`smooth_filter`).
> 2. **[Studio navigateur et cartouche `.ask`](../examples/02-web-studio-and-cartridges.md)** : passage d’outils légers à une interface web auto-hébergée (`askel ui --root askel_ui`, `0` HTML hôte) et un cartouche `.ask` signé.
> 3. **[Chaîne de signal RF et audio en direct](../examples/03-rf-signal-chain.md)** : `askel_ui` v1 sur `127.0.0.1`, commutation de `660 Hz` à `1378.1 Hz` (`BIN 32`) et navigation dans l’arbre d’appels vérifié.
> 4. **[Fronde orbitale et primitives partagées](../examples/04-orbital-slingshot-reuse.md)** : studio v2 amélioré ajoutant une fronde gravitationnelle RK4 à deux corps (`WIDE` à `CLOSE`) qui partage des blocs vérifiés (`SHARED ×2`, `SHARED ×3` en ambre) avec la chaîne de signal.
> 5. **[Studios multi-modèles](../examples/05-multi-model-studios.md)** : deux autres modèles (`DeepSeek-V4.1` et `GLM-5.3`) créent indépendamment leurs propres studios web `WASIp2`.

*Askel* vient de l’ancien norrois *Áskell*, racine de *Haskell*, et du finnois *askel*, qui signifie « pas ».

Askel démarre près du plan matériel : un modèle local, un arbre mémoire copy-on-write, un bus matériel brut et un bac à sable WebAssembly. Vous décrivez ce que vous voulez. Le modèle écrit de petits outils WebAssembly, les teste et les compose en systèmes fonctionnels.

Aucune connaissance en programmation n’est requise. L’ingénierie approfondie reste disponible quand vous le désirez.

Le modèle est l’interface. Les outils vérifiés sont le produit.

## Mise à l’échelle vers une ingénierie complexe

Les grands bases de code échouent lorsqu’un modèle doit garder des milliers de lignes mutables en contexte simultanément. Askel se construit comme un langage de programmation fonctionnel pour un modèle de langage.

Chaque outil est une petite fonction sans état, vérifiée : un codec de paquets, un FFT, un solveur FEM, un analyseur, un rendu, un contrôleur d’instrument.

Les outils sont adressés par leur contenu avec des signatures de ports compactes `in -> out`. Utilisez `askel tool find` pour les inspecter et `pipe` pour les composer. Les tests de régression et les propriétés QuickCheck rejettent les mises à jour qui cassent des tests antérieurs ou des lois algébriques. Toute version peut être restaurée par son hash.

Une fois vérifié, l’intérieur de l’outil quitte le contexte actif. Le modèle retient l’interface compacte et l’inventaire des outils, puis compose des couches supérieures à partir de parties fiables sans encombrer le prompt.

Les conceptions concurrentes fonctionnent sur des branches d’état copy-on-write. Les branches mortes suppriment à la fois leur état et la mémoire du modèle qui les concernait. Les branches survivantes transportent leurs preuves.

Les réponses du matériel et les pixels d’écran rendus reviennent dans l’attention du modèle afin qu’il puisse vérifier et corriger sa propre sortie. Les outils terminés peuvent être importés, exécutés de façon autonome sans le modèle chargé, empaquetés dans des cartouches signées `.ask` monofichier, ou attachés comme flux d’entrée/sortie en direct tels que la voix et les oreilles.

C’est ainsi qu’une simple requête en langage naturel se transforme en pilote de périphérique, simulation physique, chaîne de signal ou pile d’instruments complète. Petites preuves, composées.

## En pratique

Session interactive sur un seul GPU :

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

Outil CLI autonome forgeant, vérification de type statique, et signature de cartouche `.ask` :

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

Exécutez `askel tool forge --help` pour la référence DSL zéro-`rustc` intégrée `fn:`, `stream:`, `pipe:`, `shader:`, `html:` et `svg:`. Lancez `askel tool sdk` pour les API invitées Rust `WASIp2` injectées automatiquement (`askel_blobs`, `askel_tools`, `askel_hw`) et les commandes `CAS`.

Si un outil expose une UI, lancez-le avec :

```sh
askel ui --root <tool>
```

## Pourquoi WebAssembly

`WASIp2` est le contrat qui permet aux outils fonctionnels de fonctionner sur du matériel réel.

**Pureté imposée.** Les outils n’ont aucun accès ambiant à la mémoire, au système de fichiers, au réseau ou au matériel. Un appel ne reçoit que les capacités explicitement passées, comme `askel:hw/bus` pour les E/S brutes ou `askel:blobs/cas` pour les tables de poids en lecture seule. Les outils se comportent comme des fonctions pures et ne peuvent pas polluer l’état hôte lors de retours en arrière.

**Limites déterministes.** Le code machine write-xor-execute s’exécute avec des limites strictes de carburant et de mémoire. Le mauvais code se bloque en millisecondes avec un retour structuré au lieu de bloquer la machine.

**Composition micro-seconde.** Les outils vérifiés s’appellent directement via `askel:tools/compose` sans acheminer de données intermédiaires par génération de tokens. Les outils purs utilisent la mémoïsation automatique `(epoch, sha256, input)`.

**Portabilité bare-metal.** Le même binaire `.wasm` fonctionne aujourd’hui sous un superviseur Linux léger et demain sous un noyau bare-metal.

## Plateformes et matériel

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **Plateformes :** Linux natif `x86_64` et `aarch64` (y compris le Raspberry Pi 5 `askel.target`), macOS `aarch64` (Apple Silicon) et Windows `x86_64` (bac à sable `WASIp2`, compilateurs zéro-`rustc`, cartouches `.ask` signées et interface web en boucle).
- **Cibles de calcul :** Tensor-parallel CUDA multi-GPU (`sm_80` à `sm_120`, `K=2 MTP`), Vulkan 1.0+ quantifié mono-GPU et MoltenVK, CPU multithread (`AVX-512` et ARM64 `NEON`/`SDOT`), NPU PCIe `Hailo-10H` (`hw:hailo`), Blackwell `QMDV05_00` / `0xCAB5` CoW (preuve PVH/KVM), et les membres `tryboot` du Raspberry Pi 5. **Expérimental :** `#![no_std]` `x86_64` UEFI (`ASKEL.EFI`) est testé uniquement sous QEMU/OVMF ; le démarrage sur une carte mère physique et l’exécution sur un GPU EFI physique ne sont pas vérifiés ([baremetal-gates.md](../baremetal-gates.md), [développement et enregistrement EFI](../../CONTRIBUTING.md#efi-development-and-recording)).
- **E/S et silicium (`askel:hw/bus`) :** Périphériques Linux à capacité contrôlée, affichage, caméra et bus « human-seat » (`USB`, `SCSI SG_IO`, `HID`, `serial`, `I2C`, `SPI`, `GPIO`, `ALSA/PipeWire PCM`, `/dev/fb0` + `evdev` tactile, caméra CSI `PiSP` + `hw:hailo`, `hw:tty`, `hw:gui`), plus relecture déterministe zéro-`/dev` `.hwjsonl` sur Linux, macOS et Windows.

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **Enregistré sur Raspberry Pi 5 (`askel.target`, `363 MiB` de RAM OS) :** le modèle local `Qwen3-1.7B` sur Cortex-A76 `SDOT` forge et compose une caméra CSI `IMX708` `WASIp2` + `Hailo-10H` (`40 TOPS`) classificateur `resnet_v1_50` à partir d’une invite en anglais simple, classifiant 4 scènes de caméra en direct en `5.88-6.01 ms` par image tout en pilotant un HUD natif `720×1280` `/dev/fb0` sur l’écran tactile 2.

## Installation

Linux (`x86_64` et `aarch64`), macOS (`aarch64` Apple Silicon) et Windows (`x86_64`), depuis les sources :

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

Les versions GitHub taguées `v*` publient des archives précompilées et le fichier `SHA256SUMS.txt` pour Linux (`x86_64`, `aarch64`), macOS (`aarch64`) et Windows (`x86_64` `.zip` ; vérifiez avec `Get-FileHash -Algorithm SHA256` contre `SHA256SUMS.txt`). `install.sh` vérifie les résumés SHA-256 avant l’extraction (`--version v0.1.0` fixe un tag exact), et `./host/package-release.sh` crée des tarballs hors ligne sans nécessiter `rustc` sur les hôtes cibles. Les archives Linux incluent `askel-host` ; l’archive Linux `x86_64` contient également `ASKEL.EFI`. L’installation copie ces fichiers sans préparer d’ESP ni redémarrer. EFI reste expérimental et n’est testé que sous QEMU/OVMF.

Askel fournit un orchestre de démarrage `WASIp2` de 9 outils et compile les composants `.wasm` `fn:`, `pipe:`, `stream:`, `shader:`, `html:` et `svg:` en-processus avec `0` `rustc`. Le `rustc` hôte `wasm32-wasip2` n’est nécessaire que pour des outils Rust `.wasm` de type crate personnalisés.

## Avantages et inconvénients par rapport à un OS conventionnel + agent

Un OS conventionnel offre à un agent des milliers d’applications pré-installées, pilotes, fichiers mutables et l’ensemble des permissions du shell. Askel commence presque vide sur le plan matériel et construit les outils WebAssembly purs au besoin.

**Avantages**

- Outils purs, adressés par contenu, avec capacités imposées, preuves de régression, composition directe `WASIp2`-to-`WASIp2` et retour en arrière par hash.
- Systèmes complexes assemblés à partir de petites pièces vérifiées, le contexte actif reste plat à mesure que les systèmes grandissent.
- L’arbre d’état copy-on-write réinitialise l’état du monde et la mémoire du modèle simultanément.
- Le retour matériel et pixel permet au modèle de vérifier son propre travail par rapport à la réalité, les outils finis s’exécutent de façon autonome, et les autorisations explicites (`--allow-tty` / `hw:tty` et `--allow-gui` / `hw:gui`) laissent les outils `WASIp2` piloter terminaux Linux et UI de bureau comme un utilisateur humain.

**Inconvénients**

- Le raisonnement local dépend de votre RAM et VRAM.
- Le parallélisme tensoriel multi-GPU et les noyaux CUDA `K=2 MTP` ciblent NVIDIA `sm_80` à `sm_120`.
- `--vulkan` exécute des modèles quantifiés denses et MoE `Qwen4` sur Vulkan 1.0+ et MoltenVK.
- Les outils n’ont aucun accès ambiant au shell ou au bureau hôte sauf si vous accordez explicitement `hw:tty` (`--allow-tty`) ou `hw:gui` (`--allow-gui`).
- Les liaisons directes au bus matériel `/dev` (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) et les bus d’interaction humaine (`hw:tty`, `hw:gui`) nécessitent Linux.

## Langues

Le CLI, la session interactive, l’index UI en boucle et le README sont disponibles en 12 langues : anglais, chinois (simplifié), espagnol, hindi, arabe (avec mise en page RTL), portugais, bengali, russe, japonais, coréen, français et allemand. Askel suit `ASKEL_LANG` / `LC_ALL` / `LANG` par défaut, ou accepte `--lang <code>` en ligne de commande et `/lang <code>` dans une session.

Pour améliorer une formulation ou démarrer une nouvelle langue sans compilation Rust locale, ouvrez la [page de traduction](../translate.html) ; les modifications sont directement transférées vers l’éditeur de pull-request GitHub. Voir [Langues et traduction](../i18n.md) pour les détails.

## Preuves, confiance et licence

- **Ce que les preuves d’outil vérifient :** chaque outil enregistré possède des cas de régression d’entrée/sortie déterministes, des lois de propriété QuickCheck optionnelles (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) avec réduction de contre-exemple, vérification d’import WASI `0`-net/`0`-FS, carburant limité, et signatures post-quantique NIST FIPS 204 `ML-DSA-65`. Ces garde-fous détectent régressions, panics et fuites de capacités plutôt que de prouver une équivalence formelle complète.
- **Confiance des cartouches :** `askel unpack <file.ask>` vérifie l’intégrité `ML-DSA-65` + SHA-256, rejette les clés externes inconnues par défaut (`UntrustedAuthor`; utilisez `--trust-pubkey <64hex>`), rejoue chaque test intégré avec `hw_bus = None`, et ne jamais accorde d’accès matériel ambiant. L’accès matériel reste explicite à l’exécution.
- **Frontière de licence :** le runtime hôte Askel est sous `AGPL-3.0-or-later`. Les outils `.wasm` indépendants et les cartouches `.ask` que vous créez et échangez via les interfaces standard `WASIp2` / stdio portent la licence que vous choisissez.

Copyright (C) 2026 GlassOnTin. Lire [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md), [verification V1-V68](../../forge/verification/), [NOTICE](../../NOTICE) et [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
