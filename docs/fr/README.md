# Askel

Comme Haskell, pour les LLM fonctionnels. Runtime minimal pour les modèles de langage résidant sur le matériel.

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
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <b>Français</b> · <a href="../de/README.md">Deutsch</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from a bare TTY, forging pure WASIp2 signal and orbital physics blocks plus its own zero-host-HTML web studio, upgrading v1 to v2 with shared primitives, and showing three independent WASIp2 UI variations](../../assets/askel-hero.webp)

*Askel* vient de l’ancien norrois *Áskell*, racine de *Haskell*, et du finnois *askel*, qui signifie « pas ».

Askel démarre près du plancher matériel : un modèle local, un arbre mémoire copy-on-write, un bus matériel brut et un bac à sable WebAssembly. Vous décrivez ce que vous voulez. Le modèle écrit de petits outils WebAssembly, les teste et les compose en systèmes fonctionnels.

Aucune connaissance en programmation n’est requise. L’ingénierie profonde reste disponible quand vous le désirez.

Le modèle est l’interface. Les outils vérifiés sont le produit.

## Mise à l’échelle vers une ingénierie complexe

Les grands bases de code échouent lorsqu’un modèle doit garder des milliers de lignes mutables en contexte simultanément. Askel se construit comme un langage de programmation fonctionnel pour un modèle de langage.

Chaque outil est une petite fonction sans état, vérifiée : un codec de paquets, un FFT, un solveur FEM, un analyseur, un rendu, un contrôleur d’instrument.

Les outils sont adressés par leur contenu avec des signatures de ports compactes `in -> out`. Utilisez `askel tool find` pour les inspecter et `pipe` pour les composer. Les tests de régression et les propriétés QuickCheck rejettent les mises à jour qui cassent des tests antérieurs ou des lois algébriques. Toute version peut être restaurée par son hachage.

Une fois vérifié, l’intérieur d’un outil quitte le contexte actif. Le modèle se souvient de l’interface compacte et de l’inventaire des outils, puis compose des couches supérieures à partir de parties fiables sans alourdir le prompt.

Les conceptions concurrentes fonctionnent sur des branches d’état copy-on-write. Les branches mortes suppriment à la fois leur état et la mémoire du modèle les concernant proprement. Les branches survivantes transportent leurs preuves en avant.

Les réponses du matériel et les pixels d’écran rendus sont renvoyés à l’attention du modèle afin qu’il puisse vérifier et corriger sa propre sortie. Les outils terminés peuvent être importés, exécutés de façon autonome sans le modèle chargé, empaquetés dans des cartouches signées `.ask` monofichier, ou attachés comme flux d’entrée et de sortie en direct tels que la voix et l’audition.

C’est ainsi qu’une simple requête en langage naturel se transforme en pilote de périphérique, simulation physique, chaîne de signal ou pile d’instruments complète. Petites preuves, composition.

## En pratique

Session interactive sur un seul GPU :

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

Exécutez `askel tool forge --help` pour la référence DSL intégrée `fn:`, `stream:`, `pipe:`, `shader:`, `html:` et `svg:` sans `rustc`. Lancez `askel tool sdk` pour les API invité `WASIp2` Rust injectées automatiquement (`askel_blobs`, `askel_tools`, `askel_hw`) et les commandes `CAS`.

Si un outil expose une UI, lancez-le avec :

```sh
askel ui --root <tool>
```

## Pourquoi WebAssembly

`WASIp2` est le contrat qui permet aux outils fonctionnels de fonctionner sur du matériel réel.

**Pureté imposée.** Les outils n’ont aucun accès à la mémoire ambiante, au système de fichiers, au réseau ou au matériel. Un appel ne reçoit que les capacités explicitement passées, comme `askel:hw/bus` pour les E/S brutes ou `askel:blobs/cas` pour les tables de poids en lecture seule. Les outils se comportent comme des fonctions pures et ne peuvent pas polluer l’état hôte lors de retours en arrière.

**Limites déterministes.** Le code machine Write-xor-execute s’exécute avec des limites strictes de carburant et de mémoire. Le code défectueux se bloque en millisecondes avec un retour structuré au lieu de figer la machine.

**Composition en microsecondes.** Les outils vérifiés s’appellent directement via `askel:tools/compose` sans acheminer les données intermédiaires par la génération de tokens. Les outils purs utilisent la mémoïsation automatique `(epoch, sha256, input)`.

**Portabilité bare-metal.** Le même binaire `.wasm` fonctionne aujourd’hui sous un superviseur Linux léger et demain sous un noyau bare-metal.

## Installation

Linux (`x86_64` et `aarch64`), macOS (`aarch64` Apple Silicon) et Windows (`x86_64`), depuis les sources :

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

Pour déployer sans compilateur Rust sur les hôtes cibles, empaquetez une archive tar avec `./host/package-release.sh` ou installez une version balisée depuis GitHub Release via `./install.sh` sur Linux et macOS, ou l’archive `.zip` sur Windows.

Askel fournit un orchestre de démarrage `WASIp2` de 9 outils et compile les composants `.wasm` `fn:`, `pipe:`, `stream:`, `shader:`, `html:` et `svg:` en-processus avec `0` `rustc`. Le `rustc` hôte `wasm32-wasip2` n’est nécessaire que pour créer des outils Rust `.wasm` de type crate personnalisés.

## Avantages et inconvénients par rapport à un OS conventionnel + agent

Un OS conventionnel offre à un agent des milliers d’applications, pilotes, fichiers mutables et toutes les permissions du shell. Askel commence presque vide sur le plancher matériel et construit les outils WebAssembly purs au fur et à mesure.

**Avantages**

- Outils purs, adressés par contenu, avec capacités imposées, preuves de régression, composition directe `WASIp2`-to-`WASIp2` et retour en arrière par hachage.
- Les systèmes complexes s’assemblent à partir de petites parties vérifiées, de sorte que le contexte actif reste plat à mesure que les systèmes grandissent.
- L’arbre d’état copy-on-write rembobine l’état du monde et la mémoire du modèle simultanément.
- Le retour du matériel et des pixels permet au modèle de vérifier son propre travail par rapport à la réalité, et les outils terminés s’exécutent de façon autonome sans le modèle.

**Inconvénients**

- Le raisonnement local dépend de votre RAM et VRAM.
- Le parallélisme tensoriel multi-GPU et les noyaux CUDA `K=2 MTP` ciblent les GPU NVIDIA `sm_80` à `sm_120`.
- `--vulkan` exécute des modèles quantifiés denses et MoE `Qwen4` sur Vulkan 1.0+ et MoltenVK.
- Les outils sont des composants `WASIp2` purs plutôt que des enveloppes autour d’applications GUI de bureau mutables ou de scripts shell ambiants.
- Les liaisons directes au bus matériel `/dev` (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) nécessitent Linux.

## Langues

Le CLI, la session interactive, l’index UI en boucle et le README sont disponibles en 12 langues : anglais, chinois (simplifié), espagnol, hindi, arabe (avec mise en page RTL), portugais, bengali, russe, japonais, coréen, français et allemand. Askel suit `ASKEL_LANG` / `LC_ALL` / `LANG` par défaut, ou accepte `--lang <code>` en ligne de commande et `/lang <code>` dans une session.

Pour améliorer une formulation ou ajouter une nouvelle langue sans compilation Rust locale, ouvrez la [page de traduction](../translate.html) ; les modifications sont directement transférées à l’éditeur de pull-request de GitHub. Voir [Langues et traduction](../i18n.md) pour les détails.

## Preuves, confiance et licence

- **Ce que vérifient les preuves d’outil :** chaque outil enregistré possède des cas de régression d’entrée/sortie déterministes, des lois de propriété `QuickCheck` optionnelles (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) avec réduction d’exemple contre-exemple, vérification d’import WASI statique `0`-net/`0`-FS, carburant limité, et signatures post-quantique NIST FIPS 204 `ML-DSA-65`. Ces garde-fous détectent régressions, panics et fuites de capacités plutôt que de prouver une équivalence formelle complète.
- **Confiance de la cartouche :** `askel unpack <file.ask>` vérifie l’intégrité `ML-DSA-65` + SHA-256, rejette les clés externes inconnues par défaut (`UntrustedAuthor`; utilisez `--trust-pubkey <64hex>`), rejoue chaque test embarqué avec `hw_bus = None`, et ne jamais accorde d’accès matériel ambiant. L’accès matériel reste explicite à l’exécution.
- **Frontière de licence :** le runtime hôte Askel est sous `AGPL-3.0-or-later`. Les outils `.wasm` indépendants et les cartouches `.ask` que vous créez et échangez via les interfaces standard `WASIp2` / stdio portent la licence que vous choisissez.

Copyright (C) 2026 GlassOnTin. Lire [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [AGENTS.md](../../AGENTS.md), [verification V1-V65](../../forge/verification/), [NOTICE](../../NOTICE) et [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
