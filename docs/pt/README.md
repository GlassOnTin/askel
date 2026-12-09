# Askel

**Já tem um LLM?** O Askel transforma um prompt numa pequena ferramenta [WASIp2](https://wasi.dev/) que pode testar, reutilizar e executar com limites de recursos e permissões explícitas de hardware. Pode compor ferramentas, guardá-las como cartuchos [`.ask`](../examples/02-web-studio-and-cartridges.md) assinados e reverter alterações tanto no espaço de trabalho como no estado do modelo. Assim, obtém artefactos funcionais que continuam a ser úteis depois de a conversa terminar.

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="../zh/README.md">简体中文</a> · <a href="../es/README.md">Español</a> · <a href="../fr/README.md">Français</a> · <a href="../de/README.md">Deutsch</a> · <b>Português</b> · <a href="../ru/README.md">Русский</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../ar/README.md">العربية</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](../../assets/askel-hero.webp)

> **Passos registrados acima (clique em qualquer passo para reproduzir):**
>
> 1. **[Prompt do dia a dia](../examples/01-everyday-prompts.md)** em `$ askel`: resumindo despesas diárias de café (`4.50, 3.80, 5.20, 4.10, 4.90` -> `22.50` total, `4.50`/dia), desenhando um gradiente de céu ao pôr-do-sol que o Askel renderiza e verifica visualmente (`sunset_gradient`, `-1645` tokens rascunho dobrados), e construindo um filtro de média móvel reutilizável para leituras ruidosas de sensores (`smooth_filter`).
> 2. **[Estúdio de navegador e cartucho `.ask`](../examples/02-web-studio-and-cartridges.md)**: escalando de pequenas ferramentas para uma UI web auto-hospedada (`askel ui --root askel_ui`, `0` HTML host) e um cartucho `.ask` assinado.
> 3. **[Cadeia de sinal RF e áudio ao vivo](../examples/03-rf-signal-chain.md)**: `askel_ui` v1 em `127.0.0.1`, trocando `660 Hz` para `1378.1 Hz` (`BIN 32`) e percorrendo a árvore de chamadas verificada.
> 4. **[Estilingue orbital e primitivas compartilhadas](../examples/04-orbital-slingshot-reuse.md)**: estúdio v2 aprimorado adicionando um estilingue gravitacional de dois corpos RK4 (`WIDE` para `CLOSE` flyby) que compartilha blocos verificados (`SHARED ×2`, `SHARED ×3` em âmbar) com a cadeia de sinal.
> 5. **[Estúdios multi-modelo](../examples/05-multi-model-studios.md)**: dois outros modelos (`DeepSeek-V4.1` e `GLM-5.3`) forjando independentemente seus próprios estúdios web `WASIp2`.

*Askel* vem do nórdico antigo *Áskell*, raiz de *Haskell*, e do finlandês *askel*, que significa passo.

Askel começa próximo ao nível de hardware: um modelo local, uma árvore de memória copy-on-write, um barramento de hardware bruto e uma sandbox WebAssembly. Você descreve o que quer. O modelo escreve pequenas ferramentas WebAssembly, as testa e as compõe em sistemas funcionais.

Nenhum conhecimento de programação é necessário. Engenharia profunda permanece disponível quando você precisar.

O modelo é a interface. Ferramentas verificadas são o produto.

## Escalando para engenharia complexa

Grandes bases de código falham quando um modelo precisa manter milhares de linhas mutáveis no contexto simultaneamente. Askel se comporta como uma linguagem de programação funcional para um modelo de linguagem.

Cada ferramenta é uma pequena função sem estado e verificada: um codec de pacotes, um FFT, um resolvedor FEM, um analisador, um renderizador, um controlador de instrumento.

Ferramentas são endereçadas por conteúdo com assinaturas de porta compactas `in -> out`. Use `askel tool find` para inspecioná-las e `pipe` para compô-las. Testes de regressão e propriedades QuickCheck rejeitam atualizações que quebrem testes anteriores ou leis algébricas. Qualquer versão pode ser revertida pelo hash.

Uma vez verificadas, as internas da ferramenta deixam o contexto ativo. O modelo lembra a interface compacta e o inventário de ferramentas, então compõe camadas superiores a partir de partes confiáveis sem aumentar a desordem do prompt.

Desenhos concorrentes rodam em ramos de estado copy-on-write. Ramos mortos descartam tanto seu estado quanto a memória do modelo sobre eles de forma limpa. Ramos sobreviventes carregam suas provas adiante.

Respostas de hardware e pixels de tela renderizados retornam à atenção do modelo para que ele possa checar e corrigir sua própria saída. Ferramentas finalizadas podem ser importadas, executadas de forma independente sem o modelo carregado, empacotadas em cartuchos assinados de arquivo único `.ask`, ou conectadas como pipes de entrada e saída ao vivo, como voz e áudio.

É assim que um pedido em linguagem natural cresce para um driver de dispositivo, uma simulação física, uma cadeia de sinal ou uma pilha completa de instrumentos. Pequenas provas, compostas.

## Na prática

Sessão interativa em uma única GPU:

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

Ferramenta CLI autônoma forjando, verificação estática de tipos de seta e assinatura de cartucho `.ask`:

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

Execute `askel tool forge --help` para a referência DSL zero-`rustc` embutida `fn:`, `stream:`, `pipe:`, `shader:`, `html:` e `svg:`. Execute `askel tool sdk` para as APIs convidadas Rust `WASIp2` (`askel_blobs`, `askel_tools`, `askel_hw`) e comandos `CAS`.

Se uma ferramenta expõe uma UI, execute-a com:

```sh
askel ui --root <tool>
```

## Por que WebAssembly

`WASIp2` é o contrato que permite que ferramentas funcionais operem em hardware real.

**Pureza imposta.** Ferramentas não têm memória, sistema de arquivos, rede ou acesso a hardware ambientais. Uma chamada recebe apenas as capacidades explicitamente passadas, como `askel:hw/bus` para I/O bruto ou `askel:blobs/cas` para tabelas de pesos somente leitura. Ferramentas se comportam como funções puras e não podem poluir o estado do host entre reversões.

**Limites determinísticos.** Código máquina Write-xor-execute roda com limites rígidos de combustível e memória. Código ruim gera trap em milissegundos como feedback estruturado ao invés de travar a máquina.

**Composição em microssegundos.** Ferramentas verificadas chamam-se diretamente via `askel:tools/compose` sem roteamento de dados intermediários através da geração de tokens. Ferramentas puras usam memoização automática `(epoch, sha256, input)`.

**Portabilidade bare-metal.** O mesmo binário `.wasm` roda hoje sob um supervisor Linux leve e amanhã em um kernel bare-metal.

## Plataformas e hardware

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **Plataformas:** Linux nativo `x86_64` e `aarch64` (incluindo Raspberry Pi 5 `askel.target`), macOS `aarch64` (Apple Silicon) e Windows `x86_64` (`WASIp2` sandbox, compiladores zero-`rustc`, cartuchos assinados `.ask` e UI web de loopback).
- **Alvos de computação:** Tensor-paralelo CUDA multi-GPU (`sm_80` a `sm_120`, `K=2 MTP`), Vulkan 1.0+ quantizado de GPU única e MoltenVK, CPU multithread (`AVX-512` e ARM64 `NEON`/`SDOT`), NPU PCIe `Hailo-10H` (`hw:hailo`), Blackwell `QMDV05_00` / `0xCAB5` CoW (evidência PVH/KVM) e membros `tryboot` do Raspberry Pi 5. **Experimental:** `#![no_std]` `x86_64` UEFI (`ASKEL.EFI`) é testado apenas sob QEMU/OVMF; a inicialização em placa-mãe física e a execução em GPU EFI física não são verificadas ([baremetal-gates.md](../baremetal-gates.md), [desenvolvimento e gravação de EFI](../../CONTRIBUTING.md#efi-development-and-recording)).
- **E/S e silício (`askel:hw/bus`):** Dispositivo Linux com capacidade limitada, display, câmera e barramentos de usuário humano (`USB`, `SCSI SG_IO`, `HID`, `serial`, `I2C`, `SPI`, `GPIO`, `ALSA/PipeWire PCM`, `/dev/fb0` + `evdev` toque, câmera CSI `PiSP` + `hw:hailo`, `hw:tty`, `hw:gui`), além de reprodução determinística zero-`/dev` `.hwjsonl` em Linux, macOS e Windows.

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](../../assets/askel-pi5-hailo-hero.webp)

> **Gravado no Raspberry Pi 5 (`askel.target`, `363 MiB` RAM do SO):** `Qwen3-1.7B` local em Cortex-A76 `SDOT` forja e compõe uma câmera CSI `IMX708` `WASIp2` + `Hailo-10H` (`40 TOPS`) classificador `resnet_v1_50` a partir de um prompt em inglês simples, classificando 4 cenas de câmera ao vivo em `5.88-6.01 ms` por quadro enquanto dirige um HUD nativo `720×1280` `/dev/fb0` na Touch Display 2.

## Instalação

Linux (`x86_64` e `aarch64`), macOS (`aarch64` Apple Silicon) e Windows (`x86_64`), a partir do código-fonte:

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

Tags `v*` nas Releases do GitHub publicam arquivos pré-compilados e `SHA256SUMS.txt` para Linux (`x86_64`, `aarch64`), macOS (`aarch64`) e Windows (`x86_64` `.zip`; verifique com `Get-FileHash -Algorithm SHA256` contra `SHA256SUMS.txt`). `install.sh` verifica os resumos SHA-256 antes da extração (`--version v0.1.0` fixa uma tag exata), e `./host/package-release.sh` empacota tarballs offline sem exigir `rustc` nos hosts de destino. Os arquivos Linux incluem `askel-host`; o arquivo Linux `x86_64` também contém `ASKEL.EFI`. A instalação copia esses arquivos sem preparar uma ESP nem reiniciar. O EFI continua experimental e testado apenas sob QEMU/OVMF.

Askel entrega uma Orquestra Starter `WASIp2` com 9 ferramentas e compila componentes `.wasm` `fn:`, `pipe:`, `stream:`, `shader:`, `html:` e `svg:` in-process com `0` `rustc`. O `rustc` host `wasm32-wasip2` só é necessário para ferramentas Rust `.wasm` no estilo crate customizado.

## Prós e contras vs. um SO convencional + agente

Um SO convencional oferece a um agente milhares de aplicativos pré-instalados, drivers, arquivos mutáveis e permissões completas de shell. Askel começa quase vazio no nível de hardware e constrói ferramentas WebAssembly puras conforme necessário.

**Prós**

- Ferramentas puras, endereçadas por conteúdo, com capacidades impostas, provas de regressão, composição direta `WASIp2`-para-`WASIp2` e reversão por hash.
- Sistemas complexos se montam a partir de pequenas partes verificadas, mantendo o contexto ativo plano à medida que os sistemas crescem.
- Árvore de estado copy-on-write reverte o estado mundial e a memória do modelo simultaneamente.
- Feedback de hardware e pixels permite que o modelo verifique seu próprio trabalho contra a realidade; ferramentas finalizadas rodam de forma independente; concessões explícitas ao usuário (`--allow-tty` / `hw:tty` e `--allow-gui` / `hw:gui`) permitem que ferramentas `WASIp2` controlem terminais Linux e UIs de desktop como um usuário humano.

**Contras**

- Raciocínio local escala com sua RAM e VRAM.
- Paralelismo tensorial multi-GPU e kernels CUDA-graph `K=2 MTP` visam NVIDIA `sm_80` a `sm_120`.
- `--vulkan` executa modelos densos quantizados e MoE `Qwen4` em Vulkan 1.0+ e MoltenVK em GPU única.
- Ferramentas não têm acesso ao shell ou desktop do host a menos que você conceda explicitamente `hw:tty` (`--allow-tty`) ou `hw:gui` (`--allow-gui`).
- Ligações diretas ao barramento de hardware `/dev` (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) e barramentos de usuário humano (`hw:tty`, `hw:gui`) exigem Linux.

## Linguagens

A CLI, sessão interativa, índice de UI de loopback e o README estão disponíveis em 12 idiomas: Inglês, Chinês (Simplificado), Espanhol, Hindi, Árabe (com layout RTL), Português, Bengali, Russo, Japonês, Coreano, Francês e Alemão. Askel segue `ASKEL_LANG` / `LC_ALL` / `LANG` por padrão, ou aceita `--lang <code>` na CLI e `/lang <code>` dentro de uma sessão.

Para melhorar uma frase ou iniciar um novo idioma sem compilação Rust local, abra a [página de tradução](../translate.html); edições são enviadas diretamente ao editor de pull-request do GitHub. Veja [Languages and translation](../i18n.md) para detalhes.

## Provas, confiança e licença

- **O que as provas de ferramenta verificam:** Cada ferramenta registrada contém casos de regressão determinísticos de entrada/saída, leis opcionais de propriedade QuickCheck (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) com redução de contra-exemplos, verificação estática de importação WASI `0`-net/`0`-FS, combustível limitado e assinaturas pós-quânticas NIST FIPS 204 `ML-DSA-65`. Esses filtros capturam regressões, panics e vazamentos de capacidade ao invés de provar equivalência formal completa.
- **Confiança no cartucho:** `askel unpack <file.ask>` verifica integridade `ML-DSA-65` + SHA-256, rejeita chaves externas desconhecidas por padrão (`UntrustedAuthor`; use `--trust-pubkey <64hex>`), reproduz todos os testes incluídos com `hw_bus = None` e nunca concede acesso ambientado ao hardware. O acesso ao hardware permanece explícito em tempo de execução.
- **Limite de licença:** O runtime host Askel é `AGPL-3.0-or-later`. Ferramentas `.wasm` independentes e cartuchos `.ask` que você cria e troca via interfaces padrão `WASIp2` / stdio carregam a licença que você escolher.

Copyright (C) 2026 GlassOnTin. Leia [VISION.md](../../VISION.md), [SECURITY.md](../../SECURITY.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md), [verification V1-V68](../../forge/verification/), [NOTICE](../../NOTICE) e [LICENSE](../../LICENSE) (AGPL-3.0-or-later).
