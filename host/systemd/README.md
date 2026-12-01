# Horizon 0 Tenancy Mask Templates (`Plane C` = `01:00.0`, `19:00.0`)

These templates are **not installed automatically**. They pin CUDA device ordering to PCI bus ID (`0` = `0000:01:00.0`, `1` = `0000:19:00.0`, `2` = `0000:49:00.0`) and hide `0000:49:00.0` (`GPU 2`) so host daemons leave `0 MiB` on the Crucible GPU.

## Installing When Ready to Drain `0000:49:00.0`

1. Install the `fieldsmith-mcp` drop-in:
   ```bash
   mkdir -p ~/.config/systemd/user/fieldsmith-mcp.service.d
   cp host/systemd/fieldsmith-mcp.service.d/10-crucible-mask.conf \
      ~/.config/systemd/user/fieldsmith-mcp.service.d/
   systemctl --user daemon-reload
   systemctl --user restart fieldsmith-mcp.service
   ```
2. Restart `radio-translator` with the same mask (either via its tmux session or a user unit using `host/systemd/radio-translator.service.d/10-crucible-mask.conf`):
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
     /home/ian/Code/radio-translator/.venv/bin/python tools/translate_daemon.py \
     --port 8770 --enhance isolate --enhance-device cuda --audio-out --tts --lang-window 5
   ```
3. Drain `llama-qwen.service` off `0000:49:00.0` (either stop it for the FLR gate or switch to a 2-GPU Plane C serving layout with `10-crucible-mask.conf`):
   ```bash
   systemctl --user stop llama-qwen.service
   ```
4. Confirm `0000:49:00.0` holds zero tenants before running the live 20-cycle FLR gate:
   ```bash
   ./target/release/crucible-host audit
   sudo ./target/release/crucible-host flr-gate --bdf 0000:49:00.0 --rebar-gib 32 --cycles 20
   ```
