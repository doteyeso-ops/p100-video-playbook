#!/usr/bin/env bash
# Migrate the P100 video working set to a new SSD, using symlinks so ComfyUI and the
# p100 harness keep working unchanged.
#
#   ./ssd-migrate.sh /dev/sdX            # dry run: shows what would happen
#   ./ssd-migrate.sh /dev/sdX --commit   # actually format, copy, symlink, swap
#
# Assumes the P100 is REMOVED while this runs (the fan's power feeds the SSD), so nothing
# here touches the GPU. Safe to re-run: every step checks before acting.
set -euo pipefail

DEV="${1:?usage: $0 /dev/sdX [--commit]}"
COMMIT=0; [ "${2:-}" = "--commit" ] && COMMIT=1
MNT=/mnt/p100ssd
LABEL=p100ssd

# Video working set: the only models LTX-2.5 actually needs. ~41 GB.
ITEMS=(
  "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
  "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16-Q4_K_M.gguf"
  "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
  "vae/ltx-2.5-audio-vae-bf16.safetensors"
  "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
)
MODELS=/home/user/ComfyUI/models
SWAPFILE=$MNT/swap.img
SWAPSIZE=32G

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
run() { if [ $COMMIT -eq 1 ]; then "$@"; else echo "  [dry-run] $*"; fi; }

say "target device"
lsblk -o NAME,SIZE,ROTA,MODEL,MOUNTPOINT "$DEV" 2>/dev/null || { echo "no such device: $DEV"; exit 1; }
echo "  confirm this is the 250 GB SSD and NOT a drive with data (sda=5400rpm data, sdb=root)"
read -r -p "  type the device name again to continue: " CONFIRM
[ "$CONFIRM" = "$DEV" ] || { echo "aborted"; exit 1; }

if mountpoint -q "$MNT"; then
  say "already mounted at $MNT, skipping format"
else
  say "format $DEV as ext4, label $LABEL (DESTROYS it)"
  run mkfs.ext4 -F -L "$LABEL" "$DEV"
  run mkdir -p "$MNT"
  run mount "$DEV" "$MNT"
fi
run mkdir -p "$MNT/models"

say "copy the video working set (rsync, resumable)"
for it in "${ITEMS[@]}"; do
  src="$MODELS/$it"
  [ -e "$src" ] || { echo "  missing, skipped: $it"; continue; }
  sz=$(du -h --apparent-size "$src" | cut -f1)
  echo "  $sz  $it"
  run mkdir -p "$(dirname "$MNT/models/$it")"
  run rsync -a --info=progress2 "$src" "$MNT/models/$it"
done

say "verify sizes before replacing anything with a symlink"
for it in "${ITEMS[@]}"; do
  src="$MODELS/$it"; dst="$MNT/models/$it"
  [ -e "$src" ] && [ -e "$dst" ] || continue
  a=$(stat -c%s "$src"); b=$(stat -c%s "$dst")
  if [ "$a" = "$b" ]; then echo "  OK  $it ($a bytes)"; else echo "  SIZE MISMATCH $it ($a vs $b) - will not link"; fi
done

say "replace with symlinks (only where size matches)"
for it in "${ITEMS[@]}"; do
  src="$MODELS/$it"; dst="$MNT/models/$it"
  [ -e "$src" ] && [ -e "$dst" ] || continue
  [ "$(stat -c%s "$src")" = "$(stat -c%s "$dst")" ] || continue
  run mv "$src" "$src.moved-to-ssd"
  run ln -s "$dst" "$src"
done

say "swap: $SWAPSIZE on the SSD, retire the mechanical swap"
if [ $COMMIT -eq 1 ]; then
  [ -f "$SWAPFILE" ] || fallocate -l "$SWAPSIZE" "$SWAPFILE"
  chmod 600 "$SWAPFILE"
  mkswap "$SWAPFILE" >/dev/null 2>&1 || true
  swapon "$SWAPFILE" 2>/dev/null || true
  swapoff /mnt/p100-data/swap2.img 2>/dev/null || true
  swapoff /swap.img 2>/dev/null || true
  swapon --show
else
  echo "  [dry-run] create+enable $SWAPFILE, swapoff mechanical files"
fi

say "fstab (survives reboot)"
if [ $COMMIT -eq 1 ]; then
  grep -q "$LABEL" /etc/fstab || echo "LABEL=$LABEL $MNT ext4 defaults,noatime 0 2" >> /etc/fstab
  grep -q "$SWAPFILE" /etc/fstab || echo "$SWAPFILE none swap sw 0 0" >> /etc/fstab
  grep -vE "swap2.img|^/swap.img" /etc/fstab > /tmp/fstab.new && mv /tmp/fstab.new /etc/fstab
  cat /etc/fstab | grep -E "p100ssd|swap"
fi

say "done. reboot, then reinstall the P100 and its fan."
cat <<'EOF'

After reboot, verify:
  df -h /mnt/p100ssd
  ls -l /home/user/ComfyUI/models/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
  swapon --show
  sudo systemctl start comfyui
  curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8188/system_stats

Expect: first render after this should load the 25 GB encoder and 12 GB transformer
from SSD at roughly 400-500 MB/s instead of ~24 MB/s effective on the mechanical drive.
EOF
