#!/bin/bash
set -euo pipefail

MOUNT_POINT="/media/madhekar/ZMEDIA-META"
SOURCE_DIR="/mnt/zmedia/home-media-app/data/app-data/static-metadata/faces/"
DEST_DIR="${MOUNT_POINT}/zmedia/static-metadata/faces/"
LOG_FILE="/home/madhekar/rsync_usb.log"

# 1. Verify the USB drive is actually mounted
if ! mountpoint -q "$MOUNT_POINT"; then
    echo "$(date): Error - USB drive not mounted at $MOUNT_POINT" | tee -a "$LOG_FILE"
    exit 1
fi

# 2. Ensure destination directory exists
mkdir -p "$DEST_DIR"

# 3. Run rsync
# -a: archive mode (recursive, preserves symlinks, permissions, timestamps)
# -v: verbose | -h: human-readable sizes | --delete: remove deleted source files from USB
rsync -avh --delete \
    --exclude='.Trash-*' \
    --exclude='.cache/' \
    "$SOURCE_DIR" "$DEST_DIR" | tee -a "$LOG_FILE"

echo "$(date): Sync completed successfully." | tee -a "$LOG_FILE"
