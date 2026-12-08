#!/bin/bash

# Base mount point of your USB drive
USB_MOUNT="/media/madhekar/ZMEDIA-META"
TARGET_ROOT="/mnt/zmdata/home-media-app/data/app-data/static-metadata"

# 1. Safety Check: Verify the USB drive is actually mounted
if ! mountpoint -q "$USB_MOUNT"; then
    echo "Error: USB drive is not mounted at $USB_MOUNT. Exiting."
    exit 1
fi

# 2. Define Source -> Destination pairs. "/mnt/zmedia/home-media-app/data/app-data/static-metadata/faces/"
# Format: ["Source Path"]="Destination Path on USB"
'''
    ["$SRC_ROOT/faces/"]="$USB_MOUNT/zmedia/static-metadata/faces/"
    ["$SRC_ROOT/filter/"]="$USB_MOUNT/zmedia/static-metadata/filter/"
    ["$SRC_ROOT/locations/default/"]="$USB_MOUNT/zmedia/static-metadata/locations/default/"
'''
declare -A SYNC_PAIRS=(
    ["$$USB_MOUNT/zmedia/static-metadata/faces/"]="$TARGET_ROOT/faces/"
    ["$USB_MOUNT/zmedia/static-metadata/filter/"]="$TARGET_ROOT/faces/"
    ["$$USB_MOUNT/zmedia/static-metadata/locations/default/]="$TARGET_ROOT/locations/default/"
)

# 3. Rsync options
# -a: archive mode (preserves permissions, timestamps, etc.)
# -v: verbose
# --delete: delete files in dest that no longer exist in source (optional)
# --modify-window=1: helpful if USB is formatted as FAT32/exFAT
RSYNC_OPTS=(-av --delete --modify-window=1)

# 4. Loop through and sync each pair
for SRC in "${!SYNC_PAIRS[@]}"; do
    DEST="${SYNC_PAIRS[$SRC]}"
    
    # Ensure destination directory exists
    mkdir -p "$DEST"
    
    echo "Syncing $SRC -> $DEST"
    rsync "${RSYNC_OPTS[@]}" "$SRC" "$DEST"
done

echo "All syncs completed."