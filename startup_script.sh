#!/bin/bash
set -euxo pipefail

# List all NVMe disks except nvme0n1 (root)
disks=$(lsblk -nd -o NAME | grep -E '^nvme[0-9]+n1$' | grep -v '^nvme0n1$' || true)

if [[ -z "$disks" ]]; then
    echo "No NVMe disks found."
    exit 0
fi

# Install mdadm if not present
if ! command -v mdadm &>/dev/null; then
    apt-get update && apt-get install -y mdadm
fi

# Create RAID-0 array
raid_devices=()
for disk in $disks; do
    device="/dev/$disk"
    # Wipe existing filesystem signatures
    wipefs -a "$device"
    raid_devices+=("$device")
done

RAID_DEV="/dev/md0"
mdadm --create "$RAID_DEV" --level=0 --raid-devices=${#raid_devices[@]} ${raid_devices[@]} --force

# Save mdadm config
mdadm --detail --scan >> /etc/mdadm/mdadm.conf

# Format the RAID array
mkfs.ext4 "$RAID_DEV"

# Create and mount the RAID array
MOUNT_POINT="/local-ssd"
mkdir -p "$MOUNT_POINT"
mount "$RAID_DEV" "$MOUNT_POINT"
chmod a+w "$MOUNT_POINT"

# Add to fstab if not already present
if ! grep -q "$RAID_DEV" /etc/fstab; then
    echo "$RAID_DEV $MOUNT_POINT ext4 defaults,nofail,discard 0 2" >> /etc/fstab
fi
