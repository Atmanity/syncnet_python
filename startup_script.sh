#!/bin/bash
set -euxo pipefail

# List all NVMe disks except nvme0n1 (root)
disks=$(lsblk -nd -o NAME | grep -E '^nvme[0-9]+n1$' | grep -v '^nvme0n1$' || true)

i=1
for disk in $disks; do
    mount_point="/local-ssd-$i"
    device="/dev/$disk"

    # Create mount point
    mkdir -p "$mount_point"

    # Check if already formatted (has ext4 or xfs)
    if ! blkid "$device" >/dev/null 2>&1; then
        echo "Formatting $device..."
        mkfs.ext4 -F "$device"
    else
        echo "$device already formatted, skipping mkfs"
    fi

    # Mount the disk if not already mounted
    if ! mount | grep -q "$device"; then
        echo "Mounting $device at $mount_point"
        mount "$device" "$mount_point"
        chmod a+w "$mount_point"
    else
        echo "$device already mounted, skipping"
    fi

    # Add to fstab if not already present
    if ! grep -q "$device" /etc/fstab; then
        echo "$device $mount_point ext4 defaults 0 2" >> /etc/fstab
    fi

    i=$((i + 1))
done
