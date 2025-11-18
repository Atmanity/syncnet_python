#!/bin/bash

# Usage: create_flex_vms.sh --region=<region> --zone=<zone> --machine_type=<machine_type> [other gcloud flags]

set -euo pipefail

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --region=*)
            REGION="${1#*=}"
            shift
            ;;
        --zone=*)
            ZONE="${1#*=}"
            shift
            ;;
        --machine_type=*)
            MACHINE_TYPE="${1#*=}"
            shift
            ;;
        *)
            EXTRA_ARGS+=" $1"
            shift
            ;;
    esac
done

if [[ -z "$REGION" || -z "$ZONE" || -z "$MACHINE_TYPE" ]]; then
    echo "Error: --region, --zone, and --machine_type are required."
    exit 1
fi

gcloud config set compute/region "$REGION"
gcloud config set compute/zone "$ZONE"

USER_NAME=$(whoami)
VM_NAME="a2a-flex-start-vm-$USER_NAME"

# Create SSH key if not exists
SSH_KEY="$HOME/.ssh/a2a_flex_vm_key_$USER_NAME"
if [[ ! -f "$SSH_KEY" ]]; then
    ssh-keygen -t rsa -b 4096 -f "$SSH_KEY" -N ""
fi

# Create VM
gcloud compute instances create "$VM_NAME" \
    --machine-type="$MACHINE_TYPE" \
    --image-family=common-cu128-ubuntu-2204-nvidia-570 \
    --image-project=deeplearning-platform-release \
    --discard-local-ssds-at-termination-timestamp=true \
    --zone="$ZONE" \
    --request-valid-for-duration=10m \
    --provisioning-model=FLEX_START \
    --instance-termination-action=STOP \
    --max-run-duration=3d \
    --maintenance-policy=TERMINATE \
    --reservation-affinity=none \
    --metadata enable-oslogin=TRUE \
    --metadata-from-file startup-script=startup_script.sh


# Add SSH key to VM and extract username
OSLOGIN_OUTPUT=$(gcloud compute os-login ssh-keys add --key-file="$SSH_KEY.pub")
VM_OSLOGIN_USER=$(echo "$OSLOGIN_OUTPUT" | grep 'username:' | awk '{print $2}')
if [[ -z "$VM_OSLOGIN_USER" ]]; then
    echo "Failed to extract VM OS Login username."
    exit 1
fi

# Get VM external IP
VM_IP=$(gcloud compute instances describe "$VM_NAME" --zone="$ZONE" --format='get(networkInterfaces[0].accessConfigs[0].natIP)')

# Remove old host key from known_hosts
KNOWN_HOSTS="$HOME/.ssh/known_hosts"
if [[ -f "$KNOWN_HOSTS" ]]; then
    ssh-keygen -R "$VM_IP" -f "$KNOWN_HOSTS" || true
fi

sleep 30  # Wait a bit for the ssh service to be fully ready
ssh-keyscan -H "$VM_IP" 2>/dev/null | grep -v '^#' >> "$KNOWN_HOSTS" || true

# Update SSH config
SSH_CONFIG="$HOME/.ssh/config"
# Remove any existing entry for this VM
if grep -q "^Host $VM_NAME" "$SSH_CONFIG" 2>/dev/null; then
    # Remove the block for this host
    TMP_CONFIG=$(mktemp)
    awk -v host="$VM_NAME" '
        BEGIN {skip=0}
        /^Host / {
            if ($2 == host) {skip=1} else {skip=0}
        }
        {if (!skip) print $0}
    ' "$SSH_CONFIG" > "$TMP_CONFIG"
    mv "$TMP_CONFIG" "$SSH_CONFIG"
fi
# Add (or re-add) the entry
echo -e "\nHost $VM_NAME\n    HostName $VM_IP\n    User $VM_OSLOGIN_USER\n    IdentityFile $SSH_KEY\n    IdentitiesOnly yes\n" >> "$SSH_CONFIG"
echo "Updated SSH config for $VM_NAME ($VM_IP) using $SSH_KEY and user $VM_OSLOGIN_USER."

echo "To connect: ssh $VM_NAME"
