# How to Train on Google Cloud Platform (GCP) with SkyPilot

## Getting Started
### Requirements
(Start from step 3 if the environment is already set up and packages are installed.)

#### 1. Create Conda Environment
```bash
conda create -y -n sky python=3.11.13
conda activate sky
```

#### 2. Install Required Packages for GCP and SkyPilot
```bash
# Use the provided env script
pip install -r requirements_GCP_SkyPilot.txt

# Or install manually
pip install "skypilot[gcp]"
conda install -c conda-forge google-cloud-sdk
```

#### 3. Log in to GCP
Run the commands below and follow the instructions in the terminal.
```bash
gcloud init
gcloud auth application-default login
```

#### 4. Verify GCP Availability
```bash
sky check gcp

# Success Message
🎉 Enabled infra 🎉
  GCP [compute, storage]

# Failure Message
🎉 Enabled infra 🎉
  No infra to check/enabled.
```

<details><summary>GCP Activation Issues & Solutions</summary>

After running `sky check`, SkyPilot lists all infrastructures, their status (enabled or disabled), reasons if disabled, and instructions for fixing them. Check the status for GCP and follow the suggested steps.  
If GCP is still disabled, try the solutions below.

### Special Issues
**Issue 1: GCP remains disabled after running `gcloud auth application-default login`**  
**Solution:**
1. Clear all authentication
```bash
gcloud auth revoke --all
gcloud auth application-default revoke
rm -f ~/.config/gcloud/application_default_credentials.json
```

2. Set everything up again
```bash
gcloud auth login --account=<YOUR_GMAIL_ACCOUNT>
gcloud auth application-default login --account=<YOUR_GMAIL_ACCOUNT>
```

3. Quick test (should succeed or show that the API is already enabled)
```bash
gcloud services enable compute.googleapis.com
gcloud services enable storage.googleapis.com
sky check gcp
```

</details>

#### 5. (Optional) Install kubectl, socat, kubernetes
If you want to use Flex-start VM, you need these packages.
##### 5.1 Install kubectl
```bash
curl -LO https://dl.k8s.io/release/v1.34.0/bin/linux/amd64/kubectl
curl -LO "https://dl.k8s.io/release/v1.34.0/bin/linux/amd64/kubectl.sha256"
echo "$(cat kubectl.sha256)  kubectl" | sha256sum --check
# Should see kubectl: OK
chmod +x kubectl
mkdir -p ~/.local/bin
mv ./kubectl ~/.local/bin/kubectl

# Test if installed successfully
kubectl version --client
```

##### 5.2 Install socat
```bash
sudo apt install socat
```

##### 5.3 Install kubernetes
```bash
pip install "skypilot[kubernetes]"
```


### Preparing Data

1. Go to [Google Cloud Storage](https://console.cloud.google.com/storage/browser?project=papago-301907&prefix=&forceOnBucketsSortingFiltering=true&bucketType=live) and log in with your Gmail account.

2. Create three buckets: one for data, one for pre-trained checkpoints, and one for training outputs.
    After creating them, you can verify by checking on the webpage or running
    ```bash
    gcloud storage buckets describe gs://<BUCKET_NAME>
    ```  
    Tip: Create the buckets in the same region as your VMs to avoid cross-region egress fees and latency.

3. Upload data to a bucket
```bash
# Upload a single file
gsutil cp <PATH_TO_LOCAL_FILE> gs://<BUCKET_NAME>

# Upload a folder
gsutil -m cp -r <PATH_TO_LOCAL_FOLDER> gs://<BUCKET_NAME>
```

4. List files and folders in a bucket
```bash
gsutil ls gs://<BUCKET_NAME>
```

5. Download files and folders from a bucket
```bash
# Download a single file
gsutil cp gs://<BUCKET_NAME>/<PATH_TO_FILE> <LOCAL_PATH>

# Download a folder
mkdir -p <PATH_TO_LOCAL_FOLDER>
gsutil -m rsync -r gs://<BUCKET_NAME>/<PATH_TO_FOLDER> <PATH_TO_LOCAL_FOLDER>
```

**Note:** Storage costs about $0.023/GB per month. See [pricing details](https://cloud.google.com/storage/pricing#regions) for more information.

### Preparing SkyPilot Files
#### Modify `sky_manage.yaml`
Edit all sections marked with `(editable)`. You can check available GPU zones from this [link](https://cloud.google.com/compute/docs/gpus/gpu-regions-zones).

#### Modify `.skyignore`
Exclude files or folders you don’t want uploaded to GCP (similar to `.gitignore`).
It’s recommended to exclude datasets to avoid long sync times—store them in GCP buckets instead and copy them into the VM later.


## Training
### (Optional) Log in to Weights & Biases
```bash
export WANDB_API_KEY=<YOUR_WANDB_API_KEY>
```

### Start Training
```bash
# Launch a new cluster (reuses an existing one if the name matches)
sky launch -c <CLUSTER_NAME> -y sky_manage.yaml --secret WANDB_API_KEY

# Submit a job to an existing cluster
sky exec <AN_EXISTING_CLUSTER_NAME> sky_manage.yaml
```
Additional flags:
- `-d`: run the process in the backgroud.
- `--retry-until-up`: keep requesting GPUs until successful

**Note:** `sky launch` vs `sky exec`
- `sky launch` provisions or reuses a cluster and runs your task. It performs full lifecycle steps: provisioning (if needed) → runtime setup → syncing file mounts/workdir → running `run:`.  
Re-running sky launch on an existing cluster also applies YAML changes (e.g., ports, `setup:`, mounts).
- `sky exec` submits a job to an already-running cluster and skips provisioning, setup, and file-mount syncing. Faster for iteration, but changes outside `run:` (e.g., dependencies in `setup:`) won’t take effect—you’ll need `sky launch` to refresh the cluster’s environment.

### SkyPilot Basic Commands
- Check overall status
```bash
sky status
```

- SSH into a cluster
```bash
ssh <CLUSTER_NAME>
```

- Show jobs on a cluster (queued/running/finished)
```bash
sky queue <CLUSTER_NAME>
```

- Show last n lines of logs of a job
```bash
sky logs <CLUSTER_NAME> <JOB_ID> --tail <N>
```

- Terminate a job
```bash
sky cancel <CLUSTER_NAME> <JOB_ID>
```

- Stop a cluster
```bash
sky stop <CLUSTER_NAME>
```

- Restart a stopped cluster
```bash
sky start <CLUSTER_NAME>
```

- Terminate a cluster
```bash
sky down <CLUSTER_NAME>
```

**Notes:** `sky stop` vs `sky down`
- `sky stop` stops the VM (cluster) but preserves VM disks. You continue paying for them (excluding the GPUs), and files remain available when you restart.
- `sky down` terminates the VM (cluster) and deletes all attached VM disks, i.e., everything saved only on the VM is lost, but billing for the VM stops completely. Data stored in GCS buckets still exist, which you keep paying for as usual.


### Track Clusters and Jobs with SkyPilot Dashboard
1. Get the dashboard URL
```bash
sky dashboard
# should show something like "Opening dashboard in browser: http://127.0.0.1:46580/dashboard"
```

2. (Optional) If you run SkyPilot on a remote server, you can't access the dashboard with the URL above directly; you need this additional step. Run the command below in your local terminal and leave the terminal open:
```bash
ssh -N -L 46580:127.0.0.1:46580 <USER>@<REMOTE_HOST_OR_IP>
```

3. Open in a browser: `http://127.0.0.1:46580/dashboard`.

---
## Use Flex-start VM

### Create a Flex-start VM
Run `./create_flex_vms.sh`.
- Modify `--request-valid-for-duration` (how long to wait for the computation resource) and `--max-run-duration` (how long the flex-start VM exists) according to your need.  
For example,
```
(sky) (ssh-gcp-flex-start) -> ./create_flex_vms.sh --machine_type=a3-highgpu-1g --region=us-west1 --zone=us-west1-a
Updated property [compute/region].
Updated property [compute/zone].
Created [https://www.googleapis.com/compute/v1/projects/gold-setup-467400-f3/zones/us-west1-a/instances/a2a-flex-start-vm-$USERS].
NAME                       ZONE        MACHINE_TYPE   PREEMPTIBLE  INTERNAL_IP  EXTERNAL_IP   STATUS
a2a-flex-start-vm-$USERS  us-west1-a  a3-highgpu-1g               10.138.0.26  34.11.152.78  RUNNING
# Host 34.11.152.78 found: line 44
# Host 34.11.152.78 found: line 45
# Host 34.11.152.78 found: line 46
/Users/$USERS/.ssh/known_hosts updated.
Original contents retained as /Users/$USERS/.ssh/known_hosts.old
```

This script will
1. Create a Flex-start vm with specefied specs with OS Login
2. Setup Google Profile with ssh key
3. Add created VM host with key in ssh config file

and now you can test the connection to the machine with
```
ssh a2a-flex-start-vm-$USER
```

### Create ssh entry for skypilot
1. `vim ~/.sky/ssh_node_pools.yaml`
2. Add
```
gcp-flex-start:
  hosts:
    - a2a-flex-start-vm-$USERS
```

### Setup VM for skypilot
Run `sky ssh up`, and should see something like
```
(sky) (ssh-gcp-flex-start) -> sky ssh up
Found 1 Node Pool: gcp-flex-start

Setting up Node Pool: gcp-flex-start
├── Checking SSH connection to head node...
├── ✔ SSH connection established to head node a2a-flex-start-vm-$USERS.
├── ✔ SkyPilot runtime successfully deployed on head node a2a-flex-start-vm-$USERS.
├── ✔ SkyPilot runtime is up.
├── ✔ Nvidia GPUs configured successfully.
└── ✔ Node Pool gcp-flex-start deployed successfully.

✓ 🎉 SSH Node Pools set up successfully. Run `sky check ssh` to verify access, `sky launch --infra ssh` to launch a cluster.
```
Check GPU availability
```
sky show-gpus --infra ssh/gcp-flex-start
SSH Node Pool GPUs
SSH Node Pool: gcp-flex-start
GPU   REQUESTABLE_QTY_PER_NODE  UTILIZATION
H100  1                         1 of 1 free
SSH Node Pool per-node GPU availability
NODE_POOL       NODE                       GPU   UTILIZATION
gcp-flex-start  a2a-flex-start-vm-$USERS  H100  1 of 1 free
```

### Run job like before
**NOTE:** `disk_size` in `sky_manage.yaml` must not exceed 100 GB; otherwise, the launch will fail.
```
(sky) (ssh-gcp-flex-start) -> sky launch -c test-cluster sky_manage.yaml
YAML to run: sky_manage.yaml
Considered resources (1 node):
----------------------------------------------------------------------------------
 INFRA                  INSTANCE   vCPUs   Mem(GB)   GPUS     COST ($)   CHOSEN
----------------------------------------------------------------------------------
 SSH (gcp-flex-start)   -          24      196       H100:1   0.00          ✔
----------------------------------------------------------------------------------
Launching a new cluster 'test-cluster'. Proceed? [Y/n]: y
/Users/wuheiru/miniconda3/envs/sky/lib/python3.10/site-packages/google/api_core/_python_version_support.py:266: FutureWarning: You are using a Python version (3.10.19) which Google will stop supporting in new releases of google.api_
core once it reaches its end of life (2026-10-04). Please upgrade to the latest Python version, or at least Python 3.11, to continue receiving updates for google.api_core past that date.
  warnings.warn(message, FutureWarning)
⚙︎ Launching on SSH (gcp-flex-start)
└── Pod is up.
✓ Cluster launched: test-cluster.  View logs: sky logs --provision test-cluster
⚙︎ Syncing files.
  Syncing workdir (to 1 node): /Users/wuheiru/projects/audio-to-avatar-v2 -> ~/sky_workdir
✓ Synced workdir.  View logs: sky api logs -l sky-2025-11-13-18-15-38-635047/workdir_sync.log
  Mounting (to 1 node): gs://leanvae_float_data_4x32x32_384x384 -> /data
  Mounting (to 1 node): gs://leanvae_float_checkpoints -> /checkpoints
  Mounting (to 1 node): gs://leanvae_float_outputs -> /gcs_outputs
✓ Storage mounted.  View logs: sky api logs -l sky-2025-11-13-18-15-38-635047/storage_mounts.log
✓ Setup detached.
⚙︎ Job submitted, ID: 1
├── Waiting for task resources on 1 node.
└── Job started. Streaming logs...
```

<details><summary>Sky Launch Issues & Solutions</summary>

### Special Issues
**Issue 1: Sky launch fails for flex-start VMs**  
**Solution:** Run the commands and launch again
```bash
sky ssh down
sky api stop
sky api start
sky ssh up
```

</details>

### Use local NVME SSDs
now the local NVME SSDs will be auto mounted on start up, as one logical volume with RAID0
```
Filesystem       Size  Used Avail Use% Mounted on
/dev/root         97G   34G   64G  35% /
tmpfs            116G     0  116G   0% /dev/shm
tmpfs             47G  1.1M   47G   1% /run
tmpfs            5.0M     0  5.0M   0% /run/lock
efivarfs          56K   24K   27K  48% /sys/firmware/efi/efivars
/dev/nvme0n1p15  105M  6.1M   99M   6% /boot/efi
/dev/md0         737G   28K  700G   1% /local-ssd                <====
tmpfs             24G  4.0K   24G   1% /run/user/168385456
```

---
## Google Cloud Service Pricing
For on-demand & dynamic workload scheduler devices

| Infra | Instance | vCPUs | Mem(GB) | GPUs | Cost (USD / hour) |
|-------|----------|-------|---------|------|-------------------|
| GCP (us-central1) | a2-highgpu-4g  | 48 |  340 | A100:4 | 14.69 |
| GCP (us-central1) | a2-highgpu-8g  | 96 |  680 | A100:8 | 29.39 |
| GCP (us-east1-b)  | a2-highgpu-8g  | 96 |  680 | A100:8 | 29.39 |
| GCP (us-west4-b)  | a2-highgpu-8g  | 96 |  680 | A100:8 | 31.47 |
| GCP (us-central1) | a2-ultragpu-4g | 48 |  680 | A100-80GB:4 | 11.78 |
| GCP (us-east4-c)  | a2-ultragpu-4g | 48 |  680 | A100-80GB:4 | 13.27 |
| GCP (us-east5)    | a2-ultragpu-4g | 48 |  680 | A100-80GB:4 | 22.10 |
| GCP (us-central1) | a2-ultragpu-8g | 96 | 1360 | A100-80GB:8 | 23.57 |
| GCP (us-east4-c)  | a2-ultragpu-8g | 96 | 1360 | A100-80GB:8 | 26.54 |
| GCP (us-east5)    | a2-ultragpu-8g | 96 | 1360 | A100-80GB:8 | 44.19 |
| GCP (us-central1-a) | a3-highgpu-8g | 208 | 1872 | H100:8 | 43.07 |

- Price Calculator: [link](https://cloud.google.com/products/calculator?hl=en&dl=CjhDaVJqWmpWaU5XRXpPUzB3T0RVd0xUUTVZbVl0WWprd05DMHhZMk5qWlRrMk16Sm1NellRQVE9PRAQGiQ4MjRERTAyNC1GNDdBLTQ5QzEtQkI2RC02MTJGQ0RFMDBBRTg)


## Reference & Acknowledgement
Thanks to Kevin for providing his [SkyPilot YAML file](https://github.com/Atmanity/video_data_preprocessing/blob/main/sky-managed-pool.yaml) and [script](https://github.com/Atmanity/video_data_preprocessing/blob/main/launch_channel_pool.sh) as references!  
**Note:**  He used AWS instead of GCP. He ran the script only, and the script checked everything and ran the YAML file automatically.  
Thanks to Heiru for setting up Flex-start VM related stuff!