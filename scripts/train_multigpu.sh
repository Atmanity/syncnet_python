#!/bin/bash

# Training configuration
gpus=4,5 # A1: (0,1) or (3,4). A2: (0,1) or (2,3)
epoch=600
batch_size=128 # batch_size per GPU (total effective batch_size = batch_size * num_gpus * gradient_accumulation_steps)
# datasets="HDTF RAVDESS Hallo3" #"HDTF RAVDESS" # "TheSkinDeep"
# mode="talking"
datasets="RealTalkListening PsychologyIsListening AmplifyMeHubListening SeamlessV2Listening" #"HDTF RAVDESS" # "TheSkinDeep"
mode="listening"
lr=5e-4 #1e-3 # 5e-4
gc=1.0 # gradient clipping
dim_w=512 # 1024 for LIA-X
dim_m=20 # 40 for LIA-X
vel_loss_weight=1.0
gradient_accumulation_steps=1 # gradient accumulation steps (1 = no accumulation)
lia_version='LIA_v3' # highres | LIA_v3 | LIA_X
# lia_path="./checkpoints/float.pth" # highres
lia_path="./checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth" # LIA_v3
# lia_path="./checkpoints/lia-x.pt" # LIA_X
data_root_dir="./data/"
r_s_scale=1.0 # 10.0 for LIA-X
num_processes=$(echo $gpus | tr ',' '\n' | wc -l)

datasets_str=$(echo $datasets | tr ' ' '_')
total_batch_size=$((batch_size * num_processes * gradient_accumulation_steps))
exp_name="BL024_epoch_${epoch}_lr_${lr}_bs_${total_batch_size}_${lia_version}_${mode}_${datasets_str}"

netstat -tulpn | grep 29500

# Find available ports in the range
for port in {29500..29510}; do
    if ! netstat -tulpn | grep -q ":$port "; then
        echo "Port $port is available"
        break
    fi
done

# Set environment variables for proper GPU mode detection
export CUDA_VISIBLE_DEVICES=$gpus
export ACCELERATE_NUM_PROCESSES=$num_processes

# Launch training
if [ $num_processes -eq 1 ]; then
    python train_multigpu.py \
        --epochs $epoch \
        --batch_size $batch_size \
        --datasets $datasets \
        --lr $lr \
        --gc $gc \
        --save_every_n_epochs 25 \
        --root_dir $data_root_dir \
        --exp_name $exp_name \
        --vel_loss_weight $vel_loss_weight \
        --lia_path $lia_path \
        --lia_version $lia_version \
        --dim_w $dim_w \
        --dim_m $dim_m \
        --r_s_scale $r_s_scale \
        --gradient_accumulation_steps $gradient_accumulation_steps \
        --save_intermediate_video \
        --mode $mode \
        # --disable_motion_latent_condition
else
    accelerate launch \
        --num_processes $num_processes \
        --multi_gpu \
        --gpu_ids $gpus \
        --main_process_port $port \
        train_multigpu.py \
        --epochs $epoch \
        --batch_size $batch_size \
        --datasets $datasets \
        --lr $lr \
        --gc $gc \
        --save_every_n_epochs 25 \
        --root_dir $data_root_dir \
        --exp_name $exp_name \
        --vel_loss_weight $vel_loss_weight \
        --lia_path $lia_path \
        --lia_version $lia_version \
        --dim_w $dim_w \
        --dim_m $dim_m \
        --r_s_scale $r_s_scale \
        --gradient_accumulation_steps $gradient_accumulation_steps \
        --save_intermediate_video \
        --use_alpha_std \
        --use_speed_mean \
        --speed_mean_scale 10.0 \
        --mode $mode \
        --num_null_cond 2
        # --save_intermediate_video \
        # --disable_motion_latent_condition
fi
