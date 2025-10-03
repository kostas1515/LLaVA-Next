# export OMP_NUM_THREADS=8
# export NCCL_IB_DISABLE=0
# export NCCL_IB_GID_INDEX=3
# export NCCL_SOCKET_IFNAME=eth0
# export NCCL_DEBUG=INFO

# Assign the arguments to variables
NUM_GPUS="$1"
NNODES="$2"
RANK="$3"
PORT="$4"
FINETUNE_DATA_PATH="$5"
FINETUNE_IMAGE_PATH="$6"
LLM_VERSION="$7"
VISION_MODEL_VERSION="$8"
CN_VERSION="$9"
PROMPT_VERSION="${10}"
VERSION="${11}"
PR_VERSION="${12}"
BATCH_SIZE="${13}"
GRAD_ACCUM="${14}"
USE_MOE_CLASSIF="${15}"


LLM_VERSION_CLEAN="${LLM_VERSION//\//_}"
VISION_MODEL_VERSION_CLEAN="${VISION_MODEL_VERSION//\//_}"

############### Pretrain ################


BASE_RUN_NAME="llavanext-${VISION_MODEL_VERSION_CLEAN}-${LLM_VERSION_CLEAN}-${CN_VERSION}-${PR_VERSION}"
MID_RUN_NAME="${VISION_MODEL_VERSION_CLEAN}-${LLM_VERSION_CLEAN}-${CN_VERSION}-${VERSION}-fnt"
echo "BASE_RUN_NAME: ${BASE_RUN_NAME}"

CKPT_PATH=$LLM_VERSION # this could also be the previous stage checkpoint

srun --output slurmlog/%j_%n.out bash -c '{ source /etc/profile && export NCCL_SOCKET_FAMILY=AF_INET && source /mnt/data/slurm/find_interface.sh && export NCCL_SOCKET_IFNAME=$NETWORK_INTERFACE && echo $NCCL_SOCKET_IFNAME && export GLOO_SOCKET_IFNAME=$NETWORK_INTERFACE && export MASTER_ADDR=$HOSTNAME && export MASTER_PORT=$((SLURM_STEP_LAUNCHER_PORT - 1)) && export WORLD_SIZE=16 && export MACHINE_RANK=$SLURM_PROCID && export NUM_MACHINES=$SLURM_NNODES && NCCL_DEBUG=INFO && ACCELERATE_CPU_AFFINITY=1 torchrun --nnodes=$NUM_MACHINES --node_rank=$MACHINE_RANK --master_addr=$MASTER_ADDR --nproc_per_node=8 --master_port=$MASTER_PORT llava/train/train_mem.py --deepspeed scripts/zero3.json --model_name_or_path Qwen/Qwen2.5-72B-Instruct --version qwen_1_5 --data_path=/home/k00885418/projects/LLaVA-NeXT/data/llava_instruction_data/open-llava-next_instruct_mix1M.json --image_folder /home/k00885418/projects/LLaVA-NeXT/data --mm_tunable_parts="mm_vision_tower,mm_mlp_adapter,mm_language_model_early_layer" --mm_vision_tower_lr=2e-6 --vision_tower google/siglip-so400m-patch14-384 --mm_projector_type mlp2x_aglu --mm_vision_select_layer -2 --mm_use_im_start_end False --mm_use_im_patch_token False --group_by_modality_length True --image_aspect_ratio anyres --image_grid_pinpoints "[(384, 768), (768, 384), (768, 768), (1152, 384), (384, 1152)]" --mm_patch_merge_type spatial_unpad --bf16 True --run_name qwen72b --output_dir ./checkpoints/models/google_siglip-so400m-patch14-384-Qwen_Qwen2.5-72B-Instruct-mlp2x_aglu-aglu-fnt/ --num_train_epochs 1 --per_device_train_batch_size 1 --per_device_eval_batch_size 4 --gradient_accumulation_steps 8 --evaluation_strategy "no" --save_strategy "steps" --save_steps 50000 --save_total_limit 1 --learning_rate 1e-5 --weight_decay 0. --warmup_ratio 0.03 --lr_scheduler_type "cosine" --logging_steps 1 --tf32 True --model_max_length 32768 --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --report_to tensorboard --torch_compile True --torch_compile_backend "inductor" --dataloader_drop_last True --attn_implementation flash_attention_2 --use_moe_classif False --pretrain_mm_mlp_adapter=/home/k00885418/projects/LLaVA-NeXT/checkpoints/projectors/llavanext-google_siglip-so400m-patch14-384-Qwen_Qwen2.5-72B-Instruct-mlp2x_aglu-aglu/mm_projector.bin; }'
