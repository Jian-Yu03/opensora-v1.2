#!/bin/bash
#SBATCH --job-name=opensora-curved-batch
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=15:00:00
#SBATCH --output=logs/opensora_curved_%j.out # Use %j for Job ID
#SBATCH --error=logs/opensora_curved_%j.err

source /scratch/cluster/jian/miniconda3/etc/profile.d/conda.sh

conda activate opensora2

export HF_HOME=/scratch/cluster/jian/huggingface
export TRANSFORMERS_CACHE=/scratch/cluster/jian/huggingface/transformers
export HF_DATASETS_CACHE=/scratch/cluster/jian/huggingface/datasets
export PYTHONPATH=/u/jian/files/oldsora/Open-Sora:${PYTHONPATH}
mkdir -p logs

# --- Configurable Parameters ---
RESOLUTION="240p"
FPS=24
FRAME_INTERVAL=1
SAVE_FPS=24
SEED=42
BATCH_SIZE=1
MULTI_RESOLUTION="STDiT2"
DTYPE="fp32"
CONDITION_FRAME_LENGTH=5
ALIGN=5

MODEL_TYPE="STDiT3-XL/2"
MODEL_PRETRAINED="hpcai-tech/OpenSora-STDiT-v3"
MODEL_QK_NORM=True
MODEL_FLASH_ATTN=False
MODEL_LAYERNORM_KERNEL=False

VAE_TYPE="OpenSoraVAE_V1_2"
VAE_PRETRAINED="hpcai-tech/OpenSora-VAE-v1.2"
VAE_MICRO_FRAME_SIZE=17
VAE_MICRO_BATCH_SIZE=4

TEXT_ENCODER_TYPE="t5"
TEXT_ENCODER_PRETRAINED="DeepFloyd/t5-v1_1-xxl"
TEXT_ENCODER_MAX_LENGTH=300

# New curved scheduler
SCHEDULER_TYPE="rflow-video-curved"
SCHEDULER_USE_TIMESTEP_TRANSFORM=False
SCHEDULER_NUM_SAMPLING_STEPS=100
SCHEDULER_CFG_SCALE=7.0
SCHEDULER_SHIFT=1.0
# Use "ddpm" or a float like 0.5
SCHEDULER_NOISE_REPLACEMENT_RATE="ddpm"

AES=6.5
FLOW="None"

DIMENSION="appearance_style"

# Create a temporary config file
CONFIG_FILE=$(mktemp /tmp/opensora_config.curved.XXXXXX.py)
trap 'rm -f "$CONFIG_FILE"' EXIT

# prepare python-friendly value for noise_replacement_rate
if [[ "$SCHEDULER_NOISE_REPLACEMENT_RATE" == "ddpm" ]]; then
  NOISE_REPLACEMENT_PY="\"ddpm\""
else
  NOISE_REPLACEMENT_PY=${SCHEDULER_NOISE_REPLACEMENT_RATE}
fi

cat <<EOL > "$CONFIG_FILE"
resolution = "${RESOLUTION}"
fps = ${FPS}
frame_interval = ${FRAME_INTERVAL}
save_fps = ${SAVE_FPS}
seed = ${SEED}
batch_size = ${BATCH_SIZE}
multi_resolution = "${MULTI_RESOLUTION}"
dtype = "${DTYPE}"
condition_frame_length = ${CONDITION_FRAME_LENGTH}
align = ${ALIGN}
model = dict(
    type="${MODEL_TYPE}",
    from_pretrained="${MODEL_PRETRAINED}",
    qk_norm=${MODEL_QK_NORM},
    enable_flash_attn=${MODEL_FLASH_ATTN},
    enable_layernorm_kernel=${MODEL_LAYERNORM_KERNEL},
)
vae = dict(
    type="${VAE_TYPE}",
    from_pretrained="${VAE_PRETRAINED}",
    micro_frame_size=${VAE_MICRO_FRAME_SIZE},
    micro_batch_size=${VAE_MICRO_BATCH_SIZE},
)
text_encoder = dict(
    type="${TEXT_ENCODER_TYPE}",
    from_pretrained="${TEXT_ENCODER_PRETRAINED}",
    model_max_length=${TEXT_ENCODER_MAX_LENGTH},
)
scheduler = dict(
    type="${SCHEDULER_TYPE}",
    use_timestep_transform=${SCHEDULER_USE_TIMESTEP_TRANSFORM},
    num_sampling_steps=${SCHEDULER_NUM_SAMPLING_STEPS},
    cfg_scale=${SCHEDULER_CFG_SCALE},
    shift=${SCHEDULER_SHIFT},
    noise_replacement_rate=${NOISE_REPLACEMENT_PY},
)
aes = ${AES}
flow = ${FLOW}
EOL

# --- Sequential Processing Logic ---
# Path to your prompts file
PROMPT_FILE="/u/jian/files/VBench/prompts/prompts_per_dimension/${DIMENSION}.txt"

# Create a single output directory for this batch job
OUTPUT_DIR="samples/batch_${SCHEDULER_CFG_SCALE}_curved_${DIMENSION}_step${SCHEDULER_NUM_SAMPLING_STEPS}_shift${SCHEDULER_SHIFT}"
mkdir -p "$OUTPUT_DIR"

echo "Python path: $(which python)"
echo "Conda environment: $CONDA_DEFAULT_ENV"
echo "GPU info:"
nvidia-smi

echo "Job ID: ${SLURM_JOB_ID}"
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Reading prompts from: ${PROMPT_FILE}"
echo "Saving all videos to: ${OUTPUT_DIR}"

# --- Loop through prompts and generate videos sequentially ---
INDEX=0
while IFS= read -r PROMPT || [[ -n "$PROMPT" ]]; do
    if [ -z "$PROMPT" ]; then
        continue
    fi

    echo "-----------------------------------------------------"
    echo "Processing prompt #${INDEX}: ${PROMPT}"
    echo "Starting OpenSora inference at $(date)..."

    python scripts/inference.py "${CONFIG_FILE}" \
      --num-frames 4s \
      --aspect-ratio 9:16 \
      --prompt "${PROMPT}" \
      --save-dir "${OUTPUT_DIR}" \
      --start-index "${INDEX}"

    echo "Finished inference for prompt #${INDEX} at $(date)"
    INDEX=$((INDEX + 1))
done < "$PROMPT_FILE"

echo "-----------------------------------------------------"
echo "All prompts processed. Job finished at: $(date)"


