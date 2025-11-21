
###
 # @Author: QDX
 # @Date: 2025-06-06 14:18:06
 # @Description: 
### 
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
TIME=$(date "+%Y%m%d_%H%M%S")
LOG_DIR=${SCRIPT_DIR}/log

if [ ! -d ${LOG_DIR} ]; then
    mkdir -p ${LOG_DIR}
fi

echo "hostname: $(hostname)"
echo "master addr: ${MASTER_ADDR}"

# WORLD_SIZE=1
num_gpus=8
NUM_PROCESSES=$(($num_gpus * $WORLD_SIZE))

base_dir=/nfs-28003/xuqidong/research_repo/llm/llm/LLaMA-Factory
accelerate_config_file=${base_dir}/examples/accelerate/multi_node.yaml
train_config_file=${base_dir}/examples/train_full/qwen3_full_sft.yaml


cd ${base_dir}/src
accelerate launch --config_file ${accelerate_config_file} \
    --num_machines ${WORLD_SIZE} \
    --num_processes ${NUM_PROCESSES} \
    --main_process_ip ${MASTER_ADDR} \
    --machine_rank ${NODE_RANK} \
    train.py ${train_config_file} 2>&1 | tee ${LOG_DIR}/run_qwen3_full_sft_${TIME}.log
