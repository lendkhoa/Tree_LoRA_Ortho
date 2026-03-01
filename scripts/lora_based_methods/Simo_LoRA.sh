# This is the script to run the tran and evaluate Tree_LoRA method on the TRACE continual learning benchmark.

#get current time:
now=$(date +"%m%d_%H%M%S")
#get GPUs:
gpu_nodes="0"

#model_name="Llama-2-7b-chat"
#model_name="Llama-3.1-8B-Instruct"
model_name="Llama-3.2-1B-Instruct"
#model_name="Qwen2.5-7B-Instruct"
#model_name="Mistral-7B-Instruct-v0.3"
#model_name="gemma-2b-it"

#epochs=1,1,5,5,1,5,5,5
epochs=2,1,3,2,1,2,2,3
#epochs=5,3,7,5,3,5,5,7

reg=0.5
lambda_opl=0.5   # ✅ đã có từ lần sửa trước

# ✅ FIX 2: Fix libstdc++ cho flash-attn
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export TRANSFORMERS_NO_FLASH_ATTENTION=1   # dùng nếu vẫn lỗi flash-attn

# Train:
echo "Start training..."
deepspeed --include=localhost:$gpu_nodes --master_port 25011 training/main.py  \
    --data_path ./data/LLM-CL-Benchmark/LLM-CL-Benchmark_500 \
    --dataset_name C-STANCE,FOMC,MeetingBank,Py150,ScienceQA,NumGLUE-cm,NumGLUE-ds,20Minuten \
    --model_name_or_path ./PTM/$model_name \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --max_prompt_len 1024 \
    --max_ans_len 512 \
    --learning_rate 1e-4 \
    --weight_decay 0. \
    --num_train_epochs $epochs \
    --gradient_accumulation_steps 32 \
    --lr_scheduler_type cosine \
    --num_warmup_steps 0 \
    --seed 2026 \
    --zero_stage 2 \
    --deepspeed \
    --print_loss \
    --CL_method Tree_LoRA \
    --lambda_opl $lambda_opl \
    --output_dir ./outputs_LLM-CL/cl/$model_name/Simo_LoRA_$now \
    --reg $reg

# Inference:
echo "Start inference..."
python inference/infer_multi_command.py  \
    --gpus $gpu_nodes \
    --master_port 25011 \
    --data_path ./data/LLM-CL-Benchmark/LLM-CL-Benchmark_500 \
    --inference_tasks C-STANCE,FOMC,MeetingBank,Py150,ScienceQA,NumGLUE-cm,NumGLUE-ds,20Minuten \
    --model_name_or_path ./PTM/$model_name \
    --inference_model_path ./outputs_LLM-CL/cl/$model_name/Simo_LoRA_$now \
    --inference_batch 1 \
    --max_prompt_len 1024 \
    --max_ans_len 512 \
    --seed 2026 \
    --CL_method Tree_LoRA \
    --inference_output_path ./outputs_LLM-CL/cl/$model_name/Simo_LoRA_$now/predictions

# Collect results:
echo "Start collecting results..."
python inference/collect_results.py \
    --inference_tasks C-STANCE,FOMC,MeetingBank,Py150,ScienceQA,NumGLUE-cm,NumGLUE-ds,20Minuten \
    --data_path ./outputs_LLM-CL/cl/$model_name/Simo_LoRA_$now/predictions