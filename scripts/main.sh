
export CUDA_VISIBLE_DEVICES=1
export STORAGE_PATH="/public/home/hongy/sjcao/R-Zero-main/test_result"
export HUGGINGFACENAME="yourhuggingfacename"

mkdir -p \
  "$STORAGE_PATH/evaluation" \
  "$STORAGE_PATH/models" \
  "$STORAGE_PATH/generated_question" \
  "$STORAGE_PATH/temp_results"

Base_model=$1
Model_abbr=$2
echo "Model_abbr: $Model_abbr"
# Initialize first iteration with base model
# 捋一下逻辑，首先使用任意数据集在 “解答者” 模型上启动 vllm 推理生成回复并给出分数的能力
# 使用 easyR1(verl) 的 GRPO 训练框架（自定义 prompt 和 reward_function)训练“提问者”
# 其中 prompt 为提示该模型生成问题，reward_function 分为几个部分，一个是问题重复程度（call_penalty.py实现），一个是通过解答者回复表现（尽量趋近于0.5分数最好）
bash scripts/questioner_train_penalty.sh  $Base_model $Base_model ${Model_abbr}_questioner_v1
bash scripts/solver_train.sh $Base_model ${STORAGE_PATH}/models/${Model_abbr}_questioner_v1/global_step_5/actor/huggingface ${Model_abbr}_solver_v1


for i in {2..5}; do
    prev=$((i-1))
    
    bash scripts/questioner_train_penalty.sh \
        ${STORAGE_PATH}/models/${Model_abbr}_solver_v${prev}/global_step_15/actor/huggingface \
        ${STORAGE_PATH}/models/${Model_abbr}_questioner_v${prev}/global_step_5/actor/huggingface \
        ${Model_abbr}_questioner_v${i}

    # Train solver
    bash scripts/solver_train.sh \
        ${STORAGE_PATH}/models/${Model_abbr}_solver_v${prev}/global_step_15/actor/huggingface \
        ${STORAGE_PATH}/models/${Model_abbr}_questioner_v${i}/global_step_5/actor/huggingface \
        ${Model_abbr}_solver_v${i}
done

bash evaluation/evaluate.bash $Base_model
