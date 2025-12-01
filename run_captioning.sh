export CUDA_VISIBLE_DEVICES=0
#--input_data_file /home/user/suyoung/cap-pe-de/datasets/origin/data_val.json \
# 파이썬 스크립트 실행
python gen_llama.py \
    --input_data_file ./data_val_cleaned.json\
    --blip_captions_file ./lavis/output/BLIP2/Caption_visual_news_opt2.7b/20250910021/result/test_epochbest.json \
    --prompt_file ./prompt/prompts.json \
    --output_file ./output/llama3_generated_captions.json