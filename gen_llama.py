import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import textwrap
import json
import os
from tqdm import tqdm
import argparse

# --------------------------------------------------------------------------
# 모델 및 토크나이저 설정
# --------------------------------------------------------------------------
print("Llama 3 모델과 토크나이저를 로드하는 중...")
model_id = "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4" # 70B 모델 사용
tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side='left')
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16, # torch_dtype -> dtype
    device_map="auto",
)
tokenizer.pad_token = tokenizer.eos_token
text_generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
)
print("✅ 모델 로딩 완료.")

def main():
    # --------------------------------------------------------------------------
    # 터미널 인자 파싱
    # --------------------------------------------------------------------------
    parser = argparse.ArgumentParser(description="Generate captions using Llama 3.")
    parser.add_argument('--input_data_file', required=True, help='Path to the input data_val.json file.')
    parser.add_argument('--blip_captions_file', required=True, help='Path to the BLIP captions JSON file.')
    parser.add_argument('--prompt_file', required=True, help='Path to the JSON file containing prompt templates.')
    parser.add_argument('--output_file', required=True, help='Path to save the output JSON file.')
    args = parser.parse_args()

    BATCH_SIZE = 1 # 70B 모델을 위해 1로 설정
    article_base_path = '/home/user/suyoung/cap-pe-de/datasets/origin'
    MAX_ARTICLE_TOKENS = 7000

    # --------------------------------------------------------------------------
    # 프롬프트 템플릿 파일 로드 (동적 처리로 수정)
    # --------------------------------------------------------------------------
    print(f"'{args.prompt_file}'에서 프롬프트 템플릿을 로드하는 중...")
    with open(args.prompt_file, 'r', encoding='utf-8') as f:
        prompts = json.load(f)
    
    system_prompt = "\n".join(prompts['system_prompt'])
    
    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    # 수정된 부분: examples 리스트를 동적으로 생성
    fewshot_examples = []
    for example in prompts['examples']:
        fewshot_examples.append({"role": "user", "content": example['user']})
        fewshot_examples.append({"role": "assistant", "content": example['assistant']})
    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
    
    print(f"✅ {len(prompts['examples'])}개의 Few-shot 예시를 포함한 프롬프트 로딩 완료.")

    # --------------------------------------------------------------------------
    # 데이터 로드
    # --------------------------------------------------------------------------
    print("데이터 로딩 중...")
    try:
        with open(args.blip_captions_file, 'r', encoding='utf-8') as f:
            blip_data_list = json.load(f)
        blip_captions = {str(item['image_id']).strip(): item['caption'] for item in blip_data_list}
        
        with open(args.input_data_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        print("✅ 데이터 로딩 완료.")
    except Exception as e:
        print(f"오류: 데이터 로드 중 문제 발생 - {e}")
        return

    # --------------------------------------------------------------------------
    # 처리할 전체 대화 목록 준비
    # --------------------------------------------------------------------------
    all_conversations = []
    prompts_to_process_info = []

    for item in tqdm(metadata, desc="데이터 준비 중"):
        image_id = str(item.get("id")).strip()
        blip_caption = blip_captions.get(image_id)
        if not blip_caption:
            continue
        try:
            original_path_from_json = item.get("article_path", "")
            article_directory = os.path.dirname(original_path_from_json)
            correct_article_filename = f"{image_id}.txt"
            correct_relative_path = os.path.join(article_directory, correct_article_filename)
            article_path = os.path.join(article_base_path, correct_relative_path)
            
            with open(article_path, 'r', encoding='utf-8') as f:
                original_article = f.read()
            
            article_tokens = tokenizer.encode(original_article)
            if len(article_tokens) > MAX_ARTICLE_TOKENS:
                article_tokens = article_tokens[:MAX_ARTICLE_TOKENS]
                original_article = tokenizer.decode(article_tokens, skip_special_tokens=True)

            actual_user_prompt = f"""
**[Descriptive Image Caption]**
{blip_caption}
**[News Article]**
{original_article}
**Final News Caption:**
"""
            # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
            # 수정된 부분: 동적으로 생성된 예시 리스트를 사용
            messages = [
                {"role": "system", "content": system_prompt},
                *fewshot_examples, # Unpack the list of examples here
                {"role": "user", "content": actual_user_prompt},
            ]
            # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
            
            all_conversations.append(messages)
            prompts_to_process_info.append(item)

        except (FileNotFoundError, TypeError):
            continue
            
    # --------------------------------------------------------------------------
    # 배치 단위로 생성 실행
    # --------------------------------------------------------------------------
    print(f"\n총 {len(prompts_to_process_info)}개의 데이터를 BATCH_SIZE={BATCH_SIZE}로 배치 처리합니다...")
    
    final_results = []
    
    for i in tqdm(range(0, len(prompts_to_process_info), BATCH_SIZE), desc="Generating Captions"):
        batch_info = prompts_to_process_info[i:i + BATCH_SIZE]
        batch_conversations = all_conversations[i:i + BATCH_SIZE]
        
        generated_outputs = text_generator(
            batch_conversations,
            batch_size=BATCH_SIZE,
            max_new_tokens=40, 
            do_sample=True, 
            temperature=0.6, 
            top_p=0.9
        )

        for idx, output_list in enumerate(generated_outputs):
            original_item = batch_info[idx]
            conversation_history = output_list[0]['generated_text'] 
            final_caption = conversation_history[-1]['content'].strip()

            result_item = {
                "id": original_item.get("id"),
                "original_caption": original_item.get("caption"),
                "generated_caption": final_caption,
                "topic": original_item.get("topic"),
                "source": original_item.get("source"),
                "image_path": original_item.get("image_path"),
                "article_path": original_item.get("article_path"),
            }
            final_results.append(result_item)
            
    # --------------------------------------------------------------------------
    # 최종 결과 저장
    # --------------------------------------------------------------------------
    print(f"\n모든 작업을 완료했습니다. {len(final_results)}개의 결과를 '{args.output_file}'에 저장합니다.")
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)
    print("🎉 저장 완료!")

if __name__ == "__main__":
    main()
