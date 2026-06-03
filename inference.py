"""
inference.py — Chạy sentiment prediction sau khi đã train xong
Usage: python inference.py --text "Thầy giảng bài rất dễ hiểu"
       python inference.py --file sentences.txt
"""
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

ADAPTER_PATH = './qlora-vsfc-adapter'   # thư mục lưu adapter sau training
BASE_MODEL   = 'Qwen/Qwen2.5-1.5B-Instruct'

SYSTEM_PROMPT = (
    'Bạn là một chuyên gia phân tích cảm xúc văn bản tiếng Việt. '
    'Hãy phân loại cảm xúc của câu sau thành một trong ba nhãn: '
    'positive, negative, hoặc neutral. Chỉ trả lời đúng một từ.'
)

def load_model(adapter_path: str):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map='auto',
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return model, tokenizer


def predict(text: str, model, tokenizer) -> str:
    prompt = (
        f'<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n'
        f'<|im_start|>user\nCâu: {text}<|im_end|>\n'
        f'<|im_start|>assistant\n'
    )
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=5,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    result = tokenizer.decode(
        out[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    ).strip().lower()
    for label in ['positive', 'negative', 'neutral']:
        if label in result:
            return label
    return 'neutral'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--text', type=str, help='Câu cần phân tích')
    parser.add_argument('--file', type=str, help='File .txt, mỗi dòng 1 câu')
    args = parser.parse_args()

    print('Loading model...')
    model, tokenizer = load_model(ADAPTER_PATH)

    if args.text:
        label = predict(args.text, model, tokenizer)
        print(f'Input : {args.text}')
        print(f'Label : {label}')

    elif args.file:
        with open(args.file, encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip()]
        for line in lines:
            label = predict(line, model, tokenizer)
            print(f'[{label:8s}] {line}')
    else:
        print('Dùng --text hoặc --file')


if __name__ == '__main__':
    main()
