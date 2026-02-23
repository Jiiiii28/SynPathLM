import json
import os
from _tokenizer import JSONTokenizer

def process_json_file(input_path, output_path):
    # 初始化分词器
    tokenizer = JSONTokenizer()
    
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        print(f"Loaded {len(data)} items from {input_path}")
    
    for item in data:
        text = item.get("text", "")
        if text:
            # 分词和编码
            tokens = tokenizer.tokenize_text(text)
            token_ids = tokenizer.encode(tokens)
            
            # 添加新字段
            item["tokens"] = tokens
            item["token_ids"] = token_ids
    
    # 保存结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Tokenized data saved to {output_path}") 

if __name__ == "__main__":
    process_json_file(input_path='/lab/Jky/code/SynPathLM/synpathlm/regression/data_solid/calcin_text/test.json', 
                      output_path='/lab/Jky/code/SynPathLM/synpathlm/regression/data_solid/calcin_bin/test.json')