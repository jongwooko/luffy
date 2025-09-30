from datasets import load_dataset
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import argparse

def prepare_prompt_gpt(question: str, tokenizer, reasoning_effort: str = "high") -> str:
    """Prepare prompt for GPT models with reasoning effort"""
    messages = [
        {"role": "user", "content": question[1]['content']}
    ]
    
    full_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        reasoning_effort=reasoning_effort,
        add_generation_prompt=True
    )
    
    return full_prompt

def main(args):

    dataset = load_dataset("Elliott/Openr1-Math-46k-8192", split="train")
    question = dataset["prompt"]
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt)

    prompts = []
    for i, q in enumerate(question):
        prompts.append(prepare_prompt_gpt(q, tokenizer=tokenizer))
        break

    llm = LLM(
        args.ckpt,
        tensor_parallel_size=2,
        dtype="bfloat16",
    )

    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        max_tokens=8192,
    )

    outputs = llm.generate(prompts, sampling_params=sampling_params)

    # print (outputs[0].outputs[0].text)
    ret_dict = []
    for item, out in zip(dataset, outputs):
        item['target_lst'] = [item['target'][0], {"content": out.outputs[0].text, "role": "assistant"}]
        ret_dict.append(item)

    train_df = pd.DataFrame(ret_dict)
    train_df.to_parquet(f"{args.output}/openr1-multi.parquet")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Decode with vLLM')
    parser.add_argument('--ckpt', type=str, default='openai/gpt-oss-20b',
                        help='')
    parser.add_argument('--output', type=str, default='./results',
                        help='output directory')
    args = parser.parse_args()
    main(args)