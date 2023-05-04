```python
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from transformers import LlamaTokenizer
import torch
import time

device = torch.device("cuda")
tokenizer = LlamaTokenizer.from_pretrained("decapoda-research/llama-7b-hf")
model = AutoModelForCausalLM.from_pretrained(
    "decapoda-research/llama-7b-hf", low_cpu_mem_usage=True, torch_dtype=torch.float16
).to(device)
inputs = tokenizer("The meaning of life is", return_tensors="pt")
print(inputs)
start = time.perf_counter()
generate_ids = model.generate(
    inputs.input_ids.to(device),
    max_length=256,
    top_k=40,
    top_p=0.95,
    temperature=0.8,
    do_sample=True,
)
output = tokenizer.batch_decode(
    generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
)[0]
dur = time.perf_counter() - start
print(output)

num_tokens = len(generate_ids[0])
print(f"{dur} seconds {num_tokens} tokens = {dur * 1000 / num_tokens} ms/tokens")
```