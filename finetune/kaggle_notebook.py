"""Finetune workspace module: kaggle_notebook.

Run as a Kaggle notebook cell with dataset.jsonl and score.py attached.

No real subscriber or network records are used."""
# Portfolio code: finetune/kaggle_notebook.py
import json
from pathlib import Path
import sys

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

INPUT = Path("/kaggle/input/telconova-churn")  # adjust to the attached folder
sys.path.insert(0, str(INPUT))
from score import SYSTEM, split, evaluate

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
set_seed(42)
train_rows, test_rows = split(INPUT / "dataset.jsonl")
tok = AutoTokenizer.from_pretrained(MODEL)


def prompt(row):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["input"]}]


@torch.inference_mode()
def measure(model, name):
    model.eval()
    predictions = []
    for entry in test_rows:
        inputs = tok.apply_chat_template(prompt(entry), add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True).to(model.device)
        payload = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        body = tok.decode(payload[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        predictions.append({"input": entry["input"], "pred": body})
    with Path(f"{name}.jsonl").open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")
    return evaluate(test_rows, predictions)


model = AutoModelForCausalLM.from_pretrained(
    MODEL, device_map={"": 0},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16))
results = {"model": MODEL, "base": measure(model, "base")}
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False
dataset = Dataset.from_list([
    {"prompt": prompt(row), "completion": [{"role": "assistant", "content": row["output"]}]}
    for row in train_rows
])
trainer = SFTTrainer(
    model=model, processing_class=tok, train_dataset=dataset,
    peft_config=LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    args=SFTConfig(output_dir="out", num_train_epochs=3, per_device_train_batch_size=2,
                   gradient_accumulation_steps=8, learning_rate=2e-4, max_length=512,
                   completion_only_loss=True, fp16=True, bf16=False, report_to="none"))
trainer.train()
trainer.save_model("adapter")
trainer.model.config.use_cache = True
results["qlora"] = measure(trainer.model, "qlora")
Path("eval_finetune.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(results)
