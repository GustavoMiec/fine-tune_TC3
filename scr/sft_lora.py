# src/train_lora.py
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
import torch
import os
#definições dos modelos e caminhos
MODEL = "gpt2"
DATA_PATH = "data/train_prepared.jsonl"
OUTPUT_DIR = "outputs/lora"

tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(MODEL)

#Garantir que o token de padding exista
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    model.resize_token_embeddings(len(tokenizer))

#LoRA é uma técnica de fine-tuning eficiente, treina apenas pesos adicionais pequenos.
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["c_attn"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)
model = get_peft_model(model, lora_config)

#Carregar e preparar o dataset
ds = load_dataset("json", data_files={"train": DATA_PATH}, split="train[:2500]")
# Função de tokenização personalizada
def tokenize_batch(examples):
    inputs = [i for i in examples["instruction"]]
    outputs = [o for o in examples["output"]]
    full = [inp + " " + out for inp, out in zip(inputs, outputs)]
    tokenized = tokenizer(full, truncation=True, max_length=512, padding="max_length")
    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]
    labels = []
    for ids, att in zip(input_ids, attention_mask):
        lab = [id if a == 1 else -100 for id, a in zip(ids, att)]
        labels.append(lab)
    tokenized["labels"] = labels
    return tokenized

ds = ds.map(tokenize_batch, batched=True, remove_columns=ds.column_names)

#Prepara batches de dados para treinamento causal (não máscara tokens, mlm=False).
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
#Configurações de treinamento
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=16,      # batch grande pra VRAM e CPU fazer valer
    gradient_accumulation_steps=1,       # sem acumulação, passo completo a cada batch
    num_train_epochs=1,                  # só 1 época
    learning_rate=5e-4,                  # agressivo pra convergir rápido
    fp16=True,                            # meia-precisão na GPU, mais rápido
    logging_steps=20,                     # log frequente
    save_total_limit=3,                   # mantém só os últimos checkpoints
    save_strategy="steps",                # salva por steps
    save_steps=500,                       # salva a cada 500 steps
    optim="paged_adamw_8bit" if torch.cuda.is_available() else "adamw_torch",
    remove_unused_columns=False,
    push_to_hub=False
)
#Inicializando Trainer/ Trainer da Hugging Face simplifica o loop de treino completo
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=ds,
    data_collator=data_collator
)
#Salvar o treinamento
trainer.train()
model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_finetuned"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
