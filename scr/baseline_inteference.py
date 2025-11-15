# inference_test_en.py
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
import torch
import os

#Model e caminhos
BASE_MODEL = "gpt2"
LORA_DIR = "outputs/lora/checkpoint-157"
TOKENIZER_DIR = "outputs/lora/tokenizer"

#Carregar tokenizer treinado
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

#Carregar modelo base
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)

#ajsustar tamanho do vocabulário se necessário
if len(tokenizer) != model.config.vocab_size:
    model.resize_token_embeddings(len(tokenizer))

#Aplicar pesos LoRA ao modelo base
model = PeftModel.from_pretrained(model, LORA_DIR)
try:
    model = model.merge_and_unload()
    print("✔️ LoRA merged successfully!")
except Exception as e:
    print("⚠️ Could not merge LoRA. Continuing anyway.")
    print("Error:", e)

#Carregar no dispositivo disponível (GPU se possível)
device = 0 if torch.cuda.is_available() else -1
print(f"🖥️ Running on device: {'GPU' if device == 0 else 'CPU'}")

#Criar pipeline de geração de texto
gen = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device=device
)

#Prompts
prompts = [
    """Question: Python Crash Course, 2nd Edition
Context: Give a short, clear, and informative description of the book in English.
Include main content, target audience, and difficulty level.
Answer:""",
    
    """Question: The Hobbit: An Unexpected Journey [Blu-ray]
Context: Give a short, clear, and informative description of the product in English.
Include genre, duration, and format. Avoid reviews or newspaper quotes.
Answer:""",
    
    """Question: The Legend of Zelda: Breath of the Wild [Nintendo Switch]
Context: Give a short, clear, and informative description of the game in English.
Include genre, main mechanics, and platform.
Answer:""",
    
    """Question: Beatles Complete Scores [Sheet Music]
Context: Give a short, clear, and informative description of the product in English.
Include type of music, instruments, and difficulty level.
Answer:""",
"""Question: Atomic Habits
Context: Give a short, clear, and informative description of the book in English.
Include main content, target audience, and difficulty level.
Answer:""",
    
    """Question: The Pragmatic Programmer, 20th Anniversary Edition
Context: Give a short, clear, and informative description of the book in English.
Include main content, target audience, and difficulty level.
Answer:""",
    
    """Question: Inception [Blu-ray]
Context: Give a short, clear, and informative description of the movie in English.
Include genre, duration, format. Avoid reviews or newspaper quotes.
Answer:""",
    
    """Question: The Matrix [Blu-ray]
Context: Give a short, clear, and informative description of the movie in English.
Include genre, duration, format. Avoid reviews or newspaper quotes.
Answer:"""
]

#criar saídas
for prompt in prompts:
    output = gen(
        prompt,
        max_new_tokens=120,
        do_sample=False,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3
    )[0]["generated_text"]
    
    print("\n=== MODEL OUTPUT ===")
    print(output)
