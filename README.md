# Tech Challenge - Fine-Tuning de Foundation Model com AmazonTitles-1.3MM

Este projeto faz parte do **Tech Challenge**, que engloba conhecimentos de todas as disciplinas da fase. O objetivo é executar o **fine-tuning de um foundation model** (GPT-2 neste caso) utilizando o dataset **The AmazonTitles-1.3MM**, permitindo gerar descrições de produtos a partir de títulos fornecidos pelos usuários.

---

## 👂 Estrutura do Projeto

```
.
├── src/
│   ├── baseline_inference.py    # Teste inicial do modelo antes do fine-tuning
│   ├── eval.py                  # Avaliação do modelo usando métricas como ROUGE
│   ├── prepare_dataset/         # Pré-processamento e limpeza do dataset
│   └── sft_lora.py              # Treinamento do modelo com LoRA (fine-tuning)
├── data/
│   ├── trn.json.gz              # Dataset original (compactado)
│   └── train_prepared.jsonl     # Dataset processado para treinamento
├── outputs/
│   └── lora/                    # Checkpoints do modelo LoRA
└── README.md
```

---

## 📑 Descrição dos Scripts

### 1. `prepare_dataset/`
- Lê o dataset `trn.json.gz`.
- Limpa e normaliza títulos e descrições.
- Remove duplicatas.
- Gera prompts em inglês para o fine-tuning:

  ```text
  Question: <título>
  Context: Provide a short, clear, and informative product description in English.
  Answer:
  ```

- Salva o dataset processado em `train_prepared.jsonl`.

### 2. `sft_lora.py`
- Carrega o modelo base `GPT-2`.
- Aplica **LoRA** (Low-Rank Adaptation) para treinamento eficiente.
- Treina o modelo usando o dataset preparado.
- Parâmetros principais:
  - `batch_size=16`
  - `learning_rate=5e-4`
  - `epochs=1`
  - `fp16=True` (meia-precisão para GPU)
  - Salvamento a cada 500 steps
- Salva o modelo e tokenizer em `outputs/lora/lora_finetuned` e `outputs/lora/tokenizer`.

### 3. `baseline_inference.py`
- Carrega o modelo base.
- Configura pipeline de geração de texto para testar o desempenho inicial antes do fine-tuning.
- Gera saídas a partir de prompts de teste.

### 4. `eval.py`
- Avalia o modelo treinado utilizando métricas como **ROUGE**.
- Compara saídas geradas com referências para medir qualidade do fine-tuning.

---

## ⚙️ Como Executar

### 0. Preparar dataset
1. Baixe o arquivo **Dataset AmazonTitles-1.3MM**: [Download](https://drive.google.com/file/d/12zH4mL2RX8iSvH0VCNnd3QxO4DzuHWnK/view)  
2. Crie a pasta `data/` no projeto e coloque o arquivo **trn.json.gz** dentro dela.

### 1. Processar dataset
```bash
python src/prepare_dataset/prepare_dataset.py --input data/trn.json.gz --output data/train_prepared.jsonl
```

### 2. Treinar modelo com LoRA
```bash
python src/sft_lora.py
```

### 3. Testar baseline do modelo
```bash
python src/baseline_inference.py
```

### 4. Avaliar modelo
```bash
python src/eval.py
```

---

## 🧠 Requisitos

- Python >= 3.9
- Bibliotecas:
  ```bash
  pip install torch transformers peft datasets tqdm evaluate
  ```
- GPU recomendada para treinamento rápido.

---

## 🧠 Fluxo de Trabalho do Tech Challenge

1. **Escolha do Dataset**: `AmazonTitles-1.3MM` com títulos e descrições de produtos.
2. **Preparação do Dataset**: limpeza, normalização, deduplicação e criação de prompts em inglês.
3. **Teste Inicial do Modelo**: gerar texto com modelo base antes do fine-tuning.
4. **Fine-Tuning**: treinar o modelo com LoRA utilizando dataset preparado.
5. **Geração de Respostas**: receber perguntas do usuário e gerar respostas baseadas nos dados do fine-tuning.

---

## 🎯 Entregáveis Esperados

- Documento detalhando a seleção e preparação do dataset.
- Código-fonte do processo de fine-tuning com parâmetros e ajustes.
- Vídeo demonstrando o modelo gerando respostas a partir de perguntas do usuário usando o contexto aprendido.

---

## 🔗 Links Úteis

- Dataset AmazonTitles-1.3MM: [Download](https://drive.google.com/file/d/12zH4mL2RX8iSvH0VCNnd3QxO4DzuHWnK/view)
- Transformers Documentation: [Hugging Face](https://huggingface.co/docs/transformers/index)
- PEFT (LoRA) Documentation: [Hugging Face PEFT](https://huggingface.co/docs/peft/index)

---

## ✅ Observações

- O projeto utiliza **LoRA** para reduzir o custo de treinamento e acelerar a convergência.
- As descrições geradas são em inglês para manter consistência e compatibilidade com datasets internacionais.
- O pipeline inclui limpeza automática de HTML, normalização de unidades e remoção de duplicatas.
