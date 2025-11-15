import json, os, re, gzip, argparse
from tqdm import tqdm

INPUT = "data/trn.json.gz"
OUTPUT = "data/train_prepared.jsonl"

#Limpar o texto
def clean(text):
    """Clean text by removing HTML tags, HTML entities, extra spaces, and fixing units."""
    if text is None:
        return ""
    text = re.sub(r"<.*?>", "", text)  # remove HTML tags
    text = re.sub(r"&[a-zA-Z#0-9]+;", " ", text)  # remove HTML entities
    text = re.sub(r"\b([0-9]+)\s?(cm|mm|kg|g|inches|inch|oz)\b", r"\1 \2", text)  # fix units spacing
    text = re.sub(r"\s+", " ", text).strip()  # normalize whitespace
    return text

#Descompactar e ler linha por linha
def process_jsonl_gz(path, max_items=None):
    """Process a gzipped JSONL dataset and yield items with prompts in English."""
#Evitar Duplicação    
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_items and i >= max_items:
                break
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            title = clean(item.get("title", ""))
            content = clean(item.get("content", ""))

            if not title or not content:
                continue
            unique_key = (title[:100] + content[:100])
            if unique_key in seen:
                continue
            seen.add(unique_key)
#Gerar Prompt em Inglês
            instr = (
                f"Question: {title}\n"
                f"Context: Provide a short, clear, and informative product description in English.\n"
                f"Answer:"
            )
            yield {"instruction": instr, "output": content}
#Permite rodar o script pelo terminal com argumentos personalizados/ útil para testar só uma parte do dataset.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=INPUT, help="Path to input gzipped JSONL file")
    parser.add_argument("--output", default=OUTPUT, help="Path to output JSONL file")
    parser.add_argument("--max_items", type=int, default=None, help="Maximum number of items to process")
    args = parser.parse_args()
#Criar diretório de saída se não existir
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print(f"📂 Lendo dataset compactado: {args.input}")
#Gerar dataset limpo
    gen = process_jsonl_gz(args.input, max_items=args.max_items)
    print(f"💾 Gerando dataset limpo em: {args.output}")
    with open(args.output, "w", encoding="utf-8") as out:
        for item in tqdm(gen, desc="Processing"):
            out.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("\n✅ Dataset limpo e salvo com sucesso!")
    print(f"Final file: {args.output}")
#Permitir execução diretamente pelo terminal
if __name__ == "__main__":
    main()
