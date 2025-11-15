from evaluate import load
rouge = load("rouge")
preds = ["texto gerado pelo modelo"]  
refs = ["texto verdadeiro para comparar"]  
res = rouge.compute(predictions=preds, references=refs)
print(res)
