"""Print the persisted, actually calculated evaluation metrics."""
import json
from ml.train_model import METRICS_PATH, train

def main():
    if not METRICS_PATH.exists(): train()
    metrics=json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    print("Data source:",metrics["data_source"])
    print("Accuracy:",round(metrics["accuracy"],4))
    print("Weighted F1:",round(metrics["weighted_f1"],4))
    print("Confusion matrix:")
    print(json.dumps(metrics["confusion_matrix"],indent=2))
if __name__=="__main__": main()
