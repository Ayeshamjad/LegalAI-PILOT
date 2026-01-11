"""
Simple evaluation script for ECHR2023 dataset
Run this after training to get final test results
"""

from utils import *
from dataloader import get_dataloader
from network import *

import torch
from transformers import AutoTokenizer
from tqdm import tqdm

# Configuration
PLM = 'nlpaueb/legal-bert-base-uncased'
dataset = '/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT/data/ECHR2023_ext'
model_path = '/home/osama/Desktop/Ayesha/PILOT_AI/pilot_best.pt'
batch_size = 8
max_seq_len = 512
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def evaluate_model():
    print("="*60)
    print("PILOT Model Evaluation on ECHR2023")
    print("="*60)

    # Load labels
    labels, laws = load_labels('/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT/data/ECHR2023/ECHR.json')
    id2label, label2id, label_num = get_label_id_map(labels)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(PLM)

    # Load test data
    print("\nLoading test data...")
    test_data = load_data( dataset + '/test.jsonl', tokenizer)
    data_num = len(test_data)
    print(f"Test samples: {data_num}")

    test_dataloader = get_dataloader(
        test_data,
        batch_size,
        max_seq_len,
        label2id,
        label_num,
        data_num,
        tokenizer,
        device
    )

    # Load model
    print(f"\nLoading model from {model_path}...")
    try:
        model = torch.load(model_path, map_location=device, weights_only=False)
        model.eval()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please train the model first using train.py")
        return

    # Run evaluation
    print("\nRunning evaluation...")
    pred = []
    gold = []

    with torch.no_grad():
        test_bar = tqdm(test_dataloader, desc="Evaluating")
        for batch_data in test_bar:
            predictions = model.predict(batch_data)
            pred.extend(predictions)
            gold.extend(batch_data['gold_labels'])

    # Compute metrics
    print("\n" + "="*60)
    print("RESULTS ON ECHR2023 TEST SET")
    print("="*60)

    article_scores = compute_article_performance(pred, gold)

    print(f'\n📊 Main Metrics (to compare with paper Table 1):')
    print(f'  Micro F1:       {article_scores["micro_f1_score"]:.3f}  (Paper: 0.715)')
    print(f'  Micro Jaccard:  {article_scores["micro_jaccard_score"]:.3f}  (Paper: 0.557)')
    print(f'  Micro PR-AUC:   {article_scores["micro_PRAUC"]:.3f}  (Paper: 0.543)')
    print(f'  Micro ROC-AUC:  {article_scores["micro_roc_auc_score"]:.3f}  (Paper: 0.831)')

    print(f'\n📈 Additional Metrics:')
    print(f'  Macro F1:       {article_scores["macro_f1_score"]:.3f}')
    print(f'  Precision:      {article_scores["precision_score"]:.3f}')
    print(f'  Recall:         {article_scores["recall_score"]:.3f}')
    print(f'  Hamming Loss:   {article_scores["hamming_loss"]:.3f}')

    print(f'\n📋 Detailed Classification Report:')
    print(article_scores['cls_report'])

    print("\n" + "="*60)
    print("Evaluation complete!")
    print("="*60)

    # Save results to file
    results_file = '/home/osama/Desktop/Ayesha/PILOT_AI/Legal-AI-PILOT/echr_test_results.txt'
    with open(results_file, 'w') as f:
        f.write("PILOT Evaluation Results on ECHR2023\n")
        f.write("="*60 + "\n\n")
        f.write(f'Micro F1:       {article_scores["micro_f1_score"]:.3f}\n')
        f.write(f'Micro Jaccard:  {article_scores["micro_jaccard_score"]:.3f}\n')
        f.write(f'Micro PR-AUC:   {article_scores["micro_PRAUC"]:.3f}\n')
        f.write(f'Micro ROC-AUC:  {article_scores["micro_roc_auc_score"]:.3f}\n\n')
        f.write("Detailed Report:\n")
        f.write(article_scores['cls_report'])

    print(f"\n✅ Results saved to: {results_file}")

    return article_scores

if __name__ == '__main__':
    evaluate_model()
