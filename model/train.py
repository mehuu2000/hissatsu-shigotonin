import os 
from datasets import load_from_disk, concatenate_datasets
from transformers import AutoTokenizer, DistilBertForSequenceClassification, TrainingArguments, Trainer
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

# CUDA環境の基本確認
if torch.cuda.is_available():
    print(f"✅ CUDA利用可能 - GPU: {torch.cuda.get_device_name(0)}")
    torch.cuda.empty_cache()
else:
    print("❌ CUDA利用不可")
    exit(1)

# データセットのパスを定義
datasets_path = "../datasets/store/processed"

amazon_train_path = os.path.join(datasets_path, "train", "amazon")
amazon_validation_path = os.path.join(datasets_path, "validation", "amazon")

google_play_train_path = os.path.join(datasets_path, "train", "google_play")
google_play_validation_path = os.path.join(datasets_path, "validation", "google_play")

yelp_train_path = os.path.join(datasets_path, "train", "yelp")
yelp_validation_path = os.path.join(datasets_path, "validation", "yelp")

helpfulness_train_path = os.path.join(datasets_path, "train", "helpfulness")
helpfulness_validation_path = os.path.join(datasets_path, "validation", "helpfulness")

drag_train_path = os.path.join(datasets_path, "train", "drug")
drag_validation_path = os.path.join(datasets_path, "validation", "drug")

# データセット読み込み
print("データセットを読み込み中...")
amazon_train_dataset = load_from_disk(amazon_train_path)
amazon_validation_dataset = load_from_disk(amazon_validation_path)
google_play_train_dataset = load_from_disk(google_play_train_path)
google_play_validation_dataset = load_from_disk(google_play_validation_path)
yelp_train_dataset = load_from_disk(yelp_train_path)
yelp_validation_dataset = load_from_disk(yelp_validation_path)
helpfulness_train_dataset = load_from_disk(helpfulness_train_path)
helpfulness_validation_dataset = load_from_disk(helpfulness_validation_path)
drag_train_dataset = load_from_disk(drag_train_path)
drag_validation_dataset = load_from_disk(drag_validation_path)
print("データセットの読み込みが完了しました。\n")

# データセットを結合
print("データセットを結合中...")
combined_train_dataset = concatenate_datasets([
    amazon_train_dataset, 
    google_play_train_dataset,
    yelp_train_dataset,
    helpfulness_train_dataset,
    drag_train_dataset
])
combined_validation_dataset = concatenate_datasets([
    amazon_validation_dataset, 
    google_play_validation_dataset,
    yelp_validation_dataset,
    helpfulness_validation_dataset,
    drag_validation_dataset
])
print("データセットの結合が完了しました。\n")

print(f"訓練データの数: {len(combined_train_dataset)}")
print(f"検証データの数: {len(combined_validation_dataset)}")

# モデルのロード
print("モデルをロード中...")
model_name = "distilbert-base-multilingual-cased"
num_labels = 5 # 星評価1〜5
print(f"使用するモデル: {model_name} | ラベル数: {num_labels}")

model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

# モデルをGPUに移動
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 結果ディレクトリを確実に作成
os.makedirs("./results", exist_ok=True)

# 学習引数の設定（RTX 4070最適化版）
args = TrainingArguments(
    output_dir="./results",           # 学習結果（モデルの重みなど）の保存先
    num_train_epochs=4,               # 訓練エポック数
    per_device_train_batch_size=64,   # DistilBERT軽量化により大幅増量 (48→96)
    per_device_eval_batch_size=96,   # 評価時はさらに大きく (64→128)
    learning_rate=5e-4,               # バッチサイズ増加に合わせて調整 (4e-4→6e-4)
    gradient_accumulation_steps=1,    # 勾配蓄積は不要に (2→1)
    warmup_steps=200,                 # ウォームアップをさらに短縮 (300→200)
    weight_decay=0.01,                # 正則化
    evaluation_strategy="epoch",      # エポックごとに評価
    save_strategy="epoch",            # エポックごとに保存
    load_best_model_at_end=True,      # 学習終了時に最良モデルをロード
    metric_for_best_model="accuracy", # 最良モデルの基準とする指標
    fp16=True,                        # 混合精度を有効化
    bf16=False,                       # fp16使用時はbf16を無効化
    dataloader_num_workers=0,         # ワーカー数をさらに削減して安定性向上 (4→2)
    dataloader_pin_memory=False,      # メモリピニング有効化
    remove_unused_columns=True,       # 未使用列の削除
    ddp_find_unused_parameters=False, # DDP最適化
    use_cpu=False,                    # CPUを強制的に使用しない
    no_cuda=False,                    # CUDAを無効化しない
)

# 評価指標の計算関数を定義
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')

    return {
        'accuracy': accuracy,
        'f1': f1,
    }

# Trainerのインスタンス化
trainer = Trainer(
    args = args,
    model = model,
    train_dataset = combined_train_dataset,
    eval_dataset = combined_validation_dataset,
    compute_metrics = compute_metrics,
)

# 学習実行
print("学習を開始します...")
print(f"📋 学習ログは ./results/checkpoint-*/trainer_state.json に保存されます")
print(f"🎯 バッチサイズ: {args.per_device_train_batch_size} | 学習率: {args.learning_rate}")
print()
trainer.train()
print("学習が完了しました。\n")

# 最終モデルの評価
print("モデルの評価を開始します...\n")
metrics = trainer.evaluate()
print("評価結果:\n, ", metrics)

# 混同行列の作成と表示
print("\n混同行列を生成中...\n")
predictions = trainer.predict(combined_validation_dataset)
predicted_labels = np.argmax(predictions.predictions, axis=1)
true_labels = combined_validation_dataset['label']

cm = confusion_matrix(true_labels, predicted_labels)
print("混同行列:\n", cm)
print(f"精度 (Accuracy): {metrics['eval_accuracy']:.4f}")
print(f"F1スコア (F1-Score): {metrics['eval_f1']:.4f}")

# 最終モデルとトークナイザーを保存
model_save_path = "./final_model"
print(f"\n最終モデルを '{model_save_path}' に保存中...")

if not os.path.exists(model_save_path):
    os.makedirs(model_save_path, exist_ok=True)

# トークナイザーが必要なのでロード
tokenizer = AutoTokenizer.from_pretrained(model_name)

trainer.save_model(model_save_path)
tokenizer.save_pretrained(model_save_path)
print(f"最終モデルとトークナイザーが'{model_save_path}'に保存されました。")
