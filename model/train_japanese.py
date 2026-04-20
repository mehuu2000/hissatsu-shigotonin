import os 
from datasets import load_from_disk, concatenate_datasets
from transformers import AutoTokenizer, BertForSequenceClassification, BertConfig, TrainingArguments, Trainer
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

# CUDA環境の基本確認
if torch.cuda.is_available():
    print(f"✅ CUDA利用可能 - GPU: {torch.cuda.get_device_name(0)}")
    print(f"🔋 GPU メモリ: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    torch.cuda.empty_cache()
    
    # RTX4070用メモリ設定
    if "RTX 4070" in torch.cuda.get_device_name(0):
        print("🎯 RTX 4070 検出 - 最適化設定を適用")
else:
    print("❌ CUDA利用不可")
    exit(1)

# メモリ監視関数
def print_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        print(f"🔋 GPU メモリ使用量: {allocated:.2f}GB (確保済み: {cached:.2f}GB)")

print_gpu_memory()

# 日本語データセット（Amazon JP）のパスのみを定義
datasets_path = "../datasets/store/processed"

amazon_train_path = os.path.join(datasets_path, "train", "amazon_japanese")
amazon_validation_path = os.path.join(datasets_path, "validation", "amazon_japanese")

# 日本語データセット（Amazon JP）のみを読み込み
print("日本語データセット（Amazon JP）を読み込み中...")
train_dataset = load_from_disk(amazon_train_path)
validation_dataset = load_from_disk(amazon_validation_path)
print("日本語データセットの読み込みが完了しました。\n")

print(f"訓練データの数: {len(train_dataset)}")
print(f"検証データの数: {len(validation_dataset)}")

# モデルのロード
print("日本語特化モデルをロード中...")
model_name = "cl-tohoku/bert-base-japanese-whole-word-masking"  # 日本語BERT
num_labels = 5 # 星評価1〜5

# 🎯 大規模データ用: ドロップアウト調整
print("🔧 100,000件大規模データ用のドロップアウト設定を適用中...")
config = BertConfig.from_pretrained(model_name)

# 大規模データでは正則化を軽減（データ自体が正則化効果）
config.hidden_dropout_prob = 0.1           # 大規模データ用に軽減 (0.2→0.1)
config.attention_probs_dropout_prob = 0.1   # 大規模データ用に軽減 (0.2→0.1)  
config.classifier_dropout = 0.2             # 軽減 (0.3→0.2)
config.num_labels = num_labels

print(f"   ✅ 隠れ層ドロップアウト: {config.hidden_dropout_prob} (大規模データ用)")
print(f"   ✅ アテンション層ドロップアウト: {config.attention_probs_dropout_prob}")
print(f"   ✅ 分類層ドロップアウト: {config.classifier_dropout}")

# カスタムコンフィグでモデル初期化
model = BertForSequenceClassification.from_pretrained(
    model_name, 
    config=config
)

print(f"使用するモデル: {model_name} | ラベル数: {num_labels}")

# モデルをGPUに移動
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 日本語専用結果ディレクトリを作成
os.makedirs("./results_japanese", exist_ok=True)

# 100,000件大規模データ最適化版の学習引数設定
print("🚀 100,000件大規模データ最適化版の学習設定を適用中...")
args = TrainingArguments(
    output_dir="./results_japanese_v2",     # 日本語専用結果保存先
    num_train_epochs=8,                  # エポック数増加（3→5）より深い学習
    per_device_train_batch_size=64,      # RTX4070最適化（メモリ安全な64）(一度に処理されるデータの数)
    per_device_eval_batch_size=96,       # 評価時は少し大きく（メモリ使用量少ない）
    learning_rate=2e-5,                  # 学習率をやや積極化（3e-5→2e-5）
    gradient_accumulation_steps=2,       # 勾配蓄積で実効バッチサイズ128（64×2）(勾配を2回分まとめてからモデルを更新する。モデルが安定する)
    warmup_steps=1000,                   # ウォームアップ増加（500→1000）安定した学習開始
    weight_decay=0.01,                   # 正則化を軽減
    
    # 大規模データ用評価・保存戦略
    evaluation_strategy="steps",         # ステップごとに評価
    eval_steps=500,                     # 評価頻度調整
    save_strategy="steps",               # ステップごとに保存
    save_steps=500,                     # 保存頻度調整
    
    # チェックポイント管理設定
    save_total_limit=3,                  # 保持するチェックポイント数の上限（最新3個のみ、ディスク容量節約）
    
    # モデル評価設定
    load_best_model_at_end=True,         # 学習終了時に最良モデルをロード
    metric_for_best_model="eval_accuracy", # 最良モデルの基準とする指標
    
    # 重要な最適化設定（デフォルトから変更が必要）
    fp16=True,                           # 混合精度を有効化（メモリ半減）
    gradient_checkpointing=True,         # メモリ節約
    dataloader_num_workers=0,            # WSL最適化(設定すれば何個のプロセスを並列で使用するかを設定)
    dataloader_pin_memory=False,         # WSL最適化
    
    # ログ設定
    logging_steps=500,                   # ログ頻度調整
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
    train_dataset = train_dataset,
    eval_dataset = validation_dataset,
    compute_metrics = compute_metrics,
)

# 学習実行
print("\n" + "="*70)
print("🚀 100,000件大規模データでの日本語特化学習を開始します...")
print("="*70)
print(f"� データ規模: {len(train_dataset):,}件 (大規模)")
print(f"�📋 学習ログ: ./results_japanese/checkpoint-*/trainer_state.json")
print(f"🎯 大規模データ最適化設定:")
print(f"   - バッチサイズ: {args.per_device_train_batch_size} (大規模用)")
print(f"   - 学習率: {args.learning_rate} (大規模用)")
print(f"   - エポック: {args.num_train_epochs} (効率化)")
print(f"   - ウォームアップ: {args.warmup_steps}ステップ")
print(f"   - 隠れ層ドロップアウト: 0.1 (軽減)")
print(f"   - 分類層ドロップアウト: 0.2 (軽減)")
print(f"   - Weight Decay: {args.weight_decay} (軽減)")
print(f"   - 評価頻度: {args.eval_steps}ステップごと")
print(f"🇯🇵 データセット: 日本語（Amazon JP）100,000件")
print(f"🔧 モデル: {model_name}")
print("="*70)

print()

trainer.train()
print("学習が完了しました。\n")

# 最終モデルの評価
print("モデルの評価を開始します...\n")
metrics = trainer.evaluate()
print("評価結果:\n, ", metrics)

# 混同行列の作成と表示
print("\n混同行列を生成中...\n")
predictions = trainer.predict(validation_dataset)
predicted_labels = np.argmax(predictions.predictions, axis=1)
true_labels = validation_dataset['label']

cm = confusion_matrix(true_labels, predicted_labels)
print("混同行列:\n", cm)
print(f"精度 (Accuracy): {metrics['eval_accuracy']:.4f}")
print(f"F1スコア (F1-Score): {metrics['eval_f1']:.4f}")

# 最終モデルとトークナイザーを保存
model_save_path = "./final_model_japanese"
print(f"\n最終日本語モデルを '{model_save_path}' に保存中...")

if not os.path.exists(model_save_path):
    os.makedirs(model_save_path, exist_ok=True)

# トークナイザーが必要なのでロード
tokenizer = AutoTokenizer.from_pretrained(model_name)

trainer.save_model(model_save_path)
tokenizer.save_pretrained(model_save_path)
print(f"最終日本語モデルとトークナイザーが'{model_save_path}'に保存されました。")
