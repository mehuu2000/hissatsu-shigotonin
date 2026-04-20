import os 
from datasets import load_from_disk
from transformers import AutoTokenizer, BertForSequenceClassification, TrainingArguments, Trainer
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

# 翻訳済み統合データセットのパスを定義
datasets_path = "../datasets/store/processed"

translated_train_path = os.path.join(datasets_path, "train", "all_japanese_translated")
translated_validation_path = os.path.join(datasets_path, "validation", "all_japanese_translated")

# 翻訳済み統合データセットを読み込み
print("翻訳済み統合データセット（英→日 + 日本語Amazon）を読み込み中...")
if not os.path.exists(translated_train_path) or not os.path.exists(translated_validation_path):
    print("❌ 翻訳済みデータが見つかりません。")
    print("先に translate_and_load.py を実行してください。")
    exit(1)

train_dataset = load_from_disk(translated_train_path)
validation_dataset = load_from_disk(translated_validation_path)
print("翻訳済み統合データセットの読み込みが完了しました。\n")

print(f"📊 統合データセット情報:")
print(f"   訓練データの数: {len(train_dataset)}")
print(f"   検証データの数: {len(validation_dataset)}")

# ラベル分布を確認
print("\n📈 訓練データのラベル分布:")
label_counts = {}
for label in train_dataset['label']:
    label_counts[label] = label_counts.get(label, 0) + 1
for label in sorted(label_counts.keys()):
    print(f"ラベル {label} ({label+1}つ星): {label_counts[label]}件")

# モデルのロード
print("\n🤖 日本語特化BERTモデルをロード中...")
model_name = "cl-tohoku/bert-base-japanese-v2"  # 日本語BERT
num_labels = 5 # 星評価1〜5
print(f"使用するモデル: {model_name} | ラベル数: {num_labels}")

model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

# モデルをGPUに移動
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 翻訳版専用結果ディレクトリを作成
os.makedirs("./results_translated", exist_ok=True)

# 学習引数の設定（翻訳済み大規模データ用）
args = TrainingArguments(
    output_dir="./results_translated",        # 翻訳版専用結果保存先
    num_train_epochs=4,                       # データが多いのでエポック数を減らす
    per_device_train_batch_size=24,           # バッチサイズ調整
    per_device_eval_batch_size=48,            # 評価用バッチサイズ
    learning_rate=1e-5,                       # 大規模データ用に学習率を下げる
    weight_decay=0.01,                        # 正則化
    logging_dir="./logs_translated",          # ログ保存先
    logging_steps=50,                         # ログ出力頻度
    eval_strategy="steps",                    # ステップ単位で評価
    eval_steps=200,                           # 評価実行頻度
    save_steps=400,                           # チェックポイント保存頻度
    save_total_limit=3,                       # 保存するチェックポイント数
    load_best_model_at_end=True,             # 最良モデルをロード
    metric_for_best_model="eval_accuracy",    # 最良モデルの判定指標
    greater_is_better=True,                   # スコアが高い方が良い
    warmup_steps=500,                         # ウォームアップステップ
    fp16=True,                                # 混合精度学習
    dataloader_num_workers=2,                 # データローダーの並列数
    remove_unused_columns=False,
)

# 評価メトリクスを定義
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'f1': f1,
    }

# Trainerを初期化
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    compute_metrics=compute_metrics,
)

print("🚀 翻訳済み統合データセットでのトレーニングを開始します...")
print(f"💡 設定:")
print(f"   - データ: 英語→日本語翻訳 + 日本語Amazon")
print(f"   - モデル: {model_name}")
print(f"   - エポック: {args.num_train_epochs}")
print(f"   - バッチサイズ: {args.per_device_train_batch_size}")
print(f"   - 学習率: {args.learning_rate}")
print(f"   - 結果保存先: {args.output_dir}")

# トレーニング実行
try:
    trainer.train()
    print("✅ トレーニングが完了しました！")
except Exception as e:
    print(f"❌ トレーニング中にエラーが発生: {e}")
    exit(1)

# 最終評価
print("📊 最終評価を実行中...")
eval_result = trainer.evaluate()

print("🎯 最終評価結果:")
for key, value in eval_result.items():
    if isinstance(value, float):
        print(f"   {key}: {value:.4f}")
    else:
        print(f"   {key}: {value}")

# 最終的なモデルを保存
final_model_path = "./final_model_translated"
print(f"💾 最終モデルを '{final_model_path}' に保存中...")
model.save_pretrained(final_model_path)

# トークナイザーも一緒に保存
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.save_pretrained(final_model_path)

print("🎉 翻訳済み統合データでのトレーニングが全て完了しました！")
print(f"📈 期待される効果:")
print(f"   - データ量増加による汎化性能向上")
print(f"   - 言語統一による一貫性向上")
print(f"   - 多様なドメイン（薬品、アプリ、レストラン等）の学習")

print(f"\n💡 推論アプリでテストする場合:")
print(f"   model_dir を '{final_model_path}' に変更してください")