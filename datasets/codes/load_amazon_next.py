import os
import random
import re
import MeCab
from datasets import load_from_disk, ClassLabel
from transformers import AutoTokenizer

isUpdate = False

# --- ディレクトリ／パス設定 ---
datasets_name = "SetFit/amazon_reviews_multi_ja"
raw_dataset_path = "../store/raw"
processed_dataset_path = "../store/processed"
Nickname = "amazon_next"

train_path = os.path.join(raw_dataset_path, "train", Nickname)
validation_path = os.path.join(raw_dataset_path, "validation", Nickname)

tokenized_train_path = os.path.join(processed_dataset_path, "train", Nickname + "_japanese_next")
tokenized_validation_path = os.path.join(processed_dataset_path, "validation", Nickname + "_japanese_next")

# --- Mecab初期化（品詞取得用） ---
tagger = MeCab.Tagger("-Ochasen")

def get_pos_tokens(text):
    node = tagger.parseToNode(text)
    pos_tokens = []
    while node:
        if node.surface:
            pos = node.feature.split(",")[0]
            pos_tokens.append(f"{node.surface}_{pos}")
        node = node.next
    return pos_tokens

def calc_sentiment(text):
    pos_words = ["良い", "最高", "おすすめ", "便利", "嬉しい"]
    neg_words = ["悪い", "最悪", "不便", "困る", "嫌"]
    score = sum([1 for w in pos_words if w in text]) - sum([1 for w in neg_words if w in text])
    return score

def count_emoji(text):
    return len(re.findall(r'[^\w\s,.!?]', text))

# --- データセット読み込み ---
train_dataset = load_from_disk(train_path)
validation_dataset = load_from_disk(validation_path)

print("データセット読み込み完了")
print(f"訓練データ: {len(train_dataset)}, 検証データ: {len(validation_dataset)}\n")

# --- サンプリング ---
target_train_size = 20000
target_validation_size = 200

sampled_train_indices = []
sampled_validation_indices = []

for label_id in range(5):
    # 訓練データから各ラベルを抽出してランダムサンプリング
    train_indices = [i for i, l in enumerate(train_dataset['label']) if l == label_id]
    validation_indices = [i for i, l in enumerate(validation_dataset['label']) if l == label_id]
    
    random.shuffle(train_indices)
    random.shuffle(validation_indices)
    
    sampled_train_indices.extend(train_indices[:target_train_size])
    sampled_validation_indices.extend(validation_indices[:target_validation_size])

train_dataset = train_dataset.select(sampled_train_indices)
validation_dataset = validation_dataset.select(sampled_validation_indices)

print(f"サンプリング後 - 訓練データ: {len(train_dataset)}, 検証データ: {len(validation_dataset)}\n")

# --- データセットに特徴量列を追加 ---
def add_features(example):
    example['text_pos'] = " ".join(get_pos_tokens(example['text']))
    example['sentiment_score'] = calc_sentiment(example['text'])
    example['emoji_count'] = count_emoji(example['text'])
    return example

print("特徴量追加中...")
train_dataset = train_dataset.map(add_features, num_proc=1)
validation_dataset = validation_dataset.map(add_features, num_proc=1)
print("特徴量追加完了\n")

# --- BERTトークナイザー ---
model_name = "cl-tohoku/bert-base-japanese-whole-word-masking"
tokenizer = AutoTokenizer.from_pretrained(model_name)
max_length = tokenizer.model_max_length
if max_length > 1024:
    max_length = 512

# --- トークナイズ関数 ---
def tokenize_function(data):
    return tokenizer(data['text_pos'], padding="max_length", truncation=True, max_length=max_length)

print("トークン化中...")
tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
tokenized_validation_dataset = validation_dataset.map(tokenize_function, batched=True)
print("トークン化完了\n")

# 不要な列を削除
tokenized_train_dataset = tokenized_train_dataset.remove_columns(['text', 'text_pos'])
tokenized_validation_dataset = tokenized_validation_dataset.remove_columns(['text', 'text_pos'])
print("不要な列を削除しました\n")

# --- 保存 ---
os.makedirs(processed_dataset_path, exist_ok=True)
tokenized_train_dataset.save_to_disk(tokenized_train_path)
tokenized_validation_dataset.save_to_disk(tokenized_validation_path)

print("特徴量付きトークン化データを保存完了")
print(f"訓練データ: {len(tokenized_train_dataset)}, 検証データ: {len(tokenized_validation_dataset)}")
