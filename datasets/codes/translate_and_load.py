import os
from datasets import load_from_disk, load_dataset, ClassLabel, Dataset
from transformers import AutoTokenizer
import random
from googletrans import Translator
import time
import pandas as pd
from tqdm import tqdm

# 翻訳機能の設定
translator = Translator()

def translate_text(text, target_lang='ja', max_retries=3):
    """テキストを指定言語に翻訳する（リトライ機能付き）"""
    for attempt in range(max_retries):
        try:
            if len(text.strip()) == 0:
                return text
            
            # Google Translateの制限を避けるため少し待機
            time.sleep(0.1)
            
            result = translator.translate(text, dest=target_lang)
            return result.text
        except Exception as e:
            print(f"翻訳エラー (試行 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # 指数バックオフ
            else:
                print(f"翻訳に失敗しました。元のテキストを使用: {text[:50]}...")
                return text
    
    return text

def translate_dataset_batch(dataset, batch_size=10):
    """データセットをバッチ単位で翻訳"""
    translated_texts = []
    
    print(f"データセット翻訳を開始: {len(dataset)}件のレコード")
    
    for i in tqdm(range(0, len(dataset), batch_size)):
        batch_texts = dataset['text'][i:i+batch_size]
        batch_translated = []
        
        for text in batch_texts:
            translated_text = translate_text(text)
            batch_translated.append(translated_text)
        
        translated_texts.extend(batch_translated)
        
        # APIレート制限対策でバッチ間に待機
        if i + batch_size < len(dataset):
            time.sleep(1)
    
    return translated_texts

# データセットの設定
datasets_info = {
    'drug': {'path': 'drug_review_dataset', 'nickname': 'drug'},
    'google_play': {'path': 'SetFit/SentEval-CR', 'nickname': 'google_play'},
    'yelp': {'path': 'yelp_review_full', 'nickname': 'yelp'},
    'helpfulness': {'path': 'McAuley-Lab/Amazon-Reviews-2023', 'nickname': 'helpfulness'}
}

# 翻訳済みデータの保存先
translated_data_path = "../store/translated"
processed_dataset_path = "../store/processed"

isUpdate = False  # 翻訳済みデータを再作成する場合はTrueに設定

def is_dir_empty(path):
    if not os.path.exists(path):
        return True
    with os.scandir(path) as it:
        if any(it):
            return False
    return True

def process_and_translate_dataset(dataset_name, dataset_info):
    """個別データセットの処理と翻訳"""
    nickname = dataset_info['nickname']
    dataset_path = dataset_info['path']
    
    print(f"\n{'='*50}")
    print(f"🌐 {nickname} データセットの翻訳処理を開始")
    print(f"{'='*50}")
    
    # 翻訳済みデータの保存先
    train_translated_path = os.path.join(translated_data_path, "train", f"{nickname}_translated")
    validation_translated_path = os.path.join(translated_data_path, "validation", f"{nickname}_translated")
    
    # 既に翻訳済みか確認
    if not is_dir_empty(train_translated_path) and not is_dir_empty(validation_translated_path) and not isUpdate:
        print(f"✅ {nickname} は既に翻訳済みです。スキップします。")
        train_dataset_translated = load_from_disk(train_translated_path)
        validation_dataset_translated = load_from_disk(validation_translated_path)
        return train_dataset_translated, validation_dataset_translated
    
    # 元のデータセットを読み込み
    raw_train_path = os.path.join("../store/raw/train", nickname)
    raw_validation_path = os.path.join("../store/raw/validation", nickname)
    
    if is_dir_empty(raw_train_path) or is_dir_empty(raw_validation_path):
        print(f"❌ {nickname} の元データが見つかりません。先にデータをダウンロードしてください。")
        return None, None
    
    # 元データを読み込み
    train_dataset = load_from_disk(raw_train_path)
    validation_dataset = load_from_disk(raw_validation_path)
    
    print(f"📊 訓練データ: {len(train_dataset)}件, 検証データ: {len(validation_dataset)}件")
    
    # サンプリング（翻訳コスト削減のため）
    sample_size_train = min(2000, len(train_dataset))  # 最大2000件
    sample_size_val = min(200, len(validation_dataset))  # 最大200件
    
    if len(train_dataset) > sample_size_train:
        train_indices = random.sample(range(len(train_dataset)), sample_size_train)
        train_dataset = train_dataset.select(train_indices)
        print(f"🎯 訓練データを{sample_size_train}件にサンプリング")
    
    if len(validation_dataset) > sample_size_val:
        validation_indices = random.sample(range(len(validation_dataset)), sample_size_val)
        validation_dataset = validation_dataset.select(validation_indices)
        print(f"🎯 検証データを{sample_size_val}件にサンプリング")
    
    # 翻訳実行
    print("📝 訓練データの翻訳を開始...")
    train_translated_texts = translate_dataset_batch(train_dataset, batch_size=5)
    
    print("📝 検証データの翻訳を開始...")
    validation_translated_texts = translate_dataset_batch(validation_dataset, batch_size=5)
    
    # 翻訳済みデータセットを作成
    train_dataset_translated = Dataset.from_dict({
        'text': train_translated_texts,
        'label': train_dataset['label']
    })
    
    validation_dataset_translated = Dataset.from_dict({
        'text': validation_translated_texts, 
        'label': validation_dataset['label']
    })
    
    # ラベルをClassLabel型に変換
    try:
        train_dataset_translated = train_dataset_translated.cast_column('label', ClassLabel(num_classes=5, names=['0', '1', '2', '3', '4']))
        validation_dataset_translated = validation_dataset_translated.cast_column('label', ClassLabel(num_classes=5, names=['0', '1', '2', '3', '4']))
    except Exception as e:
        print(f"ClassLabel変換エラー: {e}")
    
    # 翻訳済みデータを保存
    os.makedirs(os.path.dirname(train_translated_path), exist_ok=True)
    os.makedirs(os.path.dirname(validation_translated_path), exist_ok=True)
    
    train_dataset_translated.save_to_disk(train_translated_path)
    validation_dataset_translated.save_to_disk(validation_translated_path)
    
    print(f"💾 翻訳済み{nickname}データを保存しました")
    print(f"   訓練: {train_translated_path}")
    print(f"   検証: {validation_translated_path}")
    
    return train_dataset_translated, validation_dataset_translated

def main():
    """メイン処理：全データセットの翻訳とトークン化"""
    print("🚀 英語データセット → 日本語翻訳処理を開始")
    print("⚠️  注意: Google Translate APIを使用します。大量データの翻訳には時間がかかります。")
    
    # googletransライブラリの確認
    try:
        test_result = translator.translate("Hello", dest='ja')
        print(f"✅ 翻訳機能確認完了: {test_result.text}")
    except Exception as e:
        print(f"❌ 翻訳機能エラー: {e}")
        print("pip install googletrans==4.0.0rc1 を実行してください")
        return
    
    # 各データセットを処理
    all_train_datasets = []
    all_validation_datasets = []
    
    for dataset_name, dataset_info in datasets_info.items():
        train_data, val_data = process_and_translate_dataset(dataset_name, dataset_info)
        if train_data is not None and val_data is not None:
            all_train_datasets.append(train_data)
            all_validation_datasets.append(val_data)
    
    if not all_train_datasets:
        print("❌ 翻訳するデータセットがありません。")
        return
    
    # 日本語Amazonデータも追加
    amazon_train_path = "../store/processed/train/amazon_japanese"
    amazon_val_path = "../store/processed/validation/amazon_japanese"
    
    if not is_dir_empty(amazon_train_path) and not is_dir_empty(amazon_val_path):
        print("📚 既存の日本語Amazonデータも統合します")
        amazon_train = load_from_disk(amazon_train_path)
        amazon_val = load_from_disk(amazon_val_path)
        all_train_datasets.append(amazon_train)
        all_validation_datasets.append(amazon_val)
    
    # 全データを統合
    print("🔗 全翻訳済みデータセットを統合中...")
    from datasets import concatenate_datasets
    
    combined_train = concatenate_datasets(all_train_datasets)
    combined_validation = concatenate_datasets(all_validation_datasets)
    
    print(f"📊 統合結果:")
    print(f"   訓練データ: {len(combined_train)}件")
    print(f"   検証データ: {len(combined_validation)}件")
    
    # 日本語特化BERTトークナイザーでトークン化
    print("🔤 日本語BERTトークナイザーでトークン化中...")
    model_name = "cl-tohoku/bert-base-japanese-v2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def tokenize_function(data):
        return tokenizer(data['text'], padding="max_length", truncation=True, max_length=512)
    
    tokenized_train = combined_train.map(tokenize_function, batched=True)
    tokenized_validation = combined_validation.map(tokenize_function, batched=True)
    
    # textカラムを削除
    tokenized_train = tokenized_train.remove_columns(['text'])
    tokenized_validation = tokenized_validation.remove_columns(['text'])
    
    # 統合データを保存
    combined_train_path = os.path.join(processed_dataset_path, "train", "all_japanese_translated")
    combined_validation_path = os.path.join(processed_dataset_path, "validation", "all_japanese_translated")
    
    os.makedirs(os.path.dirname(combined_train_path), exist_ok=True)
    os.makedirs(os.path.dirname(combined_validation_path), exist_ok=True)
    
    tokenized_train.save_to_disk(combined_train_path)
    tokenized_validation.save_to_disk(combined_validation_path)
    
    print("🎉 翻訳＆統合データセットの作成が完了しました！")
    print(f"💾 保存先:")
    print(f"   訓練: {combined_train_path}")
    print(f"   検証: {combined_validation_path}")
    
    # ラベル分布を表示
    print("\n📈 最終的なラベル分布:")
    label_counts = {}
    for label in tokenized_train['label']:
        label_counts[label] = label_counts.get(label, 0) + 1
    
    for label in sorted(label_counts.keys()):
        print(f"ラベル {label} ({label+1}つ星): {label_counts[label]}件")

if __name__ == "__main__":
    main()