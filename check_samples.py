from datasets import load_from_disk
import os

# 英語データセットのサンプルを確認
print("=== 翻訳対象データのサンプル確認 ===\n")

datasets_info = [
    ("drug", "/home/hamada/project/hissatsu-shigotonin/datasets/store/raw/train/drug"),
    ("yelp", "/home/hamada/project/hissatsu-shigotonin/datasets/store/raw/train/yelp"),
    ("google_play", "/home/hamada/project/hissatsu-shigotonin/datasets/store/raw/train/google_play")
]

for name, path in datasets_info:
    if os.path.exists(path):
        try:
            data = load_from_disk(path)
            print(f"=== {name.upper()} レビューサンプル ===")
            print(f"データ数: {len(data)}件")
            
            for i in range(2):
                label = data['label'][i]
                text = data['text'][i][:120]
                print(f"ラベル {label} ({label+1}つ星): {text}...")
            
            print("-" * 60)
            print()
        except Exception as e:
            print(f"{name} データ読み込みエラー: {e}")
    else:
        print(f"{name} データが見つかりません: {path}")

print("これらの英語レビューを日本語に翻訳して学習データに追加します。")