import torch
from transformers import BertForSequenceClassification, AutoTokenizer
import os

# 日本語特化モデルとトークナイザーのロード
# train_japanese.pyで保存した日本語特化モデルのディレクトリを指定
model_dir = "../model/final_model_japanese"

# ディレクトリが空かどうかを確認する関数
def is_dir_empty(path):
    if not os.path.exists(path):
        return True
    with os.scandir(path) as it:
        if any(it):
            return False
    return True

if is_dir_empty(model_dir):
    print(f"エラー: '{model_dir}' 日本語特化モデルが見つかりません。")
    print("以下の手順でモデルを作成してください：")
    print("1. cd datasets/codes && python load_amazon.py")
    print("2. cd ../../model && python train_japanese.py")
    exit(1)

# 日本語特化BERTモデルとトークナイザーをロード
loaded_model = BertForSequenceClassification.from_pretrained(model_dir)
tokenizer = AutoTokenizer.from_pretrained(model_dir)

# GPUが利用可能ならモデルをGPUに移動
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loaded_model.to(device)
loaded_model.eval() # 推論モードに設定

print("📱 必殺評価人 - 日本語レビュー評価システム")
print("🇯🇵 日本語特化モデル（cl-tohoku/bert-base-japanese-v2）をロードしました。\n")

# --- 予測関数の定義 ---
def predict_review_sentiment(review_text):
    # テキストをトークン化し、モデルの入力形式に変換
    inputs = tokenizer(review_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    
    # データをGPUに移動
    new_inputs = {}
    for k, v in inputs.items():
        new_inputs[k] = v.to(device)
    inputs = new_inputs
    
    # 勾配計算を無効化し、予測を実行
    with torch.no_grad():
        outputs = loaded_model(**inputs)
        
    # ロジットから最も高いスコアを持つクラスIDを取得
    predicted_class_id = outputs.logits.argmax().item()
    
    # クラスIDは0から始まるため、+1して星評価に変換
    predicted_star_rating = predicted_class_id + 1
    
    # 信頼度も取得
    probabilities = torch.softmax(outputs.logits, dim=-1)
    confidence = probabilities.max().item()
    
    return predicted_star_rating, confidence

# --- 予測の実行 ---
print("日本語レビューを入力してください ('exit'で終了):")
print("例: この商品は素晴らしい品質で、とても満足しています。")
print("---")

while True:
    review = input("📝 レビュー > ")
    if review.lower() == 'exit':
        print("ありがとうございました！")
        break
    
    if not review.strip():
        print("レビューを入力してください。")
        continue
    
    try:
        predicted_rating, confidence = predict_review_sentiment(review)
        
        print(f"\n🌟 予測された星評価: {predicted_rating}つ星")
        print(f"🎯 信頼度: {confidence:.2%}")
        
        # 評価コメント
        if predicted_rating >= 4:
            print("😊 ポジティブなレビューですね！")
        elif predicted_rating == 3:
            print("😐 中立的なレビューのようです。")
        else:
            print("😔 ネガティブなレビューのようです。")
            
        print("---\n")
        
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        print("別のレビューを試してください。\n")