import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import glob
from pathlib import Path

# ページ設定
st.set_page_config(
    page_title="必殺評価人 - 学習結果ダッシュボード",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# メインタイトル
st.title("📊 必殺評価人 - 学習結果ダッシュボード")
st.markdown("---")

# サイドバー
st.sidebar.title("🔧 設定")
st.sidebar.markdown("### データ選択")

# 結果ディレクトリの確認
results_dir = Path("./model/results_japanese_v2")
if not results_dir.exists():
    # modelディレクトリ内で実行されている場合
    results_dir = Path("./results_japanese_v2")
    if not results_dir.exists():
        st.error("❌ `results_japanese` ディレクトリが見つかりません。`model` ディレクトリ内でアプリを実行してください。")
        st.stop()

# チェックポイントの一覧を取得
checkpoint_dirs = [d for d in results_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")]
checkpoint_dirs.sort(key=lambda x: int(x.name.split("-")[1]))

if not checkpoint_dirs:
    st.error("❌ チェックポイントディレクトリが見つかりません。")
    st.stop()

# データ読み込み関数
@st.cache_data
def load_training_data():
    """最新チェックポイントから学習データを読み込み（シンプル版）"""
    if not checkpoint_dirs:
        return None
    
    # 最新のチェックポイントのみを取得
    latest_checkpoint_dir = checkpoint_dirs[-1]  # ソート済みなので最後が最新
    trainer_state_path = latest_checkpoint_dir / "trainer_state.json"
    
    if trainer_state_path.exists():
        try:
            with open(trainer_state_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            checkpoint_num = int(latest_checkpoint_dir.name.split("-")[1])
            data['checkpoint'] = checkpoint_num
            return data
            
        except Exception as e:
            st.error(f"⚠️ 最新チェックポイント {latest_checkpoint_dir.name} の読み込みに失敗: {e}")
            return None
    
    st.error("❌ 最新チェックポイントにtrainer_state.jsonが見つかりません。")
    return None

@st.cache_data
def parse_log_history(latest_data):
    """ログ履歴をパースしてDataFrameに変換（シンプル版）"""
    if not latest_data:
        return pd.DataFrame()
    
    # 最新データから履歴を取得
    log_history = latest_data.get('log_history', [])
    
    if not log_history:
        return pd.DataFrame()
    
    # DataFrameに変換
    df = pd.DataFrame(log_history)
    
    return df

# データの読み込み
with st.spinner("📁 学習データを読み込み中..."):
    latest_data = load_training_data()
    log_df = parse_log_history(latest_data)

if latest_data and not log_df.empty:
    # サイドバーに学習情報を表示
    st.sidebar.markdown("### 📊 学習結果サマリー")
    
    # チェックポイント情報
    st.sidebar.info(f"**チェックポイント**: checkpoint-{latest_data['checkpoint']}")
    st.sidebar.info(f"**エポック**: {latest_data.get('epoch', 'N/A'):.2f}")
    st.sidebar.info(f"**ステップ数**: {latest_data.get('global_step', 'N/A'):,}")
    
    # 最良モデル情報
    if 'best_model_checkpoint' in latest_data:
        st.sidebar.success(f"**最良モデル**: {latest_data['best_model_checkpoint']}")
    if 'best_metric' in latest_data:
        st.sidebar.success(f"**最高精度**: {latest_data['best_metric']:.3f} ({latest_data['best_metric']*100:.1f}%)")
    
    selected_data = latest_data  # 最新データを使用
    
    # メインコンテンツエリア
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "最終エポック", 
            f"{selected_data.get('epoch', 'N/A'):.2f}" if selected_data.get('epoch') else "N/A"
        )
    
    with col2:
        best_metric = selected_data.get('best_metric', 0)
        st.metric(
            "最高精度", 
            f"{best_metric:.3f}" if best_metric else "N/A"
        )
    
    with col3:
        total_steps = selected_data.get('global_step', 0)
        st.metric(
            "総学習ステップ数", 
            f"{total_steps:,}"
        )
    
    st.markdown("---")
    
    # タブレイアウト
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Loss曲線", "🎯 精度・F1スコア", "⚙️ 学習率・勾配", "📋 詳細情報"])
    
    with tab1:
        st.subheader("Training Loss の推移")
        
        if 'loss' in log_df.columns:
            # Loss曲線のプロット
            fig = go.Figure()
            
            loss_data = log_df[log_df['loss'].notna()]
            
            fig.add_trace(go.Scatter(
                x=loss_data['step'],
                y=loss_data['loss'],
                mode='lines',
                name='Training Loss',
                line=dict(color='#1f77b4', width=2)
            ))
            
            fig.update_layout(
                title="Training Loss の推移",
                xaxis_title="ステップ",
                yaxis_title="Loss",
                hovermode='x unified',
                template='plotly_white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # 統計情報
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("最初のLoss", f"{loss_data['loss'].iloc[0]:.4f}")
            with col2:
                st.metric("最終Loss", f"{loss_data['loss'].iloc[-1]:.4f}")
            with col3:
                improvement = loss_data['loss'].iloc[0] - loss_data['loss'].iloc[-1]
                st.metric("改善度", f"{improvement:.4f}")
        else:
            st.warning("⚠️ Loss データが見つかりません。")
    
    with tab2:
        st.subheader("精度とF1スコアの推移")
        
        eval_data = log_df[log_df['eval_accuracy'].notna()] if 'eval_accuracy' in log_df.columns else pd.DataFrame()
        
        if not eval_data.empty:
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Accuracy の推移', 'F1-Score の推移'),
                vertical_spacing=0.1
            )
            
            # Accuracy
            fig.add_trace(
                go.Scatter(
                    x=eval_data['epoch'],
                    y=eval_data['eval_accuracy'],
                    mode='lines+markers',
                    name='Accuracy',
                    line=dict(color='#2ca02c', width=3),
                    marker=dict(size=8)
                ),
                row=1, col=1
            )
            
            # F1-Score
            if 'eval_f1' in eval_data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=eval_data['epoch'],
                        y=eval_data['eval_f1'],
                        mode='lines+markers',
                        name='F1-Score',
                        line=dict(color='#ff7f0e', width=3),
                        marker=dict(size=8)
                    ),
                    row=2, col=1
                )
            
            fig.update_xaxes(title_text="エポック", row=2, col=1)
            fig.update_yaxes(title_text="Accuracy", row=1, col=1)
            fig.update_yaxes(title_text="F1-Score", row=2, col=1)
            
            fig.update_layout(
                height=600,
                showlegend=False,
                template='plotly_white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # 最終結果
            col1, col2 = st.columns(2)
            with col1:
                final_acc = eval_data['eval_accuracy'].iloc[-1]
                st.metric("最終Accuracy", f"{final_acc:.4f}")
            with col2:
                if 'eval_f1' in eval_data.columns:
                    final_f1 = eval_data['eval_f1'].iloc[-1]
                    st.metric("最終F1-Score", f"{final_f1:.4f}")
        else:
            st.warning("⚠️ 評価データが見つかりません。")
    
    with tab3:
        st.subheader("学習率と勾配ノルムの推移")
        
        # 学習率とgradient norm両方があるデータ
        lr_grad_data = log_df[log_df['learning_rate'].notna() & log_df['grad_norm'].notna()] if 'learning_rate' in log_df.columns and 'grad_norm' in log_df.columns else pd.DataFrame()
        
        if not lr_grad_data.empty:
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('学習率の推移', '勾配ノルムの推移'),
                vertical_spacing=0.1
            )
            
            # 学習率
            fig.add_trace(
                go.Scatter(
                    x=lr_grad_data['step'],
                    y=lr_grad_data['learning_rate'],
                    mode='lines',
                    name='Learning Rate',
                    line=dict(color='#d62728', width=2)
                ),
                row=1, col=1
            )
            
            # 勾配ノルム
            fig.add_trace(
                go.Scatter(
                    x=lr_grad_data['step'],
                    y=lr_grad_data['grad_norm'],
                    mode='lines',
                    name='Gradient Norm',
                    line=dict(color='#9467bd', width=2)
                ),
                row=2, col=1
            )
            
            fig.update_xaxes(title_text="ステップ", row=2, col=1)
            fig.update_yaxes(title_text="Learning Rate", row=1, col=1)
            fig.update_yaxes(title_text="Gradient Norm", row=2, col=1)
            
            fig.update_layout(
                height=600,
                showlegend=False,
                template='plotly_white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ 学習率または勾配ノルムのデータが見つかりません。")
    
    with tab4:
        st.subheader("詳細情報")
        
        # 学習統計情報
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🏆 最良モデル情報")
            if 'best_model_checkpoint' in selected_data:
                st.info(f"**最良チェックポイント**: {selected_data['best_model_checkpoint']}")
            if 'best_metric' in selected_data:
                st.info(f"**最良精度**: {selected_data['best_metric']:.4f}")
            if 'best_global_step' in selected_data:
                st.info(f"**最良ステップ**: {selected_data['best_global_step']:,}")
        
        with col2:
            st.markdown("#### 📊 学習統計")
            if 'epoch' in selected_data:
                st.info(f"**完了エポック数**: {selected_data['epoch']:.2f}")
            if 'global_step' in selected_data:
                st.info(f"**総ステップ数**: {selected_data['global_step']:,}")
            if 'is_local_process_zero' in selected_data:
                st.info(f"**プロセス情報**: Local Process Zero = {selected_data['is_local_process_zero']}")
        
        # ログ履歴のサンプル表示
        st.markdown("#### 📋 最新のログ履歴（上位20件）")
        if not log_df.empty:
            display_df = log_df.tail(20).round(4)
            st.dataframe(display_df, use_container_width=True)
        
        # JSON生データの表示（折りたたみ形式）
        with st.expander("🔍 生データ（JSON）を表示"):
            st.json(selected_data)

else:
    st.error("❌ 学習データを読み込めませんでした。")
    st.markdown("""
    **確認項目:**
    - `model` ディレクトリ内でアプリを実行していますか？
    - `results_japanese` ディレクトリにチェックポイントが存在しますか？
    - `trainer_state.json` ファイルが各チェックポイントに存在しますか？
    """)

# フッター
st.markdown("---")
st.markdown("**必殺評価人** - レビュー評価AI学習ダッシュボード 📊")
