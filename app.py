import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pickle
from pathlib import Path

st.set_page_config(page_title="Dự báo Lỗi Sản xuất AI4I 2020", layout="wide", initial_sidebar_state="collapsed")

COLORS = {
    'primary': '#4F6367',
    'secondary': '#EEF5DB',
    'accent': '#FE5F55'
}

st.markdown(f"""
    <style>
        * {{
            margin: 0;
            padding: 0;
        }}
        
        html, body, [class*="css"] {{
            font-family: 'Segoe UI', 'Arial', sans-serif;
        }}
        
        .main {{
            background: linear-gradient(135deg, {COLORS['secondary']} 0%, #f5f5f5 100%);
            padding: 2rem;
        }}
        
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {COLORS['primary']} 0%, #3a4249 100%);
            color: white;
        }}
        
        [data-testid="stSidebar"] * {{
            color: white;
        }}
        
        h1 {{
            color: {COLORS['primary']};
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
            letter-spacing: -0.5px;
        }}
        
        h2 {{
            color: {COLORS['primary']};
            font-size: 1.8rem;
            font-weight: 600;
            margin-top: 2rem;
            margin-bottom: 1rem;
            border-bottom: 3px solid {COLORS['accent']};
            padding-bottom: 0.5rem;
        }}
        
        h3 {{
            color: {COLORS['primary']};
            font-size: 1.3rem;
            font-weight: 600;
            margin-top: 1.2rem;
        }}
        
        [data-testid="metric-container"] {{
            background: linear-gradient(135deg, white 0%, {COLORS['secondary']} 100%);
            border-left: 4px solid {COLORS['accent']};
            border-radius: 8px;
            padding: 1.2rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        
        [data-testid="stMetricLabel"] {{
            color: {COLORS['primary']};
            font-size: 0.9rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        
        [data-testid="stMetricValue"] {{
            color: {COLORS['accent']};
            font-size: 1.8rem;
            font-weight: 700;
        }}
        
        [data-testid="stDataFrame"] {{
            background: white;
            border-radius: 8px;
            border: 1px solid #e0e0e0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        
        .info-box {{
            background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%);
            border-left: 4px solid {COLORS['primary']};
            border-radius: 8px;
            padding: 1.2rem;
            margin: 1rem 0;
        }}
        
        .warning-box {{
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            border-radius: 6px;
            padding: 1rem;
            color: #662f00;
            margin: 1rem 0;
        }}
        
        .success-box {{
            background: #d4edda;
            border-left: 4px solid #28a745;
            border-radius: 6px;
            padding: 1rem;
            color: #0b3620;
            margin: 1rem 0;
        }}
        
        hr {{
            border: none;
            border-top: 2px solid {COLORS['accent']};
            margin: 2rem 0;
            opacity: 0.3;
        }}
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def load_dataset():
    try:
        df = pd.read_csv('data/raw/ai4i2020.csv')
        return df
    except:
        return None


@st.cache_data
def load_data():
    data = {}
    
    tables_dir = Path('outputs/tables')
    if tables_dir.exists():
        for csv_file in tables_dir.glob('*.csv'):
            data[csv_file.stem] = pd.read_csv(csv_file)
    
    return data


def plot_classification_results(df_cls):
    fig = px.bar(df_cls, x='Model', y=['Accuracy', 'F1', 'PR_AUC', 'ROC_AUC'],
                 barmode='group', title='Hiệu suất so sánh các mô hình phân loại',
                 color_discrete_sequence=[COLORS['primary'], COLORS['accent'], '#8B7D6B', '#D4A574'])
    
    fig.update_layout(
        plot_bgcolor=COLORS['secondary'],
        paper_bgcolor=COLORS['secondary'],
        font=dict(color=COLORS['primary'], size=12),
        hovermode='x unified',
        title_font_size=18,
        title_font_color=COLORS['primary'],
        xaxis_title='Mô hình',
        yaxis_title='Điểm số',
        height=500
    )
    
    return fig


def plot_regression_results(df_reg):
    fig = px.bar(df_reg, x='Model', y=['MAE', 'RMSE', 'R2'],
                 barmode='group', title='Hiệu suất so sánh các mô hình hồi quy',
                 color_discrete_sequence=[COLORS['primary'], COLORS['accent'], '#8B7D6B'])
    
    fig.update_layout(
        plot_bgcolor=COLORS['secondary'],
        paper_bgcolor=COLORS['secondary'],
        font=dict(color=COLORS['primary'], size=12),
        title_font_size=18,
        title_font_color=COLORS['primary'],
        xaxis_title='Mô hình',
        yaxis_title='Chỉ số',
        height=500
    )
    
    return fig


def plot_cluster_profiles(cluster_profile):
    fig = px.bar(cluster_profile, x='Cluster', y=['FailureRate', 'MeanToolWear'],
                 barmode='group', title='Phân tích theo cụm máy',
                 color_discrete_sequence=[COLORS['accent'], COLORS['primary']])
    
    fig.update_layout(
        plot_bgcolor=COLORS['secondary'],
        paper_bgcolor=COLORS['secondary'],
        font=dict(color=COLORS['primary'], size=12),
        title_font_size=18,
        title_font_color=COLORS['primary'],
        xaxis_title='Cụm',
        yaxis_title='Giá trị',
        height=500
    )
    
    return fig


def plot_semi_supervised(df_semi):
    if len(df_semi) > 0:
        fig = px.bar(df_semi, x='Label_Ratio', y=['Accuracy', 'F1', 'PR_AUC'],
                     color='Approach', barmode='group',
                     title='Học bán giám sát: So sánh giữa Giám sát và Tự huấn luyện',
                     color_discrete_map={'Supervised': COLORS['primary'], 'Self-Training': COLORS['accent']})
        
        fig.update_layout(
            plot_bgcolor=COLORS['secondary'],
            paper_bgcolor=COLORS['secondary'],
            font=dict(color=COLORS['primary'], size=12),
            title_font_size=18,
            title_font_color=COLORS['primary'],
            xaxis_title='Tỷ lệ nhãn',
            yaxis_title='Chỉ số',
            height=500
        )
        
        return fig
    return None


def main():
    st.title("Đề 16. Phân tích lỗi sản xuất & dự đoán lỗi")
    st.markdown("**Hệ thống phân tích và dự báo lỗi máy công nghiệp sử dụng học máy nâng cao**")
    st.markdown("---")
    
    df_raw = load_dataset()
    data = load_data()
    
    if not data:
        st.warning("Không tìm thấy dữ liệu. Vui lòng chạy pipeline: python scripts/run_pipeline.py")
        return
    
    st.header("Tổng quan về Tệp Dữ liệu")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Tổng Bản ghi", "10,000" if df_raw is not None else "---")
    with col2:
        st.metric("Tổng Cột", "14" if df_raw is not None else "---")
    with col3:
        st.metric("Bộ nhớ Dữ liệu", "2.0 MB" if df_raw is not None else "---")
    with col4:
        st.metric("Định dạng", "CSV")
    
    if df_raw is not None:
        st.markdown("### Cấu trúc Dữ liệu")
        
        st.markdown("**Cột Dữ liệu Gốc (14 cột):**")
        
        col_info = {
            'UDI': 'Định danh máy (1-100)',
            'Product ID': 'Mã sản phẩm (L/M/H)',
            'Type': 'Loại sản phẩm',
            'Air temperature': 'Nhiệt độ không khí (K)',
            'Process temperature': 'Nhiệt độ quá trình (K)',
            'Rotational speed': 'Tốc độ quay (RPM)',
            'Torque': 'Mô-men xoắn (Nm)',
            'Tool wear': 'Hao mòn công cụ (phút)',
            'Machine failure': 'Lỗi máy (nhị phân)',
            'TWF': 'Lỗi hao mòn công cụ',
            'HDF': 'Lỗi trục quay',
            'PWF': 'Lỗi thất thoát năng lượng',
            'OSF': 'Lỗi cảm biến quá tải',
            'RNF': 'Không có rủi ro',
        }
        
        df_col_info = pd.DataFrame(list(col_info.items()), columns=['Cột Dữ liệu', 'Mô tả'])
        st.dataframe(df_col_info, width="stretch", hide_index=True)
        
        st.markdown("---")
        st.markdown("### Chất lượng Dữ liệu")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            missing_pct = (df_raw.isnull().sum().sum() / (len(df_raw) * len(df_raw.columns))) * 100
            st.metric("Giá trị Thiếu", f"{missing_pct:.2f}%")
        
        with col2:
            st.metric("Bản ghi Trùng lặp", len(df_raw[df_raw.duplicated()]))
        
        with col3:
            failure_count = df_raw['Machine failure'].sum() if 'Machine failure' in df_raw.columns else 0
            failure_pct = (failure_count / len(df_raw)) * 100
            st.metric("Tỉ lệ Lỗi", f"{failure_pct:.2f}%")
        
        with col4:
            unique_machines = df_raw['UDI'].nunique() if 'UDI' in df_raw.columns else 0
            st.metric("Số Máy Riêng biệt", unique_machines)
        
        st.markdown("---")
        st.markdown("### Thống kê Cột Số học")
        
        numerical_cols = df_raw.select_dtypes(include=[np.number]).columns
        stats_data = []
        
        for col in numerical_cols:
            if col not in ['UDI', 'Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']:
                stats_data.append({
                    'Cột': col,
                    'Min': f"{df_raw[col].min():.2f}",
                    'Trung bình': f"{df_raw[col].mean():.2f}",
                    'Max': f"{df_raw[col].max():.2f}",
                    'Độ lệch chuẩn': f"{df_raw[col].std():.2f}"
                })
        
        if stats_data:
            df_stats = pd.DataFrame(stats_data)
            st.dataframe(df_stats, width="stretch", hide_index=True)
        
        st.markdown("---")
        st.markdown("### Phân bố Sản phẩm")
        
        type_dist = df_raw['Type'].value_counts() if 'Type' in df_raw.columns else None
        if type_dist is not None:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("**Loại Sản phẩm:**")
                for ptype, count in type_dist.items():
                    pct = (count / len(df_raw)) * 100
                    st.write(f"• {ptype}: {count} dòng ({pct:.1f}%)")
            
            with col2:
                fig = px.pie(values=type_dist.values, names=type_dist.index,
                            color_discrete_sequence=[COLORS['primary'], COLORS['accent'], '#8B7D6B'],
                            title='Phân bố loại sản phẩm')
                fig.update_layout(
                    paper_bgcolor=COLORS['secondary'],
                    font=dict(color=COLORS['primary']),
                    title_font_size=14,
                    height=400
                )
                st.plotly_chart(fig, width="stretch")
    
    st.markdown("---")
    st.header("Phân loại Lỗi Máy")
    st.markdown("Đánh giá hiệu suất của các mô hình máy học trong dự báo lỗi sản xuất")
    
    if '04_classification_comparison' in data:
        df_cls = data['04_classification_comparison']
        
        col1, col2, col3, col4 = st.columns(4)
        
        best_model = df_cls.loc[df_cls['F1'].idxmax()]
        
        with col1:
            st.metric("Mô hình Tốt nhất", best_model['Model'])
        with col2:
            st.metric("Điểm F1", f"{best_model['F1']:.4f}")
        with col3:
            st.metric("PR-AUC", f"{best_model['PR_AUC']:.4f}")
        with col4:
            st.metric("ROC-AUC", f"{best_model['ROC_AUC']:.4f}")
        
        st.markdown("---")
        
        fig = plot_classification_results(df_cls)
        st.plotly_chart(fig, width="stretch")
        
        st.markdown("### Bảng So sánh Mô hình")
        st.dataframe(df_cls, width="stretch", hide_index=True)
    
    st.markdown("---")
    st.header("Dự báo Mức độ Hao mòn Công cụ")
    st.markdown("Dự báo thời gian còn lại trước khi công cụ cần thay thế")
    
    if '04_regression_comparison' in data:
        df_reg = data['04_regression_comparison']
        
        col1, col2, col3 = st.columns(3)
        
        best_reg = df_reg.loc[df_reg['RMSE'].idxmin()]
        
        with col1:
            st.metric("Mô hình Tốt nhất", best_reg['Model'])
        with col2:
            st.metric("RMSE", f"{best_reg['RMSE']:.2f} phút")
        with col3:
            st.metric("R² Score", f"{best_reg['R2']:.4f}")
        
        st.markdown("---")
        
        fig = plot_regression_results(df_reg)
        st.plotly_chart(fig, width="stretch")
        
        st.markdown("### Bảng So sánh Mô hình")
        st.dataframe(df_reg, width="stretch", hide_index=True)
    
    st.markdown("---")
    st.header("Phân cụm Máy & Phân tích Hành vi")
    st.markdown("Nhóm máy theo hành vi hoạt động và tỉ lệ lỗi")
    
    if '03_cluster_profiles' in data:
        cluster_profile = data['03_cluster_profiles']
        
        fig = plot_cluster_profiles(cluster_profile)
        st.plotly_chart(fig, width="stretch")
        
        st.markdown("### Chi tiết Cụm")
        st.dataframe(cluster_profile, width="stretch", hide_index=True)
        
        st.markdown("---")
        st.markdown("### Phân tích Rủi ro")
        
        high_risk = cluster_profile[cluster_profile['FailureRate'] > cluster_profile['FailureRate'].median()]
        
        if len(high_risk) > 0:
            st.markdown(f"<div class='warning-box'>Xác định được {len(high_risk)} cụm máy có rủi ro cao (tỉ lệ lỗi trên mức trung bình)</div>", unsafe_allow_html=True)
            
            for _, row in high_risk.iterrows():
                st.write(f"• Cụm {int(row['Cluster'])}: Tỉ lệ lỗi {row['FailureRate']:.2%} ({int(row['Size'])} máy)")
    
    st.markdown("---")
    st.header("Kết quả Học bán giám sát")
    st.markdown("So sánh học có giám sát với tự huấn luyện trên các tỉ lệ nhãn khác nhau")
    
    if '04b_semi_supervised_comparison' in data:
        df_semi = data['04b_semi_supervised_comparison']
        
        fig = plot_semi_supervised(df_semi)
        if fig:
            st.plotly_chart(fig, width="stretch")
        
        st.markdown("### Hiệu suất Học tập")
        st.dataframe(df_semi, width="stretch", hide_index=True)
        
        st.markdown("---")
        st.markdown("### Phân tích")
        
        supervised_f1 = df_semi[df_semi['Approach'] == 'Supervised']['F1'].values
        semi_f1 = df_semi[df_semi['Approach'] == 'Self-Training']['F1'].values
        
        if len(supervised_f1) > 0 and len(semi_f1) > 0:
            avg_improvement = np.mean(semi_f1 - supervised_f1)
            
            if avg_improvement > 0:
                st.markdown(f"<div class='success-box'>Tự huấn luyện cung cấp cải thiện trung bình F1 lên +{avg_improvement:.4f}</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='info-box'>Tự huấn luyện cung cấp thay đổi F1 trung bình {avg_improvement:.4f}</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    st.header("Khuyến nghị Vận hành & Thống kê")
    st.markdown("Những khuyến nghị để tối ưu hoá hiệu suất sản xuất")
    
    if '05_operational_insights' in data:
        insights = data['05_operational_insights']
        
        for idx, (_, row) in enumerate(insights.iterrows()):
            with st.container():
                st.markdown(f"**{row['Recommendation']}**")
                st.caption(row['Action'])
                if idx < len(insights) - 1:
                    st.markdown("---")
    
    st.markdown("---")
    st.markdown("### Tóm tắt Chỉ số Chính")
    
    metrics_data = []
    
    if '04_classification_comparison' in data:
        best_cls_f1 = data['04_classification_comparison']['F1'].max()
        metrics_data.append(('Điểm F1 Phân loại Tốt nhất', f"{best_cls_f1:.4f}"))
    
    if '04_regression_comparison' in data:
        best_reg_rmse = data['04_regression_comparison']['RMSE'].min()
        metrics_data.append(('RMSE Hồi quy Tốt nhất', f"{best_reg_rmse:.2f} phút"))
    
    if '04b_semi_supervised_comparison' in data:
        df_semi = data['04b_semi_supervised_comparison']
        supervised_f1 = df_semi[df_semi['Approach'] == 'Supervised']['F1'].mean()
        semi_f1 = df_semi[df_semi['Approach'] == 'Self-Training']['F1'].mean()
        metrics_data.append(('Cải thiện F1 Học bán giám sát', f"+{(semi_f1-supervised_f1):.4f}"))
    
    if '03_cluster_profiles' in data:
        cluster_profile = data['03_cluster_profiles']
        high_risk_pct = (cluster_profile['FailureRate'] > cluster_profile['FailureRate'].median()).mean() * 100
        metrics_data.append(('Tỉ lệ Cụm Rủi ro cao', f"{high_risk_pct:.0f}%"))
    
    if '05_dataset_summary' in data:
        df_summary = data['05_dataset_summary']
        features = df_summary[df_summary['Aspect'] == 'Total Features']['Value'].values[0]
        metrics_data.append(('Tổng số Đặc trưng', str(features)))
    
    if metrics_data:
        df_metrics = pd.DataFrame(metrics_data, columns=['Chỉ số', 'Giá trị'])
        st.dataframe(df_metrics, width="stretch", hide_index=True)
    
if __name__ == "__main__":
    main()
