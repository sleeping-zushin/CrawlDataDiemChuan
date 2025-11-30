import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# ================= CẤU HÌNH & LOAD DATA =================
st.set_page_config(page_title="AI Dự Báo Y Dược 2026", page_icon="🩺", layout="wide")

MODEL_PATH = r'model_artifacts/university_ranking_model_2026.pkl'
LOOKUP_PATH = r'model_artifacts/score_distribution_2025.pkl'
INFO_PATH = 'diem_chuan_cleaned.csv'

@st.cache_resource
def load_resources():
    # Load Model & Lookup
    try:
        model = joblib.load(MODEL_PATH)
        lookup = joblib.load(LOOKUP_PATH)
        
        # Load thông tin trường (để hiển thị tên đẹp thay vì mã số)
        # Chỉ cần lấy danh sách duy nhất các ngành để map
        df_info = pd.read_csv(INFO_PATH)
        # Tạo dictionary để tra cứu thông tin nhanh: (Uni_ID, Mã Ngành, Tổ Hợp) -> Info Row
        # Group by để tránh duplicate, lấy dòng đầu tiên
        info_map = df_info.groupby(['university_id', 'ma_nganh', 'to_hop_mon']).first().reset_index()
        info_map = info_map.set_index(['university_id', 'ma_nganh', 'to_hop_mon']).to_dict('index')
        
        return model, lookup, info_map
    except Exception as e:
        st.error(f"Lỗi load dữ liệu: {e}")
        return None, None, None

model, lookup_2025, school_info = load_resources()

# ================= HÀM TÍNH TOÁN CỐT LÕI =================

def get_user_percentile(score, block, lookup_dict):
    """Quy đổi điểm thi user sang Top % dựa trên thước đo 2025"""
    key = (2025, block) # Luôn dùng năm 2025 làm chuẩn
    if key not in lookup_dict:
        return None
    
    table = lookup_dict[key] # DataFrame: [score, rank, percentile]
    
    # Logic tìm kiếm: Tìm rank của người có điểm gần nhất nhưng >= điểm user
    # Do bảng lookup đã sort theo score giảm dần hoặc tăng dần tùy lúc build.
    # Trong code train trước, mình sort score tăng dần cho searchsorted.
    
    idx = np.searchsorted(table['score'], score, side='left')
    
    if idx < len(table):
        # Lấy percentile của mốc đó
        return table.iloc[idx]['percentile']
    else:
        # Điểm cao hơn cả thủ khoa
        return 0.01

def predict_chances(user_percentile, block, model_dict, info_map):
    """So khớp năng lực user với dự báo của AI"""
    results = []
    
    # model_dict key: (university_id, ma_nganh, to_hop_mon) -> value: threshold_percentile
    for (uni_id, major_code, blk), threshold in model_dict.items():
        # Chỉ xét đúng tổ hợp user chọn
        if blk != block: continue
        
        # Lấy thông tin hiển thị (Tên trường, tên ngành...)
        info = info_map.get((uni_id, major_code, blk))
        if not info: continue # Bỏ qua nếu không tìm thấy info
        
        # --- LOGIC QUAN TRỌNG NHẤT: SO SÁNH RANKING ---
        # Ranking càng NHỎ nghĩa là càng GIỎI (Top 0.1 > Top 1.0)
        # Nếu User (0.5%) < Threshold (1.0%) -> User giỏi hơn yêu cầu -> ĐỖ
        
        gap = threshold - user_percentile # Dương là tốt (dư sức), Âm là thiếu
        
        status = ""
        color = ""
        
        if user_percentile <= threshold: 
            # Đỗ (User rank nhỏ hơn hoặc bằng Threshold)
            # Phân loại độ an toàn
            if gap > 0.5: # Dư nhiều
                status = "An Toàn Tuyệt Đối"
                color = "green"
            else:
                status = "Cơ Hội Cao"
                color = "blue"
        else:
            # Trượt (User rank lớn hơn Threshold)
            if abs(gap) < 0.2:
                status = "Cạnh Tranh (50/50)"
                color = "orange"
            else:
                status = "Rủi Ro / Mạo Hiểm"
                color = "red"

        results.append({
            'Tên Trường': info['ten_truong'],
            'Ngành': info['ten_nganh'],
            'Hệ': info['he_dao_tao'],
            'Tổ hợp': blk,
            'Yêu cầu (Dự báo)': f"Top {threshold:.3f}%",
            'Độ lệch': gap,
            'Trạng thái': status,
            'Color': color,
            'Vùng': info.get('doi_tuong', 'Toàn quốc') # Lấy info vùng miền nếu có
        })
        
    return pd.DataFrame(results)

# ================= GIAO DIỆN NGƯỜI DÙNG (UI) =================

# --- SIDEBAR: NHẬP LIỆU ---
with st.sidebar:
    st.header("🎯 Hồ Sơ Thí Sinh")
    
    block_options = {'B00': 'Toán - Hóa - Sinh', 'A00': 'Toán - Lý - Hóa', 
                     'A01': 'Toán - Lý - Anh', 'D01': 'Toán - Văn - Anh', 'D07': 'Toán - Hóa - Anh'}
    selected_block_code = st.selectbox("Chọn Tổ Hợp:", list(block_options.keys()), format_func=lambda x: f"{x} ({block_options[x]})")
    
    st.write("---")
    st.write("📝 **Nhập điểm thi thử:**")
    
    col1, col2, col3 = st.columns(3)
    # Tùy biến label môn học theo tổ hợp
    subjects = block_options[selected_block_code].split(' - ')
    
    with col1: s1 = st.number_input(f"{subjects[0]}", 0.0, 10.0, 8.0, step=0.2)
    with col2: s2 = st.number_input(f"{subjects[1]}", 0.0, 10.0, 8.0, step=0.2)
    with col3: s3 = st.number_input(f"{subjects[2]}", 0.0, 10.0, 8.0, step=0.2)
    
    priority = st.number_input("Điểm ưu tiên (Khu vực + Đối tượng):", 0.0, 3.0, 0.0, step=0.25)
    
    total_score = s1 + s2 + s3 + priority
    
    st.write("---")
    st.info(f"Tổng điểm xét tuyển: **{total_score:.2f}**")
    
    btn_run = st.button("🚀 PHÂN TÍCH NGAY", type="primary", use_container_width=True)

# --- MAIN PAGE: KẾT QUẢ ---
st.title("🩺 Hệ Thống Định Vị Năng Lực Y Khoa")
st.markdown("*(Dự báo dựa trên mô hình Hồi quy Phân vị chuỗi thời gian 2018-2025)*")

if btn_run:
    if model is None:
        st.error("Chưa load được Model. Hãy kiểm tra lại file .pkl")
    else:
        # 1. Tính Percentile User
        user_rank = get_user_percentile(total_score, selected_block_code, lookup_2025)
        
        if user_rank is None:
            st.warning(f"Không có dữ liệu thước đo cho tổ hợp {selected_block_code} năm 2025. Vui lòng chọn B00 hoặc A00.")
        else:
            # Hiển thị vị thế
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Điểm của bạn", f"{total_score:.2f}")
            with col_b:
                st.metric("Vị thế Quốc gia (Giả lập 2025)", f"Top {user_rank:.3f}%")
                st.progress(min(1.0, user_rank/10)) # Thanh hiển thị trực quan
            
            # 2. Chạy Dự báo
            df_results = predict_chances(user_rank, selected_block_code, model, school_info)
            
            if df_results.empty:
                st.warning("Không tìm thấy trường nào xét tuyển tổ hợp này.")
            else:
                # 3. Phân nhóm hiển thị (Tabs)
                st.write("---")
                st.subheader("📋 Kết Quả Phân Tích Cơ Hội")
                
                safe_zone = df_results[df_results['Color'].isin(['green', 'blue'])].sort_values('Độ lệch', ascending=False)
                battle_zone = df_results[df_results['Color'] == 'orange'].sort_values('Độ lệch', ascending=False)
                dream_zone = df_results[df_results['Color'] == 'red'].sort_values('Độ lệch', ascending=False) # Sắp xếp gap ít âm nhất lên đầu
                
                tab1, tab2, tab3 = st.tabs([
                    f"🟢 NHÓM AN TOÀN ({len(safe_zone)})", 
                    f"🟡 NHÓM CẠNH TRANH ({len(battle_zone)})", 
                    f"🔴 NHÓM MẠO HIỂM ({len(dream_zone)})"
                ])
                
                def show_table(df):
                    if df.empty:
                        st.write("_Không có trường nào trong nhóm này._")
                        return
                    
                    # Trình bày dạng thẻ (Card) hoặc Bảng
                    # Ở đây dùng bảng st.dataframe cho gọn, config cột
                    st.dataframe(
                        df[['Tên Trường', 'Ngành', 'Hệ', 'Yêu cầu (Dự báo)', 'Trạng thái']],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Trạng thái": st.column_config.TextColumn(
                                "Đánh giá",
                                help="Dựa trên so sánh ranking",
                                validate="^.*$"
                            )
                        }
                    )

                with tab1:
                    st.success("Chúc mừng! Bạn có cơ hội trúng tuyển rất cao vào các trường sau:")
                    show_table(safe_zone)
                    
                with tab2:
                    st.warning("Cơ hội là 50/50. Hãy cân nhắc kỹ làm nguyện vọng dự phòng.")
                    show_table(battle_zone)
                    
                with tab3:
                    st.error("Thứ hạng của bạn đang thấp hơn mức dự báo. Chỉ nên đặt làm NV1 nếu rất thích.")
                    show_table(dream_zone)

else:
    # Màn hình chờ
    st.info("👈 Vui lòng nhập điểm và nhấn nút 'Phân Tích Ngay' ở thanh bên trái.")