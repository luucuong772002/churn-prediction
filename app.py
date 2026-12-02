import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Dự đoán khách hàng rời mạng", page_icon="📡", layout="wide")


@st.cache_resource
def load_model():
    bundle = joblib.load("churn_model.pkl")
    return bundle["model"], bundle["features"], bundle["name"]


def clean_columns(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d.columns = (d.columns.str.strip().str.replace(r"\s+", " ", regex=True)
                 .str.lower().str.replace(" ", "_"))
    return d


model, FEATURES, MODEL_NAME = load_model()

st.title("📡 Dự đoán khách hàng rời bỏ dịch vụ viễn thông")
st.caption(f"Mô hình đang dùng: **{MODEL_NAME}**")

threshold = st.sidebar.slider("Ngưỡng phân loại 'rời bỏ'", 0.1, 0.9, 0.5, 0.05)
st.sidebar.info("Hạ ngưỡng để bắt được nhiều khách hàng có nguy cơ hơn (recall cao hơn, "
                "nhưng có thêm cảnh báo nhầm).")

tab1, tab2, tab3 = st.tabs(["Dự đoán 1 khách hàng", "Dự đoán hàng loạt (CSV)", "Kết quả thực nghiệm"])

# ---------- Tab 1: một khách hàng ----------
with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        call_failure = st.number_input("Số cuộc gọi lỗi (Call Failure)", 0, 100, 8)
        complains = st.selectbox("Có khiếu nại (Complains)", [0, 1],
                                 format_func=lambda x: "Có" if x else "Không")
        subscription_length = st.number_input("Thời gian sử dụng (tháng)", 0, 60, 32)
        charge_amount = st.number_input("Mức cước (Charge Amount, 0-10)", 0, 10, 1)
    with c2:
        seconds_of_use = st.number_input("Tổng số giây sử dụng", 0, 20000, 4500)
        frequency_of_use = st.number_input("Số lần gọi", 0, 300, 70)
        frequency_of_sms = st.number_input("Số tin nhắn SMS", 0, 600, 70)
        distinct_called_numbers = st.number_input("Số thuê bao khác nhau đã gọi", 0, 100, 24)
    with c3:
        tariff_plan = st.selectbox("Gói cước (Tariff Plan)", [1, 2],
                                   format_func=lambda x: "Trả trước (1)" if x == 1 else "Trả sau (2)")
        status = st.selectbox("Trạng thái (Status)", [1, 2],
                              format_func=lambda x: "Đang hoạt động (1)" if x == 1 else "Không hoạt động (2)")
        age = st.number_input("Tuổi", 10, 100, 30)
        customer_value = st.number_input("Giá trị khách hàng (Customer Value)", 0.0, 3000.0, 470.0)

    if st.button("Dự đoán", type="primary"):
        row = pd.DataFrame([{
            "call_failure": call_failure, "complains": complains,
            "subscription_length": subscription_length, "charge_amount": charge_amount,
            "seconds_of_use": seconds_of_use, "frequency_of_use": frequency_of_use,
            "frequency_of_sms": frequency_of_sms, "distinct_called_numbers": distinct_called_numbers,
            "tariff_plan": tariff_plan, "status": status, "age": age,
            "customer_value": customer_value}])[FEATURES]
        p = float(model.predict_proba(row)[0, 1])
        st.metric("Xác suất rời bỏ", f"{p:.1%}")
        st.progress(min(p, 1.0))
        if p >= threshold:
            st.error("⚠️ Khách hàng có nguy cơ RỜI BỎ cao. Nên có chương trình chăm sóc/giữ chân.")
        else:
            st.success("✅ Khách hàng có khả năng Ở LẠI.")

# ---------- Tab 2: CSV ----------
with tab2:
    st.write("Tải file CSV có cùng cấu trúc với dữ liệu gốc (cột `Churn` và `Age Group` nếu có sẽ được bỏ qua).")
    up = st.file_uploader("Chọn file CSV", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        d = clean_columns(raw)
        missing = [c for c in FEATURES if c not in d.columns]
        if missing:
            st.error(f"Thiếu cột: {missing}")
        else:
            prob = model.predict_proba(d[FEATURES])[:, 1]
            out = raw.copy()
            out["Xac_suat_roi_bo"] = prob.round(4)
            out["Du_doan"] = (prob >= threshold).astype(int)
            st.write(f"Số khách hàng nguy cơ rời bỏ: **{int(out['Du_doan'].sum())}** / {len(out)}")
            st.dataframe(out.sort_values("Xac_suat_roi_bo", ascending=False), use_container_width=True)
            st.download_button("Tải kết quả (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                               "du_doan_churn.csv", "text/csv")

# ---------- Tab 3: kết quả ----------
with tab3:
    try:
        res = pd.read_csv("ket_qua_thuc_nghiem.csv")
        st.dataframe(res, use_container_width=True, hide_index=True)
        st.bar_chart(res.set_index("Mô hình")[["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]])
    except FileNotFoundError:
        st.warning("Chưa có file ket_qua_thuc_nghiem.csv (được tạo khi chạy notebook huấn luyện).")
