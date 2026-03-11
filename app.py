import streamlit as st
import rasterio
import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# --- 1. إعدادات الصفحة ---
st.set_page_config(page_title="Satellite Classifier", layout="wide")

# --- 2. Sidebar (شرح النموذج) ---
st.sidebar.title("ℹ️ عن النموذج")
st.sidebar.info("""
هذا التطبيق يستخدم نموذج **Decision Tree** لتصنيف الغطاء الأرضي.
تم تدريب النموذج على 3 فئات أساسية:
- **1. المناطق العمرانية (Urban)**
- **2. المناطق الزراعية (Agri)**
- **3. المسطحات المائية (Water)**
""")

# --- 3. Main Area (منطقة العمل) ---
st.title("🛰️ نظام تصنيف الصور الفضائية باستخدام الذكاء الاصطناعي")

# تحميل الموديل
@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

model = load_model()

# رفع الصورة
uploaded_file = st.file_uploader("ارفع صورة GeoTIFF لاختبار النموذج", type=['tif', 'tiff'])

if uploaded_file is not None:
    with rasterio.open(uploaded_file) as src:
        image_data = src.read()
        num_bands = src.count
        profile = src.profile
        
        st.success(f"تم رفع الصورة بنجاح! تحتوي على {num_bands} نطاقات.")

        # قوائم منسدلة لاختيار الباندات
        st.subheader("إعدادات النطاقات (RGB Selection)")
        col1, col2, col3 = st.columns(3)
        with col1: r_b = st.selectbox("النطاق الأحمر (Red)", range(1, num_bands + 1), index=0)
        with col2: g_b = st.selectbox("النطاق الأخضر (Green)", range(1, num_bands + 1), index=1)
        with col3: b_b = st.selectbox("النطاق الأزرق (Blue)", range(1, num_bands + 1), index=2)

        if st.button("بدء عملية التصنيف 🚀"):
            with st.spinner('جاري معالجة الصورة...'):
                # استخراج النطاقات وإعادة التشكيل
                selected = src.read([r_b, g_b, b_b])
                h, w = selected.shape[1], selected.shape[2]
                pixels = selected.reshape(3, -1).T
                
                # التنبؤ
                predictions = model.predict(pixels)
                classified_img = predictions.reshape(h, w)

                # عرض النتائج
                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("الصورة الأصلية (RGB)")
                    rgb_display = np.moveaxis(selected, 0, -1)
                    rgb_display = (rgb_display - rgb_display.min()) / (rgb_display.max() - rgb_display.min() + 1e-5)
                    st.image(rgb_norm, use_container_width=True)
                
                with c2:
                    st.subheader("الصورة المصنفة")
                    cmap = ListedColormap(['#808080', '#228B22', '#0000FF'])
                    fig, ax = plt.subplots()
                    ax.imshow(classified_img, cmap=cmap)
                    legend_elements = [
                        Patch(facecolor='#808080', label='Urban (1)'),
                        Patch(facecolor='#228B22', label='Agri (2)'),
                        Patch(facecolor='#0000FF', label='Water (3)')
                    ]
                    ax.legend(handles=legend_elements, loc='upper right', fontsize='x-small')
                    plt.axis('off')
                    st.pyplot(fig)

                # تنزيل النتيجة
                profile.update(count=1, dtype=rasterio.uint8)
                with rasterio.open("result.tif", 'w', **profile) as dst:
                    dst.write(classified_img.astype(rasterio.uint8), 1)
                
                with open("result.tif", "rb") as f:
                    st.download_button("📥 تحميل النتيجة (GeoTIFF)", f, "classified_result.tif")