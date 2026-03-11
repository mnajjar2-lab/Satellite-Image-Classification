import streamlit as st
import rasterio
import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# 1. إعداد الصفحة
st.set_page_config(page_title="Satellite Classifier", layout="wide")

# 2. Sidebar (متطلب المهندس: شرح مبسط للنموذج)
st.sidebar.title("ℹ️ شرح النموذج")
st.sidebar.info("""
**الخوارزمية:** Decision Tree.
**هدف المشروع:** تصنيف الغطاء الأرضي لصور Raster.
**الفئات:** - 🏙️ عمران (1)
- 🌿 زراعة (2)
- 💧 مياه (3)
""")

# 3. Main Area (منطقة العمل الرئيسية)
st.title("🛰️ نظام تصنيف الصور الفضائية - مشروع التخرج")

# تحميل الموديل
@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

model = load_model()

# أ- رفع الصورة
uploaded_file = st.file_uploader("ارفع صورة GeoTIFF هنا", type=['tif', 'tiff'])

if uploaded_file is not None:
    with rasterio.open(uploaded_file) as src:
        # ب- عرض الصورة الأصلية
        st.subheader("📸 المعاينة والتحكم")
        
        # ج- 3 قوائم منسدلة لاختيار الباندات RGB
        col1, col2, col3 = st.columns(3)
        with col1: r_idx = st.selectbox("باند الأحمر (Red)", range(1, src.count + 1), index=0)
        with col2: g_idx = st.selectbox("باند الأخضر (Green)", range(1, src.count + 1), index=1)
        with col3: b_idx = st.selectbox("باند الأزرق (Blue)", range(1, src.count + 1), index=2)

        # د- زر بدء عملية التصنيف
        if st.button("بدء عملية التصنيف 🚀"):
            with st.spinner('جاري التصنيف...'):
                # قراءة الباندات المختارة
                selected_bands = src.read([r_idx, g_idx, b_idx])
                
                # عرض الصورة الأصلية (تم تصليح المتغير هنا)
                rgb_view = np.moveaxis(selected_bands, 0, -1)
                rgb_view_norm = (rgb_view - rgb_view.min()) / (rgb_view.max() - rgb_view.min() + 1e-5)
                
                # هـ- عرض النتائج
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.write("**الصورة الأصلية (RGB)**")
                    st.image(rgb_view_norm, use_container_width=True)

                # تنفيذ التنبؤ
                h, w = selected_bands.shape[1], selected_bands.shape[2]
                pixels = selected_bands.reshape(3, -1).T
                predictions = model.predict(pixels)
                classified_img = predictions.reshape(h, w)

                with res_col2:
                    st.write("**النتيجة المصنفة**")
                    # وسيلة إيضاح (Legend)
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

                # و- زر تنزيل النتيجة
                profile = src.profile
                profile.update(count=1, dtype=rasterio.uint8)
                with rasterio.open("result.tif", 'w', **profile) as dst:
                    dst.write(classified_img.astype(rasterio.uint8), 1)
                
                with open("result.tif", "rb") as f:
                    st.download_button("📥 تحميل النتيجة (GeoTIFF)", f, "classified_result.tif")
