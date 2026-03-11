import streamlit as st
import rasterio
import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# 1. الواجهة حسب طلب المهندس
st.set_page_config(layout="wide")

# Sidebar: شرح النموذج
st.sidebar.title("ℹ️ شرح النموذج")
st.sidebar.info("نموذج Decision Tree لتصنيف صور Raster إلى: عمران (سكني)، زراعة، ومياه.")

# Main Area: الرفع والمعالجة
st.title("🛰️ تطبيق تصنيف الغطاء الأرضي")

# تحميل الموديل
model = joblib.load('model.pkl')

uploaded_file = st.file_uploader("ارفع صورة GeoTIFF", type=['tif', 'tiff'])

if uploaded_file:
    with rasterio.open(uploaded_file) as src:
        # القوائم المنسدلة لاختيار الباندات (Main Area)
        st.subheader("إعدادات الباندات RGB")
        c1, c2, c3 = st.columns(3)
        r = c1.selectbox("Red", range(1, src.count + 1), index=0)
        g = c2.selectbox("Green", range(1, src.count + 1), index=1)
        b = c3.selectbox("Blue", range(1, src.count + 1), index=2)

        if st.button("ابدأ التصنيف 🚀"):
            # المعالجة
            img = src.read([r, g, b])
            pixels = img.reshape(3, -1).T
            preds = model.predict(pixels)
            classified = preds.reshape(img.shape[1], img.shape[2])

            # عرض النتائج
            col1, col2 = st.columns(2)
            with col1:
                st.write("📸 الصورة الأصلية")
                rgb = np.moveaxis(img, 0, -1)
                rgb_norm = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-5)
                st.image(rgb_norm, use_container_width=True)

            with col2:
                st.write("🎨 النتيجة المصنفة (دقيقة الألوان)")
                # الحل هنا: ربط الأرقام بالألوان (1=سكني، 2=زراعة، 3=مياه)
                # رمادي للعمران، أخضر للزراعة، أزرق للمياه
                colors = ['#808080', '#228B22', '#0000FF'] 
                custom_cmap = ListedColormap(colors)
                
                fig, ax = plt.subplots()
                ax.imshow(classified, cmap=custom_cmap)
                
                # إضافة الـ Legend (مهم جداً للمهندس)
                legend_elements = [
                    Patch(facecolor='#808080', label='Urban (1)'),
                    Patch(facecolor='#228B22', label='Agri (2)'),
                    Patch(facecolor='#0000FF', label='Water (3)')
                ]
                ax.legend(handles=legend_elements, loc='upper right', fontsize='small')
                plt.axis('off')
                st.pyplot(fig)

            # تنزيل النتيجة
            profile = src.profile
            profile.update(count=1, dtype=rasterio.uint8)
            with rasterio.open("output.tif", 'w', **profile) as dst:
                dst.write(classified.astype(rasterio.uint8), 1)
            with open("output.tif", "rb") as f:
                st.download_button("📥 تنزيل النتيجة GeoTIFF", f, "result.tif")
