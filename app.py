import streamlit as st
import rasterio
import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# 1. إعدادات الواجهة (الـ Sidebar والـ Main Area)
st.set_page_config(layout="wide")
st.sidebar.title("ℹ️ وصف المشروع")
st.sidebar.info("تصنيف صور Sentinel-2 باستخدام Decision Tree.\nالفئات: عمران، زراعة، مياه.")

st.title("🛰️ تطبيق تصنيف الغطاء الأرضي")

# 2. تحميل الموديل
model = joblib.load('model.pkl')

uploaded_file = st.file_uploader("ارفع صورة GeoTIFF", type=['tif', 'tiff'])

if uploaded_file:
    with rasterio.open(uploaded_file) as src:
        # القوائم المنسدلة (اختيار الباندات 4، 3، 2 هو الأفضل لـ Sentinel-2)
        st.subheader("⚙️ إعدادات النطاقات (Bands)")
        c1, c2, c3 = st.columns(3)
        r = c1.selectbox("Red (Band 4)", range(1, src.count + 1), index=min(3, src.count-1))
        g = c2.selectbox("Green (Band 3)", range(1, src.count + 1), index=min(2, src.count-1))
        b = c3.selectbox("Blue (Band 2)", range(1, src.count + 1), index=min(1, src.count-1))

        if st.button("بدء التصنيف 🚀"):
            # معالجة البيانات
            img_data = src.read([r, g, b])
            h, w = img_data.shape[1], img_data.shape[2]
            pixels = img_data.reshape(3, -1).T
            
            # التنبؤ
            raw_preds = model.predict(pixels)
            
            # --- تكة التصحيح (Mapping) ---
            # إذا كان الموديل يعطي 1 للمياه و3 للعمران، سنقوم بعكسهم هنا يدوياً
            corrected_preds = np.copy(raw_preds)
            corrected_preds[raw_preds == 1] = 3  # حول الـ 1 (اللي طالع مياه غلط) إلى 3
            corrected_preds[raw_preds == 3] = 1  # حول الـ 3 (اللي طالع عمران غلط) إلى 1
            # -----------------------------
            
            classified = corrected_preds.reshape(h, w)

            # عرض النتائج
            col1, col2 = st.columns(2)
            with col1:
                st.write("📸 الصورة الأصلية (RGB)")
                rgb = np.moveaxis(img_data, 0, -1)
                rgb_norm = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-5)
                st.image(rgb_norm, use_container_width=True)

            with col2:
                st.write("🎨 النتيجة المصنفة (بعد تصحيح الألوان)")
                # رمادي للعمران (1)، أخضر للزراعة (2)، أزرق للمياه (3)
                custom_cmap = ListedColormap(['#808080', '#228B22', '#0000FF'])
                fig, ax = plt.subplots()
                ax.imshow(classified, cmap=custom_cmap, vmin=1, vmax=3)
                
                # وسيلة الإيضاح
                legend_elements = [
                    Patch(facecolor='#808080', label='Urban (1)'),
                    Patch(facecolor='#228B22', label='Agri (2)'),
                    Patch(facecolor='#0000FF', label='Water (3)')
                ]
                ax.legend(handles=legend_elements, loc='upper right')
                plt.axis('off')
                st.pyplot(fig)

            # زر التنزيل
            profile = src.profile
            profile.update(count=1, dtype=rasterio.uint8)
            with rasterio.open("result.tif", 'w', **profile) as dst:
                dst.write(classified.astype(rasterio.uint8), 1)
            with open("result.tif", "rb") as f:
                st.download_button("📥 تحميل النتيجة GeoTIFF", f, "output.tif")
