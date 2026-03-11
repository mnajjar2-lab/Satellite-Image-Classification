import streamlit as st
import rasterio
import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# 1. إعداد الصفحة والـ Sidebar (متطلب المهندس)
st.set_page_config(page_title="Gaza Raster Classifier", layout="wide")

st.sidebar.title("ℹ️ وصف النموذج")
st.sidebar.info("""
تم استخدام خوارزمية **Decision Tree** لتصنيف الغطاء الأرضي إلى 3 فئات:
- 🏙️ **Urban (1):** مناطق عمرانية وسكنية.
- 🌿 **Agriculture (2):** مناطق زراعية ونباتية.
- 💧 **Water (3):** مسطحات مائية (بحر/نهر).
""")

st.title("🛰️ تطبيق تصنيف صور الأقمار الصناعية (Raster)")

# 2. تحميل النموذج
@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

model = load_model()

# 3. المنطقة الرئيسية (Main Area) - رفع الملف
uploaded_file = st.file_uploader("ارفع صورة GeoTIFF (Sentinel-2)", type=['tif', 'tiff'])

if uploaded_file:
    with rasterio.open(uploaded_file) as src:
        st.success("تم رفع الصورة بنجاح!")
        
        # اختيار الباندات (متطلب المهندس: 3 قوائم منسدلة)
        st.subheader("⚙️ إعدادات النطاقات الطيفية (Bands)")
        c1, c2, c3 = st.columns(3)
        # ملاحظة: سنضع قيم افتراضية شائعة لـ Sentinel-2 (4,3,2)
        r_band = c1.selectbox("Red Band (الأحمر)", range(1, src.count + 1), index=min(3, src.count-1))
        g_band = c2.selectbox("Green Band (الأخضر)", range(1, src.count + 1), index=min(2, src.count-1))
        b_band = c3.selectbox("Blue Band (الأزرق)", range(1, src.count + 1), index=min(1, src.count-1))

        if st.button("بدء عملية التصنيف 🚀"):
            # قراءة الباندات المختارة
            data = src.read([r_band, g_band, b_band])
            
            # تحويل البيانات لشكل جدول للبكسلات
            h, w = data.shape[1], data.shape[2]
            pixels = data.reshape(3, -1).T
            
            # التنبؤ باستخدام الموديل
            preds = model.predict(pixels)
            classified = preds.reshape(h, w)

            # عرض النتائج
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 📸 الصورة الأصلية (RGB)")
                rgb = np.moveaxis(data, 0, -1)
                # عمل تحسين للألوان (Normalization) لتجنب الصور الباهتة
                rgb_norm = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-5)
                st.image(rgb_norm, use_container_width=True)

            with col2:
                st.markdown("### 🎨 النتيجة المصنفة")
                # تثبيت الألوان: 1=رمادي، 2=أخضر، 3=أزرق
                custom_cmap = ListedColormap(['#808080', '#228B22', '#0000FF'])
                fig, ax = plt.subplots()
                # نستخدم vmin و vmax لضمان بقاء الألوان ثابتة حتى لو لم يوجد صنف معين في الصورة
                ax.imshow(classified, cmap=custom_cmap, vmin=1, vmax=3)
                
                # إضافة مفتاح الخريطة (Legend) - متطلب أساسي
                legend_elements = [
                    Patch(facecolor='#808080', label='Urban (1)'),
                    Patch(facecolor='#228B22', label='Agri (2)'),
                    Patch(facecolor='#0000FF', label='Water (3)')
                ]
                ax.legend(handles=legend_elements, loc='upper right', fontsize='small')
                plt.axis('off')
                st.pyplot(fig)

            # زر تنزيل النتيجة (Download) - متطلب أساسي
            profile = src.profile
            profile.update(count=1, dtype=rasterio.uint8)
            with rasterio.open("final_result.tif", 'w', **profile) as dst:
                dst.write(classified.astype(rasterio.uint8), 1)
            
            with open("final_result.tif", "rb") as f:
                st.download_button("📥 تحميل الصورة المصنفة (GeoTIFF)", f, "classified_result.tif")
