#!/usr/bin/env python
# coding: utf-8

# ## الخطوة الأولى: استدعاء المكتبات (Libraries)

# ### هذه الخطوة ضرورية لتهيئة بيئة العمل وتحميل الأدوات المطلوبة.

# In[9]:


import rasterio
import numpy as np
import pandas as pd
import geopandas as gpd
from rasterio.mask import mask
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

print("تم تحميل جميع المكتبات بنجاح")


# ## الخطوة الثانية: قراءة الصورة والتعرف على خصائصها

# ### هنا سنفتح الصورة ونستعرض الباندات المطلوبة (RGB).

# In[11]:


# تحديد مسار الصورة (تأكد من الاسم الصحيح لصورتك)
raster_path = "Gaza_Final_Dataset.tif" 

with rasterio.open(raster_path) as src:
    # قراءة الباندات الثلاثة فقط (RGB)
    image_data = src.read([1, 2, 3]) 
    res = src.res # الدقة المكانية
    bounds = src.bounds # الحدود الجغرافية
    count = src.count # عدد الباندات الكلي في الملف


# In[12]:


print(f"عدد الباندات الكلي في الملف: {count}")
print(f"الدقة المكانية (Resolution): {res}")
print(f"أبعاد المصفوفة (Bands, Height, Width): {image_data.shape}")


# # الخطوة الثالثة: سحب العينات وربطها بالبكسلات (Data Extraction)

# ### هذه أهم خطوة، حيث نقوم بتحويل المضلعات التي رسمتها في QGIS إلى بيانات رقمية.

# In[13]:


def extract_samples(raster_p, shp_p):
    with rasterio.open(raster_p) as src:
        gdf = gpd.read_file(shp_p)
        gdf = gdf.to_crs(src.crs) # توحيد نظام الإحداثيات

        pixel_data = []
        for _, row in gdf.iterrows():
            out_image, _ = mask(src, [row['geometry']], crop=True)
            # إعادة تشكيل البكسلات لتصبح أعمدة (R, G, B)
            pixels = out_image[:3, :, :].reshape(3, -1).T
            # حذف البكسلات الفارغة (0)
            pixels = pixels[np.any(pixels > 0, axis=1)]

            df = pd.DataFrame(pixels, columns=['Red', 'Green', 'Blue'])
            df['Class_ID'] = row['Class_ID']
            pixel_data.append(df)

    return pd.concat(pixel_data, ignore_index=True)



# In[15]:


# استخراج بيانات التدريب والتحقق
train_df = extract_samples(raster_path, "Training Data.shp")
val_df = extract_samples(raster_path, "Validation_Data.shp")

print(f"عدد عينات التدريب: {len(train_df)}")
print(f"عدد عينات التحقق: {len(val_df)}")
train_df.head()


# # الخطوة (4): تدريب وحفظ النموذج (Model Training & Saving)

# ### في هذه المرحلة، يتم تعليم خوارزمية شجرة القرار كيفية التمييز بين المعالم الأرضية المختلفة بناء على البصمة الطيفية (قيم RGB) المستخرجة في الخطوة السابقة.

# In[16]:


from sklearn.tree import DecisionTreeClassifier
import joblib

# 1. تجهيز مصفوفات التدريب (X للميزات و y للأصناف)
X_train = train_df[['Red', 'Green', 'Blue']]
y_train = train_df['Class_ID']



# #### 2. بناء النموذج بالمعاملات المطلوبة 
# #### max_depth=10 لمنع الـ Overfitting (الإفراط في التخصيص)
# #### random_state=42 لضمان ثبات النتائج عند إعادة التشغيل

# In[18]:


model = DecisionTreeClassifier(max_depth=10, random_state=42)



# ### 3. عملية التدريب الفعلي
# 

# In[19]:


model.fit(X_train, y_train)


# ### 4. حفظ النموذج لاستخدامه في تطبيق Streamlit

# In[20]:


joblib.dump(model, 'model.pkl')

print("تم تدريب النموذج بنجاح باستخدام 17,576 عينة.")
print("تم تصدير النموذج وحفظه باسم: model.pkl")


# # الخطوة (5): التحقق والاختبار (Validation & Testing)

# ### في هذه المرحلة، نقوم باختبار النموذج على بيانات لم يراها 
# ### أثناء التدريب للتأكد من قدرته على التصنيف الصحيح، واستخراج مصفوفة الارتباك (Confusion Matrix).

# In[21]:


from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# 1. التنبؤ باستخدام بيانات التحقق (5049 عينة)
X_val = val_df[['Red', 'Green', 'Blue']]
y_val = val_df['Class_ID']
y_pred = model.predict(X_val)



# ## 2. حساب وطباعة الدقة الكلية والتقرير التفصيلي
# 

# In[22]:


print(f"Accuracy Score: {accuracy_score(y_val, y_pred)*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_val, y_pred))


# ## 3. رسم مصفوفة الارتباك (Confusion Matrix) بشكل مرئي
# 

# In[23]:


cm = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=['Urban', 'Agri', 'Water'], 
            yticklabels=['Urban', 'Agri', 'Water'])
plt.title('Confusion Matrix - Model Performance')
plt.ylabel('Actual Classes')
plt.xlabel('Predicted Classes')
plt.show()


# In[25]:


import matplotlib.pyplot as plt
import seaborn as sns

# إعادة رسم مصفوفة الارتباك
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=['Urban', 'Agri', 'Water'], 
            yticklabels=['Urban', 'Agri', 'Water'])

plt.title('Confusion Matrix - Model Performance')
plt.ylabel('Actual Classes')
plt.xlabel('Predicted Classes')

# الخطوة الأهم: الحفظ قبل العرض
plt.savefig('confusion_matrix_final.png', dpi=300, bbox_inches='tight')

# الآن يمكنك العرض
plt.show()

print("تم حفظ الصورة بنجاح! اذهب لمجلد المشروع وستجدها ملونة.")


# In[ ]:




