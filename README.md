通过深度学习模型 U-Net训练处理电子换向器缺陷数据集
@[toc]
描述简述：
数据集是Kolektor Group收集并标注的电子换向器缺陷数据集。数据集中包含了50种编写的电子换向器，每种有8张图片以及其语义分割的label。图像的大小为500×1240像素。
数据集包括：
399幅图片：52幅可见缺陷图像、347幅图像无任何缺陷
尺寸的原始图像：宽度：500 px，高度：1240至1270 px
对于训练和评估，图像应该调整到512 x 1408 px。
对于每个项目，缺陷仅在至少一个图像中可见，而两个项目在两个图像上有缺陷，这意味着有52个图像中的缺陷是可见的。其余347幅图像作为无缺陷表面的负面例子.

电子换向器缺陷数据集（200多张+分割标签）

以下文字及代码仅供参考。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c4928d48c9ae432c9479dbde68b74ed3.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/311b2955ff924defa996f7987161cefe.jpeg)
处理电子换向器缺陷数据集（包含 200 多张图像和分割标签）的任务，可以通过深度学习模型（如 U-Net、Mask R-CNN 等）进行训练。这个流程，包括数据准备、模型选择、训练和评估。
仅供参考。

---

处理Kolektor Group的电子换向器缺陷数据集的过程可以分为以下几个步骤：数据加载与预处理、数据划分、模型选择与训练、评估与结果可视化。以下是详细的代码实现和说明。

---

### **1. 数据加载与预处理**

#### **1.1 数据目录结构**
假设数据集目录结构如下：
```
dataset/
├── images/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── masks/
│   ├── img1_mask.png
│   ├── img2_mask.png
│   └── ...
```

#### **1.2 数据加载与调整大小**
将图像和掩码调整到统一尺寸（512 x 1408 px），并进行归一化和二值化处理。

```python
import os
import cv2
import numpy as np

def load_and_resize(image_path, mask_path, target_size=(512, 1408)):
    # 加载图像和掩码
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转换为RGB格式
    
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    # 调整图像和掩码大小
    img_resized = cv2.resize(img, target_size) / 255.0  # 归一化
    mask_resized = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)  # 使用最近邻避免新像素值产生
    mask_resized = (mask_resized > 0).astype(np.float32)  # 二值化
    
    return img_resized, mask_resized

def load_data(image_dir, mask_dir, target_size=(512, 1408)):
    images = []
    masks = []
    for img_name in sorted(os.listdir(image_dir)):
        if not img_name.endswith('.jpg'):
            continue
        img_path = os.path.join(image_dir, img_name)
        mask_path = os.path.join(mask_dir, img_name.replace('.jpg', '_mask.png'))

        img, mask = load_and_resize(img_path, mask_path, target_size)

        images.append(img)
        masks.append(mask)

    return np.array(images), np.array(masks)

# 示例：加载数据
image_dir = 'dataset/images'
mask_dir = 'dataset/masks'
images, masks = load_data(image_dir, mask_dir)
print(f"Loaded {len(images)} images and masks")
```

---

### **2. 数据划分**

将数据划分为训练集、验证集和测试集，比例为 8:1:1。

```python
from sklearn.model_selection import train_test_split

# 划分数据集
X_train, X_temp, y_train, y_temp = train_test_split(images, masks, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
```

---

### **3. 模型选择与构建**

#### **3.1 U-Net 模型**
U-Net 是一个经典的语义分割模型，适合处理这种小样本的缺陷检测任务。

```python
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate

def unet(input_shape=(512, 1408, 3)):
    inputs = Input(input_shape)

    # 编码器
    conv1 = Conv2D(64, 3, activation='relu', padding='same')(inputs)
    conv1 = Conv2D(64, 3, activation='relu', padding='same')(conv1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

    conv2 = Conv2D(128, 3, activation='relu', padding='same')(pool1)
    conv2 = Conv2D(128, 3, activation='relu', padding='same')(conv2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)

    conv3 = Conv2D(256, 3, activation='relu', padding='same')(pool2)
    conv3 = Conv2D(256, 3, activation='relu', padding='same')(conv3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)

    # 解码器
    up1 = UpSampling2D(size=(2, 2))(pool3)
    up1 = Conv2D(256, 2, activation='relu', padding='same')(up1)
    merge1 = concatenate([conv3, up1], axis=-1)
    conv4 = Conv2D(256, 3, activation='relu', padding='same')(merge1)
    conv4 = Conv2D(256, 3, activation='relu', padding='same')(conv4)

    up2 = UpSampling2D(size=(2, 2))(conv4)
    up2 = Conv2D(128, 2, activation='relu', padding='same')(up2)
    merge2 = concatenate([conv2, up2], axis=-1)
    conv5 = Conv2D(128, 3, activation='relu', padding='same')(merge2)
    conv5 = Conv2D(128, 3, activation='relu', padding='same')(conv5)

    up3 = UpSampling2D(size=(2, 2))(conv5)
    up3 = Conv2D(64, 2, activation='relu', padding='same')(up3)
    merge3 = concatenate([conv1, up3], axis=-1)
    conv6 = Conv2D(64, 3, activation='relu', padding='same')(merge3)
    conv6 = Conv2D(64, 3, activation='relu', padding='same')(conv6)

    outputs = Conv2D(1, 1, activation='sigmoid')(conv6)

    model = Model(inputs=[inputs], outputs=[outputs])
    return model

# 创建 U-Net 模型
model = unet(input_shape=(512, 1408, 3))
model.summary()
```

---

### **4. 模型编译与训练**

```python
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.metrics import MeanIoU

# 编译模型
model.compile(optimizer=Adam(learning_rate=1e-4),
              loss=BinaryCrossentropy(),
              metrics=[MeanIoU(num_classes=2)])

# 训练模型
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=4,  # 根据显存调整
    epochs=50,
    verbose=1
)
```

---

### **5. 模型评估**

#### **5.1 在测试集上评估**
```python
# 评估模型
test_loss, test_iou = model.evaluate(X_test, y_test)
print(f"Test Loss: {test_loss}, Test IoU: {test_iou}")
```

#### **5.2 可视化预测结果**
```python
import matplotlib.pyplot as plt

def visualize_predictions(model, X_test, y_test, num_samples=3):
    for i in range(num_samples):
        img = X_test[i]
        true_mask = y_test[i]
        pred_mask = model.predict(np.expand_dims(img, axis=0))[0]

        # 显示结果
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img)
        axes[0].set_title('Original Image')
        axes[1].imshow(true_mask, cmap='gray')
        axes[1].set_title('True Mask')
        axes[2].imshow(pred_mask.squeeze(), cmap='gray')
        axes[2].set_title('Predicted Mask')
        plt.show()

visualize_predictions(model, X_test, y_test)
```

---

### **6. 数据增强（可选）**
为了提升模型性能，可以使用数据增强技术。

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

data_gen_args = dict(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

image_datagen = ImageDataGenerator(**data_gen_args)
mask_datagen = ImageDataGenerator(**data_gen_args)

seed = 1
image_generator = image_datagen.flow(X_train, seed=seed, batch_size=4)
mask_generator = mask_datagen.flow(y_train, seed=seed, batch_size=4)

train_generator = zip(image_generator, mask_generator)

# 使用生成器训练
model.fit(train_generator, steps_per_epoch=len(X_train) // 4, epochs=50)
```

---

### **7. 总结**
通过上述步骤，您可以完成 Kolektor Group 数据集的处理和训练。具体步骤包括：
1. 数据加载与预处理。
2. 数据划分。
3. 构建 U-Net 模型。
4. 模型训练与评估。
5. （可选）数据增强以提升性能。

