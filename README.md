
# 🦴 Bone Segmentation using UNet (TensorFlow / Keras)



## 📌 Project Overview

This project implements a multi-class bone segmentation model using a UNet architecture trained from scratch in TensorFlow/Keras.
The model is trained to segment different bones, where each bone is represented by a unique class ID in the segmentation mask.

The dataset is sourced from Roboflow, and contains RGB images along with corresponding PNG masks encoding class IDs per pixel.

The final model achieves a test pixel accuracy of ~96.49%.
## 📂 Dataset Structure & Preparation

### Original Dataset

The dataset used here is [Bone Segmentation](https://universe.roboflow.com/college-if44x/hb-rtl2j).

The Roboflow dataset provides:
- .jpg → input images
- .png → segmentation masks (pixel-wise class labels)
- _classes.csv → mapping of class IDs to class names

Initially, images and masks are mixed in the same folder.

### Reorganized Dataset Structure

The dataset is reorganized into a clean structure where .jpg images are moved into a separate `Image` folder and .png mask are moved into a separate `Mask` folder

### Why this separation?
- Makes the pipeline explicit and less error-prone
- Ensures image–mask pairing is unambiguous
- Scales well for larger projects

### 🏷️ Classes
- The number of segmentation classes is automatically read from _classes.csv
- Each pixel in a mask stores an integer class ID
- Background is typically class 0, followed by bone classes
## 🧠 Data Loading Pipeline (tf.data)

### Image–Mask Pairing
- Image and mask file paths are collected in sorted order
- This guarantees correct alignment between image and mask

### Dataset Creation
Each dataset element contains:
- `image_path` → string tensor
- `mask_path` → string tensor

### File Reading & Decoding
Important details:
- Images → normalized to [0, 1]
- Masks → kept as integer class IDs
- No normalization or color conversion applied to masks

### Resizing
Images are resized to 128x128 and nearest neighbour interpolation is used.

Why nearest for masks?
- Prevents creation of invalid class IDs
- Preserves discrete labels

### Batching & Prefetching
This ensures:
- Efficient GPU utilization
- Faster training
## 🏗️ Model Architecture – UNet

### Why UNet?
- Designed specifically for semantic segmentation
- Uses skip connections to preserve spatial details
- Very effective for medical imaging tasks

### Encoder (Downsampling Path)

Each encoder block:
- Two 3×3 Conv + ReLU
- Optional dropout
- MaxPooling for downsampling
- Outputs:
    - `next_layer` → for deeper layers
    - `skip_connection` → used in decoder

### Bottleneck
- Deepest part of the network
- Highest number of filters
- Dropout applied to reduce overfitting

### Decoder (Upsampling Path)
Each decoder block:
- Transposed convolution for upsampling
- Concatenation with corresponding encoder's skip connection feature map
- Two 3×3 Conv + ReLU

This restores spatial resolution while retaining semantic information.

### Output Layer
`Conv2D(classes, (1,1), padding='same')`
- Produces logits for each class
- No activation here (handled by loss)
## ⚙️ Training Configuration

### Input Size
- 128 × 128 × 3
- Architecturally valid for UNet
- Tradeoff between detail and memory usage

### Loss Function
`SparseCategoricalCrossentropy(from_logits=True)`

Why this loss?
- Masks contain integer class IDs
- No one-hot encoding required
- Efficient for multi-class segmentation

### Optimizer
Adam optimizer is used with the default learning rate

### Metrics
Pixel wise accuracy is used.

### Training
- Trained for 150 epochs
- Validation monitored after each epoch
## 📊 Evaluation & Inference

### Test Accuracy
`~96.49% pixel accuracy`

This indicates:
- Strong overall segmentation performance
- Correct classification of most pixels

### Prediction Pipeline
`pred_mask = unet.predict(test_image)`

`pred_mask = tf.nn.softmax(pred_mask)`

`pred_mask = tf.argmax(pred_mask, axis=-1)`

`pred_mask = pred_mask[..., tf.newaxis]`

Explanation:
- `softmax` → convert logits to probabilities
- `argmax` → select most probable class per pixel
- `newaxis` → match mask shape `(H, W, 1)`

### Visualization

The project visualizes:
1. Input image
2. Ground truth mask
3. Predicted mask

This is crucial for:
- Qualitative evaluation
- Detecting boundary errors
- Verifying class separation