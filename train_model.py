# train_model.py (Transfer Learning with MobileNetV2 on ImageNet)

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
import os

MODEL_PATH = 'model/mobilenetv2_imagenet.h5'

# Load pre-trained MobileNetV2
print("📥 Loading MobileNetV2 pre-trained on ImageNet...")
model = MobileNetV2(weights='imagenet')
print("✅ Model loaded.")

# Save the model for later use in predict.py
os.makedirs("model", exist_ok=True)
model.save(MODEL_PATH)
print(f"💾 Model saved to {MODEL_PATH}")


# OPTIONAL: Quick test on a sample image
if __name__ == "__main__":
    sample_path = "test_image.jpg"  # put any image here for a quick check
    if os.path.exists(sample_path):
        img = image.load_img(sample_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        preds = model.predict(x)
        print("🔍 Prediction:", decode_predictions(preds, top=3)[0])
    else:
        print("ℹ️ No test image found — skipping test prediction.")
