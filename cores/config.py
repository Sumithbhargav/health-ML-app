"""Which saved lung-cancer models the app loads, with the settings each was trained with.

All values come from `Lung_Cancer_Detection_final.ipynb`:
  * "tuned" = the models re-trained with the best hyper-parameters (sections 1.4 / 2.4 / 3.4),
    saved as `outputs/*_tuned.pth`.  These are the app's default.
  * "baseline" = the first-pass models (sections 1.1 / 2.1 / 3.1), saved as `outputs/*_baseline.pth`.
The test-set metrics are the ones the notebook printed (290 held-out images: 46 non-cancerous, 244 cancerous).
"""
from .models import CustomCNN, HybridModel, PretrainedClassifier

IMG_SIZE = 224                                     # notebook: IMG_SIZE
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # notebook: ImageNet statistics
THRESHOLD = 0.5                                    # notebook evaluate(): y_pred = (y_prob >= 0.5)
CLASS_NAMES = ["Non-cancerous", "Cancerous"]       # label 0 / label 1

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp"}   # notebook: IMG_EXTS
MAX_UPLOAD_MB = 10
MIN_SIDE_PX = 64
MAX_SIDE_PX = 8000

# Training data facts used for "is this image like the training images?" warnings (notebook EDA §3.2)
TRAIN_IMAGE_MODE = "L"          # every training image was 8-bit grayscale
TRAIN_IMAGE_SIZE = (256, 256)   # every training image was 256 x 256

LUNG_MODELS = {
    "tuned": [
        dict(key="custom_cnn", name="Custom CNN", file="custom_cnn_tuned.pth",
             build=lambda: CustomCNN(base_filters=48, fc_units=128, dropout=0.5),
             what="4-block convolutional network trained from scratch",
             metrics=dict(accuracy=0.9379, sensitivity=0.9877, specificity=0.6739, auc=0.9187)),
        dict(key="pretrained", name="Pre-trained ResNet-50", file="pretrained_tuned.pth",
             build=lambda: PretrainedClassifier("resnet50", dropout=0.2, trainable="last_block"),
             what="ImageNet ResNet-50 fine-tuned on the CT images (transfer learning)",
             metrics=dict(accuracy=0.9345, sensitivity=0.9467, specificity=0.8696, auc=0.9816)),
        dict(key="hybrid", name="Hybrid (EfficientNet-B0 + CNN)", file="hybrid_tuned.pth",
             build=lambda: HybridModel("efficientnet_b0", trainable="last_block", custom_filters=16,
                                       hidden=256, dropout=0.3),
             what="EfficientNet-B0 features fused with a small custom CNN through an attention layer",
             metrics=dict(accuracy=0.9655, sensitivity=1.0000, specificity=0.7826, auc=0.9831)),
    ],
    "baseline": [
        dict(key="custom_cnn", name="Custom CNN", file="custom_cnn_baseline.pth",
             build=lambda: CustomCNN(),
             what="4-block convolutional network trained from scratch",
             metrics=dict(accuracy=0.8897, sensitivity=0.9139, specificity=0.7609, auc=0.9248)),
        dict(key="pretrained", name="Pre-trained ResNet-50", file="pretrained_baseline.pth",
             build=lambda: PretrainedClassifier("resnet50", dropout=0.4, trainable="last_block"),
             what="ImageNet ResNet-50 fine-tuned on the CT images (transfer learning)",
             metrics=dict(accuracy=0.8828, sensitivity=0.8893, specificity=0.8478, auc=0.9619)),
        dict(key="hybrid", name="Hybrid (EfficientNet-B0 + CNN)", file="hybrid_baseline.pth",
             build=lambda: HybridModel("efficientnet_b0", trainable="last_block", custom_filters=16,
                                       hidden=256, dropout=0.4),
             what="EfficientNet-B0 features fused with a small custom CNN through an attention layer",
             metrics=dict(accuracy=0.9517, sensitivity=0.9713, specificity=0.8478, auc=0.9776)),
    ],
}
