# Leaf check

A Streamlit app for screening tomato, potato and bell pepper leaf photos. It uses a frozen MobileNetV3 Small backbone with a trained 15-class head. Each result includes an image-specific Grad-CAM overlay. The model and label order are bundled in [model.pt](model.pt).

**[Open Leaf check on Streamlit Community Cloud](https://leaf-check-seshasai.streamlit.app/)**

## Run the app

Use Python 3.12 on Windows or Linux x86-64. From the repository root, create and activate a virtual environment, then run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the displayed local URL. Choose the crop, then upload a JPEG or PNG photo of one leaf, at most 8 MB and 16 megapixels. A crop mismatch or score below 50% prompts review. Uploaded files are processed in server memory.

## Measured performance

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| RGB statistics and logistic regression | 49.11% | 0.485 | 0.442 | 0.440 |
| MobileNetV3 Small and linear head | 94.96% | 0.943 | 0.949 | 0.946 |

The classifier got 2,939 of 3,095 test images right, including all low-score cases in the denominator. 11 affected leaves were classified as healthy. Local CPU inference including decoding and Grad-CAM took 46.9 ms median and 56.8 ms at the 95th percentile over 50 warm runs. These timings exclude network and browser overhead.

![Training loss and validation macro F1](results/training.svg)
![Test-set confusion matrix](results/confusion.svg)

### Grad-CAM examples

The left side shows the model input. Orange on the right indicates regions contributing to the top class. The examples are the first correct and first incorrect test predictions in manifest order.

| Actual class | Predicted class | Input and overlay |
|---|---|---|
| Pepper__bell___Bacterial_spot | Pepper__bell___Bacterial_spot | ![Correct match](results/correct.png) |
| Pepper__bell___Bacterial_spot | Pepper__bell___healthy | ![Incorrect match](results/error.png) |

## Reproduce the experiment

1. Download [PlantVillage from Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) as `plant.zip` in the root directory. Leave it compressed. The first run downloads [ImageNet weights from Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
2. Install training support with `python -m pip install scikit-learn==1.7.2`. Run `python train.py` from the repository root. This replaces the model and evaluation artifacts. The feature cache in `.cache` is keyed to the manifest. Change its version if modifying preprocessing or the backbone.
3. Run `python plots.py` and `python -m unittest -v test_project`. Tests use the saved checkpoint and results. The training archive is unnecessary for inference or tests.

The archive contained 41,278 image files, including nested copies. SHA-256 deduplication retained 20,626 files. A per-class shuffle with seed 42 assigned 14,438 to training, 3,091 to validation and 3,095 to testing. Images were resized to 160 × 160 RGB and normalised with ImageNet statistics. No augmentation was used. The 576 pooled features were standardised using training data. AdamW trained the linear head for 30 epochs with batch size 128 and learning rate 0.003. Epoch 20 had the highest validation macro F1 (0.942). The score threshold search starts at 0.50 in 0.05 steps through 0.95, seeking at least 95% validation accuracy with at least half of examples retained, defaulting to 0.95 if none qualifies.

[Metrics](results/metrics.json) · [Split manifest](results/split.csv) · [Test predictions](results/predictions.csv) · [Confusion counts](results/confusion.csv) · [Epoch log](results/epochs.csv) · [Project report](Plant%20Disease%20Detection%20Report.pdf)

## Deploy

In [Streamlit Community Cloud](https://share.streamlit.io/), select this repository, branch `main`, file `app.py`, and Python 3.12 under advanced settings. No secrets or training data are required. Check all three crop selections and compare a known photo with local inference.

## Limits

The evaluation is image-level. Related views of one plant may occur in different splits. PlantVillage backgrounds differ from real farms. Scores are uncalibrated and unrelated photos can receive confident labels. Grad-CAM does not delineate lesions. Confirm concerns with an agricultural adviser before making treatment decisions.
