# 🩺 Skin Lesion Classification 

## 📂 Project Structure

SkinLesionClassifier/
│
├── dataset/
│   ├── HAM10000_images_part_1/
│   ├── HAM10000_images_part_2/
│   └── HAM10000_metadata.csv
│
├── saved_models/
│   └── skin_model.pth
│
├── dataset.py
├── model.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

## 📊 Dataset

This project uses the **HAM10000 (Human Against Machine with 10000 Training Images)** dataset.

Download it from Kaggle:

https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

After downloading, place the dataset inside the project directory:

```
dataset/
│
├── HAM10000_images_part_1/
├── HAM10000_images_part_2/
└── HAM10000_metadata.csv
```

> **Note:** The dataset is not included in this repository due to its size and licensing.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPOSITORY>.git
cd <YOUR_REPOSITORY>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Training the Model

Run:

```bash
python train.py
```

After training, the model will be saved inside:

```
saved_models/
```

---

## 🔍 Predicting on a New Image

Place a test image in the project folder (for example, `sample.jpg`) and run:

```bash
python predict.py
```

Example output:

```
Prediction : Benign
Confidence : 78.70%
```

