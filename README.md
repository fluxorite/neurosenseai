<div align="center">

# 🧠 NeuroSenseAI

**Offline Image Recognition & Classification CLI powered by Scikit-Learn, Pillow & Rich**

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-MLPClassifier-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Termux%20%7C%20Linux%20%7C%20Windows%20%7C%20macOS-00C853?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

*Train your own offline vision model, classify images in seconds, and export styled AI verification cards directly from your terminal.*

[Features](#-features) • [Sample Result](#-sample-result) • [Project Structure](#-project-structure) • [Installation](#-installation)

</div>

---

## ✨ Features

- **100% Offline AI** — Train and run image classification locally with zero cloud APIs or internet required.
- **Pro AI Verification Card** — Automatically generates a dark HUD report image (`Verified_<Label>_<Timestamp>.jpg`) with confidence progress bar and timestamp.
- **Dataset Management** — View sample counts, rename categories, or delete poorly trained classes right from the menu.
- **Responsive Terminal UI** — Clean `Rich` interface with auto-redraw support for Termux zoom and desktop terminals.
- **Cross-Platform** — Works seamlessly on **Termux (Android)**, **Linux**, **Windows**, and **macOS**.

---

## 📸 Sample Result

| Original Input | AI Verified Output |
| :---: | :---: |
| <img src="Rose.jpg" alt="Original Image" width="380"/> | <img src="Verified_Rose_20261205_200435.jpg" alt="AI Verified Result" width="380"/> |
| [View Original (`Rose.jpg`)](Rose.jpg) | [View Result (`Verified_Rose_20261205_200435.jpg`)](Verified_Rose_20261205_200435.jpg) |

---

## 📁 Project Structure

```text
NeuroSenseAI/
├── LICENSE
├── NeuroSenseAi.py
├── README.md
├── Rose.jpg
└── Verified_Rose_20261205_200435.jpg
```

---

## ⚙️ Requirements

- **Python 3.8+**
- `numpy`
- `pillow`
- `scikit-learn`
- `rich`

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/fluxorite/neurosenseai.git
cd neurosenseai
```

### 2. Install Dependencies

#### 📱 Termux (Android)
```bash
pkg update && pkg upgrade -y
pkg install python python-numpy -y
pip install pillow scikit-learn rich
```

#### 💻 Windows / Linux / macOS
```bash
pip install numpy pillow scikit-learn rich
```

---

## 🖥️ Usage

Start the application:

```bash
python NeuroSenseAi.py
```

### Menu Options

| Option | Action | Description |
| :---: | :--- | :--- |
| `[1]` | 🧠 **Update & Train Dataset** | Train the neural network with a folder of images |
| `[2]` | 🔍 **Vision Prediction Mode** | Scan an image, predict its category, and save a verified report card |
| `[3]` | 📦 **View Database Samples** | Display all trained categories and sample counts |
| `[4]` | 📝 **Rename AI Category** | Rename an existing category label |
| `[5]` | ❌ **Delete Data Category** | Remove a category and retrain/clean the database |
| `[6]` | 🚪 **Exit Neural System** | Safely exit the program |

---

## 🎯 How to Train Your Own Categories

1. Create a folder named after the object you want to detect (e.g., `dog`).
2. Add at least **10–15 varied images** of that object inside the folder.
3. Run `python NeuroSenseAi.py`, select **`[1]`**, enter the folder path, and enter the category name (e.g., `dog`).
4. Repeat for at least **one more category** (e.g., `cat`) — training requires a **minimum of 2 categories**.

> **Tips for Better Accuracy:**
> - Use diverse angles, lighting, and backgrounds instead of duplicating the same image.
> - If a category gives poor predictions, delete it with option **`[5]`** and retrain with cleaner images.

---

## 🔎 How to Predict

1. Select option **`[2]`** from the main menu.
2. Enter the path to the image you want to analyze (e.g., `rose.jpg`).
3. The terminal displays the detected label and confidence score, and saves a styled report card inside the `verified_images/` folder.

---

## 💾 Data Location

| Operating System | Data & Model Path |
| :--- | :--- |
| **Termux / Linux** | `~/.local/share/NeuroSenseAI` |
| **Windows** | `%APPDATA%\NeuroSenseAI` |
| **macOS** | `~/Library/Application Support/NeuroSenseAI` |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**HANSRAJ**