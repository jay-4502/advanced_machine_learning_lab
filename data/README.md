# Advanced Machine Learning Lab

This repository contains implementations and experiments conducted as part of the **Advanced Machine Learning Laboratory**.
The lab focuses on understanding **core theoretical concepts** and their **practical implementation**, with an emphasis on **kernel methods, probabilistic models, deep generative models, and autoregressive learning**.

---

## 🎯 Course Objectives

* Understand advanced machine learning concepts beyond basic supervised learning
* Implement and visualize **kernel methods and SVMs**
* Explore **probabilistic modeling** techniques
* Learn modern **deep generative models**
* Develop intuition through **visualization and experiments**

---

## 🗂️ Repository Structure

```
ADVANCED_MACHINE_LEARNING_LAB/
│
├── data/
│   ├── raw/                 # Original datasets
│   └── processed/           # Preprocessed datasets
│
├── labs/
│   ├── lab1_kernel_as_feature_maps/
│   │   ├── data.py
│   │   ├── visual.py
│   │   ├── Task0_Linear_Data_Visualization.py
│   │   ├── Task1_XOR_Data_Visualization.py
│   │   ├── Task2_Polynomial_Feature_Mapping.py
│   │   ├── Task3_Kernelized_SVM_Classification.py
│   │   ├── Task4_Additional_Kernel_Comparison.py
│   │   └── readme.md
│   │
│   ├── lab02_kernel_matrix_and_svm/
│   ├── lab03_gaussian_mixture_models/
│   ├── lab04_variational_autoencoders/
│   ├── lab05_gans_and_variants/
│   ├── lab06_gans_and_variants_advanced/
│   └── lab07_autoregressive_models/
│
├── models/                  # Saved models (if any)
├── notebooks/               # Jupyter notebooks (experiments)
├── src/                     # Shared utility code
├── logs/                    # Execution and error logs
│
├── requirements.txt         # Python dependencies
├── .gitignore
├── .env
└── README.md
```

---

## 🧪 Lab Overview

### 🔹 Lab 1: Kernel as Feature Maps

* Linear vs Nonlinear separability
* XOR data visualization
* Polynomial feature mapping
* Kernelized SVMs
* Additional kernels (Laplacian)

### 🔹 Lab 2: Kernel Matrix and SVM Theory



### 🔹 Lab 3: Gaussian Mixture Models


### 🔹 Lab 4: Variational Autoencoders


### 🔹 Lab 5 & 6: GANs and Variants


### 🔹 Lab 7: Autoregressive Models


---

## 🛠️ Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

Main libraries used:

* Python 3.9+
* NumPy
* Matplotlib
* scikit-learn

---

## ▶️ How to Run a Lab

Navigate to a lab directory and execute the task files:

```bash
cd labs/lab1_kernel_as_feature_maps
python Task1_XOR_Data_Visualization.py
```

---

## 📊 Visualization

The lab emphasizes **visual intuition**, especially for:

* Kernel behavior
* Feature space transformations
* Decision boundaries of SVMs

Custom plotting utilities are provided in `visual.py`.

---

## 🎓 Learning Outcomes

By completing this lab, you will be able to:

* Explain and implement kernel tricks
* Choose appropriate kernels for different data distributions
* Visualize and interpret SVM decision boundaries
* Understand modern generative modeling techniques

---

## 📌 Notes

* This repository is intended for **educational purposes**
* Each lab folder contains its own `readme.md` with task-specific details
* Code is modular and reusable across experiments

---

## ✍️ Author

**Advanced Machine Learning Lab**
Academic coursework & experimental implementations
