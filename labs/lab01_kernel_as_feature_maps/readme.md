# Lab 1: Kernel Methods as Feature Maps

## Objective

The objective of this laboratory experiment is to study kernel functions as feature maps and to understand how linear models can be extended to solve non-linear classification problems using feature transformations and kernelized Support Vector Machines (SVMs).

---

## Syllabus Mapping

This experiment aligns with the following syllabus topics:

- Kernel functions as feature maps
- Explicit and implicit feature transformations
- Types of kernel functions and their hyperparameters
- Nonlinear Support Vector Machines (SVMs)

**Course Outcome:** CO1

---

## Tasks Overview

### Task 0: Linear Data Visualization
**Folder Name:** `Task0_Linear_Data_Visualization`

This task focuses on generating and visualizing linearly separable 2D data to understand basic data distributions and linear separability.

---

### Task 1: XOR Data Visualization
**Folder Name:** `Task1_XOR_Data_Visualization`

This task introduces the XOR dataset, a classic example of non-linearly separable data, and visualizes it in the original input space.

---

### Task 2: Polynomial Feature Mapping with Logistic Regression
**Folder Name:** `Task2_Polynomial_Feature_Mapping_Logistic_Regression`

In this task, logistic regression is applied to XOR data:
- First in the original feature space (fails)
- Then after polynomial feature transformation (succeeds)

This demonstrates explicit feature mapping for non-linear classification.

---

### Task 3: Kernelized Support Vector Machines
**Folder Name:** `Task3_Kernelized_SVM_Classification`

This task implements Support Vector Machines with different kernels:
- Linear Kernel
- Polynomial Kernel
- Radial Basis Function (RBF) Kernel

The performance of each kernel is evaluated and visualized.

---

### Task 4: Additional Kernel Comparison
**Folder Name:** `Task4_Additional_Kernel_Comparison`

This task extends the analysis by applying additional kernel functions such as:
- Sigmoid Kernel
- Higher-degree Polynomial Kernel

The impact of kernel choice and hyperparameters on classification accuracy is studied.

---

## Dataset Description

The datasets used in this lab are synthetically generated and stored in memory using helper functions.

- `data.py`: Synthetic data generator for linear and XOR datasets

No external dataset files are required.

---

## Visualization Utilities

- `visual.py`: Provides 2D scatter plot utilities for visualizing data points and classification predictions

---

## Models Implemented

- Logistic Regression (Linear and Polynomial Feature Space)
- Support Vector Machine (SVM) with:
  - Linear Kernel
  - Polynomial Kernel
  - Radial Basis Function (RBF) Kernel
  - Additional kernels (Task 4)

---

## Dependencies

The following Python libraries are required:

- NumPy
- Matplotlib
- Scikit-learn

Install dependencies using:

```bash
pip install -r requirements.txt
