 # Advanced Machine Learning Techniques Lab (AME 5253)

## Course Information

* **Course Name:** Advanced Machine Learning Techniques Lab
* **Course Code:** AME 5253
* **Program:** M.E – Computer Science and Engineering (Artificial Intelligence & Machine Learning)
* **Academic Year:** 2025–2026
* **Semester:** II

This repository contains all lab experiments performed as part of the **Advanced Machine Learning Techniques Lab**, aligned strictly with the prescribed university syllabus.

---

## Course Objectives

The objectives of this lab are to:

* Apply state-of-the-art machine learning tools and libraries.
* Implement and evaluate generative learning algorithms.
* Apply large language models (LLMs) for practical applications such as prompt engineering and retrieval-augmented generation (RAG).

---

## Repository Structure

```
Advanced_Machine_Learning_Lab_AME5253/
│
├── lab1_<objective_name>/
├── lab2_<objective_name>/
├── lab3_<objective_name>/
├── lab4_<objective_name>/
├── lab5_<objective_name>/
├── lab6_<objective_name>/
├── lab7_<objective_name>/
│
├── README.md   ← (This file)
└── .gitignore
```

Each **lab folder is self-contained** and includes:

* Dataset
* Model
* Code files (tasks)
* Lab-specific README
* Error documentation

---

## Standard Folder Structure (Per Lab)

```
labX_<objective_name>/
│
├── Dataset/
│   ├── raw/
│   └── processed/
│
├── Model/
│   ├── saved_models/
│   └── checkpoints/
│
├── notebooks/          (optional, if notebooks are used)
│
├── task0_<description>.py
├── task0_<description>.py
│
├── requirements.txt
├── .env
├── .env.example
├── errors.txt
├── README.md
└── .gitignore
```

---

## File Naming Convention (MANDATORY)

All code files follow the format:

```
task0_<functionality>.py
```

### Examples

* `task0_data_processing.py`
* `task0_model_training.py`
* `task0_model_evaluation.py`

This convention is followed uniformly across all labs.

---

## Error Documentation (`errors.txt`)

Each lab contains an `errors.txt` file documenting:

* Error message
* Cause of the error
* Resolution steps

This demonstrates debugging and problem-solving skills.

---

## Environment & Dependencies

* Python version and dependencies are listed in `requirements.txt`
* API keys and sensitive information are stored in `.env`
* `.env` is excluded from Git tracking using `.gitignore`

---

## Git Usage Guidelines

* Commit changes **lab-wise**
* Do not commit datasets with large size unless instructed
* Do not commit `.env` files

---

## Declaration

This repository is maintained solely for academic and educational purposes as part of the Advanced Machine Learning Techniques Lab.
