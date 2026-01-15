import numpy as np # type: ignore
import pandas as pd # type: ignore
from sklearn.datasets import make_blobs # type: ignore
from sklearn.svm import SVC

def generate_linear_data():
    X,y = make_blobs(n_samples=100, centers=2, random_state=42, cluster_std=1.0)
    y=np.where(y==0,-1,1)
    return X,y

def generate_linear_data_hard():
    X,y = make_blobs(n_samples=100, centers=2, random_state=42, cluster_std=1.0)
    y=np.where(y==0,-1,1)

    svm_hard=SVC(kernel="linear",C=1e6)
    svm_hard.fit(X,y)

    w=svm_hard.coef_[0]
    b=svm_hard.intercept_[0]
    return X,y,w,b,svm_hard

def generate_overlapping_data():
    X_overlap, y_overlap = make_blobs(n_samples=100, centers=2, random_state=42, cluster_std=3)
    y_overlap=np.where(y_overlap==0,-1,1)

    svm_hard=SVC(kernel="linear", C=1e6)
    svm_hard.fit(X_overlap, y_overlap)

    w=svm_hard.coef_[0]
    b=svm_hard.intercept_[0]

    return X_overlap, y_overlap, svm_hard, w,b

def soft_margin_with_diff_c():
    X_overlap, y_overlap = make_blobs(n_samples=100, centers=2, random_state=42, cluster_std=3)
    y_overlap=np.where(y_overlap==0,-1,1)

    svm_soft=SVC(kernel="linear",C=1.0)
    svm_soft.fit(X_overlap, y_overlap)

    w_soft=svm_soft.coef_[0]
    b_soft=svm_soft.intercept_[0]
    return X_overlap, y_overlap, svm_soft, w_soft,b_soft

def soft_margin(c):
    X_overlap, y_overlap = make_blobs(n_samples=100, centers=2, random_state=42, cluster_std=3)
    y_overlap=np.where(y_overlap==0,-1,1)

    svm_soft1=SVC(kernel="linear",C=c)
    svm_soft1.fit(X_overlap, y_overlap)

        # print("Number of support vectors: ", len(svm_soft1.support_vectors_))

        #plot soft margin decision boundary
    w_soft=svm_soft1.coef_[0]
    b_soft=svm_soft1.intercept_[0] 

    return X_overlap, y_overlap, svm_soft1, w_soft,b_soft




