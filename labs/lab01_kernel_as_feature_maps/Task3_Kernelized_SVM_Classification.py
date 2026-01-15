from sklearn.metrics import accuracy_score
# import numpy as np
from sklearn.svm import SVC
from data import generate_xor_data
from visual import plot_2d_data

def main():
    X,y=generate_xor_data(n=200)
    plot_2d_data(X,y,title="XOR data - Original space")

    # Linear svm
    linear_svm=SVC(kernel="linear")
    linear_svm.fit(X,y)
    y_pred_linear=linear_svm.predict(X)
    plot_2d_data(X,y_pred_linear,title="Linear SVM Predictions (Fails)")

    # Polynomial kernel svm
    poly_svm=SVC(kernel='poly', degree=2)
    poly_svm.fit(X,y)
    y_pred_poly=poly_svm.predict(X)
    plot_2d_data(X,y_pred_poly,title="Polynomial kernel SVM Predictions (Succeeds)")

    # RBF kernel SVM - radial basis function
    rbf_svm=SVC(kernel='rbf', degree=2)
    rbf_svm.fit(X,y)
    y_pred_rbf=rbf_svm.predict(X)
    plot_2d_data(X,y_pred_rbf,title="RBF kernel SVM Predictions (Succeeds)")

    # print accuracies
    print("Linear SVM Accuracy: ",accuracy_score(y,y_pred_linear))
    print("Polynomial Kernel SVM Accuracy: ",accuracy_score(y,y_pred_poly))
    print("RBF Kernel SVM Accuracy: ",accuracy_score(y,y_pred_rbf))


if __name__=="__main__":
    main()