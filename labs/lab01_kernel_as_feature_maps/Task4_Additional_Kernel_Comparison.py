import numpy as np # type: ignore
from sklearn.svm import SVC # type: ignore
from data import generate_xor_data
from visual import plot_2d_data
from sklearn.metrics import accuracy_score # type: ignore


def main():
    X,y=generate_xor_data(n=200)
    plot_2d_data(X,y,title="XOR data - Original space")

    # Laplasian svm
    def laplacian_kernel(X, Y):
        gamma = 0.5
        return np.exp(-gamma * np.linalg.norm(X[:, None] - Y, axis=2))

    model_lap = SVC(kernel=laplacian_kernel)
    model_lap.fit(X, y)
    y_pred_lap=model_lap.predict(X)
    plot_2d_data(X,y_pred_lap,title="Laplacian kernel prediction")

    # print accuracies 
    print("Laplacian Kernel Accuracy: ",accuracy_score(y,y_pred_lap))

    # Sigmoid Kernel SVM
    sig_svm = SVC(kernel="sigmoid")
    sig_svm.fit(X, y)
    y_pred_sig = sig_svm.predict(X)
    sig_acc = accuracy_score(y, y_pred_sig)
    print(f"Sigmoid Kernel Accuracy on XOR Data: {sig_acc:.2f}")
    plot_2d_data(X, y_pred_sig, title="Sigmoid Kernel Predictions")


if __name__=="__main__":
    main()
