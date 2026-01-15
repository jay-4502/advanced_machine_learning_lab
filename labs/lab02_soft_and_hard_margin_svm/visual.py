import matplotlib.pyplot as plt # type: ignore
import numpy as np # type: ignore

def linear_data_plot(X,y):
    plt.scatter(X[:,0],X[:,1],c=y, cmap='bwr')
    plt.title("Linearly Seperable Data")
    plt.show()

def hard_linear_data_plot(X,y,w,b,svm_hard):
    plt.figure(figsize=(7,6))

    # Plot data points
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', edgecolors='k')

    # Highlight support vectors
    plt.scatter(
    svm_hard.support_vectors_[:,0],
    svm_hard.support_vectors_[:,1],
    s=120, facecolors='none', edgecolors='k', linewidth=2,
    label='Support Vectors'
)

    # Create X values for line plotting
    x_vals = np.linspace(X[:,0].min()-1, X[:,0].max()+1, 200)

    # Decision boundary: w.x + b = 0
    y_decision = -(w[0] * x_vals + b) / w[1]

    # Margin boundaries: w.x + b = +-1
    y_margin_pos = -(w[0] * x_vals + b - 1) / w[1]
    y_margin_neg = -(w[0] * x_vals + b +1 ) / w[1]

    # Plot lines
    plt.plot(x_vals, y_decision, 'k-', label = "Decision Boundary")
    plt.plot(x_vals, y_margin_pos, 'k--', label = "Margin +1")
    plt.plot(x_vals, y_margin_neg, 'k--', label = "Margin -1")

    # Shade margin area
    plt.fill_between(
        x_vals, y_margin_pos, y_margin_neg,
        color='gray', alpha=0.2, label = "Margin Area"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Hard Margin SVM with Margin Visualization")
    plt.legend()
    plt.show()


def overlap_data_plot(X_overlap,y_overlap,svm_soft, w ,b):
    plt.scatter(X_overlap[:,0], X_overlap[:,1], c=y_overlap, cmap="bwr")
    plt.title("Overlapping data")
    plt.show()

    plt.figure(figsize=(7,6))

    # Plot data points
    plt.scatter(X_overlap[:, 0], X_overlap[:, 1], c=y_overlap, cmap='bwr', edgecolors='k')

    # Highlight support vectors
    plt.scatter(
    svm_soft.support_vectors_[:,0],
    svm_soft.support_vectors_[:,1],
    s=120, facecolors='none', edgecolors='k', linewidth=2,
    label='Support Vectors'
)

    # Create X values for line plotting
    # decision boundary and margins
    x_vals = np.linspace(X_overlap[:,0].min()-1, X_overlap[:,0].max()+1, 200)

    # Decision boundary: w.x + b = 0
    y_decision = -(w[0] * x_vals + b) / w[1]

    # Margin boundaries: w.x + b = +-1
    y_margin_pos = -(w[0] * x_vals + b - 1) / w[1]
    y_margin_neg = -(w[0] * x_vals + b +1 ) / w[1]

    # Plot lines
    plt.plot(x_vals, y_decision, 'k-', label = "Decision Boundary")
    plt.plot(x_vals, y_margin_pos, 'k--', label = "Margin +1")
    plt.plot(x_vals, y_margin_neg, 'k--', label = "Margin -1")

    # Shade margin area
    plt.fill_between(
        x_vals, y_margin_pos, y_margin_neg,
        color='gray', alpha=0.2, label = "Margin Area"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Hard Margin SVM with Margin Visualization on overlapping data")
    plt.legend()
    plt.show()


def overlap_soft_plot(X_overlap,y_overlap,svm_soft, w_soft ,b_soft):
    plt.figure(figsize=(7,6))
    plt.scatter(X_overlap[:,0], X_overlap[:,1],
                c=y_overlap, cmap='bwr', edgecolors='k')

    #support vectors
    plt.scatter(
        svm_soft.support_vectors_[:,0],
        svm_soft.support_vectors_[:,1],
        s=120, facecolors='none', edgecolors='k', linewidth=2,
        label='Support Vectors'
    )

    # Create X values for line plotting
    # decision boundary and margins
    x_vals = np.linspace(X_overlap[:,0].min()-1, X_overlap[:,0].max()+1, 200)

    # Decision boundary: w.x + b = 0
    y_decision = -(w_soft[0] * x_vals + b_soft) / w_soft[1]

    # Margin boundaries: w.x + b = +-1
    y_margin_pos = -(w_soft[0] * x_vals + b_soft - 1) / w_soft[1]
    y_margin_neg = -(w_soft[0] * x_vals + b_soft +1 ) / w_soft[1]

    # Plot lines
    plt.plot(x_vals, y_decision, 'k-', label = "Decision Boundary")
    plt.plot(x_vals, y_margin_pos, 'k--', label = "Margin +1")
    plt.plot(x_vals, y_margin_neg, 'k--', label = "Margin -1")

    # Shade margin area
    plt.fill_between(
        x_vals, y_margin_pos, y_margin_neg,
        color='gray', alpha=0.2, label = "Margin Area"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Soft Margin SVM with Margin Visualization on overlapping data")
    plt.legend()
    plt.show()

def soft_margin_plot(X_overlap, y_overlap, svm_soft1, w_soft,b_soft):
    plt.figure(figsize=(7,6))
    plt.scatter(X_overlap[:,0], X_overlap[:,1],c=y_overlap, cmap='bwr', edgecolors='k')

    #support vectors
    plt.scatter(
        svm_soft1.support_vectors_[:,0],
        svm_soft1.support_vectors_[:,1],
        s=120, facecolors='none', edgecolors='k', linewidth=2,
        label='Support Vectors'
    )

    # Create X values for line plotting
    # decision boundary and margins
    x_vals = np.linspace(X_overlap[:,0].min()-1, X_overlap[:,0].max()+1, 200)

    # Decision boundary: w.x + b = 0
    y_decision = -(w_soft[0] * x_vals + b_soft) / w_soft[1]

    # Margin boundaries: w.x + b = +-1
    y_margin_pos = -(w_soft[0] * x_vals + b_soft - 1) / w_soft[1]
    y_margin_neg = -(w_soft[0] * x_vals + b_soft +1 ) / w_soft[1]

    # Plot lines
    plt.plot(x_vals, y_decision, 'k-', label = "Decision Boundary")
    plt.plot(x_vals, y_margin_pos, 'k--', label = "Margin +1")
    plt.plot(x_vals, y_margin_neg, 'k--', label = "Margin -1")

    # Shade margin area
    plt.fill_between(
        x_vals, y_margin_pos, y_margin_neg,
        color='gray', alpha=0.2, label = "Margin Area"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Soft Margin SVM with Margin Visualization on overlapping data (c=0.1)")
    plt.legend()
    plt.show()

    