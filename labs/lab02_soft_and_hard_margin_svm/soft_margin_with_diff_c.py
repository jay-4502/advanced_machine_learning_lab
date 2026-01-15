import numpy as np
import pandas as pd
from generate_data import soft_margin
from visual import soft_margin_plot

def main():
    X_overlap,y_overlap,svm_soft, w_soft ,b_soft=soft_margin()
    soft_margin_plot(X_overlap,y_overlap,svm_soft, w_soft ,b_soft)

if __name__=="__main__":
    main()