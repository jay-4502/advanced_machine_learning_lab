import numpy as np
import pandas as pd
from generate_data import soft_margin
from visual import overlap_soft_plot

def main():
    C=[0.01,0.1,100]
    for c in C:
        X_overlap,y_overlap,svm_soft, w_soft ,b_soft=soft_margin(c)
        overlap_soft_plot(X_overlap,y_overlap,svm_soft, w_soft ,b_soft)

if __name__=="__main__":
    main()



