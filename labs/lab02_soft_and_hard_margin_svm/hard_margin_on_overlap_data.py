import numpy as np
import pandas as pd
from generate_data import generate_overlapping_data
from visual import overlap_data_plot

def main():
    X,y,svm_hard,w,b=generate_overlapping_data()
    overlap_data_plot(X,y,svm_hard, w ,b)

if __name__=="__main__":
    main()



