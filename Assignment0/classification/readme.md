# Assignment 0: Neural Network Basics

## 1. Project Overview

This project implements and compares three different neural network architectures (MLP, CNN, LeNet-5) for classifying handwritten digits from the MNIST dataset. The script handles data loading, model training, evaluation, and visualization of the results.

## 2. How to Run

### Prerequisites

-   Python 3.x
-   PyTorch
-   NumPy
-   Matplotlib
-   tqdm

Install dependencies with:
```bash
pip install torch torchvision numpy matplotlib tqdm
```

## 3. Execution Command  
To run the entire training and evaluation process, execute the script from your terminal:
```
python classification\mnist.py
```

### 4. Script Output
**Console Output**   
The script first prints the dataset dimensions. It then trains each model, reporting the test accuracy after each of the 3 epochs. The output is like this:

![console output](MINST_Training.jpg)

**The script generates several plots in the root directory.**
+ **Data Visualization:** 
  + mnist_samples.png   
Shows random samples from the dataset.      
  + mnist_distribution.png:  
Shows the distribution of digits.
+ **Accuracy Plots:**    
  + MLP_Accuracy.png, CNN_Accuracy.png, LeNet5_Accuracy.png: Individual model accuracy per epoch.
+ **Accuracy.png:** A final bar chart comparing the top accuracy of all three models.
### 5. Analysis
The results demonstrate that convolutional architectures (CNN and LeNet-5) outperform the standard MLP on this image classification task. The CNN model achieves the highest accuracy, highlighting the effectiveness of convolutional and pooling layers in capturing spatial features within images. All models train efficiently and achieve high accuracy within just 3 epochs.