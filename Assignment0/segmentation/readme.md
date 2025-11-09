# Assignment 0: Neural Network Basics

## 1. Project Overview

This project implements U-Net for image segmentation from the citycape dataset. The script handles data loading, model training, evaluation, and visualization of the results.

## 2. Execution Command  
To run the entire training and evaluation process, execute the script from your terminal:
```
python segmentation\train.py --data_root segmentation\citycapes
python segmentation\visualize.py --data_root segmentation\citycapes
python segmentation\test.py --data_root segmentation\citycapes
```

### 4. Script Output
**Console Output**   
The script trains the U-Net model, visualize the results and test mIoU. The output is like this:

![console output](Citycapes_training_1.jpg)
![console output](Citycapes_training_2.jpg)

and the mIoU testing result is 0.3214.

**The script generates several plots in the results directory.**
+ **Testing results in the results folder**    
  + figure0.png, figure1.png, figure2.png: segmentation and overlay of the picture dataset.
### 5. Analysis
The results demonstrate that U-Net works well on this segmentation task. But due to the large number of parameters of the U-Net, the speed of training is relatively low on my laptop.