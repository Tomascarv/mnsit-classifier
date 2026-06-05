# MNIST Handwritten Digit Classifier

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://tensorflow.org)

## 📌 Overview
Simple neural network to recognize handwritten digits (0–9) using the MNIST dataset.  
**Test accuracy: ~98%**

> 使用MNIST数据集实现简单神经网络识别手写数字，测试准确率约98%。

## 🎯 Why this project?
This is my first deep learning project, built as part of my application for a **Bachelor's degree in Artificial Intelligence in China**. It demonstrates:
- Basic deep learning workflow (loading data, training, evaluation)
- Clean coding habits and documentation

## 🧠 Model Architecture
| Layer | Type | Output shape | Parameters |
|-------|------|--------------|------------|
| 0     | Flatten | 784 | 0 |
| 1     | Dense (ReLU) | 128 | 100,480 |
| 2     | Dense (Softmax) | 10 | 1,290 |
**Total:** 101,770 trainable parameters

## 🚀 How to run
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/mnist-classifier.git
cd mnist-classifier

# Install dependencies
pip install -r requirements.txt

# Run training
python mnist_classifier.py
````
📊 Results

  -Test accuracy: 0.978

  -Test loss: 0.072

  -Training time: ~2 min on CPU

https://images/training_curves.png
Accuracy and loss over 5 epochs

https://images/predictions_sample.png
10 random test images with predictions

👤 Author

Tomas Carvalho Mendes – French high school student (11th year)
Aiming for Bachelor in AI in China – CSC scholarship applicant
