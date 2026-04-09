# 4VNfoods Classification

## Summary
- This repository focuses on image classification of 4 Vietnamese foods using PyTorch.
- Supported architectures include MLP, SimpleCNN, miniVGG, VGG16, and ResNet18.

## Dataset
- Source: [30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods)
- This project uses 4 classes: Banh mi, Banh trang nuong, Com tam, Pho.
- Splits are stored in:
  - `datasets/dataset/Train`
  - `datasets/dataset/Val`
  - `datasets/dataset/Test`

## Classification Models
- MLP: `model/mlp.py`
- SimpleCNN and miniVGG: `model/cnn.py`
- VGG variants: `model/vggnet.py`
- ResNet variants: `model/resnet.py`

## How To Run
```bash
git clone https://github.com/Harly-1506/4VNfoods-Deep-learning.git
cd 4VNfoods-Deep-learning
python classifi_main.py
```

## Classification Results
| Methods             | Accuracy | Loss     | Val_Accuracy | Val_Loss | Test_accuracy |
|---------------------|----------|----------|--------------|----------|---------------|
| Resnet18_pretrained | 99.926   | 6.78E-05 | 96.907       | 0.1106   | 95.886        |
| Resnet18            | 99.486   | 0.0003   | 80.154       | 0.7141   | 78.663        |
| VGG16_pretrained    | 99.266   | 0.0005   | 94.587       | 0.4035   | 95.758        |
| VGG16               | 95.229   | 0.0030   | 78.350       | 0.6939   | 77.763        |
| miniVGG             | 99.926   | 0.0001   | 82.989       | 0.6325   | 87.917        |
| SimpleCNN           | 99.559   | 0.0008   | 86.597       | 0.3855   | 86.632        |
| MLP_4hidden512node  | 53.651   | 0.0678   | 45.103       | 2.8904   | 47.043        |
| MLP_3hidden1024node | 44.403   | 0.1080   | 34.278       | 4.8297   | 38.946        |
| MLP_3hidden512node  | 55.486   | 0.0707   | 40.721       | 5.5563   | 44.987        |
| MLP_4hidden         | 47.706   | 0.0583   | 37.886       | 2.3706   | 38.303        |
| MLP_3hidden         | 49.761   | 0.0512   | 36.082       | 3.0187   | 41.902        |
| MLP_2hidden         | 48.844   | 0.0438   | 40.979       | 1.6916   | 41.516        |

---
Author: Harly
# CS231_30VNFoods
