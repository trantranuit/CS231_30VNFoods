import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import LabelEncoder
from torchvision import transforms

root_train = "/content/4VNfoods_Project/datasets/dataset/Train"
root_val = "/content/4VNfoods_Project/datasets/dataset/Val"
root_test =  "/content/4VNfoods_Project/datasets/dataset/Test"


Name_food = {
    0:"Banh mi",
    1:"Banh Trang",
    2:"Com tam",
    3:"Pho"
}

#augmentation
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    # transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.RandomGrayscale(p = 0.2),
    transforms.RandomAdjustSharpness(sharpness_factor=2),
    # A.RandomBrightnessContrast(p=0.2),
    
])
test_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

train_seg= transforms.Compose([
    transforms.Resize((224,224)),
    # transforms.RandomCrop(224),
    # transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    
])
def get_path_images_labels(path):
  images = []
  labels = []
  for label in os.listdir(path):
    for image in os.listdir(path + "/" + label):
      images.append(path + "/" + label + "/" + image)
      labels.append(label)
  return images, labels


def getAllDataset():
  train_paths, train_labels = get_path_images_labels(root_train)
  val_paths, val_labels = get_path_images_labels(root_val)
  test_paths, test_labels = get_path_images_labels(root_test)

  lb = LabelEncoder()
  train_labels = lb.fit_transform(train_labels)
  val_labels = lb.fit_transform(val_labels)
  test_labels = lb.fit_transform(test_labels)

  return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels


def plot_images(train_loader):
  samples, labels = iter(train_loader).next()

  fig = plt.figure(figsize=(16,24))
  for i in range(24):
      a = fig.add_subplot(4,6,i+1)
      a.set_title(Name_food[labels[i].item()])
      a.axis('off')
      a.imshow(np.transpose(samples[i].numpy(), (1,2,0)))
  plt.subplots_adjust(bottom=0.2, top=0.6, hspace=0)
