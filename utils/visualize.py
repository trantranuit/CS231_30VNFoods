import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tqdm
from sklearn.metrics import confusion_matrix



def plot_cm(model, testloader):

  y_true = []
  y_pred = []
  
  for i, (images, labels) in tqdm.tqdm(
        enumerate(testloader), total = len(testloader), leave = True, colour = "blue", desc = f"Testing",
        bar_format="{desc}: {percentage:3.0f}%|{bar:50}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
    ):
      images = images.cuda(non_blocking = True)
      labels = labels.cuda(non_blocking = True)
        
      y_true.extend(labels.cpu().numpy())
    
      outputs=model(images)
    
      _, predicted = outputs.max(1)
      y_pred.extend(predicted.cpu().numpy())

    
  cf_matrix = confusion_matrix(y_true, y_pred)
  cmn = cf_matrix.astype('float') / cf_matrix.sum(axis=1)[:, np.newaxis]
  class_names = ( "Bánh mì","Cơm tấm","Phở","Bánh tráng nướng")
  
  # Create pandas dataframe
  dataframe = pd.DataFrame(cmn, index=class_names, columns=class_names)
  plt.figure(figsize=(8, 6))
  
  # Create heatmap
  sns.heatmap(dataframe, annot=True, cbar=None,cmap="YlGnBu",fmt=".2f")
  
  plt.title("Confusion Matrix"), plt.tight_layout()
  
  plt.ylabel("True Class"), 
  plt.xlabel("Predicted Class")
  plt.show()
