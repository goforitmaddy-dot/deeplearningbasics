import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
from torch import nn

# torchvision.datasets -get data and data handling functions from here
# torchvision.models - get pretrained models that you can use
#torchvisio.transforms - function for manipulating vison data into suitable numbers
#torch.utils.data.Datasets base dataset class for pytorch
#torch.utils.data.DataLoader creates a python iterable over a dataset

# THE BASIC PIPELINE STRUCTURE

train_data = datasets.FashionMNIST(root = "data", # where to download data to
                                 train = True, # do we want the training data set
                                  download=  True, # do we want to download the dataset
                                transform = transforms.ToTensor(),
                                   target_transform= None #target_transform is a function that changes the label (target) of your data before returning it.

)


test_data = datasets.FashionMNIST(root = "data",
                                  train = False,
                                  download= True,
                                  transform = transforms.ToTensor(),
                                  target_transform= None
                                  )

#print(len(train_data), len(test_data))

image , label = train_data[0]

print(image, label)

class_name = train_data.classes
#print(class_name)



class_to_idx = train_data.class_to_idx
#print(class_to_idx)

image_shape =image.shape # check the image of shape































#transform = transforms.Compose([transforms.ToTensor(),
                       #         transforms.Resize((224, 224)),
                            #    ])
#
#ataset = datasets.ImageFolder(root='./', transform=transform)

#data_loader = DataLoader(
  #  dataset = datasets.ImageFolder(),
 #   batch_size=4,  # how much image are going to the model at a time
#    shuffle=True,  # shuffles the image in new patters so model can learn
  #  num_workers=2,
 #   drop_last= True
#)


#class CNN(nn.Module):
  #  def __init__(self):
     #   super(self).__init__()

