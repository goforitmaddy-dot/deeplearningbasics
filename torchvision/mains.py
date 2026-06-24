import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
from torch import nn
import torch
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



class_name = train_data.classes
#print(class_name)



class_to_idx = train_data.class_to_idx
#print(class_to_idx)

image_shape =image.shape # check the image of shape

# PLOT MORE IMAGES

torch.manual_seed(42)

fig = plt.figure(figsize = (9,9))
rows , cols = 4, 4
for i in range(1, rows*cols + 1):
     random_idx = torch.randint(0, len(train_data),size = [1]).item()



# TURN DATASETS INTO ITERABLES (BATCHES)

# DATALOADER = a DataLoader is a tool that takes your dataset and feeds it to your model in small groups (batches) during training.

train_dataloader = DataLoader(train_data, batch_size =32, shuffle = True)
test_dataloader = DataLoader(test_data, batch_size = 32, shuffle = False)




# LET'S CHECK OUT WHAT WE CREATED

len(train_dataloader) # 1875 if batch size is 32
len(test_dataloader) #313 if batch size is 32


# Check out What's inside the training dataloader

train_features_batch , train_labels_batch = next(iter(train_dataloader))

#its job is one batch of images / features and their labels from the data loader




# show a sample

#torch.manual_seed(42)   # torch.manual_seed(42) does not remove randomness. It makes the same "random" things happen every time you run the code.


# Creating a training loop and training a model on batches of data

#1. Loop through Epochs
# 2. loop through training batches , perform training steps calculate the train loss *per batch*
# 3. LOOP THROUGH testing batches , performing testing steps , calculate the test loss* per batch*
# 4. print out what's happening



# import tqdm  (pronounced "taq-deem") is a Python library used to create progress bars for loops and tasks.

# When training machine learning models, downloading files, processing images, etc., some operations take a long time.
# tqdm shows you how much work is completed, how much is left, speed, and estimated time remaining.


import tqdm







# WHEN STARTING TO BUILD A SERIES OF MACHINE LEARNING MODELLING EXPERIMENTS
# IT'S BEST PRACTICE TO START WITH A BASELINE MODEL

# A BASELINE MODEL IS A SIMPLE MODEL YOU WILL TRY AND IMPROVE UPON WITH SUBSequent model
# Start simply and complexity when necessary




# CREATE A FLATTEN MODEL


#flatten_model = nn.Flatten()

#x = train_features_batch[0]


#output = flatten_model(x) # perform forward pass


class FashionMNISTModel(nn.Module):
    def __init__(self,
                     input_shape: int,
                     hidden_units: int,
                     output_shape: int,):
        super().__init__()
        self.fc1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_shape,
                      out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units,
                      out_features=output_shape),
            nn.ReLU(),
        )


    def forward(self, x: torch.Tensor):
        return self.fc1(x)






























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

