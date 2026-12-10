import torch

class Model(torch.nn.Module):

    def __init__(self):
        super().__init__() 
         
    
print(torch.load("./fine-tuned-bert.pt"))