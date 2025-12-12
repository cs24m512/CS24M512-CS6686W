
# CS6886W - Assignment 1 (VGG6 on CIFAR-10)

This assignment focuses on exploring VGG6 on CIFAR-10 with different configurations and analyzing model performance based on these configurations.

## File Structure

- `vgg6.py`: Contains the definition of the VGG6 Neural Network architecture
- `data.py`: Handles data loading and preprocessing for CIFAR-10
- `train.py`: Used to trains the model using various hyperparamter configurations, also validates the built model with the validation dataset and provides the validation accuracy.
                     
## Build Environment
Use the below command to install the requirements as listed in `\requirements.txt`
```
pip install -r requirements.txt
```
Alternatively, you can install the Python Packages individually using the command below

**Note:** The project files are built and validated using Python version 3.11.9. Ensure you're using a similar version to avoid compilation errors.
```
pip install torch torchvision wandb numpy
```

## Script Usage

Use the command below to train the model using respective hyper parameters.
```
python train.py --use_augment --activation relu --optimizer sgd --lr 0.1 --batch_size 256 --epochs 50 --momentum 0.9 --weight_decay 5e-4 --seed 42
```
This logs `train_loss`, `train_acc`, `val_loss`, `val_acc` per epoch and pushes them to W&B.

**Note:** The command provided above has the optimal paramters that would result in validation accuracy of 89.9%  
