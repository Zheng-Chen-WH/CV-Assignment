from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import MNIST
from matplotlib import pyplot as plt
from collections import Counter

torch.manual_seed(42)
np.random.seed(42)

# Load the training and test data
train_data = MNIST(root='data', train=True, download=True)
test_data = MNIST(root='data', train=False, download=True)
# Extract images and labels
train_images, train_labels = train_data.data, train_data.targets
test_images, test_labels = test_data.data, test_data.targets
print('Train images shape:', train_images.shape, 'Train labels shape:', train_labels.shape)
print('Test images shape:', test_images.shape, 'Test labels shape:', test_labels.shape)

# data visualization and preprocessing
# Visualize random samples
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    idx = np.random.randint(0, len(train_images))
    plt.imshow(train_images[idx], cmap='gray')
    plt.title(f'Label: {train_labels[idx]}')
    plt.axis('off')
plt.suptitle('Random Samples from MNIST Dataset')
plt.savefig('mnist_samples.png')
plt.clf()

# Analyze digit distribution
train_label_counts = Counter(train_labels.numpy())
plt.bar(train_label_counts.keys(), train_label_counts.values())
plt.xlabel('Digit')
plt.ylabel('Count')
plt.title('Distribution of Digits in Training Data')
plt.xticks(range(10))
plt.savefig('mnist_distribution.png')
plt.clf()

# Normalize the data
train_images = train_images / 255.0
test_images = test_images / 255.0

# MLP with 2 hidden layers
class MLP(nn.Module):
    def __init__(self, num_of_neurons_in_hidden_layer=256, num_of_classes=10):
        super(MLP, self).__init__()
        self.input_layer = nn.Linear(28*28, num_of_neurons_in_hidden_layer)
        self.hidden_layer1 = nn.Linear(num_of_neurons_in_hidden_layer, num_of_neurons_in_hidden_layer)
        self.output_layer = nn.Linear(num_of_neurons_in_hidden_layer, num_of_classes)

    def forward(self, x):
        assert len(x.shape) == 4 and x.shape[1:] == (1, 28, 28), '\
            Input shape should be (batch_size, 1, 28, 28)'
        x = x.view(-1, 28*28)
        x = F.relu(self.input_layer(x))
        x = F.relu(self.hidden_layer1(x))
        x = self.output_layer(x)
        return x
    
# CNN
class CNN(nn.Module):
    def __init__(self, num_of_classes=10):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc = nn.Linear(32 * 7 * 7, num_of_classes)


    def forward(self, x):
        assert len(x.shape) == 4 and x.shape[1:] == (1, 28, 28), '\
            Input shape should be (batch_size, 1, 28, 28)'
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = self.fc(x)
        return x

# LeNet5
class LeNet5(nn.Module):
    def __init__(self, num_of_classes=10):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16*5*5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_of_classes)


    def forward(self, x):
        assert len(x.shape) == 4 and x.shape[1:] == (1, 28, 28), '\
            Input shape should be (batch_size, 1, 28, 28)'
        x = self.pool1(F.tanh(self.conv1(x)))
        x = self.pool2(F.tanh(self.conv2(x)))
        x = x.view(-1, 16*5*5)
        x = F.tanh(self.fc1(x))
        x = F.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

models = {
    'MLP': MLP(),
    'CNN': CNN(),
    'LeNet5': LeNet5()
}

# training parameters
epochs = 3
batch_size = 64
learning_rate = 0.001
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# CrossEntropyLoss
criterion = nn.CrossEntropyLoss()


accuracy = []
for model_type, model in models.items():
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) # Use Adam as optimizer
    print(f'Training {model_type} model on {device} using {epochs} epochs, {batch_size} batch size and {learning_rate} learning rate')
    # training
    cur_accuracy = []
    for epoch in tqdm(range(epochs)):
        print('Epoch:', epoch)
        model.train()
        for i in range(0, len(train_images), batch_size):
            batch_images = train_images[i:i+batch_size].to(device)
            batch_labels = train_labels[i:i+batch_size].to(device)
            outputs = model(batch_images.unsqueeze(1).float())
            if criterion is None:
                raise NotImplementedError('Please Implement the CrossEntropyLoss in Task 2')
            loss = criterion(outputs, batch_labels)
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # Test
        model.eval()
        with torch.no_grad():
            predictions = model(test_images.unsqueeze(1).float().to(device))
            predictions = torch.argmax(predictions, dim=1)
        cur_accuracy.append(np.mean(predictions.cpu().numpy() == test_labels.cpu().numpy()))
        print('Accuracy:', cur_accuracy[-1])

    # Plot the current accuracy curve
    plt.plot(range(1, epochs+1), cur_accuracy)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'{model_type} Accuracy')
    plt.savefig(f'{model_type}_Accuracy.png')
    plt.clf()
    accuracy.append(cur_accuracy[-1])

# Plot the accuracy
plt.bar(range(1, len(accuracy)+1), accuracy)
plt.xticks(range(1, len(accuracy)+1), ['MLP', 'CNN', 'LeNet5'])
for a,b in zip(range(1, len(accuracy)+1), accuracy):
    plt.text(a,b,
            round(b, 4),
            ha='center', 
            va='bottom',
            )
plt.xlabel('Model Type')
plt.ylabel('Accuracy')
plt.title('Accuracy of Different Types of NNs')
plt.savefig('Accuracy.png')