#For DM approach exam 22-23
from keras.datasets import mnist
import matplotlib.pyplot as plt


(x_train, y_train), (x_test, y_test) = mnist.load_data()

A=x_train[0,:].reshape([28,28])
plt.figure()
plt.imshow(A, cmap='gray')
plt.grid(True)
plt.show()

plt.figure(figsize=(5, 5), dpi=150)
for i in range(100):
  plt.subplot(10,20,i+1)
  plt.imshow(x_train[i,:].reshape([28,28]), cmap='gray')
  plt.axis('off')
plt.show()

x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)
x_train = x_train.astype('float32')
x_test = x_test.astype('float32')
x_train /= 255
x_test /= 255

# Import neural network tools
from keras.models import Sequential
from keras.layers import Dense
from keras.utils import to_categorical

# Convert labels to one-hot encoding
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test, 10)

# Create the neural network
model = Sequential()

# Hidden layers
model.add(Dense(128, activation='relu', input_dim=784))
model.add(Dense(64, activation='relu'))


# Output layer
model.add(Dense(10, activation='softmax'))

# Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model
model.fit(x_train, y_train, epochs=15, batch_size=16)

# Display the model structure
model.summary()

# Evaluate the model on test data
loss, accuracy = model.evaluate(x_test, y_test)
print("Accuracy:", accuracy)

from sklearn.metrics import confusion_matrix
import numpy as np

# Predict classes for test data
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# True classes
y_true = np.argmax(y_test, axis=1)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred_classes)
print("Confusion Matrix:")
print(cm)
