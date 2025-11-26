import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, recall_score, f1_score, roc_auc_score, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras import layers, models
import h5py
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

pretrain_model_path = r'F:\Projects\39-transfer_learning\05-experiment_data\02-20250108-Al_Ni_transfer_classification\02-data\20250305\01-large_dataset_nickel_CNN_classification_model.h5'

output_path = r"F:\Projects\39-transfer_learning\05-experiment_data\02-20250108-Al_Ni_transfer_classification\02-data\20250305\03-F-T_CNN_Classification_model_of_Aluminum_alloy_based_on_Nickel_alloy_training_results_100.xlsx"
training_metrics_save_path = r'F:\Projects\39-transfer_learning\05-experiment_data\02-20250108-Al_Ni_transfer_classification\02-data\20250305\03-tiny_dataset_Aluminum_alloy_CNN_Classification_model_training_metrics_pic_100.png'
confusion_matrix_save_path = r'F:\Projects\39-transfer_learning\05-experiment_data\02-20250108-Al_Ni_transfer_classification\02-data\20250305\03-tiny_dataset_Aluminum_alloy_CNN_Classification_model_confusion_matrix_pic_100.png'

pretrain_model = load_model(pretrain_model_path)
print("Pretrained model loaded successfully.")

train_h5_file_path = r'F:\Projects\39-transfer_learning\05-experiment_data\02-20250108-Al_Ni_transfer_classification\02-data\20250305\00-database_Aluminum_alloy_train.h5'

with h5py.File(train_h5_file_path, 'r') as h5f:
    train_data = h5f['data'][:]
    train_labels = h5f['labels'][:]

unique_labels, label_counts = np.unique(train_labels, return_counts=True)
print("Samples per class in training set:")
for label, count in zip(unique_labels, label_counts):
    print(f"Label {label}: {count}")

num_train_samples_per_class = 100
selected_data = []
selected_labels = []

np.random.seed(42)

for label in unique_labels:
    label_indices = np.where(train_labels == label)[0]
    selected_indices = np.random.choice(label_indices, num_train_samples_per_class, replace=False)
    selected_data.append(train_data[selected_indices])
    selected_labels.append(train_labels[selected_indices])

selected_data = np.concatenate(selected_data, axis=0)
selected_labels = np.concatenate(selected_labels, axis=0)
train_data = selected_data
train_labels = selected_labels

print(f"Selected train data shape: {train_data.shape}, labels: {len(train_labels)}")

unique_labels, label_counts = np.unique(train_labels, return_counts=True)
print("After selection, samples per class in training set:")
for label, count in zip(unique_labels, label_counts):
    print(f"Label {label}: {count}")

val_h5_file_path = r'F:\Projects\39-transfer_learning\05-experiment_data\02-20250108-Al_Ni_transfer_classification\02-data\20250305\00-database_Aluminum_alloy_test_5000.h5'

with h5py.File(val_h5_file_path, 'r') as h5f:
    val_data = h5f['data'][:]
    val_labels = h5f['labels'][:]

print(f"Validation data shape: {val_data.shape}, labels: {len(val_labels)}")

unique_labels, label_counts = np.unique(val_labels, return_counts=True)
print("Samples per class in validation set:")
for label, count in zip(unique_labels, label_counts):
    print(f"Label {label}: {count}")

scaler = MinMaxScaler()
train_data = scaler.fit_transform(train_data)
val_data = scaler.transform(val_data)

train_data = train_data[..., np.newaxis]
val_data = val_data[..., np.newaxis]

print(f"Normalized train data shape: {train_data.shape}")
print(f"Normalized validation data shape: {val_data.shape}")

def augment_data(data, labels, augmentation_factor=2):
    print(f'Augmentation factor = {augmentation_factor}')
    augmented_data = []
    augmented_labels = []
    for i in range(len(data)):
        augmented_data.append(data[i])
        augmented_labels.append(labels[i])
        for _ in range(augmentation_factor - 1):
            noise = np.random.normal(0, 0.01, data[i].shape)
            scale = np.random.uniform(0.5, 1.5)
            augmented_sample = data[i] * scale + noise
            augmented_data.append(augmented_sample)
            augmented_labels.append(labels[i])
    return np.array(augmented_data), np.array(augmented_labels)

print(f'len(train_data) = {len(train_data)}, len(val_data) = {len(val_data)}')
print(f'len(train_labels) = {len(train_labels)}, len(val_labels) = {len(val_labels)}')

train_data, train_labels = augment_data(train_data, train_labels, augmentation_factor=1)

print(f'len(train_data) = {len(train_data)}, len(val_data) = {len(val_data)}')
print(f'len(train_labels) = {len(train_labels)}, len(val_labels) = {len(val_labels)}')

encoder = OneHotEncoder(sparse_output=False)
train_labels = encoder.fit_transform(train_labels.reshape(-1, 1))
val_labels = encoder.transform(val_labels.reshape(-1, 1))

print(f"Train labels shape after One-Hot encoding: {train_labels.shape}")
print(f"Validation labels shape after One-Hot encoding: {val_labels.shape}")

for layer in pretrain_model.layers:
    layer.trainable = True
pretrain_model.layers[0].trainable = False

num_classes = len(np.unique(np.argmax(train_labels, axis=1)))
x = pretrain_model.layers[-2].output
new_output = layers.Dense(num_classes, activation='softmax', name="nickel_output")(x)
new_model = models.Model(inputs=pretrain_model.input, outputs=new_output)

new_model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 'AUC'])

history = new_model.fit(train_data, train_labels,
                        validation_data=(val_data, val_labels),
                        epochs=100,
                        batch_size=256)

history_df = pd.DataFrame(history.history)
history_df['epoch'] = range(1, len(history_df) + 1)

test_results = new_model.evaluate(val_data, val_labels)
test_loss, test_accuracy, test_precision, test_recall, test_auc = test_results

y_pred = new_model.predict(val_data)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(val_labels, axis=1)

print(f"Test Accuracy: {test_accuracy:.5f}")
print(f"Test Recall: {test_recall:.5f}")
print(f"Test Precision: {test_precision:.5f}")
print(f"Test AUC: {test_auc:.5f}")

print("Classification report:")
classification_rep = classification_report(y_true, y_pred_classes, output_dict=True)
print(classification_report(y_true, y_pred_classes))

plt.figure(figsize=(12, 8))
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

plt.subplot(2, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Train vs Validation Accuracy')

plt.subplot(2, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Train vs Validation Loss')

plt.subplot(2, 2, 3)
plt.plot(history.history['precision'], label='Train Precision')
plt.plot(history.history['val_precision'], label='Validation Precision')
plt.xlabel('Epoch')
plt.ylabel('Precision')
plt.legend()
plt.title('Train vs Validation Precision')

plt.subplot(2, 2, 4)
plt.plot(history.history['recall'], label='Train Recall')
plt.plot(history.history['val_recall'], label='Validation Recall')
plt.xlabel('Epoch')
plt.ylabel('Recall')
plt.legend()
plt.title('Train vs Validation Recall')

plt.tight_layout()
plt.savefig(training_metrics_save_path)
plt.show()

cm = confusion_matrix(y_true, y_pred_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y_true))
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig(confusion_matrix_save_path)
plt.show()

data_counts = {
    'Dataset': ['X_train', 'X_test', 'y_train', 'y_test'],
    'Count': [len(train_data), len(val_data), len(train_labels), len(val_labels)]
}
data_counts_df = pd.DataFrame(data_counts)
data_counts_df.to_excel(output_path, sheet_name='Data_Counts', index=False)

model_summary = []
new_model.summary(print_fn=lambda x: model_summary.append(x))
model_summary_df = pd.DataFrame({'Model Summary': model_summary})
with pd.ExcelWriter(output_path, mode='a', if_sheet_exists='overlay') as writer:
    model_summary_df.to_excel(writer, sheet_name='Model_Summary', index=False)

history_df = pd.DataFrame(history.history)
with pd.ExcelWriter(output_path, mode='a', if_sheet_exists='overlay') as writer:
    history_df.to_excel(writer, sheet_name='Training_History', index=False)

cm_df = pd.DataFrame(cm, index=np.unique(y_true), columns=np.unique(y_true))
with pd.ExcelWriter(output_path, mode='a', if_sheet_exists='overlay') as writer:
    cm_df.to_excel(writer, sheet_name='Confusion_Matrix')

classification_metrics = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'AUC'],
    'Value': [test_accuracy, test_precision, test_recall, test_auc]
}
classification_metrics_df = pd.DataFrame(classification_metrics)
classification_report_df = pd.DataFrame(classification_rep).transpose()

with pd.ExcelWriter(output_path, mode='a', if_sheet_exists='overlay') as writer:
    classification_metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
    classification_report_df.to_excel(writer, sheet_name='Classification_Report')

print(f"All data and training information have been saved to {output_path} and the figures have been saved.")