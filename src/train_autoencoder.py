import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.ensemble import IsolationForest
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping

plt.style.use('seaborn-v0_8')


def load_data(path: str, max_samples: int | None = None):
    data = pd.read_csv(path)
    if 'Time' in data.columns:
        data = data.drop(columns=['Time'])
    if max_samples is not None:
        data = data.head(max_samples)
    return data


def train_autoencoder(data: pd.DataFrame, epochs: int, batch_size: int):
    X = data.drop(columns=['Class'])
    y = data['Class']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train = X_scaled[y == 0]
    X_test = X_scaled
    y_test = y

    input_dim = X_train.shape[1]
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(14, activation='relu')(input_layer)
    encoded = Dense(7, activation='relu')(encoded)
    decoded = Dense(14, activation='relu')(encoded)
    output_layer = Dense(input_dim, activation='linear')(decoded)

    autoencoder = Model(inputs=input_layer, outputs=output_layer)
    autoencoder.compile(optimizer='adam', loss='mse')

    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    history = autoencoder.fit(
        X_train,
        X_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        validation_split=0.2,
        verbose=1,
        callbacks=[early_stop],
    )

    X_pred = autoencoder.predict(X_test, verbose=0)
    recon_error = np.mean(np.power(X_test - X_pred, 2), axis=1)

    thresholds = [np.percentile(recon_error, p) for p in [90, 95, 97, 99]]
    threshold_labels = ["90th", "95th", "97th", "99th"]

    for threshold_label, threshold in zip(threshold_labels, thresholds):
        y_pred = (recon_error > threshold).astype(int)
        print(f'\n=== Evaluation for {threshold_label} Percentile Threshold ===')
        print(classification_report(y_test, y_pred, digits=4))

    ae_thresholds = {
        "90th": np.percentile(recon_error, 90),
        "95th": np.percentile(recon_error, 95),
        "97th": np.percentile(recon_error, 97),
        "99th": np.percentile(recon_error, 99),
    }

    predictions = [
        (recon_error > ae_thresholds["90th"]).astype(int),
        (recon_error > ae_thresholds["95th"]).astype(int),
        (recon_error > ae_thresholds["97th"]).astype(int),
        (recon_error > ae_thresholds["99th"]).astype(int),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for ax, title, pred in zip(axes, ["90th Percentile", "95th Percentile", "97th Percentile", "99th Percentile"], predictions):
        cm = confusion_matrix(y_test, pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Non-Fraud', 'Fraud'],
                    yticklabels=['Non-Fraud', 'Fraud'], ax=ax)
        ax.set_title(f'Confusion Matrix ({title})')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.grid(True)
    plt.show()

    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    iso_forest.fit(X_train)
    iso_scores = -iso_forest.decision_function(X_test)

    fpr_ae, tpr_ae, _ = roc_curve(y_test, recon_error)
    roc_auc_ae = auc(fpr_ae, tpr_ae)

    fpr_if, tpr_if, _ = roc_curve(y_test, iso_scores)
    roc_auc_if = auc(fpr_if, tpr_if)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr_ae, tpr_ae, label=f'Autoencoder (AUC = {roc_auc_ae:.4f})', color='blue')
    plt.plot(fpr_if, tpr_if, label=f'Isolation Forest (AUC = {roc_auc_if:.4f})', color='orange')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison: Autoencoder vs Isolation Forest')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train an autoencoder for credit card fraud detection')
    parser.add_argument('--data', default='creditcard.csv', help='Path to the dataset CSV file')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=256, help='Training batch size')
    parser.add_argument('--max-samples', type=int, default=None, help='Optional cap on rows for quick testing')
    args = parser.parse_args()

    data = load_data(args.data, max_samples=args.max_samples)
    train_autoencoder(data, epochs=args.epochs, batch_size=args.batch_size)
