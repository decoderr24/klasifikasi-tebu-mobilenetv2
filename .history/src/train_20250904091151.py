from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import seaborn as sns

# Evaluasi di test set
test_loss, test_acc = model.evaluate(test_ds)
print(f"✅ Test accuracy: {test_acc:.4f}")

# Prediksi di test set
y_true = np.concatenate([y for x, y in test_ds], axis=0)
y_true = np.argmax(y_true, axis=1)

y_pred = model.predict(test_ds)
y_pred = np.argmax(y_pred, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
class_names = list(test_ds.class_names)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# Classification Report
print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))
