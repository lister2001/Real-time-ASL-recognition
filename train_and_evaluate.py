"""ASL keypoint classifier: training + fair evaluation.

Usage:  python train_and_evaluate.py model/keypoint_classifier/keypoint.csv

Train / validation / test = 70 / 15 / 15 (stratified). Early stopping and model selection
use the validation set only; the test set is used once at the end.
The best model is saved to model/keypoint_classifier/ (.keras and quantized .tflite),
which app.py uses for live inference."""
import sys, json, time, os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

CSV = sys.argv[1] if len(sys.argv) > 1 else "model/keypoint_classifier/keypoint.csv"
OUT = os.path.dirname(CSV)
SEED = 42
LETTERS = [chr(ord('A') + i) for i in range(26)]
data = np.loadtxt(CSV, delimiter=',', dtype='float32', usecols=range(43))  # same columns as the notebook
X, y = data[:, 1:43], data[:, 0].astype(int)
print("samples:", len(X), "exact duplicate rows:", len(X) - len(np.unique(X, axis=0)))
counts = np.bincount(y); print("per-class min/max:", LETTERS[counts.argmin()], counts.min(), LETTERS[counts.argmax()], counts.max())

Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=SEED)
print("train/val/test:", len(Xtr), len(Xva), len(Xte))

def build(l2, drop):
    r = tf.keras.regularizers.l2(l2) if l2 else None
    return tf.keras.Sequential([
        tf.keras.layers.Input((42,)), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dense(128, activation='mish', kernel_regularizer=r), tf.keras.layers.Dropout(drop),
        tf.keras.layers.Dense(64, activation='mish', kernel_regularizer=r), tf.keras.layers.Dropout(drop),
        tf.keras.layers.Dense(32, activation='mish', kernel_regularizer=r),
        tf.keras.layers.Dense(26, activation='softmax')])

def train(l2, drop):
    tf.keras.utils.set_random_seed(SEED)
    m = build(l2, drop)
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    h = m.fit(Xtr, ytr, epochs=1000, batch_size=128, validation_data=(Xva, yva), callbacks=[es], verbose=0)
    return m, len(h.history['loss'])

res = {}
def score(name, pred, extra=None):
    res[name] = dict(acc=100 * accuracy_score(yte, pred), f1_macro=100 * f1_score(yte, pred, average='macro'), **(extra or {}))
    print(f"{name:40s} acc={res[name]['acc']:.2f}  macroF1={res[name]['f1_macro']:.2f}  {extra or ''}")

# Baselines
score("Logistic Regression", LogisticRegression(max_iter=3000).fit(Xtr, ytr).predict(Xte))
score("KNN (k=5)", KNeighborsClassifier(5).fit(Xtr, ytr).predict(Xte))
score("Random Forest", RandomForestClassifier(300, random_state=SEED, n_jobs=-1).fit(Xtr, ytr).predict(Xte))

# Original architecture (L2=0.01, dropout=0.5)
m_orig, ep = train(0.01, 0.5)
score("MLP original (L2 0.01, dropout 0.5)", m_orig.predict(Xte, verbose=0).argmax(1),
      dict(epochs=ep, train_acc=100 * accuracy_score(ytr, m_orig.predict(Xtr, verbose=0).argmax(1))))

# Lighter regularisation, choose on VALIDATION accuracy
cands = {}
for l2, drop in [(1e-3, 0.3), (1e-4, 0.2), (0.0, 0.1)]:
    m, ep = train(l2, drop)
    va = accuracy_score(yva, m.predict(Xva, verbose=0).argmax(1)) * 100
    cands[(l2, drop)] = (va, m, ep); print(f"  cand L2={l2} drop={drop}: val acc {va:.2f}, epochs {ep}")
best = max(cands, key=lambda k: cands[k][0]); va, m_best, ep = cands[best]
pred_best = m_best.predict(Xte, verbose=0).argmax(1)
score(f"MLP tuned (L2 {best[0]}, dropout {best[1]})", pred_best,
      dict(epochs=ep, val_acc=va, train_acc=100 * accuracy_score(ytr, m_best.predict(Xtr, verbose=0).argmax(1))))

# TFLite (dynamic-range quantisation, same as notebook)
m_best.save(os.path.join(OUT, 'keypoint_classifier.keras'))
# Convert via SavedModel export (from_keras_model crashes on BatchNorm with TF 2.16 + Keras 3)
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    m_best.export(tmp)
    conv = tf.lite.TFLiteConverter.from_saved_model(tmp); conv.optimizations = [tf.lite.Optimize.DEFAULT]
    tfl = conv.convert()
open(os.path.join(OUT, 'keypoint_classifier.tflite'), 'wb').write(tfl)
it = tf.lite.Interpreter(model_content=tfl); it.allocate_tensors()
i_in, i_out = it.get_input_details()[0]['index'], it.get_output_details()[0]['index']
preds, times = [], []
for x in Xte:
    it.set_tensor(i_in, x[None]); t = time.perf_counter(); it.invoke(); times.append(time.perf_counter() - t)
    preds.append(it.get_tensor(i_out).argmax())
preds = np.array(preds)
score("TFLite quantized (tuned MLP)", preds, dict(size_kb=len(tfl) / 1024, median_ms=1000 * np.median(times),
      agree_with_keras=100 * np.mean(preds == pred_best)))

rep = classification_report(yte, pred_best, target_names=LETTERS, output_dict=True)
per = sorted(((L, rep[L]['recall'] * 100, rep[L]['f1-score'] * 100) for L in LETTERS), key=lambda t: t[1])
print("\nWeakest letters (recall%, F1%):", [(L, round(r, 1), round(f, 1)) for L, r, f in per[:5]])
cm = confusion_matrix(yte, pred_best); np.fill_diagonal(cm, 0)
pairs = sorted(((cm[i, j], LETTERS[i], LETTERS[j]) for i in range(26) for j in range(26)), reverse=True)[:5]
print("Top confusions (count, true->pred):", pairs)
json.dump(dict(results=res, weakest=per[:5], confusions=[(int(c), a, b) for c, a, b in pairs]),
          open("asl_results.json", "w"), indent=1, default=float)
