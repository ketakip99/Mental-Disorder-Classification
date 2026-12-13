# Code Executed on Google Colab

# pip install catboost

import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import AdaBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np
from sklearn.svm import SVC

''' 
# Google colab specific code
from google.colab import files
uploaded = files.upload()
'''

data = pd.read_csv('Dataset-Mental-Disorders.csv')
data.head()

data.columns

data.shape

data.isnull().sum()

data.columns

data = data.drop(columns=['Patient Number'])

data['Concentration'] = data['Concentration'].astype(str).str.extract(r'(\d+)').astype(float).astype('Int64')
data['Optimisim'] = data['Optimisim'].astype(str).str.extract(r'(\d+)').astype(float).astype('Int64')
data['Sexual Activity'] = data['Sexual Activity'].astype(str).str.extract(r'(\d+)').astype(float).astype('Int64')
print(data)

data= data.rename(columns={'Optimisim': 'Optimism'})

import seaborn as sns
import matplotlib.pyplot as plt

label_encoder = LabelEncoder()

# Iterate over each categorical column
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = label_encoder.fit_transform(data[col])

sns.set(style="whitegrid")
correlation_matrix = data.corr()

plt.figure(figsize=(11, 11))
heatmap = sns.heatmap(correlation_matrix, annot = True, fmt = ".2f", cmap = 'coolwarm')

plt.title('Correlation Heatmap')
plt.show()

from sklearn.preprocessing import LabelEncoder

original_y = data['Expert Diagnose']  

le = LabelEncoder()
le.fit(original_y)

for i, class_name in enumerate(le.classes_):
    print(f"{i} = {class_name}")

"""**CATBOOST CLASSIFIER**"""

X = data.drop('Expert Diagnose', axis=1)
y = data['Expert Diagnose']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = CatBoostClassifier(random_state=42, verbose=0)
clf.fit(X_train, y_train, cat_features=['Sadness', 'Euphoric', 'Exhausted', 'Sleep dissorder', 'Mood Swing',
       'Suicidal thoughts', 'Anorxia', 'Authority Respect', 'Try-Explanation',
       'Aggressive Response', 'Ignore & Move-On', 'Nervous Break-down',
       'Admit Mistakes', 'Overthinking', 'Sexual Activity', 'Concentration',
       'Optimism'])

y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

import shap

explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test)

"""**VOTING CLASSIFIER (HARD)**"""

encoder = LabelEncoder()

for col in data.columns:
    if col != 'Expert Diagnose':
        data[col] = encoder.fit_transform(data[col])

X = data.drop('Expert Diagnose', axis=1)
y = data['Expert Diagnose']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_clf = RandomForestClassifier(random_state=42)
dt_clf = DecisionTreeClassifier(random_state=42)
knn_clf = KNeighborsClassifier(n_neighbors=9)

voting_clf = VotingClassifier(
    estimators=[('rf', rf_clf), ('dt', dt_clf), ('knn', knn_clf)],
    voting='hard'
)
voting_clf.fit(X_train, y_train)

y_pred = voting_clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**VOTING CLASSIFIER (SOFT)**"""

voting_clf1 = VotingClassifier(
    estimators=[('rf', rf_clf), ('dt', dt_clf), ('knn', knn_clf)],
    voting='soft'
)

voting_clf1.fit(X_train, y_train)

y_pred = voting_clf1.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**LIGHT GBM**"""

label_encoder = LabelEncoder()
data['Expert Diagnose'] = label_encoder.fit_transform(data['Expert Diagnose'])

X = data.drop('Expert Diagnose', axis=1)
y = data['Expert Diagnose']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert the dataset into LightGBM format
train_data = lgb.Dataset(X_train, label=y_train)
test_data = lgb.Dataset(X_test, label=y_test)

# Set the hyperparameters for LightGBM
params = {
    'objective': 'multiclass',  # Multiclass classification
    'num_class': len(y.unique()),  # Number of classes in the target variable
    'metric': 'multi_logloss',  # Evaluation metric
    'num_leaves': 31,  # Maximum number of leaves in one tree
    'learning_rate': 0.05,  # Learning rate
    'feature_fraction': 0.9,  # Fraction of features to use in each iteration
    'bagging_fraction': 0.8,  # Fraction of data to use in each iteration (bagging)
    'bagging_freq': 5,  # Frequency for bagging
    'verbose': 0  # Suppress output
}

num_round = 100  # Number of boosting rounds
bst = lgb.train(params, train_data, num_round, valid_sets=[test_data])

y_pred = bst.predict(X_test, num_iteration=bst.best_iteration)
y_pred = [list(x).index(max(x)) for x in y_pred]  # Convert predicted probabilities to class labels

# Decode the numerical labels back to original class labels
y_test = label_encoder.inverse_transform(y_test)
y_pred = label_encoder.inverse_transform(y_pred)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**XG BOOST**"""

label_encoder = LabelEncoder()
data['Expert Diagnose'] = label_encoder.fit_transform(data['Expert Diagnose'])

X = data.drop('Expert Diagnose', axis=1)
y = data['Expert Diagnose']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

xgb_clf = xgb.XGBClassifier(objective='multi:softmax', num_class=len(y.unique()))
xgb_clf.fit(X_train, y_train)
y_pred = xgb_clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb

label_encoder = LabelEncoder()
data['Expert Diagnose'] = label_encoder.fit_transform(data['Expert Diagnose'])

X = data.drop('Expert Diagnose', axis=1)
y = data['Expert Diagnose']

X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.2, random_state=42)

xgb_clf = xgb.XGBClassifier(objective='multi:softmax', num_class=len(y.unique()), eval_metric='mlogloss', use_label_encoder=False)
xgb_clf.fit(X_train, y_train)

y_train_pred = xgb_clf.predict(X_train)
y_val_pred = xgb_clf.predict(X_val)
y_test_pred = xgb_clf.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
val_acc = accuracy_score(y_val, y_val_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"Training Accuracy: {train_acc:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")
print(f"Testing Accuracy: {test_acc:.4f}")

print("\nClassification Report (Test Data):")
print(classification_report(y_test, y_test_pred))

"""**ADABOOST METHOD**"""

ada_clf = AdaBoostClassifier()
ada_clf.fit(X_train, y_train)
y_pred = ada_clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**NEURAL NETWORK**"""

encoder = LabelEncoder()

for col in data.columns:
    if col != 'Expert Diagnose':
        data[col] = encoder.fit_transform(data[col])

X = data.drop('Expert Diagnose', axis=1)
y = data['Expert Diagnose']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = np.array(X_train)
X_test = np.array(X_test)
y_train = np.array(y_train)
y_test = np.array(y_test)

model = Sequential([
    Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(16, activation='relu'),
    Dense(len(np.unique(y_train)), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)
y_pred = np.argmax(model.predict(X_test), axis=-1)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**ATTENTION MECHANISM**"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Multiply
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

encoder = LabelEncoder()
for col in data.columns:
    if col != 'Expert Diagnose':
        data[col] = encoder.fit_transform(data[col])

X = data.drop('Expert Diagnose', axis=1)
y = data['Expert Diagnose']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = np.array(X_train)
X_test = np.array(X_test)
y_train = np.array(y_train)
y_test = np.array(y_test)

def attention_block(inputs):
    attention_scores = Dense(inputs.shape[-1], activation='softmax')(inputs)
    attended = Multiply()([inputs, attention_scores])
    return attended

input_layer = Input(shape=(X_train.shape[1],))
attended = attention_block(input_layer)
dense1 = Dense(64, activation='relu')(attended)
dense2 = Dense(32, activation='relu')(dense1)
output = Dense(len(np.unique(y_train)), activation='softmax')(dense2)

attention_model = Model(inputs=input_layer, outputs=output)

attention_model.compile(optimizer=Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = attention_model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=200,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

y_pred = np.argmax(attention_model.predict(X_test), axis=-1)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'\nTest Accuracy: {accuracy:.4f}')
print(f'Classification Report:\n{report}')

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss', color='blue')
plt.plot(history.history['val_loss'], label='Val Loss', color='orange')
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Val Accuracy', color='orange')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

"""**ATTENTION FINAL VERSION**"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Multiply, BatchNormalization, Dropout, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

encoder = LabelEncoder()
for col in data.columns:
    if col != 'Expert Diagnose':
        data[col] = encoder.fit_transform(data[col])

X = data.drop('Expert Diagnose', axis=1).values
y = data['Expert Diagnose'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

def attention_block(inputs):
    x = Dense(inputs.shape[-1], activation='relu')(inputs)
    attention_scores = Dense(inputs.shape[-1])(x)
    attention_probs = Activation('softmax')(attention_scores)
    attended = Multiply()([inputs, attention_probs])
    return attended

input_layer = Input(shape=(X_train.shape[1],))
attended = attention_block(input_layer)

x = Dense(128, activation='relu')(attended)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)

x = Dense(64, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)

output = Dense(len(np.unique(y_train)), activation='softmax')(x)

final_model = Model(inputs=input_layer, outputs=output)

final_model.compile(optimizer=Adam(learning_rate=1e-3),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

history = final_model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=150,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

y_pred = np.argmax(final_model.predict(X_test), axis=-1)

print(f"\nTest Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Classification Report:\n{classification_report(y_test, y_pred)}")

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Train Loss', color='darkblue')
plt.plot(history.history['val_loss'], label='Val Loss', color='crimson')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='Train Accuracy', color='darkblue')
plt.plot(history.history['val_accuracy'], label='Val Accuracy', color='crimson')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

"""0 = Bipolar Type-1
1 = Bipolar Type-2
2 = Depression
3 = Normal
"""

shap_values_t = np.transpose(shap_values, (2, 0, 1))

for i in range(shap_values_t.shape[0]):
    print(f"\nSHAP Summary for Class {i}")
    shap.summary_plot(shap_values_t[i], X_test, feature_names=feature_names, max_display=17)

shap_values_t = np.transpose(shap_values, (2, 0, 1))

for i in range(shap_values_t.shape[0]):
    print(f"\nSHAP Summary for Class {i}")
    shap.summary_plot(shap_values_t[i], X_test, feature_names=feature_names, max_display=17)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

y_pred = np.argmax(final_model.predict(X_test), axis=1)

cm = confusion_matrix(y_test, y_pred)

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
le.fit(data['Expert Diagnose'])
class_names = le.classes_

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.xticks(rotation=45)
plt.show()

"""**SVM**"""

svm_clf = SVC(kernel='rbf', gamma='scale')
svm_clf.fit(X_train, y_train)
y_pred = svm_clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression


base_classifiers = [
    ('rf', RandomForestClassifier(random_state=42)),
    ('gb', GradientBoostingClassifier(random_state=42)),
    ('knn', KNeighborsClassifier())
]

meta_classifier = LogisticRegression()

def stacking(base_classifiers, meta_classifier, X_train, y_train, X_test):
    meta_features_train = np.zeros((len(X_train), len(base_classifiers)))
    meta_features_test = np.zeros((len(X_test), len(base_classifiers)))

    for i, (name, clf) in enumerate(base_classifiers):
        clf.fit(X_train, y_train)
        meta_features_train[:, i] = clf.predict(X_train)
        meta_features_test[:, i] = clf.predict(X_test)

    meta_classifier.fit(meta_features_train, y_train)
    stacked_predictions = meta_classifier.predict(meta_features_test)

    return stacked_predictions

stacked_predictions = stacking(base_classifiers, meta_classifier, X_train, y_train, X_test)


accuracy = accuracy_score(y_test, stacked_predictions)
report = classification_report(y_test, stacked_predictions)

print(f'Stacked Model Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**GAUSSIAN NAIVE BAYES**"""

from sklearn.naive_bayes import GaussianNB
nb_clf = GaussianNB()
nb_clf.fit(X_train, y_train)
y_pred = nb_clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**BERNOULLI NAIVE BAYES**"""

from sklearn.naive_bayes import BernoulliNB
from sklearn.preprocessing import LabelEncoder, Binarizer
binarizer = Binarizer()
X_binarized = binarizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_binarized, y, test_size=0.2, random_state=42)

bnb_clf = BernoulliNB()
bnb_clf.fit(X_train, y_train)
y_pred = bnb_clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**KNN CLASSIFIER**"""

knn_clf = KNeighborsClassifier()
knn_clf.fit(X_train, y_train)
y_pred = knn_clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**DECISION TREE CLASSIFIER**"""

dt_clf = DecisionTreeClassifier(random_state=0)

dt_clf.fit(X_train, y_train)

y_pred = dt_clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{report}')

"""**RANDOM FOREST CLASSIFIER**"""

from sklearn.model_selection import GridSearchCV

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_classifier = RandomForestClassifier(random_state = 0)

# instantiate GridSearchCV
grid_search = GridSearchCV(estimator = rf_classifier, param_grid = param_grid, verbose = 0)

# fit the grid search to the data
grid_search.fit(X_train, y_train)

# set the best parameters
best_params = grid_search.best_params_
print("Best Parameters:", best_params)

optimized_rf_classifier = RandomForestClassifier(**best_params, random_state = 0) # dict unpacking
optimized_rf_classifier.fit(X_train, y_train)

y_pred_test = optimized_rf_classifier.predict(X_test)
y_pred_train = optimized_rf_classifier.predict(X_train)

train_accuracy = accuracy_score(y_train, y_pred_train)
print(f"Training Accuracy: {train_accuracy:.2%}")

rf_accuracy = accuracy_score(y_test, y_pred_test)
print(f"Testing Accuracy: {rf_accuracy:.2%}")

print('Classification report:')
print(classification_report(y_test, y_pred_test))

import shap

explainer = shap.TreeExplainer(optimized_rf_classifier)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test)
