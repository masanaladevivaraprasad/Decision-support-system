from tkinter import *
import tkinter
from tkinter import messagebox, simpledialog, filedialog, Tk, END, Text
import tkinter as tk

import os
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import traceback
from collections import Counter

from sklearn.preprocessing import LabelEncoder, FunctionTransformer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import recall_score, confusion_matrix
from imblearn.over_sampling import KMeansSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from imodels import TaoTreeClassifier
from sklearn.tree import DecisionTreeClassifier


from metrics_calculator import MetricsCalculator
from graphs import GraphPlotter
import threading

from flask import Flask, request, jsonify
app = Flask(__name__)

# -----------------------------
# LMDB Setup & Auth Helpers
# -----------------------------
import lmdb
import json
import hashlib

DB_PATH = "lmdb_users"
os.makedirs(DB_PATH, exist_ok=True)

def connect_lmdb():
    # map_size 64MB - increase if you expect large data
    return lmdb.open(DB_PATH, map_size=64 * 1024 * 1024)

def hash_password(password):
    # For demo/compatibility we keep SHA-256 as before; consider bcrypt/argon2 for production
    return hashlib.sha256(password.encode()).hexdigest()

def signup(role):
    def register_user():
        username = username_entry.get().strip()
        password = password_entry.get()

        if username and password:
            try:
                env = connect_lmdb()
                with env.begin(write=True) as txn:
                    key = f"user:{username}".encode()
                    if txn.get(key):
                        messagebox.showerror("Error", "User already exists!")
                        return

                    user_data = {
                        "username": username,
                        "password": hash_password(password),
                        "role": role
                    }
                    txn.put(key, json.dumps(user_data).encode())
                    messagebox.showinfo("Success", f"{role} Signup Successful!")
                    signup_window.destroy()
            except Exception as e:
                messagebox.showerror("Error", f"LMDB Error: {e}")
        else:
            messagebox.showerror("Error", "Please enter all fields!")

   # Create the signup window
    signup_window = tk.Toplevel(main)
    signup_window.geometry("400x400")
    signup_window.title(f"{role} Signup")

    # Username field
    tk.Label(signup_window, text="Username").pack(pady=5)
    username_entry = tk.Entry(signup_window)
    username_entry.pack(pady=5)
    
    # Password field
    tk.Label(signup_window, text="Password").pack(pady=5)
    password_entry = tk.Entry(signup_window, show="*")
    password_entry.pack(pady=5)

    # Signup button
    tk.Button(signup_window, text="Signup", command=register_user).pack(pady=10)


def login(role):  # Add a role parameter
    def check_user():
        username = username_entry.get().strip()
        password = password_entry.get()

        if username and password:
            try:
                env = connect_lmdb()
                with env.begin() as txn:
                    key = f"user:{username}".encode()
                    data = txn.get(key)
                    if not data:
                        messagebox.showerror("Error", "User not found!")
                        return

                    user_data = json.loads(data.decode())
                    if user_data["password"] == hash_password(password):
                        messagebox.showinfo("Success", f"Welcome, {username} ({user_data['role']})!")
                        login_window.destroy()
                        show_admin_buttons()
                    else:
                        messagebox.showerror("Error", "Invalid credentials!")
            except Exception as e:
                messagebox.showerror("Error", f"LMDB Error: {e}")
        else:
            messagebox.showerror("Error", "Please enter all fields!")

    login_window = tk.Toplevel(main)
    login_window.geometry("400x300")
    login_window.title(f"{role} Login")  # Uses the role parameter

    tk.Label(login_window, text="Username").pack(pady=5)
    username_entry = tk.Entry(login_window)
    username_entry.pack(pady=5)

    tk.Label(login_window, text="Password").pack(pady=5)
    password_entry = tk.Entry(login_window, show="*")
    password_entry.pack(pady=5)

    tk.Button(login_window, text="Login", command=check_user).pack(pady=10)

def clear_buttons():
    for widget in main.winfo_children():
        if isinstance(widget, tk.Button) and widget not in [admin_button]:
            widget.destroy()
# -----------------------------
# Original Application Logic
# -----------------------------
def uploadDataset():
    global filename, dataset
    filename = filedialog.askopenfilename(initialdir="Dataset")
    text.delete('1.0', END)
    dataset = pd.read_csv(filename)
    text.insert(END,str(dataset))

def safe_transform(le, series):
    # Encoders are now fitted on training rows only, so unseen values must not crash
    mapping = {c: i for i, c in enumerate(le.classes_)}
    return series.astype(str).map(mapping).fillna(len(le.classes_)).astype(int)

def DatasetPreprocessing():

    text.delete('1.0', END)
    global X,X_bp, Y1, Y2, dataset, label_encoder, labels1, labels2, metrics_calculator1, metrics_calculator2

    # Assign target columns
    Y1 = dataset['Blood Pressure Category']
    Y2 = dataset['Diabetes Status']

    # Unique labels for metrics calculation
    labels1 = Y1.unique()
    labels2 = Y2.unique()

    metrics_calculator1 = MetricsCalculator(labels1, text_widget=text, high_risk_label='Hypertension Stage 2')
    metrics_calculator2 = MetricsCalculator(labels2, text_widget=text, high_risk_label='Y')

    # Fill missing values
    dataset.fillna(0, inplace=True)

    # Features
    X = dataset.drop(['Blood Pressure Category', 'Diabetes Status'], axis=1)
    X_bp = X.drop(['Systolic BP', 'Diastolic BP', 'Blood Pressure (mmHg)'], axis=1)

    text.insert(END, "Dataset Normalization & Preprocessing Task Completed\n\n")
    text.insert(END, str(dataset) + "\n\n")

    # Plot class distributions for both targets
    plot_count('Blood Pressure Category', 'Hypertension Distribution')
    plot_count('Diabetes Status', 'Diabetes Status Distribution')


def plot_count(target_col, title):
    plt.figure(figsize=(8, 6))
    ax = sns.countplot(x=target_col, data=dataset)
    plt.title(title)
    plt.xlabel("Categories")
    plt.ylabel("Count")
    
    # Annotate bars with counts
    for p in ax.patches:
        ax.annotate(
            f'{p.get_height()}', 
            (p.get_x() + p.get_width() / 2., p.get_height()),
            ha='center', va='center', fontsize=10, color='black', 
            xytext=(0, 5), textcoords='offset points'
        )
    plt.show()

def plot_class_distribution(target_col, title, ax):
    sns.countplot(x=target_col, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Categories")
    ax.set_ylabel("Count")
    for p in ax.patches:
        ax.annotate(f'{p.get_height()}',
                    (p.get_x() + p.get_width()/2., p.get_height()),
                    ha='center', va='center', fontsize=10, color='black', xytext=(0,5),
                    textcoords='offset points')

def KMeans_SMOTE_Data_Balancing():
    text.delete('1.0', END)
    global X_train_Y1, y_train_Y1, X_train_Y2, y_train_Y2

    y1_before, y2_before = y_train_Y1, y_train_Y2

    # Balance the TRAINING data only. Test data is never touched.
    smote1 = KMeansSMOTE(random_state=42, cluster_balance_threshold=0.05)
    X_train_Y1, y_train_Y1 = smote1.fit_resample(X_train_Y1, y_train_Y1)

    smote2 = KMeansSMOTE(random_state=42, cluster_balance_threshold=0.05)
    X_train_Y2, y_train_Y2 = smote2.fit_resample(X_train_Y2, y_train_Y2)

    fig, axs = plt.subplots(1, 2, figsize=(16,6))
    plot_class_distribution(y1_before, "Hypertension (train) Before KMeans-SMOTE", axs[0])
    plot_class_distribution(y_train_Y1, "Hypertension (train) After KMeans-SMOTE", axs[1])
    plt.tight_layout()
    plt.show()

    fig, axs = plt.subplots(1, 2, figsize=(16,6))
    plot_class_distribution(y2_before, "Diabetes (train) Before KMeans-SMOTE", axs[0])
    plot_class_distribution(y_train_Y2, "Diabetes (train) After KMeans-SMOTE", axs[1])
    plt.tight_layout()
    plt.show()

    text.insert(END, "KMeans-SMOTE applied to training data only\n")
    text.insert(END, f"BP training rows: {X_train_Y1.shape[0]}, Diabetes training rows: {X_train_Y2.shape[0]}\n")

def Train_test_splitting():
    text.delete('1.0', END)
    global X, X_bp, Y1, Y2, label_encoder
    global X_train_Y1, X_test_Y1, y_train_Y1, y_test_Y1
    global X_train_Y2, X_test_Y2, y_train_Y2, y_test_Y2
    global X_train_Y1_raw, y_train_Y1_raw, X_train_Y2_raw, y_train_Y2_raw

    # One split of the original rows, stratified on the BP target
    train_idx, test_idx = train_test_split(
        X.index, test_size=0.2, random_state=42, stratify=Y1)

    X_tr = X.loc[train_idx].copy()
    X_te = X.loc[test_idx].copy()

    # Fit encoders on TRAINING rows only, then transform both parts
    label_encoder = []
    for col in X_tr.columns:
        if X_tr[col].dtype == 'object':
            le = LabelEncoder()
            X_tr[col] = le.fit_transform(X_tr[col].astype(str))
            X_te[col] = safe_transform(le, X_te[col])
            label_encoder.append((col, le))

   # Blood pressure target excludes direct BP measurements to prevent target leakage; diabetes target uses all features
    X_train_Y1, X_test_Y1 = X_tr[X_bp.columns], X_te[X_bp.columns]
    y_train_Y1, y_test_Y1 = Y1.loc[train_idx], Y1.loc[test_idx]
    X_train_Y2, X_test_Y2 = X_tr, X_te
    y_train_Y2, y_test_Y2 = Y2.loc[train_idx], Y2.loc[test_idx]

    # Preserve untouched copies of the original training splits so 5-fold CV can apply SMOTE independently inside each fold
    X_train_Y1_raw, y_train_Y1_raw = X_train_Y1.copy(), y_train_Y1.copy()
    X_train_Y2_raw, y_train_Y2_raw = X_train_Y2.copy(), y_train_Y2.copy()

    text.insert(END, "Train & Test Split Completed (before balancing)\n")
    text.insert(END, f"Training samples: {X_tr.shape[0]}\n")
    text.insert(END, f"Testing samples: {X_te.shape[0]}\n")

def evaluate_cv_and_high_risk(model_name, estimator, X_raw, y_raw, y_test, y_pred, high_risk_label, use_abs=False):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs = []
    fold_recalls = []

    for tr_idx, val_idx in skf.split(X_raw, y_raw):
        X_f_tr, y_f_tr = X_raw.iloc[tr_idx], y_raw.iloc[tr_idx]
        X_f_val, y_f_val = X_raw.iloc[val_idx], y_raw.iloc[val_idx]

        # Apply SMOTE inside the fold only
        smote = KMeansSMOTE(random_state=42, cluster_balance_threshold=0.05)
        X_f_tr_res, y_f_tr_res = smote.fit_resample(X_f_tr, y_f_tr)

        if use_abs:
            X_f_tr_res = np.abs(X_f_tr_res)
            X_f_val = np.abs(X_f_val)

        clf = estimator()
        clf.fit(X_f_tr_res, y_f_tr_res)
        val_pred = clf.predict(X_f_val)

        fold_accs.append((val_pred == y_f_val).mean() * 100)
        fold_recalls.append(
            recall_score(y_f_val, val_pred, labels=[high_risk_label], average=None, zero_division=0)[0] * 100
        )

    # Test-set confusion matrix & high-risk recall
    all_labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=all_labels)
    test_hr_recall = recall_score(y_test, y_pred, labels=[high_risk_label], average=None, zero_division=0)[0] * 100

    text.insert(END, f"--- {model_name} (5-Fold CV & High-Risk Recall) ---\n")
    text.insert(END, f"5-Fold CV Accuracy: {np.mean(fold_accs):.2f}% ± {np.std(fold_accs):.2f}%\n")
    text.insert(END, f"5-Fold CV High-Risk Recall ({high_risk_label}): {np.mean(fold_recalls):.2f}% ± {np.std(fold_recalls):.2f}%\n")
    text.insert(END, f"Test High-Risk Recall ({high_risk_label}): {test_hr_recall:.2f}%\n")
    text.insert(END, f"Test Confusion Matrix (labels={all_labels}):\n{cm}\n\n")

def existing_ComplementNBC():
    text.delete('1.0', END)
    global metrics_calculator1, metrics_calculator2

    # Local non-negative copies for Naive Bayes only (shared data is NOT changed)
    Xtr1 = np.abs(X_train_Y1)
    Xte1 = np.abs(X_test_Y1)
    Xtr2 = np.abs(X_train_Y2)
    Xte2 = np.abs(X_test_Y2)
    os.makedirs('model', exist_ok=True)

    # ----- Hypertension Category -----
    if os.path.exists('model/ComplementNBC_h.pkl'):
        cnb_h = joblib.load('model/ComplementNBC_h.pkl')
    else:
        cnb_h = ComplementNB()
        cnb_h.fit(Xtr1, y_train_Y1)
        joblib.dump(cnb_h, 'model/ComplementNBC_h.pkl')

    y_pred_h = cnb_h.predict(Xte1)
    try:
        y_score_h = cnb_h.predict_proba(Xte1)
    except:
        y_score_h = None
    metrics_calculator1.calculate_metrics('Complement NBC - Hypertension', y_pred_h, y_test_Y1, y_score_h)
    evaluate_cv_and_high_risk(
        'Complement NBC - Hypertension', ComplementNB,
        X_train_Y1_raw, y_train_Y1_raw, y_test_Y1, y_pred_h,
        high_risk_label='Hypertension Stage 2', use_abs=True
    )

    # ----- Diabetes Level -----
    if os.path.exists('model/ComplementNBC_ds.pkl'):
        cnb_ds = joblib.load('model/ComplementNBC_ds.pkl')
    else:
        cnb_ds = ComplementNB()
        cnb_ds.fit(Xtr2, y_train_Y2)
        joblib.dump(cnb_ds, 'model/ComplementNBC_ds.pkl')

    y_pred_ds = cnb_ds.predict(Xte2)
    try:
        y_score_ds = cnb_ds.predict_proba(Xte2)
    except:
        y_score_ds = None
    metrics_calculator2.calculate_metrics('Complement NBC - Diabetes Status', y_pred_ds, y_test_Y2, y_score_ds)
    evaluate_cv_and_high_risk(
        'Complement NBC - Diabetes Status', ComplementNB,
        X_train_Y2_raw, y_train_Y2_raw, y_test_Y2, y_pred_ds,
        high_risk_label='Y', use_abs=True
    )


def existing_MultinomialNBC():
    text.delete('1.0', END)
    global metrics_calculator1, metrics_calculator2

    # Local non-negative copies for Naive Bayes only (shared data is NOT changed)
    Xtr1 = np.abs(X_train_Y1)
    Xte1 = np.abs(X_test_Y1)
    Xtr2 = np.abs(X_train_Y2)
    Xte2 = np.abs(X_test_Y2)

    # ----- Hypertension Category -----
    if os.path.exists('model/MultinomialNBC_h.pkl'):
        mnb_h = joblib.load('model/MultinomialNBC_h.pkl')
    else:
        mnb_h = MultinomialNB()
        mnb_h.fit(Xtr1, y_train_Y1)
        joblib.dump(mnb_h, 'model/MultinomialNBC_h.pkl')

    y_pred_h = mnb_h.predict(Xte1)
    try:
        y_score_h = mnb_h.predict_proba(Xte1)
    except:
        y_score_h = None
    metrics_calculator1.calculate_metrics('Multinomial NBC - Hypertension', y_pred_h, y_test_Y1, y_score_h)
    evaluate_cv_and_high_risk(
        'Multinomial NBC - Hypertension', MultinomialNB,
        X_train_Y1_raw, y_train_Y1_raw, y_test_Y1, y_pred_h,
        high_risk_label='Hypertension Stage 2', use_abs=True
    )

    # ----- Diabetes Level -----
    if os.path.exists('model/MultinomialNBC_ds.pkl'):
        mnb_ds = joblib.load('model/MultinomialNBC_ds.pkl')
    else:
        mnb_ds = MultinomialNB()
        mnb_ds.fit(Xtr2, y_train_Y2)
        joblib.dump(mnb_ds, 'model/MultinomialNBC_ds.pkl')

    y_pred_ds = mnb_ds.predict(Xte2)
    try:
        y_score_ds = mnb_ds.predict_proba(Xte2)
    except:
        y_score_ds = None
    metrics_calculator2.calculate_metrics('Multinomial NBC - Diabetes Status', y_pred_ds, y_test_Y2, y_score_ds)
    evaluate_cv_and_high_risk(
        'Multinomial NBC - Diabetes Status', MultinomialNB,
        X_train_Y2_raw, y_train_Y2_raw, y_test_Y2, y_pred_ds,
        high_risk_label='Y', use_abs=True
    )

def existing_Perceptron():
    text.delete('1.0', END)
    global X_train_Y1, y_train_Y1, X_test_Y1, y_test_Y1
    global X_train_Y2, y_train_Y2, X_test_Y2, y_test_Y2
    global metrics_calculator1, metrics_calculator2


    # ----- Hypertension Category -----
    if os.path.exists('model/Perceptron_h.pkl'):
        perc_h = joblib.load('model/Perceptron_h.pkl')
    else:
        from sklearn.linear_model import Perceptron
        perc_h = Perceptron()
        perc_h.fit(X_train_Y1, y_train_Y1)
        joblib.dump(perc_h, 'model/Perceptron_h.pkl')

    y_pred_h = perc_h.predict(X_test_Y1)
    y_score_h = perc_h.decision_function(X_test_Y1)
    metrics_calculator1.calculate_metrics('Perceptron - Hypertension', y_pred_h, y_test_Y1, y_score_h)
    from sklearn.linear_model import Perceptron
    evaluate_cv_and_high_risk(
        'Perceptron - Hypertension', Perceptron,
        X_train_Y1_raw, y_train_Y1_raw, y_test_Y1, y_pred_h,
        high_risk_label='Hypertension Stage 2', use_abs=False
    )

    # ----- Diabetes Level -----
    if os.path.exists('model/Perceptron_ds.pkl'):
        perc_ds = joblib.load('model/Perceptron_ds.pkl')
    else:
        from sklearn.linear_model import Perceptron
        perc_ds = Perceptron()
        perc_ds.fit(X_train_Y2, y_train_Y2)
        joblib.dump(perc_ds, 'model/Perceptron_ds.pkl')

    y_pred_ds = perc_ds.predict(X_test_Y2)
    y_score_ds = perc_ds.decision_function(X_test_Y2)
    metrics_calculator2.calculate_metrics('Perceptron - Diabetes Status', y_pred_ds, y_test_Y2, y_score_ds)
    evaluate_cv_and_high_risk(
        'Perceptron - Diabetes Status', Perceptron,
        X_train_Y2_raw, y_train_Y2_raw, y_test_Y2, y_pred_ds,
        high_risk_label='Y', use_abs=False
    )


def proposed_TwoTargets():
    text.delete('1.0', END)
    global X_train_Y1, y_train_Y1, X_test_Y1, y_test_Y1
    global X_train_Y2, y_train_Y2, X_test_Y2, y_test_Y2
    global metrics_calculator1, metrics_calculator2
    global tt_h,tt_ds

    # ---------------- Hypertension Category ----------------
    if os.path.exists('model/TaoTree_h.pkl'):
        tt_h = joblib.load('model/TaoTree_h.pkl')
    else:
        tt_h = TaoTreeClassifier()
        tt_h.fit(X_train_Y1, y_train_Y1)
        joblib.dump(tt_h, 'model/TaoTree_h.pkl')

    y_pred_h = tt_h.predict(X_test_Y1)
    try:
        y_score_h = tt_h.predict_proba(X_test_Y1)
    except:
        y_score_h = None
    metrics_calculator1.calculate_metrics('Tao Tree - Hypertension', y_pred_h, y_test_Y1, y_score_h)
    evaluate_cv_and_high_risk(
        'Tao Tree - Hypertension', TaoTreeClassifier,
        X_train_Y1_raw, y_train_Y1_raw, y_test_Y1, y_pred_h,
        high_risk_label='Hypertension Stage 2', use_abs=False
    )

    # ---------------- Diabetes Level ----------------
    if os.path.exists('model/TaoTree_ds.pkl'):
        tt_ds = joblib.load('model/TaoTree_ds.pkl')
    else:
        tt_ds = TaoTreeClassifier()
        tt_ds.fit(X_train_Y2, y_train_Y2)
        joblib.dump(tt_ds, 'model/TaoTree_ds.pkl')

    y_pred_ds = tt_ds.predict(X_test_Y2)

    try:
        y_score_ds = tt_ds.predict_proba(X_test_Y2)
    except:
        y_score_ds = None
    metrics_calculator2.calculate_metrics('Tao Tree - Diabetes Status', y_pred_ds, y_test_Y2, y_score_ds)
    evaluate_cv_and_high_risk(
        'Tao Tree - Diabetes Status', TaoTreeClassifier,
        X_train_Y2_raw, y_train_Y2_raw, y_test_Y2, y_pred_ds,
        high_risk_label='Y', use_abs=False
    )

# Generate and save feature importance rankings and plots for both clinical targets
    plot_feature_importance(
        tt_h, X_train_Y1, y_train_Y1, X_train_Y1.columns,
        title="Feature Importance - Blood Pressure Category",
        filename="feature_importance_bp.png"
    )
    plot_feature_importance(
        tt_ds, X_train_Y2, y_train_Y2, X_train_Y2.columns,
        title="Feature Importance - Diabetes Status",
        filename="feature_importance_diabetes.png"
    )
def plot_feature_importance(model, X_train, y_train, feature_names, title, filename):
    # Use model's built-in feature_importances_ if available; otherwise fit a DecisionTreeClassifier surrogate
    if hasattr(model, 'feature_importances_') and model.feature_importances_ is not None:
        importances = np.asarray(model.feature_importances_, dtype=float)
    else:
        surrogate = DecisionTreeClassifier(random_state=42)
        surrogate.fit(X_train, y_train)
        importances = surrogate.feature_importances_

    feat_df = pd.DataFrame({
        'Feature': list(feature_names),
        'Importance': importances
    }).sort_values(by='Importance', ascending=True)

    # Display ranked importances in the GUI text box
    text.insert(END, f"--- {title} ---\n")
    for _, row in feat_df.iloc[::-1].iterrows():
        text.insert(END, f"{row['Feature']:<30} : {row['Importance']:.4f}\n")
    text.insert(END, "\n")

    # Plot and save horizontal bar chart
    os.makedirs('results', exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.barh(feat_df['Feature'], feat_df['Importance'], color='steelblue')
    plt.xlabel('Feature Importance')
    plt.ylabel('Features')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f"results/{filename}")
    plt.show()    

def Graph_plot_h():
    """Plot and display performance metrics for Blood Pressure Category"""
    text.delete('1.0', END)  # Clear previous output
    text.insert(END, "=== Blood Pressure Category Performance ===\n\n")
    graph_plotter1 = GraphPlotter(metrics_calculator1.metrics_df, metrics_calculator1.class_performance_dfs)
    graph_plotter1.plot_all()
    df_h = metrics_calculator1.metrics_df[['Algorithm', 'Accuracy', 'Precision', 'Recall', 'F1-Score']].copy()
    df_h = df_h.round(3)
    text.insert(END, df_h.to_string(index=False))
    text.insert(END, "\n\n")


def Graph_plot_ds():
    """Plot and display performance metrics for CVD Risk Level"""
    text.delete('1.0', END)  # Clear previous output
    text.insert(END, "=== CVD Risk Level Performance ===\n\n")
    graph_plotter2 = GraphPlotter(metrics_calculator2.metrics_df, metrics_calculator2.class_performance_dfs)
    graph_plotter2.plot_all()
    df_ds = metrics_calculator2.metrics_df[['Algorithm', 'Accuracy', 'Precision', 'Recall', 'F1-Score']].copy()
    df_ds = df_ds.round(3)
    text.insert(END, df_ds.to_string(index=False))
    text.insert(END, "\n\n")


@app.route('/predict', methods=['POST'])
def predict_server():
    global tt_h, tt_ds, label_encoder, labels1, labels2  
    
    try:
        # Check if file is sent
        if 'file' not in request.files:
            return jsonify({'error': 'No file part in request'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        test = pd.read_csv(file)

        # ---------------- Fill missing values ----------------
        test.fillna(0, inplace=True)

        # ---------------- Encode categorical columns ----------------
        if isinstance(label_encoder, list):
            for col_name, le in label_encoder:
                if col_name in test.columns:
                    test[col_name] = safe_transform(le, test[col_name])


        results = []

        for index, row in test.iterrows():
            input_data = row.to_frame().T  # Single-row DataFrame

            # ---------------- Hypertension Prediction ----------------
            pred_h = tt_h.predict(input_data.drop(columns=['Systolic BP', 'Diastolic BP', 'Blood Pressure (mmHg)'], errors='ignore'))[0]
            try:
                predicted_h = labels1[pred_h]
            except Exception:
                predicted_h = f'({pred_h})'

            # ---------------- Diabetes Prediction ----------------
            pred_ds = tt_ds.predict(input_data)[0]
            try:
                predicted_ds = labels2[pred_ds]
            except Exception:
                predicted_ds = f'Unknown Class ({pred_ds})'

            # ---------------- Logging in text widget ----------------
            text.insert(END, f'Input Data Received From Client\n')
            text.insert(END, f'Row {index + 1}: {row.to_dict()} \n')
            text.insert(END, f'Predicted Blood Pressure: {predicted_h}\n')
            text.insert(END, f'Predicted Diabetes Status: {predicted_ds}\n')
            text.insert(END, f'Above outcomes will be sent to Client\n\n\n')

            results.append({
                'row': index + 1,
                'features': row.to_dict(),
                'predicted_h': predicted_h,
                'predicted_ds': predicted_ds
            })

        return jsonify({'predictions': results})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

def run_flask():
    print("Starting Flask server on http://0.0.0.0:5000...")
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

def start_flask_server():
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    text.delete('1.0', END)  # Clear previous output
    text.insert(END, "Server Started at http://0.0.0.0:5000\n")

# -----------------------------
# GUI Construction
# -----------------------------
main = Tk()
main.title("GUI")
main.geometry("1300x1200")

font = ('times', 16, 'bold')
title = Label(main, text='Real-Time AI-Powered Decision Support System for Emergency Medical Services Coordination')
title.config(bg='LightGoldenrod1', fg='medium orchid')
title.config(font=font)
title.config(height=3, width=120)
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
text=Text(main,height=22,width=170)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=200)
text.config(font=font1)
# Admin Button Functions

def show_admin_buttons():
    clear_buttons()
    # Control Buttons (existing)
    uploadButton = Button(main, text="Upload Dataset", command=uploadDataset)
    uploadButton.place(x=50,y=100)
    uploadButton.config(font=font1)

    preButton = Button(main, text="Dataset Preprocessing", command=DatasetPreprocessing)
    preButton.place(x=200,y=100)
    preButton.config(font=font1)

    nbButton = Button(main, text="Train Test Splitting", command=Train_test_splitting)
    nbButton.place(x=400,y=100)
    nbButton.config(font=font1)

    nbButton = Button(main, text="KMeans-SMOTE Data Balancing", command=KMeans_SMOTE_Data_Balancing)
    nbButton.place(x=575,y=100)
    nbButton.config(font=font1)

    nbButton = Button(main, text="Build Complement NB", command=existing_ComplementNBC)
    nbButton.place(x=830,y=100)
    nbButton.config(font=font1)

    nbButton = Button(main, text="Build Multinomial NB", command=existing_MultinomialNBC)
    nbButton.place(x=1020,y=100)
    nbButton.config(font=font1)

    nbButton = Button(main, text="Build Perceptron", command=existing_Perceptron)
    nbButton.place(x=1190,y=100)
    nbButton.config(font=font1)

    nbButton = Button(main, text="Build Tao-Tree ", command=proposed_TwoTargets)
    nbButton.place(x=50,y=150)
    nbButton.config(font=font1)

    nbButton = Button(main, text="BP Graphs", command=Graph_plot_h)
    nbButton.place(x=400,y=150)
    nbButton.config(font=font1)

    nbButton = Button(main, text="CVD Graphs", command=Graph_plot_ds)
    nbButton.place(x=830,y=150)
    nbButton.config(font=font1)


    predictButton = Button(main, text="Start Server", command=start_flask_server)
    predictButton.place(x=1190,y=150)
    predictButton.config(font=font1)

# Admin and User Buttons
font1 = ('times', 12, 'bold')
font2 = ('times', 14, 'bold')


tk.Button(main, text="Admin Signup", command=lambda: signup("Admin"), font=font2, width=25, height=1, bg='CadetBlue1').place(x=450, y=650)
admin_button = tk.Button(main, text="Admin Login", command=lambda: login("Admin"), font=font2, width=25, height=1, bg='sienna1')
admin_button.place(x=900, y=650)

main.mainloop()