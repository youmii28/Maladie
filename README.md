# Maladie
project
# ======================================================================
# DIAGNOSTIC MALADIES CONTAGIEUSES
# ======================================================================

import random
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn import metrics
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

# ======================================================================
# le style
# ======================================================================

class StyleArabisant:
    BG_PRIMARY     = "#5123A7"
    BG_SECONDARY   = "#415A77"
    ACCENT         = "#E07A5F"
    TEXT_PRIMARY   = "#DADDCF"
    TEXT_SECONDARY = "#A0CEDD"
    BUTTON_BG      = "#3D5A80"
    BUTTON_FG      = "#FFFFFF"

    @staticmethod
    def configure_style():
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except Exception:
            pass
        style.configure('TFrame', background=StyleArabisant.BG_PRIMARY)
        style.configure('TLabel', background=StyleArabisant.BG_PRIMARY,
                        foreground=StyleArabisant.TEXT_PRIMARY, font=('Arial', 11))
        style.configure('TButton', background=StyleArabisant.BUTTON_BG,
                        foreground=StyleArabisant.BUTTON_FG, font=('Arial', 10, 'bold'))
        return style

# ======================================================================
# GENERATION DES DONNEES
# ======================================================================

def generate_medical_dataset(num_samples=300):
    maladies = {
        "Grippe": {"fievre": (37.8, 40.0), "toux": (1,1), "fatigue":(1,1), "douleurs":(1,1),
                   "nez_coulant":(1,1), "contagion":(0.7,0.9), "duree":(5,10)},
        "COVID-19": {"fievre":(37.5,39.5), "toux":(1,1), "fatigue":(1,1), "douleurs":(0.8,1),
                     "perte_gout":(0.6,0.9), "perte_odorat":(0.5,0.8), "contagion":(0.8,0.95),
                     "duree":(7,21)},
        "Varicelle": {"fievre":(37.5,39.0), "boutons":(1,1), "irritation":(1,1),
                      "fatigue":(0.7,1), "contagion":(0.85,0.98), "duree":(10,21)},
        "Rougeole": {"fievre":(38.5,40.5), "toux":(1,1), "nez_coulant":(1,1), "conjonctivite":(0.8,1),
                     "taches_koplik":(0.9,1), "eruption":(1,1), "contagion":(0.9,0.99), "duree":(10,14)},
        "Mononucleose": {"fievre":(38.0,39.5), "fatigue":(1,1), "maux_gorge":(0.9,1), "ganglions":(0.9,1),
                         "contagion":(0.5,0.7), "duree":(14,28)}
    }

    binary_symptoms = [
        "toux", "fatigue", "douleurs", "nez_coulant", "perte_gout", "perte_odorat",
        "boutons", "irritation", "conjonctivite", "taches_koplik", "eruption",
        "maux_gorge", "ganglions"
    ]

    data = []
    for _ in range(num_samples):
        maladie = random.choice(list(maladies.keys()))
        symptomes = maladies[maladie]

        # colonnes simples et cohérentes
        row = {
            "maladie": maladie,
            "age": random.randint(1,80),
            "fievre": round(random.uniform(*symptomes.get("fievre",(36.5,37.5))), 1)
        }

        # remplir les symptômes binaires
        for s in binary_symptoms:
            prob = symptomes.get(s, (0,0))[0]  # si absent -> prob 0
            row[s] = 1 if random.random() < prob else 0

        # contagion et durée
        row["contagion"] = round(random.uniform(*symptomes.get("contagion",(0.3,0.6))), 2)
        row["duree_jours"] = random.randint(*symptomes.get("duree",(3,7)))

        data.append(row)

    return pd.DataFrame(data)


# ======================================================================
# MODELE DECISION TREE
# ======================================================================

class MedicalModel:
    def __init__(self):
        self.data = generate_medical_dataset()
        self.feature_names = [c for c in self.data.columns if c not in ["maladie"]]
        self.clf = None
        self.label_encoder = LabelEncoder()
        self.class_names = []
        self.accuracy = 0.0
        self.X = None
        self._train_model()

    def _train_model(self):
        Y = self.label_encoder.fit_transform(self.data["maladie"])
        self.class_names = self.label_encoder.classes_.tolist()
        X = self.data[self.feature_names]
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42)
        self.clf = DecisionTreeClassifier(max_depth=5, random_state=42)
        self.clf.fit(X_train, Y_train)
        self.accuracy = metrics.accuracy_score(Y_test, self.clf.predict(X_test))
        self.X = X

    def predict_and_nearest(self, input_values):
        arr = np.array(input_values, dtype=float).reshape(1, -1)
        pred_encoded = int(self.clf.predict(arr)[0])
        pred_label = self.label_encoder.inverse_transform([pred_encoded])[0]
        std = self.X.std().replace(0,1.0)
        distances = np.linalg.norm((self.X - arr)/std, axis=1)
        idx_min = int(np.argmin(distances))
        best_row = self.data.iloc[idx_min]
        nearest_label = str(best_row["maladie"])
        return pred_label, nearest_label, best_row

# ======================================================================
# interface avec le TKINTER
# ======================================================================

class MedicalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Diagnostic Maladies Contagieuses")
        self.root.geometry("1200x850")
        StyleArabisant.configure_style()
        self.root.configure(bg=StyleArabisant.BG_PRIMARY)

        self.model = MedicalModel()
        self.entries = []
        self._create_widgets()

    def _create_widgets(self):
        # Header
        header = tk.Frame(self.root, bg=StyleArabisant.BG_PRIMARY)
        header.pack(fill=tk.X, padx=12, pady=10)
        tk.Label(header, text="Remplissez les symptômes pour prédire la maladie ou trouver le cas le plus proche.",
                 font=("Arial", 12), bg=StyleArabisant.BG_PRIMARY, fg=StyleArabisant.TEXT_PRIMARY).pack(anchor="w")

        # Control buttons
        control = tk.Frame(self.root, bg=StyleArabisant.BG_SECONDARY, bd=1, relief=tk.RIDGE)
        control.pack(fill=tk.X, padx=12, pady=8)
        tk.Button(control, text="Diagnostiquer", command=self.diagnose,
                  bg=StyleArabisant.BUTTON_BG, fg=StyleArabisant.BUTTON_FG, font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=8)
        tk.Button(control, text="Visualiser l'arbre", command=self.visualize_tree,
                  bg=StyleArabisant.ACCENT, fg=StyleArabisant.TEXT_SECONDARY, font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=8)
        tk.Button(control, text="Réinitialiser", command=self.reset,
                  bg=StyleArabisant.BG_SECONDARY, fg=StyleArabisant.TEXT_SECONDARY, font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=8)

        # Input frame
        self.input_frame = tk.Frame(self.root, bg=StyleArabisant.BG_PRIMARY)
        self.input_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)
        self._build_input_fields()

        # Result frame
        result_frame = tk.Frame(self.root, bg=StyleArabisant.BG_SECONDARY, bd=1, relief=tk.SUNKEN)
        result_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)
        tk.Label(result_frame, text="Résultats", font=("Arial", 13, "bold"),
                 bg=StyleArabisant.BG_SECONDARY, fg=StyleArabisant.TEXT_SECONDARY).pack(anchor="w", padx=10, pady=6)
        self.result_text = scrolledtext.ScrolledText(result_frame, height=14, font=("Arial", 11),
                                                     bg=StyleArabisant.BG_PRIMARY, fg=StyleArabisant.TEXT_PRIMARY)
        self.result_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self._show_model_info()

    def _build_input_fields(self):
        for w in self.input_frame.winfo_children():
            w.destroy()
        self.entries = []

        canvas = tk.Canvas(self.input_frame, bg=StyleArabisant.BG_PRIMARY, highlightthickness=0)
        scrollbar = tk.Scrollbar(self.input_frame, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=StyleArabisant.BG_PRIMARY)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0,0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        for feat in self.model.feature_names:
            frame = tk.Frame(inner, bg=StyleArabisant.BG_PRIMARY)
            frame.pack(fill=tk.X, padx=6, pady=4)
            tk.Label(frame, text=feat, font=("Arial", 11),
                     bg=StyleArabisant.BG_PRIMARY, fg=StyleArabisant.TEXT_PRIMARY,
                     width=52, anchor="w").pack(side=tk.LEFT, padx=5)
            entry = tk.Entry(frame, font=("Arial", 11), width=16)
            entry.pack(side=tk.LEFT, padx=5)
            self.entries.append((feat, entry))

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _show_model_info(self):
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Modèle: Arbre de Décision + Suggestion (Nearest Neighbor)\n")
        self.result_text.insert(tk.END, f"Exactitude: {self.model.accuracy*100:.2f}%\n")
        self.result_text.insert(tk.END, f"Caractéristiques utilisées: {', '.join(self.model.feature_names)}\n")

    def diagnose(self):
        try:
            values = []
            for feat, entry in self.entries:
                txt = entry.get().strip()
                if txt == "":
                    raise ValueError(f"Valeur manquante pour: {feat}")
                values.append(float(txt.replace(",", ".")))
            pred_label, nearest_label, best_row = self.model.predict_and_nearest(values)
            self.result_text.insert(tk.END, f"\nPrédiction: {pred_label}\nCas le plus proche: {nearest_label}\n")
            self.result_text.insert(tk.END, f"Détails: Age {best_row['age']}, Fièvre {best_row['fievre']}°C, "
                                             f"Taux contagion {best_row['contagion']*100:.1f}%, Durée {best_row['duree_jours']} jours\n")
        except ValueError as ve:
            messagebox.showerror("Erreur", str(ve))
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur lors du diagnostic: {e}")

    def visualize_tree(self):
        if self.model.clf is None:
            messagebox.showerror("Erreur", "Modèle non disponible.")
            return

        viz = tk.Toplevel(self.root)
        viz.title("Arbre de décision")

        fig, ax = plt.subplots(figsize=(24, 14))  
        plot_tree(
            self.model.clf,
            feature_names=self.model.feature_names,
            class_names=self.model.class_names,
            filled=True,
            rounded=True,
            fontsize=10,           
            ax=ax
        )
        fig.tight_layout()

        # Canvas Tkinter pour afficher l'arbre
        canvas = FigureCanvasTkAgg(fig, master=viz)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def reset(self):
        for _, entry in self.entries:
            entry.delete(0, tk.END)
        self._show_model_info()

# ======================================================================
# LANCEMENT
# ======================================================================

def launch_app():
    root = tk.Tk()
    app = MedicalApp(root)
    root.mainloop()

if __name__ == "__main__":
    launch_app()



