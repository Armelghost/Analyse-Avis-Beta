import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import os

class AvisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Analyse des avis - Pitou Minou")
        self.root.geometry("900x700")

        # Variables
        self.dir_path = tk.StringVar()
        self.df_raw = None
        self.df_absa = None

        # ----- Frame supérieur : choix du dossier -----
        top_frame = ttk.Frame(root, padding="10")
        top_frame.pack(fill=tk.X)

        ttk.Label(top_frame, text="Dossier client :").grid(row=0, column=0, sticky=tk.W)
        entry_dir = ttk.Entry(top_frame, textvariable=self.dir_path, width=60)
        entry_dir.grid(row=0, column=1, padx=5)
        btn_browse = ttk.Button(top_frame, text="Parcourir", command=self.browse_dir)
        btn_browse.grid(row=0, column=2, padx=5)
        btn_load = ttk.Button(top_frame, text="Charger les données", command=self.load_data)
        btn_load.grid(row=0, column=3, padx=5)

        # ----- Statistiques -----
        stats_frame = ttk.LabelFrame(root, text="Statistiques", padding="10")
        stats_frame.pack(fill=tk.X, padx=10, pady=5)

        self.lbl_raw_count = ttk.Label(stats_frame, text="Avis bruts : 0")
        self.lbl_raw_count.pack(side=tk.LEFT, padx=10)

        self.lbl_absa_count = ttk.Label(stats_frame, text="Aspects analysés : 0")
        self.lbl_absa_count.pack(side=tk.LEFT, padx=10)

        self.lbl_unique_avis = ttk.Label(stats_frame, text="Avis uniques couverts : 0")
        self.lbl_unique_avis.pack(side=tk.LEFT, padx=10)

        # ----- Notebook (onglets) pour afficher les données -----
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Onglet 1 : Avis bruts
        self.tab_raw = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_raw, text="Avis bruts")
        self._build_table(self.tab_raw, "raw")

        # Onglet 2 : Avis analysés
        self.tab_absa = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_absa, text="Avis analysés (aspects)")
        self._build_table(self.tab_absa, "absa")

        # Initialisation : si un chemin est déjà présent, on peut le charger automatiquement ?
        # On laisse l'utilisateur cliquer sur Charger.

    def _build_table(self, parent, table_id):
        """Crée un Treeview avec scrollbar dans le parent."""
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True)

        # Scrollbars
        vsb = ttk.Scrollbar(frame, orient=tk.VERTICAL)
        hsb = ttk.Scrollbar(frame, orient=tk.HORIZONTAL)
        tree = ttk.Treeview(frame, columns=(), show='headings',
                            yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.config(command=tree.yview)
        hsb.config(command=tree.xview)

        tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')

        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        # Stocker la référence dans l'objet
        if table_id == "raw":
            self.tree_raw = tree
        else:
            self.tree_absa = tree

    def browse_dir(self):
        """Ouvre une boîte de dialogue pour choisir le dossier."""
        dir_selected = filedialog.askdirectory()
        if dir_selected:
            self.dir_path.set(dir_selected)

    def load_data(self):
        """Charge les fichiers Parquet et met à jour l'interface."""
        client_dir = self.dir_path.get().strip()
        if not client_dir:
            messagebox.showerror("Erreur", "Veuillez sélectionner un dossier.")
            return

        raw_file = os.path.join(client_dir, "avis_raw.parquet")
        absa_file = os.path.join(client_dir, "avis_analyses.parquet")

        # Vérifier l'existence
        if not os.path.isfile(raw_file):
            messagebox.showerror("Erreur", f"Fichier introuvable : {raw_file}")
            return
        if not os.path.isfile(absa_file):
            messagebox.showerror("Erreur", f"Fichier introuvable : {absa_file}")
            return

        try:
            self.df_raw = pd.read_parquet(raw_file)
            self.df_absa = pd.read_parquet(absa_file)

            # Mettre à jour les statistiques
            self.lbl_raw_count.config(text=f"Avis bruts : {len(self.df_raw)}")
            self.lbl_absa_count.config(text=f"Aspects analysés : {len(self.df_absa)}")
            unique_avis = self.df_absa["avis_idx"].nunique() if "avis_idx" in self.df_absa.columns else 0
            self.lbl_unique_avis.config(text=f"Avis uniques couverts : {unique_avis}")

            # Mettre à jour les tableaux
            self._update_table(self.tree_raw, self.df_raw, "raw")
            self._update_table(self.tree_absa, self.df_absa, "absa")

            messagebox.showinfo("Succès", "Données chargées avec succès !")

        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de charger les données : {e}")

    def _update_table(self, tree, df, table_id):
        """Remplit un Treeview avec les premières lignes du DataFrame."""
        # Effacer les anciennes données
        for row in tree.get_children():
            tree.delete(row)

        if df is None or df.empty:
            tree["columns"] = ()
            tree["show"] = "headings"
            return

        # Définir les colonnes
        columns = list(df.columns)
        tree["columns"] = columns
        tree["show"] = "headings"

        for col in columns:
            tree.heading(col, text=col)
            # Ajuster la largeur en fonction du contenu (approximatif)
            max_width = max(len(str(col)), df[col].astype(str).str.len().max() if not df[col].empty else 0)
            tree.column(col, width=min(max_width*10, 300), anchor='w')

        # Insérer les 10 premières lignes (ou moins)
        nrows = min(len(df), len(df))
        for i in range(nrows):
            row_data = df.iloc[i].tolist()
            # Convertir en chaînes pour l'affichage
            row_data = [str(v) for v in row_data]
            tree.insert("", tk.END, values=row_data)

        # Ajouter un message si plus de 10 lignes
        if len(df) > 10:
            tree.insert("", tk.END, values=["... (seules les 10 premières lignes sont affichées)"] + [""]*(len(columns)-1))

if __name__ == "__main__":
    root = tk.Tk()
    app = AvisApp(root)
    root.mainloop()