import requests
import os
from datetime import datetime, timezone
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from tkcalendar import DateEntry
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

# ======================= CONFIGURATION =======================
API_URL = "https://api.spotconnect.co/reviews-poc/review"
API_KEY = "JXoQ8dHHxyDCBod4eGasoThKPsJSe5"          # <-- REMPLACEZ PAR VOTRE CLÉ API
HEADERS = {"x-api-key": API_KEY, "Content-Type": "application/json"}

# ======================= FONCTIONS ===========================
def get_reviews_for_location(location_id, progress_callback=None):
    """Récupère tous les avis pour un locationId (avec pagination)."""
    all_reviews = []
    page = 1
    page_size = 500
    while True:
        body = {
            "_page": page,
            "_limit": page_size,
            "_sort": "createdAt",
            "_order": "desc",
            "locationsId": [location_id],
            "rating": [1, 2, 3, 4, 5],
        }
        resp = requests.post(API_URL, headers=HEADERS, json=body, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list):
            chunk = payload
        else:
            chunk = payload.get("data", [])
        all_reviews.extend(chunk)
        if progress_callback:
            progress_callback(len(all_reviews))
        if len(chunk) < page_size:
            break
        page += 1
    return all_reviews

def filter_reviews_by_date(reviews, start_date, end_date):
    start = datetime.combine(start_date, datetime.min.time()).replace(tzinfo=timezone.utc)
    end = datetime.combine(end_date, datetime.max.time()).replace(tzinfo=timezone.utc)
    result = []
    for r in reviews:
        created = r.get("createdAt")
        if created:
            dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
            if start <= dt <= end:
                result.append(r)
    return result

def read_locations_from_excel(filepath):
    """Lit le fichier Excel et retourne une liste de dicts avec les infos des établissements."""
    df = pd.read_excel(filepath)
    # Colonnes attendues (les noms exacts de vos colonnes, adaptez si nécessaire)
    # Exemple : "id", "Etablissement", "Adresse", "Ville", "Code Postal", "Province"
    colonnes = {
        'id': 'id',
        'Etablissement': 'Etablissement',
        'Adresse': 'Adresse',
        'Ville': 'Ville',
        'Code Postal': 'Code postal',
        'Province': 'Province'
    }
    data = []
    for _, row in df.iterrows():
        info = {}
        for src, dst in colonnes.items():
            if src in df.columns:
                val = row[src]
                info[dst] = str(val) if pd.notna(val) else ""
            else:
                info[dst] = ""
        if info.get('id'):
            data.append(info)
    return data

def export_to_excel(reviews_with_locations, filepath):
    """Exporte les avis avec les informations d'établissement dans un fichier Excel."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Avis clients"

    # Styles
    header_font = Font(bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill("solid", fgColor="2563EB")
    alt_fill = PatternFill("solid", fgColor="EFF6FF")
    center_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    left_align = Alignment(horizontal="left", vertical="center", wrap_text=True)
    thin_side = Side(style="thin", color="CBD5E1")
    thin_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    columns = [
        ("Établissement", 25), ("Adresse", 30), ("Ville", 18), ("Code postal", 12),
        ("Province", 12), ("Location ID", 28), ("Date", 18), ("Note (★)", 10),
        ("Auteur", 22), ("Commentaire", 55), ("Réponse", 40), ("Source", 14),
        ("Langue", 10), ("ID Avis", 28)
    ]
    for col_idx, (label, width) in enumerate(columns, start=1):
        cell = ws.cell(row=1, column=col_idx, value=label)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
        cell.border = thin_border
        ws.column_dimensions[get_column_letter(col_idx)].width = width
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "A2"

    for row_idx, item in enumerate(reviews_with_locations, start=2):
        rev = item['review']
        info = item['location_info']
        # Date
        raw_date = rev.get("createdAt", "")
        try:
            dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
            date_val = dt.strftime("%Y-%m-%d %H:%M")
        except Exception:
            date_val = raw_date
        # Note
        rating = rev.get("rating")
        if isinstance(rating, (int, float)):
            stars = "★" * int(rating) + "☆" * (5 - int(rating))
        else:
            stars = str(rating) if rating else ""
        # Auteur
        author_obj = rev.get("author") or {}
        author = author_obj.get("name") if isinstance(author_obj, dict) else ""
        # Commentaire
        comment = rev.get("content") or ""
        # Réponse
        reply_obj = rev.get("reply") or {}
        response = reply_obj.get("content") if isinstance(reply_obj, dict) else ""
        source = "Google"
        language = ""
        rev_id = rev.get("id") or ""

        row_data = [
            info.get("Etablissement", ""),
            info.get("Adresse", ""),
            info.get("Ville", ""),
            info.get("Code postal", ""),
            info.get("Province", ""),
            info.get("id", ""),
            date_val, stars, author, comment, response, source, language, rev_id
        ]
        fill = alt_fill if row_idx % 2 == 0 else None
        for col_idx, value in enumerate(row_data, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.alignment = center_align if col_idx in (7,8,12,13,14) else left_align
            cell.border = thin_border
            if fill:
                cell.fill = fill
        ws.row_dimensions[row_idx].height = 40

    total_row = len(reviews_with_locations) + 2
    summary = ws.cell(row=total_row, column=1, value=f"Total : {len(reviews_with_locations)} avis")
    summary.font = Font(bold=True, italic=True, color="1E40AF")
    summary.alignment = left_align
    wb.save(filepath)

# ======================= FONCTIONS DE L'INTERFACE =======================
def choose_input_file():
    filename = filedialog.askopenfilename(
        title="Choisir le fichier Excel des établissements",
        filetypes=[("Fichiers Excel", "*.xlsx *.xls"), ("Tous", "*.*")]
    )
    if filename:
        entry_input_file.config(state="normal")
        entry_input_file.delete(0, tk.END)
        entry_input_file.insert(0, filename)
        entry_input_file.config(state="readonly")

def choose_output_folder():
    folder = filedialog.askdirectory(title="Choisir l'emplacement du fichier de sortie")
    if folder:
        entry_output_folder.config(state="normal")
        entry_output_folder.delete(0, tk.END)
        entry_output_folder.insert(0, folder)
        entry_output_folder.config(state="readonly")

def on_extract():
    start = cal_start.get_date()
    end = cal_end.get_date()
    if start > end:
        messagebox.showerror("Erreur", "La date de début doit être antérieure à la date de fin.")
        return

    input_file = entry_input_file.get().strip()
    if not input_file or not os.path.exists(input_file):
        messagebox.showerror("Erreur", "Veuillez d'abord sélectionner un fichier Excel contenant la liste des IDs.")
        return

    raw_name = entry_filename.get().strip()
    if not raw_name:
        raw_name = f"avis_{start.isoformat()}_to_{end.isoformat()}"
    if not raw_name.lower().endswith(".xlsx"):
        raw_name += ".xlsx"

    folder = entry_output_folder.get().strip()
    if not folder:
        folder = os.getcwd()
    filepath = os.path.join(folder, raw_name)

    try:
        status_label.config(text="Lecture du fichier des établissements...")
        root.update()
        locations = read_locations_from_excel(input_file)
        if not locations:
            messagebox.showerror("Erreur", "Aucun ID trouvé dans le fichier Excel (colonne 'id').")
            return

        all_reviews_with_info = []
        total = len(locations)
        btn_extract.config(state="disabled")
        for idx, loc in enumerate(locations, start=1):
            loc_id = loc.get('id')
            if not loc_id:
                continue
            status_label.config(text=f"Récupération pour {loc.get('Etablissement')} ({idx}/{total})…")
            root.update()
            try:
                reviews = get_reviews_for_location(loc_id)
                filtered = filter_reviews_by_date(reviews, start, end)
                for rev in filtered:
                    all_reviews_with_info.append({'review': rev, 'location_info': loc})
            except Exception as e:
                print(f"Erreur pour l'ID {loc_id} : {e}")
                # On continue avec l'ID suivant
        if not all_reviews_with_info:
            messagebox.showwarning("Aucun résultat", f"Aucun avis trouvé pour la période sélectionnée.")
            return

        status_label.config(text="Export Excel en cours...")
        root.update()
        export_to_excel(all_reviews_with_info, filepath)
        messagebox.showinfo("✅ Succès", f"{len(all_reviews_with_info)} avis exportés.\nFichier :\n{filepath}")

    except Exception as e:
        messagebox.showerror("Erreur", str(e))
    finally:
        status_label.config(text="Prêt")
        btn_extract.config(state="normal")

# ======================= CRÉATION DE L'INTERFACE =======================
root = tk.Tk()
root.title("Extraction d'avis clients — Multi‑établissements")
root.geometry("700x600")
root.resizable(True, True)          # Permet le redimensionnement

# Titre
ttk.Label(root, text="Extraction d'avis clients", font=("Helvetica", 14, "bold")).pack(pady=(14, 2))

# Frame principal
frame = ttk.Frame(root, padding=10)
frame.pack(fill="both", expand=True)

# Configuration des colonnes pour l'étirement
frame.columnconfigure(1, weight=1)   # champs de saisie prennent l'espace
frame.columnconfigure(2, weight=0)   # boutons "Parcourir" ne s'étirent pas

# Ligne 0 : Fichier des IDs
ttk.Label(frame, text="Fichier des IDs :", width=18, anchor="e").grid(row=0, column=0, padx=(0,6), pady=4, sticky="e")
entry_input_file = ttk.Entry(frame, state="readonly", font=("Helvetica", 9))
entry_input_file.grid(row=0, column=1, sticky="ew", padx=4, pady=4)
ttk.Button(frame, text="Parcourir…", command=choose_input_file).grid(row=0, column=2, padx=(4,0), pady=4, sticky="w")

# Ligne 1 : Dates
date_frame = ttk.Frame(frame)
date_frame.grid(row=1, column=0, columnspan=3, pady=8, sticky="ew")
date_frame.columnconfigure(0, weight=0)
date_frame.columnconfigure(1, weight=1)
date_frame.columnconfigure(2, weight=0)
date_frame.columnconfigure(3, weight=1)

ttk.Label(date_frame, text="Date de début :", anchor="e").grid(row=0, column=0, padx=(0,6), pady=4, sticky="e")
cal_start = DateEntry(date_frame, width=12, background="darkblue", foreground="white", borderwidth=2, date_pattern='yyyy-mm-dd')
cal_start.grid(row=0, column=1, padx=4, sticky="w")

ttk.Label(date_frame, text="Date de fin :", anchor="e").grid(row=0, column=2, padx=(12,6), pady=4, sticky="e")
cal_end = DateEntry(date_frame, width=12, background="darkblue", foreground="white", borderwidth=2, date_pattern='yyyy-mm-dd')
cal_end.grid(row=0, column=3, padx=4, sticky="w")

# Ligne 2 : Nom du fichier de sortie
ttk.Label(frame, text="Nom du fichier :", width=18, anchor="e").grid(row=2, column=0, padx=(0,6), pady=4, sticky="e")
entry_filename = ttk.Entry(frame, width=34)
entry_filename.insert(0, "avis_clients_multi")
entry_filename.grid(row=2, column=1, sticky="ew", padx=4, pady=4)
ttk.Label(frame, text=".xlsx", foreground="gray").grid(row=2, column=2, padx=(2,0), pady=4, sticky="w")

# Ligne 3 : Dossier de sortie
ttk.Label(frame, text="Emplacement :", width=18, anchor="e").grid(row=3, column=0, padx=(0,6), pady=4, sticky="e")
entry_output_folder = ttk.Entry(frame, state="readonly", font=("Helvetica", 9))
entry_output_folder.grid(row=3, column=1, sticky="ew", padx=4, pady=4)
ttk.Button(frame, text="Parcourir…", command=choose_output_folder).grid(row=3, column=2, padx=(4,0), pady=4, sticky="w")

# Espacement
for i in range(4):
    frame.grid_rowconfigure(i, pad=4)

# Séparateur
ttk.Separator(root, orient="horizontal").pack(fill="x", padx=12, pady=6)

# Bouton d'extraction
btn_extract = ttk.Button(root, text="⬇  Extraire et exporter en Excel", command=on_extract)
btn_extract.pack(pady=8, ipadx=12, ipady=4)

# Labels de statut
status_label = ttk.Label(root, text="Prêt", foreground="gray")
status_label.pack()

range_label = ttk.Label(root, text="", foreground="steelblue", font=("Helvetica", 9, "italic"))
range_label.pack(pady=6)

# Lancement de l'application
root.mainloop()