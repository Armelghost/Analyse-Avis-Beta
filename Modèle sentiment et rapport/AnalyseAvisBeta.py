# =============================================================
# Pipeline v5.6 — métriques avancées (urgence, gain, tendance, simulation)
# =============================================================
# Ajouts :
#   - Score d'urgence par établissement
#   - Gain potentiel par thème négatif (réseau)
#   - Intensité thème → établissements
#   - Tendance réelle (régression sur notes mensuelles) avec labels
#   - Classement des établissements par gain total
#   - Simulation note cible (après correction top 3 problèmes)
# =============================================================

import os
import copy
import json
import re
import time as _time
import threading
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import difflib
from collections import defaultdict

import datetime

import hashlib
import re

def make_avis_id(row) -> str:
    """ID stable basé sur le contenu + établissement + date."""
    # Utiliser une partie du texte (les 200 premiers caractères) pour limiter la taille
    raw = f"{row['adresse']}|{row['date']}|{str(row['text'])[:200]}"
    return hashlib.md5(raw.encode('utf-8')).hexdigest()[:16]

def get_client_dir(output_dir: str, client_key: str) -> str:
    """Retourne le chemin du dossier pour un client/secteur donné."""
    path = os.path.join(output_dir, "clients", client_key)
    os.makedirs(path, exist_ok=True)
    return path

def load_existing_analyses(client_dir: str):
    """Charge les données existantes (raw et absa) et retourne (df_absa_existing, already_seen)."""
    path_absa = os.path.join(client_dir, "avis_analyses.parquet")
    path_raw  = os.path.join(client_dir, "avis_raw.parquet")
    
    df_absa_existing = pd.read_parquet(path_absa) if os.path.exists(path_absa) else pd.DataFrame()
    df_raw_existing  = pd.read_parquet(path_raw)  if os.path.exists(path_raw)  else pd.DataFrame()
    
    already_seen = set(df_raw_existing["avis_id"].tolist()) if not df_raw_existing.empty else set()
    return df_absa_existing, already_seen

def save_incremental(client_dir: str, df_new_raw: pd.DataFrame, df_new_absa: pd.DataFrame):
    """Append les nouveaux résultats aux fichiers cumulés."""
    for filename, df_new in [
        ("avis_raw.parquet",      df_new_raw),
        ("avis_analyses.parquet", df_new_absa),
    ]:
        path = os.path.join(client_dir, filename)
        if os.path.exists(path):
            df_existing = pd.read_parquet(path)
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df_combined = df_new
        df_combined.to_parquet(path, index=False)

# Pour les régressions (tendance)
from sklearn.linear_model import LinearRegression

# ── Imports lourds différés ───────────────────────────────────────────────
def _lazy_imports():
    """Importe les librairies lourdes. Appelé une seule fois avant run_pipeline."""
    global torch, OpenAI, SentenceTransformer, BERTopic
    global KeyBERTInspired, MaximalMarginalRelevance, UMAP, HDBSCAN
    import torch as _torch;                              torch = _torch
    from openai import OpenAI as _OAI;                  OpenAI = _OAI
    from sentence_transformers import SentenceTransformer as _ST; SentenceTransformer = _ST
    from bertopic import BERTopic as _BT;               BERTopic = _BT
    from bertopic.representation import KeyBERTInspired as _KB, MaximalMarginalRelevance as _MMR
    KeyBERTInspired = _KB;  MaximalMarginalRelevance = _MMR
    from umap import UMAP as _UMAP;                     UMAP = _UMAP
    from hdbscan import HDBSCAN as _HDB;                HDBSCAN = _HDB

# Placeholders
torch = None
OpenAI = None
SentenceTransformer = None
BERTopic = None
KeyBERTInspired = None
MaximalMarginalRelevance = None
UMAP = None
HDBSCAN = None

# Mots vides
_STOPWORDS_DEDUP = {
    "le","la","les","un","une","des","du","de","et","est","en","au","aux",
    "que","qui","il","elle","on","ce","sa","son","ses","par","pour","sur",
    "dans","avec","très","plus","mais","ou","si","ne","pas","bien","tout",
    "tous","même","aussi","comme","car","y","leur","leurs","ça","cette",
    "cet","ces","the","is","and","it","of","to","in","a","an","very","good",
    "great","belle","beau","bel","bons","bon","bonne","vraiment","super",
}

def _generate_sentiment_description(client, subtheme_label, examples, sentiment, max_words=10):
    if not examples:
        return None
    samples = [ex[:150].replace('\n', ' ') for ex in examples[:2]]
    examples_text = "\n".join(f"- {s}" for s in samples)
    if sentiment == "positif":
        instruction = (
            "Rédige une seule phrase courte (max 10 mots) en français, FACTUELLE, "
            "décrivant ce que les clients apprécient — sans porter de jugement. "
            "Modèle : 'Les clients mentionnent [point positif].' ou 'Plusieurs clients apprécient [aspect].'"
            "\nINTERDIT (opinion) : 'Le service est excellent.' "
            "\nCORRECT (fait rapporté) : 'Les clients mentionnent un service rapide et aimable.'")
    elif sentiment == "negatif":
        instruction = (
            "Rédige une seule phrase courte (max 10 mots) en français, FACTUELLE, "
            "rapportant ce que les clients critiquent — SANS émettre de jugement sur l'établissement. "
            "\nINTERDIT (jugement) : 'Le service est défaillant.' ou 'Le rapport qualité-prix est mauvais.' "
            "\nCORRECT (fait rapporté) : 'Des clients signalent un mauvais service.' "
            "ou 'Plusieurs clients mentionnent des erreurs de commande récurrentes.' "
            "\nRègle : commence par 'Des clients', 'Plusieurs clients' ou 'Certains clients' — jamais par 'Le service' ou 'Le produit'."
        )
    else:
        instruction = (
            "Rédige une seule phrase courte (max 10 mots) en français, FACTUELLE et NEUTRE, "
            "décrivant les avis partagés sans prendre position. "
            "\nEx : 'Les avis sont partagés sur ce point.' "
            "ou 'Certains clients apprécient, d'autres critiquent cet aspect.'"
        )
    prompt = f"""Tu es un expert en analyse client. Le sous-thème "{subtheme_label}" reçoit des avis majoritairement {sentiment}.

Exemples d'avis :
{examples_text}

{instruction}
Retourne UNIQUEMENT la phrase, sans guillemets, sans préambule."""
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            max_tokens=90,
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.strip('"').strip("'")
        if len(raw) > 100:
            raw = raw[:97] + "..."
        return raw
    except Exception:
        return None

def _mots_cles(text: str) -> set:
    mots = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return {m for m in mots if m not in _STOPWORDS_DEDUP and len(m) > 2}

def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

def deduplicate_descriptions(descriptions, seq_threshold=0.72, jaccard_threshold=0.30):
    if not descriptions:
        return []
    descs = sorted(set(descriptions), key=len, reverse=True)
    unique      = []
    unique_kws  = []
    for desc in descs:
        kws = _mots_cles(desc)
        doublon = False
        for i, kept in enumerate(unique):
            if difflib.SequenceMatcher(None, desc.lower(), kept.lower()).ratio() > seq_threshold:
                doublon = True
                break
            if kws and unique_kws[i] and _jaccard(kws, unique_kws[i]) > jaccard_threshold:
                doublon = True
                break
        if not doublon:
            unique.append(desc)
            unique_kws.append(kws)
    return unique

def normalize_descriptions_in_df(df_absa: pd.DataFrame,
                                  seq_threshold: float = 0.72,
                                  jaccard_threshold: float = 0.30) -> pd.DataFrame:
    if "description_courte" not in df_absa.columns:
        return df_absa
    df_absa = df_absa.copy()
    group_cols = (
        ["subtheme_key", "sentiment"]
        if "sentiment" in df_absa.columns
        else ["subtheme_key"]
    )
    for group_key, grp_idx in df_absa.groupby(group_cols).groups.items():
        raw_descs   = df_absa.loc[grp_idx, "description_courte"].tolist()
        unique_descs = [d for d in dict.fromkeys(raw_descs) if d]
        if len(unique_descs) <= 1:
            continue
        sorted_descs  = sorted(unique_descs, key=len, reverse=True)
        canonical_map = {}
        clusters      = []
        for desc in sorted_descs:
            kws      = _mots_cles(desc)
            assigned = False
            for rep, rep_kws in clusters:
                seq_ratio = difflib.SequenceMatcher(None, desc.lower(), rep.lower()).ratio()
                jac = _jaccard(kws, rep_kws) if kws and rep_kws else 0.0
                if seq_ratio > seq_threshold or jac > jaccard_threshold:
                    canonical_map[desc] = rep
                    assigned = True
                    break
            if not assigned:
                clusters.append((desc, kws))
                canonical_map[desc] = desc
        df_absa.loc[grp_idx, "description_courte"] = (
            df_absa.loc[grp_idx, "description_courte"]
            .map(lambda d: canonical_map.get(d, d))
        )
    return df_absa

# =============================================================
# 0. CONFIGURATION
# =============================================================
SECTEUR         = "pizzeria"
MAX_AVIS        = 100
OUTPUT_DIR      = "."
DATE_MIN        = None
FORCE_CPU = False
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
NLI_MODEL       = "joeddav/xlm-roberta-large-xnli"
EMOTION_MODEL   = "j-hartmann/emotion-english-distilroberta-base"
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
LLM_MODEL        = "deepseek-chat"
LLM_BASE_URL     = "https://api.deepseek.com/v1"
MIN_PHRASE_LENGTH = 8
RANDOM_SEED = 42
DEEPSEEK_MAX_WORKERS   = 8
DEEPSEEK_SUBMIT_DELAY  = 0.05
BERTOPIC_MAX_DOCS      = 5_000

# =============================================================
# GPU / CPU SETUP
# =============================================================
def setup_device() -> tuple:
    cuda_present = torch.cuda.is_available()
    if FORCE_CPU:
        print("⚠️  FORCE_CPU=True — GPU ignoré, CPU utilisé")
        if cuda_present:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"   (GPU disponible mais désactivé : {gpu_name}, {vram_gb:.1f} GB VRAM)")
        torch.manual_seed(RANDOM_SEED)
        return "cpu", -1, False
    if cuda_present:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✅ GPU détecté : {gpu_name} ({vram_gb:.1f} GB VRAM)")
        torch.manual_seed(RANDOM_SEED)
        torch.cuda.manual_seed_all(RANDOM_SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
        return "cuda", 0, True
    print("⚠️  Pas de GPU CUDA → CPU utilisé")
    torch.manual_seed(RANDOM_SEED)
    return "cpu", -1, False

DEVICE_STR, DEVICE_INT, GPU_AVAILABLE = "cpu", -1, False
NLI_BATCH_SIZE       = 8
EMOTION_BATCH_SIZE   = 16
EMBEDDING_BATCH_SIZE = 32

# =============================================================
# 1. TAXONOMIE
# =============================================================
BASE_TAXONOMIE = {
    "Service": [
        "service_rapide", "qualite_du_service", "professionnalisme",
        "accueil_client", "disponibilite", "respect_des_delais",
        "livraison", "conseil_client", "transparence_prix",
        "services_additionnels", "proprete",
    ],
    "Communication / Suivi": [
        "communication_claire", "suivi_client", "explications_insuffisantes",
        "retour_tardif", "erreur_identification", "communication_difficile",
    ],
    "Produit / Qualité": [
        "qualite_produit", "defaut_produit", "garantie",
        "rapport_qualite_prix", "probleme_execution",
    ],
}

SECTOR_EXTENSIONS = {
    "boulangerie": {
        "Service": [
            "respect_horaires", "gestion_affluence", "service_en_salle",
            "ambiance_salle", "stationnement", "programme_fidelite"
        ],
        "Communication / Suivi": ["erreur_commande"],
        "Produit / Qualité": [
            "fraicheur", "cuisson", "variete_gamme", "gout",
            "qualite_ingredients", "taille_portion", "boissons",
            "qualite_cafe", "options_alimentaires", "presentation_assiette",
            "texture_pate", "desserts", "qualite_sandwichs"
        ],
    },
    "pizzeria": {
        "Service": [
            "temperature_livraison", "delai_livraison_annonce", "courtoisie_livreur",
            "frais_livraison", "suivi_livraison", "emballage_commande",
            "retrait_commande", "commande_en_ligne", "facilite_commande", 
            "service_en_ligne_plateforme", "joignabilite_telephone", "gestion_reclamation", 
            "exactitude_commande", "temps_attente", "temps_preparation", 
            "gestion_affluence", "ambiance_salle", "programme_fidelite", 
            "respect_horaires", 
        ],
        "Produit / Qualité": [
            "cuisson_pate", "cuisson_garniture", "epaisseur_pate", "texture_pate", 
            "croute", "sauce", "quantite_garniture", "equilibre_garniture",
            "fromage", "fraicheur_ingredients", "gras_huile", "temperature_pizza",
            "taille_portion", "rapport_quantite_prix", "variete_menu", "originalite_recettes",
            "constance_qualite", "presentation_pizza", "options_alimentaires", "qualite_accompagnements",
            "boissons", "desserts", "cuisson_frites", "sauce_poutine",
        ],
    },
    "restauration": {
        "Service":           ["service_en_salle"],
        "Produit / Qualité": ["presentation_assiette", "saveur", "carte", "erreur_commande"],
    },
    "assainissement": {
        "Produit / Qualité": ["efficacite_traitement", "respect_normes"],
    },
    "automobile": {
        "Service": [
            "service_apres_vente",
            "vehicule_courtoisie",
            "gestion_assurances",
            "service_navette",
            "flexibilite_rdv"
        ],
        "Produit / Qualité": [
            "qualite_reparation",
            "diagnostic_precision",
            "qualite_pieces",
            "proprete_vehicule_rendu",
            "garantie_a_vie",
            "calibrage_camera"
        ],
        "Communication / Suivi": [
            "reponse_avis_client",
            "rappel_rendez_vous"
        ]
    },
    "detailing": {
        "Produit / Qualité": ["finition", "produits_utilises"],
    },
    "physiotherapie": {
        "Produit / Qualité": ["competence_therapeute", "plan_traitement", "equipement_clinique"],
    },
    "medical": {
        "Service":           ["temps_attente_salle", "suivi_patient"],
        "Produit / Qualité": ["competence_therapeute", "efficacite_traitement", "hygiene", "equipement_clinique"],
    },
    "telephonie": {
        "Service":           ["service_apres_vente", "gestion_stock"],
        "Produit / Qualité": ["couverture_reseau", "compatibilite"],
    },
    "literie": {
        "Produit / Qualité": ["confort", "materiaux", "durabilite"],
    },
    "batteries": {
        "Produit / Qualité": ["compatibilite", "durabilite", "capacite_performance"],
    },
    "location_engins": {
        "Service":           ["etat_materiel"],
        "Produit / Qualité": ["tarifs_location", "documentation_securite"],
    },
    "paysagement": {
        "Service": [
            "gestion_reclamation", "respect_contrat", "facilite_annulation",
            "proprete_chantier", "joignabilite_telephone", "bilinguisme", 
            "respect_horaires",
        ],
        "Produit / Qualité": [
            "efficacite_traitement", "qualite_travaux", "sante_pelouse",
            "controle_mauvaises_herbes", "qualite_engrais", "aeration_terrain",
            "uniformite_traitement", "respect_dosage",
        ],
        "Communication / Suivi": [
            "reclamation_non_respectee", "facturation_automatique", "absence_de_suivi",
            "autorisation_prealable", "information_produit",
        ]
    },
    "extermination": {
        "Service": [
            "joignabilite_telephone", "gestion_reclamation",
        ],
        "Produit / Qualité": [
            "efficacite_traitement", "duree_efficacite", "securite_produits",
            "garantie_service",
        ],
        "Communication / Suivi": [
            "absence_de_suivi", "facturation_automatique",
        ]
    },
    "architecture": {
        "Produit / Qualité": [
            "creativite_architecturale", "qualite_finitions",
            "respect_budget", "conformite_permis",
        ],
    },
    "animalerie": {
        "Service": [
            "conseil_animalier", "proprete_magasin", "disponibilite_produits", "toilettage",
            "programme_fidelite", "stationnement", "bilinguisme", "agencement_magasin",
            "echantillons", "ambiance_magasin", "respect_horaires", "commandes_speciales",
            "politique_retour",
        ],
        "Produit / Qualité": [
            "qualite_nourriture", "sante_animaux", "variete_accessoires",
            "rapport_qualite_prix", "produits_locaux",
        ],
    },
    "ecole_conduite": {
        "Service": [
            "qualite_instructeur", "disponibilite_cours", "service_client",
            "gestion_annulation", "delai_obtention_permis", "ponctualite_rdv",
        ],
        "Produit / Qualité": [
            "prix_abordable", "frais_caches", "materiel_vehicule",
        ],
        "Communication / Suivi": [
            "suivi_administratif", "communication_claire",
        ]
    },
}

SUBTHEME_LABELS = {
    "service_rapide": "Service rapide",
    "qualite_du_service": "Qualité du service",
    "professionnalisme": "Professionnalisme",
    "accueil_client": "Accueil client",
    "disponibilite": "Disponibilité",
    "respect_des_delais": "Respect des délais",
    "livraison": "Livraison",
    "conseil_client": "Conseil client",
    "transparence_prix": "Transparence des prix",
    "services_additionnels": "Services additionnels",
    "proprete": "Propreté",
    "respect_horaires": "Respect des horaires d'ouverture",
    "gestion_affluence": "Gestion de l'affluence",
    "service_en_salle": "Service en salle",
    "ambiance_salle": "Ambiance / atmosphère",
    "stationnement": "Stationnement",
    "programme_fidelite": "Programme de fidélité",
    "temperature_livraison": "Température à la livraison",
    "temps_attente": "Temps d'attente",
    "retrait_commande": "Retrait de commande",
    "commande_en_ligne": "Commande en ligne",
    "joignabilite_telephone": "Joignabilité par téléphone",
    "gestion_reclamation": "Gestion des réclamations",
    "frais_livraison": "Frais de livraison",
    "exactitude_commande": "Exactitude de la commande",
    "delai_livraison_annonce": "Respect du délai annoncé",
    "suivi_livraison": "Suivi de la livraison",
    "service_en_ligne_plateforme": "Service via plateforme (Uber Eats, etc.)",
    "courtoisie_livreur": "Courtoisie du livreur",
    "emballage_commande": "Qualité de l'emballage",
    "facilite_commande": "Facilité de commande",
    "temps_preparation": "Temps de préparation",
    "service_apres_vente": "Service après-vente",
    "vehicule_courtoisie": "Véhicule de courtoisie",
    "gestion_assurances": "Gestion des assurances",
    "service_navette": "Service de navette / raccompagnement",
    "flexibilite_rdv": "Flexibilité des rendez-vous",
    "toilettage": "Service de toilettage",
    "bilinguisme": "Bilinguisme",
    "agencement_magasin": "Agencement / ambiance du magasin",
    "echantillons": "Échantillons gratuits",
    "ambiance_magasin": "Ambiance générale",
    "commandes_speciales": "Commandes spéciales / sur mesure",
    "politique_retour": "Politique de retour / échange",
    "conseil_animalier": "Conseil animalier",
    "proprete_magasin": "Propreté du magasin",
    "disponibilite_produits": "Disponibilité des produits",
    "qualite_instructeur": "Qualité de l'instructeur",
    "disponibilite_cours": "Disponibilité des cours",
    "service_client": "Service à la clientèle",
    "gestion_annulation": "Gestion des annulations",
    "delai_obtention_permis": "Délai d'obtention du permis",
    "ponctualite_rdv": "Ponctualité des rendez-vous",
    "rappel_rendez_vous": "Rappel de rendez-vous",
    "reponse_avis_client": "Réponse aux avis clients",
    "communication_claire": "Communication claire",
    "suivi_client": "Suivi client",
    "explications_insuffisantes": "Explications insuffisantes",
    "retour_tardif": "Retour tardif",
    "erreur_identification": "Erreur d'identification",
    "communication_difficile": "Communication difficile",
    "erreur_commande": "Erreur de commande",
    "qualite_produit": "Qualité produit",
    "defaut_produit": "Défaut produit",
    "garantie": "Garantie",
    "rapport_qualite_prix": "Rapport qualité-prix",
    "probleme_execution": "Problème d'exécution",
    "fraicheur": "Fraîcheur",
    "cuisson": "Cuisson",
    "variete_gamme": "Variété de la gamme",
    "gout": "Goût",
    "qualite_ingredients": "Qualité des ingrédients",
    "taille_portion": "Taille de la portion",
    "boissons": "Boissons",
    "qualite_cafe": "Qualité du café",
    "options_alimentaires": "Options alimentaires (vegan, halal, etc.)",
    "presentation_assiette": "Présentation de l'assiette",
    "texture_pate": "Texture de la pâte",
    "desserts": "Desserts",
    "qualite_sandwichs": "Qualité des sandwichs",
    "saveur": "Saveur",
    "carte": "Carte",
    "cuisson_pate": "Cuisson de la pâte",
    "garniture": "Garniture",
    "ingredients": "Ingrédients",
    "sauce": "Sauce",
    "qualite_reparation": "Qualité de la réparation",
    "diagnostic_precision": "Précision du diagnostic",
    "qualite_pieces": "Qualité des pièces",
    "proprete_vehicule_rendu": "Propreté du véhicule rendu",
    "garantie_a_vie": "Garantie à vie (réparations gratuites)",
    "calibrage_camera": "Calibrage des caméras / ADAS",
    "temps_attente_salle": "Temps d'attente",
    "suivi_patient": "Suivi patient",
    "competence_therapeute": "Compétence du thérapeute",
    "efficacite_traitement": "Efficacité du traitement",
    "hygiene": "Hygiène",
    "equipement_clinique": "Équipement clinique",
    "finition": "Finition",
    "produits_utilises": "Produits utilisés",
    "plan_traitement": "Plan de traitement",
    "gestion_stock": "Gestion des stocks",
    "couverture_reseau": "Couverture réseau",
    "compatibilite": "Compatibilité",
    "confort": "Confort",
    "materiaux": "Matériaux",
    "durabilite": "Durabilité",
    "capacite_performance": "Capacité et performance",
    "etat_materiel": "État du matériel",
    "tarifs_location": "Tarifs de location",
    "documentation_securite": "Documentation sécurité",
    "creativite_architecturale": "Créativité architecturale",
    "qualite_finitions": "Qualité des finitions",
    "conformite_permis": "Conformité des permis",
    "respect_normes": "Respect des normes",
    "qualite_nourriture": "Qualité de la nourriture",
    "sante_animaux": "Santé des animaux",
    "variete_accessoires": "Variété des accessoires",
    "produits_locaux": "Produits locaux (Québec/Canada)",
    "prix_abordable": "Prix abordable",
    "frais_caches": "Frais cachés",
    "materiel_vehicule": "État du véhicule",
    "suivi_administratif": "Suivi administratif",
    "variete_menu": "Variété du menu",
    "qualite_pizza": "Qualité de la pizza",
    "cuisson_garniture": "Cuisson de la garniture",
    "quantite_garniture": "Quantité de garniture",
    "fromage": "Fromage",
    "temperature_pizza": "Température de la pizza",
    "epaisseur_pate": "Épaisseur de la pâte",
    "croute": "Qualité de la croûte",
    "equilibre_garniture": "Équilibre des garnitures",
    "fraicheur_ingredients": "Fraîcheur des ingrédients",
    "gras_huile": "Excès de gras / huile",
    "rapport_quantite_prix": "Rapport quantité-prix",
    "originalite_recettes": "Originalité des recettes",
    "constance_qualite": "Constance de la qualité",
    "presentation_pizza": "Présentation de la pizza",
    "pizza_froide": "Pizza froide",
    "pizza_brulee": "Pizza brûlée",
    "pizza_seche": "Pizza sèche",
    "qualite_accompagnements": "Qualité des accompagnements",
    "cuisson_frites": "Cuisson des frites",
    "sauce_poutine": "Sauce de la poutine",
    "quantite_fromage": "Quantité de fromage",
    "proprete_chantier": "Propreté du chantier",
    "qualite_travaux": "Qualité des travaux",
    "creativite_paysagere": "Créativité paysagère",
    "respect_budget": "Respect du budget",
    "respect_plantations": "Respect des plantations",
    "respect_contrat": "Respect du contrat",
    "facilite_annulation": "Facilité d'annulation",
    "sante_pelouse": "Santé de la pelouse",
    "controle_mauvaises_herbes": "Contrôle des mauvaises herbes",
    "reclamation_non_respectee": "Réclamation non respectée",
    "facturation_automatique": "Facturation automatique",
    "uniformite_traitement": "Uniformité du traitement",
    "aeration_terrain": "Aération du terrain",
    "respect_dosage": "Respect du dosage",
    "absence_de_suivi": "Absence de suivi",
    "autorisation_prealable": "Autorisation préalable",
    "information_produit": "Information sur le produit",
    "duree_efficacite": "Durée d'efficacité",
    "securite_produits": "Sécurité des produits",
    "garantie_service": "Garantie du service",
}

def _subtheme_label(key: str) -> str:
    if key in SUBTHEME_LABELS:
        return SUBTHEME_LABELS[key]
    return key.replace("_", " ").capitalize()

SUBTHEME_DESCRIPTIONS = {
    "service_rapide": (
        "The service was fast, quick, efficient, or conversely slow, long wait, "
        "took too long / Le service était rapide, efficace ou au contraire lent, longue attente"
    ),
    "qualite_du_service": (
        "Overall quality of the service received, good or bad experience with staff / "
        "Qualité globale du service reçu, bonne ou mauvaise expérience avec le personnel"
    ),
    "professionnalisme": (
        "Staff professionalism, competence, seriousness, expertise / "
        "Professionnalisme du personnel, compétence, sérieux"
    ),
    "accueil_client": (
        "Welcome, greeting, friendliness of staff, smile, warmth, cold reception / "
        "Accueil, amabilité du personnel, sourire, chaleur, réception froide"
    ),
    "disponibilite": (
        "Availability, open hours, appointment availability, staff accessible / "
        "Disponibilité, horaires d'ouverture, prise de rendez-vous, personnel accessible"
    ),
    "respect_des_delais": (
        "Respecting deadlines, on time, delivery on schedule, or delays, late / "
        "Respect des délais, ponctualité, livraison dans les temps ou en retard"
    ),
    "livraison": (
        "Delivery service experience, punctuality, handling / Expérience de livraison, ponctualité, soin"
    ),
    "conseil_client": (
        "Advice given by staff, recommendations, guidance / Conseils du personnel, recommandations"
    ),
    "transparence_prix": (
        "Price clarity, no hidden fees, clear billing / Clarté des prix, pas de frais cachés"
    ),
    "services_additionnels": (
        "Extra services offered (e.g., loyalty card, gift wrapping) / Services supplémentaires"
    ),
    "proprete": (
        "Cleanliness of the establishment, tables, floor, restrooms / Propreté du lieu"
    ),
    "communication_claire": (
        "Clear communication, accurate information / Communication claire, informations précises"
    ),
    "suivi_client": (
        "Customer follow-up, after-sales service / Suivi client, service après-vente"
    ),
    "explications_insuffisantes": (
        "Lack of clear explanations, vague answers / Explications insuffisantes, réponses vagues"
    ),
    "retour_tardif": (
        "Late response, delayed follow-up / Réponse tardive, suivi différé"
    ),
    "erreur_identification": (
        "Wrong identification of customer or issue / Erreur d'identification du client ou du problème"
    ),
    "communication_difficile": (
        "Hard to reach, language barrier, unresponsive / Communication difficile, barrière linguistique"
    ),
    "qualite_produit": (
        "Overall product quality / Qualité générale du produit"
    ),
    "defaut_produit": (
        "Product defect, missing parts, damage / Défaut produit, pièce manquante, endommagement"
    ),
    "garantie": (
        "Warranty coverage, claim process / Garantie, processus de réclamation"
    ),
    "rapport_qualite_prix": (
        "Value for money, price vs quality / Rapport qualité-prix"
    ),
    "probleme_execution": (
        "Execution problem, service not delivered as promised / Problème d'exécution"
    ),
    "fraicheur": (
        "Freshness of products (bread, pastries, sandwiches) / Fraîcheur des produits"
    ),
    "cuisson": (
        "Baking quality: well-cooked, not burned, proper texture / Qualité de cuisson"
    ),
    "variete_gamme": (
        "Range of products offered, diversity of choice / Variété de la gamme de produits"
    ),
    "gout": (
        "Taste of food and drinks, flavor quality / Goût des aliments et boissons"
    ),
    "qualite_ingredients": (
        "Quality of ingredients used / Qualité des ingrédients utilisés"
    ),
    "taille_portion": (
        "Portion size, adequacy for the price / Taille de la portion, adéquation avec le prix"
    ),
    "boissons": (
        "Drink selection and quality (coffee, tea, juices) / Choix et qualité des boissons"
    ),
    "qualite_cafe": (
        "Coffee quality: taste, strength, temperature, preparation / Qualité du café : goût, force, température, préparation"
    ),
    "options_alimentaires": (
        "Dietary options (vegan, gluten-free, halal, vegetarian) / Options alimentaires"
    ),
    "presentation_assiette": (
        "Visual presentation of the dish / Présentation de l'assiette"
    ),
    "texture_pate": (
        "Texture of dough or pastry (flaky, soft, crunchy) / Texture de la pâte"
    ),
    "desserts": (
        "Dessert selection and quality / Choix et qualité des desserts"
    ),
    "qualite_sandwichs": (
        "Quality of sandwiches: bread freshness, filling, taste, portion / Qualité des sandwichs"
    ),
    "service_en_salle": (
        "In-store dining service: table service, order taking, responsiveness / Service en salle"
    ),
    "respect_horaires": (
        "Respecting opening hours, not closing early / Respect des horaires d'ouverture"
    ),
    "gestion_affluence": (
        "Handling of rush periods, lines, peak-hour organization / Gestion de l'affluence"
    ),
    "ambiance_salle": (
        "Ambiance of the dining room, noise level, decor, comfort / Ambiance de la salle"
    ),
    "stationnement": (
        "Parking availability, ease of parking / Stationnement disponible, facilité"
    ),
    "programme_fidelite": (
        "Loyalty program, points, rewards / Programme de fidélité"
    ),
    "erreur_commande": (
        "Wrong order, missing items, incorrect product / Erreur de commande"
    ),
    "temperature_livraison": (
        "Food temperature upon delivery / Température à la livraison"
    ),
    "temps_attente": (
        "Waiting time for service or delivery / Temps d'attente"
    ),
    "retrait_commande": (
        "Pick-up experience, order readiness / Expérience de retrait de commande"
    ),
    "commande_en_ligne": (
        "Online ordering process usability / Processus de commande en ligne"
    ),
    "joignabilite_telephone": (
        "Ease of reaching by phone / Facilité à joindre par téléphone"
    ),
    "gestion_reclamation": (
        "Handling of complaints, resolution, compensation / Gestion des réclamations"
    ),
    "frais_livraison": (
        "Delivery fees, hidden costs / Frais de livraison"
    ),
    "exactitude_commande": (
        "Order accuracy (items, quantities) / Exactitude de la commande"
    ),
    "delai_livraison_annonce": (
        "Respect of promised delivery time / Respect du délai annoncé"
    ),
    "suivi_livraison": (
        "Order tracking updates / Suivi de la livraison"
    ),
    "service_en_ligne_plateforme": (
        "Experience via Uber Eats, DoorDash, etc. / Expérience via plateforme"
    ),
    "courtoisie_livreur": (
        "Delivery person's politeness / Courtoisie du livreur"
    ),
    "emballage_commande": (
        "Packaging quality, sturdiness, insulation / Qualité de l'emballage"
    ),
    "facilite_commande": (
        "Ease of placing an order / Facilité de commande"
    ),
    "temps_preparation": (
        "Time to prepare the order / Temps de préparation"
    ),
    "service_apres_vente": (
        "Post-sale support / Service après-vente"
    ),
    "vehicule_courtoisie": (
        "Loaner vehicle provided / Véhicule de courtoisie"
    ),
    "gestion_assurances": (
        "Help with insurance claims / Gestion des assurances"
    ),
    "service_navette": (
        "Shuttle service / Service de navette"
    ),
    "flexibilite_rdv": (
        "Appointment flexibility / Flexibilité des rendez-vous"
    ),
    "toilettage": (
        "Grooming service quality / Qualité du toilettage"
    ),
    "bilinguisme": (
        "Bilingual service / Service bilingue"
    ),
    "agencement_magasin": (
        "Store layout, organization / Agencement du magasin"
    ),
    "echantillons": (
        "Free samples offered / Échantillons gratuits"
    ),
    "ambiance_magasin": (
        "Overall store atmosphere / Ambiance du magasin"
    ),
    "commandes_speciales": (
        "Special orders service / Commandes spéciales"
    ),
    "politique_retour": (
        "Return/exchange policy / Politique de retour"
    ),
    "conseil_animalier": (
        "Pet advice from staff / Conseil animalier"
    ),
    "proprete_magasin": (
        "Store cleanliness / Propreté du magasin"
    ),
    "disponibilite_produits": (
        "Product availability / Disponibilité des produits"
    ),
    "qualite_instructeur": (
        "Instructor competence / Compétence du moniteur"
    ),
    "disponibilite_cours": (
        "Course availability / Disponibilité des cours"
    ),
    "service_client": (
        "Customer service quality / Service à la clientèle"
    ),
    "gestion_annulation": (
        "Cancellation policy handling / Gestion des annulations"
    ),
    "delai_obtention_permis": (
        "Time to get license / Délai d'obtention du permis"
    ),
    "ponctualite_rdv": (
        "Punctuality of appointments / Ponctualité des rendez-vous"
    ),
    "rappel_rendez_vous": (
        "Appointment reminders / Rappel de rendez-vous"
    ),
    "reponse_avis_client": (
        "Response to customer reviews / Réponse aux avis clients"
    ),
    "saveur": (
        "Flavor of the food / Saveur des aliments"
    ),
    "carte": (
        "Menu variety and quality / Carte, variété du menu"
    ),
    "cuisson_pate": (
        "Dough cooking quality / Cuisson de la pâte"
    ),
    "garniture": (
        "Toppings / Garniture"
    ),
    "ingredients": (
        "Ingredient quality / Qualité des ingrédients"
    ),
    "sauce": (
        "Sauce taste and quantity / Sauce"
    ),
    "qualite_reparation": (
        "Repair quality / Qualité de la réparation"
    ),
    "diagnostic_precision": (
        "Diagnosis accuracy / Précision du diagnostic"
    ),
    "qualite_pieces": (
        "Parts quality / Qualité des pièces"
    ),
    "proprete_vehicule_rendu": (
        "Cleanliness of returned vehicle / Propreté du véhicule rendu"
    ),
    "garantie_a_vie": (
        "Lifetime warranty / Garantie à vie"
    ),
    "calibrage_camera": (
        "Camera/ADAS calibration / Calibrage des caméras"
    ),
    "temps_attente_salle": (
        "Waiting time in the clinic / Temps d'attente en salle"
    ),
    "suivi_patient": (
        "Patient follow-up / Suivi patient"
    ),
    "competence_therapeute": (
        "Therapist competence / Compétence du thérapeute"
    ),
    "efficacite_traitement": (
        "Treatment effectiveness / Efficacité du traitement"
    ),
    "hygiene": (
        "Hygiene standards / Hygiène"
    ),
    "equipement_clinique": (
        "Clinical equipment / Équipement clinique"
    ),
    "finition": (
        "Finish quality / Qualité de finition"
    ),
    "produits_utilises": (
        "Products used / Produits utilisés"
    ),
    "plan_traitement": (
        "Treatment plan / Plan de traitement"
    ),
    "gestion_stock": (
        "Stock management / Gestion des stocks"
    ),
    "couverture_reseau": (
        "Network coverage / Couverture réseau"
    ),
    "compatibilite": (
        "Compatibility / Compatibilité"
    ),
    "confort": (
        "Comfort / Confort"
    ),
    "materiaux": (
        "Materials / Matériaux"
    ),
    "durabilite": (
        "Durability / Durabilité"
    ),
    "capacite_performance": (
        "Capacity and performance / Capacité et performance"
    ),
    "etat_materiel": (
        "Equipment condition / État du matériel"
    ),
    "tarifs_location": (
        "Rental prices / Tarifs de location"
    ),
    "documentation_securite": (
        "Safety documentation / Documentation sécurité"
    ),
    "creativite_architecturale": (
        "Architectural creativity / Créativité architecturale"
    ),
    "qualite_finitions": (
        "Finish quality / Qualité des finitions"
    ),
    "conformite_permis": (
        "Permit compliance / Conformité des permis"
    ),
    "respect_normes": (
        "Standards compliance / Respect des normes"
    ),
    "qualite_nourriture": (
        "Food quality / Qualité de la nourriture"
    ),
    "sante_animaux": (
        "Animal health / Santé des animaux"
    ),
    "variete_accessoires": (
        "Accessories variety / Variété des accessoires"
    ),
    "produits_locaux": (
        "Local products / Produits locaux"
    ),
    "prix_abordable": (
        "Reasonable pricing / Prix abordable"
    ),
    "frais_caches": (
        "Hidden fees / Frais cachés"
    ),
    "materiel_vehicule": (
        "Vehicle condition / État du véhicule"
    ),
    "suivi_administratif": (
        "Administrative follow-up / Suivi administratif"
    ),
    "variete_menu": (
        "Menu variety / Variété du menu"
    ),
    "qualite_pizza": (
        "Overall pizza quality / Qualité de la pizza"
    ),
    "cuisson_garniture": (
        "Topping cooking / Cuisson de la garniture"
    ),
    "quantite_garniture": (
        "Topping quantity / Quantité de garniture"
    ),
    "fromage": (
        "Cheese amount and quality / Fromage"
    ),
    "temperature_pizza": (
        "Pizza temperature / Température de la pizza"
    ),
    "epaisseur_pate": (
        "Dough thickness / Épaisseur de la pâte"
    ),
    "croute": (
        "Crust quality / Qualité de la croûte"
    ),
    "equilibre_garniture": (
        "Topping balance / Équilibre des garnitures"
    ),
    "fraicheur_ingredients": (
        "Ingredient freshness / Fraîcheur des ingrédients"
    ),
    "gras_huile": (
        "Excess oil/grease / Excès de gras/huile"
    ),
    "rapport_quantite_prix": (
        "Quantity vs price / Rapport quantité-prix"
    ),
    "originalite_recettes": (
        "Recipe originality / Originalité des recettes"
    ),
    "constance_qualite": (
        "Quality consistency / Constance de la qualité"
    ),
    "presentation_pizza": (
        "Pizza presentation / Présentation de la pizza"
    ),
    "pizza_froide": (
        "Cold pizza / Pizza froide"
    ),
    "pizza_brulee": (
        "Burnt pizza / Pizza brûlée"
    ),
    "pizza_seche": (
        "Dry pizza / Pizza sèche"
    ),
    "qualite_accompagnements": (
        "Side dish quality / Qualité des accompagnements"
    ),
    "cuisson_frites": (
        "Fries cooking / Cuisson des frites"
    ),
    "sauce_poutine": (
        "Poutine sauce / Sauce de la poutine"
    ),
    "quantite_fromage": (
        "Cheese quantity / Quantité de fromage"
    ),
    "proprete_chantier": (
        "Worksite cleanliness / Propreté du chantier"
    ),
    "qualite_travaux": (
        "Work quality / Qualité des travaux"
    ),
    "creativite_paysagere": (
        "Landscaping creativity / Créativité paysagère"
    ),
    "respect_budget": (
        "Budget respect / Respect du budget"
    ),
    "respect_plantations": (
        "Planting respect / Respect des plantations"
    ),
    "respect_contrat": (
        "Contract respect / Respect du contrat"
    ),
    "facilite_annulation": (
        "Ease of cancellation / Facilité d'annulation"
    ),
    "sante_pelouse": (
        "Lawn health / Santé de la pelouse"
    ),
    "controle_mauvaises_herbes": (
        "Weed control / Contrôle des mauvaises herbes"
    ),
    "reclamation_non_respectee": (
        "Unfulfilled complaint / Réclamation non respectée"
    ),
    "facturation_automatique": (
        "Automatic billing / Facturation automatique"
    ),
    "uniformite_traitement": "Traitement appliqué sur toute la surface / application partielle, inégale / produit manquant par endroits.",
    "aeration_terrain": "Qualité de l'aération : profondeur, couverture, effet sur le gazon / aération manquante ou bâclée.",
    "absence_de_suivi": "Pas de retour d'appel, de courriel, ou de visite promise / client laissé sans réponse.",
}

def _get_description(subtheme_key: str, subtheme_readable: str) -> str:
    if subtheme_key in SUBTHEME_DESCRIPTIONS:
        return SUBTHEME_DESCRIPTIONS[subtheme_key]
    return f"This review mentions or is about: {subtheme_readable}"

def build_taxonomie(secteur: str) -> dict:
    taxonomie = copy.deepcopy(BASE_TAXONOMIE)
    if secteur in SECTOR_EXTENSIONS:
        for theme, sous_themes in SECTOR_EXTENSIONS[secteur].items():
            if theme not in taxonomie:
                taxonomie[theme] = []
            for st in sous_themes:
                if st not in taxonomie[theme]:
                    taxonomie[theme].append(st)
    return taxonomie

def validate_no_overlap() -> bool:
    base_all = {st for subs in BASE_TAXONOMIE.values() for st in subs}
    errors = []
    for secteur, themes in SECTOR_EXTENSIONS.items():
        for theme, sous_themes in themes.items():
            for st in sous_themes:
                if st in base_all:
                    errors.append(f"  ⚠️  DOUBLON : '{st}' dans SECTOR['{secteur}'] ET BASE")
    if errors:
        print("❌ Chevauchements :"); [print(e) for e in errors]; return False
    print("✅ Taxonomie v2 : aucun chevauchement."); return True

def validate_no_semantic_overlap(secteur: str) -> list:
    """Détecte les sous-thèmes sectoriels qui existent déjà dans la BASE."""
    base_all = {st for subs in BASE_TAXONOMIE.values() for st in subs}
    warnings = []
    if secteur in SECTOR_EXTENSIONS:
        for theme, subs in SECTOR_EXTENSIONS[secteur].items():
            for st in subs:
                if st in base_all:
                    warnings.append(
                        f"⚠️  '{st}' dans SECTOR['{secteur}']['{theme}'] "
                        f"existe déjà dans BASE_TAXONOMIE"
                    )
    return warnings

TAXONOMIE = build_taxonomie(SECTEUR)

# =============================================================
# CHARGEMENT
# =============================================================
def _parse_french_date(date_val) -> "pd.Timestamp":
    if date_val is None:
        return pd.NaT
    if isinstance(date_val, (pd.Timestamp,)):
        return date_val
    try:
        import datetime
        if isinstance(date_val, datetime.datetime):
            return pd.Timestamp(date_val)
    except Exception:
        pass
    try:
        if pd.isna(date_val):
            return pd.NaT
    except Exception:
        pass
    s = str(date_val).strip()
    if not s or s.lower() in ("nat", "nan", "none", ""):
        return pd.NaT
    FR_MONTHS = {
        "janv.": "01", "janv":  "01", "janvier":   "01",
        "févr.": "02", "févr":  "02", "février":   "02",
        "fév.":  "02", "fév":   "02",
        "mars":  "03",
        "avr.":  "04", "avr":   "04", "avril":     "04",
        "mai":   "05",
        "juin":  "06",
        "juil.": "07", "juil":  "07", "juillet":   "07",
        "août":  "08", "aout":  "08",
        "sept.": "09", "sept":  "09", "septembre": "09",
        "oct.":  "10", "oct":   "10", "octobre":   "10",
        "nov.":  "11", "nov":   "11", "novembre":  "11",
        "déc.":  "12", "déc":   "12", "décembre":  "12",
        "dec.":  "12", "dec":   "12",
    }
    for fr, num in FR_MONTHS.items():
        if fr.lower() in s.lower():
            s = re.sub(re.escape(fr), num, s, flags=re.IGNORECASE)
            break
    try:
        if re.match(r'^\d{4}-\d{2}-\d{2}', s):
            return pd.to_datetime(s)
        return pd.to_datetime(s, dayfirst=True)
    except Exception:
        return pd.NaT

def load_data(filepath: str, max_avis: int = MAX_AVIS, date_min: str = None, date_max: str = None) -> pd.DataFrame:
    if filepath.lower().endswith('.csv'):
        df = pd.read_csv(filepath, encoding='utf-8-sig', low_memory=False)
    else:
        df = pd.read_excel(filepath, sheet_name=0)

    nb_avis_brut = len(df)
    n_suspect_exclus  = 0
    raisons_suspects  = []
    n_texte_vide      = 0
    n_nat             = 0
    n_hors_plage      = 0

    col_candidates = {
        "date":          ["date", "Date", "createdAt", "created_at", "creation_date"],
        "rating":        ["note", "Note", "rating", "Rating", "étoiles", "Étoiles", "stars", "Stars", "Note (★)"],
        "text":          ["commentaire", "Commentaire", "content", "Content", "text", "Text", "avis"],
        "etablissement": ["Établissement", "établissement", "locationName", "location", "branch", "succursale"],
        "rue":           ["Adresse", "address", "street", "locationAddress"],
        "ville":         ["Ville", "city", "locationCity", "locationZip"],
        "flag":          ["Flag", "flag", "status", "Statut"],
    }
    col_mapping = {}
    for target, candidates in col_candidates.items():
        for col in df.columns:
            if col in candidates:
                col_mapping[target] = col
                break
        else:
            col_mapping[target] = None

    if col_mapping["etablissement"] is not None:
        print(f"📌 Détection : adresse depuis '{col_mapping['etablissement']}'")
        df["adresse"] = df[col_mapping["etablissement"]].astype(str).fillna("")
        df["adresse"] = df["adresse"].replace("", "Adresse inconnue")
    else:
        colonnes_adresse = ["locationName", "locationAddress", "locationCity", "locationZip"]
        colonnes_presentes = [c for c in colonnes_adresse if c in df.columns]
        if len(colonnes_presentes) >= 2:
            df[colonnes_presentes] = df[colonnes_presentes].fillna("")
            df["adresse"] = df[colonnes_presentes].apply(
                lambda row: ", ".join([str(x).strip() for x in row if str(x).strip() != ""]), axis=1
            )
            df["adresse"] = df["adresse"].replace("", pd.NA)
            print(f"📍 Adresse construite à partir de : {', '.join(colonnes_presentes)}")
        else:
            raise ValueError("Impossible de construire une adresse : aucune colonne d'établissement ou d'adresse.")

    if col_mapping["etablissement"]:
        df.rename(columns={col_mapping["etablissement"]: "etablissement_nom"}, inplace=True)
    else:
        df["etablissement_nom"] = ""
    if col_mapping["rue"]:
        df.rename(columns={col_mapping["rue"]: "adresse_rue"}, inplace=True)
    else:
        df["adresse_rue"] = ""
    if col_mapping["ville"]:
        df.rename(columns={col_mapping["ville"]: "ville"}, inplace=True)
    else:
        df["ville"] = ""

    df["adresse"] = df["etablissement_nom"] + ", " + df["adresse_rue"] + ", " + df["ville"]
    df["adresse"] = df["adresse"].str.replace(r",\s*,", ",", regex=True).str.strip(", ")

    if col_mapping["date"]:
        df.rename(columns={col_mapping["date"]: "date"}, inplace=True)
    if col_mapping["rating"]:
        df.rename(columns={col_mapping["rating"]: "rating"}, inplace=True)
    if col_mapping["text"]:
        df.rename(columns={col_mapping["text"]: "text"}, inplace=True)

    flag_col = col_mapping["flag"]
    if flag_col:
        suspect_flags = ["SUSPECT MULTI-LOC", "TEST", "DOUBLON"]
        mask_suspect = ~df[flag_col].isin(suspect_flags) | df[flag_col].isna()
        n_suspect_exclus = int((~mask_suspect).sum())
        if n_suspect_exclus > 0:
            flags_trouves = df.loc[~mask_suspect, flag_col].value_counts().to_dict()
            raisons_suspects = [f"{flag} ({cnt} avis)" for flag, cnt in flags_trouves.items() if flag in suspect_flags]
            print(f"   ⚠️  {n_suspect_exclus} avis suspects exclus (Flag = {', '.join(suspect_flags)})")
            df = df[mask_suspect]

    if "text" not in df.columns:
        raise ValueError("Aucune colonne de texte trouvée (commentaire/avis).")

    n_avant_texte = len(df)
    df = df[df["text"].notna()]
    df = df[df["text"].str.strip() != ""]
    n_texte_vide = n_avant_texte - len(df)
    if n_texte_vide > 0:
        print(f"   ⚠️  {n_texte_vide} avis sans texte exclus")

    if "date" in df.columns:
        date_strs = df["date"].dropna().astype(str)
        FR_MONTH_REGEX = (
            r'\b(?:'
            r'janv\.?|janvier|f[ée]vr\.?|f[ée]vrier|mars|avr\.?|avril|mai|juin|'
            r'juil\.?|juillet|ao[uû]t|sept\.?|septembre|oct\.?|octobre|'
            r'nov\.?|novembre|d[ée]c\.?|d[ée]cembre'
            r')\b'
        )
        is_french = date_strs.str.contains(FR_MONTH_REGEX, regex=True, na=False, case=False).any() if not date_strs.empty else False
        if is_french:
            print("📅 Détection dates françaises, conversion...")
            mois_fr = {
                'janv.':'01','janvier':'01','févr.':'02','février':'02','mars':'03','avr.':'04',
                'avril':'04','mai':'05','juin':'06','juil.':'07','juillet':'07','août':'08',
                'sept.':'09','septembre':'09','oct.':'10','octobre':'10','nov.':'11','novembre':'11',
                'déc.':'12','décembre':'12'
            }
            def parse_french_date(d):
                if pd.isna(d) or not isinstance(d, str):
                    return pd.NaT
                d = d.strip()
                for abbr, num in mois_fr.items():
                    if abbr in d:
                        d = d.replace(abbr, num)
                        break
                d = re.sub(r'\s+', '/', d.strip())
                try:
                    return pd.to_datetime(d, dayfirst=True, errors='coerce')
                except:
                    return pd.NaT
            df["date"] = df["date"].apply(parse_french_date)
        else:
            df["date"] = pd.to_datetime(df["date"], format='mixed', errors='coerce')
        if isinstance(df["date"].dtype, pd.DatetimeTZDtype):
            df["date"] = df["date"].dt.tz_localize(None)
        n_nat = int(df["date"].isna().sum())
        if n_nat > 0:
            print(f"   ⚠️  {n_nat} dates non lisibles (NaT) sur {len(df)}")
    else:
        df["date"] = pd.NaT

    if date_min or date_max:
        if "date" in df.columns:
            date_min_ts = pd.to_datetime(date_min) if date_min else None
            date_max_ts = pd.to_datetime(date_max) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1) if date_max else None
            n_avant_plage = len(df)
            mask = df["date"].notna()
            if date_min_ts:
                mask &= df["date"] >= date_min_ts
            if date_max_ts:
                mask &= df["date"] <= date_max_ts
            df = df[mask]
            n_hors_plage = n_avant_plage - len(df)
            print(f"📅 Filtrage : avis entre {date_min or 'début'} et {date_max or 'fin'} → {len(df)} avis retenus")
        else:
            print("⚠️  Colonne 'date' absente, impossible de filtrer par date.")

    # ======================================================================
    # NOUVELLE VERSION ROBUSTE DE LA LECTURE DES NOTES
    # ======================================================================
    rating_stats = {}
    if "rating" in df.columns:
        def stars_to_note(val):
            """Convertit une note (étoiles) en entier de 1 à 5, de manière robuste."""
            if val is None:
                return None
            # Cas 1 : déjà numérique
            try:
                n = float(val)
                if 1.0 <= n <= 5.0:
                    return int(round(n))  # arrondi pour 4.999999 → 5
                return None
            except (TypeError, ValueError):
                pass

            # Cas 2 : chaîne avec étoiles (plusieurs symboles possibles)
            s = str(val).strip()
            for star_char in ('★', '⭐', '*', '✭', '✩'):
                count = s.count(star_char)
                if count > 0:
                    return min(count, 5)  # sécurité, max 5
            # Cas 3 : mention "5 étoiles", "4 stars", etc.
            match = re.search(r'\b([1-5])\b', s)
            if match:
                return int(match.group(1))
            # Cas 4 : valeur numérique dans une chaîne (ex: "4.5")
            match = re.search(r'\b(\d+\.?\d*)\b', s)
            if match:
                try:
                    n = float(match.group(1))
                    if 1.0 <= n <= 5.0:
                        return int(round(n))
                except:
                    pass
            return None

        # Appliquer la conversion sur la colonne
        df["rating"] = df["rating"].apply(stars_to_note)
        # Forcer en numérique propre (les None deviennent NaN)
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

        notes_completes = df["rating"].dropna()
        rating_stats["note_moyenne_reseau"] = round(notes_completes.mean(), 2) if not notes_completes.empty else None
        rating_stats["nb_avis_total"] = len(notes_completes)
        if "adresse" in df.columns and not df.empty:
            rating_stats["note_par_adresse"] = (
                df.groupby("adresse")["rating"]
                .mean()
                .round(2)
                .to_dict()
            )
        n_notes_manquantes = int(df["rating"].isna().sum())
        rating_stats["nb_notes_manquantes"] = n_notes_manquantes
    else:
        rating_stats["nb_notes_manquantes"] = len(df)

    # ======================================================================

    if max_avis > 0 and not df.empty:
        df = df.head(max_avis).reset_index(drop=True)

    if "adresse" not in df.columns:
        raise ValueError("Aucune colonne d'identification trouvée (adresse).")

    n_adresses = df["adresse"].nunique() if not df.empty else 0
    nb_analyses = len(df)

    n_total_exclus = nb_avis_brut - nb_analyses
    rating_stats["exclusions"] = {
        "nb_avis_brut":          nb_avis_brut,
        "nb_analyses":           nb_analyses,
        "nb_total_exclus":       n_total_exclus,
        "pct_exclus":            round(n_total_exclus / max(nb_avis_brut, 1) * 100, 1),
        "detail": {
            "suspects":          n_suspect_exclus,
            "raisons_suspects":  raisons_suspects,
            "texte_vide":        n_texte_vide,
            "dates_illisibles":  n_nat,
            "hors_plage_dates":  n_hors_plage,
            "tronques_max_avis": max(0, nb_avis_brut - n_suspect_exclus - n_texte_vide - n_hors_plage - nb_analyses),
        },
        "nb_notes_manquantes":   rating_stats.get("nb_notes_manquantes", 0),
    }

    print(f"✅ {nb_analyses} avis chargés (/{rating_stats.get('nb_avis_total', nb_avis_brut)} total) | {n_adresses} adresse(s)")
    if n_total_exclus > 0:
        pct = rating_stats["exclusions"]["pct_exclus"]
        print(f"   ℹ️  {n_total_exclus} avis exclus au total ({pct}% du fichier brut)")
    if rating_stats.get("note_moyenne_reseau") is not None:
        print(f"   Note moyenne réseau (fichier complet) : {rating_stats['note_moyenne_reseau']}/5")
    if rating_stats.get("nb_notes_manquantes", 0) > 0:
        print(f"   ⚠️  {rating_stats['nb_notes_manquantes']} avis sans note (notes PDF indisponibles)")

    return df, rating_stats

def clean_light(text: str) -> str:
    original = str(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^\w\s'àâéèêëîïôùûüç.,!?;:-]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else original

def clean_for_bertopic(text: str) -> str:
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^\w\s'àâéèêëîïôùûüç]", " ", text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r"\b\d+\b", "", text)
    stopwords = set(_get_stopwords())
    tokens = [t for t in text.split() if t not in stopwords and len(t) > 2]
    text = " ".join(tokens)
    if len(text.split()) < 3:
        return ""
    return text.strip()

def preprocess(text: str) -> str:
    return clean_light(text)

def split_into_phrases(text: str) -> list:
    phrases = re.split(r'[.!?;]+', text)
    adversatifs = (
        r'\b(mais|cependant|par contre|toutefois|en revanche|sauf que|'
        r'malheureusement|dommage que|néanmoins|malgré|hormis|excepté|'
        r'but|however|although|though|unfortunately|except|despite|'
        r'on the other hand|that said|nonetheless)\b'
    )
    expanded = []
    for p in phrases:
        sub = re.split(adversatifs, p, flags=re.IGNORECASE)
        for s in sub:
            s = s.strip()
            if len(s) >= MIN_PHRASE_LENGTH and not re.match(adversatifs, s, re.IGNORECASE):
                expanded.append(s)
    return expanded if expanded else [text.strip()]

# =============================================================
# M1 — BERTopic
# =============================================================
def milestone1_extract_topics(docs: list) -> tuple:
    print("\n" + "═"*60)
    print("  MILESTONE 1 — BERTopic (extraction non-supervisée)")
    print(f"  Device : {DEVICE_STR.upper()}")
    print("═"*60)
    print(f"→ Embeddings ({EMBEDDING_MODEL}) sur {DEVICE_STR.upper()}…")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE_STR)
    embeddings = embedding_model.encode(
        docs,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    umap_model = UMAP(
        n_neighbors=min(10, len(docs) - 1),
        n_components=5, min_dist=0.0,
        metric="cosine", random_state=RANDOM_SEED
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=max(3, len(docs) // 20),
        min_samples=2, metric="euclidean",
        cluster_selection_method="eom", prediction_data=True
    )
    representation_model = [
        KeyBERTInspired(),
        MaximalMarginalRelevance(diversity=0.3)
    ]
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model, hdbscan_model=hdbscan_model,
        representation_model=representation_model,
        nr_topics="auto", verbose=True
    )
    topics, probs = topic_model.fit_transform(docs, embeddings)
    topic_info = topic_model.get_topic_info()
    print(f"\n→ {len(topic_info) - 1} topics | {(np.array(topics) == -1).sum()} non classifiés\n")
    print(topic_info[["Topic", "Count", "Name"]].to_string(index=False))
    return topic_model, topics, embeddings, probs

# =============================================================
# M2 — Validation topics LLM
# =============================================================
def milestone2_llm_map_topics(topic_model, topics, df):
    print("\n" + "═"*60)
    print("  MILESTONE 2 — LLM valide les topics → Taxonomie")
    print("═"*60)
    topic_info = topic_model.get_topic_info()
    valid_topics = topic_info[topic_info["Topic"] != -1]
    taxonomie_str = ""
    for theme, subs in TAXONOMIE.items():
        taxonomie_str += f"\n- {theme} :\n"
        for st in subs:
            taxonomie_str += f"    • {st}\n"
    topics_str = ""
    for _, row in valid_topics.iterrows():
        tid = row["Topic"]
        words = [w for w, _ in topic_model.get_topic(tid)[:8]]
        topics_str += f"\nTopic {tid} ({row['Count']} avis) : {', '.join(words)}"
    prompt = f"""
Tu es un expert en analyse d'avis clients pour une {SECTEUR}.

BERTopic a trouvé les clusters de topics suivants dans les avis :
{topics_str}

Voici la taxonomie cible (thèmes et sous-thèmes) :
{taxonomie_str}

Pour chaque topic, réponds en JSON avec :
- "topic_id" : le numéro du topic
- "theme" : le thème le plus approprié de la taxonomie (exactement tel quel)
- "sous_theme" : le sous-thème le plus approprié (exactement tel quel)
- "pertinent" : true si ce topic correspond à quelque chose de la taxonomie, false sinon
- "explication" : 1 phrase expliquant ton choix

Retourne UNIQUEMENT un tableau JSON valide, sans markdown, sans commentaires.
"""
    topic_to_taxonomy = {}
    if DEEPSEEK_API_KEY:
        try:
            client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=LLM_BASE_URL)
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=2000
            )
            content = response.choices[0].message.content.strip()
            match = re.search(r"\[.*\]", content, re.DOTALL)
            if match:
                mappings = json.loads(match.group(0))
                for m in mappings:
                    if m.get("pertinent", True):
                        topic_to_taxonomy[m["topic_id"]] = {
                            "theme": m.get("theme", ""),
                            "sous_theme": m.get("sous_theme", ""),
                        }
                        print(f"  Topic {m['topic_id']:>3} → [{m.get('theme','')}] {m.get('sous_theme','')} | {m.get('explication','')}")
                    else:
                        print(f"  Topic {m['topic_id']:>3} → ❌ Non pertinent : {m.get('explication','')}")
        except Exception as e:
            print(f"⚠️  LLM indisponible ({e}), fallback keyword matching")
            topic_to_taxonomy = _fallback_keyword_mapping(topic_model, valid_topics)
    else:
        print("⚠️  Pas de clé DeepSeek → fallback keyword matching")
        topic_to_taxonomy = _fallback_keyword_mapping(topic_model, valid_topics)
    df = df.copy()
    df["topic_id"] = topics
    df["topic_words"] = [", ".join(w for w, _ in topic_model.get_topic(t)[:5]) if t != -1 else "" for t in topics]
    df["theme_global"] = [topic_to_taxonomy.get(t, {}).get("theme", "Non classifié") for t in topics]
    print(f"\n→ Distribution thèmes globaux :")
    print(df["theme_global"].value_counts().to_string())
    return df, topic_to_taxonomy

def _fallback_keyword_mapping(topic_model, valid_topics) -> dict:
    KEYWORDS = {
        "Service":                ["service", "staff", "wait", "accueil", "personnel", "rapide"],
        "Communication / Suivi":  ["communication", "réponse", "suivi", "message", "contact"],
        "Produit / Qualité":      ["quality", "product", "fresh", "taste", "bread", "pain", "goût"],
    }
    result = {}
    for _, row in valid_topics.iterrows():
        tid = row["Topic"]
        words = " ".join(w for w, _ in topic_model.get_topic(tid)[:10]).lower()
        scores = {t: sum(1 for kw in kws if kw in words) for t, kws in KEYWORDS.items()}
        best = max(scores, key=scores.get)
        result[tid] = {"theme": best, "sous_theme": ""}
    return result

# =============================================================
# M3+M4 — ABSA DeepSeek PARALLÈLE
# =============================================================
def milestone3_4_absa_nli(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "═"*60)
    print("  MILESTONE 3+4 — ABSA DeepSeek PARALLÈLE (v5.3)")
    print(f"  Workers : {DEEPSEEK_MAX_WORKERS} | Délai inter-submit : {DEEPSEEK_SUBMIT_DELAY}s")
    print("═"*60)
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY manquante.")
    SUBTHEME_DEFINITIONS = {
        "gout": "saveur, goût délicieux ou fade",
        "qualite_produit": "qualité globale, bien fait / mal fait",
        "fraicheur": "fraîcheur/vieillesse physique du produit",
        "cuisson": "degré de cuisson, brûlé, pas assez cuit",
        "variete_gamme": "variété/choix de produits",
        "defaut_produit": "défaut précis, produit non conforme",
        "rapport_qualite_prix": "rapport entre prix et valeur reçue",
        "service_rapide": "vitesse du service, attente longue ou courte",
        "qualite_du_service": "qualité globale du service",
        "accueil_client": "amabilité, sourire, chaleur du personnel",
        "professionnalisme":"compétence, sérieux, comportement professionnel",
        "transparence_prix":"clarté des prix, frais cachés",
        "conseil_client": "conseils donnés par le personnel",
        "erreur_identification": "mauvaise commande, erreur sur la personne",
        "suivi_client": "suivi après vente, prise de nouvelles",
        "proprete_chantier": "propreté du chantier, débris laissés",
        "qualite_travaux": "qualité des aménagements paysagers",
        "creativite_paysagere":"créativité du design paysager",
        "respect_budget": "devis respecté ou dépassé",
        "respect_plantations": "choix et survie des végétaux",
    }
    taxonomie_prompt = ""
    all_valid_subthemes = {}
    for theme, subs in TAXONOMIE.items():
        taxonomie_prompt += f"\n  {theme} :\n"
        for sub in subs:
            readable = _subtheme_label(sub)
            defn = SUBTHEME_DEFINITIONS.get(sub, "")
            defn_str = f" → {defn}" if defn else ""
            taxonomie_prompt += f"    - {sub}{defn_str}\n"
            all_valid_subthemes[sub] = {"readable": readable, "theme": theme}
    valid_keys = set(all_valid_subthemes.keys())
    theme_fallback = {theme: subs[0] for theme, subs in TAXONOMIE.items()}
    BASE_DISTINCTIONS = """
DISTINCTIONS CRITIQUES :
- service_rapide  = vitesse uniquement (rapide, lent, longue attente)
- qualite_du_service = qualité globale (bon service, mal servi)
- accueil_client  = amabilité, sourire
- professionnalisme = compétence, sérieux
"""
    SECTOR_DISTINCTIONS = {
        "paysagement": """
- qualite_travaux vs respect_plantations :
    qualite_travaux = exécution des aménagements (terrasse, gazon, finition)
    respect_plantations = choix et survie des végétaux (plantes mortes, espèces inadaptées)
- respect_budget vs transparence_prix :
    respect_budget = devis respecté ou dépassé
    transparence_prix = clarté des prix annoncés
- proprete_chantier vs qualite_travaux :
    proprete_chantier = nettoyage du chantier, débris laissés
    qualite_travaux = qualité technique des aménagements
""",
    "animalerie": """
- programme_fidelite vs accueil_client :
    programme_fidelite = mention explicite d'une carte de fidélité, de points cumulés, d'une récompense fidélité.
    Ne pas utiliser programme_fidelite si le client dit simplement "je reviendrai".
""",
    }
    DISTINCTIONS = BASE_DISTINCTIONS + SECTOR_DISTINCTIONS.get(SECTEUR, "")
    BATCH_SIZE_LLM = 20
    BATCH_SIZE_LLM_LONG = 8
    MAX_CHARS_FOR_LONG = 400
    median_len = df["text"].str.len().median()
    effective_batch = BATCH_SIZE_LLM_LONG if median_len > MAX_CHARS_FOR_LONG else BATCH_SIZE_LLM
    effective_max_tokens = 4000 if median_len > MAX_CHARS_FOR_LONG else 3500
    n_batches = -(-len(df) // effective_batch)
    print(f"→ {len(df)} avis | longueur médiane : {median_len:.0f} chars")
    print(f"   Batch : {effective_batch} avis/appel | max_tokens par défaut : {effective_max_tokens}")
    print(f"   ~{n_batches} appels DeepSeek | {DEEPSEEK_MAX_WORKERS} workers parallèles")
    def _batch_max_tokens(batch_texts: list, floor: int) -> int:
        longest = max(len(t) for t in batch_texts)
        nb = len(batch_texts)
        base_out = nb * 3 * 80
        long_buf = max(0, (longest - 400)) * 0.5
        return max(floor, min(8000, int(base_out + long_buf + 400)))
    def _build_prompt(batch_df: pd.DataFrame) -> str:
        avis_str = ""
        for local_i, (_, row) in enumerate(batch_df.iterrows()):
            avis_str += f'\n  [{local_i}] "{row["text"]}"\n'
        return f"""Tu es expert en analyse d'avis clients pour une {SECTEUR} (FR/EN).

Taxonomie disponible :
{taxonomie_prompt}
{DISTINCTIONS}
Pour chacun des {len(batch_df)} avis numérotés, identifie TOUS les aspects mentionnés.

Avis :
{avis_str}

Retourne UNIQUEMENT un JSON valide, sans markdown. Format exact :
{{
  "0": [
    {{
      "aspect": "citation exacte (copiée mot pour mot) de l'avis original, dans sa langue d'origine.",
      "sous_theme": "cle_exacte",
      "theme": "thème exact",
      "sentiment": "positif|neutre|negatif",
      "emotion": "joy|satisfaction|surprise|disappointment|anger|disgust|sadness|neutral",
      "emotion_intensity": 85,
      "description": "description très courte (5-6 mots) TOUJOURS EN FRANÇAIS, même si l'avis est en anglais ou en franglais. Cohérente avec le sentiment : si sentiment=positif → formulation positive (ex: 'accueil chaleureux', 'service rapide') ; si sentiment=negatif → formulation négative (ex: 'accueil froid', 'longue attente'). NE JAMAIS écrire en anglais : si l'avis dit 'very friendly', écrire 'personnel très aimable' — jamais 'very kind' ou 'friendly staff'. Basée STRICTEMENT sur les mots ou idées présents dans l'avis."
    }},
    ...
  ],
  "1": [ ... ],
  ...
}}

Règles :
- sous_theme = clé exacte de la taxonomie
- emotion_intensity : 0 (neutre/factuel) à 100 (très fort)
- ⚠️ "fear" n'existe pas — ne jamais l'utiliser
- description : TOUJOURS EN FRANÇAIS. Jamais de mots anglais isolés (kind, friendly, amazing, good, great…). Traduire systématiquement : 'friendly' → 'aimable', 'amazing' → 'excellent', 'fast' → 'rapide'.
- aspect : citation courte extraite de l'avis (peut rester dans la langue originale).
"""
    def _recover_partial_json(content: str, batch_size: int) -> dict:
        recovered = {}
        idx_pat = re.compile(r'"(\d+)"\s*:\s*\[', re.DOTALL)
        asp_pat = re.compile(
            r'\{[^{}]*"aspect"\s*:\s*"[^"]*"[^{}]*"sous_theme"\s*:\s*"[^"]*"[^{}]*'
            r'"sentiment"\s*:\s*"(?:positif|negatif|neutre)"[^{}]*\}',
            re.DOTALL
        )
        idx_matches = list(idx_pat.finditer(content))
        for pos, m in enumerate(idx_matches):
            key = m.group(1)
            start = m.end()
            end = idx_matches[pos + 1].start() if pos + 1 < len(idx_matches) else len(content)
            chunk = content[start:end]
            parsed_aspects = []
            for a in asp_pat.findall(chunk):
                try:
                    parsed_aspects.append(json.loads(a))
                except Exception:
                    pass
            if parsed_aspects:
                recovered[key] = parsed_aspects
        return recovered
    def _default_batch_result(batch_df: pd.DataFrame) -> dict:
        return {str(i): [{"aspect": "avis général", "sous_theme": "qualite_du_service", "theme": "Service", "sentiment": "neutre", "emotion": "neutral"}] for i in range(len(batch_df))}
    def _call_deepseek_batch(batch_start: int) -> tuple:
        batch = df.iloc[batch_start: batch_start + effective_batch]
        prompt = _build_prompt(batch)
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=LLM_BASE_URL)
        batch_texts = [str(row["text"]) for _, row in batch.iterrows()]
        tokens_to_use = _batch_max_tokens(batch_texts, effective_max_tokens)
        batch_result = None
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=tokens_to_use,
                )
                content = resp.choices[0].message.content.strip()
                content = re.sub(r"```json|```", "", content).strip()
                try:
                    batch_result = json.loads(content)
                    break
                except json.JSONDecodeError:
                    recovered = _recover_partial_json(content, len(batch))
                    if recovered:
                        batch_result = recovered
                        break
                    if attempt == 2:
                        batch_result = _default_batch_result(batch)
                    else:
                        _time.sleep(1.5)
                        continue
            except Exception as e:
                if attempt == 2:
                    batch_result = _default_batch_result(batch)
                else:
                    _time.sleep(1.5)
        if batch_result is None:
            batch_result = _default_batch_result(batch)
        return batch_start, batch_result, batch
    def _assemble_row(global_idx, row, asp, all_valid_subthemes, valid_keys, theme_fallback):
        sub_key = asp.get("sous_theme", "")
        theme = asp.get("theme", "")
        if sub_key not in valid_keys:
            sub_key = next((k for k in valid_keys if k in sub_key or sub_key in k), theme_fallback.get(theme, "qualite_du_service"))
        if theme not in TAXONOMIE:
            theme = all_valid_subthemes.get(sub_key, {}).get("theme", list(TAXONOMIE.keys())[0])
        readable = all_valid_subthemes.get(sub_key, {}).get("readable", _subtheme_label(sub_key))
        sentiment_raw = asp.get("sentiment", "neutre").lower()
        if sentiment_raw not in ("positif", "negatif", "neutre"):
            sentiment_raw = "neutre"
        VALID_EMOTIONS = {"joy", "satisfaction", "surprise", "anger", "disgust", "sadness", "disappointment", "neutral"}
        emotion_raw = asp.get("emotion", "neutral").lower()
        if emotion_raw not in VALID_EMOTIONS:
            emotion_raw = {"positif": "satisfaction", "negatif": "disappointment"}.get(sentiment_raw, "neutral")
        POSITIVE_EMOTIONS = {"joy", "satisfaction", "surprise"}
        NEGATIVE_EMOTIONS = {"disappointment", "anger", "disgust", "sadness"}
        if sentiment_raw == "negatif" and emotion_raw in POSITIVE_EMOTIONS:
            emotion_raw = "disappointment"
        elif sentiment_raw == "positif" and emotion_raw in NEGATIVE_EMOTIONS:
            emotion_raw = "satisfaction"
        elif sentiment_raw == "neutre" and emotion_raw not in {"neutral"}:
            emotion_raw = "neutral"
        try:
            intensity_raw = int(asp.get("emotion_intensity", 50))
            intensity_raw = max(0, min(100, intensity_raw))
        except (ValueError, TypeError):
            intensity_raw = 50
        aspect = asp.get("aspect", "").strip()
        description_courte = asp.get("description", "").strip()[:100]
        _POS_WORDS = {"bon","bonne","bons","bien","aimable","sympa","sympathique","rapide","chaleureux","chaleureuse","souriant","souriante","parfait","parfaite","excellent","excellente","good","great","friendly","kind","fast","warm","nice","amazing","agréable","super","top","accueillant","accueillante","magnifique","formidable","délicieux","délicieuse","satisfait","satisfaite","impeccable","efficace","professionnel","professionnelle","généreux","généreuse","adorable","gentil","gentille","recommande","recommandé","propre","frais","fraîche","savoureux","savoureuse"}
        _NEG_WORDS = {"mauvais","mauvaise","mauvaises","mal","désagréable","lent","lente","froid","froide","médiocre","horrible","bad","unfriendly","slow","cold","terrible","nul","nulle","décevant","décevante","insuffisant","insuffisante","problème","pire","affreux","affreuse","catastrophique","insatisfait","insatisfaite","rude","grossier","grossière","incorrect","incorrecte","erreur","raté","ratée","déçu","déçue","brûlé","brûlée","sec","sèche","absent","absente","manque","trop","jamais"}
        def _has_word(text: str, word_set: set) -> bool:
            t = text.lower()
            for w in word_set:
                if re.search(r'\b' + re.escape(w) + r'\b', t):
                    return True
            return False
        desc_lower = description_courte.lower()
        desc_has_neg = _has_word(desc_lower, _NEG_WORDS)
        desc_has_pos = _has_word(desc_lower, _POS_WORDS)
        incoherent = (sentiment_raw == "positif" and desc_has_neg and not desc_has_pos) or (sentiment_raw == "negatif" and desc_has_pos and not desc_has_neg)
        if incoherent and aspect:
            description_courte = aspect[:100]
        original_lower = row["text"].lower()
        mots_desc = set(description_courte.lower().split())
        mots_original = set(original_lower.split())
        if mots_desc and len(mots_desc - mots_original) / len(mots_desc) > 0.3:
            mots_aspect = set(aspect.lower().split())
            if mots_desc and mots_aspect:
                intersection = mots_desc & mots_aspect
                jaccard = len(intersection) / len(mots_desc | mots_aspect)
                if jaccard < 0.5:
                    description_courte = aspect[:100]
        return {
            "avis_idx": global_idx,
            "date": row.get("date"),
            "adresse": row.get("adresse", ""),
            "avis_complet": row["text"],
            "phrase": asp.get("aspect", row["text"][:100]),
            "theme_global": row.get("theme_global", ""),
            "theme": theme,
            "subtheme_key": sub_key,
            "subtheme": readable,
            "nli_score": 1.0,
            "sentiment": sentiment_raw,
            "emotion": emotion_raw,
            "emotion_intensity": intensity_raw,
            "description_courte": description_courte,
        }
    rows_absa = []
    n_fallback = 0
    t0 = _time.time()
    _done_counter = {"n": 0, "lock": threading.Lock()}
    batch_starts = list(range(0, len(df), effective_batch))
    results_map = {}
    with ThreadPoolExecutor(max_workers=DEEPSEEK_MAX_WORKERS) as executor:
        future_to_start = {}
        for bs in batch_starts:
            fut = executor.submit(_call_deepseek_batch, bs)
            future_to_start[fut] = bs
            _time.sleep(DEEPSEEK_SUBMIT_DELAY)
        for fut in as_completed(future_to_start):
            bs_done, batch_result, batch_df = fut.result()
            results_map[bs_done] = (batch_result, batch_df)
            with _done_counter["lock"]:
                _done_counter["n"] += 1
                n_done = _done_counter["n"]
            elapsed = _time.time() - t0
            done_avis = min(bs_done + effective_batch, len(df))
            print(f"  ✓ Batch {n_done:>4}/{n_batches} | ~{done_avis:>5}/{len(df)} avis | {elapsed:.1f}s", end="\r")
    print()
    for bs in sorted(results_map.keys()):
        batch_result, batch = results_map[bs]
        for local_i, (global_idx, row) in enumerate(batch.iterrows()):
            aspects = batch_result.get(str(local_i), [])
            if not aspects:
                aspects = [{"aspect": row["text"][:100], "sous_theme": "qualite_du_service", "theme": "Service", "sentiment": "neutre", "emotion": "neutral"}]
                n_fallback += 1
            for asp in aspects:
                rows_absa.append(_assemble_row(global_idx, row, asp, all_valid_subthemes, valid_keys, theme_fallback))
    seen = set()
    unique_rows = []
    for r in rows_absa:
        key = (r["avis_idx"], r["subtheme_key"])
        if key not in seen:
            seen.add(key)
            unique_rows.append(r)
    rows_absa = unique_rows
    print(f"[DEDUP] {len(rows_absa)} aspects après suppression des doublons par avis/sous-thème")
    df_absa = pd.DataFrame(rows_absa)
    elapsed_total = _time.time() - t0
    print(f"\n✅ ABSA parallèle terminé en {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
    print(f"   Aspects extraits : {len(df_absa)}")
    print(f"   Avis couverts    : {df_absa['avis_idx'].nunique()} / {len(df)}")
    if n_fallback:
        print(f"   Fallbacks        : {n_fallback} avis")
    absa_meta = {"n_fallback": n_fallback, "n_appels": n_batches, "batch_size": effective_batch, "workers": DEEPSEEK_MAX_WORKERS}
    return df_absa, absa_meta

# =============================================================
# NOUVELLES MÉTRIQUES : urgence, gain, tendance, simulation
# =============================================================

def compute_establishment_metrics(df_original, df_absa, rating_stats=None):
    from sklearn.linear_model import LinearRegression
    df_rating = df_original[["adresse", "date", "rating"]].copy()
    df_rating["rating"] = pd.to_numeric(df_rating["rating"], errors="coerce")
    df_rating = df_rating.dropna(subset=["rating"])
    df_rating["est_negatif"] = df_rating["rating"] <= 2
    neg_aspects = df_absa[df_absa["sentiment"] == "negatif"]
    themes_par_etab = neg_aspects.groupby("adresse")["subtheme_key"].nunique().to_dict()
    max_themes = max(themes_par_etab.values()) if themes_par_etab else 1
    def urgency_score(note, pct_neg, nb_themes, slope):
        urgence = (5 - note) * 0.4
        urgence += (pct_neg / 100) * 0.3
        urgence += (nb_themes / max(1, max_themes)) * 0.2
        urgence += max(0, -slope) * 0.1
        return round(urgence, 2)
    def compute_trend(adr):
        sub = df_rating[df_rating["adresse"] == adr].copy()
        if sub.empty:
            return 0.0, "→ stable (pas de données)"
        sub["month"] = sub["date"].dt.to_period("M").dt.start_time
        monthly = sub.groupby("month")["rating"].mean().reset_index()
        monthly = monthly.sort_values("month")
        if len(monthly) < 2:
            return 0.0, "→ stable (peu de mois)"
        last3 = monthly.tail(3)
        if len(last3) < 2:
            return 0.0, "→ stable (mois insuffisants)"
        X = np.arange(len(last3)).reshape(-1, 1)
        y = last3["rating"].values
        model = LinearRegression().fit(X, y)
        slope = model.coef_[0]
        if slope > 0.05:
            label = f"▲ +{slope:.1f}"
        elif slope < -0.05:
            label = f"▼ {slope:.1f}"
        else:
            label = "→ stable"
        return slope, label
    results = {}
    for adr in df_rating["adresse"].unique():
        total = df_rating[df_rating["adresse"] == adr].shape[0]
        nb_neg = df_rating[(df_rating["adresse"] == adr) & df_rating["est_negatif"]].shape[0]
        pct_neg = (nb_neg / total * 100) if total else 0.0
        note = df_rating[df_rating["adresse"] == adr]["rating"].mean()
        nb_themes = themes_par_etab.get(adr, 0)
        slope, trend_label = compute_trend(adr)
        urgency = urgency_score(note, pct_neg, nb_themes, slope)
        results[adr] = {
            "note_moyenne": round(note, 2),
            "total_avis": total,
            "nb_negatifs": nb_neg,
            "pct_negatifs": round(pct_neg, 1),
            "nb_themes_negatifs_distincts": nb_themes,
            "tendance_pente": round(slope, 3),
            "tendance_label": trend_label,
            "score_urgence": urgency
        }
    return results

def compute_network_gain_potential(df_original, df_absa):
    """Calcule le gain potentiel réseau pour chaque thème négatif."""
    _df = df_original.copy()
    if "avis_idx" not in _df.columns:
        _df = _df.reset_index().rename(columns={"index": "avis_idx"})
    _df["rating"] = pd.to_numeric(_df["rating"], errors="coerce")
    df_rating = _df[["avis_idx", "rating"]].dropna(subset=["rating"])
    neg_aspects = df_absa[df_absa["sentiment"] == "negatif"]
    themes_neg = neg_aspects["subtheme_key"].unique()
    current_mean = df_rating["rating"].mean()
    gains = {}
    for theme in themes_neg:
        avis_idx_with_theme = neg_aspects[neg_aspects["subtheme_key"] == theme]["avis_idx"].unique()
        # Ne modifier que les avis ayant une note < 3
        df_sim = df_rating.copy()
        mask = df_sim["avis_idx"].isin(avis_idx_with_theme) & (df_sim["rating"] < 3)
        df_sim.loc[mask, "rating"] = 3.0
        new_mean = df_sim["rating"].mean()
        gains[theme] = round(new_mean - current_mean, 3)
    return gains

def compute_theme_establishment_intensity(df_absa):
    total_avis_par_etab = df_absa.groupby("adresse")["avis_idx"].nunique().to_dict()
    neg_aspects = df_absa[df_absa["sentiment"] == "negatif"]
    result = defaultdict(list)
    for (adr, theme), grp in neg_aspects.groupby(["adresse", "subtheme_key"]):
        nb_neg = grp["avis_idx"].nunique()
        total = total_avis_par_etab.get(adr, 1)
        intensity = nb_neg / total if total > 0 else 0.0
        result[theme].append({
            "adresse": adr,
            "nom": grp["etablissement_nom"].iloc[0] if "etablissement_nom" in grp.columns else "",
            "intensite": round(intensity, 3),
            "nb_avis_negatifs_theme": nb_neg,
            "total_avis_etablissement": total
        })
    for theme in result:
        result[theme].sort(key=lambda x: x["intensite"], reverse=True)
    return dict(result)

def compute_establishment_gains(df_original, df_absa):
    """Calcule les gains par établissement et la note projetée après correction top 3."""
    _df = df_original.copy()
    if "avis_idx" not in _df.columns:
        _df = _df.reset_index().rename(columns={"index": "avis_idx"})
    _df["rating"] = pd.to_numeric(_df["rating"], errors="coerce")
    df_rating = _df[["avis_idx", "adresse", "rating"]].dropna(subset=["rating"])
    neg_aspects = df_absa[df_absa["sentiment"] == "negatif"]
    result = {}
    for adr in df_rating["adresse"].unique():
        sub_rating = df_rating[df_rating["adresse"] == adr]
        current_mean = sub_rating["rating"].mean()   # ← calculé une seule fois, toujours défini

        themes_adr = neg_aspects[neg_aspects["adresse"] == adr]["subtheme_key"].unique()
        gains_theme = {}
        for theme in themes_adr:
            avis_idx_with_theme = neg_aspects[(neg_aspects["adresse"] == adr) & (neg_aspects["subtheme_key"] == theme)]["avis_idx"].unique()
            df_sim = sub_rating.copy()
            mask = df_sim["avis_idx"].isin(avis_idx_with_theme) & (df_sim["rating"] < 3)
            df_sim.loc[mask, "rating"] = 3.0
            new_mean = df_sim["rating"].mean()
            gains_theme[theme] = round(new_mean - current_mean, 3)

        top_themes = sorted(gains_theme.items(), key=lambda x: x[1], reverse=True)[:3]
        if top_themes:
            avis_to_fix = set()
            for theme, _ in top_themes:
                avis_to_fix.update(neg_aspects[(neg_aspects["adresse"] == adr) & (neg_aspects["subtheme_key"] == theme)]["avis_idx"].unique())
            df_sim = sub_rating.copy()
            mask = df_sim["avis_idx"].isin(avis_to_fix) & (df_sim["rating"] < 3)
            df_sim.loc[mask, "rating"] = 3.0
            projected = df_sim["rating"].mean()
            delta = projected - current_mean
        else:
            projected = current_mean
            delta = 0.0

        result[adr] = {
            "gain_par_theme": gains_theme,
            "top_3_themes": [{"theme": t, "gain": g} for t, g in top_themes],
            "note_actuelle": round(current_mean, 2),
            "note_projetee": round(projected, 2),
            "delta": round(delta, 2)
        }
    return result

# =============================================================
# EXPORT
# =============================================================
def export_results(df_absa, topic_model, df_original, resume=None, rating_stats=None, base_name=None, periode_label=None, baseline_reseau_path=None, baseline_resume_path=None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if base_name is None:
        base = os.path.join(OUTPUT_DIR, f"bertopic_{SECTEUR}")
    else:
        safe_base = re.sub(r'[\\/*?:"<>|]', "_", base_name).strip()
        if not safe_base:
            safe_base = f"bertopic_{SECTEUR}"
        base = os.path.join(OUTPUT_DIR, safe_base)

    # Ensure avis_idx column exists
    if 'avis_idx' not in df_absa.columns:
        if df_absa.index.name == 'avis_idx':
            df_absa = df_absa.reset_index()
        else:
            df_absa = df_absa.reset_index().rename(columns={'index': 'avis_idx'})

    if "rating" in df_original.columns and "avis_idx" in df_absa.columns:
        df_original["rating"] = pd.to_numeric(df_original["rating"], errors="coerce")
        rating_lookup = df_original[["rating"]].reset_index().rename(columns={"index": "avis_idx"})
        df_absa = df_absa.copy()
        df_absa = df_absa.drop(columns=["rating"], errors="ignore")
        df_absa = df_absa.merge(rating_lookup, on="avis_idx", how="left")
        n_source_missing = df_original["rating"].isna().sum()
        n_output_missing = df_absa["rating"].isna().sum()
        print(f"   ℹ️  Notes absentes : {n_source_missing} en source → {n_output_missing} en sortie")
        n_rated = df_absa["rating"].notna().sum()
        print(f"   ℹ️  Colonne 'rating' ajoutée à df_absa : {n_rated}/{len(df_absa)} lignes renseignées")
    else:
        missing_why = "'rating' absent de df_original" if "rating" not in df_original.columns else "'avis_idx' absent de df_absa"
        print(f"   ⚠️  Colonne rating NON ajoutée ({missing_why}) — notes PDF indisponibles")

    if "etablissement_nom" not in df_absa.columns and "etablissement_nom" in df_original.columns:
        mapping = df_original[["etablissement_nom", "adresse_rue", "ville"]].reset_index().rename(columns={"index": "avis_idx"})
        df_absa = df_absa.merge(mapping, on="avis_idx", how="left")

    excel_path = base + ".xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df_absa_display = df_absa.copy()
        if "date" in df_absa_display.columns:
            FR_MONTHS_EXPORT = {"janvier":"01","février":"02","mars":"03","avril":"04","mai":"05","juin":"06","juillet":"07","août":"08","aout":"08","septembre":"09","octobre":"10","novembre":"11","décembre":"12","janv":"01","févr":"02","fév":"02","avr":"04","juil":"07","sept":"09","oct":"10","nov":"11","déc":"12","dec":"12"}
            def _parse_any_date(val):
                if val is None:
                    return pd.NaT
                if isinstance(val, pd.Timestamp):
                    return val
                try:
                    import datetime as _dt
                    if isinstance(val, (_dt.datetime, _dt.date)):
                        return pd.Timestamp(val)
                except Exception:
                    pass
                try:
                    if pd.isna(val):
                        return pd.NaT
                except Exception:
                    pass
                s = str(val).strip()
                if not s or s.lower() in ("nat","nan","none",""):
                    return pd.NaT
                s_work = s
                for mot, num in sorted(FR_MONTHS_EXPORT.items(), key=lambda x: -len(x[0])):
                    if mot.lower() in s_work.lower():
                        s_work = re.sub(re.escape(mot), num, s_work, flags=re.IGNORECASE)
                        break
                s_work = re.sub(r"[\s\-]+", "/", s_work.strip())
                try:
                    return pd.to_datetime(s_work, dayfirst=True, errors="coerce")
                except Exception:
                    return pd.NaT
            df_absa_display["date"] = df_absa_display["date"].apply(_parse_any_date)
            if "avis_idx" in df_absa_display.columns and "date" in df_original.columns:
                missing_mask = df_absa_display["date"].isna()
                if missing_mask.any() and df_original["date"].notna().any():
                    recovered = df_absa_display.loc[missing_mask, "avis_idx"].map(df_original["date"]).apply(_parse_any_date)
                    df_absa_display.loc[missing_mask, "date"] = recovered
                    n_rec = int(recovered.notna().sum())
                    if n_rec > 0:
                        print(f"   🔁 {n_rec} date(s) recuperees depuis df_original via avis_idx")
            mois_fr = {1:"janv.",2:"févr.",3:"mars",4:"avr.",5:"mai",6:"juin",7:"juil.",8:"août",9:"sept.",10:"oct.",11:"nov.",12:"déc."}
            if df_absa_display["date"].notna().any():
                df_absa_display["date"] = df_absa_display["date"].apply(lambda d: f"{d.day} {mois_fr[d.month]} {d.year}" if pd.notna(d) else "")
        df_absa_display.to_excel(writer, sheet_name="aspects_absa", index=False)
        group_col = "adresse"
        agg_cols = [group_col, "theme", "subtheme", "sentiment"]
        agg = df_absa.groupby(agg_cols).agg(count=("phrase","count"), exemple=("avis_complet","first"), nli_score_moy=("nli_score","mean")).reset_index()
        if "emotion" in df_absa.columns:
            agg_emo = df_absa.groupby(agg_cols)["emotion"].agg(lambda x: x.value_counts().index[0]).reset_index(name="emotion_principale")
            agg = agg.merge(agg_emo, on=agg_cols, how="left")
        agg.to_excel(writer, sheet_name="aggregation", index=False)

        if "date" in df_absa.columns and "rating" in df_original.columns:
            # Force avis_idx as column if needed
            if 'avis_idx' not in df_absa.columns:
                if df_absa.index.name == 'avis_idx':
                    df_absa = df_absa.reset_index()
                else:
                    df_absa = df_absa.reset_index().rename(columns={'index': 'avis_idx'})
            avis_uniques = df_absa[["avis_idx","adresse","date"]].drop_duplicates(subset=["avis_idx"]).copy()
            avis_uniques["rating"] = avis_uniques["avis_idx"].map(df_original["rating"])
            def _note_to_sentiment(note):
                try:
                    n = float(note)
                    return "positif" if n >= 4 else ("neutre" if n == 3 else "negatif")
                except Exception:
                    return "neutre"
            avis_uniques["sentiment_note"] = avis_uniques["rating"].apply(_note_to_sentiment)
            avis_uniques["mois"] = pd.to_datetime(avis_uniques["date"], errors="coerce").dt.to_period("M").dt.strftime("%Y-%m")
            avis_uniques = avis_uniques[avis_uniques["mois"].notna() & (avis_uniques["mois"] != "NaT")]
            monthly_base = avis_uniques.groupby(["adresse","mois","sentiment_note"])["avis_idx"].nunique().reset_index(name="nb_avis")
            monthly = monthly_base.pivot_table(index=["adresse","mois"], columns="sentiment_note", values="nb_avis", fill_value=0).reset_index()
            monthly.columns.name = None
            monthly = monthly.rename(columns={"positif":"avis_positifs","neutre":"avis_neutres","negatif":"avis_negatifs"})
            total_par_mois = avis_uniques.groupby(["adresse","mois"]).agg(total_avis_mois=("avis_idx","nunique"), note_moyenne=("rating",lambda x: round(pd.to_numeric(x,errors="coerce").mean(),2))).reset_index()
            monthly = monthly.merge(total_par_mois, on=["adresse","mois"], how="left")
            monthly.to_excel(writer, sheet_name="mensuel", index=False)

        if "emotion_intensity" in df_absa.columns and "rating" in df_original.columns:
            if 'avis_idx' not in df_absa.columns:
                if df_absa.index.name == 'avis_idx':
                    df_absa = df_absa.reset_index()
                else:
                    df_absa = df_absa.reset_index().rename(columns={'index': 'avis_idx'})
            avis_u = df_absa[["avis_idx","adresse"]].drop_duplicates(subset=["avis_idx"]).copy()
            avis_u["rating"] = avis_u["avis_idx"].map(df_original["rating"])
            avis_u["cat_note"] = pd.to_numeric(avis_u["rating"], errors="coerce").apply(lambda n: "positif" if n>=4 else ("neutre" if n==3 else "negatif") if not pd.isna(n) else "neutre")
            total_u = avis_u.groupby("adresse")["avis_idx"].nunique().rename("total_avis")
            cats = avis_u.groupby(["adresse","cat_note"])["avis_idx"].nunique().unstack(fill_value=0).rename(columns={"positif":"nb_positifs","neutre":"nb_neutres","negatif":"nb_negatifs"})
            pct = cats.div(total_u, axis=0).multiply(100).round(1).rename(columns={"nb_positifs":"pct_positifs","nb_neutres":"pct_neutres","nb_negatifs":"pct_negatifs"})
            emo_stats = df_absa.groupby("adresse").agg(intensite_moy=("emotion_intensity","mean"), emotion_dominante=("emotion",lambda x: x.value_counts().index[0])).round(1)
            emo_stats["intensite_moy"] = emo_stats["intensite_moy"].round(0).astype(int)
            note_moy = pd.Series(rating_stats.get("note_par_adresse",{})).rename("note_moyenne") if rating_stats else pd.Series(dtype=float)
            sg = pd.concat([total_u,cats,pct,emo_stats], axis=1).reset_index()
            if not note_moy.empty:
                sg = sg.merge(note_moy.reset_index().rename(columns={"index":"adresse"}), on="adresse", how="left")
            col_order = ["adresse","total_avis","note_moyenne","pct_positifs","pct_neutres","pct_negatifs","nb_positifs","nb_neutres","nb_negatifs","intensite_moy","emotion_dominante"]
            sg = sg[[c for c in col_order if c in sg.columns]]
            sg.to_excel(writer, sheet_name="sentiment_global", index=False)

    print(f"\n✅ Excel : {excel_path}")
    sg_data = _compute_sentiment_global(df_absa, df_original, rating_stats)
    json_path = base + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_build_json(df_absa, sg_data), f, ensure_ascii=False, indent=4)
    print(f"✅ JSON  : {json_path}")

    # --- NOUVELLES MÉTRIQUES ---
    print("⏳ Calcul des métriques avancées (urgence, gain potentiel, tendance)...")
    establishment_metrics = compute_establishment_metrics(df_original, df_absa, rating_stats)
    gain_potentiel_network = compute_network_gain_potential(df_original, df_absa)
    theme_intensity = compute_theme_establishment_intensity(df_absa)
    establishment_gains = compute_establishment_gains(df_original, df_absa)

    reseau_data = _build_json_reseau(
        df_absa, sg_data, rating_stats=rating_stats,
        establishment_metrics=establishment_metrics,
        gain_potentiel_network=gain_potentiel_network,
        theme_intensity=theme_intensity,
        establishment_gains=establishment_gains
    )
    if periode_label:
        reseau_data["periode"] = periode_label
        reseau_data["date_analyse"] = datetime.date.today().isoformat()
    json_reseau_path = base + "_reseau.json"
    with open(json_reseau_path, "w", encoding="utf-8") as f:
        json.dump(reseau_data, f, ensure_ascii=False, indent=4)
    print(f"✅ JSON réseau : {json_reseau_path}")
    if resume:
        json_resume_path = base + "_resume.json"
        with open(json_resume_path, "w", encoding="utf-8") as f:
            json.dump(resume, f, ensure_ascii=False, indent=4)
        print(f"✅ JSON résumé : {json_resume_path}")
    # ── Enrichissement delta si baseline fourni ──────────────────────────
    if baseline_reseau_path and os.path.exists(baseline_reseau_path):
        _enrich_with_delta(
            reseau_data,
            resume if resume else {},
            baseline_reseau_path,
            baseline_resume_path,
        )
        # Ré-écrire les fichiers enrichis
        with open(json_reseau_path, "w", encoding="utf-8") as f:
            json.dump(reseau_data, f, ensure_ascii=False, indent=4)
        if resume:
            with open(json_resume_path, "w", encoding="utf-8") as f:
                json.dump(resume, f, ensure_ascii=False, indent=4)
        print("✅ Fichiers enrichis avec le delta baseline")

    # =============================================================
    # EXPORT MENSUEL (snapshots sans réanalyse)
    # =============================================================
    if "date" in df_absa.columns and not df_absa.empty:
        # Créer une colonne mois pour le filtrage
        df_absa["mois"] = pd.to_datetime(df_absa["date"], errors="coerce").dt.to_period("M")
        months = df_absa["mois"].unique()
        
        for month in months:
            if pd.isna(month):
                continue
            month_str = str(month)  # ex: "2025-01"
            
            # Filtrer les aspects pour ce mois
            mask_month = df_absa["mois"] == month
            df_absa_month = df_absa[mask_month].copy()
            
            # Filtrer les avis originaux pour ce mois (pour les notes)
            if "date" in df_original.columns:
                df_original["mois_orig"] = pd.to_datetime(df_original["date"], errors="coerce").dt.to_period("M")
                df_original_month = df_original[df_original["mois_orig"] == month].copy()
            else:
                df_original_month = df_original.copy()
            
            # ---- Calcul des métriques mensuelles ----
            sg_data_month = _compute_sentiment_global(df_absa_month, df_original_month, rating_stats)
            
            # JSON principal (sans LLM pour éviter les coûts)
            json_data_month = _build_json(df_absa_month, sg_data_month, skip_llm=True)
            
            # Métriques avancées pour ce mois
            estab_metrics_month = compute_establishment_metrics(df_original_month, df_absa_month, rating_stats)
            gain_network_month = compute_network_gain_potential(df_original_month, df_absa_month)
            theme_intensity_month = compute_theme_establishment_intensity(df_absa_month)
            estab_gains_month = compute_establishment_gains(df_original_month, df_absa_month)
            
            reseau_data_month = _build_json_reseau(
                df_absa_month,
                sg_data_month,
                rating_stats=rating_stats,
                establishment_metrics=estab_metrics_month,
                gain_potentiel_network=gain_network_month,
                theme_intensity=theme_intensity_month,
                establishment_gains=estab_gains_month
            )
            
            # Ajout de la période et de la date d'analyse
            reseau_data_month["periode"] = month_str
            reseau_data_month["date_analyse"] = datetime.date.today().isoformat()
            
            # ---- Sauvegarde des fichiers mensuels ----
            safe_base = base  # base est déjà défini plus haut dans export_results
            base_month = f"{safe_base}_{month_str}"
            
            json_month_path = base_month + ".json"
            with open(json_month_path, "w", encoding="utf-8") as f:
                json.dump(json_data_month, f, ensure_ascii=False, indent=4)
            
            json_reseau_month_path = base_month + "_reseau.json"
            with open(json_reseau_month_path, "w", encoding="utf-8") as f:
                json.dump(reseau_data_month, f, ensure_ascii=False, indent=4)
            
            print(f"✅ Export mensuel : {os.path.basename(json_month_path)} et {os.path.basename(json_reseau_month_path)}")

def _compute_sentiment_global(df_absa, df_original, rating_stats=None):
    if 'avis_idx' not in df_absa.columns:
        if df_absa.index.name == 'avis_idx' or 'avis_idx' in df_absa.index.names:
            df_absa = df_absa.reset_index()
        else:
            df_absa = df_absa.reset_index().rename(columns={'index': 'avis_idx'})
    result = {"reseau": {}, "etablissements": {}}
    avis_u = df_absa[["avis_idx", "adresse"]].drop_duplicates(subset=["avis_idx"]).copy()
    if "rating" in df_original.columns:
        avis_u["rating"] = avis_u["avis_idx"].map(df_original["rating"])
        avis_u["cat_note"] = pd.to_numeric(avis_u["rating"], errors="coerce").apply(lambda n: "positif" if n>=4 else ("neutre" if n==3 else "negatif") if not pd.isna(n) else "neutre")
    else:
        avis_u["cat_note"] = "neutre"
    adresses = df_absa["adresse"].unique()
    for adresse in adresses:
        subset = df_absa[df_absa["adresse"] == adresse]
        if not subset.empty:
            nom = subset["etablissement_nom"].iloc[0] if "etablissement_nom" in subset.columns else ""
            rue = subset["adresse_rue"].iloc[0] if "adresse_rue" in subset.columns else ""
            ville = subset["ville"].iloc[0] if "ville" in subset.columns else ""
        else:
            nom = rue = ville = ""
        sub_u = avis_u[avis_u["adresse"] == adresse]
        total = len(sub_u)
        nb_pos = int((sub_u["cat_note"] == "positif").sum())
        nb_neu = int((sub_u["cat_note"] == "neutre").sum())
        nb_neg = int((sub_u["cat_note"] == "negatif").sum())
        pct_neg = round(nb_neg / total * 100, 1) if total else 0.0
        note_moy = rating_stats.get("note_par_adresse", {}).get(adresse) if rating_stats else None
        emo_sub = df_absa[df_absa["adresse"] == adresse]
        if "emotion" in emo_sub.columns and len(emo_sub):
            intensite_moy = round(float(emo_sub["emotion_intensity"].mean()), 1) if "emotion_intensity" in emo_sub.columns else None
            emotion_dom_global = emo_sub["emotion"].value_counts().index[0]
            neg_emo = emo_sub[emo_sub["sentiment"] == "negatif"]["emotion"]
            emotion_dom_neg = neg_emo.value_counts().index[0] if not neg_emo.empty else None
            alerte = (note_moy is not None and note_moy < 3.5 and pct_neg >= 25) or pct_neg >= 40
            emotion_dom = emotion_dom_neg if (alerte and emotion_dom_neg) else emotion_dom_global
        else:
            intensite_moy = None; emotion_dom = None; emotion_dom_neg = None
        result["etablissements"][adresse] = {
            "nom": nom, "rue": rue, "ville": ville,
            "note_moyenne": note_moy,
            "total_avis": total,
            "pct_positifs": round(nb_pos / total * 100, 1) if total else 0,
            "pct_neutres": round(nb_neu / total * 100, 1) if total else 0,
            "pct_negatifs": pct_neg,
            "nb_positifs": nb_pos,
            "nb_neutres": nb_neu,
            "nb_negatifs": nb_neg,
            "intensite_emotionnelle_moy": intensite_moy,
            "emotion_dominante": emotion_dom,
            "emotion_dominante_negatif": emotion_dom_neg,
        }
    total_r = len(avis_u)
    pct_neg_r = round(int((avis_u["cat_note"] == "negatif").sum()) / total_r * 100, 1) if total_r else 0.0
    note_moy_r = rating_stats.get("note_moyenne_reseau") if rating_stats else None
    if "emotion" in df_absa.columns and len(df_absa):
        emotion_dom_global_r = df_absa["emotion"].value_counts().index[0]
        neg_emo_r = df_absa[df_absa["sentiment"] == "negatif"]["emotion"]
        emotion_dom_neg_r = neg_emo_r.value_counts().index[0] if not neg_emo_r.empty else None
        alerte_r = (note_moy_r is not None and note_moy_r < 3.5 and pct_neg_r >= 25) or pct_neg_r >= 40
        emotion_dom_r = emotion_dom_neg_r if (alerte_r and emotion_dom_neg_r) else emotion_dom_global_r
    else:
        emotion_dom_r = None; emotion_dom_neg_r = None
    result["reseau"] = {
        "note_moyenne": note_moy_r,
        "total_avis": total_r,
        "pct_positifs": round(int((avis_u["cat_note"] == "positif").sum()) / total_r * 100, 1) if total_r else 0,
        "pct_neutres": round(int((avis_u["cat_note"] == "neutre").sum()) / total_r * 100, 1) if total_r else 0,
        "pct_negatifs": pct_neg_r,
        "intensite_emotionnelle_moy": round(float(df_absa["emotion_intensity"].mean()), 1) if "emotion_intensity" in df_absa.columns else None,
        "emotion_dominante": emotion_dom_r,
        "emotion_dominante_negatif": emotion_dom_neg_r,
        "nb_etablissements": len(adresses),
    }
    return result

def _build_json(df_absa, sg_data=None, skip_llm=False):
    from collections import Counter
    result = {}
    def _trunc(s: str, n: int = 32) -> str:
        s = str(s).strip().rstrip(" ,.")
        if len(s) <= n:
            return s
        idx = s.rfind(" ", 0, n)
        return (s[:idx] if idx > 0 else s[:n]) + "…"
    _SW_NUANCE = {"très","trop","bien","mal","les","des","une","un","est","avec","mais","de","du","la","le","il","elle","on","qui","que","par","en","au","aux","sur","dans","votre","notre","leur","aussi","même","plus","pour","avoir","être","fait","tout","cette","sont","chez","nous","vous","mes","mon","son","ses","very","really","quite","just","also","this","that","with","have","been","were","they","their","from","and","the","not","for","good","great","kind","nice","friendly","amazing","excellent","always","staff","overall","would","could","some","has","was","are","but","however","although","though","when","there","will","your","our","its","all","any","more","like","got","had","him","her","them","than","love","loved","best","ever","every","service","highly","recommend","experience","place","time","ordered","order"}
    _EN_MARKERS = {"the","and","for","with","was","were","has","have","this","that","they","their","from","kind","nice","friendly","amazing","always","love","great","best","service","staff","would","could","should","really","very","good","ordered","order","delivery","food"}
    def _is_english_dominant(text: str) -> bool:
        words = [w.strip(".,!?;:") for w in text.lower().split() if len(w) > 2]
        if not words:
            return False
        en_count = sum(1 for w in words if w in _EN_MARKERS)
        return en_count / len(words) > 0.40
    def _concept(desc: str, max_w: int = 4) -> str:
        if not desc or not desc.strip():
            return ""
        if _is_english_dominant(desc):
            return ""
        words = [w.strip(".,!?;:«»'\"()") for w in desc.lower().split() if len(w.strip(".,!?;:«»'\"()")) > 3 and w.strip(".,!?;:«»'\"()") not in _SW_NUANCE]
        concept_str = " ".join(words[:max_w])
        return concept_str if concept_str else _trunc(desc, 28)
    def _generate_neutral_description(client, subtheme_label, ex_pos_list, ex_neg_list, max_examples=2):
        pos_samples = [ex for ex in ex_pos_list if len(ex) < 200][:max_examples]
        neg_samples = [ex for ex in ex_neg_list if len(ex) < 200][:max_examples]
        if not pos_samples and not neg_samples:
            return None
        prompt = f"""Tu es un expert en analyse client. Le sous-thème "{subtheme_label}" reçoit des avis mitigés.

Exemples positifs :
{chr(10).join(f'- {p}' for p in pos_samples) if pos_samples else '(aucun)'}

Exemples négatifs :
{chr(10).join(f'- {n}' for n in neg_samples) if neg_samples else '(aucun)'}

Rédige une seule phrase courte (maximum 10 mots) en français, FACTUELLE et NEUTRE, résumant les avis partagés.
Tu rapportes ce que disent les clients sans émettre de jugement sur l'établissement.
INTERDIT : "Le service est parfois bon, parfois mauvais." (jugement)
CORRECT : "Les avis sont partagés sur ce point." ou "Certains clients apprécient, d'autres critiquent."

Retourne UNIQUEMENT la phrase, sans guillemets, sans préambule."""
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_tokens=90,
            )
            raw = resp.choices[0].message.content.strip()
            raw = raw.strip('"').strip("'")
            if len(raw) > 90:
                raw = raw[:87] + "..."
            return raw
        except Exception as e:
            print(f"⚠️ Échec génération description pour {subtheme_label}: {e}")
            return None
    client_llm = None
    if DEEPSEEK_API_KEY and not skip_llm:
        try:
            from openai import OpenAI
            client_llm = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=LLM_BASE_URL)
            print("✅ Client LLM initialisé pour les nuances 'À surveiller'")
        except Exception as e:
            print(f"⚠️ Impossible d'initialiser le client LLM pour les nuances : {e}")
    else:
        if skip_llm:
            print("ℹ️  Mode skip_llm activé : aucune génération LLM pour les nuances mensuelles")
        else:
            print("⚠️ DEEPSEEK_API_KEY manquante → pas de génération LLM pour les nuances 'À surveiller'")
    nuance_cache = {}
    for adresse, grp in df_absa.groupby("adresse"):
        structure = {"À améliorer": [], "À surveiller": [], "Points forts": []}
        agg = grp.groupby(["subtheme", "sentiment"]).agg(nb=("phrase","count"), exemple=("avis_complet","first"), phrase=("phrase","first"), descriptions=("description_courte", lambda x: list(x))).reset_index()
        agg["exemple"] = agg["exemple"].fillna("").astype(str).str.strip()
        agg["phrase"] = agg["phrase"].fillna("").astype(str).str.strip()
        _mask_vide = agg["exemple"].isin(["", "nan", "NaN", "none", "None"])
        agg.loc[_mask_vide, "exemple"] = agg.loc[_mask_vide, "phrase"]
        for subtheme, sub_grp in agg.groupby("subtheme"):
            nb = sub_grp.set_index("sentiment")["nb"].to_dict()
            ex = sub_grp.set_index("sentiment")["exemple"].to_dict()
            ph = sub_grp.set_index("sentiment")["phrase"].to_dict()
            descs = sub_grp.set_index("sentiment")["descriptions"].to_dict()
            n_pos = nb.get("positif", 0)
            n_neg = nb.get("negatif", 0)
            n_neu = nb.get("neutre", 0)
            count_total = n_pos + n_neg + n_neu
            if n_pos > n_neg:
                bucket = "Points forts"
                exemple = ex.get("positif")
                if not exemple:
                    exemple = ex.get("neutre") or ex.get("negatif", "")
                raw_phrase = ph.get("positif") if ph.get("positif") else (ph.get("neutre") or ph.get("negatif", ""))
                aspect = raw_phrase[:100].split('.')[0] if raw_phrase else ""
                if not exemple:
                    exemple = "Aucun avis disponible pour ce thème."
                raw_descs_pos = descs.get("positif", [])
                llm_nuance = None
                if client_llm and raw_descs_pos:
                    cache_key = (adresse, subtheme, "pos")
                    if cache_key not in nuance_cache:
                        pos_exemples = [ex.get("positif", "")] if ex.get("positif") else []
                        llm_nuance = _generate_sentiment_description(client_llm, _subtheme_label(str(subtheme)), pos_exemples, "positif")
                        nuance_cache[cache_key] = llm_nuance
                    else:
                        llm_nuance = nuance_cache[cache_key]
                if llm_nuance:
                    nuances = [llm_nuance]
                else:
                    unique_descs = deduplicate_descriptions(raw_descs_pos)
                    nuances = unique_descs[:3]
                structure[bucket].append({
                    "sous_theme": _subtheme_label(str(subtheme)),
                    "count": count_total,
                    "positif": n_pos,
                    "negatif": n_neg,
                    "neutre": n_neu,
                    "exemple": str(exemple)[:300],
                    "aspect_exemple": str(aspect)[:300],
                    "nuances": nuances,
                })
            elif n_neg > n_pos:
                bucket = "À améliorer"
                exemple = ex.get("negatif")
                if not exemple:
                    exemple = ex.get("neutre") or ex.get("positif", "")
                raw_phrase = ph.get("negatif") if ph.get("negatif") else (ph.get("neutre") or ph.get("positif", ""))
                aspect = raw_phrase[:100].split('.')[0] if raw_phrase else ""
                if not exemple:
                    exemple = "Aucun avis disponible pour ce thème."
                raw_descs_neg = descs.get("negatif", [])
                llm_nuance = None
                if client_llm and raw_descs_neg:
                    cache_key = (adresse, subtheme, "neg")
                    if cache_key not in nuance_cache:
                        neg_exemples = [ex.get("negatif", "")] if ex.get("negatif") else []
                        llm_nuance = _generate_sentiment_description(client_llm, _subtheme_label(str(subtheme)), neg_exemples, "negatif")
                        nuance_cache[cache_key] = llm_nuance
                    else:
                        llm_nuance = nuance_cache[cache_key]
                if llm_nuance:
                    nuances = [llm_nuance]
                else:
                    unique_descs = deduplicate_descriptions(raw_descs_neg)
                    nuances = unique_descs[:3]
                structure[bucket].append({
                    "sous_theme": _subtheme_label(str(subtheme)),
                    "count": count_total,
                    "positif": n_pos,
                    "negatif": n_neg,
                    "neutre": n_neu,
                    "exemple": str(exemple)[:300],
                    "aspect_exemple": str(aspect)[:300],
                    "nuances": nuances,
                })
            else:
                bucket = "À surveiller"
                exemple_pos = ex.get("positif", "")
                exemple_neg = ex.get("negatif", "")
                aspect_pos = ph.get("positif", "")
                aspect_neg = ph.get("negatif", "")
                raw_descs_pos = descs.get("positif", [])
                raw_descs_neg = descs.get("negatif", [])
                unique_descs_pos = deduplicate_descriptions(raw_descs_pos)
                unique_descs_neg = deduplicate_descriptions(raw_descs_neg)
                llm_nuance = None
                cache_key = (adresse, subtheme)
                if client_llm and n_pos >= 1 and n_neg >= 1 and exemple_pos and exemple_neg:
                    if cache_key not in nuance_cache:
                        llm_nuance = _generate_neutral_description(client_llm, _subtheme_label(str(subtheme)), [exemple_pos[:150]], [exemple_neg[:150]])
                        nuance_cache[cache_key] = llm_nuance
                        if llm_nuance:
                            print(f"✨ LLM nuance : {adresse[:35]} – {_subtheme_label(str(subtheme))} : {llm_nuance}")
                    else:
                        llm_nuance = nuance_cache[cache_key]
                    _POS_NUANCE = frozenset({"bon","bonne","bons","bonnes","bien","excellent","excellente","excellents","incroyable","super","parfait","parfaite","top","apprécient","apprécie","appréciée","satisfait","satisfaite","positif","positive","recommandent","adorent"})
                    _NEG_NUANCE = frozenset({"mauvais","mauvaise","insuffisant","insuffisante","défaillant","problème","critique","critiquent","critiqué","négatif","insatisfait","signalent","déçu","déçue"})
                    if llm_nuance:
                        _words = set(llm_nuance.lower().split())
                        _pos = bool(_words & _POS_NUANCE)
                        _neg = bool(_words & _NEG_NUANCE)
                        if bucket == "À améliorer" and _pos and not _neg:
                            llm_nuance = None
                        elif bucket == "Points forts" and _neg and not _pos:
                            llm_nuance = None
                if llm_nuance:
                    nuances = [llm_nuance]
                else:
                    pos_concept = _concept(unique_descs_pos[0], max_w=3) if unique_descs_pos else ""
                    neg_concept = _concept(unique_descs_neg[0], max_w=3) if unique_descs_neg else ""
                    if pos_concept and neg_concept and len(pos_concept)>=5 and len(neg_concept)>=5 and pos_concept.lower() != neg_concept.lower():
                        nuances = [f"Apprécié : {pos_concept} · Reproché : {neg_concept}"]
                    else:
                        nuances = ["Avis partagés"]
                structure[bucket].append({
                    "sous_theme": _subtheme_label(str(subtheme)),
                    "count": count_total,
                    "positif": n_pos,
                    "negatif": n_neg,
                    "neutre": n_neu,
                    "exemple": str(exemple_pos or exemple_neg)[:300],
                    "exemple_positif": str(exemple_pos)[:300],
                    "exemple_negatif": str(exemple_neg)[:300],
                    "aspect_exemple": str(aspect_pos or aspect_neg)[:300],
                    "aspect_exemple_positif": str(aspect_pos)[:300],
                    "aspect_exemple_negatif": str(aspect_neg)[:300],
                    "nuances": nuances,
                })
        for bucket in structure:
            structure[bucket].sort(key=lambda x: x["count"], reverse=True)
        nom = grp["etablissement_nom"].iloc[0] if "etablissement_nom" in grp.columns else ""
        rue = grp["adresse_rue"].iloc[0] if "adresse_rue" in grp.columns else ""
        ville = grp["ville"].iloc[0] if "ville" in grp.columns else ""
        structure["nom"] = nom
        structure["rue"] = rue
        structure["ville"] = ville
        if sg_data and adresse in sg_data.get("etablissements", {}):
            structure["sentiment_global"] = sg_data["etablissements"][adresse]
        result[adresse] = structure
    return result

def _build_json_reseau(df_absa, sg_data=None, rating_stats=None,
                       establishment_metrics=None,
                       gain_potentiel_network=None,
                       theme_intensity=None,
                       establishment_gains=None):
    from collections import Counter
    result = {"À améliorer": {}, "À surveiller": {}, "Points forts": {}}
    agg = df_absa.groupby(["subtheme", "adresse", "sentiment"]).agg(nb=("phrase","count"), exemple=("avis_complet","first"), phrase_fallback=("phrase","first"), descriptions=("description_courte", lambda x: list(x))).reset_index()
    agg["exemple"] = agg["exemple"].fillna("").astype(str).str.strip()
    agg["phrase_fallback"] = agg["phrase_fallback"].fillna("").astype(str).str.strip()
    _mask_vide = agg["exemple"].isin(["", "nan", "NaN", "none", "None"])
    agg.loc[_mask_vide, "exemple"] = agg.loc[_mask_vide, "phrase_fallback"]
    agg["exemple"] = agg["exemple"].apply(lambda x: x if x and x.lower() not in ("", "nan", "none") else "Avis non disponible")
    for subtheme, st_grp in agg.groupby("subtheme"):
        label = _subtheme_label(str(subtheme))
        nb_net = st_grp.groupby("sentiment")["nb"].sum().to_dict()
        n_pos = int(nb_net.get("positif", 0))
        n_neg = int(nb_net.get("negatif", 0))
        n_neu = int(nb_net.get("neutre", 0))
        bucket = "Points forts" if n_pos > n_neg else ("À améliorer" if n_neg > n_pos else "À surveiller")
        all_descs = []
        for _, row in st_grp.iterrows():
            sent = row["sentiment"]
            if (bucket == "Points forts" and sent == "positif") or (bucket == "À améliorer" and sent == "negatif"):
                all_descs.extend(row["descriptions"])
        unique_descs = deduplicate_descriptions(all_descs)
        top_descs = unique_descs[:3]
        adresses = []
        for adresse, addr_grp in st_grp.groupby("adresse"):
            nb_addr = addr_grp.groupby("sentiment")["nb"].sum().to_dict()
            ex_addr = addr_grp.set_index("sentiment")["exemple"].to_dict()
            a_pos = int(nb_addr.get("positif", 0))
            a_neg = int(nb_addr.get("negatif", 0))
            a_neu = int(nb_addr.get("neutre", 0))
            ex = (ex_addr.get("positif") if a_pos > a_neg else ex_addr.get("negatif") if a_neg > a_pos else ex_addr.get("neutre")) or ""
            info = df_absa[df_absa["adresse"] == adresse].iloc[0] if not df_absa[df_absa["adresse"] == adresse].empty else None
            nom = info["etablissement_nom"] if info is not None and "etablissement_nom" in info else ""
            rue = info["adresse_rue"] if info is not None and "adresse_rue" in info else ""
            ville = info["ville"] if info is not None and "ville" in info else ""
            adresses.append({
                "etablissement": {"nom": nom, "rue": rue, "ville": ville},
                "count": a_pos + a_neg + a_neu,
                "positif": a_pos,
                "negatif": a_neg,
                "neutre": a_neu,
                "exemple": str(ex)[:300],
            })
        adresses.sort(key=lambda x: x["count"], reverse=True)
        item = {
            "count_total": n_pos + n_neg + n_neu,
            "positif": n_pos,
            "negatif": n_neg,
            "neutre": n_neu,
            "adresses": adresses,
            "nuances": top_descs,
        }
        # Ajout des établissements les plus touchés avec intensité
        if bucket == "À améliorer" and theme_intensity and subtheme in theme_intensity:
            item["etablissements_touches"] = [
                {
                    "nom": e["nom"],
                    "adresse": e["adresse"],
                    "intensite": e["intensite"],
                    "nb_avis_negatifs_sur_theme": e["nb_avis_negatifs_theme"],
                    "total_avis_etablissement": e["total_avis_etablissement"]
                }
                for e in theme_intensity[subtheme]
            ]
        result[bucket][label] = item
    for bucket in result:
        result[bucket] = dict(sorted(result[bucket].items(), key=lambda x: x[1]["count_total"], reverse=True))
    if sg_data:
        result["sentiment_global"] = sg_data.get("reseau", {})
    if rating_stats and "etablissements_sans_avis" in rating_stats:
        result["etablissements_sans_avis"] = rating_stats["etablissements_sans_avis"]
        result["nb_etablissements_sans_avis"] = len(rating_stats["etablissements_sans_avis"])
    if rating_stats:
        excl = rating_stats.get("exclusions", {})
        nb_brut = excl.get("nb_avis_brut", 0)
        nb_analyses = excl.get("nb_analyses", 0)
        nb_exclus = excl.get("nb_total_exclus", 0)
        pct_exclus = excl.get("pct_exclus", 0.0)
        detail = excl.get("detail", {})
        nb_notes_manq = excl.get("nb_notes_manquantes", 0)
        alertes = []
        if detail.get("suspects", 0) > 0:
            raisons = detail.get("raisons_suspects", [])
            alertes.append(f"{detail['suspects']} avis suspects exclus" + (f" ({', '.join(raisons)})" if raisons else ""))
        if detail.get("texte_vide", 0) > 0:
            alertes.append(f"{detail['texte_vide']} avis sans texte exclus")
        if detail.get("dates_illisibles", 0) > 0:
            alertes.append(f"{detail['dates_illisibles']} dates illisibles (graphiques temporels incomplets)")
        if detail.get("hors_plage_dates", 0) > 0:
            alertes.append(f"{detail['hors_plage_dates']} avis hors plage de dates filtrés")
        if detail.get("tronques_max_avis", 0) > 0:
            alertes.append(f"{detail['tronques_max_avis']} avis tronqués (limite max_avis atteinte)")
        niveau = "ok"
        if nb_brut > 0:
            if pct_exclus >= 50:
                niveau = "critique"
            elif pct_exclus >= 20:
                niveau = "attention"
            elif nb_exclus > 0:
                niveau = "info"
        result["data_quality"] = {
            "nb_avis_brut": nb_brut,
            "nb_avis_analyses": nb_analyses,
            "nb_total_exclus": nb_exclus,
            "pct_exclus": pct_exclus,
            "nb_notes_manquantes": nb_notes_manq,
            "niveau_alerte": niveau,
            "alertes": alertes,
            "message_synthetique": f"{nb_analyses} avis analysés sur {nb_brut} dans le fichier source" + (f" ({nb_exclus} exclus, soit {pct_exclus}%)" if nb_exclus > 0 else "") + (f". {nb_notes_manq} avis sans note (données de notation incomplètes)" if nb_notes_manq > 0 else "") + ".",
        }
    # Ajout du gain potentiel réseau
    if gain_potentiel_network:
        result["gain_potentiel"] = gain_potentiel_network
    # Enrichissement du sentiment_global avec les métriques par établissement
    if establishment_metrics and "sentiment_global" in result and "etablissements" in result["sentiment_global"]:
        for adr, etab_data in result["sentiment_global"]["etablissements"].items():
            if adr in establishment_metrics:
                etab_data.update({
                    "score_urgence": establishment_metrics[adr]["score_urgence"],
                    "tendance": establishment_metrics[adr]["tendance_label"],
                    "pente_tendance": establishment_metrics[adr]["tendance_pente"],
                    "nb_themes_negatifs_distincts": establishment_metrics[adr]["nb_themes_negatifs_distincts"]
                })
            if establishment_gains and adr in establishment_gains:
                etab_data.update({
                    "note_actuelle": establishment_gains[adr]["note_actuelle"],
                    "note_projetee": establishment_gains[adr]["note_projetee"],
                    "delta_apres_correction_top3": establishment_gains[adr]["delta"],
                    "top_3_themes_a_corriger": establishment_gains[adr]["top_3_themes"]
                })
    # Classement des établissements par gain potentiel (utilisation du delta après correction top 3)
    if establishment_gains:
        ranking = []
        for adr, data in establishment_gains.items():
            total_gain = data["delta"]  # gain réel après correction des top 3
            nom = adr.split(",")[0].strip()
            if "sentiment_global" in result and "etablissements" in result["sentiment_global"] and adr in result["sentiment_global"]["etablissements"]:
                nom = result["sentiment_global"]["etablissements"][adr].get("nom", nom)
            ranking.append({
                "adresse": adr,
                "nom": nom,
                "note_actuelle": data["note_actuelle"],
                "gain_total_potentiel": round(total_gain, 3),
                "score_urgence": establishment_metrics.get(adr, {}).get("score_urgence", 0) if establishment_metrics else 0
            })
        ranking.sort(key=lambda x: x["gain_total_potentiel"], reverse=True)
        result["classement_etablissements_par_gain"] = ranking[:20]
    return result

def _delta_tendance(note_cur, note_base) -> str:
    """Retourne le label de tendance selon l'écart de note."""
    if note_cur is None or note_base is None:
        return "inconnu"
    diff = note_cur - note_base
    if diff > 0.15:   return "amélioration"
    if diff < -0.15:  return "dégradation"
    return "stable"


def _enrich_with_delta(
    reseau_data: dict,
    resume_data: dict,
    baseline_reseau_path: str,
    baseline_resume_path: str = None,
) -> None:
    """
    Enrichit reseau_data et resume_data avec des champs _delta par rapport
    à une période de référence (baseline).  Modifie les dicts en place :
    la structure de base reste IDENTIQUE — les champs _delta sont optionnels
    et ignorés par tout code qui ne les connaît pas.
    """
    # ── Chargement baseline ──────────────────────────────────────────────
    try:
        with open(baseline_reseau_path, encoding="utf-8") as f:
            base_reseau = json.load(f)
    except Exception as e:
        print(f"⚠️  Baseline réseau introuvable ou invalide : {e}")
        return

    base_resume = {}
    if baseline_resume_path and os.path.exists(baseline_resume_path):
        try:
            with open(baseline_resume_path, encoding="utf-8") as f:
                base_resume = json.load(f)
        except Exception as e:
            print(f"⚠️  Baseline résumé introuvable ou invalide : {e}")

    # ── Delta global réseau ──────────────────────────────────────────────
    sg_cur  = reseau_data.get("sentiment_global", {})
    sg_base = base_reseau.get("sentiment_global", {})
    note_cur  = sg_cur.get("note_moyenne")
    note_base = sg_base.get("note_moyenne")

    themes_neg_cur  = set(reseau_data.get("À améliorer", {}).keys())
    themes_neg_base = set(base_reseau.get("À améliorer", {}).keys())
    themes_pos_cur  = set(reseau_data.get("Points forts", {}).keys())
    themes_pos_base = set(base_reseau.get("Points forts", {}).keys())

    nouveaux_neg   = sorted(themes_neg_cur  - themes_neg_base)
    themes_resolus = sorted(themes_neg_base - themes_neg_cur)
    nouveaux_pos   = sorted(themes_pos_cur  - themes_pos_base)

    reseau_data["_delta"] = {
        "periode_reference":        base_reseau.get("periode", "baseline"),
        "note_baseline":            note_base,
        "note_delta":               round(note_cur - note_base, 2) if (note_cur and note_base) else None,
        "tendance_globale":         _delta_tendance(note_cur, note_base),
        "pct_pos_delta":            round(
            sg_cur.get("pct_positifs", 0) - sg_base.get("pct_positifs", 0), 1
        ),
        "pct_neg_delta":            round(
            sg_cur.get("pct_negatifs", 0) - sg_base.get("pct_negatifs", 0), 1
        ),
        "nouveaux_themes_negatifs": nouveaux_neg,
        "themes_negatifs_resolus":  themes_resolus,
        "nouveaux_themes_positifs": nouveaux_pos,
    }

    # ── Delta par établissement ──────────────────────────────────────────
    base_etabs = base_resume.get("etablissements", {})

    def _find_base_etab(addr: str) -> dict:
        """Correspondance exacte, puis partielle sur le 1er segment (nom)."""
        if addr in base_etabs:
            return base_etabs[addr]
        nom_cur = addr.split(",")[0].strip().lower()
        for base_addr, data in base_etabs.items():
            if nom_cur in base_addr.lower():
                return data
        return None

    for addr, etab_data in resume_data.get("etablissements", {}).items():
        note_etab_cur = etab_data.get("note_moyenne")
        base_etab     = _find_base_etab(addr)

        if base_etab is None:
            etab_data["_delta"] = {
                "statut":        "nouveau",
                "note_baseline": None,
                "note_delta":    None,
                "tendance":      "nouveau",
            }
            continue

        note_etab_base = base_etab.get("note_moyenne")
        etab_data["_delta"] = {
            "statut":        "existant",
            "note_baseline": note_etab_base,
            "note_delta":    round(note_etab_cur - note_etab_base, 2)
                             if (note_etab_cur and note_etab_base) else None,
            "tendance":      _delta_tendance(note_etab_cur, note_etab_base),
        }

    n_nouv  = len(nouveaux_neg)
    n_resol = len(themes_resolus)
    print(
        f"✅ Delta appliqué : note {note_base} → {note_cur} "
        f"| {n_nouv} nouveaux thèmes négatifs, {n_resol} résolus"
    )

def _delta_tendance(note_cur, note_base) -> str:
    if note_cur is None or note_base is None:
        return "inconnu"
    diff = note_cur - note_base
    if diff > 0.15: return "amélioration"
    if diff < -0.15: return "dégradation"
    return "stable"

def _enrich_with_delta(reseau_data, resume_data, baseline_reseau_path, baseline_resume_path=None):
    try:
        with open(baseline_reseau_path, encoding="utf-8") as f:
            base_reseau = json.load(f)
    except Exception as e:
        print(f"⚠️  Baseline réseau introuvable ou invalide : {e}")
        return
    base_resume = {}
    if baseline_resume_path and os.path.exists(baseline_resume_path):
        try:
            with open(baseline_resume_path, encoding="utf-8") as f:
                base_resume = json.load(f)
        except Exception as e:
            print(f"⚠️  Baseline résumé introuvable ou invalide : {e}")
    sg_cur = reseau_data.get("sentiment_global", {})
    sg_base = base_reseau.get("sentiment_global", {})
    note_cur = sg_cur.get("note_moyenne")
    note_base = sg_base.get("note_moyenne")
    themes_neg_cur = set(reseau_data.get("À améliorer", {}).keys())
    themes_neg_base = set(base_reseau.get("À améliorer", {}).keys())
    themes_pos_cur = set(reseau_data.get("Points forts", {}).keys())
    themes_pos_base = set(base_reseau.get("Points forts", {}).keys())
    nouveaux_neg = sorted(themes_neg_cur - themes_neg_base)
    themes_resolus = sorted(themes_neg_base - themes_neg_cur)
    nouveaux_pos = sorted(themes_pos_cur - themes_pos_base)
    reseau_data["_delta"] = {
        "periode_reference": base_reseau.get("periode", "baseline"),
        "note_baseline": note_base,
        "note_delta": round(note_cur - note_base, 2) if (note_cur and note_base) else None,
        "tendance_globale": _delta_tendance(note_cur, note_base),
        "pct_pos_delta": round(sg_cur.get("pct_positifs", 0) - sg_base.get("pct_positifs", 0), 1),
        "pct_neg_delta": round(sg_cur.get("pct_negatifs", 0) - sg_base.get("pct_negatifs", 0), 1),
        "nouveaux_themes_negatifs": nouveaux_neg,
        "themes_negatifs_resolus": themes_resolus,
        "nouveaux_themes_positifs": nouveaux_pos,
    }
    base_etabs = base_resume.get("etablissements", {})
    def _find_base_etab(addr: str) -> dict:
        if addr in base_etabs:
            return base_etabs[addr]
        nom_cur = addr.split(",")[0].strip().lower()
        for base_addr, data in base_etabs.items():
            if nom_cur in base_addr.lower():
                return data
        return None
    for addr, etab_data in resume_data.get("etablissements", {}).items():
        note_etab_cur = etab_data.get("note_moyenne")
        base_etab = _find_base_etab(addr)
        if base_etab is None:
            etab_data["_delta"] = {"statut": "nouveau", "note_baseline": None, "note_delta": None, "tendance": "nouveau"}
            continue
        note_etab_base = base_etab.get("note_moyenne")
        etab_data["_delta"] = {
            "statut": "existant",
            "note_baseline": note_etab_base,
            "note_delta": round(note_etab_cur - note_etab_base, 2) if (note_etab_cur and note_etab_base) else None,
            "tendance": _delta_tendance(note_etab_cur, note_etab_base),
        }
    n_nouv = len(nouveaux_neg)
    n_resol = len(themes_resolus)
    print(f"✅ Delta appliqué : note {note_base} → {note_cur} | {n_nouv} nouveaux thèmes négatifs, {n_resol} résolus")

# =============================================================
# M5 — Résumés narratifs + RECOMMANDATIONS PARALLÈLES
# =============================================================
def milestone5_resume(df, df_absa, rating_stats=None):
    print("\n" + "═"*60)
    print(f"  MILESTONE 5 — Résumés narratifs + RECOMMANDATIONS (DeepSeek, {DEEPSEEK_MAX_WORKERS} workers)")
    print("═"*60)
    if not DEEPSEEK_API_KEY:
        print("⚠️  DEEPSEEK_API_KEY manquante — résumés ignorés")
        return {}
    MAX_AVIS_PAR_ADRESSE = 20
    result = {"reseau": {}, "etablissements": {}}
    adresses = df["adresse"].unique()
    def _resume_adresse(adresse: str) -> tuple:
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=LLM_BASE_URL)
        avis_adresse = df[df["adresse"] == adresse]["text"].tolist()
        echantillon = avis_adresse[:MAX_AVIS_PAR_ADRESSE]
        avis_str = "\n".join(f"- {a}" for a in echantillon)
        neg_aspects = df_absa[(df_absa["adresse"] == adresse) & (df_absa["sentiment"] == "negatif")]
        top_problems = neg_aspects["subtheme"].value_counts().head(3).index.tolist()
        problems_str = ", ".join(top_problems) if top_problems else "aucun problème majeur"
        prompt = f"""Tu es un analyste spécialisé en expérience client pour le secteur {SECTEUR}.

Voici un échantillon de {len(echantillon)} avis clients pour l'établissement : « {adresse} »

{avis_str}

Problèmes récurrents identifiés automatiquement : {problems_str}.

Rédige une analyse très courte (3 phrases maximum) en langage simple, direct et factuel.
Commence par les points négatifs ou les problèmes mentionnés par les clients, puis les points positifs seulement s'ils sont vraiment remarquables.
Sois concis et utile pour un responsable qui doit décider des actions à mener.

RÈGLES DE TON STRICTES :
- Rapporte les faits tels que les clients les décrivent : "Des clients signalent X", "Plusieurs avis mentionnent Y".
- N'émets AUCUN jugement de valeur sur l'établissement.
- INTERDIT : "grave", "catastrophique", "désastreux", "scandaleux", "inacceptable", "choquant", "honteux".
- CORRECT : "Des clients signalent des livraisons en retard." — INCORRECT : "Les retards de livraison sont un problème grave."
- Pas d'adverbes d'intensité inutiles : pas de "massivement", "fortement", "très sérieusement".

Ensuite, fournis une recommandation actionnable (une phrase) :
- Si tous les avis sont globalement positifs (aucun problème récurrent), la recommandation doit être : "Mettre en place une demande systématique d'avis clients après chaque visite."
- Sinon, la recommandation doit cibler précisément le ou les problème(s) à corriger (ex: "Former le personnel à la gestion des commandes en ligne.").

Retourne UNIQUEMENT un JSON valide avec les clés :
- "resume"         : l'analyse demandée (3 phrases max, factuelle)
- "points_cles"    : liste de exactement 3 points clés factuels (chaque point commence par "Des clients mentionnent..." ou "Plusieurs avis signalent...")
- "tendance"       : "positive", "mitigée", ou "négative"
- "recommandation" : la recommandation actionnable (une phrase)
"""
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL, messages=[{"role": "user", "content": prompt}],
                temperature=0.3, max_tokens=600,
            )
            raw = re.sub(r"```json|```", "", resp.choices[0].message.content.strip()).strip()
            parsed = json.loads(raw)
            note_moy_addr = rating_stats.get("note_par_adresse", {}).get(adresse) if rating_stats else None
            tendance_addr = ("positive" if note_moy_addr and note_moy_addr >= 4 else "mitigée" if note_moy_addr and note_moy_addr >= 3 else "négative")
            entry = {
                "resume": parsed.get("resume", ""),
                "points_cles": parsed.get("points_cles", []),
                "tendance": tendance_addr,
                "recommandation": parsed.get("recommandation", "Aucune recommandation spécifique."),
                "note_moyenne": round(float(note_moy_addr), 2) if note_moy_addr else None,
                "nb_avis_analyses": len(echantillon),
            }
            return adresse, entry, True
        except Exception as e:
            return adresse, {
                "resume": "Pas assez de données pour un résumé.",
                "points_cles": [],
                "tendance": "mitigée",
                "recommandation": "Analyse impossible, fournir plus d'avis.",
                "error": str(e),
            }, False
    resumes_par_adresse = []
    with ThreadPoolExecutor(max_workers=DEEPSEEK_MAX_WORKERS) as executor:
        future_map = {executor.submit(_resume_adresse, adr): adr for adr in adresses}
        for fut in as_completed(future_map):
            adresse, entry, ok = fut.result()
            result["etablissements"][adresse] = entry
            status = entry.get("tendance", "?")
            icon = "✅" if ok else "⚠️ "
            print(f"  {icon} {adresse[:60]}  → {status}")
            if ok:
                resumes_par_adresse.append(f"Établissement « {adresse} » ({status}) :\n{entry['resume']}")
    total_etabs = len(adresses)
    neg_themes_by_etab = defaultdict(set)
    for adr in adresses:
        neg_themes = df_absa[(df_absa["adresse"] == adr) & (df_absa["sentiment"] == "negatif")]["subtheme"].unique()
        for theme in neg_themes:
            neg_themes_by_etab[theme].add(adr)
    theme_stats = []
    for theme, etabs_set in neg_themes_by_etab.items():
        count = len(etabs_set)
        pct = count / total_etabs * 100
        theme_stats.append(f"{theme} ({count}/{total_etabs} établissements, {pct:.0f}%)")
    theme_stats_str = ", ".join(theme_stats) if theme_stats else "aucun problème détecté"
    note_moy_reseau = rating_stats.get("note_moyenne_reseau") if rating_stats else None
    laggards = []
    if note_moy_reseau is not None:
        for addr, data in result["etablissements"].items():
            note_etab = data.get("note_moyenne")
            if note_etab is not None and note_etab < note_moy_reseau:
                name = addr.split(",")[0].strip()
                laggards.append((name, note_etab))
        laggards.sort(key=lambda x: x[1])
    laggards_list = "\n".join([f"- {name} ({note:.1f}/5)" for name, note in laggards[:10]]) if laggards else "Aucun"
    if resumes_par_adresse:
        note_moy_reseau = rating_stats.get("note_moyenne_reseau") if rating_stats else None
        note_moy_display = f"{note_moy_reseau:.1f}" if note_moy_reseau is not None else "N/D"
        pct_pos_reseau = df_absa.groupby('sentiment').size().get('positif', 0) / len(df_absa) * 100 if len(df_absa) > 0 else 0
        excl = rating_stats.get("exclusions", {}) if rating_stats else {}
        nb_brut = excl.get("nb_avis_brut", 0)
        nb_analyses = excl.get("nb_analyses", len(df))
        nb_exclus_total = excl.get("nb_total_exclus", 0)
        pct_exclus = excl.get("pct_exclus", 0.0)
        detail_excl = excl.get("detail", {})
        nb_notes_manq = excl.get("nb_notes_manquantes", 0)
        contexte_qualite = ""
        if nb_exclus_total > 0:
            lignes = []
            if detail_excl.get("suspects", 0) > 0:
                raisons = detail_excl.get("raisons_suspects", [])
                lignes.append(f"  - {detail_excl['suspects']} avis suspects exclus" + (f" ({', '.join(raisons)})" if raisons else ""))
            if detail_excl.get("texte_vide", 0) > 0:
                lignes.append(f"  - {detail_excl['texte_vide']} avis sans texte ignorés")
            if detail_excl.get("dates_illisibles", 0) > 0:
                lignes.append(f"  - {detail_excl['dates_illisibles']} dates illisibles (chronologie incomplète)")
            if detail_excl.get("hors_plage_dates", 0) > 0:
                lignes.append(f"  - {detail_excl['hors_plage_dates']} avis hors plage de dates")
            if lignes:
                contexte_qualite = f"\n⚠️  Qualité des données : sur {nb_brut} avis dans le fichier source, seulement {nb_analyses} ont été analysés ({pct_exclus}% exclus) :\n" + "\n".join(lignes)
                if nb_notes_manq > 0:
                    contexte_qualite += f"\n  - {nb_notes_manq} avis sans note (notation incomplète)"
        etabs_problemes = []
        for adr, data in result["etablissements"].items():
            if data.get("tendance") in ("négative", "mitigée"):
                note = data.get("note_moyenne", "?")
                neg_sub = df_absa[(df_absa["adresse"] == adr) & (df_absa["sentiment"] == "negatif")]["subtheme"].value_counts().head(2).index.tolist()
                etabs_problemes.append(f"- {adr[:70]} (note {note}/5) : {', '.join(neg_sub) if neg_sub else 'aucun problème identifié'}")
        prompt_reseau = f"""Tu es un analyste spécialisé en expérience client pour le secteur {SECTEUR}.

Voici les résumés de chaque établissement :
{chr(10).join(resumes_par_adresse)}

Données clés du réseau :
- Note moyenne : {note_moy_display}/5 sur {total_etabs} établissements
- {pct_pos_reseau:.0f}% d'avis positifs
- Problèmes récurrents (thèmes négatifs) et leur fréquence par établissement :
  {theme_stats_str}

Établissements sous la moyenne globale :
{laggards_list}

Rédige un résumé global de 4 phrases maximum, dans un langage simple, direct.
Commence par les problèmes à régler, en utilisant des chiffres précis (ex: 'le thème X concerne Y établissements sur Z').
Ne dis pas 'plusieurs établissements' : donne des chiffres exacts.
Puis mentionne les points positifs si nécessaire.
Sépare clairement la partie négative de la partie positive par un saut de ligne (\\n).

Ensuite, propose **deux ou trois recommandations actionnables** pour améliorer le réseau.
Chaque recommandation doit être concrète, courte, et citer des établissements spécifiques si possible.
Les recommandations doivent s'appuyer sur les données fournies (notes, thèmes, établissements sous la moyenne).

Retourne UNIQUEMENT un JSON avec :
- "resume"           : le paragraphe (4 phrases max, avec saut de ligne)
- "points_cles"      : 3 observations transversales (une phrase simple par point)
- "tendance"         : "positive", "mitigée", ou "négative"
- "recommandations"  : une chaîne de texte contenant les recommandations sous forme de puces
  (ex: "• Revoir la gestion des réclamations (concerne 3 établissements).\\n• Former le personnel à l'accueil à Brossard.")
"""
        try:
            client_r = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=LLM_BASE_URL)
            resp = client_r.chat.completions.create(
                model=LLM_MODEL, messages=[{"role": "user", "content": prompt_reseau}],
                temperature=0.3, max_tokens=700,
            )
            raw = re.sub(r"```json|```", "", resp.choices[0].message.content.strip()).strip()
            parsed = json.loads(raw)
            tendance_reseau = ("positive" if note_moy_reseau is not None and note_moy_reseau >= 4 else "mitigée" if note_moy_reseau is not None and note_moy_reseau >= 3 else "négative")
            result["reseau"] = {
                "resume": parsed.get("resume", ""),
                "points_cles": parsed.get("points_cles", []),
                "tendance": tendance_reseau,
                "recommandation": parsed.get("recommandations", "Aucune recommandation spécifique."),
                "note_moyenne": round(float(note_moy_reseau), 2) if note_moy_reseau else None,
                "nb_etablissements": len(adresses),
            }
        except Exception as e:
            print(f"  ⚠️  Échec résumé réseau : {e}")
            result["reseau"] = {
                "resume": "Résumé réseau non disponible.",
                "points_cles": [],
                "tendance": "mitigée",
                "recommandation": "Analyse réseau impossible – vérifier la connexion API.",
            }
    return result

def _save_metrics(secteur, nb_avis_fichier, nb_avis_analyses, df_absa, rating_stats, timings, absa_meta, output_dir, gpu_available, device_str, force_cpu_flag=False, base_name=None):
    import datetime, math
    n_aspects = len(df_absa)
    n_avis_couverts = df_absa["avis_idx"].nunique()
    n_fallback = absa_meta.get("n_fallback", 0)
    n_appels = absa_meta.get("n_appels", 0)
    batch_size = absa_meta.get("batch_size", 20)
    workers = absa_meta.get("workers", DEEPSEEK_MAX_WORKERS)
    total_s = timings.get("total", 0)
    m1_s = timings.get("m1", 0)
    m2_s = timings.get("m2", 0)
    m3m4_s = timings.get("m3m4", 0)
    m5_s = timings.get("m5", 0)
    export_s = timings.get("export", 0)
    taux_succes = round((1 - n_fallback / max(nb_avis_analyses, 1)) * 100, 1)
    couverture = round(n_avis_couverts / max(nb_avis_analyses, 1) * 100, 1)
    aspects_moy = round(n_aspects / max(nb_avis_analyses, 1), 2)
    n_sous_themes = df_absa["subtheme"].nunique() if "subtheme" in df_absa.columns else 0
    sent_dist = df_absa["sentiment"].value_counts(normalize=True).round(3).to_dict() if "sentiment" in df_absa.columns else {}
    tps_total_par_avis_s = round(total_s / max(nb_avis_analyses, 1), 2)
    tps_absa_par_avis_s = round(m3m4_s / max(nb_avis_analyses, 1), 2)
    tps_moyen_par_batch_s = round(m3m4_s / max(n_appels, 1), 2)
    GPU_FACTOR_EMBED = 4.0
    EMBED_FRACTION_OF_M1 = 0.70
    if gpu_available:
        m1_embed_gpu_s = m1_s * EMBED_FRACTION_OF_M1
        m1_other_gpu_s = m1_s * (1 - EMBED_FRACTION_OF_M1)
        m1_embed_cpu_s = m1_embed_gpu_s * GPU_FACTOR_EMBED
        m1_cpu_estimated_s = m1_embed_cpu_s + m1_other_gpu_s
        total_cpu_estimated_s = total_s - m1_s + m1_cpu_estimated_s
        comparatif = {
            "device_utilise": "GPU (CUDA)", "force_cpu_actif": force_cpu_flag,
            "note": "Temps GPU réels mesurés. Temps CPU estimés (×4 sur embeddings BERTopic).",
            "workers_deepseek": workers,
            "gpu_reel": {"m1_bertopic_s": round(m1_s,1), "m1_bertopic_min": round(m1_s/60,2), "m3m4_absa_s": round(m3m4_s,1), "m5_resume_s": round(m5_s,1), "total_s": round(total_s,1), "total_min": round(total_s/60,2), "tps_par_avis_s": tps_total_par_avis_s},
            "cpu_estime": {"m1_bertopic_s": round(m1_cpu_estimated_s,1), "m1_bertopic_min": round(m1_cpu_estimated_s/60,2), "m3m4_absa_s": round(m3m4_s,1), "m5_resume_s": round(m5_s,1), "total_s": round(total_cpu_estimated_s,1), "total_min": round(total_cpu_estimated_s/60,2), "tps_par_avis_s": round(total_cpu_estimated_s/max(nb_avis_analyses,1),2), "facteur_ralentissement_m1": f"×{GPU_FACTOR_EMBED:.0f} (embeddings uniquement)"},
            "deepseek_api_note": "DeepSeek est une API réseau → même durée CPU et GPU (m3m4+m5 inchangés).",
        }
    else:
        m1_embed_cpu_s = m1_s * EMBED_FRACTION_OF_M1
        m1_other_cpu_s = m1_s * (1 - EMBED_FRACTION_OF_M1)
        m1_embed_gpu_s = m1_embed_cpu_s / GPU_FACTOR_EMBED
        m1_gpu_estimated_s = m1_embed_gpu_s + m1_other_cpu_s
        total_gpu_estimated_s = total_s - m1_s + m1_gpu_estimated_s
        cpu_reason = "FORCE_CPU=True" if force_cpu_flag else "CPU uniquement (pas de GPU CUDA)"
        comparatif = {
            "device_utilise": "CPU", "force_cpu_actif": force_cpu_flag,
            "note": f"Temps CPU réels ({cpu_reason}). GPU estimés (÷{GPU_FACTOR_EMBED:.0f} embeddings).",
            "workers_deepseek": workers,
            "cpu_reel": {"m1_bertopic_s": round(m1_s,1), "m1_bertopic_min": round(m1_s/60,2), "m3m4_absa_s": round(m3m4_s,1), "m5_resume_s": round(m5_s,1), "total_s": round(total_s,1), "total_min": round(total_s/60,2), "tps_par_avis_s": tps_total_par_avis_s},
            "gpu_estime": {"m1_bertopic_s": round(m1_gpu_estimated_s,1), "m1_bertopic_min": round(m1_gpu_estimated_s/60,2), "m3m4_absa_s": round(m3m4_s,1), "m5_resume_s": round(m5_s,1), "total_s": round(total_gpu_estimated_s,1), "total_min": round(total_gpu_estimated_s/60,2), "tps_par_avis_s": round(total_gpu_estimated_s/max(nb_avis_analyses,1),2), "facteur_acceleration_m1": f"÷{GPU_FACTOR_EMBED:.0f} (embeddings uniquement)"},
            "deepseek_api_note": "DeepSeek est une API réseau → même durée CPU et GPU (m3m4+m5 inchangés).",
        }
    overhead_fixe_s = m2_s + m5_s + export_s
    def _proj_cpu(n):
        absa_s = tps_absa_par_avis_s * n
        m1_cpu_s_n = (m1_cpu_estimated_s if gpu_available else m1_s) * (n / max(nb_avis_analyses, 1)) * (math.log(n + 1) / math.log(nb_avis_analyses + 1))
        return round((absa_s + m1_cpu_s_n + overhead_fixe_s), 0)
    projections_cpu = {vol: {"total_s": _proj_cpu(n), "total_min": round(_proj_cpu(n)/60, 1)} for vol, n in [("100_avis",100), ("250_avis",250), ("500_avis",500), ("1000_avis",1000), ("2000_avis",2000)]}
    metrics = {
        "run_info": {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "secteur": secteur, "nb_avis_fichier": nb_avis_fichier, "nb_avis_analyses": nb_avis_analyses, "gpu_disponible": gpu_available or bool(FORCE_CPU and __import__("torch").cuda.is_available()), "device_utilise": device_str, "force_cpu_actif": force_cpu_flag, "workers_deepseek": workers, "bertopic_skip": nb_avis_analyses > BERTOPIC_MAX_DOCS},
        "kpi_precision": {"score_global_pct": taux_succes, "description": "% d'avis analysés sans fallback LLM (100 = parfait)", "taux_succes_llm_pct": taux_succes, "taux_fallback_pct": round(100 - taux_succes,1), "couverture_avis_pct": couverture, "aspects_par_avis": aspects_moy, "sous_themes_detectes": n_sous_themes, "distribution_sentiment": sent_dist},
        "temps_traitement": {"_unite_par_defaut": "secondes (_s) ou minutes (_min) selon le suffixe", "total_s": round(total_s,1), "total_min": round(total_s/60,2), "m1_bertopic_s": round(m1_s,1), "m1_bertopic_min": round(m1_s/60,2), "m2_mapping_s": round(m2_s,1), "m3m4_absa_s": round(m3m4_s,1), "m3m4_absa_min": round(m3m4_s/60,2), "m5_resume_s": round(m5_s,1), "export_s": round(export_s,1), "tps_total_par_avis_s": tps_total_par_avis_s, "tps_absa_par_avis_s": tps_absa_par_avis_s, "tps_moyen_par_batch_s": tps_moyen_par_batch_s, "nb_appels_deepseek": n_appels, "batch_size_utilise": batch_size, "workers_deepseek": workers},
        "comparatif_gpu_cpu": comparatif,
        "volumetrie": {"complexite": "linéaire (DeepSeek O(n) dominant) + O(n·log n) BERTopic mineur", "est_lineaire": True, "base_mesure": f"{nb_avis_analyses} avis en {round(total_s,1)}s ({round(total_s/60,1)} min)", "projections_cpu": projections_cpu, "note": "Projections CPU. DeepSeek (m3m4+m5) = linéaire. BERTopic (m1) = sous-linéaire <500 avis, ignoré au-delà du seuil."},
    }
    os.makedirs(output_dir, exist_ok=True)
    if base_name is None:
        metrics_filename = f"bertopic_{secteur}_5metrics.json"
    else:
        safe_base = re.sub(r'[\\/*?:"<>|]', "_", base_name).strip()
        metrics_filename = f"{safe_base}_metrics.json"
    path = os.path.join(output_dir, metrics_filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)
    return metrics, path

def _get_stopwords() -> list:
    return ["le","la","les","un","une","des","du","de","et","est","en","au","aux","que","qui","je","il","elle","nous","vous","ils","elles","on","ce","se","sa","son","ses","mon","ma","mes","par","pour","sur","dans","avec","très","plus","mais","ou","si","ne","pas","bien","tout","tous","même","cette","cet","ces","toujours","aussi","comme","car","y","leur","leurs","ça","été","avoir","faire","non","rien","sans","the","is","was","and","it","this","that","of","to","in","a","an"]

def aggregate_by_month(df_absa: pd.DataFrame,
                       df_raw: pd.DataFrame = None,
                       month: str = None) -> dict:
    """
    Agrège les résultats pour un mois donné (ex: '2025-03')
    ou tous les mois si month=None.
    Aucune réanalyse — pure agrégation sur df_absa_combined.
    """
    df = df_absa.copy()
    # S'assurer que la colonne 'date' existe
    if "date" not in df.columns:
        if df_raw is not None and "date" in df_raw.columns:
            df = df.merge(df_raw[["avis_idx", "date"]], on="avis_idx", how="left")
        else:
            raise ValueError("Colonne 'date' manquante dans df_absa et df_raw")
    df["mois"] = pd.to_datetime(df["date"], errors="coerce").dt.to_period("M").astype(str)
    if month:
        df = df[df["mois"] == month]
    result = {}
    for mois, grp in df.groupby("mois"):
        n_pos = int((grp["sentiment"] == "positif").sum())
        n_neg = int((grp["sentiment"] == "negatif").sum())
        top_neg = grp[grp["sentiment"] == "negatif"]["subtheme_key"].value_counts().head(5).to_dict()
        top_pos = grp[grp["sentiment"] == "positif"]["subtheme_key"].value_counts().head(5).to_dict()
        result[mois] = {
            "nb_aspects": len(grp),
            "nb_avis_uniques": grp["avis_idx"].nunique(),
            "pct_positifs": round(n_pos / len(grp) * 100, 1) if len(grp) else 0.0,
            "pct_negatifs": round(n_neg / len(grp) * 100, 1) if len(grp) else 0.0,
            "top_themes_negatifs": top_neg,
            "top_themes_positifs": top_pos,
        }
    return result

# =============================================================
# PIPELINE PRINCIPAL
# =============================================================
def run_pipeline(input_file, secteur, max_avis, output_dir, log_fn=print, date_min=None, date_max=None, base_name=None, ids_filepath=None, periode_label=None, baseline_reseau_path=None, baseline_resume_path=None):
    global SECTEUR, MAX_AVIS, OUTPUT_DIR, DATE_MIN, TAXONOMIE
    global DEVICE_STR, DEVICE_INT, GPU_AVAILABLE
    global NLI_BATCH_SIZE, EMOTION_BATCH_SIZE, EMBEDDING_BATCH_SIZE

    log_fn("⏳ Chargement des librairies (torch, bertopic…)")
    _lazy_imports()
    import numpy as _np
    _np.random.seed(RANDOM_SEED)

    DEVICE_STR, DEVICE_INT, GPU_AVAILABLE = setup_device()
    NLI_BATCH_SIZE = 64 if GPU_AVAILABLE else 8
    EMOTION_BATCH_SIZE = 128 if GPU_AVAILABLE else 16
    EMBEDDING_BATCH_SIZE = 256 if GPU_AVAILABLE else 32

    SECTEUR = secteur
    MAX_AVIS = max_avis
    OUTPUT_DIR = output_dir
    DATE_MIN = date_min
    TAXONOMIE = build_taxonomie(SECTEUR)

    t_total = _time.time()
    validate_no_overlap()
    validate_no_semantic_overlap(secteur)

    log_fn(f"\n📋 Taxonomie active pour '{SECTEUR}' :")
    for theme, subs in TAXONOMIE.items():
        log_fn(f"  [{theme}] ({len(subs)}) : {', '.join(subs)}")

    log_fn("\n⏳ Chargement des données…")
    df, rating_stats = load_data(input_file, MAX_AVIS, date_min=date_min, date_max=date_max)

    # =========================================================
    # Gestion du fichier IDs (optionnel) — code inchangé
    # =========================================================
    if ids_filepath and os.path.exists(ids_filepath):
        log_fn(f"\n📂 Chargement fichier IDs : {ids_filepath}")
        try:
            if ids_filepath.lower().endswith('.csv'):
                df_ids = pd.read_csv(ids_filepath, encoding='utf-8-sig')
            else:
                df_ids = pd.read_excel(ids_filepath, sheet_name=0)
            col_candidates_ids = {"etablissement": ["Établissement","établissement","Etablissement","LocationName","locationName","name","Nom"], "rue": ["Adresse","address","street","locationAddress"], "ville": ["Ville","city","locationCity","locationZip"]}
            col_mapping_ids = {}
            for target, candidates in col_candidates_ids.items():
                for col in candidates:
                    if col in df_ids.columns:
                        col_mapping_ids[target] = col
                        break
                else:
                    col_mapping_ids[target] = None
            if col_mapping_ids["etablissement"] is None:
                log_fn("⚠️  Fichier IDs : aucune colonne d'établissement trouvée. Ignoré.")
                rating_stats["etablissements_sans_avis"] = []
            else:
                df_ids["_nom"] = df_ids[col_mapping_ids["etablissement"]].fillna("").astype(str).str.strip()
                df_ids["_rue"] = df_ids[col_mapping_ids["rue"]].fillna("").astype(str).str.strip() if col_mapping_ids["rue"] else ""
                df_ids["_ville"] = df_ids[col_mapping_ids["ville"]].fillna("").astype(str).str.strip() if col_mapping_ids["ville"] else ""
                df_ids["cle_unique"] = df_ids["_nom"] + "|" + df_ids["_rue"] + "|" + df_ids["_ville"]
                df_ids = df_ids.drop_duplicates(subset=["cle_unique"])
                ids_cle_unique = set(df_ids["cle_unique"])
                log_fn(f"   → {len(ids_cle_unique)} établissements uniques (nom+adresse) lus depuis le fichier IDs")
                df_avis_unique = df.drop_duplicates(subset=["etablissement_nom", "adresse_rue", "ville"])
                df_avis_unique["cle_unique"] = df_avis_unique["etablissement_nom"].fillna("").astype(str).str.strip() + "|" + df_avis_unique["adresse_rue"].fillna("").astype(str).str.strip() + "|" + df_avis_unique["ville"].fillna("").astype(str).str.strip()
                avis_cle_unique = set(df_avis_unique["cle_unique"])
                sans_avis_cles = ids_cle_unique - avis_cle_unique
                sans_avis_details = []
                for cle in sans_avis_cles:
                    row = df_ids[df_ids["cle_unique"] == cle].iloc[0]
                    parties = [row["_nom"]]
                    if row["_rue"]:
                        parties.append(row["_rue"])
                    if row["_ville"]:
                        parties.append(row["_ville"])
                    chaine = ", ".join(parties)
                    sans_avis_details.append(chaine)
                rating_stats["etablissements_sans_avis"] = sans_avis_details
                log_fn(f"   → {len(sans_avis_details)} établissements sans avis (sur {len(ids_cle_unique)} total)")
                if sans_avis_details:
                    log_fn(f"      Exemples : {sans_avis_details[:3]}...")
        except Exception as e:
            log_fn(f"⚠️  Erreur lors du chargement du fichier IDs : {e}")
            rating_stats["etablissements_sans_avis"] = []
    else:
        rating_stats["etablissements_sans_avis"] = []

    # =============================================================
    # NOUVEAU : Gestion incrémentale
    # =============================================================
    # Générer l'ID unique pour chaque avis du fichier courant
    df["avis_id"] = df.apply(make_avis_id, axis=1)

    # Dossier client
    client_key = re.sub(r'[^\w]', '_', f"{secteur}_{base_name or 'default'}")
    client_dir = get_client_dir(output_dir, client_key)
    log_fn(f"📁 Dossier client utilisé : {client_dir}")

    # Charger l'historique
    df_absa_existing, already_seen = load_existing_analyses(client_dir)
    log_fn(f"📊 Historique chargé : {len(df_absa_existing)} aspects, {len(already_seen)} avis déjà vus")

    # Séparer nouveaux vs déjà vus
    df_new = df[~df["avis_id"].isin(already_seen)].copy()
    df_already = df[df["avis_id"].isin(already_seen)].copy()

    log_fn(f"📦 {len(df_already)} avis déjà analysés (récupérés) | {len(df_new)} nouveaux à traiter")

    # On conserve l'original complet pour les métriques et l'export
    df_original_complet = df.copy()

    # Variables qui seront utilisées pour l'export
    topic_model = None
    resume = {}
    df_absa_combined = df_absa_existing  # par défaut, l'existant
    absa_meta = {"n_fallback": 0, "n_appels": 0, "batch_size": 0, "workers": 0}
    timings = {}
    _absa_meta = absa_meta  # pour la sauvegarde des métriques

    if len(df_new) == 0:
        log_fn("✅ Aucun nouvel avis — agrégation depuis la base existante uniquement")
        # On ne va pas réexécuter les étapes lourdes
        # On va quand même charger les résumés ? Non, on les a déjà dans l'historique ? On peut les recréer ?
        # On garde resume vide, on pourra le regénérer plus tard si besoin
        # On passe à l'export avec df_absa_existing et df_original_complet
        # Pas de BERTopic, pas de DeepSeek
        timings["m1"] = 0
        timings["m2"] = 0
        timings["m3m4"] = 0
        timings["m5"] = 0
        # On notera que l'export se fera avec l'historique existant
    else:
        log_fn(f"🔄 Traitement de {len(df_new)} nouveaux avis...")
        # On va exécuter le pipeline sur df_new (uniquement les nouveaux)
        df = df_new  # on remplace df pour les étapes suivantes

        # ---- Préparation BERTopic ----
        df["text_bertopic"] = df["text"].apply(clean_for_bertopic)
        df["text_light"] = df["text"].apply(clean_light)
        n_avant = len(df)
        df_bert = df.copy()
        df_bert["text_bertopic"] = df_bert["text_bertopic"].apply(lambda x: str(x).strip() if isinstance(x, str) else "")
        df_bert = df_bert[df_bert["text_bertopic"].str.len() > 0].copy()
        n_exclus = n_avant - len(df_bert)
        if n_exclus > 0:
            log_fn(f"   ℹ️  {n_exclus} avis trop courts exclus du clustering BERTopic")
        docs = [str(t) for t in df_bert["text_bertopic"].tolist() if isinstance(t, str) and t.strip()]

        MIN_BERTOPIC_DOCS = 20
        if len(docs) > BERTOPIC_MAX_DOCS:
            log_fn(f"\n⚡ {len(docs)} avis > seuil {BERTOPIC_MAX_DOCS} — BERTopic ignoré…")
            df["theme_global"] = "Non classifié"
            df_bert["theme_global"] = "Non classifié"
            timings["m1"] = 0
            timings["m2"] = 0
        elif len(docs) < MIN_BERTOPIC_DOCS:
            log_fn(f"\n⚡ {len(docs)} avis < seuil {MIN_BERTOPIC_DOCS} — BERTopic ignoré (volume insuffisant)")
            df["theme_global"] = "Non classifié"
            df_bert["theme_global"] = "Non classifié"
            timings["m1"] = 0
            timings["m2"] = 0
        else:
            if not docs:
                raise RuntimeError("Aucun avis valide après nettoyage — vérifier le fichier Excel.")
            log_fn(f"   → {len(docs)}/{n_avant} avis envoyés à BERTopic | {n_avant} traités par DeepSeek")
            log_fn("\n⏳ M1 — BERTopic…")
            t = _time.time()
            topic_model, topics, embeddings, probs = milestone1_extract_topics(docs)
            timings["m1"] = _time.time() - t
            log_fn(f"⏱  M1 terminé : {timings['m1']:.1f}s ({timings['m1']/60:.2f} min)")

            log_fn("\n⏳ M2 — Validation topics (DeepSeek)…")
            t = _time.time()
            df_bert, topic_to_taxonomy = milestone2_llm_map_topics(topic_model, topics, df_bert)
            timings["m2"] = _time.time() - t
            log_fn(f"⏱  M2 terminé : {timings['m2']:.1f}s")
            df["theme_global"] = df_bert["theme_global"].reindex(df.index).fillna("Non classifié")

        # ---- ABSA sur les nouveaux ----
        df_absa_input = df.copy()
        df_absa_input["text"] = df_absa_input["text_light"]
        log_fn(f"\n⏳ M3+M4 — Analyse ABSA parallèle (DeepSeek, {DEEPSEEK_MAX_WORKERS} workers)…")
        t = _time.time()
        df_absa, _absa_meta = milestone3_4_absa_nli(df_absa_input)
        if 'avis_idx' not in df_absa.columns:
            df_absa = df_absa.reset_index().rename(columns={'index': 'avis_idx'})
        timings["m3m4"] = _time.time() - t
        log_fn(f"⏱  M3+M4 terminé : {timings['m3m4']:.1f}s ({timings['m3m4']/60:.2f} min)")

        log_fn("⏳ Normalisation des descriptions courtes…")
        df_absa = normalize_descriptions_in_df(df_absa)

        if "emotion" in df_absa.columns:
            log_fn("\n→ Distribution des émotions :")
            log_fn(df_absa["emotion"].value_counts().to_string())

        # ---- M5 Résumés (sur les nouveaux) ----
        log_fn(f"\n⏳ M5 — Résumés narratifs + recommandations (DeepSeek, {DEEPSEEK_MAX_WORKERS} workers)…")
        t = _time.time()
        resume = milestone5_resume(df, df_absa, rating_stats)  # df = df_new
        timings["m5"] = _time.time() - t
        log_fn(f"⏱  M5 terminé : {timings['m5']:.1f}s")

        # ---- Sauvegarde incrémentale ----
        df_absa_new = df_absa
        save_incremental(client_dir, df_new, df_absa_new)

        # Combiner avec l'historique pour l'export
        df_absa_combined = pd.concat([df_absa_existing, df_absa_new], ignore_index=True)

        # On garde les métriques
        absa_meta = _absa_meta

        log_fn(f"📊 df_absa_combined final : {len(df_absa_combined)} aspects")

    # =============================================================
    # EXPORT FINAL (avec tout l'historique)
    # =============================================================
    log_fn("\n⏳ Export des résultats…")
    t = _time.time()
    export_results(
        df_absa_combined,          # on passe l'historique complet
        topic_model,               # topic_model peut être None si aucun nouveau
        df_original_complet,       # l'original complet pour les notes
        resume,                    # résumé des nouveaux (ou vide)
        rating_stats,              # statistiques du fichier courant (contient les notes)
        base_name=base_name,
        periode_label=periode_label,
        baseline_reseau_path=baseline_reseau_path,
        baseline_resume_path=baseline_resume_path
    )
    timings["export"] = _time.time() - t

    # Optionnel : générer les agrégations mensuelles
    if not df_absa_combined.empty:
        try:
            monthly_agg = aggregate_by_month(df_absa_combined, df_original_complet)
            if monthly_agg:
                safe_base = re.sub(r'[\\/*?:"<>|]', "_", base_name or f"bertopic_{secteur}")
                monthly_path = os.path.join(output_dir, f"{safe_base}_monthly.json")
                with open(monthly_path, "w", encoding="utf-8") as f:
                    json.dump(monthly_agg, f, ensure_ascii=False, indent=4)
                log_fn(f"✅ Agrégations mensuelles sauvegardées : {monthly_path}")
        except Exception as e:
            log_fn(f"⚠️  Erreur lors de l'export mensuel : {e}")

    elapsed = _time.time() - t_total
    timings["total"] = elapsed

    # Sauvegarde des métriques de performance
    metrics, metrics_path = _save_metrics(
        secteur=SECTEUR,
        nb_avis_fichier=rating_stats.get("nb_avis_total", len(df_original_complet)),
        nb_avis_analyses=len(df_original_complet),  # on considère tous les avis du fichier
        df_absa=df_absa_combined,
        rating_stats=rating_stats,
        timings=timings,
        absa_meta=absa_meta,
        output_dir=output_dir,
        gpu_available=GPU_AVAILABLE,
        device_str=DEVICE_STR,
        force_cpu_flag=FORCE_CPU,
        base_name=base_name
    )

    log_fn(f"\n🎉 Pipeline terminé en {elapsed:.1f}s ({elapsed/60:.1f} min)")
    log_fn(f"  📁 Dossier de sortie : {output_dir}")
    log_fn(f"  Device utilisé : {DEVICE_STR.upper()}" + (" (FORCE_CPU=True)" if FORCE_CPU else ""))
    log_fn(f"  Workers DeepSeek : {DEEPSEEK_MAX_WORKERS}")
    log_fn(f"\n📊 KPI précision : {metrics['kpi_precision']['score_global_pct']}%  | {len(df_original_complet)} avis en {round(elapsed/60, 1)} min  | {metrics['temps_traitement']['tps_absa_par_avis_s']}s/avis (ABSA)")
    if GPU_AVAILABLE:
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        log_fn(f"\n  VRAM : {allocated:.2f} GB allouée / {reserved:.2f} GB réservée")

def compare_periodes(current_reseau_path, current_resume_path, baseline_reseau_path, baseline_resume_path, output_dir, log_fn=print):
    import json, os, datetime
    log_fn("📊 Comparaison des périodes...")
    with open(current_reseau_path, encoding='utf-8') as f:
        current = json.load(f)
    with open(baseline_reseau_path, encoding='utf-8') as f:
        baseline = json.load(f)
    current_periode = current.get("periode", "Période actuelle")
    baseline_periode = baseline.get("periode", "Période précédente")
    sg_cur = current.get("sentiment_global", {})
    sg_base = baseline.get("sentiment_global", {})
    note_cur = sg_cur.get("note_moyenne", 0)
    note_base = sg_base.get("note_moyenne", 0)
    pct_pos_cur = sg_cur.get("pct_positifs", 0)
    pct_pos_base = sg_base.get("pct_positifs", 0)
    pct_neg_cur = sg_cur.get("pct_negatifs", 0)
    pct_neg_base = sg_base.get("pct_negatifs", 0)
    themes_cur = set(current.get("À améliorer", {}).keys())
    themes_base = set(baseline.get("À améliorer", {}).keys())
    nouveaux_themes = sorted(themes_cur - themes_base)
    themes_resolus = sorted(themes_base - themes_cur)
    sans_avis_cur = set(current.get("etablissements_sans_avis", []))
    sans_avis_base = set(baseline.get("etablissements_sans_avis", []))
    nouveaux_sans_avis = sorted(sans_avis_cur - sans_avis_base)
    disparus_sans_avis = sorted(sans_avis_base - sans_avis_cur)
    evolution_etabs = {}
    if current_resume_path and os.path.exists(current_resume_path) and baseline_resume_path and os.path.exists(baseline_resume_path):
        with open(current_resume_path, encoding='utf-8') as f:
            cur_resume = json.load(f)
        with open(baseline_resume_path, encoding='utf-8') as f:
            base_resume = json.load(f)
        cur_etabs = cur_resume.get("etablissements", {})
        base_etabs = base_resume.get("etablissements", {})
        all_adresses = set(cur_etabs.keys()) | set(base_etabs.keys())
        for addr in all_adresses:
            cur_note = cur_etabs.get(addr, {}).get("note_moyenne")
            base_note = base_etabs.get(addr, {}).get("note_moyenne")
            if cur_note is not None and base_note is not None:
                evolution_etabs[addr] = {"nom": cur_etabs.get(addr, {}).get("nom", addr.split(",")[0].strip()), "note_precedente": base_note, "note_actuelle": cur_note, "delta": round(cur_note - base_note, 2)}
    result = {"periode_actuelle": current_periode, "periode_baseline": baseline_periode, "date_analyse": datetime.datetime.now().isoformat(), "indicateurs_globaux": {"note_moyenne": {"precedent": note_base, "actuel": note_cur, "delta": round(note_cur - note_base, 2)}, "pct_positifs": {"precedent": pct_pos_base, "actuel": pct_pos_cur, "delta": round(pct_pos_cur - pct_pos_base, 1)}, "pct_negatifs": {"precedent": pct_neg_base, "actuel": pct_neg_cur, "delta": round(pct_neg_cur - pct_neg_base, 1)}}, "nouveaux_themes_ameliorer": nouveaux_themes, "themes_resolus": themes_resolus, "etablissements_sans_avis": {"nouveaux": nouveaux_sans_avis, "resolus": disparus_sans_avis}, "evolution_par_etablissement": evolution_etabs}
    out_file = os.path.join(output_dir, f"comparaison_{os.path.basename(current_reseau_path).replace('_reseau.json', '')}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
    log_fn(f"✅ Comparaison sauvegardée : {out_file}")
    return result

# =============================================================
# INTERFACE GRAPHIQUE
# =============================================================
def run_interface():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import threading
    root = tk.Tk()
    root.title("Analyse d'avis clients — Pipeline v5.6")
    root.geometry("850x820")
    root.resizable(False, False)
    canvas_main = tk.Canvas(root, borderwidth=0, highlightthickness=0)
    vscroll = tk.Scrollbar(root, orient="vertical", command=canvas_main.yview)
    canvas_main.configure(yscrollcommand=vscroll.set)
    scrollable_frame = tk.Frame(canvas_main, bg="#f5f5f5")
    canvas_main.pack(side="left", fill="both", expand=True)
    vscroll.pack(side="right", fill="y")
    canvas_main.create_window((0, 0), window=scrollable_frame, anchor="nw")
    def _on_frame_configure(event):
        canvas_main.configure(scrollregion=canvas_main.bbox("all"))
    scrollable_frame.bind("<Configure>", _on_frame_configure)
    def _on_mousewheel(event):
        if event.num == 4:
            canvas_main.yview_scroll(-1, "units")
        elif event.num == 5:
            canvas_main.yview_scroll(1, "units")
        else:
            canvas_main.yview_scroll(int(-1 * (event.delta / 120)), "units")
    canvas_main.bind_all("<MouseWheel>", _on_mousewheel)
    canvas_main.bind_all("<Button-4>", _on_mousewheel)
    canvas_main.bind_all("<Button-5>", _on_mousewheel)
    FONT_LABEL = ("Segoe UI", 10)
    FONT_TITLE = ("Segoe UI", 12, "bold")
    BG = "#f5f5f5"
    BTN_GREEN = "#2e7d32"
    BTN_BROWSE = "#1565c0"
    F = scrollable_frame
    r = 0
    def lbl(text, **kw): return tk.Label(F, text=text, font=FONT_LABEL, bg=BG, **kw)
    def entry(w=42): return tk.Entry(F, width=w, font=FONT_LABEL)
    def browse_btn(cmd): return tk.Button(F, text="Parcourir", font=FONT_LABEL, bg=BTN_BROWSE, fg="white", command=cmd, relief="flat", padx=8)
    def hint(text): return tk.Label(F, text=text, font=("Segoe UI", 8), fg="#777", bg=BG)
    tk.Label(F, text="Analyse d'avis clients — v5.6", font=FONT_TITLE, bg=BG).grid(row=r, column=0, columnspan=3, pady=(16,8)); r+=1
    lbl("Fichier Excel :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_fichier = entry()
    entry_fichier.grid(row=r, column=1, padx=4, pady=6)
    def browse_file():
        p = filedialog.askopenfilename(filetypes=[("Excel/CSV","*.xlsx *.xls *.csv")])
        if p: entry_fichier.delete(0,tk.END); entry_fichier.insert(0,p)
    browse_btn(browse_file).grid(row=r, column=2, padx=8); r+=1
    lbl("Dossier de sortie :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_output = entry()
    entry_output.insert(0, ".")
    entry_output.grid(row=r, column=1, padx=4, pady=6)
    def browse_output():
        p = filedialog.askdirectory()
        if p: entry_output.delete(0,tk.END); entry_output.insert(0,p)
    browse_btn(browse_output).grid(row=r, column=2, padx=8); r+=1
    lbl("Secteur :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    combo_secteur = ttk.Combobox(F, values=sorted(SECTOR_EXTENSIONS.keys()), state="readonly", font=FONT_LABEL, width=30)
    combo_secteur.set("pizzeria")
    combo_secteur.grid(row=r, column=1, padx=4, pady=6, sticky="w"); r+=1
    lbl("Nom de base des fichiers :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_basename = entry(30)
    entry_basename.grid(row=r, column=1, padx=4, pady=6, sticky="w")
    hint("(vide = 'bertopic_{secteur}')").grid(row=r, column=2, sticky="w"); r+=1
    lbl("Nb max d'avis :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_max = entry(10); entry_max.insert(0, "0")
    entry_max.grid(row=r, column=1, padx=4, pady=6, sticky="w")
    hint("(0 = tous)").grid(row=r, column=2, sticky="w"); r+=1
    lbl("Date minimale :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_date_min = entry(15)
    entry_date_min.grid(row=r, column=1, padx=4, pady=6, sticky="w")
    hint("(AAAA-MM-JJ, vide = aucun)").grid(row=r, column=2, sticky="w"); r+=1
    lbl("Date maximale :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_date_max = entry(15)
    entry_date_max.grid(row=r, column=1, padx=4, pady=6, sticky="w")
    hint("(AAAA-MM-JJ, vide = aucun)").grid(row=r, column=2, sticky="w"); r+=1
    lbl("Workers DeepSeek :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_workers = entry(6); entry_workers.insert(0, str(DEEPSEEK_MAX_WORKERS))
    entry_workers.grid(row=r, column=1, padx=4, pady=6, sticky="w")
    hint("(4–16 recommandé)").grid(row=r, column=2, sticky="w"); r+=1
    lbl("Seuil BERTopic :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_bertopic_max = entry(8); entry_bertopic_max.insert(0, str(BERTOPIC_MAX_DOCS))
    entry_bertopic_max.grid(row=r, column=1, padx=4, pady=6, sticky="w")
    hint("(au-delà : ignoré)").grid(row=r, column=2, sticky="w"); r+=1
    var_force_cpu = tk.BooleanVar(value=FORCE_CPU)
    frame_cpu = tk.Frame(F, bg=BG)
    frame_cpu.grid(row=r, column=0, columnspan=3, padx=16, pady=4, sticky="w")
    tk.Checkbutton(frame_cpu, text="Forcer CPU", variable=var_force_cpu, font=("Segoe UI",9), bg=BG).pack(side="left"); r+=1
    lbl("Fichier IDs (tous établissements) :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_ids = entry()
    entry_ids.grid(row=r, column=1, padx=4, pady=6)
    def browse_ids():
        p = filedialog.askopenfilename(filetypes=[("Excel/CSV","*.xlsx *.xls *.csv")])
        if p: entry_ids.delete(0,tk.END); entry_ids.insert(0,p)
    browse_btn(browse_ids).grid(row=r, column=2, padx=8); r+=1
    hint("(optionnel — liste complète des établissements)").grid(row=r, column=1, sticky="w"); r+=1
    lbl("Période analysée :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_periode = entry(30)
    entry_periode.grid(row=r, column=1, padx=4, pady=6, sticky="w")
    hint("ex: 'Mai 2026'").grid(row=r, column=2, sticky="w"); r+=1
    tk.Frame(F, bg="#CBD5E1", height=2).grid(row=r, column=0, columnspan=3, sticky="ew", padx=16, pady=8); r+=1
    tk.Label(F, text="Baseline (optionnel — pour enrichir le rapport avec la tendance)", font=("Segoe UI",9,"italic"), fg="#475569", bg=BG).grid(row=r, column=0, columnspan=3, padx=16, sticky="w"); r+=1
    lbl("Baseline — JSON réseau :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_bl_reseau = entry()
    entry_bl_reseau.grid(row=r, column=1, padx=4, pady=6)
    def browse_bl_reseau():
        p = filedialog.askopenfilename(filetypes=[("JSON","*.json")])
        if p: entry_bl_reseau.delete(0,tk.END); entry_bl_reseau.insert(0,p)
    browse_btn(browse_bl_reseau).grid(row=r, column=2, padx=8); r+=1
    hint("(ex: fichier _reseau.json de Jan–Avr)").grid(row=r, column=1, sticky="w"); r+=1
    lbl("Baseline — JSON résumé :").grid(row=r, column=0, padx=16, pady=6, sticky="e")
    entry_bl_resume = entry()
    entry_bl_resume.grid(row=r, column=1, padx=4, pady=6)
    def browse_bl_resume():
        p = filedialog.askopenfilename(filetypes=[("JSON","*.json")])
        if p: entry_bl_resume.delete(0,tk.END); entry_bl_resume.insert(0,p)
    browse_btn(browse_bl_resume).grid(row=r, column=2, padx=8); r+=1
    hint("(ex: fichier _resume.json de Jan–Avr)").grid(row=r, column=1, sticky="w"); r+=1
    tk.Frame(F, bg="#CBD5E1", height=2).grid(row=r, column=0, columnspan=3, sticky="ew", padx=16, pady=8); r+=1
    lbl("Journal d'exécution :").grid(row=r, column=0, columnspan=3, padx=16, pady=(4,2), sticky="w"); r+=1
    log_frame = tk.Frame(F, bg=BG)
    log_frame.grid(row=r, column=0, columnspan=3, padx=16, pady=4)
    log_text = tk.Text(log_frame, width=90, height=12, font=("Consolas",9), state="disabled", bg="#1e1e1e", fg="#d4d4d4", wrap="word", relief="flat")
    sb_log = ttk.Scrollbar(log_frame, command=log_text.yview)
    log_text.configure(yscrollcommand=sb_log.set)
    log_text.pack(side="left"); sb_log.pack(side="right", fill="y"); r+=1
    def log(msg):
        def _ins():
            log_text.configure(state="normal")
            log_text.insert("end", str(msg)+"\n")
            log_text.see("end")
            log_text.configure(state="disabled")
        root.after(0, _ins)
    btn_launch = tk.Button(F, text="▶  Lancer l'analyse", font=("Segoe UI",11,"bold"), bg=BTN_GREEN, fg="white", relief="flat", padx=20, pady=8)
    btn_launch.grid(row=r, column=0, columnspan=3, pady=14); r+=1
    def launch():
        global FORCE_CPU, DEEPSEEK_MAX_WORKERS, BERTOPIC_MAX_DOCS
        FORCE_CPU = var_force_cpu.get()
        try:
            DEEPSEEK_MAX_WORKERS = max(1, int(entry_workers.get().strip()))
        except ValueError:
            messagebox.showerror("Erreur", "Workers : entier requis."); return
        try:
            BERTOPIC_MAX_DOCS = max(100, int(entry_bertopic_max.get().strip()))
        except ValueError:
            messagebox.showerror("Erreur", "Seuil BERTopic : entier requis."); return
        fichier = entry_fichier.get().strip()
        output_dir = entry_output.get().strip() or "."
        secteur = combo_secteur.get().strip()
        max_str = entry_max.get().strip()
        date_min_str = entry_date_min.get().strip() or None
        date_max_str = entry_date_max.get().strip() or None
        base_name = entry_basename.get().strip() or None
        periode_lbl = entry_periode.get().strip() or None
        ids_file = entry_ids.get().strip() or None
        bl_reseau = entry_bl_reseau.get().strip() or None
        bl_resume = entry_bl_resume.get().strip() or None
        for d, label in [(date_min_str,"minimale"), (date_max_str,"maximale")]:
            if d and not re.match(r'^\d{4}-\d{2}-\d{2}$', d):
                messagebox.showerror("Erreur", f"Date {label} : format AAAA-MM-JJ requis."); return
        if not fichier:
            messagebox.showerror("Erreur", "Sélectionnez un fichier Excel."); return
        if not secteur:
            messagebox.showerror("Erreur", "Choisissez un secteur."); return
        try:
            max_avis = int(max_str) if max_str and max_str != "0" else 999_999
        except ValueError:
            messagebox.showerror("Erreur", "Nb max avis : entier requis."); return
        btn_launch.configure(state="disabled", text="⏳ Analyse en cours…")
        def worker():
            try:
                run_pipeline(fichier, secteur, max_avis, output_dir, log_fn=log, date_min=date_min_str, date_max=date_max_str, base_name=base_name, ids_filepath=ids_file, periode_label=periode_lbl, baseline_reseau_path=bl_reseau, baseline_resume_path=bl_resume)
                root.after(0, lambda: btn_launch.configure(state="normal", text="▶  Lancer l'analyse"))
                root.after(0, lambda: messagebox.showinfo("Terminé", f"Analyse terminée !\nFichiers dans : {output_dir}"))
            except Exception as e:
                err = e
                root.after(0, lambda: log(f"\n❌ ERREUR : {err}"))
                root.after(0, lambda: btn_launch.configure(state="normal", text="▶  Lancer l'analyse"))
                root.after(0, lambda: messagebox.showerror("Erreur", str(err)))
        threading.Thread(target=worker, daemon=True).start()
    btn_launch.configure(command=launch)
    root.mainloop()

if __name__ == "__main__":
    run_interface()