# TP2 - Système RAG pour documents PDF

Ce TP met en œuvre un pipeline RAG (Retrieval Augmented Generation) à partir du notebook `TP2.ipynb`.
Le projet charge des fichiers PDF, crée un index vectoriel avec Chroma, puis interroge un LLM OpenAI en utilisant le contexte extrait des documents.

## Nom proposé pour le repository
- `ocp-rag-report`  
- `rag-finance-ocp`  
- `tp2-rag-ocp`

## Lien GitHub
- Lien du repository : *à ajouter ici*

## Contenu du projet
- `app.py` : script principal pour charger les PDF, construire le vecteur store et exécuter des requêtes RAG.
- `requirements.txt` : liste des dépendances Python nécessaires.
- `.env.example` : modèle de fichier d'environnement pour la clé OpenAI.
- `.gitignore` : exclut les fichiers générés (`store/`, `.env`).
- `TP2.ipynb` : notebook original du TP.

## Prérequis
- Python 3.11 ou supérieur
- Une clé OpenAI valide
- Des fichiers PDF à analyser dans le dossier `pdfs/`

## Installation
1. Copier `.env.example` en `.env` :
   ```powershell
   copy .env.example .env
   ```
2. Ouvrir `.env` et ajouter votre clé OpenAI :
   ```text
   OPENAI_API_KEY=your_openai_api_key_here
   ```
3. Installer les dépendances dans le virtualenv :
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

## Exécution
1. Placer les fichiers PDF à analyser dans le dossier `pdfs/`.
2. Lancer le script :
   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```

## Fonctionnement
- `PyPDFDirectoryLoader` charge les PDF depuis `pdfs/`.
- `RecursiveCharacterTextSplitter` découpe le texte en chunks.
- `OpenAIEmbeddings` convertit les chunks en vecteurs.
- `Chroma` stocke l’index vectoriel persisté dans `store/`.
- `ChatOpenAI` génère la réponse en utilisant le contexte retrouvé.

## Remarque
Le dossier `store/` est créé automatiquement lors de la première exécution pour contenir l’index vectoriel.
