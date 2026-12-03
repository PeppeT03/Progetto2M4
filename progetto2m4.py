
# ============================================================
# PROGETTO 2 - COMPUTER VISION CON VGG16
# Classificazione di immagini tramite Transfer Learning
# ============================================================

# =========================
# IMPORTAZIONI
# =========================

import numpy as np
import requests
import matplotlib.pyplot as plt

from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from tensorflow.keras.applications.vgg16 import (
    VGG16,
    preprocess_input,
    decode_predictions
)

from tensorflow.keras.preprocessing import image as keras_image


# =========================
# CONFIGURAZIONE
# =========================

# URL della fotografia da classificare
IMMAGINE_URL = "https://i.pinimg.com/originals/5d/7b/4a/5d7b4aa4be87b7fe446c83b936a10704.jpg"

# Dimensioni richieste dall'architettura VGG16
IMG_SIZE = (224, 224)

# Numero di classificazioni da visualizzare
TOP_K = 5

# Timeout della connessione e dell'attesa dei dati HTTP
TIMEOUT = 10

# Percorso in cui salvare il grafico
CARTELLA_PROGETTO = Path(__file__).resolve().parent

NOME_GRAFICO = "risultati_classificazione.png"


# ============================================================
# 1. CARICAMENTO DEL MODELLO VGG16
# ============================================================

def carica_modello_vgg():
    """
    Carica VGG16 con i pesi preaddestrati su ImageNet.
    Mantiene il classificatore originale a 1000 categorie.
    """

    print("\n[1/3] Caricamento del modello VGG16...")

    model = VGG16(
        weights="imagenet",
        include_top=True
    )

    print("Modello VGG16 caricato correttamente.")

    return model


# ============================================================
# 2. DOWNLOAD E PREPARAZIONE DELL'IMMAGINE
# ============================================================

def ottieni_e_processa_immagine(url):
    """
    Scarica un'immagine, ne verifica il contenuto e la prepara
    per essere utilizzata dal modello VGG16.

    Restituisce:
        x: array NumPy preprocessato per VGG16.
        img_visualizzazione: immagine originale da visualizzare.
    """

    print("\n[2/3] Download e preparazione dell'immagine...")

    # Richiesta HTTP con timeout e rilascio automatico della connessione
    with requests.get(url, timeout=TIMEOUT) as response:

        # Verifica che il server non abbia restituito errori HTTP
        response.raise_for_status()

        # Controllo del tipo di contenuto ricevuto
        content_type = response.headers.get("Content-Type", "")

        if not content_type.lower().startswith("image/"):
            raise ValueError(
                "Il contenuto ricevuto dal server non è un'immagine."
            )

        # Recupero dei dati binari della fotografia
        dati_immagine = response.content

    # Apertura dell'immagine direttamente dalla memoria
    img = Image.open(BytesIO(dati_immagine))

    # Caricamento effettivo dei pixel
    img.load()

    # Conversione dell'immagine in RGB per garantire tre canali
    img = img.convert("RGB")

    # Conservazione dell'immagine originale per la visualizzazione
    img_visualizzazione = img.copy()

    # Ridimensionamento alle dimensioni richieste da VGG16
    img = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)

    # Conversione dell'immagine in un array numerico NumPy
    x = keras_image.img_to_array(img)

    # Aggiunta della dimensione Batch
    x = np.expand_dims(x, axis=0)

    # Applicazione del preprocessing specifico di VGG16
    x = preprocess_input(x)

    print("Immagine preparata correttamente.")

    return x, img_visualizzazione


# ============================================================
# 3. CLASSIFICAZIONE DELL'IMMAGINE
# ============================================================

def classifica_immagine(model, processed_image):
    """
    Utilizza VGG16 per classificare l'immagine.
    Restituisce le TOP_K categorie con i punteggi più elevati.
    """

    print("\n[3/3] Classificazione dell'immagine in corso...")

    # Esecuzione della predizione senza barra di avanzamento
    predictions = model.predict(
        processed_image,
        verbose=0
    )

    # Estrazione delle classificazioni più probabili
    results = decode_predictions(
        predictions,
        top=TOP_K
    )[0]

    print("Classificazione completata.")

    return results


# ============================================================
# 4. VISUALIZZAZIONE DEI RISULTATI
# ============================================================

def formatta_percentuale(valore):
    """
    Formatta un punteggio in percentuale con due cifre decimali.
    Utilizza '<0,01%' quando il valore positivo è troppo piccolo
    per essere rappresentato correttamente con due decimali.
    """

    testo = f"{valore:.2f}%".replace(".", ",")

    if valore > 0 and testo == "0,00%":
        return "<0,01%"

    return testo


def mostra_risultati(img, results):
    """
    Visualizza la fotografia originale e le classificazioni Top-5
    attraverso un grafico a barre orizzontali.
    """

    # Preparazione dei nomi delle categorie
    nomi = [
        class_name.replace("_", " ").title()
        for _, class_name, _ in results
    ]

    # Conversione dei punteggi in percentuale
    percentuali = [
        float(score) * 100
        for _, _, score in results
    ]

    # Inversione dell'ordine per visualizzare la classe migliore in alto
    nomi_grafico = nomi[::-1]
    percentuali_grafico = percentuali[::-1]

    # Colori: evidenziazione della classificazione principale
    colori = ["#B8C7D9"] * len(nomi_grafico)

    if colori:
        colori[-1] = "#2563EB"

    # Creazione della figura con due pannelli
    fig, (ax_img, ax_results) = plt.subplots(
        1,
        2,
        figsize=(13, 6.5),
        gridspec_kw={"width_ratios": [1.1, 1]}
    )

    # Titolo principale del grafico
    fig.suptitle(
    "Analisi dell'immagine con VGG16",
    fontsize=17,
    fontweight="bold",
    y=0.98
    )

    # Evidenziazione della classificazione principale
    fig.text(
        0.5,
        0.92,
        f"Categoria principale: {nomi[0]} · "
        f"{formatta_percentuale(percentuali[0])}",
        ha="center",
        va="center",
        fontsize=11,
        color="#475569"
    )

    # ---------------------------------
    # PANNELLO SINISTRO: IMMAGINE
    # ---------------------------------

    ax_img.imshow(img)

    ax_img.set_title(
        "Fotografia analizzata",
        fontsize=13,
        fontweight="bold",
        pad=14
    )

    ax_img.axis("off")

    # ---------------------------------
    # PANNELLO DESTRO: CLASSIFICAZIONI
    # ---------------------------------

    posizioni = np.arange(len(nomi_grafico))

    ax_results.barh(
        posizioni,
        percentuali_grafico,
        color=colori,
        height=0.62,
        edgecolor="none"
    )

    ax_results.set_yticks(posizioni)
    ax_results.set_yticklabels(nomi_grafico, fontsize=10)

    ax_results.set_title(
        "Le 5 classi più probabili",
        fontsize=13,
        fontweight="bold",
        pad=14
    )

    ax_results.set_xlabel(
        "Punteggio Softmax (%)",
        fontsize=11,
        labelpad=10
    )

    ax_results.set_xlim(0, 112)

    ax_results.set_xticks(np.arange(0, 101, 20))

    # Griglia di riferimento per facilitare la lettura
    ax_results.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax_results.set_axisbelow(True)

    # Eliminazione dei bordi superiori e destri
    ax_results.spines["top"].set_visible(False)
    ax_results.spines["right"].set_visible(False)

    # Visualizzazione dei punteggi accanto alle barre
    for posizione, score in enumerate(percentuali_grafico):

        etichetta = formatta_percentuale(score)

        ax_results.annotate(
            etichetta,
            xy=(score, posizione),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="normal"
        )

    # Spaziatura generale della figura
    plt.tight_layout(rect=[0, 0.03, 1, 0.87])

    # Salvataggio del grafico nella cartella del progetto
    percorso_grafico = CARTELLA_PROGETTO / NOME_GRAFICO

    fig.savefig(
        percorso_grafico,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nGrafico salvato in: {percorso_grafico}")

    # Apertura della finestra grafica
    plt.show()

    # Chiusura della figura dopo la visualizzazione
    plt.close(fig)


# ============================================================
# PROGRAMMA PRINCIPALE
# ============================================================

def main():

    try:

        # 1. Caricamento del modello
        model = carica_modello_vgg()

        # 2. Download e preparazione della fotografia
        processed_image, img = ottieni_e_processa_immagine(
            IMMAGINE_URL
        )

        # 3. Classificazione dell'immagine
        results = classifica_immagine(
            model,
            processed_image
        )

        # 4. Stampa dei risultati nel terminale
        print("\n" + "=" * 45)
        print("RISULTATI DELLA CLASSIFICAZIONE - TOP 5")
        print("=" * 45)

        for rank, (class_id, class_name, score) in enumerate(
            results,
            start=1
        ):

            nome_classe = class_name.replace("_", " ").title()
            percentuale = float(score) * 100

            print(
                f"{rank}. {nome_classe}: "
                f"{formatta_percentuale(percentuale)}"
            )

        print("=" * 45)

        # 5. Visualizzazione grafica
        mostra_risultati(img, results)

    # Gestione degli errori HTTP e di rete
    except requests.exceptions.Timeout:
        print("Errore: il server ha impiegato troppo tempo.")

    except requests.exceptions.HTTPError as error:
        print(f"Errore HTTP: {error}")

    except requests.exceptions.ConnectionError:
        print("Errore: impossibile collegarsi al server.")

    except requests.exceptions.RequestException as error:
        print(f"Errore durante la richiesta: {error}")

    # Gestione degli errori relativi ai dati
    except ValueError as error:
        print(f"Errore nei dati o nella configurazione: {error}")

    # Gestione delle immagini non riconosciute
    except UnidentifiedImageError:
        print("Errore: il contenuto ricevuto non è un'immagine valida.")

    # Gestione degli altri errori di lettura e accesso alle risorse
    except OSError as error:
        print(f"Errore durante l'accesso a una risorsa: {error}")


# ============================================================
# AVVIO DEL PROGRAMMA
# ============================================================

if __name__ == "__main__":
    main()
