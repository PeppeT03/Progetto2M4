# Progetto 2 – Model Swapping con VGG16

## Descrizione

L'esercizio consiste nel modificare uno script di classificazione di immagini che utilizzava MobileNetV2, sostituendolo con **VGG16**.

Il modello viene caricato con i pesi preaddestrati su **ImageNet** e con il classificatore originale incluso (`include_top=True`). Non viene effettuato un nuovo addestramento: VGG16 viene utilizzata per classificare una fotografia scelta tramite URL e restituire le cinque categorie più probabili.

## Obiettivi

- Sostituire MobileNetV2 con VGG16.
- Utilizzare `weights="imagenet"` e `include_top=True`.
- Cambiare l'immagine da analizzare.
- Applicare il preprocessing specifico di VGG16.
- Visualizzare le prime cinque classificazioni con i relativi punteggi.
- Mostrare la fotografia insieme a un grafico dei risultati.

## Tecnologie utilizzate

- **Python** – linguaggio di programmazione.
- **TensorFlow / Keras** – caricamento e utilizzo del modello VGG16.
- **NumPy** – gestione degli array numerici dell'immagine.
- **Requests** – download della fotografia da un URL.
- **Pillow** – apertura, conversione e ridimensionamento dell'immagine.
- **Matplotlib** – visualizzazione e salvataggio del grafico Top-5.

## Configurazione

Le impostazioni principali sono raccolte all'inizio dello script:

| Costante | Funzione |
|---|---|
| `IMMAGINE_URL` | Indirizzo della fotografia da classificare. |
| `IMG_SIZE` | Dimensioni dell'immagine richieste da VGG16: `224 × 224`. |
| `TOP_K` | Numero di categorie da mostrare: `5`. |
| `TIMEOUT` | Timeout della connessione e dell'attesa dei dati HTTP. |
| `NOME_GRAFICO` | Nome del file PNG in cui viene salvato il grafico. |

Per provare un'altra fotografia è sufficiente modificare `IMMAGINE_URL`, inserendo l'indirizzo diretto di un'immagine accessibile online.

## Funzionamento

Lo script è suddiviso in funzioni, ciascuna con una responsabilità specifica.

1. **Caricamento del modello** – `carica_modello_vgg()` carica VGG16 con i pesi ImageNet e mantiene il classificatore originale a 1.000 categorie.
2. **Download e preparazione** – `ottieni_e_processa_immagine(url)` scarica la fotografia, controlla la risposta HTTP e il tipo di contenuto, apre l'immagine con Pillow, la converte in RGB e ne conserva una copia per la visualizzazione. La versione destinata al modello viene ridimensionata a `224 × 224`, convertita in array NumPy, organizzata con la dimensione Batch e trasformata tramite il `preprocess_input` specifico di VGG16.
3. **Classificazione** – `classifica_immagine(model, processed_image)` utilizza `model.predict()` e `decode_predictions()` per ottenere le cinque categorie con i punteggi più alti.
4. **Visualizzazione** – `mostra_risultati(img, results)` affianca la fotografia originale al grafico a barre orizzontali delle cinque classificazioni. Il grafico viene salvato come `risultati_classificazione.png` nella cartella del progetto.
5. **Programma principale** – `main()` coordina le funzioni, stampa i risultati nel terminale e gestisce gli errori previsti durante il download e la lettura dell'immagine.

## Preprocessing di VGG16

VGG16 richiede il preprocessing previsto per i pesi ImageNet. La funzione `preprocess_input` del modulo VGG16 converte l'ordine dei canali da RGB a BGR e sottrae la media ImageNet dei rispettivi canali. Per questo motivo non viene utilizzato il preprocessing di MobileNetV2.

## Installazione delle dipendenze

Installare le librerie necessarie con:

```bash
pip install tensorflow numpy requests pillow matplotlib
```

## Esecuzione

Dal terminale, nella cartella che contiene `progetto2.py`, eseguire:

```bash
python progetto2.py
```

Al primo avvio, Keras scarica i pesi di VGG16, che superano i 500 MB. Nelle esecuzioni successive può riutilizzare i pesi memorizzati nella cache.

## Risultati

Al termine dell'esecuzione:

- il terminale mostra le cinque categorie più probabili con i rispettivi punteggi percentuali;
- si apre una finestra Matplotlib con la fotografia analizzata e il grafico Top-5;
- il grafico viene salvato nella cartella dello script come `risultati_classificazione.png`.

I punteggi mostrati sono quelli restituiti dal classificatore Softmax. Rappresentano le valutazioni del modello e non costituiscono una garanzia che la classificazione sia corretta.

## Verifica della traccia

- [x] VGG16 utilizzata al posto di MobileNetV2.
- [x] Pesi ImageNet e classificatore originale mantenuto (`include_top=True`).
- [x] Immagine di input sostituita con un soggetto diverso da quello dell'esempio iniziale.
- [x] Visualizzazione delle prime cinque categorie più probabili.
- [x] Stampa di cinque risultati percentuali.
