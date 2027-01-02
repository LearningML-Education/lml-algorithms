import * as tf from '@tensorflow/tfjs';
import * as speechCommands from 'lml-speech-commands';

const AUDIO_MODEL_PATH = '/models/speech-commands_v0.5_browser_fft_18w';

let baseRecognizer;
let transferRecognizer;
let urlBaseModels = null;
let loading = null;

/**
 * Indica de dónde se descarga el modelo de sonidos. Si no se llama a esta función,
 * se descarga de los servidores de Google.
 *
 * @param {string} url la URL base, la misma que se pasa a `getMobilenetEncoder`. El modelo
 *                     tiene que estar en `<url>/models/speech-commands_v0.5_browser_fft_18w`.
 */
export function setAudioModelUrl(url = '') {
    urlBaseModels = url;
    loading = null;
}

function createRecognizer() {
    if (urlBaseModels === null) {
        return speechCommands.create('BROWSER_FFT');
    }
    // `lml-speech-commands` solo admite direcciones completas, con http:// o https://.
    const base = typeof document === 'undefined' ? undefined : document.baseURI;
    const model = new URL(`${urlBaseModels}${AUDIO_MODEL_PATH}/model.json`, base).href;
    const metadata = new URL(`${urlBaseModels}${AUDIO_MODEL_PATH}/metadata.json`, base).href;
    return speechCommands.create('BROWSER_FFT', undefined, model, metadata);
}

/**
 * Carga el modelo de sonidos, una sola vez. `collectExample` y `audioEncoder` ya la llaman;
 * sirve para tenerlo preparado antes de la primera grabación.
 *
 * @returns {Promise<void>}
 */
export function loadAudioModel() {
    if (loading === null) {
        const current = (async () => {
            const recognizer = createRecognizer();
            await recognizer.ensureModelLoaded();
            baseRecognizer = recognizer;
            transferRecognizer = recognizer.createTransfer('audio-model');
        })();
        loading = current;
        // Si falla la descarga, el siguiente uso vuelve a intentarlo.
        current.catch(() => {
            if (loading === current) loading = null;
        });
    }
    return loading;
}

export function playRawAudio(rawAudio){
    return speechCommands.utils.playRawAudio(rawAudio);
}

export async function collectExample(label) {
    await loadAudioModel();

    let options = {
        includeRawAudio: true,
    };

    return transferRecognizer.collectExample(label, options).then(spectrogram => {
        //console.log("COLLECT EXAMPLE");
        //console.log(transferRecognizer.dataset.examples);

        const example = Object.values(transferRecognizer.dataset.examples)[0];
        // elimino el elemento del dataset para que no se vayan acumulando y, así,
        // ahorrar memoria. Esto lo hago porque solo uso el `transferReconizer` para
        // recolectar muestras de audio, no para hacer transfer learning, que es el
        // objetivo principal de este objeto.    
        const key = Object.keys(transferRecognizer.dataset.examples)[0];
        delete transferRecognizer.dataset.examples[key];

        return example;
    });
}
export async function audioEncoder(audioDataSet) {
    await loadAudioModel();

    let embeddingsPromise = [];
    for (let spec of audioDataSet) {
        const x = tf.tensor4d(
            spec.spectrogram.data, [1].concat(baseRecognizer.modelInputShape().slice(1)));

        let embedding = baseRecognizer.recognize(x, { includeEmbedding: true })
            .then(result => {
                return result.embedding.reshape([result.embedding.shape[1]]);
            });

        embeddingsPromise.push(embedding);
    }

    return Promise.all(embeddingsPromise).then(features => {
        return tf.stack(features);
    })
}