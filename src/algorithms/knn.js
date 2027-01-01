import * as tf from '@tensorflow/tfjs-core';
import * as JSZipModule from 'jszip';
import * as FileSaverModule from 'file-saver';
import {
    getFormattedModelResult,
    getSuffledAndSplittedTensorsAndValidationData
} from './util';

const JSZip = JSZipModule.default || JSZipModule;
const saveAs = FileSaverModule.saveAs || FileSaverModule.default;

function concatWithNulls(ndarray1, ndarray2) {
    if (ndarray1 == null && ndarray2 == null) {
        return null;
    }
    if (ndarray1 == null) {
        return ndarray2.clone();
    } else if (ndarray2 === null) {
        return ndarray1.clone();
    }
    return tf.concat([ndarray1, ndarray2], 0);
}

function topK(values, k) {
    const valuesAndIndices = [];
    for (let i = 0; i < values.length; i++) {
        valuesAndIndices.push({ value: values[i], index: i });
    }
    valuesAndIndices.sort((a, b) => {
        return b.value - a.value;
    });
    const topkValues = new Float32Array(k);
    const topkIndices = new Int32Array(k);
    for (let i = 0; i < k; i++) {
        topkValues[i] = valuesAndIndices[i].value;
        topkIndices[i] = valuesAndIndices[i].index;
    }
    return { values: topkValues, indices: topkIndices };
}


/**
 * Medidas con las que KNN busca los vecinos más cercanos:
 *
 * - euclidean: distancia en línea recta, con cada característica escalada entre
 *   el mínimo y el máximo de los ejemplos de entrenamiento.
 * - cosine: compara la dirección de los vectores y no tiene en cuenta su longitud.
 */
export const KNN_DISTANCES = Object.freeze({
    EUCLIDEAN: 'euclidean',
    COSINE: 'cosine'
});

// La que se usaba antes de poder elegirla. Los modelos guardados entonces no la indican.
const DEFAULT_DISTANCE = KNN_DISTANCES.COSINE;

class KNNClassifier {

    constructor() {
        // The full concatenated dataset, prepared for a distance. It is constructed
        // lazily before making a prediction.
        this.preparedDataset = null;

        // Individual class datasets used when adding examples. These get concatenated
        // into the full dataset when a prediction is made.
        this.classDatasetMatrices = {};
        this.classExampleCount = {};

        this.exampleShape;
        this.labelToClassId = {};
        this.nextClassId = 0;
    }

    /**
     * Adds the provided example to the specified class.
     */
    addExample(example, label) {
        if (this.exampleShape == null) {
            this.exampleShape = example.shape;
        }
        if (!tf.util.arraysEqual(this.exampleShape, example.shape)) {
            throw new Error(
                `Example shape provided, ${example.shape} does not match ` +
                `previously provided example shapes ${this.exampleShape}.`);
        }

        this.clearTrainDatasetMatrix();

        if (!(label in this.labelToClassId)) {
            this.labelToClassId[label] = this.nextClassId++;
        }

        tf.tidy(() => {
            const exampleSize = example.size;
            const row = tf.reshape(example, [1, exampleSize]);

            if (this.classDatasetMatrices[label] == null) {
                this.classDatasetMatrices[label] = row.clone();
            } else {
                const newTrainLogitsMatrix =
                    tf.concat([
                        tf.reshape(this.classDatasetMatrices[label],
                            [this.classExampleCount[label], exampleSize]),
                        row
                    ], 0);

                this.classDatasetMatrices[label].dispose();
                this.classDatasetMatrices[label] = newTrainLogitsMatrix;
            }

            tf.keep(this.classDatasetMatrices[label]);

            if (this.classExampleCount[label] == null) {
                this.classExampleCount[label] = 0;
            }
            this.classExampleCount[label]++;
        });
    }

    /**
     * Returns how close the input is to every example in the dataset. Higher is
     * closer.
     *
     * @param input The input example.
     * @param distance One of KNN_DISTANCES.
     */
    similarities(input, distance = DEFAULT_DISTANCE) {
        return tf.tidy(() => {
            const dataset = this.getPreparedDataset(distance);
            const row = tf.reshape(input, [1, input.size]);

            if (distance === KNN_DISTANCES.EUCLIDEAN) {
                const scaled = tf.div(tf.sub(row, dataset.min), dataset.range);
                return tf.neg(tf.sum(tf.squaredDifference(dataset.matrix, scaled), 1));
            }

            return tf.reshape(
                tf.matMul(dataset.matrix, this.normalizeRowsToUnitLength(row), false, true),
                [this.getNumExamples()]
            );
        });
    }

    /**
     * Joins the examples of all classes and applies what the distance needs: unit
     * length for cosine, or the range of every feature for euclidean.
     */
    getPreparedDataset(distance) {
        if (this.preparedDataset != null && this.preparedDataset.distance === distance) {
            return this.preparedDataset;
        }
        this.clearTrainDatasetMatrix();

        const tensors = tf.tidy(() => {
            let examples = null;
            for (const label in this.classDatasetMatrices) {
                examples = concatWithNulls(examples, this.classDatasetMatrices[label]);
            }

            if (distance !== KNN_DISTANCES.EUCLIDEAN) {
                return { matrix: this.normalizeRowsToUnitLength(examples) };
            }

            const min = tf.min(examples, 0, true);
            const range = tf.sub(tf.max(examples, 0, true), min);
            // A feature with a single value has no range to divide by.
            const safeRange = tf.where(tf.greater(range, 0), range, tf.onesLike(range));
            return {
                min,
                range: safeRange,
                matrix: tf.div(tf.sub(examples, min), safeRange)
            };
        });

        Object.values(tensors).forEach(tensor => tf.keep(tensor));
        this.preparedDataset = { distance, ...tensors };
        return this.preparedDataset;
    }

    /**
     * Predicts the class of the provided input using KNN from the previously-
     * added inputs and their classes.
     *
     * @param input The input to predict the class for.
     * @param k The number of neighbors.
     * @param distance One of KNN_DISTANCES.
     * @returns A dict of the top class for the input and an array of confidence
     * values for all possible classes.
     */
    async predictClass(input, k = 3, distance = DEFAULT_DISTANCE) {
        if (k < 1) {
            throw new Error(
                `Please provide a positive integer k value to predictClass.`);
        }
        if (this.getNumExamples() === 0) {
            throw new Error(
                `You have not added any examples to the KNN classifier. ` +
                `Please add examples before calling predictClass.`);
        }
        const knn = tf.tidy(() => tf.cast(this.similarities(input, distance), 'float32'));
        const kVal = Math.min(k, this.getNumExamples());
        const topKIndices = topK(await knn.data(), kVal).indices;
        knn.dispose();

        return this.calculateTopClass(topKIndices, kVal);
    }

    /**
     * Clears the saved examples from the specified class.
     */
    clearClass(label) {
        if (this.classDatasetMatrices[label] == null) {
            throw new Error(`Cannot clear invalid class ${label}`);
        }

        this.classDatasetMatrices[label].dispose();
        delete this.classDatasetMatrices[label];
        delete this.classExampleCount[label];
        this.clearTrainDatasetMatrix();
    }

    clearAllClasses() {
        for (const label in this.classDatasetMatrices) {
            this.clearClass(label);
        }
    }

    getClassExampleCount() {
        return this.classExampleCount;
    }

    getClassifierDataset() {
        return this.classDatasetMatrices;
    }

    getNumClasses() {
        return Object.keys(this.classExampleCount).length;
    }

    setClassifierDataset(classDatasetMatrices) {
        this.clearTrainDatasetMatrix();

        this.classDatasetMatrices = classDatasetMatrices;
        for (const label in classDatasetMatrices) {
            this.classExampleCount[label] = classDatasetMatrices[label].shape[0];
        }
    }

    /**
     * Calculates the top class in knn prediction
     * @param topKIndices The indices of closest K values.
     * @param kVal The value of k for the k-nearest neighbors algorithm.
     */
    calculateTopClass(topKIndices, kVal) {
        let topLabel;
        const confidences = {};

        if (topKIndices == null) {
            // No class predicted
            return {
                classIndex: this.labelToClassId[topLabel],
                label: topLabel,
                confidences
            };
        }

        const classOffsets = {};
        let offset = 0;
        for (const label in this.classDatasetMatrices) {
            offset += this.classExampleCount[label];
            classOffsets[label] = offset;
        }
        const votesPerClass = {};
        for (const label in this.classDatasetMatrices) {
            votesPerClass[label] = 0;
        }
        for (let i = 0; i < topKIndices.length; i++) {
            const index = topKIndices[i];
            for (const label in this.classDatasetMatrices) {
                if (index < classOffsets[label]) {
                    votesPerClass[label]++;
                    break;
                }
            }
        }

        // Compute confidences.
        let topConfidence = 0;
        for (const label in this.classDatasetMatrices) {
            const probability = votesPerClass[label] / kVal;
            if (probability > topConfidence) {
                topConfidence = probability;
                topLabel = label;
            }
            confidences[label] = probability;
        }

        return {
            classIndex: this.labelToClassId[topLabel],
            label: topLabel,
            confidences
        };
    }

    /**
     * Clear the lazily-prepared dataset due to a change in training data or in
     * the distance.
     */
    clearTrainDatasetMatrix() {
        if (this.preparedDataset != null) {
            const { distance, ...tensors } = this.preparedDataset;
            Object.values(tensors).forEach(tensor => tensor.dispose());
            this.preparedDataset = null;
        }
    }

    /**
     * Normalize every row to unit length. A row of zeros has no direction and
     * stays as zeros.
     */
    normalizeRowsToUnitLength(matrix) {
        return tf.tidy(() => {
            const norms = tf.norm(matrix, 'euclidean', 1, true);
            return tf.div(matrix, tf.where(tf.greater(norms, 0), norms, tf.onesLike(norms)));
        });
    }

    getNumExamples() {
        let total = 0;
        for (const label in this.classDatasetMatrices) {
            total += this.classExampleCount[label];
        }

        return total;
    }

    dispose() {
        this.clearTrainDatasetMatrix();
        for (const label in this.classDatasetMatrices) {
            this.classDatasetMatrices[label].dispose();
        }
    }
}


/**
 * @typedef {Object} InOutTensors
 * @property {number} inputTensor  - Tensor de shape = [n, featureDim], hay n ejemplares
 *                                   codificados con un vector de dimensión featureDim
 * @property {number} outputTensor - Tensor de shape = [n, numOfClasses], hay n ejemplares
 *                                   de vectores one-hot-encoded, cada uno de ellos representa 
 *                                   la clase a la que corresponde el ejemplar asociado.
 */

export class KNN {

    constructor() {
        this.name = "model";
        this.model = null;
        this.labels = [];
        this.hyperparams = {
            K: 5,
            distance: DEFAULT_DISTANCE
        };
        this.features = new Map();
    }

    getAlgorithmName(){

        return "KNN";
    }

    serializeMap(m) {
        const serializableMap = {};
        let promises = [];
        m.forEach((value, key) => {
            promises.push(value.array().then(array => {
                return array;
            }));
        });

        return Promise.all(promises).then(array_tensors => {

            let i = 0;
            m.forEach((value, key) => {
                serializableMap[key] = array_tensors[i];
                i++;
            });
            //console.log(serializableMap);
            return serializableMap;
        });

    }

    examplesToKNN(examples) {

        const features = new Map();
        Object.keys(examples).forEach((key) => {
            let t = tf.tensor2d(examples[key]);
            features.set(key, t);
        });

        return this.train(features);

    }

    serialize() {

        let metadata = {
            modelAlgorithm: 'knn',
            labels: this.labels,
            hyperparameters: this.hyperparams
        };

        let features;
        if (this.model != null) {
            return this.serializeMap(this.features).then(features => {
                return {
                    metadata: metadata,
                    features: features
                }
            });
        } else {
            return Promise.resolve({
                metadata: metadata,
                features: features
            });
        }
    }


    /**
     * @param {Object} params
     * @param {number} params.K        - número de vecinos
     * @param {string} params.distance - uno de KNN_DISTANCES; si falta, 'cosine'
     */
    setHyperParameters(params) {
        this.hyperparams = params;
    }

    /**
     * Recupera los hiperparámetros guardados con el modelo. Un K que no se pueda
     * usar se sustituye por el valor por defecto.
     */
    restoreHyperParameters(metadata) {
        const saved = (metadata && metadata.hyperparameters) || {};
        this.hyperparams = {
            ...this.hyperparams,
            ...saved,
            K: saved.K >= 1 ? saved.K : this.hyperparams.K
        };
    }

    saveToMemory() {
        return;
    }

    saveToDisk(datatype) {
        console.log("SAVING MODEL ZIP");

        this.serialize().then(artifacts => {
            const zip = new JSZip();

            zip.file("model.features", JSON.stringify(artifacts.features));
            zip.file("model.metadata", JSON.stringify(artifacts.metadata));
            zip.file("model.datatype", JSON.stringify(datatype));

            return zip.generateAsync({ type: "blob" });
        }).then(content => {
            saveAs(content, "lml-knn_" + datatype.name + ".mdl");
            return 'model saved to disk';
        });
    }

    saveToLocalstorage(datatype, encoder) {
        return this.serialize().then(serializedModel => {
            let lmlModel = {
                model: serializedModel,
                data: datatype,
                encoder: encoder
            };
            localStorage.setItem('lmlModel', JSON.stringify(lmlModel));

            return lmlModel;
        });
    }

    loadFromLocalstorage() {

        let lmlModel = JSON.parse(localStorage.getItem('lmlModel'));
        this.restoreHyperParameters(lmlModel.model.metadata);

        if ('features' in lmlModel.model) {
            return this.examplesToKNN(lmlModel.model.features).then(r => {
                return {
                    lmlModel: this,
                    lmlModelMetadata: JSON.parse(localStorage.getItem('lmlModel')),
                    loadedFrom: 'localstorage'
                }
            })
        } else {
            let m = {
                lmlModel: this,
                lmlModelMetadata: JSON.parse(localStorage.getItem('lmlModel')),
                loadedFrom: 'localstorage'
            }
            return Promise.resolve(m);
        }

    }

    loadFromZipContent(modelZipContent) {
        let promises = [];

        let name = Object.keys(modelZipContent.files)[0].split(".")[0];

        let features = modelZipContent.files[name + '.features'];
        let metadata = modelZipContent.files[name + '.metadata'];
        let datatype = modelZipContent.files[name + '.datatype'];

        promises.push(features.async("string").then(content => {
            return JSON.parse(content);
        }));

        promises.push(metadata.async("string").then(content => {
            return JSON.parse(content);
        }));

        promises.push(datatype.async("string").then(content => {
            return JSON.parse(content);
        }));

        return Promise.all(promises).then(r => {
            let features = r[0];
            let metadata = r[1];
            let data = r[2];
            return this.examplesToKNN(features).then(r => {
                this.labels = metadata.labels;
                this.restoreHyperParameters(metadata);
                return {
                    lmlModel: this,
                    lmlModelMetadata: {
                        model: {
                            features, metadata
                        },
                        data: data
                    },
                    loadedFrom: 'disk'
                }
            })
        });
    }

    /**
     * @param {Map(String, tf.Tensor)} features      - Mapa de las `features` que han resultado 
     *                                                 del proceso de extracción de características
     * @param {InOutTensors} percentageForValidation - porcentaje de datos que serán usados para validar
     *                                                 el modelo
     * @returns {Promise()}
     */
    train(features, percentageForValidation = 0) {
        console.log("KNN train ...");
        this.features = features;

        this.labels = Array.from(features.keys());
        let tensors = getSuffledAndSplittedTensorsAndValidationData(features, percentageForValidation);

        ///////////// KNN ////////////
        const classifier = new KNNClassifier();
        let inputs = tf.unstack(tensors.inputTensor);
        let outputs = tf.unstack(tensors.outputTensor);

        inputs.forEach((input, index) => {
            //console.log(input);
            //console.log(outputs[index].arraySync().indexOf(1));
            let label = outputs[index].arraySync().indexOf(1);
            classifier.addExample(input, label);

        });
        //////////////////////////////

        this.model = classifier;
        let info = "NO INFO";

        let result = getFormattedModelResult(this.model, info, tensors.validationData);

        return Promise.resolve(result);
    }

    classify(inputTensor) {
                      
        const { K, distance } = this.hyperparams;
        return this.model.predictClass(inputTensor, K, distance).then(prediction => {
            let results = [];
            for (let i in prediction.confidences) {
                results.push([this.labels[i], prediction.confidences[i]]);
            }
            results.sort((a, b) => b[1] - a[1]);
            inputTensor.dispose();
            return results;
        })
    }
}
