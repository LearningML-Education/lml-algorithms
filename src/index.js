import { getMobilenetEncoder } from "./feature-extraction/mobilenet";
import { numericalEncoder } from "./feature-extraction/numerical";
import { audioEncoder, collectExample, loadAudioModel, playRawAudio, setAudioModelUrl } from "./feature-extraction/audioEncoder";
import { bowEncoder, buildVocabulary, setVocabulary } from "./feature-extraction/bowEncoder";

import { LMLSequential } from "./algorithms/sequential";
import { KNN, KNN_DISTANCES } from "./algorithms/knn";
import { NaiveBayes } from "./algorithms/naive-bayes";
import { LMLModelFactory } from "./algorithms/modelFactory";
import {
        confusionMatrix,
        transformObjectToMapWithTensors,
        combineMapsOfTensors,
        extendArraysInObject
} from "./algorithms/util";

export {
        getMobilenetEncoder,
        numericalEncoder,
        bowEncoder,
        audioEncoder,
        collectExample,
        loadAudioModel,
        playRawAudio,
        setAudioModelUrl,
        buildVocabulary,
        setVocabulary,
        LMLSequential,
        KNN,
        KNN_DISTANCES,
        NaiveBayes,
        LMLModelFactory,
        confusionMatrix,
        transformObjectToMapWithTensors,
        combineMapsOfTensors,
        extendArraysInObject
}
