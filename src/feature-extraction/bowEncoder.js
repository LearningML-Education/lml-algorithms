import * as tf from '@tensorflow/tfjs';

let vocabulary;

/**
 * Deja una palabra en minúsculas, sin signos ni tildes. Admite letras de cualquier
 * alfabeto y conserva la ñ y la ç, que no son letras acentuadas.
 */
function normalizeWord(word) {
    return word
        .toLowerCase()
        .normalize('NFD')
        .replace(/n\u0303/g, 'ñ')
        .replace(/c\u0327/g, 'ç')
        .replace(/[\u0300-\u036f]/g, '')
        .normalize('NFC')
        .replace(/[^\p{L}\p{M}\p{N}]/gu, '');
}

/**
 * Forma que tenían las palabras hasta la versión 1.1.1, que borraba todo lo que no
 * fuera a-z o una cifra («canción» quedaba en «cancin»). Solo sirve para reconocerlas
 * en el vocabulario de los modelos guardados entonces.
 */
function legacyWord(word) {
    return word.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function splitWords(text) {
    return text.split(/\s+/);
}

// Función para construir el vocabulario a partir de los textos
function buildVocabulary(texts) {
    const _vocabulary = new Set();
    texts.forEach(text => {
        splitWords(text).map(normalizeWord).forEach(word => {
            if (word) _vocabulary.add(word);
        });
    });
    vocabulary = Array.from(_vocabulary);
    return vocabulary;
}

function setVocabulary(_vocabulary){
    vocabulary = _vocabulary;
}

function indexInVocabulary(word) {
    const normalized = normalizeWord(word);
    if (!normalized) return -1;

    const index = vocabulary.indexOf(normalized);
    return index !== -1 ? index : vocabulary.indexOf(legacyWord(word));
}

// Función para codificar los textos en vectores BoW
function bowEncoder(texts) {    
    const vectors = texts.map(text => {
        const vector = Array(vocabulary.length).fill(0);
        splitWords(text).forEach(word => {
            const index = indexInVocabulary(word);
            if (index !== -1) vector[index]++;
        });
        return vector;
    });

    return Promise.resolve(tf.stack(vectors));
}

export {
    buildVocabulary,
    setVocabulary,
    bowEncoder
}
