/* @vitest-environment jsdom */
import { beforeEach, describe, expect, it } from 'vitest';
import * as tf from '@tensorflow/tfjs';
import JSZip from 'jszip';
import { KNN, KNN_DISTANCES } from '../../src/algorithms/knn';
import { LMLModelFactory } from '../../src/algorithms/modelFactory';
import { ensureLocalStorage } from '../setup/browserPolyfills';

const { EUCLIDEAN, COSINE } = KNN_DISTANCES;

const trainKNN = async (examples, hyperparams) => {
  const knn = new KNN();
  if (hyperparams) knn.setHyperParameters(hyperparams);
  await knn.train(new Map(Object.entries(examples).map(([label, rows]) => [label, tf.tensor2d(rows)])));
  return knn;
};
const classify = async (knn, row) => Object.fromEntries(await knn.classify(tf.tensor2d([row])));
const winner = async (knn, row) => (await knn.classify(tf.tensor2d([row])))[0][0];

// The point (2, 1.2) is next to "near", but points in the same direction as "far".
const NEAR_AND_FAR = {
  near: [[1, 1], [1.1, 1], [1, 1.1]],
  far: [[100, 60], [101, 60], [100, 61]]
};

describe('KNN distance', () => {
  it('euclidean chooses the closest examples', async () => {
    const knn = await trainKNN(NEAR_AND_FAR, { K: 3, distance: EUCLIDEAN });
    expect(await classify(knn, [2, 1.2])).toEqual({ near: 1, far: 0 });
  });

  it('cosine chooses the examples in the same direction', async () => {
    const knn = await trainKNN(NEAR_AND_FAR, { K: 3, distance: COSINE });
    expect(await classify(knn, [2, 1.2])).toEqual({ near: 0, far: 1 });
  });

  it('uses cosine when the distance is not given', async () => {
    const knn = await trainKNN(NEAR_AND_FAR, { K: 3 });
    expect(await winner(knn, [2, 1.2])).toBe('far');
    expect(new KNN().hyperparams).toEqual({ K: 5, distance: COSINE });
  });

  it('can change the distance without training again', async () => {
    const knn = await trainKNN(NEAR_AND_FAR, { K: 3, distance: COSINE });
    expect(await winner(knn, [2, 1.2])).toBe('far');
    knn.setHyperParameters({ K: 3, distance: EUCLIDEAN });
    expect(await winner(knn, [2, 1.2])).toBe('near');
  });

  it('euclidean gives the same weight to features with different scales', async () => {
    // The classes differ in the first feature. Without scaling, the second decides.
    const knn = await trainKNN(
      { a: [[0, 1000], [0.1, 5000]], b: [[1, 1100], [0.9, 4900]] },
      { K: 1, distance: EUCLIDEAN }
    );
    expect(await winner(knn, [0.05, 1100])).toBe('a');
    expect(await winner(knn, [0.95, 5000])).toBe('b');
  });

  it('euclidean accepts a feature with a single value', async () => {
    const knn = await trainKNN(
      { a: [[0, 7], [1, 7]], b: [[9, 7], [10, 7]] },
      { K: 1, distance: EUCLIDEAN }
    );
    expect(await winner(knn, [2, 7])).toBe('a');
    expect(await winner(knn, [8, 7.5])).toBe('b');
  });

  it('cosine accepts vectors of zeros', async () => {
    const knn = await trainKNN(
      { zero: [[0, 0]], right: [[1, 0], [2, 0]], up: [[0, 1], [0, 2]] },
      { K: 1, distance: COSINE }
    );
    expect(await winner(knn, [3, 0.1])).toBe('right');
    expect(await winner(knn, [0.1, 3])).toBe('up');
    const [, confidence] = (await knn.classify(tf.tensor2d([[0, 0]])))[0];
    expect(confidence).toBe(1);
  });

  it.each([EUCLIDEAN, COSINE])('does not leak tensors when classifying (%s)', async (distance) => {
    const knn = await trainKNN(NEAR_AND_FAR, { K: 3, distance });
    await classify(knn, [2, 1.2]);
    const before = tf.memory().numTensors;
    await classify(knn, [2, 1.2]);
    expect(tf.memory().numTensors).toBe(before);
  });
});

describe('KNN hyperparameters of a saved model', () => {
  const hyperparams = { K: 1, distance: EUCLIDEAN };

  const zipOf = async (knn) => {
    const { features, metadata } = await knn.serialize();
    const zip = new JSZip();
    zip.file('model.features', JSON.stringify(features));
    zip.file('model.metadata', JSON.stringify(metadata));
    zip.file('model.datatype', JSON.stringify({ name: 'test', type: 'numerical' }));
    return JSZip.loadAsync(await zip.generateAsync({ type: 'uint8array' }));
  };

  beforeEach(() => {
    ensureLocalStorage();
    localStorage.clear();
  });

  it('are restored from localStorage', async () => {
    const knn = await trainKNN(NEAR_AND_FAR, hyperparams);
    await knn.saveToLocalstorage({ name: 'test', type: 'numerical' }, null);

    const { lmlModel } = await LMLModelFactory.load();
    expect(lmlModel.hyperparams).toEqual(hyperparams);
    expect(await classify(lmlModel, [2, 1.2])).toEqual({ near: 1, far: 0 });
  });

  it('are restored from a file', async () => {
    const knn = await trainKNN(NEAR_AND_FAR, hyperparams);
    const { lmlModel } = await LMLModelFactory.load(await zipOf(knn));
    expect(lmlModel.hyperparams).toEqual(hyperparams);
    expect(await classify(lmlModel, [2, 1.2])).toEqual({ near: 1, far: 0 });
  });

  it('keep cosine in models saved without a distance', async () => {
    const knn = await trainKNN(NEAR_AND_FAR, { K: 3 });
    const { lmlModel } = await LMLModelFactory.load(await zipOf(knn));
    expect(lmlModel.hyperparams).toEqual({ K: 3, distance: COSINE });
    expect(await winner(lmlModel, [2, 1.2])).toBe('far');
  });

  it('use the default K when the saved one is not valid', async () => {
    const knn = await trainKNN(NEAR_AND_FAR, { K: NaN });
    const { lmlModel } = await LMLModelFactory.load(await zipOf(knn));
    expect(lmlModel.hyperparams.K).toBe(5);
  });
});
