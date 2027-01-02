import { beforeEach, describe, expect, it, vi } from 'vitest';

const create = vi.fn();
vi.mock('lml-speech-commands', () => ({ create, utils: {} }));

const PATH = 'models/speech-commands_v0.5_browser_fft_18w';

const recognizer = (ensureModelLoaded = async () => {}) => ({
  ensureModelLoaded: vi.fn(ensureModelLoaded),
  createTransfer: vi.fn(() => ({}))
});

describe('audio model', () => {
  let audio;

  beforeEach(async () => {
    vi.resetModules();
    vi.unstubAllGlobals();
    create.mockReset().mockImplementation(() => recognizer());
    audio = await import('../../src/feature-extraction/audioEncoder');
  });

  it('is not loaded until it is needed', async () => {
    expect(create).not.toHaveBeenCalled();
    await audio.loadAudioModel();
    expect(create).toHaveBeenCalledTimes(1);
  });

  it('is loaded only once, even with simultaneous calls', async () => {
    await Promise.all([audio.loadAudioModel(), audio.loadAudioModel()]);
    await audio.loadAudioModel();
    expect(create).toHaveBeenCalledTimes(1);
  });

  it('comes from the default server when no address is given', async () => {
    await audio.loadAudioModel();
    expect(create).toHaveBeenCalledWith('BROWSER_FFT');
  });

  it.each([
    ['', 'https://example.org/'],
    ['/lml-editor', 'https://example.org/lml-editor/'],
    ['https://models.example', 'https://models.example/']
  ])('comes from the given address (%j)', async (url, expected) => {
    vi.stubGlobal('document', { baseURI: 'https://example.org/lml-editor/?locale=es' });
    audio.setAudioModelUrl(url);
    await audio.loadAudioModel();
    expect(create).toHaveBeenCalledWith(
      'BROWSER_FFT', undefined, `${expected}${PATH}/model.json`, `${expected}${PATH}/metadata.json`
    );
  });

  it('tries again after a failed download', async () => {
    create.mockImplementationOnce(() => recognizer(async () => { throw new Error('offline'); }));
    await expect(audio.loadAudioModel()).rejects.toThrow('offline');
    await audio.loadAudioModel();
    expect(create).toHaveBeenCalledTimes(2);
  });
});
