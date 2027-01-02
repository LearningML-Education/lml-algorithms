import { describe, expect, it } from 'vitest';
import { bowEncoder, buildVocabulary, setVocabulary } from '../../src/feature-extraction/bowEncoder';
import { numericalEncoder } from '../../src/feature-extraction/numerical';

describe('feature extraction encoders', () => {
  it('builds vocabulary and encodes BoW vectors', async () => {
    const vocabulary = buildVocabulary(['Hello world!', 'world test']);
    expect(vocabulary).toEqual(['hello', 'world', 'test']);

    const encoded = await bowEncoder(['hello test', 'world world']);
    expect(await encoded.array()).toEqual([
      [1, 0, 1],
      [0, 2, 0]
    ]);

    encoded.dispose();
  });

  it('uses externally provided vocabulary', async () => {
    setVocabulary(['red', 'blue']);

    const encoded = await bowEncoder(['red red blue']);
    expect(await encoded.array()).toEqual([[2, 1]]);

    encoded.dispose();
  });

  it.each([
    ['Spanish', 'Año canción niño', ['año', 'cancion', 'niño']],
    ['Catalan', 'Plaça, però avui!', ['plaça', 'pero', 'avui']],
    ['German', 'Die Straße größer', ['die', 'straße', 'großer']],
    ['Greek', 'Το παιδί διαβάζει', ['το', 'παιδι', 'διαβαζει']],
    ['numbers', '3,5 ¡ya!', ['35', 'ya']]
  ])('keeps the letters of each language (%s)', (_, text, expected) => {
    expect(buildVocabulary([text])).toEqual(expected);
  });

  it('treats a word as the same with and without accents, in any case or Unicode form', async () => {
    buildVocabulary(['canción', 'ΛΌΓΟΣ', 'niño']);

    const encoded = await bowEncoder([
      'cancion CANCIÓN canción'.normalize('NFD'),
      'λόγος ΛΟΓΟΣ λογος',
      'niño nino'.normalize('NFD')
    ]);
    expect(await encoded.array()).toEqual([[3, 0, 0], [0, 3, 0], [0, 0, 1]]);

    encoded.dispose();
  });

  it('ignores unknown words and lone punctuation', async () => {
    buildVocabulary(['hola']);

    const encoded = await bowEncoder(['¿ hola ? adiós', '']);
    expect(await encoded.array()).toEqual([[1], [0]]);

    encoded.dispose();
  });

  it('recognises the words of vocabularies saved up to version 1.1.1', async () => {
    setVocabulary(['ao', 'cancin', 'nio', 'hola']);

    const encoded = await bowEncoder(['Año canción niño, ¡hola!']);
    expect(await encoded.array()).toEqual([[1, 1, 1, 1]]);

    encoded.dispose();
  });

  it('encodes CSV numeric rows to tensor', async () => {
    const tensor = await numericalEncoder(['1,2.5,3', '4,5,6']);
    expect(tensor.shape).toEqual([2, 3]);
    expect(await tensor.array()).toEqual([
      [1, 2.5, 3],
      [4, 5, 6]
    ]);

    tensor.dispose();
  });
});
