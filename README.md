# lml-algorithms

Librería de algoritmos de Machine Learning y extractores de características usada por [LearningML](https://learningml.org).

## Qué incluye

- Algoritmos de clasificación:
  - `LMLSequential` (red neuronal feed-forward con TensorFlow.js)
  - `KNN`
  - `NaiveBayes` gaussiano
- Extracción de características:
  - Numérica (`numericalEncoder`)
  - Texto tipo Bag of Words (`bowEncoder`)
    - Admite letras de cualquier alfabeto. No distingue mayúsculas ni tildes («canción» y «cancion» son la misma palabra), pero conserva la ñ y la ç.
    - Hasta la versión 1.1.1 se borraba la letra con tilde («cancin»). Los vocabularios guardados entonces se siguen reconociendo.
  - Audio (`audioEncoder`)
  - Imagen con MobileNet (`getMobilenetEncoder`)
- Utilidades para preparación de datos, validación y matriz de confusión.

## Instalación

Este repositorio usa JavaScript + TensorFlow.js y está preparado para ejecutarse con `bun` o `npm`.

```bash
bun install
```

Alternativa:

```bash
npm install
```

## API principal

Exportada desde `src/index.js`:

- Encoders: `getMobilenetEncoder`, `numericalEncoder`, `bowEncoder`, `audioEncoder`
- Audio helpers: `collectExample`, `playRawAudio`, `loadAudioModel`, `setAudioModelUrl`
- Algoritmos: `LMLSequential`, `KNN`, `NaiveBayes`, `LMLModelFactory`
- Medidas de KNN: `KNN_DISTANCES`
- Utilidades: `confusionMatrix`, `transformObjectToMapWithTensors`, `combineMapsOfTensors`, `extendArraysInObject`

### Hiperparámetros de KNN

```js
knn.setHyperParameters({ K: 5, distance: KNN_DISTANCES.EUCLIDEAN });
```

- `K`: número de vecinos.
- `distance`: cómo se buscan los vecinos más cercanos.
  - `'euclidean'`: distancia en línea recta. Cada característica se escala antes entre el mínimo y el máximo de los ejemplos de entrenamiento, para que no domine la de valores más grandes.
  - `'cosine'` (por defecto): compara la dirección de los vectores, sin tener en cuenta su longitud. Es la medida que se usaba antes de la versión 1.1.1, y la que se aplica a los modelos guardados que no indican ninguna.

Los dos se guardan con el modelo y se recuperan al cargarlo.

### Modelo de sonidos

```js
setAudioModelUrl('https://ejemplo.org/lml-editor');
```

- El modelo se carga la primera vez que se graba o se codifica un sonido. `loadAudioModel()` lo prepara antes.
- `setAudioModelUrl(url)` indica de dónde se descarga. Hay que llamarla antes de usar sonidos, y el modelo tiene que estar en `<url>/models/speech-commands_v0.5_browser_fft_18w`.
- Si no se llama, se descarga de `storage.googleapis.com`, como en las versiones anteriores.

## Tests

La estrategia de tests está definida en [`AGENTS.md`](./AGENTS.md) y se implementa con **Vitest**.

### Política de ejecución recomendada

- `npm test` (`vitest run`) es la ejecución de referencia en CI.
- `bun test` está soportado para desarrollo local rápido.
- El test de contrato de `mobilenet` se marca como `skip` en el runner nativo de Bun porque su sistema de mocks no aísla módulos de `tfjs-core` igual que Vitest; ese contrato sí se valida en `npm test`.

### Ejecutar todos los tests

```bash
bun test
```

### Ejecutar solo unitarios

```bash
bun run test:unit
```

### Ejecutar solo integración

```bash
bun run test:integration
```

### Modo watch

```bash
bun run test:watch
```

### Con npm

```bash
npm test
npm run test:unit
npm run test:integration
```

## Estructura de tests

- `tests/unit`: utilidades, encoders, factoría de modelos y tests de contrato con mocks para dependencias de navegador/modelos externos.
- `tests/integration`: flujos completos de entrenamiento, clasificación y persistencia (`localStorage`) para los algoritmos.
- `tests/setup/vitest.setup.js`: inicialización de backend de TensorFlow para tests.

## Licencia

GPL-3.0-or-later.
