**Explicação do index.js**

Este documento descreve em detalhe o que faz o arquivo [index.js](index.js#L1-L141). Cada parte do código é explicada e, quando aplicável, listam-se outras opções para atributos e para que servem.

**Visão Geral**
- **Arquivo**: link para o código-fonte: [index.js](index.js#L1-L141)
- **Objetivo**: definir, treinar e usar uma rede neural simples com `@tensorflow/tfjs-node` para classificar pessoas em 3 categorias (`premium`, `medium`, `basic`).

**Importações**
- **`import tf from '@tensorflow/tfjs-node'`**: importa a API TensorFlow.js otimizada para Node.js.
  - Alternativas: `@tensorflow/tfjs` (para navegador), `@tensorflow/tfjs-node-gpu` (suporte CUDA/GPU no Node quando disponível).
  - Para uso em browser, prefira `@tensorflow/tfjs` e adaptações para carregar modelos via HTTP.

**Função `trainModel(inputXs, outputYs)`**
- **`const model = tf.sequential()`**: cria um modelo sequencial (camadas empilhadas linearmente).
  - Alternativa: `tf.model({inputs:..., outputs:...})` para arquiteturas mais complexas (várias entradas/saídas ou modelos com ramificações).

- **Camadas adicionadas**
  - `model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: 'relu' }))`
    - **`inputShape: [7]`**: indica que cada amostra de entrada tem 7 valores (vetor de dimensão 7). Alternativas: `inputShape` pode ser qualquer array que represente as dimensões da entrada (ex. `[28, 28, 1]` para imagens 28x28). Também existe `inputDim: 7` em contextos mais antigos.
    - **`units: 80`**: número de neurônios nesta camada densa. Mais unidades -> maior capacidade de aprendizado (pode aumentar overfitting e custo computacional). Menos unidades -> modelo mais simples, possivelmente subajustado.
    - **`activation: 'relu'`**: função de ativação. Outras opções comuns:
      - `'sigmoid'`: útil em saídas binárias ou camadas internas quando se deseja saída entre 0 e 1.
      - `'tanh'`: saída entre -1 e 1, historicamente usada em RNNs/MLPs.
      - `'softmax'**: normaliza um vetor em probabilidades (usada na camada de saída multiclasses).
      - `'linear'`: sem ativação (útil em regressão de valor contínuo).
      - `'elu'`, `'selu'`, `'leakyRelu'` (estas últimas podem ser usadas via camadas específicas ou configurando parâmetros).
    - Outras opções de `dense` (não usadas no arquivo, mas disponíveis): `useBias` (boolean), `kernelInitializer`, `biasInitializer`, `kernelRegularizer`, `activityRegularizer`, `kernelConstraint` — servem para inicialização, regularização e restrição de pesos.

  - `model.add(tf.layers.dense({ units: 3, activation: 'softmax' }))`
    - **`units: 3`**: três neurônios de saída — correspondem às 3 classes: `premium`, `medium`, `basic`.
    - **`activation: 'softmax'`**: transforma os logits em probabilidades que somam 1. Alternativa para problemas binários: uma única unidade com `sigmoid` e `binaryCrossentropy`.

- **`model.compile({...})`**
  - **`optimizer: 'adam'`**: otimizador usado para ajustar pesos durante o treino.
    - Alternativas: `'sgd'`, `'rmsprop'`, `'adagrad'`, `'adadelta'`, `'adamax'`, `'nadam`.
    - Alguns otimizadores aceitam parâmetros (ex.: `tf.train.sgd(learningRate)`, `tf.train.adam(learningRate, beta1, beta2)`), permitindo controlar taxa de aprendizado e comportamento.
  - **`loss: 'categoricalCrossentropy'`**: função de perda para classificação multiclasse com labels one-hot.
    - Alternativas: `'sparseCategoricalCrossentropy'` (quando labels são inteiros em vez de one-hot), `'binaryCrossentropy'` (para problemas binários), `'meanSquaredError'` (regressão), `'hinge'` (SVM-like), entre outras.
  - **`metrics: ['accuracy']`**: métricas para avaliação durante o treino. Alternativas comuns: `'mse'`, `'mae'`, `'precision'`, `'recall'` (algumas métricas podem requerer implementação customizada).

- **Treinamento com `model.fit(...)`**
  - Parâmetros usados:
    - `verbose: 0` — desliga logs internos (apenas callbacks imprimem). Alternativas: `0`, `1`, `2`.
    - `epochs: 100` — número de passagens sobre todo o dataset.
    - `shuffle: true` — embaralha dados a cada época. Alternativa: `false`.
    - `callbacks: { onEpochEnd: (epoch, log) => ... }` — callback chamado após cada época; útil para monitorar `loss` e `metrics`.
  - Outras opções úteis para `fit`:
    - `batchSize` (tamanho do lote). Se não informado, tensoflow escolhe um valor padrão; escolher `batchSize` afeta convergência e memória.
    - `validationSplit` (por exemplo 0.2) para reservar parte do dataset para validação automaticamente.
    - `validationData` para passar explicitamente dados de validação.
    - `callbacks` pode receber objetos como `tf.callbacks.earlyStopping()` para interromper o treino quando a perda não melhora.

**Função `predict(model, pessoa)`**
- **`const tfInput = tf.tensor2d(pessoa)`**: converte `pessoa` (array JS) em um tensor 2D para previsão.
  - `tf.tensor2d` espera um array de arrays e opcionalmente um `dtype` (ex.: `'float32'`). Alternativas: `tf.tensor`, `tf.tensor3d`, etc., dependendo da forma dos dados.
- **`const pred = model.predict(tfInput)`**: gera a saída do modelo como um tensor.
  - `model.predict` retorna um `Tensor` (ou array de Tensors para modelos com múltiplas saídas).
  - Para obter os valores em JS há opções:
    - `pred.array()` (assíncrono) retorna Promise com array JS.
    - `pred.data()` retorna um TypedArray (assíncrono).
    - `pred.dataSync()` retorna TypedArray sincronamente (pode travar o event loop se tensor for grande).
- **Mapeamento final**: o código transforma o vetor de probabilidades em um array de objetos `{ prob, index }` e depois ordena/associa com `labelsNomes`.
  - Alternativa para obter a classe prevista: `pred.argMax(-1)` que retorna a posição da maior probabilidade.

**Dataset e Preparação dos Dados**
- **`tensorPessoasNormalizado`**: entradas já normalizadas e one-hot encoded.
  - Ordem definida no arquivo: `[idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]`.
  - **One-hot encoding**: as cores e localizações são representadas por vetores binários (ex.: `azul` -> `[1,0,0]`).
- **`tensorLabels`**: labels one-hot `[[1,0,0], [0,1,0], [0,0,1]]` correspondendo a `[premium, medium, basic]`.
  - Se preferir labels inteiras (`0`, `1`, `2`) é possível usar `sparseCategoricalCrossentropy` no `compile` e então passar `tf.tensor1d([0,1,2], 'int32')` como saída.

**Bloco de Execução (exemplo no final do arquivo)**
- Cria tensores: `inputXs = tf.tensor2d(tensorPessoasNormalizado)` e `outputYs = tf.tensor2d(tensorLabels)`.
- Treina o modelo: `const model = await trainModel(inputXs, outputYs)`.
- Prepara um exemplo de `pessoa` novo — o vetor de entrada deve ser normalizado com o mesmo esquema usado no treino (mesmo `min`/`max`).
- Chama `predict(model, pessoaTensorNormalizado)` e converte probabilidades em texto legível com `labelsNomes`.

**Boas práticas, riscos e melhorias**
- **Pequena base de dados**: o exemplo tem apenas 3 amostras reais — bem insuficiente para generalização; o modelo vai overfit facilmente.
- **Normalização consistente**: garanta usar o mesmo esquema (min/max) para normalizar novas entradas antes de inferir.
- **Salvar modelo**: após treinar, é comum salvar com `await model.save('file://caminho/do/modelo')` para reutilizar sem treinar de novo.
- **Liberação de memória**: usar `tf.dispose(tensor)` ou `tf.tidy()` para liberar tensores temporários em aplicações de produção.
- **Validação e early stopping**: usar `validationSplit` e callbacks de early stopping para evitar overfitting.

**Resumo rápido das principais opções mencionadas**
- **`activation`**: `relu`, `sigmoid`, `tanh`, `softmax`, `linear`, `elu`, `selu`, `leakyRelu` — cada uma com objetivo diferente (não linearidade, normalização em probabilidades, saída contínua etc.).
- **`optimizer`**: `adam`, `sgd`, `rmsprop`, `adagrad`, `adadelta`, `adamax`, `nadam` — escolhem como os pesos são atualizados; alguns têm parâmetros de taxa de aprendizado.
- **`loss`**: `categoricalCrossentropy`, `sparseCategoricalCrossentropy`, `binaryCrossentropy`, `meanSquaredError` — escolha depende do tipo de problema e representação dos labels.
- **`fit` options**: `epochs`, `batchSize`, `shuffle`, `validationSplit`, `validationData`, `callbacks` — controlam o treino e monitoramento.

**Onde o conteúdo do arquivo principal (`index.js`) está**
- Veja o código original em: [index.js](index.js#L1-L141)

---
Se quiser, posso:
- Gerar uma versão do documento com exemplos de chamadas `model.save()` e `model.load()`.
- Inserir comentários diretamente no `index.js` (patch) para que o código explique cada linha inline.