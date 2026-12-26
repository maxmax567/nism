# Pipeline de datos de Nism

## Tokenizer BPE

`BPETokenizer` empieza con bytes UTF-8 y tokens especiales `<unk>` y `<eot>`. El entrenamiento cuenta pares adyacentes, fusiona el par más frecuente y guarda las fusiones en orden de prioridad.

```cpp
nism::BPETokenizer tokenizer;
tokenizer.train(texts, 32000);
auto ids = tokenizer.encode("texto de ejemplo");
tokenizer.save("tokenizer.bpe");
```

El formato actual es una serialización de texto versionada (`NISM_BPE 1`) pensada para reproducibilidad local. Más adelante podrá importar vocabularios GPT-2/SentencePiece de Hugging Face.

## Batching causal

`BatchLoader` construye batches de tamaño fijo lógico y devuelve:

- `inputs`: tokens desplazados, forma `[batch, sequence_length]`.
- `targets`: el siguiente token, forma `[batch, sequence_length]`.
- `attention_mask`: `1` para posiciones válidas y `0` para padding.
- `lengths`: longitud real de cada ejemplo.

```cpp
nism::BatchLoader loader(sequences, 8, 512, tokenizer.end_of_text_id);
while (loader.has_next()) {
    auto batch = loader.next();
    // model.forward(batch.inputs) y loss con batch.targets
}
```

`masked_cross_entropy` permite ignorar automáticamente el padding y normaliza la pérdida por número de tokens válidos. El `Trainer` acumula las pérdidas válidas de las secuencias del batch y ejecuta un único backward por batch.

## Bucle de entrenamiento completo

```cpp
nism::LanguageModel model(tokenizer.vocabulary_size(), 256, 1024, 4);
nism::AdamW optimizer(model.parameters(), 3e-4f);
nism::TrainConfig config;
config.epochs = 3;
config.max_gradient_norm = 1.0f;
config.log_every = 10;
config.checkpoint_every = 1000;

nism::Trainer trainer(model, optimizer, config);
auto stats = trainer.fit(loader);
float validation_loss = trainer.evaluate(validation_loader);
```

El bucle incluye acumulación de pérdida, backward, clipping global de gradiente, AdamW, logging, evaluación y checkpoints periódicos `*.nckp` con pesos y estado del optimizador.

## Hugging Face streaming

`HuggingFaceTextStream` usa `curl` y procesa líneas incrementalmente, sin descargar el dataset completo a memoria. La entrada esperada es JSONL con un campo `text`, o una URL de `datasets-server`:

```cpp
const auto url = nism::HuggingFaceTextStream::rows_url(
    "openwebtext", "default", "train", 0, 100);
nism::HuggingFaceTextStream stream(url);
stream.for_each([&](const std::string& text) {
    // tokenizar y añadir a una cola de batches
    return true; // false detiene el stream
});
```

Esta primera implementación evita una dependencia HTTP en C++ y requiere que `curl` esté instalado. El procesamiento por páginas (`offset`/`length`) permite continuar el dataset de forma controlada; la integración futura añadirá reintentos, caché local, autenticación y lectura directa de respuestas JSON complejas.
